// Self-contained, zero-spill CUDA kernels for kit::DFly2Drafter (0-KV Long-Context Drafter).
// Targets sm_61, sm_75, sm_86, sm_89, sm_120a with ZERO STACK/LOCAL spills and ZERO cp.async
// (100% safe & fast on both VRAM and cudaHostAllocMapped host-mapped KV pages).

#include "extensa/kit/dfly2_drafter.hpp"

#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"
#include "extensa/ops/philox.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

namespace extensa::kit::dfly2_ops {
namespace {

using models::mistral5::kernels::DsaBf16KvRow;
using models::mistral5::kernels::DsaFp8KvCodes;
using models::mistral5::kernels::DsaFp8KvRow;
using models::mistral5::kernels::DsaFp8KvScales;
using models::mistral5::kernels::DsaKvFormat;
using models::mistral5::kernels::DsaKvView;

constexpr uint32_t kDflyHeadDim = 256u;
constexpr uint32_t kMqaTileK = 4u;

__device__ __forceinline__ float dfly_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ uint16_t dfly_f32_to_f16(float f) {
    const __half h = __float2half_rn(fminf(fmaxf(f, -65504.0f), 65504.0f));
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float dfly_bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

struct DflyFp8PtrsRo {
    const uint8_t* codes;
    const float* scales;
};

__device__ __forceinline__ DflyFp8PtrsRo dfly_kv_fp8_ptrs_ro(const DsaKvView& v, uint64_t pos) {
    if (v.format == DsaKvFormat::Fp8_528_Split) {
        if (v.pages != nullptr) {
            const uint64_t pg_id = pos >> v.page_shift;
            const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
            const uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
            const uint64_t scale_off = (v.split_scale_offset_bytes != 0ull)
                                           ? v.split_scale_offset_bytes
                                           : ((1ull << v.page_shift) * sizeof(DsaFp8KvCodes));
            const auto* c = reinterpret_cast<const DsaFp8KvCodes*>(base + loc * sizeof(DsaFp8KvCodes));
            const auto* s = reinterpret_cast<const DsaFp8KvScales*>(base + scale_off + loc * sizeof(DsaFp8KvScales));
            return DflyFp8PtrsRo{c->k0, &s->s_k0};
        }
        const auto* c = reinterpret_cast<const DsaFp8KvCodes*>(v.contiguous + pos * sizeof(DsaFp8KvCodes));
        const auto* s = reinterpret_cast<const DsaFp8KvScales*>(v.contiguous + v.split_scale_offset_bytes +
                                                               pos * sizeof(DsaFp8KvScales));
        return DflyFp8PtrsRo{c->k0, &s->s_k0};
    }
    const DsaFp8KvRow* row = nullptr;
    if (v.pages != nullptr) {
        const uint64_t pg_id = pos >> v.page_shift;
        const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
        const uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
        row = reinterpret_cast<const DsaFp8KvRow*>(base + loc * sizeof(DsaFp8KvRow));
    } else {
        row = reinterpret_cast<const DsaFp8KvRow*>(v.contiguous + pos * sizeof(DsaFp8KvRow));
    }
    return DflyFp8PtrsRo{row->k0, &row->s_k0};
}

__device__ __forceinline__ const DsaBf16KvRow* dfly_kv_bf16_row_ro(const DsaKvView& v, uint64_t pos) {
    if (v.pages != nullptr) {
        const uint64_t pg_id = pos >> v.page_shift;
        const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
        const uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
        return reinterpret_cast<const DsaBf16KvRow*>(base + loc * sizeof(DsaBf16KvRow));
    }
    return reinterpret_cast<const DsaBf16KvRow*>(v.contiguous + pos * sizeof(DsaBf16KvRow));
}

// ---------------------------------------------------------------------------
// 1. Embedding / Anchor + Mask Initialization
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4)
dfly_bf16_to_f32_kernel(const uint16_t* __restrict__ in_bf16, float* __restrict__ out_f32, uint32_t cols) {
    ::extensa::pdl_wait();
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < cols) {
        out_f32[idx] = dfly_bf16_to_f32(in_bf16[idx]);
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
dfly_fill_anchor_and_mask_kernel(const uint16_t* __restrict__ anchor_bf16,
                                 const float* __restrict__ mask_f32,
                                 float* __restrict__ anchor_f32_out,
                                 float* __restrict__ x_out,
                                 uint32_t query_width,
                                 uint32_t hidden_size) {
    ::extensa::pdl_wait();
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < hidden_size) {
        const float a = dfly_bf16_to_f32(anchor_bf16[col]);
        if (anchor_f32_out != nullptr) anchor_f32_out[col] = a;
        x_out[col] = a;
        if (query_width > 1u) {
            const float m = mask_f32[col];
            for (uint32_t r = 1u; r < query_width; ++r) {
                x_out[static_cast<size_t>(r) * hidden_size + col] = m;
            }
        }
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 2. Fused Dual RMSNorm + Concat & MTP Fusion Apply & Residual+RMSNorm
// ---------------------------------------------------------------------------

template <bool BIsBf16>
__global__ void __launch_bounds__(256, 4)
dfly_dual_rmsnorm_cat_kernel(const float* __restrict__ a_f32,
                             const void* __restrict__ b_ptr,
                             const float* __restrict__ wa,
                             const float* __restrict__ wb,
                             float* __restrict__ out_f32,
                             uint16_t* __restrict__ out_f16,
                             uint32_t hidden_size,
                             float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t half = blockIdx.y;  // 0 => a, 1 => b
    const uint32_t tid = threadIdx.x;

    ::extensa::pdl_wait();
    float ss = 0.0f;
    if (half == 0u) {
        const float* src = a_f32 + static_cast<size_t>(row) * hidden_size;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            const float v = src[c];
            ss += v * v;
        }
    } else if constexpr (BIsBf16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(b_ptr) + static_cast<size_t>(row) * hidden_size;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            const float v = dfly_bf16_to_f32(src[c]);
            ss += v * v;
        }
    } else {
        const float* src = reinterpret_cast<const float*>(b_ptr) + static_cast<size_t>(row) * hidden_size;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            const float v = src[c];
            ss += v * v;
        }
    }

    ss = dfly_warp_sum(ss);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    const size_t dst_base = static_cast<size_t>(row) * (2u * hidden_size) + (half == 0u ? 0u : hidden_size);
    const float* w = (half == 0u) ? wa : wb;
    if (half == 0u) {
        const float* src = a_f32 + static_cast<size_t>(row) * hidden_size;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            const float y = src[c] * inv_rms * w[c];
            out_f32[dst_base + c] = y;
            if (out_f16 != nullptr) out_f16[dst_base + c] = dfly_f32_to_f16(y);
        }
    } else if constexpr (BIsBf16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(b_ptr) + static_cast<size_t>(row) * hidden_size;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            const float y = dfly_bf16_to_f32(src[c]) * inv_rms * w[c];
            out_f32[dst_base + c] = y;
            if (out_f16 != nullptr) out_f16[dst_base + c] = dfly_f32_to_f16(y);
        }
    } else {
        const float* src = reinterpret_cast<const float*>(b_ptr) + static_cast<size_t>(row) * hidden_size;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            const float y = src[c] * inv_rms * w[c];
            out_f32[dst_base + c] = y;
            if (out_f16 != nullptr) out_f16[dst_base + c] = dfly_f32_to_f16(y);
        }
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
dfly_mtp_fusion_apply_kernel(float* __restrict__ blocks,
                             const float* __restrict__ fused,
                             const float* __restrict__ gate,
                             const float* __restrict__ mask_gate,
                             const float* __restrict__ gate1,
                             const float* __restrict__ gate2,
                             uint32_t query_width,
                             uint32_t hidden_size,
                             uint32_t mode_u32) {
    ::extensa::pdl_wait();
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= hidden_size) {
        ::extensa::pdl_trigger();
        return;
    }
    const float f = fused[col];
    const auto mode = static_cast<DFly2FusionMode>(mode_u32);
    if (mode == DFly2FusionMode::Slot0) {
        blocks[col] += gate[col] * f;
    } else if (mode == DFly2FusionMode::Slot1) {
        if (query_width > 1u) {
            blocks[static_cast<size_t>(hidden_size) + col] += gate[col] * f;
        }
    } else if (mode == DFly2FusionMode::Broadcast) {
        blocks[col] += gate[col] * f;
        if (mask_gate != nullptr && query_width > 1u) {
            const float mg = mask_gate[col] * f;
            for (uint32_t r = 1u; r < query_width; ++r) {
                blocks[static_cast<size_t>(r) * hidden_size + col] += mg;
            }
        }
    } else if (mode == DFly2FusionMode::Fuse012) {
        blocks[col] += gate[col] * f;
        if (gate1 != nullptr && query_width > 1u) {
            blocks[static_cast<size_t>(hidden_size) + col] += gate1[col] * f;
        }
        if (gate2 != nullptr && query_width > 2u) {
            blocks[static_cast<size_t>(2u) * hidden_size + col] += gate2[col] * f;
        }
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
dfly_residual_add_only_kernel(const float* __restrict__ x_in,
                              const float* __restrict__ delta,
                              float* __restrict__ out_f32,
                              uint16_t* __restrict__ out_f16,
                              uint32_t total_elems) {
    ::extensa::pdl_wait();
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        const float y = x_in[idx] + delta[idx];
        out_f32[idx] = y;
        if (out_f16 != nullptr) out_f16[idx] = dfly_f32_to_f16(y);
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
dfly_residual_add_rmsnorm_kernel(float* __restrict__ x_inout,
                                 const float* __restrict__ delta,
                                 const float* __restrict__ ln_w,
                                 float* __restrict__ out_f32,
                                 uint16_t* __restrict__ out_f16,
                                 uint32_t hidden_size,
                                 float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    float* xr = x_inout + static_cast<size_t>(row) * hidden_size;
    const float* dr = delta + static_cast<size_t>(row) * hidden_size;
    float* yr = out_f32 + static_cast<size_t>(row) * hidden_size;
    uint16_t* y16 = (out_f16 != nullptr) ? (out_f16 + static_cast<size_t>(row) * hidden_size) : nullptr;

    ::extensa::pdl_wait();
    float ss = 0.0f;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const float v = xr[c] + dr[c];
        xr[c] = v;
        ss += v * v;
    }
    ss = dfly_warp_sum(ss);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = rsqrtf(tot / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = s_red[0];
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const float y = xr[c] * inv_rms * ln_w[c];
        yr[c] = y;
        if (y16 != nullptr) y16[c] = dfly_f32_to_f16(y);
    }
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 3. 0-KV Dual-Source NoPE MQA (16-warp head-shared SMEM KV tile, 0 cp.async, 0 spills!)
// ---------------------------------------------------------------------------

template <bool IsBf16Kv, bool IsSparse, bool SplitK>
__global__ void __launch_bounds__(512, 2)
dfly_dual_source_mqa_kernel(const float* __restrict__ q_dev,
                            DsaKvView target_kv,
                            const int32_t* __restrict__ selected_snap,
                            const float* __restrict__ draft_k_dev,
                            const float* __restrict__ draft_v_dev,
                            float* __restrict__ out_f32,
                            uint16_t* __restrict__ out_f16,
                            float* __restrict__ split_o,
                            float* __restrict__ split_m,
                            float* __restrict__ split_l,
                            uint32_t query_width,
                            uint32_t num_q_heads,
                            uint32_t ctx_len,
                            uint32_t target_index_topk,
                            uint32_t local_window,
                            uint32_t num_splits,
                            float softmax_scale) {
    const uint32_t split_id = blockIdx.x;
    const uint32_t q_off = blockIdx.y;
    const uint32_t h_base = blockIdx.z * 16u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;   // 0..15
    const uint32_t lane = tid & 31u;  // 0..31
    const uint32_t h = h_base + warp;
    const bool h_valid = (h < num_q_heads);

    // 18 persistent FP32 registers per thread -> 0 STACK / 0 LOCAL across sm_61..sm_120a.
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
    if (h_valid) {
        const float* qh = q_dev + (static_cast<size_t>(q_off) * num_q_heads + h) * kDflyHeadDim;
        q0 = qh[lane + 0u];
        q1 = qh[lane + 32u];
        q2 = qh[lane + 64u];
        q3 = qh[lane + 96u];
        q4 = qh[lane + 128u];
        q5 = qh[lane + 160u];
        q6 = qh[lane + 192u];
        q7 = qh[lane + 224u];
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m_val = -FLT_MAX;
    float l_val = 0.0f;

    __shared__ float s_k[kMqaTileK][kDflyHeadDim];
    __shared__ float s_v[kMqaTileK][kDflyHeadDim];
    __shared__ int32_t s_pos[kMqaTileK];

    ::extensa::pdl_wait();

    const uint32_t window_start = (local_window < ctx_len) ? (ctx_len - local_window) : 0u;
    const uint32_t n_hist = IsSparse ? target_index_topk : ctx_len;
    const uint32_t n_loc = IsSparse ? (ctx_len - window_start) : 0u;
    const uint32_t n_ctx = n_hist + n_loc;

    const uint32_t chunk = (num_splits > 1u) ? ((n_ctx + num_splits - 1u) / num_splits) : n_ctx;
    const uint32_t i_begin = split_id * chunk;
    const uint32_t i_end = min(n_ctx, i_begin + chunk);

    const uint32_t row_sub = tid >> 7;   // 0..3 (which of the 4 KV rows this subgroup loads)
    const uint32_t elem = tid & 127u;    // 0..127

    // Phase A: Read-only target KV cache over [i_begin .. i_end) in tiles of 4 rows.
    for (uint32_t i0 = i_begin; i0 < i_end; i0 += kMqaTileK) {
        if (tid < kMqaTileK) {
            const uint32_t idx_i = i0 + tid;
            int32_t pos_i = -1;
            if (idx_i < i_end) {
                if constexpr (IsSparse) {
                    if (idx_i < n_hist) {
                        const int32_t raw = selected_snap[idx_i];
                        if (raw >= 0 && static_cast<uint32_t>(raw) < window_start &&
                            static_cast<uint32_t>(raw) < ctx_len) {
                            pos_i = raw;
                        }
                    } else {
                        const uint32_t lp = window_start + (idx_i - n_hist);
                        if (lp < ctx_len) pos_i = static_cast<int32_t>(lp);
                    }
                } else {
                    pos_i = static_cast<int32_t>(idx_i);
                }
            }
            s_pos[tid] = pos_i;
        }
        __syncthreads();

        const int32_t my_pos = s_pos[row_sub];
        if (my_pos >= 0) {
            const uint64_t upos = static_cast<uint64_t>(my_pos);
            if constexpr (IsBf16Kv) {
                const DsaBf16KvRow* row_ptr = dfly_kv_bf16_row_ro(target_kv, upos);
                const uint32_t e2 = elem * 2u;
                const uint32_t kp = reinterpret_cast<const uint32_t*>(row_ptr->k)[elem];
                const uint32_t vp = reinterpret_cast<const uint32_t*>(row_ptr->v)[elem];
                s_k[row_sub][e2 + 0u] = dfly_bf16_to_f32(static_cast<uint16_t>(kp & 0xFFFFu));
                s_k[row_sub][e2 + 1u] = dfly_bf16_to_f32(static_cast<uint16_t>(kp >> 16));
                s_v[row_sub][e2 + 0u] = dfly_bf16_to_f32(static_cast<uint16_t>(vp & 0xFFFFu));
                s_v[row_sub][e2 + 1u] = dfly_bf16_to_f32(static_cast<uint16_t>(vp >> 16));
            } else {
                const DflyFp8PtrsRo p = dfly_kv_fp8_ptrs_ro(target_kv, upos);
                const float sk0 = p.scales[0];
                const float sk1 = p.scales[1];
                const float sv0 = p.scales[2];
                const float sv1 = p.scales[3];
                s_k[row_sub][elem] = ::extensa::ops::fp8_e4m3_to_f32_fast(p.codes[elem]) * sk0;
                s_k[row_sub][128u + elem] = ::extensa::ops::fp8_e4m3_to_f32_fast(p.codes[128u + elem]) * sk1;
                s_v[row_sub][elem] = ::extensa::ops::fp8_e4m3_to_f32_fast(p.codes[256u + elem]) * sv0;
                s_v[row_sub][128u + elem] = ::extensa::ops::fp8_e4m3_to_f32_fast(p.codes[384u + elem]) * sv1;
            }
        }
        __syncthreads();

        if (h_valid) {
#pragma unroll
            for (uint32_t r = 0u; r < kMqaTileK; ++r) {
                if (s_pos[r] < 0) continue;
                float dot = q0 * s_k[r][lane + 0u];
                dot = fmaf(q1, s_k[r][lane + 32u], dot);
                dot = fmaf(q2, s_k[r][lane + 64u], dot);
                dot = fmaf(q3, s_k[r][lane + 96u], dot);
                dot = fmaf(q4, s_k[r][lane + 128u], dot);
                dot = fmaf(q5, s_k[r][lane + 160u], dot);
                dot = fmaf(q6, s_k[r][lane + 192u], dot);
                dot = fmaf(q7, s_k[r][lane + 224u], dot);
                dot = dfly_warp_sum(dot) * softmax_scale;

                const float new_m = fmaxf(m_val, dot);
                const float corr = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
                const float w = expf(dot - new_m);
                l_val = l_val * corr + w;
                a0 = fmaf(a0, corr, w * s_v[r][lane + 0u]);
                a1 = fmaf(a1, corr, w * s_v[r][lane + 32u]);
                a2 = fmaf(a2, corr, w * s_v[r][lane + 64u]);
                a3 = fmaf(a3, corr, w * s_v[r][lane + 96u]);
                a4 = fmaf(a4, corr, w * s_v[r][lane + 128u]);
                a5 = fmaf(a5, corr, w * s_v[r][lane + 160u]);
                a6 = fmaf(a6, corr, w * s_v[r][lane + 192u]);
                a7 = fmaf(a7, corr, w * s_v[r][lane + 224u]);
                m_val = new_m;
            }
        }
        __syncthreads();
    }

    // Phase B: Causal draft self-KV [0 .. q_off] from scratch VRAM (last split only!).
    if (split_id + 1u == num_splits) {
        const uint32_t n_draft = q_off + 1u;
        for (uint32_t d0 = 0u; d0 < n_draft; d0 += kMqaTileK) {
            const uint32_t d_row = d0 + row_sub;
            if (d_row < n_draft) {
                const float* dk = draft_k_dev + static_cast<size_t>(d_row) * kDflyHeadDim;
                const float* dv = draft_v_dev + static_cast<size_t>(d_row) * kDflyHeadDim;
                s_k[row_sub][elem] = dk[elem];
                s_k[row_sub][128u + elem] = dk[128u + elem];
                s_v[row_sub][elem] = dv[elem];
                s_v[row_sub][128u + elem] = dv[128u + elem];
            }
            __syncthreads();

            if (h_valid) {
                const uint32_t lim = min(kMqaTileK, n_draft - d0);
                for (uint32_t r = 0u; r < lim; ++r) {
                    float dot = q0 * s_k[r][lane + 0u];
                    dot = fmaf(q1, s_k[r][lane + 32u], dot);
                    dot = fmaf(q2, s_k[r][lane + 64u], dot);
                    dot = fmaf(q3, s_k[r][lane + 96u], dot);
                    dot = fmaf(q4, s_k[r][lane + 128u], dot);
                    dot = fmaf(q5, s_k[r][lane + 160u], dot);
                    dot = fmaf(q6, s_k[r][lane + 192u], dot);
                    dot = fmaf(q7, s_k[r][lane + 224u], dot);
                    dot = dfly_warp_sum(dot) * softmax_scale;

                    const float new_m = fmaxf(m_val, dot);
                    const float corr = (m_val == -FLT_MAX) ? 0.0f : expf(m_val - new_m);
                    const float w = expf(dot - new_m);
                    l_val = l_val * corr + w;
                    a0 = fmaf(a0, corr, w * s_v[r][lane + 0u]);
                    a1 = fmaf(a1, corr, w * s_v[r][lane + 32u]);
                    a2 = fmaf(a2, corr, w * s_v[r][lane + 64u]);
                    a3 = fmaf(a3, corr, w * s_v[r][lane + 96u]);
                    a4 = fmaf(a4, corr, w * s_v[r][lane + 128u]);
                    a5 = fmaf(a5, corr, w * s_v[r][lane + 160u]);
                    a6 = fmaf(a6, corr, w * s_v[r][lane + 192u]);
                    a7 = fmaf(a7, corr, w * s_v[r][lane + 224u]);
                    m_val = new_m;
                }
            }
            __syncthreads();
        }
    }

    if (h_valid) {
        if constexpr (SplitK) {
            const size_t slot =
                (static_cast<size_t>(q_off) * num_splits + split_id) * num_q_heads + h;
            float* dst_o = split_o + slot * kDflyHeadDim;
            dst_o[lane + 0u] = a0;
            dst_o[lane + 32u] = a1;
            dst_o[lane + 64u] = a2;
            dst_o[lane + 96u] = a3;
            dst_o[lane + 128u] = a4;
            dst_o[lane + 160u] = a5;
            dst_o[lane + 192u] = a6;
            dst_o[lane + 224u] = a7;
            if (lane == 0u) {
                split_m[slot] = m_val;
                split_l[slot] = l_val;
            }
        } else {
            const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            const size_t base = (static_cast<size_t>(q_off) * num_q_heads + h) * kDflyHeadDim;
            const float o0 = a0 * inv_l, o1 = a1 * inv_l, o2 = a2 * inv_l, o3 = a3 * inv_l;
            const float o4 = a4 * inv_l, o5 = a5 * inv_l, o6 = a6 * inv_l, o7 = a7 * inv_l;
            if (out_f32 != nullptr) {
                out_f32[base + lane + 0u] = o0;
                out_f32[base + lane + 32u] = o1;
                out_f32[base + lane + 64u] = o2;
                out_f32[base + lane + 96u] = o3;
                out_f32[base + lane + 128u] = o4;
                out_f32[base + lane + 160u] = o5;
                out_f32[base + lane + 192u] = o6;
                out_f32[base + lane + 224u] = o7;
            }
            if (out_f16 != nullptr) {
                out_f16[base + lane + 0u] = dfly_f32_to_f16(o0);
                out_f16[base + lane + 32u] = dfly_f32_to_f16(o1);
                out_f16[base + lane + 64u] = dfly_f32_to_f16(o2);
                out_f16[base + lane + 96u] = dfly_f32_to_f16(o3);
                out_f16[base + lane + 128u] = dfly_f32_to_f16(o4);
                out_f16[base + lane + 160u] = dfly_f32_to_f16(o5);
                out_f16[base + lane + 192u] = dfly_f32_to_f16(o6);
                out_f16[base + lane + 224u] = dfly_f32_to_f16(o7);
            }
        }
    }
    ::extensa::pdl_trigger();
}

__global__ void __launch_bounds__(256, 4)
dfly_dual_source_mqa_reduce_kernel(const float* __restrict__ split_o,
                                   const float* __restrict__ split_m,
                                   const float* __restrict__ split_l,
                                   float* __restrict__ out_f32,
                                   uint16_t* __restrict__ out_f16,
                                   uint32_t num_q_heads,
                                   uint32_t num_splits) {
    const uint32_t h = blockIdx.x;
    const uint32_t q_off = blockIdx.y;
    const uint32_t d = threadIdx.x;  // 0..255

    ::extensa::pdl_wait();
    float g_m = -FLT_MAX;
    for (uint32_t s = 0u; s < num_splits; ++s) {
        const size_t slot = (static_cast<size_t>(q_off) * num_splits + s) * num_q_heads + h;
        if (split_l[slot] > 0.0f) {
            g_m = fmaxf(g_m, split_m[slot]);
        }
    }
    float g_l = 0.0f;
    float g_acc = 0.0f;
    if (g_m > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < num_splits; ++s) {
            const size_t slot = (static_cast<size_t>(q_off) * num_splits + s) * num_q_heads + h;
            const float sl = split_l[slot];
            if (sl > 0.0f) {
                const float fac = expf(split_m[slot] - g_m);
                g_l += sl * fac;
                g_acc = fmaf(split_o[slot * kDflyHeadDim + d], fac, g_acc);
            }
        }
    }
    const float val = (g_l > 0.0f) ? (g_acc / g_l) : 0.0f;
    const size_t oidx = (static_cast<size_t>(q_off) * num_q_heads + h) * kDflyHeadDim + d;
    if (out_f32 != nullptr) out_f32[oidx] = val;
    if (out_f16 != nullptr) out_f16[oidx] = dfly_f32_to_f16(val);
    ::extensa::pdl_trigger();
}

// ---------------------------------------------------------------------------
// 4. Confidence Head Sigmoid + Greedy / Stochastic Candidate Step Sampler
//    (All arrays in __shared__ -> 0 STACK / 0 LOCAL!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 2)
dfly_confidence_and_sample_step_kernel(const int32_t* __restrict__ cand_ids,
                                       const float* __restrict__ cand_scores,
                                       uint32_t cand_count,
                                       bool scores_are_logprobs,
                                       const float* __restrict__ hidden_dev,
                                       const float* __restrict__ conf_w,
                                       float conf_bias,
                                       uint32_t hidden_size,
                                       float temperature,
                                       float top_p,
                                       float min_p,
                                       uint32_t target_top_k,
                                       uint64_t seed,
                                       int32_t sample_pos,
                                       float beta_low_h,
                                       float beta_high_h,
                                       float fixed_mult,
                                       int32_t* __restrict__ out_tok,
                                       float* __restrict__ out_prob,
                                       float* __restrict__ out_conf,
                                       DraftPosDist* __restrict__ out_dist) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_wred[8];
    __shared__ int32_t s_ids[DraftPosDist::kMaxK];
    __shared__ float s_scores[DraftPosDist::kMaxK];
    __shared__ float s_probs_nom[DraftPosDist::kMaxK];
    __shared__ float s_probs[DraftPosDist::kMaxK];
    __shared__ uint32_t s_valid_cnt;
    __shared__ float s_conf_prob;

    ::extensa::pdl_wait();

    // 1. Confidence head sigmoid(dot(conf_w, hidden) + conf_bias) if present.
    if (conf_w != nullptr && hidden_dev != nullptr && hidden_size > 0u) {
        float acc = 0.0f;
        for (uint32_t c = tid; c < hidden_size; c += 256u) {
            acc = fmaf(conf_w[c], hidden_dev[c], acc);
        }
        acc = dfly_warp_sum(acc);
        if (lane == 0u) s_wred[warp] = acc;
        __syncthreads();
        if (tid == 0u) {
            float tot = conf_bias;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wred[w];
            s_conf_prob = 1.0f / (1.0f + expf(-fminf(fmaxf(tot, -40.0f), 40.0f)));
        }
    } else if (tid == 0u) {
        s_conf_prob = -1.0f;
    }

    // 2. Load valid candidates into shared memory and sort descending (higher score, lower ID tie-break).
    const uint32_t k_in = min(cand_count, DraftPosDist::kMaxK);
    if (tid == 0u) {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < k_in; ++i) {
            const int32_t id = cand_ids[i];
            const float sc = cand_scores[i];
            if (id >= 0 && isfinite(sc) && sc > -FLT_MAX * 0.5f) {
                s_ids[n] = id;
                s_scores[n] = sc;
                ++n;
            }
        }
        if (n == 0u) {
            s_ids[0] = (k_in > 0u && cand_ids[0] >= 0) ? cand_ids[0] : 0;
            s_scores[0] = 0.0f;
            n = 1u;
        }
        for (uint32_t i = 1u; i < n; ++i) {
            const float ks = s_scores[i];
            const int32_t ki = s_ids[i];
            uint32_t j = i;
            while (j > 0u && (s_scores[j - 1u] < ks || (s_scores[j - 1u] == ks && s_ids[j - 1u] > ki))) {
                s_scores[j] = s_scores[j - 1u];
                s_ids[j] = s_ids[j - 1u];
                --j;
            }
            s_scores[j] = ks;
            s_ids[j] = ki;
        }
        if (target_top_k > 0u && target_top_k < n) {
            n = target_top_k;
        }
        s_valid_cnt = n;
    }
    __syncthreads();

    const uint32_t n = s_valid_cnt;
    const bool greedy = !(temperature > 0.0f);

    if (greedy) {
        if (tid == 0u) {
            const float max_s = s_scores[0];
            float prob = 1.0f;
            if (scores_are_logprobs) {
                prob = expf(fminf(0.0f, max_s));
            } else {
                float z = 0.0f;
                for (uint32_t i = 0u; i < n; ++i) z += expf(s_scores[i] - max_s);
                prob = (z > 0.0f) ? (1.0f / z) : 1.0f;
            }
            *out_tok = s_ids[0];
            if (out_prob != nullptr) *out_prob = prob;
            if (out_conf != nullptr) *out_conf = (s_conf_prob >= 0.0f) ? s_conf_prob : prob;
        }
        ::extensa::pdl_trigger();
        return;
    }

    // Stochastic T > 0 path (exact fixed 0.60/0.90 entropy-bucketed shaping + min_p + top_p).
    const float max_s = s_scores[0];
    const float target_t = fmaxf(temperature, 1e-4f);
    const float inv_target_t = 1.0f / target_t;

    if (tid < 64u) {
        const float ex = (tid < n) ? expf((s_scores[tid] - max_s) * inv_target_t) : 0.0f;
        if (tid < n) s_probs_nom[tid] = ex;
        const float ws = dfly_warp_sum(ex);
        if (lane == 0u) s_wred[warp] = ws;
    }
    __syncthreads();
    if (tid < 64u) {
        const float sum_nom = s_wred[0] + s_wred[1];
        const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(n));
        float h_i = 0.0f;
        if (tid < n) {
            const float pi = s_probs_nom[tid] * inv_nom;
            if (pi > 1e-7f) h_i = -pi * logf(pi);
        }
        const float wh = dfly_warp_sum(h_i);
        if (lane == 0u) s_wred[warp] = wh;
    }
    __syncthreads();
    const float H_p = s_wred[0] + s_wred[1];
    if (tid < 64u) {
        const float mult = (fixed_mult > 0.0f)
                               ? fminf(2.0f, fmaxf(0.1f, fixed_mult))
                               : fminf(1.25f, fmaxf(0.35f, (H_p < 1.2f) ? beta_low_h : beta_high_h));
        const float inv_dt = 1.0f / fmaxf(mult * target_t, 1e-4f);
        const float ex = (tid < n) ? expf((s_scores[tid] - max_s) * inv_dt) : 0.0f;
        if (tid < n) s_probs[tid] = ex;
        const float ws = dfly_warp_sum(ex);
        if (lane == 0u) s_wred[warp] = ws;
    }
    __syncthreads();
    if (tid < n) {
        const float sum_p = s_wred[0] + s_wred[1];
        const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(n));
        s_probs[tid] *= inv_sum;
    }
    __syncthreads();

    __shared__ uint32_t s_cut;
    if (tid == 0u) {
        uint32_t cut = n;
        if (min_p > 0.0f) {
            const float thr = min_p * s_probs[0];
            cut = 1u;
            while (cut < n && s_probs[cut] >= thr) ++cut;
        }
        if (top_p < 1.0f) {
            float renorm = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) renorm += s_probs[i];
            const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
            float cum = 0.0f;
            uint32_t top_cut = cut;
            for (uint32_t i = 0u; i < cut; ++i) {
                cum += s_probs[i] * inv_r;
                if (cum >= top_p) {
                    top_cut = i + 1u;
                    break;
                }
            }
            cut = top_cut;
        }
        float nsum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) nsum += s_probs[i];
        if (nsum > 0.0f) {
            const float inv_n = 1.0f / nsum;
            for (uint32_t i = 0u; i < cut; ++i) s_probs[i] *= inv_n;
        }
        s_cut = cut;

        float draw = ops::philox_u01(seed, static_cast<uint32_t>(sample_pos), ops::kPhiloxDraft);
        uint32_t pick = cut - 1u;
        for (uint32_t i = 0u; i < cut; ++i) {
            draw -= s_probs[i];
            if (draw <= 0.0f) {
                pick = i;
                break;
            }
        }
        *out_tok = s_ids[pick];
        if (out_prob != nullptr) *out_prob = s_probs[pick];
        if (out_conf != nullptr) *out_conf = (s_conf_prob >= 0.0f) ? s_conf_prob : s_probs[pick];
        if (out_dist != nullptr) {
            out_dist->count = cut;
            out_dist->raw_count = n;
            out_dist->entropy = H_p;
        }
    }
    __syncthreads();
    if (out_dist != nullptr) {
        if (tid < s_cut) {
            out_dist->ids[tid] = s_ids[tid];
            out_dist->probs[tid] = s_probs[tid];
        }
        if (tid < n) {
            out_dist->raw_ids[tid] = s_ids[tid];
            out_dist->raw_scores[tid] = s_scores[tid];
        }
    }
    ::extensa::pdl_trigger();
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------

bool convert_bf16_to_f32_row(const uint16_t* in_bf16,
                             float* out_f32,
                             uint32_t cols,
                             void* stream,
                             std::string& err) {
    if (cols == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = (cols + 255u) / 256u;
    return ::extensa::pdl_launch("dfly_bf16_to_f32", err, dfly_bf16_to_f32_kernel,
                                 dim3(grid), dim3(256u), 0, cs, in_bf16, out_f32, cols);
}

bool fill_anchor_and_mask(const uint16_t* anchor_bf16,
                          const float* mask_f32,
                          float* anchor_f32_out,
                          float* x_out,
                          uint32_t query_width,
                          uint32_t hidden_size,
                          void* stream,
                          std::string& err) {
    if (query_width == 0u || hidden_size == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = (hidden_size + 255u) / 256u;
    return ::extensa::pdl_launch("dfly_fill_anchor_and_mask", err, dfly_fill_anchor_and_mask_kernel,
                                 dim3(grid), dim3(256u), 0, cs,
                                 anchor_bf16, mask_f32, anchor_f32_out, x_out, query_width, hidden_size);
}

bool dual_rmsnorm_cat(const float* a_f32,
                      const void* b_ptr,
                      bool b_is_bf16,
                      const float* wa,
                      const float* wb,
                      float* out_f32,
                      uint16_t* out_f16,
                      uint32_t rows,
                      uint32_t hidden_size,
                      float eps,
                      void* stream,
                      std::string& err) {
    if (rows == 0u || hidden_size == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (b_is_bf16) {
        return ::extensa::pdl_launch("dfly_dual_rmsnorm_cat_bf16", err, dfly_dual_rmsnorm_cat_kernel<true>,
                                     dim3(rows, 2u), dim3(256u), 0, cs,
                                     a_f32, b_ptr, wa, wb, out_f32, out_f16, hidden_size, eps);
    }
    return ::extensa::pdl_launch("dfly_dual_rmsnorm_cat_f32", err, dfly_dual_rmsnorm_cat_kernel<false>,
                                 dim3(rows, 2u), dim3(256u), 0, cs,
                                 a_f32, b_ptr, wa, wb, out_f32, out_f16, hidden_size, eps);
}

bool mtp_fusion_apply(float* blocks,
                      const float* fused,
                      const float* gate,
                      const float* mask_gate,
                      const float* gate1,
                      const float* gate2,
                      uint32_t query_width,
                      uint32_t hidden_size,
                      DFly2FusionMode mode,
                      void* stream,
                      std::string& err) {
    if (query_width == 0u || hidden_size == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t grid = (hidden_size + 255u) / 256u;
    return ::extensa::pdl_launch("dfly_mtp_fusion_apply", err, dfly_mtp_fusion_apply_kernel,
                                 dim3(grid), dim3(256u), 0, cs,
                                 blocks, fused, gate, mask_gate, gate1, gate2,
                                 query_width, hidden_size, static_cast<uint32_t>(mode));
}

bool residual_add_rmsnorm(float* x_inout,
                          const float* delta,
                          const float* ln_w,
                          float* out_f32,
                          uint16_t* out_f16,
                          uint32_t rows,
                          uint32_t hidden_size,
                          float eps,
                          void* stream,
                          std::string& err) {
    if (rows == 0u || hidden_size == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    if (ln_w == nullptr) {
        const uint32_t total = rows * hidden_size;
        const uint32_t grid = (total + 255u) / 256u;
        return ::extensa::pdl_launch("dfly_residual_add_only", err, dfly_residual_add_only_kernel,
                                     dim3(grid), dim3(256u), 0, cs,
                                     x_inout, delta, out_f32, out_f16, total);
    }
    return ::extensa::pdl_launch("dfly_residual_add_rmsnorm", err, dfly_residual_add_rmsnorm_kernel,
                                 dim3(rows), dim3(256u), 0, cs,
                                 x_inout, delta, ln_w, out_f32, out_f16, hidden_size, eps);
}

uint64_t dual_source_mqa_splitk_workspace_bytes(uint32_t max_query_width,
                                                uint32_t num_q_heads,
                                                uint32_t max_splits) {
    if (max_splits <= 1u || max_query_width == 0u || num_q_heads == 0u) return 0ull;
    const uint64_t slots = static_cast<uint64_t>(max_query_width) * max_splits * num_q_heads;
    const uint64_t o_bytes = (slots * kDflyHeadDim * sizeof(float) + 255ull) & ~255ull;
    const uint64_t ml_bytes = (slots * sizeof(float) + 255ull) & ~255ull;
    return o_bytes + 2ull * ml_bytes;
}

bool dual_source_mqa_nope(const float* q_dev,
                          const DsaKvView& target_kv,
                          const int32_t* selected_snap_dev,
                          const float* draft_k_dev,
                          const float* draft_v_dev,
                          float* out_f32_dev,
                          uint16_t* out_f16_dev,
                          uint32_t query_width,
                          uint32_t num_q_heads,
                          uint32_t ctx_len,
                          uint32_t target_index_topk,
                          uint32_t local_window,
                          bool is_sparse,
                          float softmax_scale,
                          void* splitk_ws_dev,
                          uint32_t max_splits,
                          void* stream,
                          std::string& err) {
    if (query_width == 0u || num_q_heads == 0u) return true;
    if (target_kv.format == DsaKvFormat::Fp8_528_Split && target_kv.pages == nullptr &&
        target_kv.split_scale_offset_bytes == 0ull && ctx_len > 0u) {
        err = "dfly2 dual_source_mqa_nope: Fp8_528_Split contiguous view requires split_scale_offset_bytes > 0";
        return false;
    }
    if (is_sparse && ctx_len > 0u && selected_snap_dev == nullptr) {
        err = "dfly2 dual_source_mqa_nope: sparse mode requires selected_snap_dev";
        return false;
    }

    const uint32_t window_start = (local_window < ctx_len) ? (ctx_len - local_window) : 0u;
    const uint32_t n_ctx = is_sparse ? (target_index_topk + (ctx_len - window_start)) : ctx_len;
    uint32_t splits = 1u;
    if (splitk_ws_dev != nullptr && max_splits > 1u && n_ctx > 128u) {
        splits = (n_ctx >= 1024u) ? max_splits : std::min<uint32_t>(max_splits, 4u);
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t h_groups = (num_q_heads + 15u) / 16u;
    const bool is_bf16 = (target_kv.format == DsaKvFormat::Bf16_1024);

    float* split_o = nullptr;
    float* split_m = nullptr;
    float* split_l = nullptr;
    if (splits > 1u) {
        auto* base = static_cast<uint8_t*>(splitk_ws_dev);
        const uint64_t slots = static_cast<uint64_t>(query_width) * splits * num_q_heads;
        const uint64_t o_bytes = (slots * kDflyHeadDim * sizeof(float) + 255ull) & ~255ull;
        const uint64_t ml_bytes = (slots * sizeof(float) + 255ull) & ~255ull;
        split_o = reinterpret_cast<float*>(base);
        split_m = reinterpret_cast<float*>(base + o_bytes);
        split_l = reinterpret_cast<float*>(base + o_bytes + ml_bytes);
    }

    auto dispatch = [&](auto bf16_tag, auto sparse_tag, auto split_tag) -> bool {
        constexpr bool kBf16 = decltype(bf16_tag)::value;
        constexpr bool kSparse = decltype(sparse_tag)::value;
        constexpr bool kSplit = decltype(split_tag)::value;
        return ::extensa::pdl_launch(
            "dfly_dual_source_mqa", err, dfly_dual_source_mqa_kernel<kBf16, kSparse, kSplit>,
            dim3(splits, query_width, h_groups), dim3(512u), 0, cs,
            q_dev, target_kv, selected_snap_dev, draft_k_dev, draft_v_dev,
            out_f32_dev, out_f16_dev, split_o, split_m, split_l,
            query_width, num_q_heads, ctx_len, target_index_topk, local_window, splits, softmax_scale);
    };

    bool ok = false;
    if (is_bf16) {
        if (is_sparse) {
            ok = (splits > 1u) ? dispatch(std::true_type{}, std::true_type{}, std::true_type{})
                               : dispatch(std::true_type{}, std::true_type{}, std::false_type{});
        } else {
            ok = (splits > 1u) ? dispatch(std::true_type{}, std::false_type{}, std::true_type{})
                               : dispatch(std::true_type{}, std::false_type{}, std::false_type{});
        }
    } else {
        if (is_sparse) {
            ok = (splits > 1u) ? dispatch(std::false_type{}, std::true_type{}, std::true_type{})
                               : dispatch(std::false_type{}, std::true_type{}, std::false_type{});
        } else {
            ok = (splits > 1u) ? dispatch(std::false_type{}, std::false_type{}, std::true_type{})
                               : dispatch(std::false_type{}, std::false_type{}, std::false_type{});
        }
    }
    if (!ok) return false;

    if (splits > 1u) {
        return ::extensa::pdl_launch("dfly_dual_source_mqa_reduce", err, dfly_dual_source_mqa_reduce_kernel,
                                     dim3(num_q_heads, query_width), dim3(256u), 0, cs,
                                     split_o, split_m, split_l, out_f32_dev, out_f16_dev, num_q_heads, splits);
    }
    return true;
}

bool confidence_and_sample_step(const int32_t* cand_ids_dev,
                                const float* cand_scores_dev,
                                uint32_t cand_count,
                                bool scores_are_logprobs,
                                const float* hidden_dev,
                                const float* conf_w_dev,
                                float conf_bias,
                                uint32_t hidden_size,
                                float temperature,
                                float top_p,
                                float min_p,
                                uint32_t target_top_k,
                                uint64_t seed,
                                int32_t sample_pos,
                                float beta_low_h,
                                float beta_high_h,
                                float fixed_mult,
                                int32_t* out_tok_dev,
                                float* out_prob_dev,
                                float* out_conf_dev,
                                DraftPosDist* out_dist_dev,
                                void* stream,
                                std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    return ::extensa::pdl_launch(
        "dfly_confidence_and_sample_step", err, dfly_confidence_and_sample_step_kernel,
        dim3(1u), dim3(256u), 0, cs,
        cand_ids_dev, cand_scores_dev, cand_count, scores_are_logprobs,
        hidden_dev, conf_w_dev, conf_bias, hidden_size,
        temperature, top_p, min_p, target_top_k, seed, sample_pos,
        beta_low_h, beta_high_h, fixed_mult, out_tok_dev, out_prob_dev, out_conf_dev, out_dist_dev);
}

}  // namespace extensa::kit::dfly2_ops
