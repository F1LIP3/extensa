// Module: Mistral 5 DSA Sparse-MQA & Direct 4/8-Head FP8 Lightning Indexer CUDA kernels.
// Header: include/extensa/models/mistral5/ops_dsa.hpp
// Exact math & layouts:
//   - Direct H_idx = 4 (Nano) / 8 (Flash) FP8 Lightning Indexer (d_idx = 128, eps = 1e-6) — NO 32-head padding!
//   - Standard LayerNorm WITH bias (NOT RMSNorm!) on q_input_norm(x) and k_norm(W_k x).
//   - Upward power-of-two FP8 E4M3 quantization (block 128, amax_floor = 1e-10 indexer / 0.0 KV):
//       bits = (__float_as_uint(__fdiv_rn(fmaxf(amax, floor), 448.0f)) + 0x007FFFFFu) & 0x7F800000u;
//   - Indexer K storage = 132 B/tok ([K_e4m3(128) | f32_scale]).
//   - Scoring: w_tilde = w_raw * s(q_idx) * rsqrt(128 * H_idx),
//              I_{t,s} = s(k_idx_s) * sum_h w_tilde_h * ReLU(dot(q_fp8_h, k_fp8_s)).
//   - L <= topk (2048): skip indexer Q scoring & run dense causal MQA (still append indexer K!).
//   - L > topk: deterministic (score, ~idx) tie-breaking top-K causal selection + logical-position sort,
//     64-bit offsets throughout for 1M context.
//   - Sparse-MQA Attention (H_q = 16/32, H_kv = 1, d = 256, NoPE):
//       * Main FP8 KV (fp8_ds_mla = 528 B/tok: [K0(128)|K1(128)|V0(128)|V1(128)|4*f32_pow2])
//       * BF16 KV option (1,024 B/tok, for mtp.dsa.fp8_kv_cache = false & prefill gather crossover)
//       * Factored 4-pow2-scale 128-wide dots, low-batch split-K decode, direct-FP8 & BF16-TC prefill.
// Targets: sm_61, sm_75, sm_86, sm_89, sm_120a.

#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {
namespace {

constexpr uint32_t kMaxRegChunksLn = 12u;  // covers dim<=3072 @ 256T & dim<=6144 @ 512T with 0-stack regs
constexpr uint32_t kMaxIdxHeads = 16u;
constexpr uint32_t kRadixRegCacheMaxSeq = 4096u;  // 16 keys/thread * 256 threads
constexpr uint32_t kSelectTileKeys = 4096u;       // keys per CTA of the tiled selector (16 per thread)
constexpr uint32_t kSelectBins = 4096u;           // top 12 order-key bits: sign, exponent, 3 mantissa bits
constexpr uint32_t kSelectBinShift = 20u;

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

__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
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

template <bool IsBf16>
__device__ __forceinline__ void store_elem(void* ptr, uint64_t idx, float val) {
    if constexpr (IsBf16) {
        reinterpret_cast<uint16_t*>(ptr)[idx] = f32_to_bf16(val);
    } else {
        reinterpret_cast<float*>(ptr)[idx] = val;
    }
}

__device__ __forceinline__ float4 fp8x4_to_f32x4(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return make_float4(
        ::extensa::ops::fp8_e4m3_to_f32_fast(u & 0xFFu),
        ::extensa::ops::fp8_e4m3_to_f32_fast((u >> 8) & 0xFFu),
        ::extensa::ops::fp8_e4m3_to_f32_fast((u >> 16) & 0xFFu),
        ::extensa::ops::fp8_e4m3_to_f32_fast((u >> 24) & 0xFFu));
#else
    const __half2_raw h0 = ::extensa::ops::fp8x2_e4m3_to_halfraw2(static_cast<uint16_t>(u & 0xFFFFu));
    const __half2_raw h1 = ::extensa::ops::fp8x2_e4m3_to_halfraw2(static_cast<uint16_t>(u >> 16));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    return make_float4(f0.x, f0.y, f1.x, f1.y);
#endif
}

// Exact upward power-of-two FP8 E4M3 block scale & exact power-of-two reciprocal.
// Uses __fdiv_rn so exact powers of 2 * 448.0f never suffer 1-ULP mantissa bump under --use_fast_math.
__device__ __forceinline__ void upward_pow2_fp8_scale(float amax,
                                                      float floor_val,
                                                      float& out_scale,
                                                      float& out_inv_scale) {
    const float ratio = __fdiv_rn(fmaxf(amax, floor_val), 448.0f);
    uint32_t bits = (__float_as_uint(ratio) + 0x007FFFFFu) & 0x7F800000u;
    if (bits > (254u << 23)) bits = (254u << 23);
    out_scale = __uint_as_float(bits);
    out_inv_scale = (bits == 0u) ? 0.0f : __uint_as_float((254u << 23) - bits);
}

__device__ __forceinline__ uint8_t quantize_f32_to_fp8_e4m3(float v, float inv_scale) {
    const float qv = fminf(fmaxf(v * inv_scale, -448.0f), 448.0f);
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(qv, __NV_SATFINITE, __NV_E4M3));
}

// Warp-level per-32 MXFP8 activation quantization (for fused q_input_norm -> MXFP8 wq_b).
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
        out.fp8_out[row_elem_base + d] = quantize_f32_to_fp8_e4m3(val, inv_scale);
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

// 64-bit-safe KV row address helpers (supports 1M+ context in both contiguous & paged layouts).
__device__ __forceinline__ DsaIdxKRow* idx_kv_row_rw(const DsaIdxKvView& v, uint64_t pos) {
    if (v.pages != nullptr) {
        const uint64_t pg_id = pos >> v.page_shift;
        const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
        uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
        return reinterpret_cast<DsaIdxKRow*>(base + loc * sizeof(DsaIdxKRow));
    }
    return reinterpret_cast<DsaIdxKRow*>(v.contiguous + pos * sizeof(DsaIdxKRow));
}

__device__ __forceinline__ const DsaIdxKRow* idx_kv_row_ro(const DsaIdxKvView& v, uint64_t pos) {
    return idx_kv_row_rw(v, pos);
}

__device__ __forceinline__ DsaFp8KvRow* kv_fp8_row_rw(const DsaKvView& v, uint64_t pos) {
    if (v.pages != nullptr) {
        const uint64_t pg_id = pos >> v.page_shift;
        const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
        uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
        return reinterpret_cast<DsaFp8KvRow*>(base + loc * sizeof(DsaFp8KvRow));
    }
    return reinterpret_cast<DsaFp8KvRow*>(v.contiguous + pos * sizeof(DsaFp8KvRow));
}

__device__ __forceinline__ const DsaFp8KvRow* kv_fp8_row_ro(const DsaKvView& v, uint64_t pos) {
    return kv_fp8_row_rw(v, pos);
}

__device__ __forceinline__ DsaBf16KvRow* kv_bf16_row_rw(const DsaKvView& v, uint64_t pos) {
    if (v.pages != nullptr) {
        const uint64_t pg_id = pos >> v.page_shift;
        const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
        uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
        return reinterpret_cast<DsaBf16KvRow*>(base + loc * sizeof(DsaBf16KvRow));
    }
    return reinterpret_cast<DsaBf16KvRow*>(v.contiguous + pos * sizeof(DsaBf16KvRow));
}

__device__ __forceinline__ const DsaBf16KvRow* kv_bf16_row_ro(const DsaKvView& v, uint64_t pos) {
    return kv_bf16_row_rw(v, pos);
}

// Pure integer-bit order-preserving IEEE-754 f32 -> uint32 key (immune to --use_fast_math NaN/FTZ).
// -0.0f canonicalizes to +0.0f; NaN maps to 0u (strictly below -inf).
__device__ __forceinline__ uint32_t f32_to_order_key(float s) {
    uint32_t b = __float_as_uint(s);
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ uint32_t block_exclusive_scan_bool_256(bool flag,
                                                                  uint32_t wid,
                                                                  uint32_t lane,
                                                                  uint32_t* s_warp_tot,
                                                                  uint32_t& out_total) {
    const uint32_t mask = __ballot_sync(0xffffffffu, flag);
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint32_t intra = static_cast<uint32_t>(__popc(mask & lane_mask));
    if (lane == 0u) s_warp_tot[wid] = static_cast<uint32_t>(__popc(mask));
    __syncthreads();
    uint32_t warp_off = 0u;
    uint32_t tot = 0u;
#pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) {
        if (w < wid) warp_off += s_warp_tot[w];
        tot += s_warp_tot[w];
    }
    __syncthreads();
    out_total = tot;
    return warp_off + intra;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_bf16(float& d0,
                                                  float& d1,
                                                  float& d2,
                                                  float& d3,
                                                  uint32_t a0,
                                                  uint32_t a1,
                                                  uint32_t a2,
                                                  uint32_t a3,
                                                  uint32_t b0,
                                                  uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

inline bool check_launch(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// ============================================================================
// 1. Standard LayerNorm with weight & bias (q_input_norm) + optional MXFP8 quant
// ============================================================================
template <bool XBf16, uint32_t BlockThreads>
__global__ void __launch_bounds__(BlockThreads, (BlockThreads == 256u) ? 2 : 1)
dsa_layernorm_kernel(const void* __restrict__ x_in,
                     const float* __restrict__ gamma,
                     const float* __restrict__ beta,
                     uint16_t* __restrict__ out_bf16,
                     float* __restrict__ out_f32,
                     uint32_t dim,
                     float eps,
                     WideResFp8QuantOut fp8_out) {
    constexpr uint32_t kNumWarps = BlockThreads >> 5;
    const uint64_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t row_base = b * dim;
    const uint32_t n_chunks = (dim + BlockThreads - 1u) / BlockThreads;
    __shared__ float s_red[kNumWarps];
    ::extensa::pdl_wait();

    if (n_chunks <= kMaxRegChunksLn) {
        float reg_x[kMaxRegChunksLn];
        float sum = 0.0f;
#pragma unroll
        for (uint32_t c = 0u; c < kMaxRegChunksLn; ++c) {
            float xv = 0.0f;
            if (c < n_chunks) {
                const uint32_t d = (c * kNumWarps + wid) * 32u + lane;
                if (d < dim) xv = load_elem<XBf16>(x_in, row_base + d);
            }
            reg_x[c] = xv;
            sum += xv;
        }
        sum = warp_sum(sum);
        if (lane == 0u) s_red[wid] = sum;
        __syncthreads();
        float tot_sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) tot_sum += s_red[w];
        const float mean = tot_sum / static_cast<float>(dim);

        float var_sum = 0.0f;
#pragma unroll
        for (uint32_t c = 0u; c < kMaxRegChunksLn; ++c) {
            if (c < n_chunks) {
                const uint32_t d = (c * kNumWarps + wid) * 32u + lane;
                if (d < dim) {
                    const float diff = reg_x[c] - mean;
                    reg_x[c] = diff;
                    var_sum = fmaf(diff, diff, var_sum);
                }
            }
        }
        var_sum = warp_sum(var_sum);
        if (lane == 0u) s_red[wid] = var_sum;
        __syncthreads();
        float tot_var = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) tot_var += s_red[w];
        const float inv_std = rsqrtf(tot_var / static_cast<float>(dim) + eps);

        const bool do_fp8 = (fp8_out.fp8_out != nullptr);
#pragma unroll
        for (uint32_t c = 0u; c < kMaxRegChunksLn; ++c) {
            if (c < n_chunks) {
                const uint32_t g = c * kNumWarps + wid;
                const uint32_t d = g * 32u + lane;
                const bool active = (d < dim);
                float y = 0.0f;
                if (active) {
                    const float gw = (gamma != nullptr) ? gamma[d] : 1.0f;
                    const float bw = (beta != nullptr) ? beta[d] : 0.0f;
                    y = fmaf(reg_x[c] * inv_std, gw, bw);
                    if (out_bf16 != nullptr) out_bf16[row_base + d] = f32_to_bf16(y);
                    if (out_f32 != nullptr) out_f32[row_base + d] = y;
                }
                if (do_fp8) {
                    quantize_warp32_mxfp8(y, active, b + fp8_out.row_offset, g, dim, d, row_base, fp8_out);
                }
            }
        }
    } else {
        float sum = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t d = (c * kNumWarps + wid) * 32u + lane;
            if (d < dim) sum += load_elem<XBf16>(x_in, row_base + d);
        }
        sum = warp_sum(sum);
        if (lane == 0u) s_red[wid] = sum;
        __syncthreads();
        float tot_sum = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) tot_sum += s_red[w];
        const float mean = tot_sum / static_cast<float>(dim);

        float var_sum = 0.0f;
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t d = (c * kNumWarps + wid) * 32u + lane;
            if (d < dim) {
                const float diff = load_elem<XBf16>(x_in, row_base + d) - mean;
                var_sum = fmaf(diff, diff, var_sum);
            }
        }
        var_sum = warp_sum(var_sum);
        if (lane == 0u) s_red[wid] = var_sum;
        __syncthreads();
        float tot_var = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kNumWarps; ++w) tot_var += s_red[w];
        const float inv_std = rsqrtf(tot_var / static_cast<float>(dim) + eps);

        const bool do_fp8 = (fp8_out.fp8_out != nullptr);
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint32_t g = c * kNumWarps + wid;
            const uint32_t d = g * 32u + lane;
            const bool active = (d < dim);
            float y = 0.0f;
            if (active) {
                const float diff = load_elem<XBf16>(x_in, row_base + d) - mean;
                const float gw = (gamma != nullptr) ? gamma[d] : 1.0f;
                const float bw = (beta != nullptr) ? beta[d] : 0.0f;
                y = fmaf(diff * inv_std, gw, bw);
                if (out_bf16 != nullptr) out_bf16[row_base + d] = f32_to_bf16(y);
                if (out_f32 != nullptr) out_f32[row_base + d] = y;
            }
            if (do_fp8) {
                quantize_warp32_mxfp8(y, active, b + fp8_out.row_offset, g, dim, d, row_base, fp8_out);
            }
        }
    }
    ::extensa::pdl_trigger();
}

// ============================================================================
// 2. Exact FP32-accumulated indexer weights_proj (narrow [H_idx, dim] GEMV/GEMM)
// ============================================================================
template <bool XBf16>
__global__ void dsa_indexer_weights_proj_f32_kernel(const void* __restrict__ x_in,
                                                    const uint16_t* __restrict__ w_bf16,
                                                    float* __restrict__ w_raw_out,
                                                    uint32_t dim,
                                                    uint32_t h_idx) {
    const uint32_t h = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t x_base = b * dim;
    const uint64_t w_base = static_cast<uint64_t>(h) * dim;

    float acc = 0.0f;
    for (uint32_t d = tid; d < dim; d += 256u) {
        acc = fmaf(load_elem<XBf16>(x_in, x_base + d), bf16_to_f32(w_bf16[w_base + d]), acc);
    }
    acc = warp_sum(acc);
    __shared__ float s_w[8];
    if (lane == 0u) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_w[w];
        w_raw_out[b * h_idx + h] = tot;
    }
}

// ============================================================================
// 3. Indexer K Append: LayerNorm(with bias) -> upward pow2 FP8 (132 B/tok)
// ============================================================================
template <bool KBf16>
__global__ void dsa_indexer_append_k_kernel(const void* __restrict__ k_raw,
                                            const float* __restrict__ k_norm_w,
                                            const float* __restrict__ k_norm_b,
                                            DsaIdxKvView idx_kv,
                                            uint64_t base_pos,
                                            float eps) {
    const uint64_t t = blockIdx.x;
    const uint32_t d = threadIdx.x;  // 0..127
    const uint32_t wid = d >> 5;     // 0..3
    const uint32_t lane = d & 31u;
    __shared__ float s_red[4];
    ::extensa::pdl_wait();

    const float x = load_elem<KBf16>(k_raw, t * kDsaIdxHeadDim + d);
    float s = warp_sum(x);
    if (lane == 0u) s_red[wid] = s;
    __syncthreads();
    const float mean = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);

    const float xc = x - mean;
    float vs = warp_sum(xc * xc);
    if (lane == 0u) s_red[wid] = vs;
    __syncthreads();
    const float var = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f);
    const float inv_std = rsqrtf(var + eps);

    const float gw = (k_norm_w != nullptr) ? k_norm_w[d] : 1.0f;
    const float bw = (k_norm_b != nullptr) ? k_norm_b[d] : 0.0f;
    const float y = fmaf(xc * inv_std, gw, bw);

    float am = warp_max(fabsf(y));
    if (lane == 0u) s_red[wid] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

    float scale, inv_scale;
    upward_pow2_fp8_scale(amax, kDsaIdxAmaxFloor, scale, inv_scale);

    DsaIdxKRow* row = idx_kv_row_rw(idx_kv, base_pos + t);
    row->k_fp8[d] = quantize_f32_to_fp8_e4m3(y, inv_scale);
    if (d == 0u) row->scale = scale;
    ::extensa::pdl_trigger();
}

// ============================================================================
// 4. Indexer Q Prep: upward pow2 FP8 + w_tilde = w_raw * s(q) * rsqrt(128 * H_idx)
// ============================================================================
template <bool QBf16>
__global__ void dsa_indexer_prep_q_kernel(const void* __restrict__ q_raw,
                                          const float* __restrict__ w_raw,
                                          uint8_t* __restrict__ q_fp8_out,
                                          float* __restrict__ w_tilde_out,
                                          uint32_t h_idx) {
    const uint32_t h = blockIdx.x;
    const uint64_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;  // 0..127
    const uint32_t wid = d >> 5;
    const uint32_t lane = d & 31u;
    __shared__ float s_red[4];
    ::extensa::pdl_wait();

    const uint64_t qh_idx = t * h_idx + h;
    const float x = load_elem<QBf16>(q_raw, qh_idx * kDsaIdxHeadDim + d);
    float am = warp_max(fabsf(x));
    if (lane == 0u) s_red[wid] = am;
    __syncthreads();
    const float amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));

    float scale, inv_scale;
    upward_pow2_fp8_scale(amax, kDsaIdxAmaxFloor, scale, inv_scale);

    q_fp8_out[qh_idx * kDsaIdxHeadDim + d] = quantize_f32_to_fp8_e4m3(x, inv_scale);
    if (d == 0u) {
        const float norm_factor = rsqrtf(static_cast<float>(kDsaIdxHeadDim * h_idx));
        w_tilde_out[qh_idx] = w_raw[qh_idx] * scale * norm_factor;
    }
    ::extensa::pdl_trigger();
}

// ============================================================================
// 5. Direct H_idx=4/8 FP8 Lightning Indexer Scoring (NO 32-head padding!)
// ============================================================================
template <uint32_t QTile, uint32_t HConst>
__global__ void __launch_bounds__(256, 3)
dsa_indexer_score_fp8_kernel(const uint8_t* __restrict__ q_fp8,
                             const float* __restrict__ w_tilde,
                             DsaIdxKvView idx_kv,
                             float* __restrict__ scores_out,
                             uint64_t scores_stride,
                             uint64_t base_pos,
                             uint32_t batch,
                             uint32_t h_idx_arg,
                             uint32_t topk) {
    constexpr uint32_t kMaxH = (HConst > 0u) ? HConst : kMaxIdxHeads;
    const uint32_t h_idx = (HConst > 0u) ? HConst : h_idx_arg;
    const uint32_t q_base = blockIdx.y * QTile;
    const uint32_t local_batch = (q_base < batch) ? min(QTile, batch - q_base) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_q[QTile][kMaxH][32];
    __shared__ float s_w[QTile][kMaxH];
    __shared__ uint64_t s_seq_len[QTile];
    __shared__ uint32_t s_any_active;

    ::extensa::pdl_wait();
    if (local_batch == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    if (tid == 0u) s_any_active = 0u;
    __syncthreads();

    if (tid < local_batch) {
        const uint64_t sl = base_pos + static_cast<uint64_t>(q_base + tid) + 1ull;
        s_seq_len[tid] = sl;
        if (sl > static_cast<uint64_t>(topk)) atomicOr(&s_any_active, 1u);
    }
    const uint32_t total_qh = local_batch * h_idx;
    if (tid < total_qh) {
        const uint32_t qb = tid / h_idx;
        const uint32_t h = tid - qb * h_idx;
        s_w[qb][h] = w_tilde[static_cast<uint64_t>(q_base + qb) * h_idx + h];
    }
    // Load Q FP8 (32 uint32 words = 128 bytes per (qb, h))
    const uint32_t total_q_words = total_qh * 32u;
    for (uint32_t i = tid; i < total_q_words; i += 256u) {
        const uint32_t word = i & 31u;
        const uint32_t qh = i >> 5;
        const uint32_t qb = qh / h_idx;
        const uint32_t h = qh - qb * h_idx;
        const uint64_t src_off = (static_cast<uint64_t>(q_base + qb) * h_idx + h) * 128ull + word * 4ull;
        s_q[qb][h][word] = *reinterpret_cast<const uint32_t*>(q_fp8 + src_off);
    }
    __syncthreads();

    if (s_any_active == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint64_t max_seq = base_pos + static_cast<uint64_t>(q_base + local_batch);
    const uint64_t key_stride = static_cast<uint64_t>(gridDim.x) * 8ull;

    for (uint64_t s = static_cast<uint64_t>(blockIdx.x) * 8ull + wid; s < max_seq; s += key_stride) {
        const DsaIdxKRow* krow = idx_kv_row_ro(idx_kv, s);
        const uint32_t k_u32 = reinterpret_cast<const uint32_t*>(krow->k_fp8)[lane];
        const float k_sc = (lane == 0u) ? krow->scale : 0.0f;
        const float4 kf = fp8x4_to_f32x4(k_u32);

        for (uint32_t qb = 0u; qb < local_batch; ++qb) {
            const uint64_t sl = s_seq_len[qb];
            if (sl <= static_cast<uint64_t>(topk) || s >= sl) continue;

            float sum_h = 0.0f;
            if constexpr (HConst == 4u) {
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const float4 qf = fp8x4_to_f32x4(s_q[qb][h][lane]);
                    float dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, fmaf(qf.z, kf.z, qf.w * kf.w)));
                    dot = warp_sum(dot);
                    if (lane == 0u) sum_h = fmaf(s_w[qb][h], fmaxf(dot, 0.0f), sum_h);
                }
            } else if constexpr (HConst == 8u) {
#pragma unroll
                for (uint32_t h = 0u; h < 8u; ++h) {
                    const float4 qf = fp8x4_to_f32x4(s_q[qb][h][lane]);
                    float dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, fmaf(qf.z, kf.z, qf.w * kf.w)));
                    dot = warp_sum(dot);
                    if (lane == 0u) sum_h = fmaf(s_w[qb][h], fmaxf(dot, 0.0f), sum_h);
                }
            } else {
                for (uint32_t h = 0u; h < h_idx; ++h) {
                    const float4 qf = fp8x4_to_f32x4(s_q[qb][h][lane]);
                    float dot = fmaf(qf.x, kf.x, fmaf(qf.y, kf.y, fmaf(qf.z, kf.z, qf.w * kf.w)));
                    dot = warp_sum(dot);
                    if (lane == 0u) sum_h = fmaf(s_w[qb][h], fmaxf(dot, 0.0f), sum_h);
                }
            }
            if (lane == 0u) {
                scores_out[static_cast<uint64_t>(q_base + qb) * scores_stride + s] = k_sc * sum_h;
            }
        }
    }
    ::extensa::pdl_trigger();
}

// ============================================================================
// 6. Deterministic (score, ~idx) Top-K Causal Selector + Ascending Position Sort
// ============================================================================
// Tiled prefilter for one long row. Pass 1: every tile histograms its keys and stores how many reach each bin.
__global__ void __launch_bounds__(256)
dsa_select_hist_kernel(const float* __restrict__ scores,
                       uint64_t seq_len,
                       uint32_t* __restrict__ global_hist,
                       uint32_t* __restrict__ tile_reach) {
    __shared__ uint32_t s_hist[kSelectBins];
    __shared__ uint32_t s_sum[256];
    const uint32_t tid = threadIdx.x;
    constexpr uint32_t kPer = kSelectBins / 256u;
    for (uint32_t i = 0u; i < kPer; ++i) s_hist[tid * kPer + i] = 0u;
    __syncthreads();
    const uint64_t base = static_cast<uint64_t>(blockIdx.x) * kSelectTileKeys;
    for (uint32_t i = 0u; i < kSelectTileKeys / 256u; ++i) {
        const uint64_t pos = base + i * 256u + tid;
        if (pos < seq_len) atomicAdd(&s_hist[f32_to_order_key(scores[pos]) >> kSelectBinShift], 1u);
    }
    __syncthreads();
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < kPer; ++i) sum += s_hist[tid * kPer + i];
    s_sum[tid] = sum;
    __syncthreads();
    uint32_t reach = 0u;
    for (uint32_t t = tid + 1u; t < 256u; ++t) reach += s_sum[t];
    uint32_t* out = tile_reach + static_cast<size_t>(blockIdx.x) * kSelectBins;
    for (uint32_t i = kPer; i-- > 0u;) {
        const uint32_t bin = tid * kPer + i;
        const uint32_t c = s_hist[bin];
        if (c != 0u) atomicAdd(global_hist + bin, c);
        reach += c;
        out[bin] = reach;
    }
}

// Pass 2: keep every key at or above the bin holding the k-th largest, packed in position order.
__global__ void __launch_bounds__(256)
dsa_select_compact_kernel(const float* __restrict__ scores,
                          uint64_t seq_len,
                          uint32_t topk,
                          const uint32_t* __restrict__ global_hist,
                          const uint32_t* __restrict__ tile_reach,
                          float* __restrict__ cand_scores,
                          int32_t* __restrict__ cand_pos,
                          uint32_t* __restrict__ cand_count) {
    __shared__ uint32_t s_sum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ uint32_t s_cut;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kPer = kSelectBins / 256u;
    uint32_t sum = 0u;
    for (uint32_t i = 0u; i < kPer; ++i) sum += global_hist[tid * kPer + i];
    s_sum[tid] = sum;
    if (tid == 0u) s_cut = 0u;
    __syncthreads();
    uint32_t reach = 0u;
    for (uint32_t t = tid + 1u; t < 256u; ++t) reach += s_sum[t];
    if (reach < topk && reach + sum >= topk) {
        uint32_t bin = tid * kPer + kPer;
        while (reach < topk) reach += global_hist[--bin];
        s_cut = bin;
    }
    __syncthreads();
    const uint32_t cut = s_cut;
    uint32_t before = 0u;
    for (uint32_t t = tid; t < blockIdx.x; t += 256u) before += tile_reach[static_cast<size_t>(t) * kSelectBins + cut];
    s_sum[tid] = before;
    __syncthreads();
    uint32_t off = 0u;
    for (uint32_t t = 0u; t < 256u; ++t) off += s_sum[t];
    const uint64_t base = static_cast<uint64_t>(blockIdx.x) * kSelectTileKeys;
    for (uint32_t i = 0u; i < kSelectTileKeys / 256u; ++i) {
        const uint64_t pos = base + i * 256u + tid;
        const float v = (pos < seq_len) ? scores[pos] : 0.0f;
        const bool take = pos < seq_len && (f32_to_order_key(v) >> kSelectBinShift) >= cut;
        uint32_t taken = 0u;
        const uint32_t rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, taken);
        if (take) {
            cand_scores[off + rank] = v;
            cand_pos[off + rank] = static_cast<int32_t>(pos);
        }
        off += taken;
    }
    if (tid == 0u && blockIdx.x + 1u == gridDim.x) *cand_count = off;
}

// With a candidate list, row 0 holds *cand_count packed scores and cand_pos maps them back to positions.
__global__ void __launch_bounds__(256, 4)
dsa_indexer_topk_select_kernel(const float* __restrict__ scores_all,
                               uint64_t scores_stride,
                               int32_t* __restrict__ out_indices_all,
                               uint64_t base_pos,
                               uint32_t topk,
                               const uint32_t* __restrict__ cand_count,
                               const int32_t* __restrict__ cand_pos) {
    const uint64_t t = blockIdx.x;
    const uint64_t seq_len = cand_count ? *cand_count : base_pos + t + 1ull;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;

    ::extensa::pdl_wait();
    if ((!cand_count && seq_len <= static_cast<uint64_t>(topk)) || topk == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    const float* scores = scores_all + t * scores_stride;
    int32_t* out_idx = out_indices_all + t * static_cast<uint64_t>(topk);

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[16];

    uint32_t prefix = 0u;
    uint32_t rem_need = topk;
    bool exact_done = false;

    if (seq_len <= kRadixRegCacheMaxSeq) {
        constexpr uint32_t kMaxChunks = kRadixRegCacheMaxSeq / 256u;
        uint32_t reg_k[kMaxChunks];
        const uint32_t n_seq = static_cast<uint32_t>(seq_len);
        const uint32_t n_chunks = (n_seq + 255u) >> 8;

#pragma unroll
        for (uint32_t ci = 0u; ci < kMaxChunks; ++ci) {
            const uint32_t pos = ci * 256u + tid;
            reg_k[ci] = (ci < n_chunks && pos < n_seq) ? f32_to_order_key(scores[pos]) : 0u;
        }

        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
            s_hist[tid] = 0u;
            __syncthreads();
#pragma unroll
            for (uint32_t ci = 0u; ci < kMaxChunks; ++ci) {
                if (ci < n_chunks) {
                    const uint32_t pos = ci * 256u + tid;
                    const uint32_t k = reg_k[ci];
                    const bool active = (pos < n_seq) && ((k & mask) == prefix);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
                    if (active) {
                        const uint32_t bin = (k >> shift) & 0xFFu;
                        const uint32_t peers = __match_any_sync(active_mask, bin);
                        if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
                            atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                        }
                    }
#else
                    if (active) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
#endif
                }
            }
            __syncthreads();

            // 256-thread parallel descending prefix scan across 256 bins.
            const uint32_t b_rev = 255u - tid;
            const uint32_t cnt = s_hist[b_rev];
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= static_cast<uint32_t>(off)) scan += up;
            }
            if (lane == 31u) s_meta[wid] = scan;
            if (tid == 0u) {
                s_meta[8] = 0u;
                s_meta[9] = 0u;
                s_meta[10] = 0u;
            }
            __syncthreads();
            uint32_t warp_off = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) warp_off += s_meta[w];
            }
            const uint32_t incl = warp_off + scan;
            const uint32_t excl = incl - cnt;
            if (excl < rem_need && incl >= rem_need) {
                s_meta[8] = b_rev;
                s_meta[9] = rem_need - excl;
                s_meta[10] = (incl == rem_need) ? 1u : 0u;
            }
            __syncthreads();
            prefix |= (s_meta[8] << shift);
            rem_need = s_meta[9];
            if (s_meta[10] != 0u) {
                exact_done = true;
                break;
            }
        }

        // Ascending compaction enforces exact (score, ~idx) tie-breaking AND ascending logical order!
        const uint32_t thresh = prefix;
        const uint32_t eq_quota = rem_need;
        uint32_t out_n = 0u;
        uint32_t eq_so_far = 0u;
#pragma unroll
        for (uint32_t ci = 0u; ci < kMaxChunks; ++ci) {
            if (ci < n_chunks) {
                const uint32_t pos = ci * 256u + tid;
                const bool valid = (pos < n_seq);
                const uint32_t k = valid ? reg_k[ci] : 0u;
                bool take = false;
                if (exact_done) {
                    take = valid && (k >= thresh);
                } else {
                    const bool is_gt = valid && (k > thresh);
                    const bool is_eq = valid && (k == thresh);
                    uint32_t chunk_eq = 0u;
                    const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
                    take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
                    eq_so_far += chunk_eq;
                }
                uint32_t chunk_take = 0u;
                const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
                if (take && (out_n + take_rank) < topk) {
                    out_idx[out_n + take_rank] = cand_pos ? cand_pos[pos] : static_cast<int32_t>(pos);
                }
                out_n += chunk_take;
            }
        }
    } else {
        // Streaming 64-bit-offset path for long contexts (4K .. 1M+ tokens).
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
            const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
            s_hist[tid] = 0u;
            __syncthreads();
            for (uint64_t base = 0ull; base < seq_len; base += 256ull) {
                const uint64_t pos = base + tid;
                const uint32_t k = (pos < seq_len) ? f32_to_order_key(scores[pos]) : 0u;
                const bool active = (pos < seq_len) && ((k & mask) == prefix);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    const uint32_t bin = (k >> shift) & 0xFFu;
                    const uint32_t peers = __match_any_sync(active_mask, bin);
                    if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
                        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
                    }
                }
#else
                if (active) atomicAdd(&s_hist[(k >> shift) & 0xFFu], 1u);
#endif
            }
            __syncthreads();

            const uint32_t b_rev = 255u - tid;
            const uint32_t cnt = s_hist[b_rev];
            uint32_t scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= static_cast<uint32_t>(off)) scan += up;
            }
            if (lane == 31u) s_meta[wid] = scan;
            if (tid == 0u) {
                s_meta[8] = 0u;
                s_meta[9] = 0u;
                s_meta[10] = 0u;
            }
            __syncthreads();
            uint32_t warp_off = 0u;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wid) warp_off += s_meta[w];
            }
            const uint32_t incl = warp_off + scan;
            const uint32_t excl = incl - cnt;
            if (excl < rem_need && incl >= rem_need) {
                s_meta[8] = b_rev;
                s_meta[9] = rem_need - excl;
                s_meta[10] = (incl == rem_need) ? 1u : 0u;
            }
            __syncthreads();
            prefix |= (s_meta[8] << shift);
            rem_need = s_meta[9];
            if (s_meta[10] != 0u) {
                exact_done = true;
                break;
            }
        }

        const uint32_t thresh = prefix;
        const uint32_t eq_quota = rem_need;
        uint32_t out_n = 0u;
        uint32_t eq_so_far = 0u;
        for (uint64_t base = 0ull; base < seq_len; base += 256ull) {
            const uint64_t pos = base + tid;
            const bool valid = (pos < seq_len);
            const uint32_t k = valid ? f32_to_order_key(scores[pos]) : 0u;
            bool take = false;
            if (exact_done) {
                take = valid && (k >= thresh);
            } else {
                const bool is_gt = valid && (k > thresh);
                const bool is_eq = valid && (k == thresh);
                uint32_t chunk_eq = 0u;
                const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
                take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
                eq_so_far += chunk_eq;
            }
            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take && (out_n + take_rank) < topk) {
                out_idx[out_n + take_rank] = cand_pos ? cand_pos[pos] : static_cast<int32_t>(pos);
            }
            out_n += chunk_take;
        }
    }
    ::extensa::pdl_trigger();
}

// ============================================================================
// 7. Main KV Append (528 B fp8_ds_mla with amax_floor=0.0 OR 1024 B BF16)
// ============================================================================
template <bool InBf16>
__global__ void dsa_kv_append_fp8_kernel(const void* __restrict__ k_in,
                                         const void* __restrict__ v_in,
                                         DsaKvView kv,
                                         uint64_t base_pos) {
    const uint64_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t half = tid >> 7;    // 0 or 1 (128 dims each)
    const uint32_t loc = tid & 127u;
    const uint32_t wid = tid >> 5;     // 0..7 (0..3 in half 0, 4..7 in half 1)
    const uint32_t lane = tid & 31u;
    __shared__ float s_am[8];
    ::extensa::pdl_wait();

    DsaFp8KvRow* row = kv_fp8_row_rw(kv, base_pos + t);

    // K halves
    const float kv_val = load_elem<InBf16>(k_in, t * kDsaHeadDim + tid);
    float am = warp_max(fabsf(kv_val));
    if (lane == 0u) s_am[wid] = am;
    __syncthreads();
    const uint32_t hb = half * 4u;
    const float k_amax = fmaxf(fmaxf(s_am[hb], s_am[hb + 1u]), fmaxf(s_am[hb + 2u], s_am[hb + 3u]));
    float sk, inv_sk;
    upward_pow2_fp8_scale(k_amax, kDsaKvAmaxFloor, sk, inv_sk);
    const uint8_t qk = quantize_f32_to_fp8_e4m3(kv_val, inv_sk);
    if (half == 0u) {
        row->k0[loc] = qk;
        if (loc == 0u) row->s_k0 = sk;
    } else {
        row->k1[loc] = qk;
        if (loc == 0u) row->s_k1 = sk;
    }
    __syncthreads();

    // V halves
    const float vv_val = load_elem<InBf16>(v_in, t * kDsaHeadDim + tid);
    am = warp_max(fabsf(vv_val));
    if (lane == 0u) s_am[wid] = am;
    __syncthreads();
    const float v_amax = fmaxf(fmaxf(s_am[hb], s_am[hb + 1u]), fmaxf(s_am[hb + 2u], s_am[hb + 3u]));
    float sv, inv_sv;
    upward_pow2_fp8_scale(v_amax, kDsaKvAmaxFloor, sv, inv_sv);
    const uint8_t qv = quantize_f32_to_fp8_e4m3(vv_val, inv_sv);
    if (half == 0u) {
        row->v0[loc] = qv;
        if (loc == 0u) row->s_v0 = sv;
    } else {
        row->v1[loc] = qv;
        if (loc == 0u) row->s_v1 = sv;
    }
    ::extensa::pdl_trigger();
}

template <bool InBf16>
__global__ void dsa_kv_append_bf16_kernel(const void* __restrict__ k_in,
                                          const void* __restrict__ v_in,
                                          DsaKvView kv,
                                          uint64_t base_pos) {
    const uint64_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255
    ::extensa::pdl_wait();
    DsaBf16KvRow* row = kv_bf16_row_rw(kv, base_pos + t);
    if constexpr (InBf16) {
        row->k[tid] = reinterpret_cast<const uint16_t*>(k_in)[t * kDsaHeadDim + tid];
        row->v[tid] = reinterpret_cast<const uint16_t*>(v_in)[t * kDsaHeadDim + tid];
    } else {
        row->k[tid] = f32_to_bf16(reinterpret_cast<const float*>(k_in)[t * kDsaHeadDim + tid]);
        row->v[tid] = f32_to_bf16(reinterpret_cast<const float*>(v_in)[t * kDsaHeadDim + tid]);
    }
    ::extensa::pdl_trigger();
}

// ============================================================================
// 8. Dequantize 528 B FP8 KV -> 1024 B BF16 Gather Workspace (Prefill Crossover)
// ============================================================================
__global__ void dsa_kv_dequant_fp8_to_bf16_kernel(DsaKvView fp8_kv,
                                                  DsaBf16KvRow* __restrict__ bf16_ws,
                                                  uint64_t num_rows) {
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t half = tid >> 7;
    const uint32_t loc = tid & 127u;
    for (uint64_t r = blockIdx.x; r < num_rows; r += static_cast<uint64_t>(gridDim.x)) {
        const DsaFp8KvRow* src = kv_fp8_row_ro(fp8_kv, r);
        DsaBf16KvRow* dst = bf16_ws + r;
        const float sk = (half == 0u) ? src->s_k0 : src->s_k1;
        const float sv = (half == 0u) ? src->s_v0 : src->s_v1;
        const uint8_t kb = (half == 0u) ? src->k0[loc] : src->k1[loc];
        const uint8_t vb = (half == 0u) ? src->v0[loc] : src->v1[loc];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        const float kf = ::extensa::ops::fp8_e4m3_to_f32_fast(kb) * sk;
        const float vf = ::extensa::ops::fp8_e4m3_to_f32_fast(vb) * sv;
#else
        const float kf = __half2float(::extensa::ops::fp8_e4m3_to_halfraw(kb)) * sk;
        const float vf = __half2float(::extensa::ops::fp8_e4m3_to_halfraw(vb)) * sv;
#endif
        dst->k[tid] = f32_to_bf16(kf);
        dst->v[tid] = f32_to_bf16(vf);
    }
}

// ============================================================================
// 9. Factored-Scale Sparse/Dense MQA Decode & Direct-FP8 Prefill (with Split-K)
//    1 CTA = 8 warps = 8 query heads sharing ONE SMEM tile of 8 KV rows!
//    Lanes 0..15 own dims 0..127 (half 0 -> s_k0, s_v0);
//    Lanes 16..31 own dims 128..255 (half 1 -> s_k1, s_v1).
//    Zero per-element KV scale multiplies; 100% coalesced KV loads.
// ============================================================================
template <bool IsBf16Kv, bool QBf16, bool OutBf16, bool SplitK>
__global__ void __launch_bounds__(256, 3)
dsa_mqa_warp_kernel(const void* __restrict__ q_in,
                    DsaKvView kv,
                    const int32_t* __restrict__ selected_indices,
                    void* __restrict__ out_direct,
                    float* __restrict__ partial_o,
                    float* __restrict__ partial_m,
                    float* __restrict__ partial_l,
                    uint64_t base_pos,
                    uint32_t h_q,
                    uint32_t topk,
                    uint32_t num_splits,
                    float softmax_scale) {
    constexpr uint32_t kTileK = 8u;
    const uint32_t qh_base = blockIdx.x * 8u;
    const uint32_t sp = blockIdx.y;
    const uint64_t b = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t qh = qh_base + wid;
    const uint32_t d0 = lane * 8u;
    const bool active_h = (qh < h_q);
    const bool is_half1 = (lane >= 16u);

    ::extensa::pdl_wait();

    // Load 8 query elements into registers for this warp's query head.
    float qv[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active_h) {
        const uint64_t q_off = (b * h_q + qh) * kDsaHeadDim + d0;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            qv[i] = load_elem<QBf16>(q_in, q_off + i);
        }
    }

    const uint64_t seq_len = base_pos + b + 1ull;
    const bool use_sparse = (selected_indices != nullptr && topk > 0u && seq_len > static_cast<uint64_t>(topk));
    const uint64_t total_kv = use_sparse ? static_cast<uint64_t>(topk) : seq_len;
    const int32_t* sel_row = use_sparse ? (selected_indices + b * static_cast<uint64_t>(topk)) : nullptr;

    uint64_t kv_begin = 0ull;
    uint64_t kv_end = total_kv;
    if constexpr (SplitK) {
        const uint64_t chunk = (total_kv + num_splits - 1ull) / num_splits;
        kv_begin = min(static_cast<uint64_t>(sp) * chunk, total_kv);
        kv_end = min(kv_begin + chunk, total_kv);
    }

    struct Fp8Smem {
        alignas(16) uint8_t k[kTileK][256];
        alignas(16) uint8_t v[kTileK][256];
        alignas(16) float sc[kTileK][4];
        uint8_t valid[kTileK];
    };
    struct Bf16Smem {
        alignas(16) uint16_t k[kTileK][256];
        alignas(16) uint16_t v[kTileK][256];
        uint8_t valid[kTileK];
    };
    __shared__ union {
        Fp8Smem fp8;
        Bf16Smem bf16;
    } sm;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint64_t tile_base = kv_begin; tile_base < kv_end; tile_base += kTileK) {
        // All 8 warps cooperatively load kTileK = 8 KV rows into shared memory.
        const uint64_t idx = tile_base + wid;
        bool valid_row = false;
        uint64_t kv_pos = 0ull;
        if (idx < kv_end) {
            if (use_sparse) {
                const int32_t p = sel_row[idx];
                if (p >= 0 && static_cast<uint64_t>(p) < seq_len) {
                    valid_row = true;
                    kv_pos = static_cast<uint64_t>(p);
                }
            } else {
                valid_row = true;
                kv_pos = idx;
            }
        }
        if constexpr (IsBf16Kv) {
            if (lane == 0u) sm.bf16.valid[wid] = valid_row ? 1u : 0u;
            if (valid_row) {
                const DsaBf16KvRow* row = kv_bf16_row_ro(kv, kv_pos);
                *reinterpret_cast<uint4*>(&sm.bf16.k[wid][d0]) = *reinterpret_cast<const uint4*>(&row->k[d0]);
                *reinterpret_cast<uint4*>(&sm.bf16.v[wid][d0]) = *reinterpret_cast<const uint4*>(&row->v[d0]);
            }
        } else {
            if (lane == 0u) sm.fp8.valid[wid] = valid_row ? 1u : 0u;
            if (valid_row) {
                const DsaFp8KvRow* row = kv_fp8_row_ro(kv, kv_pos);
                const uint8_t* k_src = reinterpret_cast<const uint8_t*>(row->k0) + d0;
                const uint8_t* v_src = reinterpret_cast<const uint8_t*>(row->v0) + d0;
                *reinterpret_cast<uint2*>(&sm.fp8.k[wid][d0]) = *reinterpret_cast<const uint2*>(k_src);
                *reinterpret_cast<uint2*>(&sm.fp8.v[wid][d0]) = *reinterpret_cast<const uint2*>(v_src);
                if (lane == 0u) {
                    *reinterpret_cast<float4*>(sm.fp8.sc[wid]) = *reinterpret_cast<const float4*>(&row->s_k0);
                }
            }
        }
        __syncthreads();

        if (active_h) {
#pragma unroll
            for (uint32_t r = 0u; r < kTileK; ++r) {
                const bool r_ok = IsBf16Kv ? (sm.bf16.valid[r] != 0u) : (sm.fp8.valid[r] != 0u);
                if (!r_ok) continue;

                float score = 0.0f;
                float fv0, fv1, fv2, fv3, fv4, fv5, fv6, fv7;
                float v_scale_half = 1.0f;

                if constexpr (IsBf16Kv) {
                    const uint4 kb = *reinterpret_cast<const uint4*>(&sm.bf16.k[r][d0]);
                    const float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.x));
                    const float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.y));
                    const float2 k45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.z));
                    const float2 k67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kb.w));
                    float dot = fmaf(qv[0], k01.x, fmaf(qv[1], k01.y, fmaf(qv[2], k23.x, fmaf(qv[3], k23.y,
                                fmaf(qv[4], k45.x, fmaf(qv[5], k45.y, fmaf(qv[6], k67.x, qv[7] * k67.y)))))));
                    score = warp_sum(dot) * softmax_scale;

                    const uint4 vb = *reinterpret_cast<const uint4*>(&sm.bf16.v[r][d0]);
                    const float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.x));
                    const float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.y));
                    const float2 v45 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.z));
                    const float2 v67 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vb.w));
                    fv0 = v01.x; fv1 = v01.y; fv2 = v23.x; fv3 = v23.y;
                    fv4 = v45.x; fv5 = v45.y; fv6 = v67.x; fv7 = v67.y;
                } else {
                    const uint2 kb = *reinterpret_cast<const uint2*>(&sm.fp8.k[r][d0]);
                    const float4 kf0 = fp8x4_to_f32x4(kb.x);
                    const float4 kf1 = fp8x4_to_f32x4(kb.y);
                    float dot = fmaf(qv[0], kf0.x, fmaf(qv[1], kf0.y, fmaf(qv[2], kf0.z, fmaf(qv[3], kf0.w,
                                fmaf(qv[4], kf1.x, fmaf(qv[5], kf1.y, fmaf(qv[6], kf1.z, qv[7] * kf1.w)))))));
                    // Factor s_k0 / s_k1 outside the two 128-wide half-warp dots!
                    dot = half_warp_sum(dot) * (is_half1 ? sm.fp8.sc[r][1] : sm.fp8.sc[r][0]);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16, 32);
                    score = dot * softmax_scale;

                    v_scale_half = is_half1 ? sm.fp8.sc[r][3] : sm.fp8.sc[r][2];
                    const uint2 vb = *reinterpret_cast<const uint2*>(&sm.fp8.v[r][d0]);
                    const float4 vf0 = fp8x4_to_f32x4(vb.x);
                    const float4 vf1 = fp8x4_to_f32x4(vb.y);
                    fv0 = vf0.x; fv1 = vf0.y; fv2 = vf0.z; fv3 = vf0.w;
                    fv4 = vf1.x; fv5 = vf1.y; fv6 = vf1.z; fv7 = vf1.w;
                }

                const float new_max = fmaxf(m_max, score);
                const float exp_old = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
                const float exp_cur = expf(score - new_max);
                const float v_sc = exp_cur * v_scale_half;
                acc[0] = fmaf(fv0, v_sc, acc[0] * exp_old);
                acc[1] = fmaf(fv1, v_sc, acc[1] * exp_old);
                acc[2] = fmaf(fv2, v_sc, acc[2] * exp_old);
                acc[3] = fmaf(fv3, v_sc, acc[3] * exp_old);
                acc[4] = fmaf(fv4, v_sc, acc[4] * exp_old);
                acc[5] = fmaf(fv5, v_sc, acc[5] * exp_old);
                acc[6] = fmaf(fv6, v_sc, acc[6] * exp_old);
                acc[7] = fmaf(fv7, v_sc, acc[7] * exp_old);
                l_sum = l_sum * exp_old + exp_cur;
                m_max = new_max;
            }
        }
        __syncthreads();
    }

    if (active_h) {
        if constexpr (SplitK) {
            const uint64_t slot = (b * num_splits + sp) * h_q + qh;
            float* dst_o = partial_o + slot * kDsaHeadDim + d0;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst_o[i] = acc[i];
            if (lane == 0u) {
                partial_m[slot] = m_max;
                partial_l[slot] = l_sum;
            }
        } else {
            const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            const uint64_t out_off = (b * h_q + qh) * kDsaHeadDim + d0;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                store_elem<OutBf16>(out_direct, out_off + i, acc[i] * inv_l);
            }
        }
    }
    ::extensa::pdl_trigger();
}

template <bool OutBf16>
__global__ void dsa_mqa_splitk_reduce_kernel(const float* __restrict__ partial_o,
                                             const float* __restrict__ partial_m,
                                             const float* __restrict__ partial_l,
                                             void* __restrict__ out_dev,
                                             uint32_t h_q,
                                             uint32_t num_splits) {
    const uint32_t qh = blockIdx.x;
    const uint64_t b = blockIdx.y;
    const uint32_t d = threadIdx.x;  // 0..255
    ::extensa::pdl_wait();

    float g_max = -FLT_MAX;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const uint64_t slot = (b * num_splits + sp) * h_q + qh;
        g_max = fmaxf(g_max, partial_m[slot]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (uint32_t sp = 0u; sp < num_splits; ++sp) {
        const uint64_t slot = (b * num_splits + sp) * h_q + qh;
        const float lsp = partial_l[slot];
        if (lsp > 0.0f) {
            const float sc = expf(partial_m[slot] - g_max);
            g_l += lsp * sc;
            g_o = fmaf(partial_o[slot * kDsaHeadDim + d], sc, g_o);
        }
    }
    const float val = (g_l > 0.0f) ? (g_o / g_l) : 0.0f;
    store_elem<OutBf16>(out_dev, (b * h_q + qh) * kDsaHeadDim + d, val);
    ::extensa::pdl_trigger();
}

// ============================================================================
// 10. BF16 Tensor Core MQA Prefill Kernel (sm_80+: mma.m16n8k16.bf16)
//     1 CTA = 128 threads (4 warps) processes 16 query heads x 256 dims for 1 token,
//     tiling TILE_N = 32 KV rows per step (~28.6 KiB SMEM, 0 dynamic carveout).
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define EXTENSA_DSA_HAVE_BF16_TC 1
#else
#define EXTENSA_DSA_HAVE_BF16_TC 0
#endif

template <bool QBf16, bool OutBf16>
__global__ void __launch_bounds__(128, 3)
dsa_mqa_prefill_bf16_tc_kernel(const void* __restrict__ q_in,
                               DsaKvView bf16_kv,
                               const int32_t* __restrict__ selected_indices,
                               void* __restrict__ out_dev,
                               uint64_t base_pos,
                               uint32_t h_q,
                               uint32_t topk,
                               float softmax_scale) {
#if EXTENSA_DSA_HAVE_BF16_TC
    constexpr uint32_t kTileN = 32u;
    constexpr uint32_t kStride = 264u;  // 256 + 8 BF16 padding (16B aligned, avoids bank conflicts)

    struct TcSmem {
        alignas(16) uint16_t q[16][kStride];         //  8,448 B
        union {
            alignas(16) uint16_t k[kTileN][kStride]; // 16,896 B
            alignas(16) uint16_t v[kTileN][kStride]; // 16,896 B
        } kv;
        alignas(16) float scores[16][kTileN];        //  2,048 B
        alignas(16) uint16_t p[16][kTileN];          //  1,024 B
        alignas(16) float m[16];
        alignas(16) float l[16];
        alignas(16) float rescale[16];
        uint8_t valid[kTileN];
    };
    static_assert(sizeof(TcSmem) <= 30u * 1024u, "TcSmem must fit comfortably in 48 KiB");
    __shared__ TcSmem sm;

    const uint32_t h_base = blockIdx.x * 16u;
    const uint64_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..127
    const uint32_t wid = tid >> 5;     // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7
    const uint32_t t4 = lane & 3u;     // 0..3

    ::extensa::pdl_wait();

    // Initialize online softmax state & load Q[16, 256] into SMEM as BF16.
    if (tid < 16u) {
        sm.m[tid] = -FLT_MAX;
        sm.l[tid] = 0.0f;
        sm.rescale[tid] = 0.0f;
    }
    for (uint32_t h_loc = wid; h_loc < 16u; h_loc += 4u) {
        const uint32_t qh = h_base + h_loc;
        const bool ok = (qh < h_q);
        const uint64_t q_row = (b * h_q + qh) * kDsaHeadDim;
        const uint32_t d0 = lane * 8u;
        if (ok) {
            if constexpr (QBf16) {
                *reinterpret_cast<uint4*>(&sm.q[h_loc][d0]) =
                    *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(q_in) + q_row + d0);
            } else {
                const float* qp = reinterpret_cast<const float*>(q_in) + q_row + d0;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) sm.q[h_loc][d0 + i] = f32_to_bf16(qp[i]);
            }
        } else {
            *reinterpret_cast<uint4*>(&sm.q[h_loc][d0]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    const uint64_t seq_len = base_pos + b + 1ull;
    const bool use_sparse = (selected_indices != nullptr && topk > 0u && seq_len > static_cast<uint64_t>(topk));
    const uint64_t total_kv = use_sparse ? static_cast<uint64_t>(topk) : seq_len;
    const int32_t* sel_row = use_sparse ? (selected_indices + b * static_cast<uint64_t>(topk)) : nullptr;

    // Output accumulator: each warp owns 64 output dims = 8 x (M=16, N=8) MMA fragments.
    float acc[8][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (uint64_t tile_base = 0ull; tile_base < total_kv; tile_base += kTileN) {
        // 1. Load K[32, 256] into SMEM.
        for (uint32_t r = wid; r < kTileN; r += 4u) {
            const uint64_t idx = tile_base + r;
            bool ok = false;
            uint64_t kv_pos = 0ull;
            if (idx < total_kv) {
                if (use_sparse) {
                    const int32_t p = sel_row[idx];
                    if (p >= 0 && static_cast<uint64_t>(p) < seq_len) {
                        ok = true;
                        kv_pos = static_cast<uint64_t>(p);
                    }
                } else {
                    ok = true;
                    kv_pos = idx;
                }
            }
            if (lane == 0u) sm.valid[r] = ok ? 1u : 0u;
            const uint32_t d0 = lane * 8u;
            if (ok) {
                const DsaBf16KvRow* row = kv_bf16_row_ro(bf16_kv, kv_pos);
                *reinterpret_cast<uint4*>(&sm.kv.k[r][d0]) = *reinterpret_cast<const uint4*>(&row->k[d0]);
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.k[r][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 2. S = Q[16, 256] @ K[32, 256]^T via BF16 Tensor Cores (each warp computes 8 keys!).
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const uint32_t key_row = wid * 8u + grp;
#pragma unroll
        for (uint32_t ko = 0u; ko < 256u; ko += 16u) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.q[grp][ko + t4 * 2u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.q[grp + 8u][ko + t4 * 2u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.q[grp][ko + 8u + t4 * 2u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.q[grp + 8u][ko + 8u + t4 * 2u]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.kv.k[key_row][ko + t4 * 2u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.kv.k[key_row][ko + 8u + t4 * 2u]);
            mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
        }
        const uint32_t c0 = wid * 8u + t4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const bool v0 = (sm.valid[c0] != 0u);
        const bool v1 = (sm.valid[c1] != 0u);
        sm.scores[grp][c0] = v0 ? (s0 * softmax_scale) : -FLT_MAX;
        sm.scores[grp][c1] = v1 ? (s1 * softmax_scale) : -FLT_MAX;
        sm.scores[grp + 8u][c0] = v0 ? (s2 * softmax_scale) : -FLT_MAX;
        sm.scores[grp + 8u][c1] = v1 ? (s3 * softmax_scale) : -FLT_MAX;
        __syncthreads();

        // 3. Online softmax across 32 keys: each warp handles 4 rows (1 lane = 1 key).
#pragma unroll
        for (uint32_t ri = 0u; ri < 4u; ++ri) {
            const uint32_t row = wid * 4u + ri;
            const float val = sm.scores[row][lane];
            const float rmax = warp_max(val);
            const float m_old = sm.m[row];
            const float m_new = fmaxf(m_old, rmax);
            const float rescale = (m_old == -FLT_MAX) ? 0.0f : expf(m_old - m_new);
            const float p_val = (val > -FLT_MAX * 0.5f) ? expf(val - m_new) : 0.0f;
            const float l_tile = warp_sum(p_val);
            sm.p[row][lane] = f32_to_bf16(p_val);
            if (lane == 0u) {
                sm.m[row] = m_new;
                sm.l[row] = sm.l[row] * rescale + l_tile;
                sm.rescale[row] = rescale;
            }
        }
        __syncthreads();

        // 4. Rescale O accumulators + load V[32, 256] into SMEM (reusing s_kv).
        const float r_lo = sm.rescale[grp];
        const float r_hi = sm.rescale[grp + 8u];
#pragma unroll
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            acc[nt][0] *= r_lo;
            acc[nt][1] *= r_lo;
            acc[nt][2] *= r_hi;
            acc[nt][3] *= r_hi;
        }
        for (uint32_t r = wid; r < kTileN; r += 4u) {
            const uint64_t idx = tile_base + r;
            const uint32_t d0 = lane * 8u;
            if (sm.valid[r] != 0u) {
                const uint64_t kv_pos = use_sparse ? static_cast<uint64_t>(sel_row[idx]) : idx;
                const DsaBf16KvRow* row = kv_bf16_row_ro(bf16_kv, kv_pos);
                *reinterpret_cast<uint4*>(&sm.kv.v[r][d0]) = *reinterpret_cast<const uint4*>(&row->v[d0]);
            } else {
                *reinterpret_cast<uint4*>(&sm.kv.v[r][d0]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 5. O += P[16, 32] @ V[32, 256] via BF16 Tensor Cores (each warp owns 64 output dims).
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t ko = ks * 16u;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm.p[grp][ko + t4 * 2u]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm.p[grp + 8u][ko + t4 * 2u]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm.p[grp][ko + 8u + t4 * 2u]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm.p[grp + 8u][ko + 8u + t4 * 2u]);
#pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                const uint32_t d_col = wid * 64u + nt * 8u + grp;
                const uint32_t b0 = static_cast<uint32_t>(sm.kv.v[ko + t4 * 2u][d_col]) |
                                    (static_cast<uint32_t>(sm.kv.v[ko + t4 * 2u + 1u][d_col]) << 16);
                const uint32_t b1 = static_cast<uint32_t>(sm.kv.v[ko + 8u + t4 * 2u][d_col]) |
                                    (static_cast<uint32_t>(sm.kv.v[ko + 8u + t4 * 2u + 1u][d_col]) << 16);
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l[row] and store out[b, h_base + row, d].
    const float inv_l_lo = (sm.l[grp] > 0.0f) ? (1.0f / sm.l[grp]) : 0.0f;
    const float inv_l_hi = (sm.l[grp + 8u] > 0.0f) ? (1.0f / sm.l[grp + 8u]) : 0.0f;
    const uint32_t qh_lo = h_base + grp;
    const uint32_t qh_hi = h_base + grp + 8u;

#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        const uint32_t d_c0 = wid * 64u + nt * 8u + t4 * 2u;
        const uint32_t d_c1 = d_c0 + 1u;
        if (qh_lo < h_q) {
            const uint64_t row_off = (b * h_q + qh_lo) * kDsaHeadDim;
            store_elem<OutBf16>(out_dev, row_off + d_c0, acc[nt][0] * inv_l_lo);
            store_elem<OutBf16>(out_dev, row_off + d_c1, acc[nt][1] * inv_l_lo);
        }
        if (qh_hi < h_q) {
            const uint64_t row_off = (b * h_q + qh_hi) * kDsaHeadDim;
            store_elem<OutBf16>(out_dev, row_off + d_c0, acc[nt][2] * inv_l_hi);
            store_elem<OutBf16>(out_dev, row_off + d_c1, acc[nt][3] * inv_l_hi);
        }
    }
    ::extensa::pdl_trigger();
#else
    (void)q_in; (void)bf16_kv; (void)selected_indices; (void)out_dev;
    (void)base_pos; (void)h_q; (void)topk; (void)softmax_scale;
#endif
}

template <bool IsBf16Kv, bool QBf16, bool OutBf16, bool SplitK>
bool launch_mqa_warp(const void* q_dev,
                     DsaKvView kv,
                     const int32_t* selected_indices_dev,
                     void* out_dev,
                     float* partial_o,
                     float* partial_m,
                     float* partial_l,
                     uint64_t base_pos,
                     uint32_t batch,
                     uint32_t h_q,
                     uint32_t topk,
                     uint32_t num_splits,
                     float softmax_scale,
                     cudaStream_t s,
                     std::string& err) {
    const dim3 grid((h_q + 7u) / 8u, SplitK ? num_splits : 1u, batch);
    dsa_mqa_warp_kernel<IsBf16Kv, QBf16, OutBf16, SplitK><<<grid, 256u, 0, s>>>(
        q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l,
        base_pos, h_q, topk, num_splits, softmax_scale);
    return check_launch("dsa_mqa_warp_kernel", err);
}

int current_device_cc_major() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 0;
    return major;
}

}  // namespace

bool dsa_layernorm(const void* x_dev,
                   bool x_is_bf16,
                   const float* gamma_f32_dev,
                   const float* beta_f32_dev,
                   uint16_t* out_bf16_dev,
                   float* out_f32_dev,
                   uint32_t dim,
                   uint32_t batch,
                   float eps,
                   void* stream,
                   std::string& err,
                   WideResFp8QuantOut fp8_out) {
    if (batch == 0u || dim == 0u) return true;
    if (x_dev == nullptr) {
        err = "dsa_layernorm: x_dev is null";
        return false;
    }
    if (fp8_out.fp8_out != nullptr && ((dim & 31u) != 0u)) {
        err = "dsa_layernorm: dim must be a multiple of 32 for MXFP8 quant";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (dim <= 3072u) {
        if (x_is_bf16) {
            dsa_layernorm_kernel<true, 256u><<<batch, 256u, 0, s>>>(
                x_dev, gamma_f32_dev, beta_f32_dev, out_bf16_dev, out_f32_dev, dim, eps, fp8_out);
        } else {
            dsa_layernorm_kernel<false, 256u><<<batch, 256u, 0, s>>>(
                x_dev, gamma_f32_dev, beta_f32_dev, out_bf16_dev, out_f32_dev, dim, eps, fp8_out);
        }
    } else {
        if (x_is_bf16) {
            dsa_layernorm_kernel<true, 512u><<<batch, 512u, 0, s>>>(
                x_dev, gamma_f32_dev, beta_f32_dev, out_bf16_dev, out_f32_dev, dim, eps, fp8_out);
        } else {
            dsa_layernorm_kernel<false, 512u><<<batch, 512u, 0, s>>>(
                x_dev, gamma_f32_dev, beta_f32_dev, out_bf16_dev, out_f32_dev, dim, eps, fp8_out);
        }
    }
    return check_launch("dsa_layernorm", err);
}

bool dsa_indexer_weights_proj_f32(const void* x_dev,
                                  bool x_is_bf16,
                                  const uint16_t* w_bf16_dev,
                                  float* w_raw_f32_dev,
                                  uint32_t dim,
                                  uint32_t h_idx,
                                  uint32_t batch,
                                  void* stream,
                                  std::string& err) {
    if (batch == 0u || h_idx == 0u || dim == 0u) return true;
    if (x_dev == nullptr || w_bf16_dev == nullptr || w_raw_f32_dev == nullptr) {
        err = "dsa_indexer_weights_proj_f32: null pointer";
        return false;
    }
    const dim3 grid(h_idx, batch);
    auto s = static_cast<cudaStream_t>(stream);
    if (x_is_bf16) {
        dsa_indexer_weights_proj_f32_kernel<true><<<grid, 256u, 0, s>>>(x_dev, w_bf16_dev, w_raw_f32_dev, dim, h_idx);
    } else {
        dsa_indexer_weights_proj_f32_kernel<false><<<grid, 256u, 0, s>>>(x_dev, w_bf16_dev, w_raw_f32_dev, dim, h_idx);
    }
    return check_launch("dsa_indexer_weights_proj_f32", err);
}

bool dsa_indexer_append_k(const void* k_raw_dev,
                          bool k_is_bf16,
                          const float* k_norm_weight_f32_dev,
                          const float* k_norm_bias_f32_dev,
                          DsaIdxKvView idx_kv,
                          uint64_t base_pos,
                          uint32_t batch,
                          float eps,
                          void* stream,
                          std::string& err) {
    if (batch == 0u) return true;
    if (k_raw_dev == nullptr || (idx_kv.contiguous == nullptr && idx_kv.pages == nullptr)) {
        err = "dsa_indexer_append_k: null input or idx_kv";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (k_is_bf16) {
        dsa_indexer_append_k_kernel<true><<<batch, kDsaIdxHeadDim, 0, s>>>(
            k_raw_dev, k_norm_weight_f32_dev, k_norm_bias_f32_dev, idx_kv, base_pos, eps);
    } else {
        dsa_indexer_append_k_kernel<false><<<batch, kDsaIdxHeadDim, 0, s>>>(
            k_raw_dev, k_norm_weight_f32_dev, k_norm_bias_f32_dev, idx_kv, base_pos, eps);
    }
    return check_launch("dsa_indexer_append_k", err);
}

bool dsa_indexer_prep_q(const void* q_raw_dev,
                        bool q_is_bf16,
                        const float* w_raw_f32_dev,
                        uint8_t* q_fp8_dev,
                        float* w_tilde_f32_dev,
                        uint32_t h_idx,
                        uint32_t batch,
                        void* stream,
                        std::string& err) {
    if (batch == 0u || h_idx == 0u) return true;
    if (q_raw_dev == nullptr || w_raw_f32_dev == nullptr || q_fp8_dev == nullptr || w_tilde_f32_dev == nullptr) {
        err = "dsa_indexer_prep_q: null pointer";
        return false;
    }
    const dim3 grid(h_idx, batch);
    auto s = static_cast<cudaStream_t>(stream);
    if (q_is_bf16) {
        dsa_indexer_prep_q_kernel<true><<<grid, kDsaIdxHeadDim, 0, s>>>(
            q_raw_dev, w_raw_f32_dev, q_fp8_dev, w_tilde_f32_dev, h_idx);
    } else {
        dsa_indexer_prep_q_kernel<false><<<grid, kDsaIdxHeadDim, 0, s>>>(
            q_raw_dev, w_raw_f32_dev, q_fp8_dev, w_tilde_f32_dev, h_idx);
    }
    return check_launch("dsa_indexer_prep_q", err);
}

bool dsa_indexer_score_fp8(const uint8_t* q_fp8_dev,
                           const float* w_tilde_f32_dev,
                           DsaIdxKvView idx_kv,
                           float* scores_f32_dev,
                           uint64_t scores_stride,
                           uint64_t base_pos,
                           uint32_t batch,
                           uint32_t h_idx,
                           uint32_t topk,
                           void* stream,
                           std::string& err) {
    if (batch == 0u) return true;
    const uint64_t max_seq = base_pos + static_cast<uint64_t>(batch);
    if (max_seq <= static_cast<uint64_t>(topk)) {
        // Skip indexer Q scoring entirely when L <= topk!
        return true;
    }
    if (q_fp8_dev == nullptr || w_tilde_f32_dev == nullptr || scores_f32_dev == nullptr ||
        (idx_kv.contiguous == nullptr && idx_kv.pages == nullptr) ||
        h_idx == 0u || h_idx > kMaxIdxHeads || scores_stride < max_seq) {
        err = "dsa_indexer_score_fp8: invalid argument or scores_stride < max_seq";
        return false;
    }
    const uint64_t max_key_ctas = (max_seq + 7ull) / 8ull;
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(max_key_ctas, 512ull));
    auto s = static_cast<cudaStream_t>(stream);
    if (h_idx == 4u) {
        const dim3 grid(gx, (batch + 7u) / 8u);
        dsa_indexer_score_fp8_kernel<8u, 4u><<<grid, 256u, 0, s>>>(
            q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev, scores_stride, base_pos, batch, h_idx, topk);
    } else if (h_idx == 8u) {
        const dim3 grid(gx, (batch + 7u) / 8u);
        dsa_indexer_score_fp8_kernel<8u, 8u><<<grid, 256u, 0, s>>>(
            q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev, scores_stride, base_pos, batch, h_idx, topk);
    } else {
        const dim3 grid(gx, (batch + 3u) / 4u);
        dsa_indexer_score_fp8_kernel<4u, 0u><<<grid, 256u, 0, s>>>(
            q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev, scores_stride, base_pos, batch, h_idx, topk);
    }
    return check_launch("dsa_indexer_score_fp8", err);
}

bool dsa_indexer_topk_select(const float* scores_f32_dev,
                             uint64_t scores_stride,
                             int32_t* out_indices_dev,
                             uint64_t base_pos,
                             uint32_t batch,
                             uint32_t topk,
                             void* stream,
                             std::string& err) {
    if (batch == 0u || topk == 0u) return true;
    const uint64_t max_seq = base_pos + static_cast<uint64_t>(batch);
    if (max_seq <= static_cast<uint64_t>(topk)) return true;
    if (scores_f32_dev == nullptr || out_indices_dev == nullptr || scores_stride < max_seq) {
        err = "dsa_indexer_topk_select: invalid argument or scores_stride < max_seq";
        return false;
    }
    dsa_indexer_topk_select_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        scores_f32_dev, scores_stride, out_indices_dev, base_pos, topk, nullptr, nullptr);
    return check_launch("dsa_indexer_topk_select", err);
}

uint64_t dsa_select_tiled_workspace_bytes(uint64_t max_seq) {
    const uint64_t tiles = (max_seq + kSelectTileKeys - 1ull) / kSelectTileKeys;
    return 4ull * (kSelectBins * (tiles + 1ull) + 2ull * tiles * kSelectTileKeys + 64ull);
}

bool dsa_indexer_topk_select_tiled(const float* scores_f32_dev,
                                   int32_t* out_indices_dev,
                                   uint64_t seq_len,
                                   uint32_t topk,
                                   void* ws_dev,
                                   void* stream,
                                   std::string& err) {
    if (topk == 0u || seq_len <= static_cast<uint64_t>(topk)) return true;
    if (scores_f32_dev == nullptr || out_indices_dev == nullptr || ws_dev == nullptr || seq_len > 0x7fffffffull) {
        err = "dsa_indexer_topk_select_tiled: invalid argument";
        return false;
    }
    const uint32_t tiles = static_cast<uint32_t>((seq_len + kSelectTileKeys - 1ull) / kSelectTileKeys);
    auto s = static_cast<cudaStream_t>(stream);
    auto* cand_count = static_cast<uint32_t*>(ws_dev);
    auto* global_hist = cand_count + 64u;
    auto* tile_reach = global_hist + kSelectBins;
    auto* cand_scores = reinterpret_cast<float*>(tile_reach + static_cast<size_t>(tiles) * kSelectBins);
    auto* cand_pos = reinterpret_cast<int32_t*>(cand_scores + static_cast<size_t>(tiles) * kSelectTileKeys);
    const cudaError_t e = cudaMemsetAsync(global_hist, 0, kSelectBins * sizeof(uint32_t), s);
    if (e != cudaSuccess) {
        err = std::string("dsa_indexer_topk_select_tiled memset: ") + cudaGetErrorString(e);
        return false;
    }
    dsa_select_hist_kernel<<<tiles, 256u, 0, s>>>(scores_f32_dev, seq_len, global_hist, tile_reach);
    if (!check_launch("dsa_select_hist", err)) return false;
    dsa_select_compact_kernel<<<tiles, 256u, 0, s>>>(scores_f32_dev, seq_len, topk, global_hist, tile_reach,
                                                     cand_scores, cand_pos, cand_count);
    if (!check_launch("dsa_select_compact", err)) return false;
    dsa_indexer_topk_select_kernel<<<1u, 256u, 0, s>>>(cand_scores, 0ull, out_indices_dev, 0ull, topk, cand_count,
                                                       cand_pos);
    return check_launch("dsa_indexer_topk_select(candidates)", err);
}

bool dsa_kv_append(const void* k_in_dev,
                   const void* v_in_dev,
                   bool kv_in_is_bf16,
                   DsaKvView kv,
                   uint64_t base_pos,
                   uint32_t batch,
                   void* stream,
                   std::string& err) {
    if (batch == 0u) return true;
    if (k_in_dev == nullptr || v_in_dev == nullptr || (kv.contiguous == nullptr && kv.pages == nullptr)) {
        err = "dsa_kv_append: null pointer";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (kv.format == DsaKvFormat::Fp8_528) {
        if (kv_in_is_bf16) {
            dsa_kv_append_fp8_kernel<true><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos);
        } else {
            dsa_kv_append_fp8_kernel<false><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos);
        }
    } else {
        if (kv_in_is_bf16) {
            dsa_kv_append_bf16_kernel<true><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos);
        } else {
            dsa_kv_append_bf16_kernel<false><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos);
        }
    }
    return check_launch("dsa_kv_append", err);
}

bool dsa_kv_dequant_fp8_to_bf16(DsaKvView fp8_kv,
                                DsaBf16KvRow* bf16_ws_dev,
                                uint64_t num_rows,
                                void* stream,
                                std::string& err) {
    if (num_rows == 0ull) return true;
    if (bf16_ws_dev == nullptr || (fp8_kv.contiguous == nullptr && fp8_kv.pages == nullptr) ||
        fp8_kv.format != DsaKvFormat::Fp8_528) {
        err = "dsa_kv_dequant_fp8_to_bf16: invalid argument";
        return false;
    }
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_rows, 65535ull));
    dsa_kv_dequant_fp8_to_bf16_kernel<<<gx, kDsaHeadDim, 0, static_cast<cudaStream_t>(stream)>>>(
        fp8_kv, bf16_ws_dev, num_rows);
    return check_launch("dsa_kv_dequant_fp8_to_bf16", err);
}

bool dsa_mqa_decode(const void* q_dev,
                    bool q_is_bf16,
                    DsaKvView kv,
                    const int32_t* selected_indices_dev,
                    void* out_dev,
                    bool out_is_bf16,
                    uint64_t base_pos,
                    uint32_t batch,
                    uint32_t h_q,
                    uint32_t topk,
                    float softmax_scale,
                    void* splitk_ws_dev,
                    uint32_t num_splits,
                    void* stream,
                    std::string& err) {
    if (batch == 0u || h_q == 0u) return true;
    if (q_dev == nullptr || out_dev == nullptr || (kv.contiguous == nullptr && kv.pages == nullptr)) {
        err = "dsa_mqa_decode: null pointer";
        return false;
    }

    const uint64_t max_seq = base_pos + static_cast<uint64_t>(batch);
    const uint64_t eff_kv = (selected_indices_dev != nullptr && topk > 0u && max_seq > topk)
                                ? static_cast<uint64_t>(topk)
                                : max_seq;
    uint32_t splits = num_splits;
    if (splits == 0u) {
        if (splitk_ws_dev != nullptr && batch <= 8u && eff_kv >= 256ull) {
            const uint32_t max_by_kv = static_cast<uint32_t>(eff_kv / 128ull);
            const uint32_t target = (batch == 1u) ? 16u : ((batch <= 4u) ? 8u : 4u);
            splits = std::max(1u, std::min(target, max_by_kv));
        } else {
            splits = 1u;
        }
    }
    if (splits > 1u && splitk_ws_dev == nullptr) {
        err = "dsa_mqa_decode: splitk_ws_dev required when num_splits > 1";
        return false;
    }

    float* partial_o = nullptr;
    float* partial_m = nullptr;
    float* partial_l = nullptr;
    if (splits > 1u) {
        const uint64_t n = static_cast<uint64_t>(batch) * splits * h_q;
        const uint64_t o_bytes = ((n * kDsaHeadDim * sizeof(float)) + 255ull) & ~255ull;
        const uint64_t ml_bytes = ((n * sizeof(float)) + 255ull) & ~255ull;
        auto* ws_u8 = static_cast<uint8_t*>(splitk_ws_dev);
        partial_o = reinterpret_cast<float*>(ws_u8);
        partial_m = reinterpret_cast<float*>(ws_u8 + o_bytes);
        partial_l = reinterpret_cast<float*>(ws_u8 + o_bytes + ml_bytes);
    }

    auto s = static_cast<cudaStream_t>(stream);
    const bool is_bf16_kv = (kv.format == DsaKvFormat::Bf16_1024);
    const bool do_split = (splits > 1u);

    bool ok = false;
    const uint32_t mode = (is_bf16_kv ? 8u : 0u) | (q_is_bf16 ? 4u : 0u) | (out_is_bf16 ? 2u : 0u) |
                          (do_split ? 1u : 0u);
    switch (mode) {
        case 0u: ok = launch_mqa_warp<false, false, false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 1u: ok = launch_mqa_warp<false, false, false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 2u: ok = launch_mqa_warp<false, false, true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 3u: ok = launch_mqa_warp<false, false, true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 4u: ok = launch_mqa_warp<false, true,  false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 5u: ok = launch_mqa_warp<false, true,  false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 6u: ok = launch_mqa_warp<false, true,  true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 7u: ok = launch_mqa_warp<false, true,  true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 8u: ok = launch_mqa_warp<true,  false, false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 9u: ok = launch_mqa_warp<true,  false, false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 10u: ok = launch_mqa_warp<true, false, true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 11u: ok = launch_mqa_warp<true, false, true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 12u: ok = launch_mqa_warp<true, true,  false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 13u: ok = launch_mqa_warp<true, true,  false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 14u: ok = launch_mqa_warp<true, true,  true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 15u: ok = launch_mqa_warp<true, true,  true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, batch, h_q, topk, splits, softmax_scale, s, err); break;
    }
    if (!ok) return false;

    if (do_split) {
        const dim3 rgrid(h_q, batch);
        if (out_is_bf16) {
            dsa_mqa_splitk_reduce_kernel<true><<<rgrid, kDsaHeadDim, 0, s>>>(
                partial_o, partial_m, partial_l, out_dev, h_q, splits);
        } else {
            dsa_mqa_splitk_reduce_kernel<false><<<rgrid, kDsaHeadDim, 0, s>>>(
                partial_o, partial_m, partial_l, out_dev, h_q, splits);
        }
        return check_launch("dsa_mqa_splitk_reduce", err);
    }
    return true;
}

bool dsa_mqa_prefill_fp8_direct(const void* q_dev,
                                bool q_is_bf16,
                                DsaKvView kv,
                                const int32_t* selected_indices_dev,
                                void* out_dev,
                                bool out_is_bf16,
                                uint64_t base_pos,
                                uint32_t batch,
                                uint32_t h_q,
                                uint32_t topk,
                                float softmax_scale,
                                void* stream,
                                std::string& err) {
    // Direct factored-scale FP8 (or BF16) sparse/dense prefill with 8-head SMEM KV sharing per CTA.
    return dsa_mqa_decode(q_dev, q_is_bf16, kv, selected_indices_dev, out_dev, out_is_bf16,
                          base_pos, batch, h_q, topk, softmax_scale, nullptr, 1u, stream, err);
}

bool dsa_mqa_prefill_bf16(const void* q_dev,
                          bool q_is_bf16,
                          DsaKvView bf16_kv,
                          const int32_t* selected_indices_dev,
                          void* out_dev,
                          bool out_is_bf16,
                          uint64_t base_pos,
                          uint32_t batch,
                          uint32_t h_q,
                          uint32_t topk,
                          float softmax_scale,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || h_q == 0u) return true;
    if (q_dev == nullptr || out_dev == nullptr || (bf16_kv.contiguous == nullptr && bf16_kv.pages == nullptr) ||
        bf16_kv.format != DsaKvFormat::Bf16_1024) {
        err = "dsa_mqa_prefill_bf16: invalid argument or non-BF16 kv view";
        return false;
    }
    if (current_device_cc_major() < 8) {
        return dsa_mqa_decode(q_dev, q_is_bf16, bf16_kv, selected_indices_dev, out_dev, out_is_bf16,
                              base_pos, batch, h_q, topk, softmax_scale, nullptr, 1u, stream, err);
    }
    const dim3 grid((h_q + 15u) / 16u, batch);
    auto s = static_cast<cudaStream_t>(stream);
    if (q_is_bf16 && out_is_bf16) {
        dsa_mqa_prefill_bf16_tc_kernel<true, true><<<grid, 128u, 0, s>>>(
            q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk, softmax_scale);
    } else if (q_is_bf16 && !out_is_bf16) {
        dsa_mqa_prefill_bf16_tc_kernel<true, false><<<grid, 128u, 0, s>>>(
            q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk, softmax_scale);
    } else if (!q_is_bf16 && out_is_bf16) {
        dsa_mqa_prefill_bf16_tc_kernel<false, true><<<grid, 128u, 0, s>>>(
            q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk, softmax_scale);
    } else {
        dsa_mqa_prefill_bf16_tc_kernel<false, false><<<grid, 128u, 0, s>>>(
            q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk, softmax_scale);
    }
    return check_launch("dsa_mqa_prefill_bf16", err);
}

bool dsa_mqa_prefill(const void* q_dev,
                     bool q_is_bf16,
                     DsaKvView kv,
                     const int32_t* selected_indices_dev,
                     void* out_dev,
                     bool out_is_bf16,
                     uint64_t base_pos,
                     uint32_t batch,
                     uint32_t h_q,
                     uint32_t topk,
                     float softmax_scale,
                     DsaBf16KvRow* bf16_ws_dev,
                     void* stream,
                     std::string& err) {
    if (batch == 0u || h_q == 0u) return true;
    if (kv.format == DsaKvFormat::Bf16_1024) {
        return dsa_mqa_prefill_bf16(q_dev, q_is_bf16, kv, selected_indices_dev, out_dev, out_is_bf16,
                                    base_pos, batch, h_q, topk, softmax_scale, stream, err);
    }
    const uint64_t max_seq = base_pos + static_cast<uint64_t>(batch);
    if (bf16_ws_dev != nullptr && (static_cast<uint64_t>(batch) * 256ull > max_seq)) {
        if (!dsa_kv_dequant_fp8_to_bf16(kv, bf16_ws_dev, max_seq, stream, err)) return false;
        DsaKvView ws_view{};
        ws_view.contiguous = reinterpret_cast<uint8_t*>(bf16_ws_dev);
        ws_view.format = DsaKvFormat::Bf16_1024;
        return dsa_mqa_prefill_bf16(q_dev, q_is_bf16, ws_view, selected_indices_dev, out_dev, out_is_bf16,
                                    base_pos, batch, h_q, topk, softmax_scale, stream, err);
    }
    return dsa_mqa_prefill_fp8_direct(q_dev, q_is_bf16, kv, selected_indices_dev, out_dev, out_is_bf16,
                                      base_pos, batch, h_q, topk, softmax_scale, stream, err);
}

}  // namespace extensa::models::mistral5::kernels
