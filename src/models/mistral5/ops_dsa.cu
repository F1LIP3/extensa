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
#include "extensa/core/memory.hpp"
#include "extensa/core/pdl.cuh"
#include "extensa/ops/fp_unpack.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace extensa::models::mistral5::kernels {
namespace {

constexpr uint32_t kMaxRegChunksLn = 12u;  // covers dim<=3072 @ 256T & dim<=6144 @ 512T with 0-stack regs
constexpr uint32_t kMaxIdxHeads = 16u;
constexpr uint32_t kRadixRegCacheMaxSeq = 4096u;  // 16 keys/thread * 256 threads
constexpr uint32_t kSelectTileKeys = 4096u;       // keys per CTA of the tiled selector (16 per thread)
constexpr uint32_t kSelectBins = 4096u;           // top 12 order-key bits: sign, exponent, 3 mantissa bits
constexpr uint32_t kSelectBinShift = 20u;
constexpr uint32_t kDsaGvrMaxTopK = 2048u;
constexpr uint32_t kDsaGvrCandCap = 4096u;
constexpr uint32_t kDsaGvrLocalCap = 4096u;
constexpr uint32_t kDsaGvrMaxLazyRows = 64u;
[[maybe_unused]] constexpr float kDsaLog2E = 1.4426950408889634f;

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

[[maybe_unused]] __device__ __forceinline__ uint16_t f32_to_f16(float f) {
    const __half h = __float2half(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

// Exact upward power-of-two FP16 block normalizer so amax / scale <= 256 (zero FP16 overflow/underflow).
[[maybe_unused]] __device__ __forceinline__ void pow2_f16_scale(float amax, float& out_scale, float& out_inv_scale) {
    const float ratio = __fdiv_rn(amax, 256.0f);
    uint32_t bits = (__float_as_uint(ratio) + 0x007FFFFFu) & 0x7F800000u;
    if (bits == 0u) {
        out_scale = 1.0f;
        out_inv_scale = 1.0f;
    } else {
        if (bits > (254u << 23)) bits = (254u << 23);
        out_scale = __uint_as_float(bits);
        out_inv_scale = __uint_as_float((254u << 23) - bits);
    }
}

[[maybe_unused]] __device__ __forceinline__ uint32_t swiz256(uint32_t r, uint32_t c) {
    return (c & 7u) | (((c >> 3) ^ (r & 7u)) << 3);
}

[[maybe_unused]] __device__ __forceinline__ uint32_t swiz32(uint32_t r, uint32_t c) {
    return (c & 7u) | (((c >> 3) ^ ((r >> 1) & 3u)) << 3);
}

__device__ __forceinline__ void hist_add_bin_warp(uint32_t* s_hist, bool active, uint32_t bin, uint32_t lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (active) {
        const uint32_t peers = __match_any_sync(active_mask, bin);
        if ((__ffs(peers) - 1) == static_cast<int>(lane)) {
            atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(peers)));
        }
    }
#else
    (void) lane;
    if (active) atomicAdd(&s_hist[bin], 1u);
#endif
}

__device__ __forceinline__ void compute_aligned_f4_bounds(const float* base_ptr,
                                                          uint32_t start_p,
                                                          uint32_t end_p,
                                                          uint32_t& a_start,
                                                          uint32_t& a_end) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base_ptr);
    const uint32_t mis = static_cast<uint32_t>((addr >> 2) & 3u);
    const uint32_t lead_rem = (4u - ((mis + start_p) & 3u)) & 3u;
    a_start = min(end_p, start_p + lead_rem);
    const uint32_t tail_rem = (mis + end_p) & 3u;
    a_end = (end_p >= a_start + tail_rem) ? (end_p - tail_rem) : a_start;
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

struct DsaFp8PtrsRw {
    uint8_t* codes;  // [512]: k0[128], k1[128], v0[128], v1[128] (16B aligned)
    float* scales;   // [4]: s_k0, s_k1, s_v0, s_v1 (16B aligned)
};

struct DsaFp8PtrsRo {
    const uint8_t* codes;
    const float* scales;
};

__device__ __forceinline__ DsaFp8PtrsRw kv_fp8_ptrs_rw(const DsaKvView& v, uint64_t pos) {
    static_assert(offsetof(DsaFp8KvRow, k0) == 0u && offsetof(DsaFp8KvRow, k1) == 128u &&
                      offsetof(DsaFp8KvRow, v0) == 256u && offsetof(DsaFp8KvRow, v1) == 384u &&
                      offsetof(DsaFp8KvRow, s_k0) == 512u && offsetof(DsaFp8KvRow, s_v0) == 520u,
                  "DsaFp8KvRow contiguous 16B-aligned layout required");
    static_assert(offsetof(DsaFp8KvCodes, k0) == 0u && offsetof(DsaFp8KvCodes, k1) == 128u &&
                      offsetof(DsaFp8KvCodes, v0) == 256u && offsetof(DsaFp8KvCodes, v1) == 384u &&
                      offsetof(DsaFp8KvScales, s_k0) == 0u && offsetof(DsaFp8KvScales, s_v0) == 8u,
                  "DsaFp8KvCodes/Scales contiguous 16B-aligned layout required");
    if (v.format == DsaKvFormat::Fp8_528_Split) {
        if (v.pages != nullptr) {
            const uint64_t pg_id = pos >> v.page_shift;
            const uint64_t loc = pos & static_cast<uint64_t>(v.page_mask);
            uint8_t* base = v.pages[pg_id] + static_cast<uint64_t>(v.layer_idx) * v.layer_stride_bytes;
            const uint64_t scale_off = (v.split_scale_offset_bytes != 0ull)
                                           ? v.split_scale_offset_bytes
                                           : ((1ull << v.page_shift) * sizeof(DsaFp8KvCodes));
            auto* c = reinterpret_cast<DsaFp8KvCodes*>(base + loc * sizeof(DsaFp8KvCodes));
            auto* s = reinterpret_cast<DsaFp8KvScales*>(base + scale_off + loc * sizeof(DsaFp8KvScales));
            return DsaFp8PtrsRw{c->k0, &s->s_k0};
        }
        auto* c = reinterpret_cast<DsaFp8KvCodes*>(v.contiguous + pos * sizeof(DsaFp8KvCodes));
        auto* s = reinterpret_cast<DsaFp8KvScales*>(v.contiguous + v.split_scale_offset_bytes +
                                                    pos * sizeof(DsaFp8KvScales));
        return DsaFp8PtrsRw{c->k0, &s->s_k0};
    }
    DsaFp8KvRow* row = kv_fp8_row_rw(v, pos);
    return DsaFp8PtrsRw{row->k0, &row->s_k0};
}

__device__ __forceinline__ DsaFp8PtrsRo kv_fp8_ptrs_ro(const DsaKvView& v, uint64_t pos) {
    const DsaFp8PtrsRw p = kv_fp8_ptrs_rw(v, pos);
    return DsaFp8PtrsRo{p.codes, p.scales};
}

inline bool is_fp8_kv_format(DsaKvFormat fmt) {
    return fmt == DsaKvFormat::Fp8_528 || fmt == DsaKvFormat::Fp8_528_Split;
}

inline bool validate_fp8_split_view(const DsaKvView& v, const char* fn, std::string& err) {
    if (v.format == DsaKvFormat::Fp8_528_Split && v.pages == nullptr && v.split_scale_offset_bytes == 0ull) {
        err = std::string(fn) + ": Fp8_528_Split contiguous view requires split_scale_offset_bytes > 0";
        return false;
    }
    return true;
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
__device__ __forceinline__ uint32_t dsa_smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void dsa_cp_async_16b_cg(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = dsa_smem_u32_addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void dsa_cp_async_8b_ca(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = dsa_smem_u32_addr(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

[[maybe_unused]] __device__ __forceinline__ void dsa_cp_async_4b_ca(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t smem_addr = dsa_smem_u32_addr(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void dsa_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void dsa_cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void dsa_cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void dsa_ldmatrix_x4(uint32_t& r0,
                                                uint32_t& r1,
                                                uint32_t& r2,
                                                uint32_t& r3,
                                                const void* ptr) {
    const uint32_t addr = dsa_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void dsa_ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = dsa_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

__device__ __forceinline__ void dsa_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    const uint32_t addr = dsa_smem_u32_addr(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
}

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

__device__ __forceinline__ void mma_m16n8k16_f16(float& d0,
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
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <bool UseQmmaSf = true>
__device__ __forceinline__ void mma_m16n8k32_fp8(float& d0,
                                                 float& d1,
                                                 float& d2,
                                                 float& d3,
                                                 uint32_t a0,
                                                 uint32_t a1,
                                                 uint32_t a2,
                                                 uint32_t a3,
                                                 uint32_t b0,
                                                 uint32_t b1) {
#if __CUDA_ARCH__ >= 1200
    if constexpr (UseQmmaSf) {
        // Blackwell sm_120a full-rate QMMA.SF with constant UE8M0 unit scales (0x7f = 1.0).
        constexpr uint32_t kUnitScaleUe8m0 = 0x7f7f7f7fu;
        asm volatile(
            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
            "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
            "%10, {0, 0}, %11, {0, 0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
              "r"(kUnitScaleUe8m0), "r"(kUnitScaleUe8m0));
        return;
    }
#endif
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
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
                                            const int32_t* __restrict__ base_pos_dev,
                                            float eps) {
    const uint64_t t = blockIdx.x;
    const uint32_t d = threadIdx.x;  // 0..127
    const uint32_t wid = d >> 5;     // 0..3
    const uint32_t lane = d & 31u;
    __shared__ float s_red[4];
    ::extensa::pdl_wait();
    const uint64_t eff_base = base_pos_dev ? static_cast<uint64_t>(*base_pos_dev) : base_pos;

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

    DsaIdxKRow* row = idx_kv_row_rw(idx_kv, eff_base + t);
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
// 5b. FP8 Tensor-Core Lightning Indexer Scoring (sm_120a QMMA.SF / sm_89 QMMA)
//     Direct H_idx = 4 (Nano) & 8 (Flash), 2-stage cp.async.ca 4B (4B-aligned 132B DsaIdxKRow),
//     0-bank-conflict s_k[2][KTile][144], ReLU BEFORE negative-capable w_tilde multiply.
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#define EXTENSA_DSA_HAVE_FP8_TC 1
#else
#define EXTENSA_DSA_HAVE_FP8_TC 0
#endif

template <uint32_t HIdx, bool UseQmmaSf>
__global__ void __launch_bounds__(256, 2)
dsa_indexer_score_fp8tc_prefill_kernel(const uint8_t* __restrict__ q_fp8,
                                       const float* __restrict__ w_tilde,
                                       DsaIdxKvView idx_kv,
                                       float* __restrict__ scores_out,
                                       uint64_t scores_stride,
                                       uint64_t base_pos,
                                       uint32_t batch,
                                       uint32_t topk) {
    static_assert(HIdx == 4u || HIdx == 8u, "FP8-TC indexer supports HIdx=4 or 8");
#if EXTENSA_DSA_HAVE_FP8_TC
    constexpr uint32_t kQTile = (HIdx == 4u) ? 32u : 16u;  // kQTile * HIdx == 128 rows = 8 x M=16 tiles
    constexpr uint32_t kKTile = 64u;
    constexpr uint32_t kQPerTile = 16u / HIdx;             // 4 (HIdx=4) or 2 (HIdx=8)

    struct alignas(16) IdxFp8TcPrefillSmem {
        union {
            alignas(16) uint8_t s_q[kQTile][HIdx][128];    // 16,384 B (live prologue only)
            struct {
                alignas(16) uint8_t data[2][kKTile][144];  // 18,432 B (36 words/row -> 0 bank conflicts)
                alignas(16) float sc[2][kKTile];           //    512 B
            } k;                                           // 18,944 B
        } u;
        alignas(16) float s_w[kQTile][HIdx];               //    512 B
        alignas(16) uint64_t s_sl[kQTile];                 //    256 B
        uint32_t s_any_active;
    };
    static_assert(sizeof(IdxFp8TcPrefillSmem) <= 24u * 1024u, "IdxFp8TcPrefillSmem must fit <= 24 KiB");
    __shared__ IdxFp8TcPrefillSmem sm;

    const uint32_t q_base = blockIdx.y * kQTile;
    const uint32_t local_batch = (q_base < batch) ? min(kQTile, batch - q_base) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    ::extensa::pdl_wait();
    if (local_batch == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint64_t max_seq = base_pos + static_cast<uint64_t>(q_base + local_batch);
    const uint64_t n_tiles = (max_seq + static_cast<uint64_t>(kKTile) - 1ull) / static_cast<uint64_t>(kKTile);
    if (static_cast<uint64_t>(blockIdx.x) >= n_tiles || max_seq <= static_cast<uint64_t>(topk)) {
        ::extensa::pdl_trigger();
        return;
    }

    if (tid == 0u) sm.s_any_active = 0u;
    __syncthreads();

    if (tid < local_batch) {
        const uint64_t sl = base_pos + static_cast<uint64_t>(q_base + tid) + 1ull;
        sm.s_sl[tid] = sl;
        if (sl > static_cast<uint64_t>(topk)) atomicOr(&sm.s_any_active, 1u);
    }
    const uint32_t total_qh = local_batch * HIdx;
    if (tid < total_qh) {
        const uint32_t qb = tid / HIdx;
        const uint32_t h = tid - qb * HIdx;
        sm.s_w[qb][h] = w_tilde[static_cast<uint64_t>(q_base + qb) * HIdx + h];
    }
    const uint32_t total_q_words = total_qh * 32u;
    for (uint32_t i = tid; i < total_q_words; i += 256u) {
        const uint32_t word = i & 31u;
        const uint32_t qh = i >> 5;
        const uint32_t qb = qh / HIdx;
        const uint32_t h = qh - qb * HIdx;
        const uint64_t src_off = (static_cast<uint64_t>(q_base + qb) * HIdx + h) * 128ull + word * 4ull;
        reinterpret_cast<uint32_t*>(&sm.u.s_q[qb][h][0])[word] =
            *reinterpret_cast<const uint32_t*>(q_fp8 + src_off);
    }
    __syncthreads();

    if (sm.s_any_active == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    // 4 M-groups (each owns 2 M=16 tiles) x 2 N-warps (each owns 32 keys = 4 N=8 tiles).
    const uint32_t m_grp = wid >> 1;
    const uint32_t nw = wid & 1u;
    const uint32_t h_loc = (HIdx == 4u) ? (grp & 3u) : grp;

    uint32_t bl_lo[2], bl_hi[2];
    bool valid_lo[2], valid_hi[2];
    uint64_t row_sl_lo[2], row_sl_hi[2];
    float w_lo[2], w_hi[2];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t tbase = m_grp * (2u * kQPerTile) + mt * kQPerTile;
        if constexpr (HIdx == 4u) {
            bl_lo[mt] = tbase + (grp >> 2);
            bl_hi[mt] = tbase + 2u + (grp >> 2);
        } else {
            bl_lo[mt] = tbase;
            bl_hi[mt] = tbase + 1u;
        }
        valid_lo[mt] = false;
        valid_hi[mt] = false;
        row_sl_lo[mt] = 0ull;
        row_sl_hi[mt] = 0ull;
        if (bl_lo[mt] < local_batch) {
            const uint64_t sl = sm.s_sl[bl_lo[mt]];
            valid_lo[mt] = (sl > static_cast<uint64_t>(topk));
            row_sl_lo[mt] = sl;
        }
        if (bl_hi[mt] < local_batch) {
            const uint64_t sl = sm.s_sl[bl_hi[mt]];
            valid_hi[mt] = (sl > static_cast<uint64_t>(topk));
            row_sl_hi[mt] = sl;
        }
        w_lo[mt] = valid_lo[mt] ? sm.s_w[bl_lo[mt]][h_loc] : 0.0f;
        w_hi[mt] = valid_hi[mt] ? sm.s_w[bl_hi[mt]][h_loc] : 0.0f;
    }

    uint32_t qa[2][4][4];
#pragma unroll
    for (uint32_t mt = 0u; mt < 2u; ++mt) {
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            qa[mt][ki][0] = valid_lo[mt] ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_lo[mt]][h_loc][ko + t4 * 4u]) : 0u;
            qa[mt][ki][1] = valid_hi[mt] ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_hi[mt]][h_loc][ko + t4 * 4u]) : 0u;
            qa[mt][ki][2] = valid_lo[mt] ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_lo[mt]][h_loc][ko + 16u + t4 * 4u]) : 0u;
            qa[mt][ki][3] = valid_hi[mt] ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_hi[mt]][h_loc][ko + 16u + t4 * 4u]) : 0u;
        }
    }
    // Wait until all warps finish reading s_q before reusing union storage for s_k!
    __syncthreads();

    auto issue_k_tile = [&](uint64_t tile_idx, uint32_t buf) {
        const uint64_t gb = tile_idx * static_cast<uint64_t>(kKTile);
#pragma unroll
        for (uint32_t r = 0u; r < 8u; ++r) {
            const uint32_t gl = wid + r * 8u;
            const uint64_t g = gb + gl;
            if (g < max_seq) {
                const DsaIdxKRow* krow = idx_kv_row_ro(idx_kv, g);
                dsa_cp_async_4b_ca(&sm.u.k.data[buf][gl][lane * 4u], krow->k_fp8 + lane * 4u);
                if (lane == 0u) dsa_cp_async_4b_ca(&sm.u.k.sc[buf][gl], &krow->scale);
            } else {
                reinterpret_cast<uint32_t*>(&sm.u.k.data[buf][gl][0])[lane] = 0u;
                if (lane == 0u) sm.u.k.sc[buf][gl] = 0.0f;
            }
        }
        dsa_cp_async_commit();
    };

    issue_k_tile(static_cast<uint64_t>(blockIdx.x), 0u);
    dsa_cp_async_wait0();
    __syncthreads();

    uint32_t buf = 0u;
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < n_tiles; tile += gridDim.x, buf ^= 1u) {
        const uint64_t next_tile = tile + gridDim.x;
        if (next_tile < n_tiles) {
            issue_k_tile(next_tile, buf ^ 1u);
        }
        const uint64_t gb = tile * static_cast<uint64_t>(kKTile);

#pragma unroll 2
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t kr = nw * 32u + nt * 8u + grp;
            const uint32_t c0 = nw * 32u + nt * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const float ksc0 = sm.u.k.sc[buf][c0];
            const float ksc1 = sm.u.k.sc[buf][c1];
            const uint64_t g0 = gb + c0;
            const uint64_t g1 = gb + c1;

            float d0[2] = {0.0f, 0.0f};
            float d1[2] = {0.0f, 0.0f};
            float d2[2] = {0.0f, 0.0f};
            float d3[2] = {0.0f, 0.0f};

#pragma unroll
            for (uint32_t ki = 0u; ki < 4u; ++ki) {
                const uint32_t ko = ki * 32u;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.data[buf][kr][ko + t4 * 4u]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.data[buf][kr][ko + 16u + t4 * 4u]);
                mma_m16n8k32_fp8<UseQmmaSf>(d0[0], d1[0], d2[0], d3[0],
                                            qa[0][ki][0], qa[0][ki][1], qa[0][ki][2], qa[0][ki][3], b0, b1);
                mma_m16n8k32_fp8<UseQmmaSf>(d0[1], d1[1], d2[1], d3[1],
                                            qa[1][ki][0], qa[1][ki][1], qa[1][ki][2], qa[1][ki][3], b0, b1);
            }

#pragma unroll
            for (uint32_t mt = 0u; mt < 2u; ++mt) {
                float r0 = (d0[mt] > 0.0f ? d0[mt] : 0.0f) * w_lo[mt];
                float r1 = (d1[mt] > 0.0f ? d1[mt] : 0.0f) * w_lo[mt];
                r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
                r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
                r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
                r1 += __shfl_xor_sync(0xffffffffu, r1, 8);
                if constexpr (HIdx == 8u) {
                    r0 += __shfl_xor_sync(0xffffffffu, r0, 16);
                    r1 += __shfl_xor_sync(0xffffffffu, r1, 16);
                }

                float r2 = (d2[mt] > 0.0f ? d2[mt] : 0.0f) * w_hi[mt];
                float r3 = (d3[mt] > 0.0f ? d3[mt] : 0.0f) * w_hi[mt];
                r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
                r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
                r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
                r3 += __shfl_xor_sync(0xffffffffu, r3, 8);
                if constexpr (HIdx == 8u) {
                    r2 += __shfl_xor_sync(0xffffffffu, r2, 16);
                    r3 += __shfl_xor_sync(0xffffffffu, r3, 16);
                }

                if (valid_lo[mt] && h_loc == 0u) {
                    const uint64_t row_off = static_cast<uint64_t>(q_base + bl_lo[mt]) * scores_stride;
                    if (g0 < row_sl_lo[mt] && g0 < scores_stride) scores_out[row_off + g0] = r0 * ksc0;
                    if (g1 < row_sl_lo[mt] && g1 < scores_stride) scores_out[row_off + g1] = r1 * ksc1;
                }
                if (valid_hi[mt] && h_loc == 0u) {
                    const uint64_t row_off = static_cast<uint64_t>(q_base + bl_hi[mt]) * scores_stride;
                    if (g0 < row_sl_hi[mt] && g0 < scores_stride) scores_out[row_off + g0] = r2 * ksc0;
                    if (g1 < row_sl_hi[mt] && g1 < scores_stride) scores_out[row_off + g1] = r3 * ksc1;
                }
            }
        }

        if (next_tile < n_tiles) {
            dsa_cp_async_wait0();
            __syncthreads();
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) q_fp8; (void) w_tilde; (void) idx_kv; (void) scores_out;
    (void) scores_stride; (void) base_pos; (void) batch; (void) topk;
#endif
}

template <uint32_t HIdx, bool UseQmmaSf>
__global__ void __launch_bounds__(256, 3)
dsa_indexer_score_fp8tc_window_kernel(const uint8_t* __restrict__ q_fp8,
                                      const float* __restrict__ w_tilde,
                                      DsaIdxKvView idx_kv,
                                      float* __restrict__ scores_out,
                                      uint64_t scores_stride,
                                      uint64_t base_pos,
                                      uint32_t batch,
                                      uint32_t topk) {
    static_assert(HIdx == 4u || HIdx == 8u, "FP8-TC indexer supports HIdx=4 or 8");
#if EXTENSA_DSA_HAVE_FP8_TC
    constexpr uint32_t kQTile = (HIdx == 4u) ? 8u : 4u;    // kQTile * HIdx == 32 rows = 2 x M=16 tiles
    constexpr uint32_t kKTile = 32u;
    constexpr uint32_t kQPerTile = 16u / HIdx;             // 4 (HIdx=4) or 2 (HIdx=8)

    struct alignas(16) IdxFp8TcWinSmem {
        union {
            alignas(16) uint8_t s_q[kQTile][HIdx][128];    // 4,096 B
            struct {
                alignas(16) uint8_t data[2][kKTile][144];  // 9,216 B
                alignas(16) float sc[2][kKTile];           //   256 B
            } k;                                           // 9,472 B
        } u;
        alignas(16) float s_w[kQTile][HIdx];               //   128 B
        alignas(16) uint64_t s_sl[kQTile];                 //    64 B
        uint32_t s_any_active;
    };
    static_assert(sizeof(IdxFp8TcWinSmem) <= 12u * 1024u, "IdxFp8TcWinSmem must fit <= 12 KiB");
    __shared__ IdxFp8TcWinSmem sm;

    const uint32_t q_base = blockIdx.y * kQTile;
    const uint32_t local_batch = (q_base < batch) ? min(kQTile, batch - q_base) : 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;
    const uint32_t t4 = lane & 3u;

    ::extensa::pdl_wait();
    if (local_batch == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint64_t max_seq = base_pos + static_cast<uint64_t>(q_base + local_batch);
    const uint64_t n_tiles = (max_seq + static_cast<uint64_t>(kKTile) - 1ull) / static_cast<uint64_t>(kKTile);
    if (static_cast<uint64_t>(blockIdx.x) >= n_tiles || max_seq <= static_cast<uint64_t>(topk)) {
        ::extensa::pdl_trigger();
        return;
    }

    if (tid == 0u) sm.s_any_active = 0u;
    __syncthreads();

    if (tid < local_batch) {
        const uint64_t sl = base_pos + static_cast<uint64_t>(q_base + tid) + 1ull;
        sm.s_sl[tid] = sl;
        if (sl > static_cast<uint64_t>(topk)) atomicOr(&sm.s_any_active, 1u);
    }
    const uint32_t total_qh = local_batch * HIdx;
    if (tid < total_qh) {
        const uint32_t qb = tid / HIdx;
        const uint32_t h = tid - qb * HIdx;
        sm.s_w[qb][h] = w_tilde[static_cast<uint64_t>(q_base + qb) * HIdx + h];
    }
    const uint32_t total_q_words = total_qh * 32u;
    for (uint32_t i = tid; i < total_q_words; i += 256u) {
        const uint32_t word = i & 31u;
        const uint32_t qh = i >> 5;
        const uint32_t qb = qh / HIdx;
        const uint32_t h = qh - qb * HIdx;
        const uint64_t src_off = (static_cast<uint64_t>(q_base + qb) * HIdx + h) * 128ull + word * 4ull;
        reinterpret_cast<uint32_t*>(&sm.u.s_q[qb][h][0])[word] =
            *reinterpret_cast<const uint32_t*>(q_fp8 + src_off);
    }
    __syncthreads();

    if (sm.s_any_active == 0u) {
        ::extensa::pdl_trigger();
        return;
    }

    // 2 M-groups (1 M=16 tile each) x 4 N-warps (8 keys each = 32 keys/tile).
    const uint32_t m_grp = wid >> 2;
    const uint32_t nw = wid & 3u;
    const uint32_t h_loc = (HIdx == 4u) ? (grp & 3u) : grp;
    const uint32_t tbase = m_grp * kQPerTile;
    const uint32_t bl_lo = (HIdx == 4u) ? (tbase + (grp >> 2)) : tbase;
    const uint32_t bl_hi = (HIdx == 4u) ? (tbase + 2u + (grp >> 2)) : (tbase + 1u);
    const uint64_t row_sl_lo = (bl_lo < local_batch) ? sm.s_sl[bl_lo] : 0ull;
    const uint64_t row_sl_hi = (bl_hi < local_batch) ? sm.s_sl[bl_hi] : 0ull;
    const bool valid_lo = (bl_lo < local_batch) && (row_sl_lo > static_cast<uint64_t>(topk));
    const bool valid_hi = (bl_hi < local_batch) && (row_sl_hi > static_cast<uint64_t>(topk));
    const float w_lo = valid_lo ? sm.s_w[bl_lo][h_loc] : 0.0f;
    const float w_hi = valid_hi ? sm.s_w[bl_hi][h_loc] : 0.0f;

    uint32_t qa[4][4];
#pragma unroll
    for (uint32_t ki = 0u; ki < 4u; ++ki) {
        const uint32_t ko = ki * 32u;
        qa[ki][0] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_lo][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][1] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_hi][h_loc][ko + t4 * 4u]) : 0u;
        qa[ki][2] = valid_lo ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_lo][h_loc][ko + 16u + t4 * 4u]) : 0u;
        qa[ki][3] = valid_hi ? *reinterpret_cast<const uint32_t*>(&sm.u.s_q[bl_hi][h_loc][ko + 16u + t4 * 4u]) : 0u;
    }
    __syncthreads();

    auto issue_k_tile = [&](uint64_t tile_idx, uint32_t buf) {
        const uint64_t gb = tile_idx * static_cast<uint64_t>(kKTile);
#pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint32_t gl = wid + r * 8u;
            const uint64_t g = gb + gl;
            if (g < max_seq) {
                const DsaIdxKRow* krow = idx_kv_row_ro(idx_kv, g);
                dsa_cp_async_4b_ca(&sm.u.k.data[buf][gl][lane * 4u], krow->k_fp8 + lane * 4u);
                if (lane == 0u) dsa_cp_async_4b_ca(&sm.u.k.sc[buf][gl], &krow->scale);
            } else {
                reinterpret_cast<uint32_t*>(&sm.u.k.data[buf][gl][0])[lane] = 0u;
                if (lane == 0u) sm.u.k.sc[buf][gl] = 0.0f;
            }
        }
        dsa_cp_async_commit();
    };

    issue_k_tile(static_cast<uint64_t>(blockIdx.x), 0u);
    dsa_cp_async_wait0();
    __syncthreads();

    uint32_t buf = 0u;
    for (uint64_t tile = static_cast<uint64_t>(blockIdx.x); tile < n_tiles; tile += gridDim.x, buf ^= 1u) {
        const uint64_t next_tile = tile + gridDim.x;
        if (next_tile < n_tiles) {
            issue_k_tile(next_tile, buf ^ 1u);
        }
        const uint64_t gb = tile * static_cast<uint64_t>(kKTile);
        const uint32_t kr = nw * 8u + grp;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (uint32_t ki = 0u; ki < 4u; ++ki) {
            const uint32_t ko = ki * 32u;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.u.k.data[buf][kr][ko + t4 * 4u]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.u.k.data[buf][kr][ko + 16u + t4 * 4u]);
            mma_m16n8k32_fp8<UseQmmaSf>(d0, d1, d2, d3, qa[ki][0], qa[ki][1], qa[ki][2], qa[ki][3], b0, b1);
        }

        const uint32_t c0 = nw * 8u + t4 * 2u;
        const uint32_t c1 = c0 + 1u;
        const float ksc0 = sm.u.k.sc[buf][c0];
        const float ksc1 = sm.u.k.sc[buf][c1];
        const uint64_t g0 = gb + c0;
        const uint64_t g1 = gb + c1;

        float r0 = (d0 > 0.0f ? d0 : 0.0f) * w_lo;
        float r1 = (d1 > 0.0f ? d1 : 0.0f) * w_lo;
        r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
        r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
        r1 += __shfl_xor_sync(0xffffffffu, r1, 8);
        if constexpr (HIdx == 8u) {
            r0 += __shfl_xor_sync(0xffffffffu, r0, 16);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 16);
        }

        float r2 = (d2 > 0.0f ? d2 : 0.0f) * w_hi;
        float r3 = (d3 > 0.0f ? d3 : 0.0f) * w_hi;
        r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
        r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
        r3 += __shfl_xor_sync(0xffffffffu, r3, 8);
        if constexpr (HIdx == 8u) {
            r2 += __shfl_xor_sync(0xffffffffu, r2, 16);
            r3 += __shfl_xor_sync(0xffffffffu, r3, 16);
        }

        if (valid_lo && h_loc == 0u) {
            const uint64_t row_off = static_cast<uint64_t>(q_base + bl_lo) * scores_stride;
            if (g0 < row_sl_lo && g0 < scores_stride) scores_out[row_off + g0] = r0 * ksc0;
            if (g1 < row_sl_lo && g1 < scores_stride) scores_out[row_off + g1] = r1 * ksc1;
        }
        if (valid_hi && h_loc == 0u) {
            const uint64_t row_off = static_cast<uint64_t>(q_base + bl_hi) * scores_stride;
            if (g0 < row_sl_hi && g0 < scores_stride) scores_out[row_off + g0] = r2 * ksc0;
            if (g1 < row_sl_hi && g1 < scores_stride) scores_out[row_off + g1] = r3 * ksc1;
        }

        if (next_tile < n_tiles) {
            dsa_cp_async_wait0();
            __syncthreads();
        }
    }
    ::extensa::pdl_trigger();
#else
    (void) q_fp8; (void) w_tilde; (void) idx_kv; (void) scores_out;
    (void) scores_stride; (void) base_pos; (void) batch; (void) topk;
#endif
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

// Exact streaming 4-pass 8-bit radix top-K + ascending compaction (used by legacy path and GVR Case 3 fallback).
__device__ __forceinline__ void dsa_radix_select_streaming_256(const float* __restrict__ scores,
                                                               uint64_t seq_len,
                                                               uint32_t topk,
                                                               int32_t* __restrict__ out_idx,
                                                               const int32_t* __restrict__ cand_pos,
                                                               uint32_t tid,
                                                               uint32_t wid,
                                                               uint32_t lane,
                                                               uint32_t* s_hist,
                                                               uint32_t* s_meta) {
    uint32_t prefix = 0u;
    uint32_t rem_need = topk;
    bool exact_done = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
        for (uint64_t base = 0ull; base < seq_len; base += 256ull) {
            const uint64_t pos = base + tid;
            const uint32_t k = (pos < seq_len) ? f32_to_order_key(scores[pos]) : 0u;
            const bool active = (pos < seq_len) && ((k & mask) == prefix);
            hist_add_bin_warp(s_hist, active, (k >> shift) & 0xFFu, lane);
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
    for (uint64_t base = 0ull; base < seq_len && out_n < topk; base += 256ull) {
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
                    hist_add_bin_warp(s_hist, active, (k >> shift) & 0xFFu, lane);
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
        dsa_radix_select_streaming_256(scores, seq_len, topk, out_idx, cand_pos, tid, wid, lane, s_hist, s_meta);
    }
    ::extensa::pdl_trigger();
}

// ============================================================================
// 6b. 2-Launch Bit-Exact GVR (Guess-Verify-Refine) Top-K Selector
//     1 single float4 pass over scores_ (vs 5-pass streaming radix / 3-launch tiled),
//     exact (score, ~idx) tie-breaking & ascending logical-position order.
//     Publication fence order: writer __threadfence() -> CTA __syncthreads() -> atomicAdd(done_cnt).
// ============================================================================
struct alignas(256) DsaGvrRowState {
    uint32_t cand_idx[kDsaGvrCandCap];  // 16,384 B
    uint32_t t0_key;
    uint32_t gt_cnt;
    uint32_t cand_cnt;
    uint32_t done_cnt;
    uint32_t _pad[60];
};
static_assert(sizeof(DsaGvrRowState) == 16640u, "DsaGvrRowState layout check");

__device__ uint32_t g_dsa_gvr_warm_t[8] = {0u};

template <uint32_t MaxChunks>
__device__ __forceinline__ void gvr_radix_select_reg_256(const uint32_t (&reg_k)[MaxChunks],
                                                         uint32_t valid_mask,
                                                         uint32_t n_chunks,
                                                         uint32_t target_k,
                                                         uint32_t tid,
                                                         uint32_t wid,
                                                         uint32_t lane,
                                                         uint32_t* s_hist,
                                                         uint32_t* s_meta,
                                                         uint32_t& out_thresh,
                                                         uint32_t& out_eq_quota,
                                                         bool& out_exact_done) {
    uint32_t prefix = 0u;
    uint32_t rem_need = target_k;
    bool exact_done = false;
    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        const uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();
#pragma unroll
        for (uint32_t ci = 0u; ci < MaxChunks; ++ci) {
            if (ci < n_chunks) {
                const uint32_t k = reg_k[ci];
                const bool active = (((valid_mask >> ci) & 1u) != 0u) && ((k & mask) == prefix);
                hist_add_bin_warp(s_hist, active, (k >> shift) & 0xFFu, lane);
            }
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
    out_thresh = prefix;
    out_eq_quota = rem_need;
    out_exact_done = exact_done;
}

// Launch 1: Stratified float4 sample lower-bound threshold guess + state reset.
__global__ void __launch_bounds__(256, 2)
dsa_gvr_guess_kernel(const float* __restrict__ scores_all,
                     uint64_t scores_stride,
                     DsaGvrRowState* __restrict__ states,
                     uint64_t base_pos,
                     uint32_t topk,
                     uint32_t warm_slot,
                     bool use_warm) {
    const uint64_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t seq_len64 = base_pos + row + 1ull;
    DsaGvrRowState* st = states + row;

    ::extensa::pdl_wait();
    if (topk == 0u || seq_len64 <= static_cast<uint64_t>(topk) || seq_len64 > 0x7FFFFFFFull) {
        if (tid == 0u) {
            st->t0_key = 0u;
            st->gt_cnt = 0u;
            st->cand_cnt = 0u;
            st->done_cnt = 0u;
        }
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t seq_len = static_cast<uint32_t>(seq_len64);
    const float* scores = scores_all + row * scores_stride;
    const bool full_sample = (seq_len <= 4096u);
    const bool use_1k = (!full_sample && seq_len <= 16384u);
    const uint32_t n_samp = full_sample ? seq_len : (use_1k ? 1024u : 4096u);
    const uint32_t n_chunks = (n_samp + 255u) >> 8;

    uint32_t sk[16];
    uint32_t sv_mask = 0u;
    const uint32_t t_warm = use_warm ? g_dsa_gvr_warm_t[warm_slot & 7u] : 0u;
    uint32_t loc_warm_ge = 0u;

    if (full_sample) {
#pragma unroll
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
            const uint32_t s = ci * 256u + tid;
            if (s < n_samp) {
                sk[ci] = f32_to_order_key(scores[s]);
                sv_mask |= (1u << ci);
            } else {
                sk[ci] = 0u;
            }
        }
    } else {
        const uint32_t n_grp4 = n_samp >> 2;
        const uint32_t n_blk4 = seq_len >> 2;
        const uint32_t grp_iters = n_grp4 >> 8;  // 1 (1K) or 4 (4K)
        const uint32_t grp_shift = use_1k ? 8u : 10u;
#pragma unroll
        for (uint32_t gi = 0u; gi < 4u; ++gi) {
            if (gi < grp_iters) {
                const uint32_t s4 = gi * 256u + tid;
                const uint32_t bucket_lo = static_cast<uint32_t>((static_cast<uint64_t>(s4) * n_blk4) >> grp_shift);
                const uint32_t bucket_hi = static_cast<uint32_t>((static_cast<uint64_t>(s4 + 1u) * n_blk4) >> grp_shift);
                const uint32_t span = (bucket_hi > bucket_lo) ? (bucket_hi - bucket_lo) : 1u;
                const uint32_t jitter = ((s4 * 2654435761u) >> 16) % span;
                const uint32_t b_base = (bucket_lo + jitter) << 2;
                const float* p = scores + b_base;
                const uint32_t k0 = f32_to_order_key(p[0]);
                const uint32_t k1 = f32_to_order_key(p[1]);
                const uint32_t k2 = f32_to_order_key(p[2]);
                const uint32_t k3 = f32_to_order_key(p[3]);
                sk[gi * 4u + 0u] = k0;
                sk[gi * 4u + 1u] = k1;
                sk[gi * 4u + 2u] = k2;
                sk[gi * 4u + 3u] = k3;
                sv_mask |= (0xFu << (gi * 4u));
                if (t_warm != 0u) {
                    loc_warm_ge += static_cast<uint32_t>(k0 >= t_warm) + static_cast<uint32_t>(k1 >= t_warm) +
                                   static_cast<uint32_t>(k2 >= t_warm) + static_cast<uint32_t>(k3 >= t_warm);
                }
            } else {
                sk[gi * 4u + 0u] = 0u;
                sk[gi * 4u + 1u] = 0u;
                sk[gi * 4u + 2u] = 0u;
                sk[gi * 4u + 3u] = 0u;
            }
        }
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[16];

    uint32_t chosen_t0 = 0u;
    bool warm_hit = false;
    const float samp_f = static_cast<float>(n_samp);
    const float seq_f = static_cast<float>(seq_len);
    const float cap_hi_f = static_cast<float>(kDsaGvrCandCap - 600u);  // 3496 target ceiling inside 4096 cap

    if (!full_sample && t_warm != 0u) {
        uint32_t wg = loc_warm_ge;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) wg += __shfl_xor_sync(0xffffffffu, wg, off);
        if (lane == 0u) s_meta[wid] = wg;
        __syncthreads();
        uint32_t tot_warm = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tot_warm += s_meta[w];
        const float mu = (static_cast<float>(topk) * samp_f) / seq_f;
        const float sigma = sqrtf(fmaxf(mu, 1.0f));
        const uint32_t lo_c = static_cast<uint32_t>(ceilf(mu + 3.0f * sigma + 3.0f));
        const uint32_t hi_c = static_cast<uint32_t>(floorf((cap_hi_f * samp_f) / seq_f));
        if (hi_c >= lo_c && tot_warm >= lo_c && tot_warm <= hi_c) {
            chosen_t0 = t_warm;
            warm_hit = true;
        }
    }

    if (!warm_hit) {
        uint32_t r_target = topk;
        if (!full_sample) {
            const float mu = (static_cast<float>(topk) * samp_f) / seq_f;
            const float sigma = sqrtf(fmaxf(mu, 1.0f));
            const uint32_t lo_c = static_cast<uint32_t>(ceilf(mu + 3.0f * sigma + 3.0f));
            const uint32_t hi_c = static_cast<uint32_t>(floorf((cap_hi_f * samp_f) / seq_f));
            uint32_t ideal = static_cast<uint32_t>(ceilf(mu + 3.5f * sigma + 5.0f));
            if (hi_c > 0u && ideal > hi_c) {
                ideal = (lo_c <= hi_c) ? ((lo_c + hi_c) >> 1) : hi_c;
            }
            const uint32_t min_r = static_cast<uint32_t>(ceilf(mu)) + 2u;
            if (ideal < min_r) ideal = min_r;
            if (ideal >= n_samp) ideal = n_samp - 1u;
            if (ideal == 0u) ideal = 1u;
            r_target = ideal;
        }
        uint32_t dummy_eq = 0u;
        bool dummy_done = false;
        gvr_radix_select_reg_256<16>(sk, sv_mask, n_chunks, r_target, tid, wid, lane,
                                     s_hist, s_meta, chosen_t0, dummy_eq, dummy_done);
    }

    if (tid == 0u) {
        st->t0_key = chosen_t0;
        st->gt_cnt = 0u;
        st->cand_cnt = 0u;
        st->done_cnt = 0u;
    }
    __threadfence();
    __syncthreads();
    ::extensa::pdl_trigger();
}

// Launch 2: Multi-CTA single-pass float4 SMEM-buffered collector + Last-CTA exact refine & bitonic sort.
__global__ void __launch_bounds__(256, 2)
dsa_gvr_collect_refine_kernel(const float* __restrict__ scores_all,
                              uint64_t scores_stride,
                              DsaGvrRowState* __restrict__ states,
                              int32_t* __restrict__ out_indices_all,
                              uint64_t base_pos,
                              uint32_t topk,
                              uint32_t warm_slot,
                              bool update_warm) {
    const uint32_t p = blockIdx.x;
    const uint32_t P = gridDim.x;
    const uint64_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const uint64_t seq_len64 = base_pos + row + 1ull;

    ::extensa::pdl_wait();
    if (topk == 0u || seq_len64 <= static_cast<uint64_t>(topk) || seq_len64 > 0x7FFFFFFFull) {
        ::extensa::pdl_trigger();
        return;
    }

    const uint32_t seq_len = static_cast<uint32_t>(seq_len64);
    const float* scores = scores_all + row * scores_stride;
    int32_t* out_idx = out_indices_all + row * static_cast<uint64_t>(topk);
    DsaGvrRowState* st = states + row;
    const uint32_t t0 = st->t0_key;

    const uint32_t part_size = (seq_len + P - 1u) / P;
    const uint32_t start_p = p * part_size;
    const uint32_t end_p = (start_p < seq_len) ? min(seq_len, start_p + part_size) : start_p;

    __shared__ uint32_t s_sel[kDsaGvrLocalCap];  // 16,384 B (Phase 1: CTA cand buf; Phase 2: sorted winners)
    __shared__ uint32_t s_hist[256];             //  1,024 B
    __shared__ uint32_t s_meta[16];              //     64 B
    __shared__ uint32_t s_loc_cnt;
    __shared__ uint32_t s_g_base;
    __shared__ uint32_t s_is_last;

    if (tid == 0u) s_loc_cnt = 0u;
    __syncthreads();

    auto push_smem = [&](bool ge, uint32_t idx) {
        const uint32_t m = __ballot_sync(0xffffffffu, ge);
        if (m != 0u) {
            const uint32_t cnt = static_cast<uint32_t>(__popc(m));
            uint32_t base_off = 0u;
            if (lane == 0u) base_off = atomicAdd(&s_loc_cnt, cnt);
            base_off = __shfl_sync(0xffffffffu, base_off, 0);
            if (ge) {
                const uint32_t pos = base_off + static_cast<uint32_t>(__popc(m & lane_mask));
                if (pos < kDsaGvrLocalCap) s_sel[pos] = idx;
            }
        }
    };

    uint32_t loc_gt = 0u;
    if (start_p < end_p) {
        uint32_t a_start = 0u, a_end = 0u;
        compute_aligned_f4_bounds(scores, start_p, end_p, a_start, a_end);

        {
            const uint32_t b_lo = start_p + tid;
            const bool v_lo = (b_lo < a_start);
            const uint32_t k_lo = v_lo ? f32_to_order_key(scores[b_lo]) : 0u;
            if (v_lo && k_lo > t0) ++loc_gt;
            push_smem(v_lo && (k_lo >= t0), b_lo);
        }
        {
            const uint32_t b_hi = a_end + tid;
            const bool v_hi = (b_hi < end_p);
            const uint32_t k_hi = v_hi ? f32_to_order_key(scores[b_hi]) : 0u;
            if (v_hi && k_hi > t0) ++loc_gt;
            push_smem(v_hi && (k_hi >= t0), b_hi);
        }

        const uint32_t n_vec = (a_end - a_start) >> 2;
        const uint32_t n_iters = (n_vec + 255u) >> 8;
        const float4* ptr4 = reinterpret_cast<const float4*>(scores + a_start);
        for (uint32_t ci = 0u; ci < n_iters; ++ci) {
            const uint32_t vi = ci * 256u + tid;
            const bool valid = (vi < n_vec);
            const float4 v4 = valid ? ptr4[vi] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t b0 = a_start + (vi << 2);
            const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t k = valid ? f32_to_order_key(vals[j]) : 0u;
                if (valid && (k > t0)) ++loc_gt;
                push_smem(valid && (k >= t0), b0 + j);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_gt += __shfl_xor_sync(0xffffffffu, loc_gt, off);
    if (lane == 0u) s_meta[wid] = loc_gt;
    __syncthreads();

    const uint32_t cta_ge = s_loc_cnt;
    if (tid == 0u) {
        uint32_t b_gt = 0u;
#pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) b_gt += s_meta[w];
        if (b_gt != 0u) atomicAdd(&st->gt_cnt, b_gt);
        const uint32_t add_ge = (cta_ge <= kDsaGvrLocalCap) ? cta_ge : (kDsaGvrCandCap + 1u);
        s_g_base = (add_ge != 0u) ? atomicAdd(&st->cand_cnt, add_ge) : 0u;
    }
    __syncthreads();

    if (cta_ge > 0u && cta_ge <= kDsaGvrLocalCap) {
        const uint32_t g_base = s_g_base;
        if (g_base < kDsaGvrCandCap) {
            const uint32_t copy_n = min(cta_ge, kDsaGvrCandCap - g_base);
            for (uint32_t i = tid; i < copy_n; i += 256u) {
                st->cand_idx[g_base + i] = s_sel[i];
            }
        }
    }
    // B1 publication race fix: every writer thread flushes its own global writes with __threadfence(),
    // then CTA __syncthreads() guarantees ALL threads' fences completed BEFORE thread 0 increments done_cnt!
    __threadfence();
    __syncthreads();

    if (tid == 0u) {
        const uint32_t done = atomicAdd(&st->done_cnt, 1u) + 1u;
        s_is_last = (done == P) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) {
        ::extensa::pdl_trigger();
        return;
    }
    __threadfence();

    // Last CTA: read L2-coherent counts via __ldcg and execute exact Case 1 / Case 2 / Case 3!
    const uint32_t total_ge = __ldcg(&st->cand_cnt);
    const uint32_t total_gt = __ldcg(&st->gt_cnt);

    // Case 1 (Fast Path, 99.9%+): all Top-K candidates + ties reside in st->cand_idx[0 .. total_ge - 1]!
    if (total_ge >= topk && total_ge <= kDsaGvrCandCap) {
        const uint32_t n_chunks = (total_ge + 255u) >> 8;
        uint32_t c_idx[16];
        uint32_t c_key[16];
        uint32_t c_vmask = 0u;
#pragma unroll
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
            const uint32_t pos = ci * 256u + tid;
            if (pos < total_ge) {
                const uint32_t b = __ldcg(&st->cand_idx[pos]);
                c_idx[ci] = b;
                c_key[ci] = f32_to_order_key(scores[b]);
                c_vmask |= (1u << ci);
            } else {
                c_idx[ci] = 0u;
                c_key[ci] = 0u;
            }
        }

        uint32_t thresh = 0u;
        uint32_t eq_quota = 0u;
        bool exact_done = false;
        gvr_radix_select_reg_256<16>(c_key, c_vmask, n_chunks, topk, tid, wid, lane,
                                     s_hist, s_meta, thresh, eq_quota, exact_done);

        if (update_warm && row == 0ull && tid == 0u) {
            if (total_ge >= topk + 128u && total_ge <= (kDsaGvrCandCap - 600u)) {
                g_dsa_gvr_warm_t[warm_slot & 7u] = t0;
            } else {
                g_dsa_gvr_warm_t[warm_slot & 7u] = thresh;
            }
        }

        // Exact (score, ~idx) smallest-index tie-breaking when multiple candidates tie at thresh!
        uint32_t b_cut = 0xFFFFFFFFu;
        if (!exact_done) {
            uint32_t eq_inv_idx[16];
            uint32_t eq_vmask = 0u;
#pragma unroll
            for (uint32_t ci = 0u; ci < 16u; ++ci) {
                const bool is_eq = (ci < n_chunks) && (((c_vmask >> ci) & 1u) != 0u) && (c_key[ci] == thresh);
                if (is_eq) {
                    eq_vmask |= (1u << ci);
                    eq_inv_idx[ci] = ~c_idx[ci];
                } else {
                    eq_inv_idx[ci] = 0u;
                }
            }
            uint32_t inv_cut = 0u;
            uint32_t dummy_eq = 0u;
            bool dummy_done = false;
            gvr_radix_select_reg_256<16>(eq_inv_idx, eq_vmask, n_chunks, eq_quota, tid, wid, lane,
                                         s_hist, s_meta, inv_cut, dummy_eq, dummy_done);
            b_cut = ~inv_cut;
        }

        uint32_t P2 = 1u;
        while (P2 < topk) P2 <<= 1;
        for (uint32_t i = tid; i < P2; i += 256u) s_sel[i] = 0xFFFFFFFFu;
        __syncthreads();

        uint32_t sel_off = 0u;
#pragma unroll
        for (uint32_t ci = 0u; ci < 16u; ++ci) {
            if (ci < n_chunks) {
                const bool v = ((c_vmask >> ci) & 1u) != 0u;
                const bool take = v &&
                    ((c_key[ci] > thresh) || (c_key[ci] == thresh && (exact_done || c_idx[ci] <= b_cut)));
                uint32_t chunk_take = 0u;
                const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
                if (take && (sel_off + take_rank) < P2) {
                    s_sel[sel_off + take_rank] = c_idx[ci];
                }
                sel_off += chunk_take;
            }
        }
        __syncthreads();

        // In-SMEM bitonic sort ascending on s_sel[0 .. P2 - 1] (P2 <= 2048).
        for (uint32_t k = 2u; k <= P2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = tid; i < (P2 >> 1); i += 256u) {
                    const uint32_t lo = ((i & ~(j - 1u)) << 1) | (i & (j - 1u));
                    const uint32_t hi = lo | j;
                    const bool dir_asc = ((lo & k) == 0u);
                    const uint32_t a = s_sel[lo];
                    const uint32_t b = s_sel[hi];
                    if ((a > b) == dir_asc) {
                        s_sel[lo] = b;
                        s_sel[hi] = a;
                    }
                }
                __syncthreads();
            }
        }

        for (uint32_t i = tid; i < topk; i += 256u) {
            out_idx[i] = static_cast<int32_t>(s_sel[i]);
        }
        ::extensa::pdl_trigger();
        return;
    }

    // Case 2 (Exact Massive-Tie Fast Path): total_gt < topk <= total_ge -> t0 IS exact T*!
    if (total_gt < topk && total_ge >= topk) {
        const uint32_t eq_quota = topk - total_gt;
        uint32_t out_n = 0u;
        uint32_t eq_so_far = 0u;
        for (uint32_t base = 0u; base < seq_len && out_n < topk; base += 256u) {
            const uint32_t pos = base + tid;
            const bool valid = (pos < seq_len);
            const uint32_t k = valid ? f32_to_order_key(scores[pos]) : 0u;
            const bool is_gt = valid && (k > t0);
            const bool is_eq = valid && (k == t0);
            uint32_t chunk_eq = 0u;
            const uint32_t eq_rank = block_exclusive_scan_bool_256(is_eq, wid, lane, s_meta, chunk_eq);
            const bool take = is_gt || (is_eq && (eq_so_far + eq_rank < eq_quota));
            eq_so_far += chunk_eq;
            uint32_t chunk_take = 0u;
            const uint32_t take_rank = block_exclusive_scan_bool_256(take, wid, lane, s_meta, chunk_take);
            if (take && (out_n + take_rank) < topk) {
                out_idx[out_n + take_rank] = static_cast<int32_t>(pos);
            }
            out_n += chunk_take;
        }
        ::extensa::pdl_trigger();
        return;
    }

    // Case 3 (Ultra-rare exact fallback on adversarial distributions): in-place exact radix select!
    dsa_radix_select_streaming_256(scores, seq_len64, topk, out_idx, nullptr, tid, wid, lane, s_hist, s_meta);
    ::extensa::pdl_trigger();
}

// ============================================================================
// 7. Main KV Append (528 B fp8_ds_mla with amax_floor=0.0 OR 1024 B BF16)
// ============================================================================
template <bool InBf16>
__global__ void dsa_kv_append_fp8_kernel(const void* __restrict__ k_in,
                                         const void* __restrict__ v_in,
                                         DsaKvView kv,
                                         uint64_t base_pos,
                                         const int32_t* __restrict__ base_pos_dev) {
    const uint64_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t half = tid >> 7;    // 0 or 1 (128 dims each)
    const uint32_t loc = tid & 127u;
    const uint32_t wid = tid >> 5;     // 0..7 (0..3 in half 0, 4..7 in half 1)
    const uint32_t lane = tid & 31u;
    __shared__ float s_am[8];
    ::extensa::pdl_wait();

    const uint64_t eff_base = base_pos_dev ? static_cast<uint64_t>(*base_pos_dev) : base_pos;
    const DsaFp8PtrsRw dst = kv_fp8_ptrs_rw(kv, eff_base + t);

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
    dst.codes[tid] = qk;
    if (loc == 0u) dst.scales[half] = sk;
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
    dst.codes[256u + tid] = qv;
    if (loc == 0u) dst.scales[2u + half] = sv;
    ::extensa::pdl_trigger();
}

template <bool InBf16>
__global__ void dsa_kv_append_bf16_kernel(const void* __restrict__ k_in,
                                          const void* __restrict__ v_in,
                                          DsaKvView kv,
                                          uint64_t base_pos,
                                          const int32_t* __restrict__ base_pos_dev) {
    const uint64_t t = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..255
    ::extensa::pdl_wait();
    const uint64_t eff_base = base_pos_dev ? static_cast<uint64_t>(*base_pos_dev) : base_pos;
    DsaBf16KvRow* row = kv_bf16_row_rw(kv, eff_base + t);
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
                                                  uint64_t start_row,
                                                  uint64_t num_rows) {
    const uint32_t tid = threadIdx.x;  // 0..255
    const uint32_t half = tid >> 7;
    for (uint64_t off = blockIdx.x; off < num_rows; off += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t r = start_row + off;
        const DsaFp8PtrsRo src = kv_fp8_ptrs_ro(fp8_kv, r);
        DsaBf16KvRow* dst = bf16_ws + r;
        const float sk = src.scales[half];
        const float sv = src.scales[2u + half];
        const uint8_t kb = src.codes[tid];
        const uint8_t vb = src.codes[256u + tid];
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

// Bit-exact 0-ULP gather of FP8 KV rows (paged/interleaved/host-mapped) into a contiguous VRAM
// Fp8_528_Split workspace so dsa_mqa_prefill_fp8_tc runs with UseCpAsync=true at full GDDR7 BW.
__global__ void dsa_kv_gather_fp8_to_split_kernel(DsaKvView src_kv,
                                                  DsaKvView dst_kv,
                                                  uint64_t start_row,
                                                  uint64_t num_rows) {
    const uint32_t tid = threadIdx.x;  // 0..31: 1 warp per row (32 x 16B = 512B coalesced!)
    for (uint64_t off = blockIdx.x; off < num_rows; off += static_cast<uint64_t>(gridDim.x)) {
        const uint64_t r = start_row + off;
        const DsaFp8PtrsRo src = kv_fp8_ptrs_ro(src_kv, r);
        const DsaFp8PtrsRw dst = kv_fp8_ptrs_rw(dst_kv, r);
        reinterpret_cast<uint4*>(dst.codes)[tid] = reinterpret_cast<const uint4*>(src.codes)[tid];
        if (tid == 0u) {
            *reinterpret_cast<float4*>(dst.scales) = *reinterpret_cast<const float4*>(src.scales);
        }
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
                    const int32_t* __restrict__ base_pos_dev,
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

    const uint64_t eff_base = base_pos_dev ? static_cast<uint64_t>(*base_pos_dev) : base_pos;
    const uint64_t seq_len = eff_base + b + 1ull;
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
                const DsaFp8PtrsRo src = kv_fp8_ptrs_ro(kv, kv_pos);
                const uint8_t* k_src = src.codes + d0;
                const uint8_t* v_src = src.codes + 256u + d0;
                *reinterpret_cast<uint2*>(&sm.fp8.k[wid][d0]) = *reinterpret_cast<const uint2*>(k_src);
                *reinterpret_cast<uint2*>(&sm.fp8.v[wid][d0]) = *reinterpret_cast<const uint2*>(v_src);
                if (lane == 0u) {
                    *reinterpret_cast<float4*>(sm.fp8.sc[wid]) = *reinterpret_cast<const float4*>(src.scales);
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

// ============================================================================
// 10b. Upgraded BF16 Tensor-Core MQA Prefill v2 (sm_80+: cp.async.cg + ldmatrix.x4/x2/x2.trans)
//      Eliminates all 64 scalar LDS.U16 V-unpacks per warp per tile and double-buffers K/V
//      into separate XOR-swizzled 16 KiB SMEM tiles (44.0 KiB total <= 48 KiB -> 2 CTAs/SM on RTX 5090).
// ============================================================================
template <bool QBf16, bool OutBf16>
__global__ void __launch_bounds__(128, 2)
dsa_mqa_prefill_bf16_tc_v2_kernel(const void* __restrict__ q_in,
                                  DsaKvView bf16_kv,
                                  const int32_t* __restrict__ selected_indices,
                                  void* __restrict__ out_dev,
                                  uint64_t base_pos,
                                  uint32_t h_q,
                                  uint32_t topk,
                                  float softmax_scale) {
#if EXTENSA_DSA_HAVE_BF16_TC
    constexpr uint32_t kTileN = 32u;

    struct alignas(16) Bf16TcV2Smem {
        alignas(16) uint16_t q[16][256];       //  8,192 B (swiz256)
        alignas(16) uint16_t k[kTileN][256];   // 16,384 B (swiz256, cp.async.cg target)
        alignas(16) uint16_t v[kTileN][256];   // 16,384 B (swiz256, cp.async.cg target)
        alignas(16) float scores[16][36];      //  2,304 B (+4 float pad -> 0 bank conflicts)
        alignas(16) uint16_t p[16][32];        //  1,024 B (swiz32)
        alignas(16) float m[16];               //     64 B
        alignas(16) float l[16];               //     64 B
        alignas(16) float rescale[16];         //     64 B
        uint8_t valid[2][kTileN];              //     64 B
    };
    static_assert(sizeof(Bf16TcV2Smem) <= 46u * 1024u, "Bf16TcV2Smem must fit <= 48 KiB (2 CTAs/SM)");
    __shared__ Bf16TcV2Smem sm;

    const uint32_t h_base = blockIdx.x * 16u;
    const uint64_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..127
    const uint32_t wid = tid >> 5;     // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7
    const uint32_t t4 = lane & 3u;     // 0..3
    const float scale_log2 = softmax_scale * kDsaLog2E;

    ::extensa::pdl_wait();

    if (tid < 16u) {
        sm.m[tid] = -FLT_MAX;
        sm.l[tid] = 0.0f;
        sm.rescale[tid] = 0.0f;
    }
    // Load Q[16, 256] into XOR-swizzled SMEM as BF16.
    for (uint32_t h_loc = wid; h_loc < 16u; h_loc += 4u) {
        const uint32_t qh = h_base + h_loc;
        const uint32_t d0 = lane * 8u;
        uint16_t* dst = &sm.q[h_loc][swiz256(h_loc, d0)];
        if (qh < h_q) {
            const uint64_t q_row = (b * h_q + qh) * kDsaHeadDim + d0;
            if constexpr (QBf16) {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(q_in) + q_row);
            } else {
                const float* qp = reinterpret_cast<const float*>(q_in) + q_row;
                uint16_t tmp[8];
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) tmp[i] = f32_to_bf16(qp[i]);
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint64_t seq_len = base_pos + b + 1ull;
    const bool use_sparse = (selected_indices != nullptr && topk > 0u && seq_len > static_cast<uint64_t>(topk));
    const uint64_t total_kv = use_sparse ? static_cast<uint64_t>(topk) : seq_len;
    const int32_t* sel_row = use_sparse ? (selected_indices + b * static_cast<uint64_t>(topk)) : nullptr;

    auto resolve_kv = [&](uint64_t idx, uint64_t& kv_pos) -> bool {
        if (idx >= total_kv) return false;
        if (use_sparse) {
            const int32_t p = sel_row[idx];
            if (p >= 0 && static_cast<uint64_t>(p) < seq_len) {
                kv_pos = static_cast<uint64_t>(p);
                return true;
            }
            return false;
        }
        kv_pos = idx;
        return true;
    };

    auto issue_k_async = [&](uint64_t t_base, uint32_t buf) {
        const uint32_t d0 = lane * 8u;
#pragma unroll
        for (uint32_t pass = 0u; pass < 8u; ++pass) {
            const uint32_t r = wid + pass * 4u;
            uint64_t kv_pos = 0ull;
            const bool ok = resolve_kv(t_base + r, kv_pos);
            if (lane == 0u) sm.valid[buf][r] = ok ? 1u : 0u;
            uint16_t* dst = &sm.k[r][swiz256(r, d0)];
            if (ok) {
                const DsaBf16KvRow* row = kv_bf16_row_ro(bf16_kv, kv_pos);
                dsa_cp_async_16b_cg(dst, &row->k[d0]);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dsa_cp_async_commit();
    };

    auto issue_v_async = [&](uint64_t t_base, uint32_t buf) {
        (void) buf;
        const uint32_t d0 = lane * 8u;
#pragma unroll
        for (uint32_t pass = 0u; pass < 8u; ++pass) {
            const uint32_t r = wid + pass * 4u;
            uint64_t kv_pos = 0ull;
            const bool ok = resolve_kv(t_base + r, kv_pos);
            uint16_t* dst = &sm.v[r][swiz256(r, d0)];
            if (ok) {
                const DsaBf16KvRow* row = kv_bf16_row_ro(bf16_kv, kv_pos);
                dsa_cp_async_16b_cg(dst, &row->v[d0]);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        dsa_cp_async_commit();
    };

    float acc[8][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (total_kv > 0ull) {
        issue_k_async(0ull, 0u);
        issue_v_async(0ull, 0u);
        dsa_cp_async_wait1();
        __syncthreads();

        uint32_t cur_buf = 0u;
        for (uint64_t tile_base = 0ull; tile_base < total_kv; tile_base += kTileN, cur_buf ^= 1u) {
            // 1. S = Q[16, 256] @ K[32, 256]^T via ldmatrix.x4 + ldmatrix.x2 (current V cp.async in flight!).
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const uint32_t q_lr = lane & 15u;
            const uint32_t k_lr = wid * 8u + (lane & 7u);
#pragma unroll
            for (uint32_t ko = 0u; ko < 256u; ko += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t q_lc = ko + ((lane >> 4) << 3);
                const uint32_t k_lc = ko + (((lane >> 3) & 1u) << 3);
                dsa_ldmatrix_x4(a0, a1, a2, a3, &sm.q[q_lr][swiz256(q_lr, q_lc)]);
                dsa_ldmatrix_x2(b0, b1, &sm.k[k_lr][swiz256(k_lr, k_lc)]);
                mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t c0 = wid * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const bool v0 = (sm.valid[cur_buf][c0] != 0u);
            const bool v1 = (sm.valid[cur_buf][c1] != 0u);
            sm.scores[grp][c0] = v0 ? (s0 * scale_log2) : -FLT_MAX;
            sm.scores[grp][c1] = v1 ? (s1 * scale_log2) : -FLT_MAX;
            sm.scores[grp + 8u][c0] = v0 ? (s2 * scale_log2) : -FLT_MAX;
            sm.scores[grp + 8u][c1] = v1 ? (s3 * scale_log2) : -FLT_MAX;

            // 2. Wait for current tile's V in sm.v & finish QK^T reads of sm.k.
            dsa_cp_async_wait0();
            __syncthreads();

            const uint64_t next_base = tile_base + kTileN;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            if (next_base < total_kv) {
                issue_k_async(next_base, nxt_buf);
            }

            // 3. Online softmax (exp2f) -> XOR-swizzled BF16 sm.p[16][32] (next K cp.async in flight!).
#pragma unroll
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                const uint32_t row = wid * 4u + ri;
                const float val = sm.scores[row][lane];
                const float rmax = warp_max(val);
                const bool has_valid = (rmax > -FLT_MAX * 0.5f);
                const float m_old = sm.m[row];
                const float m_new = has_valid ? fmaxf(m_old, rmax) : m_old;
                const float rescale = has_valid ? ((m_old == -FLT_MAX) ? 0.0f : exp2f(m_old - m_new)) : 1.0f;
                const float p_val = (has_valid && val > -FLT_MAX * 0.5f) ? exp2f(val - m_new) : 0.0f;
                const float l_tile = warp_sum(p_val);
                sm.p[row][swiz32(row, lane)] = f32_to_bf16(p_val);
                if (lane == 0u) {
                    sm.m[row] = m_new;
                    sm.l[row] = sm.l[row] * rescale + l_tile;
                    sm.rescale[row] = rescale;
                }
            }
            __syncthreads();

            // 4. Rescale O + PV via ldmatrix.x4 (P) & ldmatrix.x2.trans (V) — ZERO scalar LDS.U16!
            const float r_lo = sm.rescale[grp];
            const float r_hi = sm.rescale[grp + 8u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                acc[nt][0] *= r_lo;
                acc[nt][1] *= r_lo;
                acc[nt][2] *= r_hi;
                acc[nt][3] *= r_hi;
            }
            uint32_t pa0_0, pa1_0, pa2_0, pa3_0;
            uint32_t pa0_1, pa1_1, pa2_1, pa3_1;
            const uint32_t p_lr = lane & 15u;
            const uint32_t p_lc0 = (lane >> 4) << 3;
            const uint32_t p_lc1 = 16u + ((lane >> 4) << 3);
            dsa_ldmatrix_x4(pa0_0, pa1_0, pa2_0, pa3_0, &sm.p[p_lr][swiz32(p_lr, p_lc0)]);
            dsa_ldmatrix_x4(pa0_1, pa1_1, pa2_1, pa3_1, &sm.p[p_lr][swiz32(p_lr, p_lc1)]);
#pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                const uint32_t d_base = wid * 64u + nt * 8u;
                uint32_t b0, b1;
                const uint32_t v_lr0 = lane & 15u;
                dsa_ldmatrix_x2_trans(b0, b1, &sm.v[v_lr0][swiz256(v_lr0, d_base)]);
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], pa0_0, pa1_0, pa2_0, pa3_0, b0, b1);
                const uint32_t v_lr1 = 16u + (lane & 15u);
                dsa_ldmatrix_x2_trans(b0, b1, &sm.v[v_lr1][swiz256(v_lr1, d_base)]);
                mma_m16n8k16_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], pa0_1, pa1_1, pa2_1, pa3_1, b0, b1);
            }

            if (next_base < total_kv) {
                __syncthreads();  // sm.v is now free to overwrite with next tile's V
                issue_v_async(next_base, nxt_buf);
                dsa_cp_async_wait1();  // wait for next tile's K; next tile's V stays in flight
                __syncthreads();
            }
        }
    } else {
        __syncthreads();
    }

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
    (void) q_in; (void) bf16_kv; (void) selected_indices; (void) out_dev;
    (void) base_pos; (void) h_q; (void) topk; (void) softmax_scale;
#endif
}

// ============================================================================
// 10c. Direct 528 B/tok FP8-KV Tensor-Core MQA Prefill (sm_80+: cp.async.cg + ldmatrix.trans,
//      with UseCpAsync=false coalesced uint4/float2 fallback for host-mapped PCIe UVA pages).
//      Supports both interleaved DsaKvFormat::Fp8_528 and split sub-page DsaKvFormat::Fp8_528_Split.
//      Unpacks FP8->FP16 losslessly (1 hw instr/2 elems on sm_89+), factors s_k0/s_k1 & s_v0/s_v1 outside
//      FP16-TC mma.m16n8k16.f16 (10-bit mantissa -> ~2e-4 max error vs FP64 gold), 45.7 KiB <= 48 KiB SMEM!
// ============================================================================
template <bool QBf16, bool OutBf16, bool UseCpAsync = true>
__global__ void __launch_bounds__(128, 2)
dsa_mqa_prefill_fp8_tc_kernel(const void* __restrict__ q_in,
                              DsaKvView fp8_kv,
                              const int32_t* __restrict__ selected_indices,
                              void* __restrict__ out_dev,
                              uint64_t base_pos,
                              uint32_t h_q,
                              uint32_t topk,
                              float softmax_scale) {
#if EXTENSA_DSA_HAVE_BF16_TC
    static_assert(offsetof(DsaFp8KvRow, k0) == 0u && offsetof(DsaFp8KvRow, k1) == 128u &&
                      offsetof(DsaFp8KvRow, v0) == 256u && offsetof(DsaFp8KvRow, v1) == 384u &&
                      offsetof(DsaFp8KvRow, s_k0) == 512u && offsetof(DsaFp8KvRow, s_v0) == 520u,
                  "DsaFp8KvRow contiguous 16B-aligned layout required");
    constexpr uint32_t kTileN = 32u;

    struct alignas(16) Fp8TcSmem {
        alignas(16) uint16_t q[16][256];       //  8,192 B (FP16, swiz256)
        alignas(16) uint16_t kv_f16[kTileN][256];  // 16,384 B (FP16, swiz256, K then V)
        alignas(16) uint8_t k_fp8[kTileN][256];    //  8,192 B (cp.async.cg target)
        alignas(16) uint8_t v_fp8[kTileN][256];    //  8,192 B (cp.async.cg target)
        alignas(16) float scores[16][36];      //  2,304 B
        alignas(16) uint16_t p[2][16][32];     //  2,048 B (FP16, swiz32; half 0 for dims 0..127, half 1 for 128..255)
        alignas(16) float ksc[2][kTileN][2];   //    512 B (s_k0, s_k1)
        alignas(16) float vsc[2][kTileN][2];   //    512 B (s_v0, s_v1)
        alignas(16) float m[16];               //     64 B
        alignas(16) float l[16];               //     64 B
        alignas(16) float rescale[16];         //     64 B
        alignas(16) float qsc_log2[16];        //     64 B (q_scale * softmax_scale * log2(e))
        alignas(16) float psc[2][16];          //    128 B
        uint8_t valid[2][kTileN];              //     64 B
    };
    static_assert(sizeof(Fp8TcSmem) <= 48u * 1024u, "Fp8TcSmem must fit <= 48 KiB (2 CTAs/SM on RTX 5090)");
    __shared__ Fp8TcSmem sm;

    const uint32_t h_base = blockIdx.x * 16u;
    const uint64_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;  // 0..127
    const uint32_t wid = tid >> 5;     // 0..3
    const uint32_t lane = tid & 31u;
    const uint32_t grp = lane >> 2;    // 0..7
    const uint32_t t4 = lane & 3u;     // 0..3
    const uint32_t half_w = tid >> 4;  // 0..7
    const uint32_t c16 = tid & 15u;    // 0..15

    ::extensa::pdl_wait();

    if (tid < 16u) {
        sm.m[tid] = -FLT_MAX;
        sm.l[tid] = 0.0f;
        sm.rescale[tid] = 0.0f;
        sm.qsc_log2[tid] = 0.0f;
    }

    // Load Q[16, 256] -> power-of-2 scaled FP16 in XOR-swizzled SMEM (zero overflow/underflow).
    for (uint32_t h_loc = wid; h_loc < 16u; h_loc += 4u) {
        const uint32_t qh = h_base + h_loc;
        const uint32_t d0 = lane * 8u;
        uint16_t* dst = &sm.q[h_loc][swiz256(h_loc, d0)];
        if (qh < h_q) {
            const uint64_t q_row = (b * h_q + qh) * kDsaHeadDim + d0;
            float qf[8];
            float am = 0.0f;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                qf[i] = load_elem<QBf16>(q_in, q_row + i);
                am = fmaxf(am, fabsf(qf[i]));
            }
            const float q_amax = warp_max(am);
            float q_sc, inv_q_sc;
            pow2_f16_scale(q_amax, q_sc, inv_q_sc);
            if (lane == 0u) sm.qsc_log2[h_loc] = q_sc * softmax_scale * kDsaLog2E;
            uint16_t tmp[8];
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) tmp[i] = f32_to_f16(qf[i] * inv_q_sc);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(tmp);
        } else {
            if (lane == 0u) sm.qsc_log2[h_loc] = 0.0f;
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const uint64_t seq_len = base_pos + b + 1ull;
    const bool use_sparse = (selected_indices != nullptr && topk > 0u && seq_len > static_cast<uint64_t>(topk));
    const uint64_t total_kv = use_sparse ? static_cast<uint64_t>(topk) : seq_len;
    const int32_t* sel_row = use_sparse ? (selected_indices + b * static_cast<uint64_t>(topk)) : nullptr;

    auto resolve_kv = [&](uint64_t idx, uint64_t& kv_pos) -> bool {
        if (idx >= total_kv) return false;
        if (use_sparse) {
            const int32_t p = sel_row[idx];
            if (p >= 0 && static_cast<uint64_t>(p) < seq_len) {
                kv_pos = static_cast<uint64_t>(p);
                return true;
            }
            return false;
        }
        kv_pos = idx;
        return true;
    };

    auto issue_k_async = [&](uint64_t t_base, uint32_t buf) {
#pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t r = pass * 8u + half_w;
            uint64_t kv_pos = 0ull;
            const bool ok = resolve_kv(t_base + r, kv_pos);
            if (c16 == 0u) sm.valid[buf][r] = ok ? 1u : 0u;
            uint8_t* dst = &sm.k_fp8[r][c16 * 16u];
            if (ok) {
                const DsaFp8PtrsRo src = kv_fp8_ptrs_ro(fp8_kv, kv_pos);
                if constexpr (UseCpAsync) {
                    dsa_cp_async_16b_cg(dst, src.codes + c16 * 16u);
                    if (c16 == 0u) dsa_cp_async_8b_ca(&sm.ksc[buf][r][0], src.scales);
                } else {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src.codes + c16 * 16u);
                    if (c16 == 0u) {
                        *reinterpret_cast<float2*>(&sm.ksc[buf][r][0]) = *reinterpret_cast<const float2*>(src.scales);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                if (c16 == 0u) {
                    sm.ksc[buf][r][0] = 0.0f;
                    sm.ksc[buf][r][1] = 0.0f;
                }
            }
        }
        if constexpr (UseCpAsync) dsa_cp_async_commit();
    };

    auto issue_v_async = [&](uint64_t t_base, uint32_t buf) {
#pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t r = pass * 8u + half_w;
            uint64_t kv_pos = 0ull;
            const bool ok = resolve_kv(t_base + r, kv_pos);
            uint8_t* dst = &sm.v_fp8[r][c16 * 16u];
            if (ok) {
                const DsaFp8PtrsRo src = kv_fp8_ptrs_ro(fp8_kv, kv_pos);
                if constexpr (UseCpAsync) {
                    dsa_cp_async_16b_cg(dst, src.codes + 256u + c16 * 16u);
                    if (c16 == 0u) dsa_cp_async_8b_ca(&sm.vsc[buf][r][0], src.scales + 2u);
                } else {
                    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src.codes + 256u + c16 * 16u);
                    if (c16 == 0u) {
                        *reinterpret_cast<float2*>(&sm.vsc[buf][r][0]) =
                            *reinterpret_cast<const float2*>(src.scales + 2u);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                if (c16 == 0u) {
                    sm.vsc[buf][r][0] = 0.0f;
                    sm.vsc[buf][r][1] = 0.0f;
                }
            }
        }
        if constexpr (UseCpAsync) dsa_cp_async_commit();
    };

    auto fp8x4_to_f16x4_u2 = [](uint32_t u) -> uint2 {
        const __half2_raw h0 = ::extensa::ops::fp8x2_e4m3_to_halfraw2(static_cast<uint16_t>(u & 0xFFFFu));
        const __half2_raw h1 = ::extensa::ops::fp8x2_e4m3_to_halfraw2(static_cast<uint16_t>(u >> 16));
        return make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    };

    auto unpack_fp8_to_swiz_f16 = [&](const uint8_t (&src_fp8)[kTileN][256]) {
#pragma unroll
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            const uint32_t r = pass * 8u + half_w;
            const uint32_t d_base = c16 * 16u;
            const uint4 v16 = *reinterpret_cast<const uint4*>(&src_fp8[r][d_base]);
            const uint2 h01 = fp8x4_to_f16x4_u2(v16.x);
            const uint2 h23 = fp8x4_to_f16x4_u2(v16.y);
            const uint2 h45 = fp8x4_to_f16x4_u2(v16.z);
            const uint2 h67 = fp8x4_to_f16x4_u2(v16.w);
            *reinterpret_cast<uint4*>(&sm.kv_f16[r][swiz256(r, d_base)]) = make_uint4(h01.x, h01.y, h23.x, h23.y);
            *reinterpret_cast<uint4*>(&sm.kv_f16[r][swiz256(r, d_base + 8u)]) = make_uint4(h45.x, h45.y, h67.x, h67.y);
        }
    };

    float acc[8][4];
#pragma unroll
    for (uint32_t nt = 0u; nt < 8u; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (total_kv > 0ull) {
        issue_k_async(0ull, 0u);
        issue_v_async(0ull, 0u);
        if constexpr (UseCpAsync) dsa_cp_async_wait1();
        __syncthreads();
        unpack_fp8_to_swiz_f16(sm.k_fp8);
        __syncthreads();

        const float qsc_lo = sm.qsc_log2[grp];
        const float qsc_hi = sm.qsc_log2[grp + 8u];
        const uint32_t v_half = wid >> 1;  // warps 0,1 -> half 0 (s_v0); warps 2,3 -> half 1 (s_v1)

        uint32_t cur_buf = 0u;
        for (uint64_t tile_base = 0ull; tile_base < total_kv; tile_base += kTileN, cur_buf ^= 1u) {
            // 1. Factored-scale QK^T: half 0 (dims 0..127 -> s_k0) + half 1 (dims 128..255 -> s_k1).
            //    Current tile's V cp.async is in flight behind these 16 FP16-TC MMAs!
            float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
            float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;
            const uint32_t q_lr = lane & 15u;
            const uint32_t k_lr = wid * 8u + (lane & 7u);
#pragma unroll
            for (uint32_t ko = 0u; ko < 128u; ko += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t q_lc = ko + ((lane >> 4) << 3);
                const uint32_t k_lc = ko + (((lane >> 3) & 1u) << 3);
                dsa_ldmatrix_x4(a0, a1, a2, a3, &sm.q[q_lr][swiz256(q_lr, q_lc)]);
                dsa_ldmatrix_x2(b0, b1, &sm.kv_f16[k_lr][swiz256(k_lr, k_lc)]);
                mma_m16n8k16_f16(h0_0, h0_1, h0_2, h0_3, a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (uint32_t ko = 128u; ko < 256u; ko += 16u) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t q_lc = ko + ((lane >> 4) << 3);
                const uint32_t k_lc = ko + (((lane >> 3) & 1u) << 3);
                dsa_ldmatrix_x4(a0, a1, a2, a3, &sm.q[q_lr][swiz256(q_lr, q_lc)]);
                dsa_ldmatrix_x2(b0, b1, &sm.kv_f16[k_lr][swiz256(k_lr, k_lc)]);
                mma_m16n8k16_f16(h1_0, h1_1, h1_2, h1_3, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t c0 = wid * 8u + t4 * 2u;
            const uint32_t c1 = c0 + 1u;
            const bool v0 = (sm.valid[cur_buf][c0] != 0u);
            const bool v1 = (sm.valid[cur_buf][c1] != 0u);
            const float sk0_0 = sm.ksc[cur_buf][c0][0];
            const float sk0_1 = sm.ksc[cur_buf][c0][1];
            const float sk1_0 = sm.ksc[cur_buf][c1][0];
            const float sk1_1 = sm.ksc[cur_buf][c1][1];
            sm.scores[grp][c0] = v0 ? (fmaf(h0_0, sk0_0, h1_0 * sk0_1) * qsc_lo) : -FLT_MAX;
            sm.scores[grp][c1] = v1 ? (fmaf(h0_1, sk1_0, h1_1 * sk1_1) * qsc_lo) : -FLT_MAX;
            sm.scores[grp + 8u][c0] = v0 ? (fmaf(h0_2, sk0_0, h1_2 * sk0_1) * qsc_hi) : -FLT_MAX;
            sm.scores[grp + 8u][c1] = v1 ? (fmaf(h0_3, sk1_0, h1_3 * sk1_1) * qsc_hi) : -FLT_MAX;

            // 2. Wait for current tile's V in sm.v_fp8 & finish QK^T reads of sm.kv_f16.
            if constexpr (UseCpAsync) dsa_cp_async_wait0();
            __syncthreads();

            // 3. Prefetch NEXT tile's K into sm.k_fp8 + online softmax (with factored s_v0/s_v1) + unpack V!
            const uint64_t next_base = tile_base + kTileN;
            const uint32_t nxt_buf = cur_buf ^ 1u;
            if (next_base < total_kv) {
                issue_k_async(next_base, nxt_buf);
            }

            const float sv0 = sm.vsc[cur_buf][lane][0];
            const float sv1 = sm.vsc[cur_buf][lane][1];
#pragma unroll
            for (uint32_t ri = 0u; ri < 4u; ++ri) {
                const uint32_t row = wid * 4u + ri;
                const float val = sm.scores[row][lane];
                const float rmax = warp_max(val);
                const bool has_valid = (rmax > -FLT_MAX * 0.5f);
                const float m_old = sm.m[row];
                const float m_new = has_valid ? fmaxf(m_old, rmax) : m_old;
                const float rescale = has_valid ? ((m_old == -FLT_MAX) ? 0.0f : exp2f(m_old - m_new)) : 1.0f;
                const float p_val = (has_valid && val > -FLT_MAX * 0.5f) ? exp2f(val - m_new) : 0.0f;
                const float l_tile = warp_sum(p_val);

                const float pv0 = p_val * sv0;
                const float pv1 = p_val * sv1;
                const float am0 = warp_max(fabsf(pv0));
                const float am1 = warp_max(fabsf(pv1));
                float psc0, inv_psc0, psc1, inv_psc1;
                pow2_f16_scale(am0, psc0, inv_psc0);
                pow2_f16_scale(am1, psc1, inv_psc1);

                const uint32_t col_sw = swiz32(row, lane);
                sm.p[0][row][col_sw] = f32_to_f16(pv0 * inv_psc0);
                sm.p[1][row][col_sw] = f32_to_f16(pv1 * inv_psc1);
                if (lane == 0u) {
                    sm.m[row] = m_new;
                    sm.l[row] = sm.l[row] * rescale + l_tile;
                    sm.rescale[row] = rescale;
                    sm.psc[0][row] = psc0;
                    sm.psc[1][row] = psc1;
                }
            }
            unpack_fp8_to_swiz_f16(sm.v_fp8);
            __syncthreads();

            // 4. Prefetch NEXT tile's V into sm.v_fp8 + run PV via ldmatrix.x4 (P) & ldmatrix.x2.trans (V)!
            if (next_base < total_kv) {
                issue_v_async(next_base, nxt_buf);
            }

            const float r_lo = sm.rescale[grp];
            const float r_hi = sm.rescale[grp + 8u];
            const float psc_lo = sm.psc[v_half][grp];
            const float psc_hi = sm.psc[v_half][grp + 8u];
#pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                acc[nt][0] *= r_lo;
                acc[nt][1] *= r_lo;
                acc[nt][2] *= r_hi;
                acc[nt][3] *= r_hi;
            }
            uint32_t pa0_0, pa1_0, pa2_0, pa3_0;
            uint32_t pa0_1, pa1_1, pa2_1, pa3_1;
            const uint32_t p_lr = lane & 15u;
            const uint32_t p_lc0 = (lane >> 4) << 3;
            const uint32_t p_lc1 = 16u + ((lane >> 4) << 3);
            dsa_ldmatrix_x4(pa0_0, pa1_0, pa2_0, pa3_0, &sm.p[v_half][p_lr][swiz32(p_lr, p_lc0)]);
            dsa_ldmatrix_x4(pa0_1, pa1_1, pa2_1, pa3_1, &sm.p[v_half][p_lr][swiz32(p_lr, p_lc1)]);
#pragma unroll
            for (uint32_t nt = 0u; nt < 8u; ++nt) {
                const uint32_t d_base = wid * 64u + nt * 8u;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t b0, b1;
                const uint32_t v_lr0 = lane & 15u;
                dsa_ldmatrix_x2_trans(b0, b1, &sm.kv_f16[v_lr0][swiz256(v_lr0, d_base)]);
                mma_m16n8k16_f16(t0, t1, t2, t3, pa0_0, pa1_0, pa2_0, pa3_0, b0, b1);
                const uint32_t v_lr1 = 16u + (lane & 15u);
                dsa_ldmatrix_x2_trans(b0, b1, &sm.kv_f16[v_lr1][swiz256(v_lr1, d_base)]);
                mma_m16n8k16_f16(t0, t1, t2, t3, pa0_1, pa1_1, pa2_1, pa3_1, b0, b1);
                acc[nt][0] = fmaf(t0, psc_lo, acc[nt][0]);
                acc[nt][1] = fmaf(t1, psc_lo, acc[nt][1]);
                acc[nt][2] = fmaf(t2, psc_hi, acc[nt][2]);
                acc[nt][3] = fmaf(t3, psc_hi, acc[nt][3]);
            }

            // 5. Wait for next tile's K in sm.k_fp8 & unpack -> sm.kv_f16 (next V stays in flight!).
            if (next_base < total_kv) {
                if constexpr (UseCpAsync) dsa_cp_async_wait1();
                __syncthreads();
                unpack_fp8_to_swiz_f16(sm.k_fp8);
                __syncthreads();
            }
        }
    } else {
        __syncthreads();
    }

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
    (void) q_in; (void) fp8_kv; (void) selected_indices; (void) out_dev;
    (void) base_pos; (void) h_q; (void) topk; (void) softmax_scale;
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
                     const int32_t* base_pos_dev,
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
        base_pos, base_pos_dev, h_q, topk, num_splits, softmax_scale);
    return check_launch("dsa_mqa_warp_kernel", err);
}

inline int dsa_device_sm_state(int dev) {
    static std::vector<std::atomic<int>> cached([]() -> size_t {
        int count = 0;
        return (cudaGetDeviceCount(&count) == cudaSuccess && count > 0)
                   ? static_cast<size_t>(count)
                   : 0u;
    }());
    auto query = [dev]() -> int {
        int major = 0;
        int minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            return -1;
        }
        return major * 10 + minor + 1;
    };
    if (dev < 0) return -1;
    const size_t idx = static_cast<size_t>(dev);
    if (idx >= cached.size()) return query();
    auto& slot = cached[idx];
    int state = slot.load(std::memory_order_acquire);
    if (state == 0) {
        state = query();
        int expected = 0;
        slot.compare_exchange_strong(expected, state, std::memory_order_release, std::memory_order_relaxed);
        state = (expected == 0) ? state : expected;
    }
    return state;
}

inline int dsa_device_sm() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 0;
    const int state = dsa_device_sm_state(dev);
    return (state > 0) ? (state - 1) : 0;
}

inline bool use_m5_dsa_tc_prefill() {
    if (const char* env = std::getenv("EXTENSA_M5_DSA_TC_PREFILL"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return dsa_device_sm() >= 120;
}

inline uint32_t choose_dsa_gvr_p(uint32_t batch, uint64_t max_seq) {
    if (batch == 0u) return 1u;
    const uint64_t chunk_div = (batch <= 8u) ? 2048ull : 4096ull;
    const uint32_t max_useful = static_cast<uint32_t>(std::max<uint64_t>(1ull, max_seq / chunk_div));
    uint32_t target_p = 1u;
    if (batch == 1u) {
        target_p = 64u;
    } else if (batch <= 8u) {
        target_p = std::min<uint32_t>(32u, std::max<uint32_t>(1u, 168u / batch));
    } else {
        target_p = std::min<uint32_t>(8u, std::max<uint32_t>(1u, 256u / batch));
    }
    return std::max<uint32_t>(1u, std::min<uint32_t>(target_p, max_useful));
}

// Per-device GVR row-state scratch (~1.0 MiB for 64 rows), strictly pre-allocated ONLY via explicit
// init-time dsa_gvr_init_scratch() — NEVER lazily cudaMalloc'd on hot paths (avoids R3 device-sync
// deadlock against in-flight resolve_slots_m5_kernel and R4 post-init VRAM budget drift).
struct DsaGvrScratchRegistry {
    std::mutex mu;
    uint64_t epoch{0};
    std::unordered_map<int, DsaGvrRowState*> per_dev;
};

inline DsaGvrScratchRegistry& dsa_gvr_scratch_registry() {
    static DsaGvrScratchRegistry reg;
    return reg;
}

inline DsaGvrRowState* get_preallocated_gvr_scratch() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const uint64_t cur_epoch = ::extensa::cuda_context_epoch();
    auto& reg = dsa_gvr_scratch_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (reg.epoch != cur_epoch) {
        // Primary CUDA context was reset; drop dead device pointers without calling cudaFree.
        reg.per_dev.clear();
        reg.epoch = cur_epoch;
        return nullptr;
    }
    const auto it = reg.per_dev.find(dev);
    return (it != reg.per_dev.end()) ? it->second : nullptr;
}

template <uint32_t HIdx, bool UseQmmaSf>
bool launch_indexer_score_fp8tc(const uint8_t* q_fp8_dev,
                                const float* w_tilde_f32_dev,
                                DsaIdxKvView idx_kv,
                                float* scores_f32_dev,
                                uint64_t scores_stride,
                                uint64_t base_pos,
                                uint32_t batch,
                                uint32_t topk,
                                cudaStream_t s,
                                std::string& err) {
    constexpr uint32_t kPrefillThresh = (HIdx == 4u) ? 16u : 8u;
    const uint64_t max_seq = base_pos + static_cast<uint64_t>(batch);
    if (batch >= kPrefillThresh) {
        constexpr uint32_t kQTile = (HIdx == 4u) ? 32u : 16u;
        const uint32_t gy = (batch + kQTile - 1u) / kQTile;
        const uint64_t n_tiles = (max_seq + 63ull) >> 6;
        const uint32_t target_gx = std::max<uint32_t>(1u, 340u / gy);
        const uint32_t gx = static_cast<uint32_t>(std::max<uint64_t>(1ull, std::min<uint64_t>(n_tiles, target_gx)));
        return ::extensa::pdl_launch("dsa_indexer_score_fp8tc_prefill", err,
                                     dsa_indexer_score_fp8tc_prefill_kernel<HIdx, UseQmmaSf>,
                                     dim3(gx, gy), dim3(256u), 0, s,
                                     q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev, scores_stride,
                                     base_pos, batch, topk);
    }
    constexpr uint32_t kQTile = (HIdx == 4u) ? 8u : 4u;
    const uint32_t gy = (batch + kQTile - 1u) / kQTile;
    const uint64_t n_tiles = (max_seq + 31ull) >> 5;
    const uint32_t target_gx = std::max<uint32_t>(1u, 340u / gy);
    const uint32_t gx = static_cast<uint32_t>(std::max<uint64_t>(1ull, std::min<uint64_t>(n_tiles, target_gx)));
    return ::extensa::pdl_launch("dsa_indexer_score_fp8tc_window", err,
                                 dsa_indexer_score_fp8tc_window_kernel<HIdx, UseQmmaSf>,
                                 dim3(gx, gy), dim3(256u), 0, s,
                                 q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev, scores_stride,
                                 base_pos, batch, topk);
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
                          std::string& err,
                          const int32_t* base_pos_dev) {
    if (batch == 0u) return true;
    if (k_raw_dev == nullptr || (idx_kv.contiguous == nullptr && idx_kv.pages == nullptr)) {
        err = "dsa_indexer_append_k: null input or idx_kv";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (k_is_bf16) {
        dsa_indexer_append_k_kernel<true><<<batch, kDsaIdxHeadDim, 0, s>>>(
            k_raw_dev, k_norm_weight_f32_dev, k_norm_bias_f32_dev, idx_kv, base_pos, base_pos_dev, eps);
    } else {
        dsa_indexer_append_k_kernel<false><<<batch, kDsaIdxHeadDim, 0, s>>>(
            k_raw_dev, k_norm_weight_f32_dev, k_norm_bias_f32_dev, idx_kv, base_pos, base_pos_dev, eps);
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
    auto s = static_cast<cudaStream_t>(stream);
    if (use_m5_dsa_tc_prefill() && (h_idx == 4u || h_idx == 8u)) {
        const int sm = dsa_device_sm();
        if (sm >= 89) {
            const bool use_sf = (sm >= 120);
            if (h_idx == 4u) {
                return use_sf
                           ? launch_indexer_score_fp8tc<4u, true>(q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev,
                                                                  scores_stride, base_pos, batch, topk, s, err)
                           : launch_indexer_score_fp8tc<4u, false>(q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev,
                                                                   scores_stride, base_pos, batch, topk, s, err);
            }
            return use_sf
                       ? launch_indexer_score_fp8tc<8u, true>(q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev,
                                                              scores_stride, base_pos, batch, topk, s, err)
                       : launch_indexer_score_fp8tc<8u, false>(q_fp8_dev, w_tilde_f32_dev, idx_kv, scores_f32_dev,
                                                               scores_stride, base_pos, batch, topk, s, err);
        }
    }
    const uint64_t max_key_ctas = (max_seq + 7ull) / 8ull;
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(max_key_ctas, 512ull));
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

uint64_t dsa_gvr_workspace_bytes(uint32_t max_rows) {
    return static_cast<uint64_t>(max_rows) * sizeof(DsaGvrRowState);
}

bool dsa_gvr_init_scratch(std::string& err) {
    int dev = 0;
    cudaError_t e = cudaGetDevice(&dev);
    if (e != cudaSuccess) {
        err = std::string("dsa_gvr_init_scratch: cudaGetDevice: ") + cudaGetErrorString(e);
        return false;
    }
    const uint64_t cur_epoch = ::extensa::cuda_context_epoch();
    auto& reg = dsa_gvr_scratch_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (reg.epoch != cur_epoch) {
        // Primary CUDA context was reset; drop dead device pointers without calling cudaFree.
        reg.per_dev.clear();
        reg.epoch = cur_epoch;
    }
    if (reg.per_dev.find(dev) != reg.per_dev.end()) return true;
    DsaGvrRowState* ptr = nullptr;
    e = cudaMalloc(&ptr, static_cast<size_t>(kDsaGvrMaxLazyRows) * sizeof(DsaGvrRowState));
    if (e != cudaSuccess) {
        err = std::string("dsa_gvr_init_scratch: cudaMalloc: ") + cudaGetErrorString(e);
        return false;
    }
    reg.per_dev.emplace(dev, ptr);
    return true;
}

bool dsa_indexer_topk_gvr(const float* scores_f32_dev,
                          uint64_t scores_stride,
                          int32_t* out_indices_dev,
                          uint64_t base_pos,
                          uint32_t batch,
                          uint32_t topk,
                          void* ws_dev,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || topk == 0u) return true;
    const uint64_t max_seq = base_pos + static_cast<uint64_t>(batch);
    if (max_seq <= static_cast<uint64_t>(topk)) return true;
    if (scores_f32_dev == nullptr || out_indices_dev == nullptr || scores_stride < max_seq) {
        err = "dsa_indexer_topk_gvr: invalid argument or scores_stride < max_seq";
        return false;
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (topk > kDsaGvrMaxTopK || max_seq > 0x7FFFFFFFull) {
        dsa_indexer_topk_select_kernel<<<batch, 256u, 0, s>>>(
            scores_f32_dev, scores_stride, out_indices_dev, base_pos, topk, nullptr, nullptr);
        return check_launch("dsa_indexer_topk_select(gvr_fb)", err);
    }

    auto* states = static_cast<DsaGvrRowState*>(ws_dev);
    uint32_t chunk_cap = batch;
    if (states == nullptr) {
        states = get_preallocated_gvr_scratch();
        chunk_cap = kDsaGvrMaxLazyRows;
    }
    if (states == nullptr) {
        dsa_indexer_topk_select_kernel<<<batch, 256u, 0, s>>>(
            scores_f32_dev, scores_stride, out_indices_dev, base_pos, topk, nullptr, nullptr);
        return check_launch("dsa_indexer_topk_select(gvr_no_ws_fb)", err);
    }

    // Use kScoreRows=64 chunking when context > 32K to keep active GVR working set L2-resident!
    if (max_seq > kDsaScoreRowsLongCtxThreshold && chunk_cap > kDsaScoreRowsLongCtx) {
        chunk_cap = kDsaScoreRowsLongCtx;
    }

    const bool single_row = (batch == 1u);
    for (uint32_t off = 0u; off < batch; off += chunk_cap) {
        const uint32_t rows = std::min<uint32_t>(chunk_cap, batch - off);
        const uint64_t chunk_base = base_pos + static_cast<uint64_t>(off);
        const uint64_t chunk_max_seq = chunk_base + static_cast<uint64_t>(rows);
        if (chunk_max_seq <= static_cast<uint64_t>(topk)) continue;
        const uint32_t P = choose_dsa_gvr_p(rows, chunk_max_seq);
        const float* sc_ptr = scores_f32_dev + static_cast<uint64_t>(off) * scores_stride;
        int32_t* out_ptr = out_indices_dev + static_cast<uint64_t>(off) * static_cast<uint64_t>(topk);

        if (!::extensa::pdl_launch("dsa_gvr_guess", err, dsa_gvr_guess_kernel,
                                   dim3(rows), dim3(256u), 0, s,
                                   sc_ptr, scores_stride, states, chunk_base, topk, 0u, single_row)) {
            return false;
        }
        if (!::extensa::pdl_launch("dsa_gvr_collect_refine", err, dsa_gvr_collect_refine_kernel,
                                   dim3(P, rows), dim3(256u), 0, s,
                                   sc_ptr, scores_stride, states, out_ptr, chunk_base, topk, 0u, single_row)) {
            return false;
        }
    }
    return true;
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
    if (use_m5_dsa_tc_prefill() && max_seq > kRadixRegCacheMaxSeq && topk <= kDsaGvrMaxTopK &&
        max_seq <= 0x7FFFFFFFull) {
        return dsa_indexer_topk_gvr(scores_f32_dev, scores_stride, out_indices_dev, base_pos, batch, topk,
                                    nullptr, stream, err);
    }
    dsa_indexer_topk_select_kernel<<<batch, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        scores_f32_dev, scores_stride, out_indices_dev, base_pos, topk, nullptr, nullptr);
    return check_launch("dsa_indexer_topk_select", err);
}

uint64_t dsa_select_tiled_workspace_bytes(uint64_t max_seq) {
    const uint64_t tiles = (max_seq + kSelectTileKeys - 1ull) / kSelectTileKeys;
    const uint64_t legacy = 4ull * (kSelectBins * (tiles + 1ull) + 2ull * tiles * kSelectTileKeys + 64ull);
    return std::max<uint64_t>(legacy, sizeof(DsaGvrRowState));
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
    auto s = static_cast<cudaStream_t>(stream);
    if (use_m5_dsa_tc_prefill() && topk <= kDsaGvrMaxTopK) {
        if (seq_len <= kRadixRegCacheMaxSeq) {
            return ::extensa::pdl_launch("dsa_indexer_topk_select(reg)", err, dsa_indexer_topk_select_kernel,
                                         dim3(1u), dim3(256u), 0, s,
                                         scores_f32_dev, seq_len, out_indices_dev, seq_len - 1ull, topk,
                                         static_cast<const uint32_t*>(nullptr), static_cast<const int32_t*>(nullptr));
        }
        return dsa_indexer_topk_gvr(scores_f32_dev, seq_len, out_indices_dev, seq_len - 1ull, 1u, topk,
                                    ws_dev, stream, err);
    }
    const uint32_t tiles = static_cast<uint32_t>((seq_len + kSelectTileKeys - 1ull) / kSelectTileKeys);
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
                   std::string& err,
                   const int32_t* base_pos_dev) {
    if (batch == 0u) return true;
    if (k_in_dev == nullptr || v_in_dev == nullptr || (kv.contiguous == nullptr && kv.pages == nullptr)) {
        err = "dsa_kv_append: null pointer";
        return false;
    }
    if (!validate_fp8_split_view(kv, "dsa_kv_append", err)) return false;
    auto s = static_cast<cudaStream_t>(stream);
    if (is_fp8_kv_format(kv.format)) {
        if (kv_in_is_bf16) {
            dsa_kv_append_fp8_kernel<true><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos, base_pos_dev);
        } else {
            dsa_kv_append_fp8_kernel<false><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos, base_pos_dev);
        }
    } else {
        if (kv_in_is_bf16) {
            dsa_kv_append_bf16_kernel<true><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos, base_pos_dev);
        } else {
            dsa_kv_append_bf16_kernel<false><<<batch, kDsaHeadDim, 0, s>>>(k_in_dev, v_in_dev, kv, base_pos, base_pos_dev);
        }
    }
    return check_launch("dsa_kv_append", err);
}

bool dsa_kv_dequant_fp8_to_bf16_range(DsaKvView fp8_kv,
                                      DsaBf16KvRow* bf16_ws_dev,
                                      uint64_t start_row,
                                      uint64_t num_rows,
                                      void* stream,
                                      std::string& err) {
    if (num_rows == 0ull) return true;
    if (bf16_ws_dev == nullptr || (fp8_kv.contiguous == nullptr && fp8_kv.pages == nullptr) ||
        !is_fp8_kv_format(fp8_kv.format)) {
        err = "dsa_kv_dequant_fp8_to_bf16: invalid argument";
        return false;
    }
    if (!validate_fp8_split_view(fp8_kv, "dsa_kv_dequant_fp8_to_bf16", err)) return false;
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_rows, 65535ull));
    dsa_kv_dequant_fp8_to_bf16_kernel<<<gx, kDsaHeadDim, 0, static_cast<cudaStream_t>(stream)>>>(
        fp8_kv, bf16_ws_dev, start_row, num_rows);
    return check_launch("dsa_kv_dequant_fp8_to_bf16", err);
}

bool dsa_kv_dequant_fp8_to_bf16(DsaKvView fp8_kv,
                                DsaBf16KvRow* bf16_ws_dev,
                                uint64_t num_rows,
                                void* stream,
                                std::string& err) {
    return dsa_kv_dequant_fp8_to_bf16_range(fp8_kv, bf16_ws_dev, 0ull, num_rows, stream, err);
}

bool dsa_kv_gather_fp8_to_split_range(DsaKvView src_fp8_kv,
                                      DsaKvView dst_split_view,
                                      uint64_t start_row,
                                      uint64_t num_rows,
                                      uint64_t dst_cap_rows,
                                      uint64_t src_cap_rows,
                                      void* stream,
                                      std::string& err) {
    if (num_rows > UINT64_MAX - start_row) {
        err = "dsa_kv_gather_fp8_to_split_range: start_row + num_rows overflow";
        return false;
    }
    const uint64_t end_row = start_row + num_rows;
    if (end_row > src_cap_rows || end_row > dst_cap_rows) {
        err = "dsa_kv_gather_fp8_to_split_range: row range exceeds src_cap_rows or dst_cap_rows";
        return false;
    }
    if (num_rows == 0ull) return true;
    if ((src_fp8_kv.contiguous == nullptr && src_fp8_kv.pages == nullptr) ||
        !is_fp8_kv_format(src_fp8_kv.format) ||
        dst_split_view.contiguous == nullptr || dst_split_view.pages != nullptr ||
        dst_split_view.format != DsaKvFormat::Fp8_528_Split || dst_split_view.has_host_pages) {
        err = "dsa_kv_gather_fp8_to_split_range: invalid argument";
        return false;
    }
    if (!validate_fp8_split_view(src_fp8_kv, "dsa_kv_gather_fp8_to_split_range(src)", err) ||
        !validate_fp8_split_view(dst_split_view, "dsa_kv_gather_fp8_to_split_range(dst)", err)) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(dst_split_view.contiguous) & 15u) != 0u ||
        (dst_split_view.split_scale_offset_bytes & 15u) != 0u) {
        err = "dsa_kv_gather_fp8_to_split_range: dst_split_view must be 16-byte aligned";
        return false;
    }
    if (dst_cap_rows > UINT64_MAX / sizeof(DsaFp8KvCodes) ||
        dst_split_view.split_scale_offset_bytes < dst_cap_rows * sizeof(DsaFp8KvCodes) ||
        dst_cap_rows > (UINT64_MAX - dst_split_view.split_scale_offset_bytes) / sizeof(DsaFp8KvScales)) {
        err = "dsa_kv_gather_fp8_to_split_range: dst split_scale_offset_bytes out of bounds for dst_cap_rows";
        return false;
    }
    if (src_fp8_kv.pages == nullptr) {
        if ((reinterpret_cast<uintptr_t>(src_fp8_kv.contiguous) & 15u) != 0u) {
            err = "dsa_kv_gather_fp8_to_split_range: contiguous src_fp8_kv.contiguous must be 16-byte aligned";
            return false;
        }
        if (src_fp8_kv.format == DsaKvFormat::Fp8_528_Split) {
            if ((src_fp8_kv.split_scale_offset_bytes & 15u) != 0u) {
                err = "dsa_kv_gather_fp8_to_split_range: contiguous src split_scale_offset_bytes must be 16-byte aligned";
                return false;
            }
            if (end_row > UINT64_MAX / sizeof(DsaFp8KvCodes) ||
                src_fp8_kv.split_scale_offset_bytes < end_row * sizeof(DsaFp8KvCodes) ||
                end_row > (UINT64_MAX - src_fp8_kv.split_scale_offset_bytes) / sizeof(DsaFp8KvScales)) {
                err = "dsa_kv_gather_fp8_to_split_range: src split_scale_offset_bytes out of bounds for row range";
                return false;
            }
        } else {
            if (end_row > UINT64_MAX / sizeof(DsaFp8KvRow)) {
                err = "dsa_kv_gather_fp8_to_split_range: contiguous src row byte offset overflow";
                return false;
            }
        }
    } else {
        if (src_fp8_kv.page_shift >= 32u) {
            err = "dsa_kv_gather_fp8_to_split_range: invalid paged src_fp8_kv page_shift";
            return false;
        }
        const uint64_t page_tokens = 1ull << src_fp8_kv.page_shift;
        if (src_fp8_kv.page_mask != static_cast<uint32_t>(page_tokens - 1ull)) {
            err = "dsa_kv_gather_fp8_to_split_range: invalid paged src_fp8_kv page_mask";
            return false;
        }
        if ((src_fp8_kv.layer_stride_bytes & 15u) != 0u) {
            err = "dsa_kv_gather_fp8_to_split_range: paged src layer_stride_bytes must be 16-byte aligned";
            return false;
        }
        if (src_fp8_kv.layer_stride_bytes == 0ull ||
            static_cast<uint64_t>(src_fp8_kv.layer_idx) >
                (UINT64_MAX - src_fp8_kv.layer_stride_bytes) / src_fp8_kv.layer_stride_bytes) {
            err = "dsa_kv_gather_fp8_to_split_range: paged src layer_idx * layer_stride_bytes invalid or overflow";
            return false;
        }
        if (src_fp8_kv.format == DsaKvFormat::Fp8_528_Split) {
            const uint64_t codes_bytes = page_tokens * sizeof(DsaFp8KvCodes);
            const uint64_t scales_bytes = page_tokens * sizeof(DsaFp8KvScales);
            const uint64_t eff_scale_off = (src_fp8_kv.split_scale_offset_bytes != 0ull)
                                               ? src_fp8_kv.split_scale_offset_bytes
                                               : codes_bytes;
            if ((eff_scale_off & 15u) != 0u) {
                err = "dsa_kv_gather_fp8_to_split_range: paged src split_scale_offset_bytes must be 16-byte aligned";
                return false;
            }
            if (eff_scale_off < codes_bytes ||
                scales_bytes > UINT64_MAX - eff_scale_off ||
                eff_scale_off + scales_bytes > src_fp8_kv.layer_stride_bytes) {
                err = "dsa_kv_gather_fp8_to_split_range: paged src split_scale_offset_bytes exceeds layer_stride_bytes";
                return false;
            }
        } else {
            const uint64_t rows_bytes = page_tokens * sizeof(DsaFp8KvRow);
            if (src_fp8_kv.layer_stride_bytes < rows_bytes) {
                err = "dsa_kv_gather_fp8_to_split_range: paged src layer_stride_bytes too small for Fp8_528 page";
                return false;
            }
        }
    }
    const uint32_t gx = static_cast<uint32_t>(std::min<uint64_t>(num_rows, 4096ull));
    dsa_kv_gather_fp8_to_split_kernel<<<gx, 32u, 0, static_cast<cudaStream_t>(stream)>>>(
        src_fp8_kv, dst_split_view, start_row, num_rows);
    return check_launch("dsa_kv_gather_fp8_to_split_range", err);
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
                    std::string& err,
                    const int32_t* base_pos_dev) {
    if (batch == 0u || h_q == 0u) return true;
    if (q_dev == nullptr || out_dev == nullptr || (kv.contiguous == nullptr && kv.pages == nullptr)) {
        err = "dsa_mqa_decode: null pointer";
        return false;
    }
    if (!validate_fp8_split_view(kv, "dsa_mqa_decode", err)) return false;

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
        case 0u: ok = launch_mqa_warp<false, false, false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 1u: ok = launch_mqa_warp<false, false, false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 2u: ok = launch_mqa_warp<false, false, true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 3u: ok = launch_mqa_warp<false, false, true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 4u: ok = launch_mqa_warp<false, true,  false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 5u: ok = launch_mqa_warp<false, true,  false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 6u: ok = launch_mqa_warp<false, true,  true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 7u: ok = launch_mqa_warp<false, true,  true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 8u: ok = launch_mqa_warp<true,  false, false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 9u: ok = launch_mqa_warp<true,  false, false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 10u: ok = launch_mqa_warp<true, false, true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 11u: ok = launch_mqa_warp<true, false, true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 12u: ok = launch_mqa_warp<true, true,  false, false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 13u: ok = launch_mqa_warp<true, true,  false, true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 14u: ok = launch_mqa_warp<true, true,  true,  false>(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
        case 15u: ok = launch_mqa_warp<true, true,  true,  true >(q_dev, kv, selected_indices_dev, out_dev, partial_o, partial_m, partial_l, base_pos, base_pos_dev, batch, h_q, topk, splits, softmax_scale, s, err); break;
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
    if (dsa_device_sm() < 80) {
        return dsa_mqa_decode(q_dev, q_is_bf16, bf16_kv, selected_indices_dev, out_dev, out_is_bf16,
                              base_pos, batch, h_q, topk, softmax_scale, nullptr, 1u, stream, err);
    }
    const dim3 grid((h_q + 15u) / 16u, batch);
    auto s = static_cast<cudaStream_t>(stream);
    if (use_m5_dsa_tc_prefill()) {
        if (q_is_bf16 && out_is_bf16) {
            return ::extensa::pdl_launch("dsa_mqa_prefill_bf16_v2", err, dsa_mqa_prefill_bf16_tc_v2_kernel<true, true>,
                                         grid, dim3(128u), 0, s,
                                         q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                         softmax_scale);
        } else if (q_is_bf16 && !out_is_bf16) {
            return ::extensa::pdl_launch("dsa_mqa_prefill_bf16_v2", err, dsa_mqa_prefill_bf16_tc_v2_kernel<true, false>,
                                         grid, dim3(128u), 0, s,
                                         q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                         softmax_scale);
        } else if (!q_is_bf16 && out_is_bf16) {
            return ::extensa::pdl_launch("dsa_mqa_prefill_bf16_v2", err, dsa_mqa_prefill_bf16_tc_v2_kernel<false, true>,
                                         grid, dim3(128u), 0, s,
                                         q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                         softmax_scale);
        }
        return ::extensa::pdl_launch("dsa_mqa_prefill_bf16_v2", err, dsa_mqa_prefill_bf16_tc_v2_kernel<false, false>,
                                     grid, dim3(128u), 0, s,
                                     q_dev, bf16_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                     softmax_scale);
    }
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

bool dsa_mqa_prefill_fp8_tc(const void* q_dev,
                            bool q_is_bf16,
                            DsaKvView fp8_kv,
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
    if (q_dev == nullptr || out_dev == nullptr || (fp8_kv.contiguous == nullptr && fp8_kv.pages == nullptr) ||
        !is_fp8_kv_format(fp8_kv.format)) {
        err = "dsa_mqa_prefill_fp8_tc: invalid argument or non-FP8 kv view";
        return false;
    }
    if (!validate_fp8_split_view(fp8_kv, "dsa_mqa_prefill_fp8_tc", err)) return false;
    if (dsa_device_sm() < 80) {
        return dsa_mqa_prefill_fp8_direct(q_dev, q_is_bf16, fp8_kv, selected_indices_dev, out_dev, out_is_bf16,
                                          base_pos, batch, h_q, topk, softmax_scale, stream, err);
    }
    const dim3 grid((h_q + 15u) / 16u, batch);
    auto s = static_cast<cudaStream_t>(stream);
    auto launch = [&]<bool UseCpAsync>() -> bool {
        if (q_is_bf16 && out_is_bf16) {
            return ::extensa::pdl_launch("dsa_mqa_prefill_fp8_tc", err,
                                         dsa_mqa_prefill_fp8_tc_kernel<true, true, UseCpAsync>,
                                         grid, dim3(128u), 0, s,
                                         q_dev, fp8_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                         softmax_scale);
        } else if (q_is_bf16 && !out_is_bf16) {
            return ::extensa::pdl_launch("dsa_mqa_prefill_fp8_tc", err,
                                         dsa_mqa_prefill_fp8_tc_kernel<true, false, UseCpAsync>,
                                         grid, dim3(128u), 0, s,
                                         q_dev, fp8_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                         softmax_scale);
        } else if (!q_is_bf16 && out_is_bf16) {
            return ::extensa::pdl_launch("dsa_mqa_prefill_fp8_tc", err,
                                         dsa_mqa_prefill_fp8_tc_kernel<false, true, UseCpAsync>,
                                         grid, dim3(128u), 0, s,
                                         q_dev, fp8_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                         softmax_scale);
        }
        return ::extensa::pdl_launch("dsa_mqa_prefill_fp8_tc", err,
                                     dsa_mqa_prefill_fp8_tc_kernel<false, false, UseCpAsync>,
                                     grid, dim3(128u), 0, s,
                                     q_dev, fp8_kv, selected_indices_dev, out_dev, base_pos, h_q, topk,
                                     softmax_scale);
    };
    if (fp8_kv.has_host_pages) {
        return launch.template operator()<false>();
    }
    return launch.template operator()<true>();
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
    if (kv.has_host_pages && batch <= 16u) {
        return dsa_mqa_prefill_fp8_direct(q_dev, q_is_bf16, kv, selected_indices_dev, out_dev, out_is_bf16,
                                          base_pos, batch, h_q, topk, softmax_scale, stream, err);
    }
    if (use_m5_dsa_tc_prefill() && dsa_device_sm() >= 80) {
        return dsa_mqa_prefill_fp8_tc(q_dev, q_is_bf16, kv, selected_indices_dev, out_dev, out_is_bf16,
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
