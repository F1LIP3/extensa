// Module: Blackwell sm_120a Full-Rate mxf4nvf4 (4,096 FLOP/clk/SM, OMMA.SF.16864) Prefill GEMMs.
// Strictly prefill-only (never dispatched on B=1..32 decode/verify):
//   1. scale_vec::2X (.ue8m0) MXFP4 grouped MoE prefill:
//        - quantize_f32_to_mxfp4_kernel (2-candidate exact L2 MSE UE8M0)
//        - build_mxfp4_tile_table_kernel<TM> (exact GPU tile schedule, 0 host sync)
//        - mxfp4_w4a4_w1_relu2_kernel<TM> (TM in {64,128}, fused Clamped ReLU^2 + MXFP4 epilogue, 0 SMEM epilogue)
//        - mxfp4_w4a4_w2_accum_kernel<TM> (TM in {64,128}, coalesced float2 atomic / det_acc 2^26 fixed-point)
//   2. scale_vec::4X (.ue4m3) NVFP4 dense prefill + TMA:
//        - quantize_f32_to_nvfp4_prefill_kernel<ApplyRht128> (single-read fused RHT-128 + Four-over-Six)
//        - gemm_nvfp4_tma_kernel (BM=128, BN=128, BK=128, UTMALDG.2D + CU_TENSOR_MAP_SWIZZLE_64B, dynamic cuTensorMapEncodeTiled)
//        - gemm_nvfp4_cpasync_kernel (identical math using cp.async.cg 16B fallback)
// Portable across sm_61/sm_75/sm_86/sm_89/sm_120a and Windows MSVC (zero -lcuda / cuda.lib link dependency).

#include "extensa/ops/gemm_blackwell_mxfp4.hpp"
#include "extensa/ops/l2.cuh"
#include "extensa/ops/rht128.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && defined(__has_include)
#if __has_include(<cuda.h>) && __has_include(<cudaTypedefs.h>)
#if !defined(__CUDA_ARCH_LIST__)
#define EXTENSA_MXFP4_HAVE_TMA 1
#elif defined(_MSC_VER)
#if __CUDA_ARCH_LIST__ >= 1200
#define EXTENSA_MXFP4_HAVE_TMA 1
#endif
#else
#if ((0, __CUDA_ARCH_LIST__) >= 1200)
#define EXTENSA_MXFP4_HAVE_TMA 1
#endif
#endif
#endif
#endif
#ifndef EXTENSA_MXFP4_HAVE_TMA
#define EXTENSA_MXFP4_HAVE_TMA 0
#endif

#if EXTENSA_MXFP4_HAVE_TMA
#include <cuda.h>
#include <cudaTypedefs.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>

namespace extensa::ops {

namespace {

constexpr float kFp8E4M3Max = 448.0f;

inline uint64_t align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

inline int query_device_cc() {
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

inline bool check_cuda_err(const char* what, std::string& err) {
    const cudaError_t st = cudaGetLastError();
    if (st != cudaSuccess) {
        err = std::string(what) + ": " + cudaGetErrorString(st);
        return false;
    }
    return true;
}

// =============================================================================
// Device Primitives (Portable + sm_120a mxf4nvf4 PTX)
// =============================================================================

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float warp_max_abs_f32(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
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

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

// Branchless signed E2M1 nibble + dequantized value (magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}).
__device__ __forceinline__ uint8_t f32_to_e2m1_signed(float x, float& q_val) {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float ax = fabsf(x);
    uint32_t mag = 0u;
    float mval = 0.0f;
    if (ax >= 0.25f) { mag = 1u; mval = 0.5f; }
    if (ax >= 0.75f) { mag = 2u; mval = 1.0f; }
    if (ax >= 1.25f) { mag = 3u; mval = 1.5f; }
    if (ax >= 1.75f) { mag = 4u; mval = 2.0f; }
    if (ax >= 2.50f) { mag = 5u; mval = 3.0f; }
    if (ax >= 3.50f) { mag = 6u; mval = 4.0f; }
    if (ax >= 5.00f) { mag = 7u; mval = 6.0f; }
    q_val = sign ? -mval : mval;
    return static_cast<uint8_t>(sign | mag);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

template <int Count, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
    [&]<int... Is>(std::integer_sequence<int, Is...>) {
        (fn(std::integral_constant<int, Is>{}), ...);
    }(std::make_integer_sequence<int, Count>{});
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float t = tanhf(x * inv_clamp_scale);
    const float y = fminf(fmaxf(0.0f, clamp_scale * t), clamp_scale);
    return y * y;
}

// Branchless non-negative E2M1 nibble + dequantized value (for Clamped ReLU^2 outputs >= 0).
__device__ __forceinline__ uint8_t f32_to_e2m1_nonneg(float ax, float& q_val) {
    uint32_t mag = 0u;
    float mval = 0.0f;
    if (ax >= 0.25f) { mag = 1u; mval = 0.5f; }
    if (ax >= 0.75f) { mag = 2u; mval = 1.0f; }
    if (ax >= 1.25f) { mag = 3u; mval = 1.5f; }
    if (ax >= 1.75f) { mag = 4u; mval = 2.0f; }
    if (ax >= 2.50f) { mag = 5u; mval = 3.0f; }
    if (ax >= 3.50f) { mag = 6u; mval = 4.0f; }
    if (ax >= 5.00f) { mag = 7u; mval = 6.0f; }
    q_val = mval;
    return static_cast<uint8_t>(mag);
}

// Exact 64-bit signed fixed-point (scale 2^26) accumulation matching gemv_moe_mxfp4.cu.
__device__ __forceinline__ void mxfp4_w4a4_out_add_f32(float* out, uint64_t* det_acc, size_t idx, float v) {
    if (det_acc != nullptr && fabsf(v) < 0x1p20f) {
        const long long q = __float2ll_rn(v * 0x1p26f);
        atomicAdd(reinterpret_cast<unsigned long long*>(det_acc + idx),
                  static_cast<unsigned long long>(q));
        return;
    }
    atomicAdd(out + idx, v);
}

__device__ __forceinline__ uint32_t opaque_u32(uint32_t v) {
    asm("" : "+r"(v));
    return v;
}

__device__ __forceinline__ unsigned smem_u32(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// Exact Swizzle<2, 4, 3> matching CU_TENSOR_MAP_SWIZZLE_64B: 0 bank conflicts for ldmatrix.x4 and x2!
__device__ __forceinline__ int swz64(int row, int seg16) {
    return row * 64 + ((seg16 ^ ((row >> 1) & 3)) << 4);
}

__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(smem_u32(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_async8(void* smem_dst, const void* gmem_src, int src_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :
                 : "r"(smem_u32(smem_dst)), "l"(gmem_src), "r"(src_bytes)
                 : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

// Full-rate sm_120a MXFP4 (scale_vec::2X, .ue8m0) MMA: 4,096 FLOP/clk/SM (OMMA.SF.16864.F32.E2M1.E2M1.E8).
// Bid in {0, 2} selects bytes [0..1] (k=0..63) or [2..3] (k=64..127); TidA in {0, 1}; TidB in {0..3}.
template <int Bid, int TidA, int TidB>
__device__ __forceinline__ void mma_mxfp4_2x(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, "
        "{%8,%9}, "
        "{%0,%1,%2,%3}, "
        "%10, {%12, %13}, "
        "%11, {%14, %15};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb),
          "n"(Bid), "n"(TidA), "n"(Bid), "n"(TidB));
}

// Full-rate sm_120a NVFP4 (scale_vec::4X, .ue4m3) MMA: 4,096 FLOP/clk/SM (OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X).
// Bid = 0 (all 4 bytes of 32-bit scale reg); TidA in {0, 1}; TidB in {0..3}.
template <int TidA, int TidB>
__device__ __forceinline__ void mma_nvfp4_4x(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1, unsigned sfa, unsigned sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, "
        "{%4,%5,%6,%7}, "
        "{%8,%9}, "
        "{%0,%1,%2,%3}, "
        "%10, {0, %12}, "
        "%11, {0, %13};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "r"(sfb),
          "n"(TidA), "n"(TidB));
}

#if EXTENSA_MXFP4_HAVE_TMA

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t arrive_cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :
                 : "r"(smem_u32(bar)), "r"(arrive_cnt)
                 : "memory");
}

__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* bar, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :
                 : "r"(smem_u32(bar)), "r"(tx_bytes)
                 : "memory");
}

__device__ __forceinline__ void mbar_wait_parity(uint64_t* bar, uint32_t parity) {
    const unsigned addr = smem_u32(bar);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "L_MBAR_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra L_MBAR_WAIT_%=;\n"
        "}\n"
        :
        : "r"(addr), "r"(parity)
        : "memory");
}

__device__ __forceinline__ void tma_load_2d(void* smem_dst, const void* tmap, int c0, int c1, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :
        : "r"(smem_u32(smem_dst)), "l"(tmap), "r"(c0), "r"(c1), "r"(smem_u32(bar))
        : "memory");
}

#endif  // EXTENSA_MXFP4_HAVE_TMA

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

// =============================================================================
// 1. Block-32 MXFP4 Activation Quantizer (2-Candidate Exact L2 MSE UE8M0)
// =============================================================================

__global__ void __launch_bounds__(256)
quantize_f32_to_mxfp4_kernel(const float* __restrict__ src,
                             uint8_t* __restrict__ dst_fp4,
                             uint8_t* __restrict__ dst_sc,
                             uint64_t total_blocks) {
    const uint64_t blk = (static_cast<uint64_t>(blockIdx.x) << 3) + (threadIdx.x >> 5);
    if (blk >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float v = src[(blk << 5) + lane];
    const float amax = warp_max_abs_f32(v);

    uint8_t e_best = 127u;
    uint8_t nib = 0u;
    if (amax > 0.0f) {
        const float ratio = fmaxf(amax * (1.0f / 6.0f), 1e-30f);
        const int e0 = max(1, min(253, static_cast<int>((__float_as_uint(ratio) + 0x007FFFFFu) >> 23)));
        const int e1 = max(1, e0 - 1);
        const float s0 = ue8m0_to_f32(static_cast<uint8_t>(e0));
        const float inv0 = ue8m0_to_f32(static_cast<uint8_t>(254 - e0));
        float q0 = 0.0f;
        const uint8_t nib0 = f32_to_e2m1_signed(v * inv0, q0);
        const float d0 = q0 * s0 - v;
        const float mse0 = warp_sum_f32(d0 * d0);

        if (e1 != e0) {
            const float s1 = ue8m0_to_f32(static_cast<uint8_t>(e1));
            const float inv1 = ue8m0_to_f32(static_cast<uint8_t>(254 - e1));
            float q1 = 0.0f;
            const uint8_t nib1 = f32_to_e2m1_signed(v * inv1, q1);
            const float d1 = q1 * s1 - v;
            const float mse1 = warp_sum_f32(d1 * d1);
            if (mse1 < mse0) {
                e_best = static_cast<uint8_t>(e1);
                nib = nib1;
            } else {
                e_best = static_cast<uint8_t>(e0);
                nib = nib0;
            }
        } else {
            e_best = static_cast<uint8_t>(e0);
            nib = nib0;
        }
    }

    const uint32_t pair_hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(nib), 1, 32);
    const uint32_t byte_val = static_cast<uint32_t>(nib) | (pair_hi << 4);
    const uint32_t b0 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 0u, 32);
    const uint32_t b1 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 2u, 32);
    const uint32_t b2 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 4u, 32);
    const uint32_t b3 = __shfl_sync(0xffffffffu, byte_val, (lane & 3u) * 8u + 6u, 32);
    if (lane < 4u) {
        const uint32_t packed = (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
        reinterpret_cast<uint32_t*>(dst_fp4)[(blk << 2) + lane] = packed;
    }
    if (lane == 0u) {
        dst_sc[blk] = e_best;
    }
}

// =============================================================================
// 2. Exact GPU Tile Schedule + sm_120a scale_vec::2X MXFP4 Grouped MoE Kernels
// =============================================================================

struct alignas(16) Mxfp4TileDesc {
    uint32_t u_idx;
    uint32_t pair_off;
    uint32_t count;
    uint32_t _pad;
};

template <uint32_t TM>
__global__ void __launch_bounds__(256)
build_mxfp4_tile_table_kernel(const uint32_t* __restrict__ unique_off,
                              const uint32_t* __restrict__ unique_cnt,
                              uint32_t num_unique_cap,
                              const uint32_t* __restrict__ num_unique_dev,
                              Mxfp4TileDesc* __restrict__ tiles,
                              uint32_t* __restrict__ tiles_n_out,
                              uint32_t max_tiles) {
    __shared__ uint32_t s_warp_sum[8];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t nu = num_unique_dev ? min(*num_unique_dev, num_unique_cap) : num_unique_cap;

    uint32_t base_tile = 0u;
    for (uint32_t u_base = 0u; u_base < nu; u_base += 256u) {
        const uint32_t u = u_base + tid;
        const uint32_t cnt = (u < nu) ? unique_cnt[u] : 0u;
        const uint32_t nt = (cnt + TM - 1u) / TM;

        // Inclusive warp scan.
        uint32_t x = nt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, x, off, 32);
            if (lane >= static_cast<uint32_t>(off)) x += y;
        }
        if (lane == 31u) s_warp_sum[warp] = x;
        __syncthreads();

        // Warp 0 scans the 8 warp totals in place.
        if (warp == 0u) {
            uint32_t wv = (lane < 8u) ? s_warp_sum[lane] : 0u;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t y = __shfl_up_sync(0xffffffffu, wv, off, 32);
                if (lane >= static_cast<uint32_t>(off)) wv += y;
            }
            if (lane < 8u) s_warp_sum[lane] = wv;
        }
        __syncthreads();

        const uint32_t warp_excl = (warp > 0u) ? s_warp_sum[warp - 1u] : 0u;
        const uint32_t excl = base_tile + warp_excl + (x - nt);
        if (nt > 0u) {
            const uint32_t off0 = unique_off[u];
            for (uint32_t k = 0u; k < nt; ++k) {
                const uint32_t idx = excl + k;
                if (idx < max_tiles) {
                    const uint32_t rem = cnt - k * TM;
                    tiles[idx] = Mxfp4TileDesc{u, off0 + k * TM, (rem < TM) ? rem : TM, 0u};
                }
            }
        }
        base_tile += s_warp_sum[7];
        __syncthreads();
    }

    if (tid == 0u) {
        *tiles_n_out = (base_tile < max_tiles) ? base_tile : max_tiles;
    }
}

// W1 grouped MXFP4 W4A4 (scale_vec::2X) + fused Clamped ReLU^2 + block-32 MXFP4 quantize epilogue.
// Grid: (I / 128, max_tiles), Block: 256 threads (4M x 2N warps = 32M rows/warp -> 0-SMEM epilogue!).
template <int TM>
__global__ void __launch_bounds__(256, 2)
mxfp4_w4a4_w1_relu2_kernel(const uint8_t* const* __restrict__ unique_slots,
                           const uint32_t* __restrict__ pair_tok,
                           const Mxfp4TileDesc* __restrict__ tiles,
                           const uint32_t* __restrict__ tiles_n,
                           const uint8_t* __restrict__ x_fp4,
                           const uint8_t* __restrict__ x_sc,
                           uint8_t* __restrict__ inter_fp4,
                           uint8_t* __restrict__ inter_sc,
                           uint32_t latent_dim,
                           uint32_t expert_hidden_dim,
                           uint64_t w1_data_off,
                           uint64_t w1_scale_off,
                           float clamp_scale,
                           float inv_clamp_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= *tiles_n) return;

    const Mxfp4TileDesc td = tiles[tile_id];
    const int tc = static_cast<int>(td.count);
    const uint32_t pb = td.pair_off;
    const uint32_t m0 = blockIdx.x << 7;
    if (m0 >= expert_hidden_dim) return;

    struct alignas(128) W1Smem {
        unsigned char a[2][128 * 64];
        unsigned char b[2][TM * 64];
        unsigned char sca[2][128 * 4];
        unsigned char scb[2][TM * 4];
        uint32_t tok[TM];
    };
    __shared__ W1Smem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 1;  // 0..3 -> 32 weight rows/warp (2 x m16)
    const int wn = warp & 1;   // 0..1 -> (TM/2) tokens/warp

    if (tid < tc) {
        smem.tok[tid] = pair_tok[pb + static_cast<uint32_t>(tid)];
    }
    __syncthreads();

    const uint32_t code_row = opaque_u32(latent_dim >> 1);
    const uint32_t scale_row = opaque_u32(latent_dim >> 5);
    const int ks_total = static_cast<int>(latent_dim >> 7);

    const uint8_t* slot = unique_slots[td.u_idx];
    const uint8_t* w_data = slot + w1_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* w_sc = slot + w1_scale_off + static_cast<size_t>(m0) * scale_row;

    const int ar = tid >> 2;  // 0..63
    const int ac = tid & 3;   // 0..3
    const uint32_t tok0 = (ar < tc) ? smem.tok[ar] : 0u;
    const int b0_bytes = (ar < tc) ? 16 : 0;
    const uint32_t tok1 = (TM == 128 && (ar + 64) < tc) ? smem.tok[ar + 64] : 0u;
    const int b1_bytes = (TM == 128 && (ar + 64) < tc) ? 16 : 0;
    const int scb_r = tid - 128;
    const uint32_t tok_sc = (scb_r >= 0 && scb_r < tc) ? smem.tok[scb_r] : 0u;
    const int scb_bytes = (scb_r >= 0 && scb_r < tc) ? 4 : 0;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* as_p = smem.a[stage];
        unsigned char* bs_p = smem.b[stage];
        unsigned char* scas = smem.sca[stage];
        unsigned char* scbs = smem.scb[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16<l2::Evict::first>(as_p + swz64(ar, ac),
                                         w_data + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(as_p + swz64(ar + 64, ac),
                                         w_data + static_cast<size_t>(ar + 64) * code_row + koff, pol_first);
        l2::cp_async16_z<l2::Evict::none>(bs_p + swz64(ar, ac),
                                          x_fp4 + static_cast<size_t>(tok0) * code_row + koff, b0_bytes, pol_none);
        if constexpr (TM == 128) {
            l2::cp_async16_z<l2::Evict::none>(bs_p + swz64(ar + 64, ac),
                                              x_fp4 + static_cast<size_t>(tok1) * code_row + koff, b1_bytes, pol_none);
        }
        if (tid < 128) {
            cp_async4(scas + tid * 4, w_sc + static_cast<size_t>(tid) * scale_row + static_cast<size_t>(ks) * 4u, 4);
        } else if (scb_r < TM) {
            cp_async4(scbs + scb_r * 4,
                      x_sc + static_cast<size_t>(tok_sc) * scale_row + static_cast<size_t>(ks) * 4u, scb_bytes);
        }
        cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    constexpr int kNT = TM / 16;  // 8 (TM=128) or 4 (TM=64)
    constexpr int kNG = kNT / 4;  // 2 (TM=128) or 1 (TM=64)
    float acc[2][kNT][4] = {};
    const int wn_base = wn * (TM / 2);
    const bool warp_active = (wn_base < tc);
    const int sa_row = wm * 32 + (mc >> 1) * 16 + mg + (mc & 1) * 8;

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        if (warp_active) {
            const unsigned char* as_p = smem.a[stage];
            const unsigned char* bs_p = smem.b[stage];
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(smem.sca[stage] + sa_row * 4);
            uint32_t sfb[kNG];
#pragma unroll
            for (int ng = 0; ng < kNG; ++ng) {
                const int sb_row = wn_base + ng * 32 + mc * 8 + mg;
                sfb[ng] = *reinterpret_cast<const uint32_t*>(smem.scb[stage] + sb_row * 4);
            }

            // kk = 0 (k = 0..63, Bid = 0)
            {
                unsigned a0[4], a1[4];
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32(as_p + swz64(wm * 32 + (lane & 15), lane >> 4)));
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32(as_p + swz64(wm * 32 + 16 + (lane & 15), lane >> 4)));
                static_for<kNT>([&](auto nt_c) {
                    constexpr int nt = nt_c.value;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_u32(bs_p + swz64(wn_base + nt * 8 + (lane & 7), (lane >> 3) & 1)));
                    mma_mxfp4_2x<0, 0, nt & 3>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                               a0[0], a0[1], a0[2], a0[3], b0, b1, sfa, sfb[nt >> 2]);
                    mma_mxfp4_2x<0, 1, nt & 3>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                               a1[0], a1[1], a1[2], a1[3], b0, b1, sfa, sfb[nt >> 2]);
                });
            }
            // kk = 1 (k = 64..127, Bid = 2)
            {
                unsigned a0[4], a1[4];
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32(as_p + swz64(wm * 32 + (lane & 15), 2 + (lane >> 4))));
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32(as_p + swz64(wm * 32 + 16 + (lane & 15), 2 + (lane >> 4))));
                static_for<kNT>([&](auto nt_c) {
                    constexpr int nt = nt_c.value;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_u32(bs_p + swz64(wn_base + nt * 8 + (lane & 7), 2 + ((lane >> 3) & 1))));
                    mma_mxfp4_2x<2, 0, nt & 3>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                               a0[0], a0[1], a0[2], a0[3], b0, b1, sfa, sfb[nt >> 2]);
                    mma_mxfp4_2x<2, 1, nt & 3>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                               a1[0], a1[1], a1[2], a1[3], b0, b1, sfa, sfb[nt >> 2]);
                });
            }
        }

        __syncthreads();
        if (ks + 2 < ks_total) {
            stage_tile(stage, ks + 2);
        }
    }

    if (!warp_active) return;

    // Zero-SMEM warp-local Clamped ReLU^2 + 2-candidate MSE block-32 MXFP4 quantize epilogue.
    // Lanes with identical mc (mg = 0..7) hold all 32 contiguous output channels [wm*32 .. wm*32 + 31]
    // for token t0 = wn_base + nt*8 + mc*2 + 0 and token t1 = t0 + 1.
    const size_t out_code_stride = static_cast<size_t>(expert_hidden_dim >> 1);
    const size_t out_sc_stride = static_cast<size_t>(expert_hidden_dim >> 5);
    const size_t m_byte_off = static_cast<size_t>(m0 + static_cast<uint32_t>(wm * 32)) >> 1;
    const size_t m_blk_off = static_cast<size_t>(m0 + static_cast<uint32_t>(wm * 32)) >> 5;

    auto emit_block32 = [&](float x0, float x1, float x2, float x3, int t_loc) {
        const float v0 = clamped_relu2_f32(x0, clamp_scale, inv_clamp_scale);
        const float v1 = clamped_relu2_f32(x1, clamp_scale, inv_clamp_scale);
        const float v2 = clamped_relu2_f32(x2, clamp_scale, inv_clamp_scale);
        const float v3 = clamped_relu2_f32(x3, clamp_scale, inv_clamp_scale);

        float amax = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16, 32));

        // Fully convergent across all 32 lanes (all 4 mc tokens execute every __shfl_xor_sync together,
        // avoiding undefined divergent 0xffffffff mask when partial/zero tokens coexist with active tokens).
        const bool nz = (amax > 0.0f);
        const float ratio = nz ? fmaxf(amax * (1.0f / 6.0f), 1e-30f) : 1.0f;
        const int e0 = nz ? max(1, min(253, static_cast<int>((__float_as_uint(ratio) + 0x007FFFFFu) >> 23))) : 127;
        const int e1 = max(1, e0 - 1);
        const float s0 = ue8m0_to_f32(static_cast<uint8_t>(e0));
        const float inv0 = nz ? ue8m0_to_f32(static_cast<uint8_t>(254 - e0)) : 0.0f;
        float q00, q01, q02, q03;
        const uint8_t c00 = f32_to_e2m1_nonneg(v0 * inv0, q00);
        const uint8_t c01 = f32_to_e2m1_nonneg(v1 * inv0, q01);
        const uint8_t c02 = f32_to_e2m1_nonneg(v2 * inv0, q02);
        const uint8_t c03 = f32_to_e2m1_nonneg(v3 * inv0, q03);
        const float d00 = q00 * s0 - v0, d01 = q01 * s0 - v1, d02 = q02 * s0 - v2, d03 = q03 * s0 - v3;
        float mse0 = d00 * d00 + d01 * d01 + d02 * d02 + d03 * d03;
        mse0 += __shfl_xor_sync(0xffffffffu, mse0, 4, 32);
        mse0 += __shfl_xor_sync(0xffffffffu, mse0, 8, 32);
        mse0 += __shfl_xor_sync(0xffffffffu, mse0, 16, 32);

        const float s1 = ue8m0_to_f32(static_cast<uint8_t>(e1));
        const float inv1 = nz ? ue8m0_to_f32(static_cast<uint8_t>(254 - e1)) : 0.0f;
        float q10, q11, q12, q13;
        const uint8_t c10 = f32_to_e2m1_nonneg(v0 * inv1, q10);
        const uint8_t c11 = f32_to_e2m1_nonneg(v1 * inv1, q11);
        const uint8_t c12 = f32_to_e2m1_nonneg(v2 * inv1, q12);
        const uint8_t c13 = f32_to_e2m1_nonneg(v3 * inv1, q13);
        const float d10 = q10 * s1 - v0, d11 = q11 * s1 - v1, d12 = q12 * s1 - v2, d13 = q13 * s1 - v3;
        float mse1 = d10 * d10 + d11 * d11 + d12 * d12 + d13 * d13;
        mse1 += __shfl_xor_sync(0xffffffffu, mse1, 4, 32);
        mse1 += __shfl_xor_sync(0xffffffffu, mse1, 8, 32);
        mse1 += __shfl_xor_sync(0xffffffffu, mse1, 16, 32);

        const bool use_e1 = nz && (e1 != e0) && (mse1 < mse0);
        const uint8_t e_best = nz ? static_cast<uint8_t>(use_e1 ? e1 : e0) : 127u;
        const uint32_t n0 = nz ? static_cast<uint32_t>(use_e1 ? c10 : c00) : 0u;
        const uint32_t n1 = nz ? static_cast<uint32_t>(use_e1 ? c11 : c01) : 0u;
        const uint32_t n2 = nz ? static_cast<uint32_t>(use_e1 ? c12 : c02) : 0u;
        const uint32_t n3 = nz ? static_cast<uint32_t>(use_e1 ? c13 : c03) : 0u;

        // Pair (mg, mg+1) nibbles into 4 bytes per even mg lane, then transpose into contiguous uint4 on mg==0.
        const uint32_t p0 = __shfl_xor_sync(0xffffffffu, n0, 4, 32);
        const uint32_t p1 = __shfl_xor_sync(0xffffffffu, n1, 4, 32);
        const uint32_t p2 = __shfl_xor_sync(0xffffffffu, n2, 4, 32);
        const uint32_t p3 = __shfl_xor_sync(0xffffffffu, n3, 4, 32);
        const uint32_t w = (n0 | (p0 << 4)) | ((n1 | (p1 << 4)) << 8) |
                           ((n2 | (p2 << 4)) << 16) | ((n3 | (p3 << 4)) << 24);
        const uint32_t w0 = __shfl_sync(0xffffffffu, w, mc, 32);
        const uint32_t w2 = __shfl_sync(0xffffffffu, w, mc + 8, 32);
        const uint32_t w4 = __shfl_sync(0xffffffffu, w, mc + 16, 32);
        const uint32_t w6 = __shfl_sync(0xffffffffu, w, mc + 24, 32);

        if (mg == 0 && t_loc < tc) {
            const uint32_t u0 = __byte_perm(__byte_perm(w0, w2, 0x0040u), __byte_perm(w4, w6, 0x0040u), 0x5410u);
            const uint32_t u1 = __byte_perm(__byte_perm(w0, w2, 0x0051u), __byte_perm(w4, w6, 0x0051u), 0x5410u);
            const uint32_t u2 = __byte_perm(__byte_perm(w0, w2, 0x0062u), __byte_perm(w4, w6, 0x0062u), 0x5410u);
            const uint32_t u3 = __byte_perm(__byte_perm(w0, w2, 0x0073u), __byte_perm(w4, w6, 0x0073u), 0x5410u);
            const size_t p = static_cast<size_t>(pb) + static_cast<size_t>(t_loc);
            *reinterpret_cast<uint4*>(inter_fp4 + p * out_code_stride + m_byte_off) = make_uint4(u0, u1, u2, u3);
            inter_sc[p * out_sc_stride + m_blk_off] = e_best;
        }
    };

    static_for<kNT>([&](auto nt_c) {
        constexpr int nt = nt_c.value;
        const int t0 = wn_base + nt * 8 + mc * 2;
        emit_block32(acc[0][nt][0], acc[0][nt][2], acc[1][nt][0], acc[1][nt][2], t0);
        emit_block32(acc[0][nt][1], acc[0][nt][3], acc[1][nt][1], acc[1][nt][3], t0 + 1);
    });
#else
    (void)unique_slots; (void)pair_tok; (void)tiles; (void)tiles_n;
    (void)x_fp4; (void)x_sc; (void)inter_fp4; (void)inter_sc;
    (void)latent_dim; (void)expert_hidden_dim; (void)w1_data_off; (void)w1_scale_off;
    (void)clamp_scale; (void)inv_clamp_scale;
    __trap();
#endif
}

// W2 grouped MXFP4 W4A4 (scale_vec::2X) + weighted accumulate into out[tok, latent_dim] (or det_acc 2^26).
// Grid: (L / 128, max_tiles), Block: 256 threads (4M x 2N warps).
template <int TM>
__global__ void __launch_bounds__(256, 2)
mxfp4_w4a4_w2_accum_kernel(const uint8_t* const* __restrict__ unique_slots,
                           const uint32_t* __restrict__ pair_tok,
                           const float* __restrict__ pair_w,
                           const Mxfp4TileDesc* __restrict__ tiles,
                           const uint32_t* __restrict__ tiles_n,
                           const uint8_t* __restrict__ inter_fp4,
                           const uint8_t* __restrict__ inter_sc,
                           float* __restrict__ out,
                           uint32_t latent_dim,
                           uint32_t expert_hidden_dim,
                           uint64_t w2_data_off,
                           uint64_t w2_scale_off,
                           uint64_t* __restrict__ det_acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= *tiles_n) return;

    const Mxfp4TileDesc td = tiles[tile_id];
    const int tc = static_cast<int>(td.count);
    const uint32_t pb = td.pair_off;
    const uint32_t m0 = blockIdx.x << 7;
    if (m0 >= latent_dim) return;

    struct alignas(128) W2Smem {
        unsigned char a[2][128 * 64];
        unsigned char b[2][TM * 64];
        unsigned char sca[2][128 * 4];
        unsigned char scb[2][TM * 4];
        uint32_t tok[TM];
        float pw[TM];
    };
    __shared__ W2Smem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 1;
    const int wn = warp & 1;

    if (tid < tc) {
        smem.tok[tid] = pair_tok[pb + static_cast<uint32_t>(tid)];
        smem.pw[tid] = pair_w[pb + static_cast<uint32_t>(tid)];
    }
    __syncthreads();

    const uint32_t code_row = opaque_u32(expert_hidden_dim >> 1);
    const uint32_t scale_row = opaque_u32(expert_hidden_dim >> 5);
    const int ks_total = static_cast<int>(expert_hidden_dim >> 7);

    const uint8_t* slot = unique_slots[td.u_idx];
    const uint8_t* w_data = slot + w2_data_off + static_cast<size_t>(m0) * code_row;
    const uint8_t* w_sc = slot + w2_scale_off + static_cast<size_t>(m0) * scale_row;
    const uint8_t* b_data_base = inter_fp4 + static_cast<size_t>(pb) * code_row;
    const uint8_t* b_sc_base = inter_sc + static_cast<size_t>(pb) * scale_row;

    const int ar = tid >> 2;
    const int ac = tid & 3;
    const int b0_bytes = (ar < tc) ? 16 : 0;
    const int b1_bytes = (TM == 128 && (ar + 64) < tc) ? 16 : 0;
    const int scb_r = tid - 128;
    const int scb_bytes = (scb_r >= 0 && scb_r < tc) ? 4 : 0;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto stage_tile = [&](int stage, int ks) {
        unsigned char* as_p = smem.a[stage];
        unsigned char* bs_p = smem.b[stage];
        unsigned char* scas = smem.sca[stage];
        unsigned char* scbs = smem.scb[stage];
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16<l2::Evict::first>(as_p + swz64(ar, ac),
                                         w_data + static_cast<size_t>(ar) * code_row + koff, pol_first);
        l2::cp_async16<l2::Evict::first>(as_p + swz64(ar + 64, ac),
                                         w_data + static_cast<size_t>(ar + 64) * code_row + koff, pol_first);
        l2::cp_async16_z<l2::Evict::none>(bs_p + swz64(ar, ac),
                                          b_data_base + static_cast<size_t>((ar < tc) ? ar : 0) * code_row + koff,
                                          b0_bytes, pol_none);
        if constexpr (TM == 128) {
            l2::cp_async16_z<l2::Evict::none>(
                bs_p + swz64(ar + 64, ac),
                b_data_base + static_cast<size_t>(((ar + 64) < tc) ? (ar + 64) : 0) * code_row + koff,
                b1_bytes, pol_none);
        }
        if (tid < 128) {
            cp_async4(scas + tid * 4, w_sc + static_cast<size_t>(tid) * scale_row + static_cast<size_t>(ks) * 4u, 4);
        } else if (scb_r < TM) {
            const int sr = (scb_r < tc) ? scb_r : 0;
            cp_async4(scbs + scb_r * 4,
                      b_sc_base + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 4u, scb_bytes);
        }
        cp_commit();
    };

    stage_tile(0, 0);
    if (ks_total > 1) stage_tile(1, 1);

    constexpr int kNT = TM / 16;
    constexpr int kNG = kNT / 4;
    float acc[2][kNT][4] = {};
    const int wn_base = wn * (TM / 2);
    const bool warp_active = (wn_base < tc);
    const int sa_row = wm * 32 + (mc >> 1) * 16 + mg + (mc & 1) * 8;

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        if (warp_active) {
            const unsigned char* as_p = smem.a[stage];
            const unsigned char* bs_p = smem.b[stage];
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(smem.sca[stage] + sa_row * 4);
            uint32_t sfb[kNG];
#pragma unroll
            for (int ng = 0; ng < kNG; ++ng) {
                const int sb_row = wn_base + ng * 32 + mc * 8 + mg;
                sfb[ng] = *reinterpret_cast<const uint32_t*>(smem.scb[stage] + sb_row * 4);
            }

            // kk = 0 (Bid = 0)
            {
                unsigned a0[4], a1[4];
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32(as_p + swz64(wm * 32 + (lane & 15), lane >> 4)));
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32(as_p + swz64(wm * 32 + 16 + (lane & 15), lane >> 4)));
                static_for<kNT>([&](auto nt_c) {
                    constexpr int nt = nt_c.value;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_u32(bs_p + swz64(wn_base + nt * 8 + (lane & 7), (lane >> 3) & 1)));
                    mma_mxfp4_2x<0, 0, nt & 3>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                               a0[0], a0[1], a0[2], a0[3], b0, b1, sfa, sfb[nt >> 2]);
                    mma_mxfp4_2x<0, 1, nt & 3>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                               a1[0], a1[1], a1[2], a1[3], b0, b1, sfa, sfb[nt >> 2]);
                });
            }
            // kk = 1 (Bid = 2)
            {
                unsigned a0[4], a1[4];
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], smem_u32(as_p + swz64(wm * 32 + (lane & 15), 2 + (lane >> 4))));
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], smem_u32(as_p + swz64(wm * 32 + 16 + (lane & 15), 2 + (lane >> 4))));
                static_for<kNT>([&](auto nt_c) {
                    constexpr int nt = nt_c.value;
                    unsigned b0, b1;
                    ldmatrix_x2(b0, b1, smem_u32(bs_p + swz64(wn_base + nt * 8 + (lane & 7), 2 + ((lane >> 3) & 1))));
                    mma_mxfp4_2x<2, 0, nt & 3>(acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3],
                                               a0[0], a0[1], a0[2], a0[3], b0, b1, sfa, sfb[nt >> 2]);
                    mma_mxfp4_2x<2, 1, nt & 3>(acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3],
                                               a1[0], a1[1], a1[2], a1[3], b0, b1, sfa, sfb[nt >> 2]);
                });
            }
        }

        __syncthreads();
        if (ks + 2 < ks_total) {
            stage_tile(stage, ks + 2);
        }
    }

    if (!warp_active) return;

    // Coalesced float2 atomic (red.relaxed.gpu.global.add.v2.f32) or exact 2^26 fixed-point det_acc.
    const bool is_odd_mg = (mg & 1) != 0;
    const uint32_t m_base = m0 + static_cast<uint32_t>(wm * 32 + (mg & ~1));

    static_for<kNT>([&](auto nt_c) {
        constexpr int nt = nt_c.value;
        const int t0 = wn_base + nt * 8 + mc * 2;
        const int t1 = t0 + 1;
        const float w0 = (t0 < tc) ? smem.pw[t0] : 0.0f;
        const float w1 = (t1 < tc) ? smem.pw[t1] : 0.0f;
        const int my_t = is_odd_mg ? t1 : t0;
        const bool my_valid = (my_t < tc);
        const size_t tok_off = my_valid ? (static_cast<size_t>(smem.tok[my_t]) * latent_dim) : 0u;

#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const float a0 = acc[mt][nt][rh * 2 + 0] * w0;
                const float a1 = acc[mt][nt][rh * 2 + 1] * w1;
                const float send = is_odd_mg ? a0 : a1;
                const float recv = __shfl_xor_sync(0xffffffffu, send, 4, 32);
                const float v_even = is_odd_mg ? recv : a0;
                const float v_odd = is_odd_mg ? a1 : recv;
                if (my_valid) {
                    const size_t idx = tok_off + m_base + static_cast<uint32_t>(mt * 16 + rh * 8);
                    if (det_acc == nullptr) {
                        asm volatile("red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
                                     :
                                     : "l"(out + idx), "f"(v_even), "f"(v_odd)
                                     : "memory");
                    } else {
                        mxfp4_w4a4_out_add_f32(out, det_acc, idx + 0u, v_even);
                        mxfp4_w4a4_out_add_f32(out, det_acc, idx + 1u, v_odd);
                    }
                }
            }
        }
    });
#else
    (void)unique_slots; (void)pair_tok; (void)pair_w; (void)tiles; (void)tiles_n;
    (void)inter_fp4; (void)inter_sc; (void)out;
    (void)latent_dim; (void)expert_hidden_dim; (void)w2_data_off; (void)w2_scale_off; (void)det_acc;
    __trap();
#endif
}

// =============================================================================
// 3. Fused Single-Read RHT-128 + Four-over-Six NVFP4 Activation Quantizer
// =============================================================================

__device__ __forceinline__ void quantize_nvfp4_group16_4lanes(float4 v,
                                                              float inv_rscale,
                                                              uint8_t* row_data,
                                                              uint8_t* row_gs,
                                                              uint32_t col_base,
                                                              uint32_t lane,
                                                              bool active = true) {
    const float x0 = v.x * inv_rscale;
    const float x1 = v.y * inv_rscale;
    const float x2 = v.z * inv_rscale;
    const float x3 = v.w * inv_rscale;

    float gamax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    gamax = fmaxf(gamax, __shfl_xor_sync(0xffffffffu, gamax, 1, 32));
    gamax = fmaxf(gamax, __shfl_xor_sync(0xffffffffu, gamax, 2, 32));

    // Fully convergent across all 32 lanes (all 8 group-16s in the warp execute every shuffle together).
    const bool nz = (gamax > 0.0f);
    const __nv_fp8_e4m3 s6_q(nz ? fminf(gamax * (1.0f / 6.0f), kFp8E4M3Max) : 0.0f);
    const __nv_fp8_e4m3 s4_q(nz ? fminf(gamax * 0.25f, kFp8E4M3Max) : 0.0f);
    const float s6 = static_cast<float>(s6_q);
    const float s4 = static_cast<float>(s4_q);
    const float inv6 = (s6 > 0.0f) ? (1.0f / s6) : 0.0f;
    const float inv4 = (s4 > 0.0f) ? (1.0f / s4) : 0.0f;

    float q60, q61, q62, q63;
    const uint8_t c60 = f32_to_e2m1_signed(x0 * inv6, q60);
    const uint8_t c61 = f32_to_e2m1_signed(x1 * inv6, q61);
    const uint8_t c62 = f32_to_e2m1_signed(x2 * inv6, q62);
    const uint8_t c63 = f32_to_e2m1_signed(x3 * inv6, q63);
    const float e60 = q60 * s6 - x0, e61 = q61 * s6 - x1, e62 = q62 * s6 - x2, e63 = q63 * s6 - x3;
    float mse6 = e60 * e60 + e61 * e61 + e62 * e62 + e63 * e63;
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 1, 32);
    mse6 += __shfl_xor_sync(0xffffffffu, mse6, 2, 32);

    float q40, q41, q42, q43;
    const uint8_t c40 = f32_to_e2m1_signed(x0 * inv4, q40);
    const uint8_t c41 = f32_to_e2m1_signed(x1 * inv4, q41);
    const uint8_t c42 = f32_to_e2m1_signed(x2 * inv4, q42);
    const uint8_t c43 = f32_to_e2m1_signed(x3 * inv4, q43);
    const float e40 = q40 * s4 - x0, e41 = q41 * s4 - x1, e42 = q42 * s4 - x2, e43 = q43 * s4 - x3;
    float mse4 = e40 * e40 + e41 * e41 + e42 * e42 + e43 * e43;
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 1, 32);
    mse4 += __shfl_xor_sync(0xffffffffu, mse4, 2, 32);

    const bool use4 = nz && (mse4 < mse6);
    const uint8_t gs_byte = nz ? (use4 ? s4_q.__x : s6_q.__x) : 0u;
    const uint32_t n0 = nz ? static_cast<uint32_t>(use4 ? c40 : c60) : 0u;
    const uint32_t n1 = nz ? static_cast<uint32_t>(use4 ? c41 : c61) : 0u;
    const uint32_t n2 = nz ? static_cast<uint32_t>(use4 ? c42 : c62) : 0u;
    const uint32_t n3 = nz ? static_cast<uint32_t>(use4 ? c43 : c63) : 0u;

    if (active) {
        const uint16_t packed2 = static_cast<uint16_t>((n0 | (n1 << 4)) | ((n2 | (n3 << 4)) << 8));
        *reinterpret_cast<uint16_t*>(row_data + ((col_base + (lane << 2)) >> 1)) = packed2;
        if ((lane & 3u) == 0u) {
            row_gs[(col_base + (lane << 2)) >> 4] = gs_byte;
        }
    }
}

// Single-read register-resident fast path for cols <= 4096 (covers all S2/S3 dim=3072 & shared_w2=4096).
template <bool ApplyRht128>
__global__ void __launch_bounds__(256)
quantize_f32_to_nvfp4_fast_kernel(const float* __restrict__ src,
                                  uint8_t* __restrict__ dst_data,
                                  uint8_t* __restrict__ dst_gs,
                                  float* __restrict__ dst_rs,
                                  uint32_t batch,
                                  uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float4* row_in4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * cols);
    uint8_t* row_data = dst_data + static_cast<size_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gs + static_cast<size_t>(row) * (cols >> 4);

    float4 reg[4];
    float amax = 0.0f;
#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t col_base = (c * 8u + warp) * 128u;
        if (col_base < cols) {
            float4 v = row_in4[(col_base >> 2) + lane];
            if constexpr (ApplyRht128) {
                v = rht128_warp_f4(v, col_base, lane);
            }
            reg[c] = v;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }

    __shared__ float wmax[8];
    amax = warp_max_abs_f32(amax);
    if (lane == 0u) wmax[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? wmax[lane] : 0.0f;
        v = warp_max_abs_f32(v);
        if (lane == 0u) wmax[0] = v;
    }
    __syncthreads();

    const float rmax = wmax[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (tid == 0u) dst_rs[row] = rscale;

#pragma unroll
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t col_base = (c * 8u + warp) * 128u;
        if (col_base < cols) {
            quantize_nvfp4_group16_4lanes(reg[c], inv_rscale, row_data, row_gs, col_base, lane);
        }
    }
}

// Streaming 2-pass fallback for cols > 4096 (any multiple of 128 when ApplyRht128, or multiple of 16 otherwise).
template <bool ApplyRht128>
__global__ void __launch_bounds__(256)
quantize_f32_to_nvfp4_stream_kernel(const float* __restrict__ src,
                                    uint8_t* __restrict__ dst_data,
                                    uint8_t* __restrict__ dst_gs,
                                    float* __restrict__ dst_rs,
                                    uint32_t batch,
                                    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    if (row >= batch) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float4* row_in4 = reinterpret_cast<const float4*>(src + static_cast<size_t>(row) * cols);
    uint8_t* row_data = dst_data + static_cast<size_t>(row) * (cols >> 1);
    uint8_t* row_gs = dst_gs + static_cast<size_t>(row) * (cols >> 4);

    float amax = 0.0f;
    if constexpr (ApplyRht128) {
        for (uint32_t col_base = warp * 128u; col_base < cols; col_base += 1024u) {
            const float4 v = rht128_warp_f4(row_in4[(col_base >> 2) + lane], col_base, lane);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        const uint32_t n4 = cols >> 2;
        for (uint32_t i = tid; i < n4; i += 256u) {
            const float4 v = row_in4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    }

    __shared__ float wmax[8];
    amax = warp_max_abs_f32(amax);
    if (lane == 0u) wmax[warp] = amax;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < 8u) ? wmax[lane] : 0.0f;
        v = warp_max_abs_f32(v);
        if (lane == 0u) wmax[0] = v;
    }
    __syncthreads();

    const float rmax = wmax[0];
    const float rscale = (rmax > 0.0f) ? fmaxf(rmax / (6.0f * 240.0f), 1e-30f) : 1.0f;
    const float inv_rscale = (rmax > 0.0f) ? (1.0f / rscale) : 0.0f;
    if (tid == 0u) dst_rs[row] = rscale;

    if constexpr (ApplyRht128) {
        for (uint32_t col_base = warp * 128u; col_base < cols; col_base += 1024u) {
            const float4 v = rht128_warp_f4(row_in4[(col_base >> 2) + lane], col_base, lane);
            quantize_nvfp4_group16_4lanes(v, inv_rscale, row_data, row_gs, col_base, lane);
        }
    } else {
        const uint32_t full128 = cols & ~127u;
        for (uint32_t col_base = warp * 128u; col_base < full128; col_base += 1024u) {
            const float4 v = row_in4[(col_base >> 2) + lane];
            quantize_nvfp4_group16_4lanes(v, inv_rscale, row_data, row_gs, col_base, lane);
        }
        // Tail groups (when cols % 128 != 0, cols % 16 == 0): handled by warp 0, all 32 lanes stay
        // convergent across __shfl_xor_sync while only active lanes commit stores.
        if (warp == 0u && full128 < cols) {
            const uint32_t tail_groups = (cols - full128) >> 4;
            const bool active = (lane >> 2) < tail_groups;
            const float4 v = active ? row_in4[(full128 >> 2) + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            quantize_nvfp4_group16_4lanes(v, inv_rscale, row_data, row_gs, full128, lane, active);
        }
    }
}

// =============================================================================
// 4. Full-Rate sm_120a scale_vec::4X NVFP4 Dense Prefill GEMM (+ TMA & cp.async)
// =============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

__device__ __forceinline__ void dense_nvfp4_compute_stage(const unsigned char* as_p,
                                                          const unsigned char* bs_p,
                                                          const unsigned char* scas,
                                                          const unsigned char* scbs,
                                                          int wm,
                                                          int wn,
                                                          int lane,
                                                          int mg,
                                                          int mc,
                                                          float (&acc)[4][4][4]) {
    const int sa_row0 = wm * 64 + (mc >> 1) * 16 + mg + (mc & 1) * 8;
    const int sa_row1 = sa_row0 + 32;
    const int sb_row = wn * 32 + mc * 8 + mg;

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
        const uint32_t sfa0 = *reinterpret_cast<const uint32_t*>(scas + sa_row0 * 8 + kk * 4);
        const uint32_t sfa1 = *reinterpret_cast<const uint32_t*>(scas + sa_row1 * 8 + kk * 4);
        const uint32_t sfb = *reinterpret_cast<const uint32_t*>(scbs + sb_row * 8 + kk * 4);

        unsigned b_reg[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int br = wn * 32 + nt * 8 + (lane & 7);
            const int bseg = kk * 2 + ((lane >> 3) & 1);
            ldmatrix_x2(b_reg[nt][0], b_reg[nt][1], smem_u32(bs_p + swz64(br, bseg)));
        }

        static_for<4>([&](auto mt_c) {
            constexpr int mt = mt_c.value;
            constexpr int kTidA = mt & 1;
            const uint32_t sfa = (mt < 2) ? sfa0 : sfa1;
            unsigned a0, a1, a2, a3;
            const int r = wm * 64 + mt * 16 + (lane & 15);
            const int seg = kk * 2 + (lane >> 4);
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(as_p + swz64(r, seg)));
            mma_nvfp4_4x<kTidA, 0>(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3],
                                   a0, a1, a2, a3, b_reg[0][0], b_reg[0][1], sfa, sfb);
            mma_nvfp4_4x<kTidA, 1>(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3],
                                   a0, a1, a2, a3, b_reg[1][0], b_reg[1][1], sfa, sfb);
            mma_nvfp4_4x<kTidA, 2>(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3],
                                   a0, a1, a2, a3, b_reg[2][0], b_reg[2][1], sfa, sfb);
            mma_nvfp4_4x<kTidA, 3>(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3],
                                   a0, a1, a2, a3, b_reg[3][0], b_reg[3][1], sfa, sfb);
        });
    }
}

__device__ __forceinline__ void dense_nvfp4_epilogue(const float (&acc)[4][4][4],
                                                     const float* __restrict__ x_rscales,
                                                     const float* __restrict__ w_rscales,
                                                     float* __restrict__ y_out,
                                                     uint32_t batch,
                                                     uint32_t rows,
                                                     uint32_t bm0,
                                                     uint32_t bn0,
                                                     int wm,
                                                     int wn,
                                                     int mg,
                                                     int mc) {
    float2 w_sc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const uint32_t col = bn0 + static_cast<uint32_t>(wn * 32 + nt * 8 + mc * 2);
        w_sc[nt] = (col < rows) ? *reinterpret_cast<const float2*>(w_rscales + col) : make_float2(0.0f, 0.0f);
    }

#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const uint32_t t0 = bm0 + static_cast<uint32_t>(wm * 64 + mt * 16 + mg);
        const uint32_t t1 = t0 + 8u;
        const float x0 = (t0 < batch) ? __ldg(x_rscales + t0) : 0.0f;
        const float x1 = (t1 < batch) ? __ldg(x_rscales + t1) : 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t col = bn0 + static_cast<uint32_t>(wn * 32 + nt * 8 + mc * 2);
            if (col < rows) {
                if (t0 < batch) {
                    *reinterpret_cast<float2*>(y_out + static_cast<size_t>(t0) * rows + col) =
                        make_float2(acc[mt][nt][0] * x0 * w_sc[nt].x, acc[mt][nt][1] * x0 * w_sc[nt].y);
                }
                if (t1 < batch) {
                    *reinterpret_cast<float2*>(y_out + static_cast<size_t>(t1) * rows + col) =
                        make_float2(acc[mt][nt][2] * x1 * w_sc[nt].x, acc[mt][nt][3] * x1 * w_sc[nt].y);
                }
            }
        }
    }
}

#endif  // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200

#if EXTENSA_MXFP4_HAVE_TMA

// Primary dense NVFP4 prefill GEMM: TMA UTMALDG.2D (CU_TENSOR_MAP_SWIZZLE_64B) + scale_vec::4X.
__global__ void __launch_bounds__(256, 2)
gemm_nvfp4_tma_kernel(const __grid_constant__ CUtensorMap tma_x,
                      const __grid_constant__ CUtensorMap tma_w,
                      const uint8_t* __restrict__ x_gs,
                      const uint8_t* __restrict__ w_gs,
                      const float* __restrict__ x_rs,
                      const float* __restrict__ w_rs,
                      float* __restrict__ y_out,
                      uint32_t batch,
                      uint32_t rows,
                      uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t n_tiles = (batch + 127u) >> 7;
    const uint32_t m_tiles = (rows + 127u) >> 7;
    constexpr uint32_t kGroup = 8u;
    const uint32_t tiles_per_grp = kGroup * m_tiles;
    const uint32_t grp = blockIdx.x / tiles_per_grp;
    const uint32_t first_n = grp * kGroup;
    const uint32_t grp_n = min(kGroup, n_tiles - first_n);
    const uint32_t in_grp = blockIdx.x - grp * tiles_per_grp;
    const uint32_t bm0 = (first_n + (in_grp % grp_n)) << 7;
    const uint32_t bn0 = (in_grp / grp_n) << 7;
    if (bm0 >= batch || bn0 >= rows) return;

    struct alignas(128) DenseTmaSmem {
        unsigned char a[2][128 * 64];
        unsigned char b[2][128 * 64];
        unsigned char sca[2][128 * 8];
        unsigned char scb[2][128 * 8];
        uint64_t mbar[2];
    };
    __shared__ DenseTmaSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;  // 0..1 -> 64 tokens/warp
    const int wn = warp & 3;   // 0..3 -> 32 weight rows/warp

    if (tid == 0) {
        mbar_init(&smem.mbar[0], 1u);
        mbar_init(&smem.mbar[1], 1u);
        fence_proxy_async_shared_cta();
    }
    __syncthreads();

    const uint32_t scale_row = opaque_u32(cols >> 4);
    const int ks_total = static_cast<int>(cols >> 7);
    const bool load_x_sc = (tid < 128);
    const uint32_t sc_r = load_x_sc ? (bm0 + static_cast<uint32_t>(tid)) : (bn0 + static_cast<uint32_t>(tid - 128));
    const uint32_t sc_lim = load_x_sc ? batch : rows;
    const int sc_bytes = (sc_r < sc_lim) ? 8 : 0;
    const uint8_t* sc_gbase =
        (load_x_sc ? x_gs : w_gs) + static_cast<size_t>((sc_r < sc_lim) ? sc_r : 0u) * scale_row;
    unsigned char* sc_sbase0 = load_x_sc ? (smem.sca[0] + tid * 8) : (smem.scb[0] + (tid - 128) * 8);
    unsigned char* sc_sbase1 = load_x_sc ? (smem.sca[1] + tid * 8) : (smem.scb[1] + (tid - 128) * 8);

    auto issue_stage = [&](int stage, int ks) {
        if (tid == 0) {
            mbar_arrive_expect_tx(&smem.mbar[stage], 16384u);
            tma_load_2d(smem.a[stage], &tma_x, ks * 64, static_cast<int>(bm0), &smem.mbar[stage]);
            tma_load_2d(smem.b[stage], &tma_w, ks * 64, static_cast<int>(bn0), &smem.mbar[stage]);
        }
        cp_async8(stage ? sc_sbase1 : sc_sbase0, sc_gbase + static_cast<size_t>(ks) * 8u, sc_bytes);
        cp_commit();
    };

    issue_stage(0, 0);
    if (ks_total > 1) issue_stage(1, 1);

    float acc[4][4][4] = {};

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        const uint32_t phase = static_cast<uint32_t>(ks >> 1) & 1u;
        mbar_wait_parity(&smem.mbar[stage], phase);
        if (ks + 1 < ks_total) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        dense_nvfp4_compute_stage(smem.a[stage], smem.b[stage], smem.sca[stage], smem.scb[stage],
                                  wm, wn, lane, mg, mc, acc);

        __syncthreads();
        if (ks + 2 < ks_total) {
            issue_stage(stage, ks + 2);
        }
    }

    dense_nvfp4_epilogue(acc, x_rs, w_rs, y_out, batch, rows, bm0, bn0, wm, wn, mg, mc);
#else
    (void)tma_x; (void)tma_w; (void)x_gs; (void)w_gs; (void)x_rs; (void)w_rs;
    (void)y_out; (void)batch; (void)rows; (void)cols;
    __trap();
#endif
}

inline PFN_cuTensorMapEncodeTiled_v12000 resolve_tma_encode_fn() {
    static const PFN_cuTensorMapEncodeTiled_v12000 fn = []() -> PFN_cuTensorMapEncodeTiled_v12000 {
        void* raw = nullptr;
#if CUDART_VERSION >= 12050
        cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &raw, 12000, cudaEnableDefault, &qres) ==
                cudaSuccess &&
            qres == cudaDriverEntryPointSuccess) {
            return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(raw);
        }
#else
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &raw, cudaEnableDefault) == cudaSuccess) {
            return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(raw);
        }
#endif
        (void)cudaGetLastError();
        return nullptr;
    }();
    return fn;
}

inline bool encode_nvfp4_tma_2d(PFN_cuTensorMapEncodeTiled_v12000 fn,
                                const uint8_t* base_ptr,
                                uint32_t num_rows,
                                uint32_t row_bytes,
                                CUtensorMap& out) {
    if (!fn || !base_ptr || num_rows == 0u || row_bytes < 64u) return false;
    if ((reinterpret_cast<uintptr_t>(base_ptr) & 15u) != 0u || (row_bytes & 15u) != 0u) return false;
    const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(row_bytes), static_cast<cuuint64_t>(num_rows)};
    const cuuint64_t gstride[1] = {static_cast<cuuint64_t>(row_bytes)};
    const cuuint32_t bdim[2] = {64u, 128u};
    const cuuint32_t estride[2] = {1u, 1u};
    return fn(&out,
              CU_TENSOR_MAP_DATA_TYPE_UINT8,
              2u,
              const_cast<uint8_t*>(base_ptr),
              gdim,
              gstride,
              bdim,
              estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE,
              CU_TENSOR_MAP_SWIZZLE_64B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

#endif  // EXTENSA_MXFP4_HAVE_TMA

// Identical-math cp.async.cg 16B fallback when TMA is unavailable or forced in tests (requires 16B alignment).
__global__ void __launch_bounds__(256, 2)
gemm_nvfp4_cpasync_kernel(const uint8_t* __restrict__ x_data,
                          const uint8_t* __restrict__ x_gs,
                          const uint8_t* __restrict__ w_data,
                          const uint8_t* __restrict__ w_gs,
                          const float* __restrict__ x_rs,
                          const float* __restrict__ w_rs,
                          float* __restrict__ y_out,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    const uint32_t n_tiles = (batch + 127u) >> 7;
    const uint32_t m_tiles = (rows + 127u) >> 7;
    constexpr uint32_t kGroup = 8u;
    const uint32_t tiles_per_grp = kGroup * m_tiles;
    const uint32_t grp = blockIdx.x / tiles_per_grp;
    const uint32_t first_n = grp * kGroup;
    const uint32_t grp_n = min(kGroup, n_tiles - first_n);
    const uint32_t in_grp = blockIdx.x - grp * tiles_per_grp;
    const uint32_t bm0 = (first_n + (in_grp % grp_n)) << 7;
    const uint32_t bn0 = (in_grp / grp_n) << 7;
    if (bm0 >= batch || bn0 >= rows) return;

    struct alignas(128) DenseCpSmem {
        unsigned char a[2][128 * 64];
        unsigned char b[2][128 * 64];
        unsigned char sca[2][128 * 8];
        unsigned char scb[2][128 * 8];
    };
    __shared__ DenseCpSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mg = lane >> 2;
    const int mc = lane & 3;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    const uint32_t code_row = opaque_u32(cols >> 1);
    const uint32_t scale_row = opaque_u32(cols >> 4);
    const int ks_total = static_cast<int>(cols >> 7);

    const int ar = tid >> 2;
    const int ac = tid & 3;
    const uint32_t xr0 = bm0 + static_cast<uint32_t>(ar);
    const uint32_t xr1 = bm0 + static_cast<uint32_t>(ar + 64);
    const uint32_t wr0 = bn0 + static_cast<uint32_t>(ar);
    const uint32_t wr1 = bn0 + static_cast<uint32_t>(ar + 64);
    const int xb0 = (xr0 < batch) ? 16 : 0;
    const int xb1 = (xr1 < batch) ? 16 : 0;
    const int wb0 = (wr0 < rows) ? 16 : 0;
    const int wb1 = (wr1 < rows) ? 16 : 0;
    const uint32_t x_sc_r = bm0 + static_cast<uint32_t>(tid);
    const int x_sc_bytes = (tid < 128 && x_sc_r < batch) ? 8 : 0;
    const uint32_t w_sc_r = bn0 + static_cast<uint32_t>(tid - 128);
    const int w_sc_bytes = (tid >= 128 && w_sc_r < rows) ? 8 : 0;
    const uint64_t pol_first = l2::policy<l2::Evict::first>();
    const uint64_t pol_none = 0ull;

    auto issue_stage = [&](int stage, int ks) {
        const size_t koff = static_cast<size_t>(ks) * 64u + static_cast<size_t>(ac) * 16u;
        l2::cp_async16_z<l2::Evict::none>(
            smem.a[stage] + swz64(ar, ac),
            x_data + static_cast<size_t>((xr0 < batch) ? xr0 : 0u) * code_row + koff, xb0, pol_none);
        l2::cp_async16_z<l2::Evict::none>(
            smem.a[stage] + swz64(ar + 64, ac),
            x_data + static_cast<size_t>((xr1 < batch) ? xr1 : 0u) * code_row + koff, xb1, pol_none);
        l2::cp_async16_z<l2::Evict::first>(
            smem.b[stage] + swz64(ar, ac),
            w_data + static_cast<size_t>((wr0 < rows) ? wr0 : 0u) * code_row + koff, wb0, pol_first);
        l2::cp_async16_z<l2::Evict::first>(
            smem.b[stage] + swz64(ar + 64, ac),
            w_data + static_cast<size_t>((wr1 < rows) ? wr1 : 0u) * code_row + koff, wb1, pol_first);
        if (tid < 128) {
            const uint32_t sr = (x_sc_r < batch) ? x_sc_r : 0u;
            cp_async8(smem.sca[stage] + tid * 8,
                      x_gs + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 8u, x_sc_bytes);
        } else {
            const uint32_t sr = (w_sc_r < rows) ? w_sc_r : 0u;
            cp_async8(smem.scb[stage] + (tid - 128) * 8,
                      w_gs + static_cast<size_t>(sr) * scale_row + static_cast<size_t>(ks) * 8u, w_sc_bytes);
        }
        cp_commit();
    };

    issue_stage(0, 0);
    if (ks_total > 1) issue_stage(1, 1);

    float acc[4][4][4] = {};

#pragma unroll 1
    for (int ks = 0; ks < ks_total; ++ks) {
        const int stage = ks & 1;
        if (ks + 1 < ks_total) cp_wait<1>();
        else cp_wait<0>();
        __syncthreads();

        dense_nvfp4_compute_stage(smem.a[stage], smem.b[stage], smem.sca[stage], smem.scb[stage],
                                  wm, wn, lane, mg, mc, acc);

        __syncthreads();
        if (ks + 2 < ks_total) {
            issue_stage(stage, ks + 2);
        }
    }

    dense_nvfp4_epilogue(acc, x_rs, w_rs, y_out, batch, rows, bm0, bn0, wm, wn, mg, mc);
#else
    (void)x_data; (void)x_gs; (void)w_data; (void)w_gs; (void)x_rs; (void)w_rs;
    (void)y_out; (void)batch; (void)rows; (void)cols;
    __trap();
#endif
}

}  // namespace

// =============================================================================
// Public Host API
// =============================================================================

M5PrefillFp4Mode m5_prefill_fp4_mode() {
    const char* env = std::getenv("EXTENSA_M5_PREFILL_FP4");
    if (!env || !*env) return M5PrefillFp4Mode::Auto;
    std::string v(env);
    std::transform(v.begin(), v.end(), v.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (v == "0" || v == "off" || v == "false") return M5PrefillFp4Mode::Off;
    if (v == "1" || v == "on" || v == "true" || v == "all") return M5PrefillFp4Mode::All;
    if (v == "moe") return M5PrefillFp4Mode::MoeOnly;
    if (v == "dense") return M5PrefillFp4Mode::DenseOnly;
    return M5PrefillFp4Mode::Auto;
}

bool mxfp4_prefill_w4a4_supported() {
    if (query_device_cc() < 120) return false;
    static const bool ok = []() -> bool {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, mxfp4_w4a4_w1_relu2_kernel<128>) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return attr.ptxVersion >= 120 && attr.binaryVersion >= 120;
    }();
    return ok;
}

bool nvfp4_prefill_w4a4_supported() {
    if (query_device_cc() < 120) return false;
    static const bool ok = []() -> bool {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, gemm_nvfp4_cpasync_kernel) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return attr.ptxVersion >= 120 && attr.binaryVersion >= 120;
    }();
    return ok;
}

bool m5_prefill_fp4_moe_enabled() {
    const auto mode = m5_prefill_fp4_mode();
    if (mode == M5PrefillFp4Mode::Off || mode == M5PrefillFp4Mode::DenseOnly) return false;
    return mxfp4_prefill_w4a4_supported();
}

bool m5_prefill_fp4_dense_enabled() {
    const auto mode = m5_prefill_fp4_mode();
    if (mode == M5PrefillFp4Mode::Off || mode == M5PrefillFp4Mode::MoeOnly) return false;
    return nvfp4_prefill_w4a4_supported();
}

uint64_t mxfp4_prefill_w4a4_scratch_bytes(uint32_t batch,
                                          uint32_t total_pairs,
                                          uint32_t num_unique,
                                          uint32_t latent_dim,
                                          uint32_t expert_hidden_dim) {
    const uint64_t x_fp4 = align256(static_cast<uint64_t>(batch) * (latent_dim >> 1));
    const uint64_t x_sc = align256(static_cast<uint64_t>(batch) * (latent_dim >> 5));
    const uint64_t inter_fp4 = align256(static_cast<uint64_t>(total_pairs) * (expert_hidden_dim >> 1));
    const uint64_t inter_sc = align256(static_cast<uint64_t>(total_pairs) * (expert_hidden_dim >> 5));
    const uint64_t max_tiles = static_cast<uint64_t>(total_pairs >> 6) + static_cast<uint64_t>(num_unique) + 1ull;
    const uint64_t tile_tbl = align256(max_tiles * sizeof(Mxfp4TileDesc));
    const uint64_t tile_cnt = 256ull;
    return x_fp4 + x_sc + inter_fp4 + inter_sc + tile_tbl + tile_cnt;
}

bool mxfp4_quantize_act_f32_to_mxfp4(const float* src_f32_dev,
                                     uint8_t* dst_fp4_dev,
                                     uint8_t* dst_ue8m0_dev,
                                     uint32_t n_rows,
                                     uint32_t cols,
                                     void* stream,
                                     std::string& err) {
    if (n_rows == 0u || cols == 0u) return true;
    if ((cols & 31u) != 0u) {
        err = "mxfp4_quantize_act_f32_to_mxfp4: cols must be a multiple of 32";
        return false;
    }
    const uint64_t total_blocks = static_cast<uint64_t>(n_rows) * (cols >> 5);
    const uint32_t grid = static_cast<uint32_t>((total_blocks + 7ull) >> 3);
    quantize_f32_to_mxfp4_kernel<<<grid, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        src_f32_dev, dst_fp4_dev, dst_ue8m0_dev, total_blocks);
    return check_cuda_err("quantize_f32_to_mxfp4_kernel", err);
}

bool mxfp4_experts_batch_grouped_w4a4(const uint8_t* const* unique_slots_dev,
                                      const uint32_t* unique_off_dev,
                                      const uint32_t* unique_cnt_dev,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok_dev,
                                      const float* pair_w_dev,
                                      const float* x_dev,
                                      void* scratch_dev,
                                      float* out_dev,
                                      uint32_t batch,
                                      uint32_t total_pairs,
                                      const MxFp4ExpertLayout& layout,
                                      float clamp_scale,
                                      void* stream,
                                      std::string& err,
                                      bool zero_out,
                                      const uint32_t* num_unique_dev,
                                      bool x_mxfp4_ready,
                                      uint64_t* det_acc_dev) {
    auto cs = static_cast<cudaStream_t>(stream);
    if (zero_out && batch > 0u && layout.latent_dim > 0u) {
        const cudaError_t zst = cudaMemsetAsync(
            out_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(float), cs);
        if (zst != cudaSuccess) {
            err = std::string("mxfp4_experts_batch_grouped_w4a4: cudaMemsetAsync(out) failed: ") +
                  cudaGetErrorString(zst);
            return false;
        }
        if (det_acc_dev != nullptr) {
            const cudaError_t dst = cudaMemsetAsync(
                det_acc_dev, 0, static_cast<size_t>(batch) * layout.latent_dim * sizeof(uint64_t), cs);
            if (dst != cudaSuccess) {
                err = std::string("mxfp4_experts_batch_grouped_w4a4: cudaMemsetAsync(det_acc) failed: ") +
                      cudaGetErrorString(dst);
                return false;
            }
        }
    }
    if (batch == 0u || total_pairs == 0u || num_unique == 0u) return true;
    if (!mxfp4_prefill_w4a4_supported()) {
        err = "mxfp4_experts_batch_grouped_w4a4: requires sm_120a GPU and binary";
        return false;
    }
    if ((layout.latent_dim & 127u) != 0u || (layout.expert_hidden_dim & 127u) != 0u) {
        err = "mxfp4_experts_batch_grouped_w4a4: latent_dim and expert_hidden_dim must be multiples of 128";
        return false;
    }
    if (!scratch_dev || !out_dev || (!x_mxfp4_ready && !x_dev)) {
        err = "mxfp4_experts_batch_grouped_w4a4: null buffer";
        return false;
    }

    auto* base = static_cast<uint8_t*>(scratch_dev);
    const uint64_t x_fp4_bytes = align256(static_cast<uint64_t>(batch) * (layout.latent_dim >> 1));
    const uint64_t x_sc_bytes = align256(static_cast<uint64_t>(batch) * (layout.latent_dim >> 5));
    const uint64_t inter_fp4_bytes = align256(static_cast<uint64_t>(total_pairs) * (layout.expert_hidden_dim >> 1));
    const uint64_t inter_sc_bytes = align256(static_cast<uint64_t>(total_pairs) * (layout.expert_hidden_dim >> 5));
    const uint32_t max_tiles = (total_pairs >> 6) + num_unique + 1u;
    const uint64_t tile_tbl_bytes = align256(static_cast<uint64_t>(max_tiles) * sizeof(Mxfp4TileDesc));

    uint8_t* x_fp4 = base;
    uint8_t* x_sc = x_fp4 + x_fp4_bytes;
    uint8_t* inter_fp4 = x_sc + x_sc_bytes;
    uint8_t* inter_sc = inter_fp4 + inter_fp4_bytes;
    auto* tiles_dev = reinterpret_cast<Mxfp4TileDesc*>(inter_sc + inter_sc_bytes);
    auto* tiles_n_dev = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(tiles_dev) + tile_tbl_bytes);

    if (!x_mxfp4_ready) {
        if (!mxfp4_quantize_act_f32_to_mxfp4(x_dev, x_fp4, x_sc, batch, layout.latent_dim, stream, err)) {
            return false;
        }
    }

    const float inv_clamp = 1.0f / clamp_scale;
    const uint32_t avg_cnt = (total_pairs + num_unique - 1u) / num_unique;
    const bool use_tm128 = (avg_cnt >= 48u);

    if (use_tm128) {
        const uint32_t max_tiles_128 = (total_pairs >> 7) + num_unique + 1u;
        build_mxfp4_tile_table_kernel<128u><<<1u, 256u, 0, cs>>>(
            unique_off_dev, unique_cnt_dev, num_unique, num_unique_dev, tiles_dev, tiles_n_dev, max_tiles_128);
        if (!check_cuda_err("build_mxfp4_tile_table_kernel<128>", err)) return false;

        const dim3 grid_w1(layout.expert_hidden_dim >> 7, max_tiles_128);
        mxfp4_w4a4_w1_relu2_kernel<128><<<grid_w1, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
            x_fp4, x_sc, inter_fp4, inter_sc,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w1_data_off, layout.w1_scale_off,
            clamp_scale, inv_clamp);
        if (!check_cuda_err("mxfp4_w4a4_w1_relu2_kernel<128>", err)) return false;

        const dim3 grid_w2(layout.latent_dim >> 7, max_tiles_128);
        mxfp4_w4a4_w2_accum_kernel<128><<<grid_w2, 256u, 0, cs>>>(
            unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
            inter_fp4, inter_sc, out_dev,
            layout.latent_dim, layout.expert_hidden_dim,
            layout.w2_data_off, layout.w2_scale_off, det_acc_dev);
        return check_cuda_err("mxfp4_w4a4_w2_accum_kernel<128>", err);
    }

    build_mxfp4_tile_table_kernel<64u><<<1u, 256u, 0, cs>>>(
        unique_off_dev, unique_cnt_dev, num_unique, num_unique_dev, tiles_dev, tiles_n_dev, max_tiles);
    if (!check_cuda_err("build_mxfp4_tile_table_kernel<64>", err)) return false;

    const dim3 grid_w1(layout.expert_hidden_dim >> 7, max_tiles);
    mxfp4_w4a4_w1_relu2_kernel<64><<<grid_w1, 256u, 0, cs>>>(
        unique_slots_dev, pair_tok_dev, tiles_dev, tiles_n_dev,
        x_fp4, x_sc, inter_fp4, inter_sc,
        layout.latent_dim, layout.expert_hidden_dim,
        layout.w1_data_off, layout.w1_scale_off,
        clamp_scale, inv_clamp);
    if (!check_cuda_err("mxfp4_w4a4_w1_relu2_kernel<64>", err)) return false;

    const dim3 grid_w2(layout.latent_dim >> 7, max_tiles);
    mxfp4_w4a4_w2_accum_kernel<64><<<grid_w2, 256u, 0, cs>>>(
        unique_slots_dev, pair_tok_dev, pair_w_dev, tiles_dev, tiles_n_dev,
        inter_fp4, inter_sc, out_dev,
        layout.latent_dim, layout.expert_hidden_dim,
        layout.w2_data_off, layout.w2_scale_off, det_acc_dev);
    return check_cuda_err("mxfp4_w4a4_w2_accum_kernel<64>", err);
}

uint64_t nvfp4_prefill_act_scratch_bytes(uint32_t batch, uint32_t cols) {
    return align256(static_cast<uint64_t>(batch) * (cols >> 1)) +
           align256(static_cast<uint64_t>(batch) * (cols >> 4));
}

bool nvfp4_quantize_act_f32_prefill(const float* x_f32_dev,
                                    uint8_t* dst_data_dev,
                                    uint8_t* dst_gscales_dev,
                                    float* dst_rscales_dev,
                                    uint32_t batch,
                                    uint32_t cols,
                                    bool apply_rht128,
                                    void* stream,
                                    std::string& err) {
    if (batch == 0u || cols == 0u) return true;
    if (apply_rht128 && (cols & 127u) != 0u) {
        err = "nvfp4_quantize_act_f32_prefill: RHT-128 requires cols % 128 == 0";
        return false;
    }
    if ((cols & 15u) != 0u) {
        err = "nvfp4_quantize_act_f32_prefill: cols must be a multiple of 16";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (cols <= 4096u && (cols & 127u) == 0u) {
        if (apply_rht128) {
            quantize_f32_to_nvfp4_fast_kernel<true><<<batch, 256u, 0, cs>>>(
                x_f32_dev, dst_data_dev, dst_gscales_dev, dst_rscales_dev, batch, cols);
        } else {
            quantize_f32_to_nvfp4_fast_kernel<false><<<batch, 256u, 0, cs>>>(
                x_f32_dev, dst_data_dev, dst_gscales_dev, dst_rscales_dev, batch, cols);
        }
        return check_cuda_err("quantize_f32_to_nvfp4_fast_kernel", err);
    }
    if (apply_rht128) {
        quantize_f32_to_nvfp4_stream_kernel<true><<<batch, 256u, 0, cs>>>(
            x_f32_dev, dst_data_dev, dst_gscales_dev, dst_rscales_dev, batch, cols);
    } else {
        quantize_f32_to_nvfp4_stream_kernel<false><<<batch, 256u, 0, cs>>>(
            x_f32_dev, dst_data_dev, dst_gscales_dev, dst_rscales_dev, batch, cols);
    }
    return check_cuda_err("quantize_f32_to_nvfp4_stream_kernel", err);
}

bool nvfp4_prefill_dense_gemm_prequant(const Nvfp4Matrix& w,
                                       const uint8_t* x_data_dev,
                                       const uint8_t* x_gscales_dev,
                                       const float* x_rscales_dev,
                                       float* y_f32_dev,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err,
                                       bool force_cpasync) {
    if (batch == 0u || w.rows == 0u || w.cols == 0u) return true;
    if (w.colmajor) {
        err = "nvfp4_prefill_dense_gemm_prequant: colmajor Nvfp4Matrix is not supported";
        return false;
    }
    if (!w.data || !w.group_scales || !w.row_scales || !x_data_dev || !x_gscales_dev || !x_rscales_dev || !y_f32_dev) {
        err = "nvfp4_prefill_dense_gemm_prequant: null buffer";
        return false;
    }
    if ((w.cols & 127u) != 0u || (w.rows & 15u) != 0u) {
        err = "nvfp4_prefill_dense_gemm_prequant: requires cols % 128 == 0 and rows % 16 == 0";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_data_dev) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.data) & 15u) != 0u) {
        err = "nvfp4_prefill_dense_gemm_prequant: x_data_dev and w.data must be 16-byte aligned";
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(x_gscales_dev) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.group_scales) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(w.row_scales) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(y_f32_dev) & 7u) != 0u) {
        err = "nvfp4_prefill_dense_gemm_prequant: group_scales, row_scales, and output pointers must be 8-byte aligned";
        return false;
    }
    if (!nvfp4_prefill_w4a4_supported()) {
        err = "nvfp4_prefill_dense_gemm_prequant: requires sm_120a GPU and binary";
        return false;
    }

    auto cs = static_cast<cudaStream_t>(stream);
    const uint32_t n_tiles = (batch + 127u) >> 7;
    const uint32_t m_tiles = (w.rows + 127u) >> 7;
    const uint32_t total_blocks = n_tiles * m_tiles;

#if EXTENSA_MXFP4_HAVE_TMA
    if (!force_cpasync) {
        if (auto fn = resolve_tma_encode_fn()) {
            CUtensorMap tma_x{}, tma_w{};
            const uint32_t row_bytes = w.cols >> 1;
            if (encode_nvfp4_tma_2d(fn, x_data_dev, batch, row_bytes, tma_x) &&
                encode_nvfp4_tma_2d(fn, w.data, w.rows, row_bytes, tma_w)) {
                gemm_nvfp4_tma_kernel<<<total_blocks, 256u, 0, cs>>>(
                    tma_x, tma_w, x_gscales_dev, w.group_scales, x_rscales_dev, w.row_scales,
                    y_f32_dev, batch, w.rows, w.cols);
                return check_cuda_err("gemm_nvfp4_tma_kernel", err);
            }
        }
    }
#else
    (void)force_cpasync;
#endif

    gemm_nvfp4_cpasync_kernel<<<total_blocks, 256u, 0, cs>>>(
        x_data_dev, x_gscales_dev, w.data, w.group_scales, x_rscales_dev, w.row_scales,
        y_f32_dev, batch, w.rows, w.cols);
    return check_cuda_err("gemm_nvfp4_cpasync_kernel", err);
}

bool nvfp4_prefill_dense_gemm(const Nvfp4Matrix& w,
                              const float* x_f32_dev,
                              bool apply_rht128,
                              uint8_t* act_scratch_dev,
                              float* x_rscales_scratch_dev,
                              float* y_f32_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              bool force_cpasync) {
    if (batch == 0u || w.rows == 0u || w.cols == 0u) return true;
    if (!act_scratch_dev || !x_rscales_scratch_dev || !x_f32_dev) {
        err = "nvfp4_prefill_dense_gemm: null activation or scratch buffer";
        return false;
    }
    const uint64_t x_data_bytes = align256(static_cast<uint64_t>(batch) * (w.cols >> 1));
    uint8_t* x_data = act_scratch_dev;
    uint8_t* x_gs = act_scratch_dev + x_data_bytes;
    if (!nvfp4_quantize_act_f32_prefill(x_f32_dev, x_data, x_gs, x_rscales_scratch_dev,
                                        batch, w.cols, apply_rht128, stream, err)) {
        return false;
    }
    return nvfp4_prefill_dense_gemm_prequant(w, x_data, x_gs, x_rscales_scratch_dev,
                                             y_f32_dev, batch, stream, err, force_cpasync);
}

}  // namespace extensa::ops
