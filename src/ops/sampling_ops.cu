// Shared GPU sampling & logit kernels: argmax, batched multi-CTA argmax, batched top-K (<=64, fast top-20 path),
// and exact sequential-equivalent batched repetition penalty.

#include "extensa/ops/sampling_ops.hpp"
#include "gemv_common.cuh"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::ops {
namespace {

inline bool check_cuda(const char* name, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string(name) + " launch: " + cudaGetErrorString(e);
        return false;
    }
    return true;
}

__device__ __forceinline__ float4 ld_cs_f4(const float4* p) {
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

// Monotonic uint64 order key: higher float wins; on equal float, lower ID wins.
__device__ __forceinline__ uint64_t f32_id_order_key(float v, uint32_t id) {
    if (isnan(v)) v = -FLT_MAX;
    if (v == 0.0f) v = 0.0f;
    const uint32_t bits = __float_as_uint(v);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - id);
}

__device__ __forceinline__ float order_key_to_f32(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int32_t order_key_to_id(uint64_t key) {
    return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(key & 0xFFFFFFFFull));
}

// Single-block parallel argmax over vocab logits (256 threads).
__global__ void argmax_f32_kernel(const float* __restrict__ logits, uint32_t n, int32_t* __restrict__ out_idx) {
    const uint32_t tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint32_t i = tid; i < n; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int32_t>(i);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 32);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float fv = s_val[0];
        int32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *out_idx = fi;
    }
}

constexpr uint32_t kArgmaxTiles = 64u;

__global__ void argmax_batch_stage1_kernel(const float* __restrict__ logits,
                                           uint32_t vocab,
                                           uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t best_k = 0ull;
    for (uint32_t i = i0 + tid; i < i1; i += 256u) {
        const uint64_t k = f32_id_order_key(lr[i], i);
        if (k > best_k) best_k = k;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
        if (ok > best_k) best_k = ok;
    }
    __shared__ uint64_t s_k[8];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = best_k;
    __syncthreads();
    if (tid == 0u) {
        uint64_t fk = s_k[0];
        for (int w = 1; w < 8; ++w) {
            if (s_k[w] > fk) fk = s_k[w];
        }
        partials[static_cast<size_t>(row) * kArgmaxTiles + tile] = fk;
    }
}

__global__ void argmax_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                           int32_t* __restrict__ out_ids) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;  // 0..63
    uint64_t k = partials[static_cast<size_t>(row) * kArgmaxTiles + tid];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, k, off, 32);
        if (ok > k) k = ok;
    }
    __shared__ uint64_t s_k[2];
    if ((tid & 31u) == 0u) s_k[tid >> 5] = k;
    __syncthreads();
    if (tid == 0u) {
        const uint64_t fk = (s_k[1] > s_k[0]) ? s_k[1] : s_k[0];
        out_ids[row] = order_key_to_id(fk);
    }
}

// Warp-bitonic ballot-filtered top-64 extraction.
__device__ __forceinline__ uint64_t warp_bitonic_merge32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, off, 32);
        const bool upper = (lane & static_cast<uint32_t>(off)) != 0u;
        v = upper ? min(v, o) : max(v, o);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_bitonic_sort32_desc(uint64_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t size = 2u; size <= 32u; size <<= 1) {
        const bool dir_asc = (lane & size) != 0u;
        for (uint32_t stride = size >> 1; stride > 0u; stride >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, static_cast<int>(stride), 32);
            const bool upper = (lane & stride) != 0u;
            const bool take_max = (size == 32u) ? !upper : (dir_asc ? upper : !upper);
            v = take_max ? max(v, o) : min(v, o);
        }
    }
    return v;
}

__device__ __forceinline__ void warp_merge_top64_with_32(uint64_t& a, uint64_t& b, uint64_t c_sorted, uint32_t lane) {
    const uint64_t c_rev = __shfl_xor_sync(0xffffffffu, c_sorted, 31, 32);
    uint64_t b_new = warp_bitonic_merge32_desc(max(b, c_rev), lane);
    const uint64_t b_rev = __shfl_xor_sync(0xffffffffu, b_new, 31, 32);
    const uint64_t hi = max(a, b_rev);
    const uint64_t lo = min(a, b_rev);
    a = warp_bitonic_merge32_desc(hi, lane);
    b = warp_bitonic_merge32_desc(lo, lane);
}

__global__ void topk_batch_stage1_kernel(const float* __restrict__ logits,
                                         uint32_t vocab,
                                         uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t slice = (vocab + kArgmaxTiles - 1u) / kArgmaxTiles;
    const uint32_t i0 = tile * slice;
    const uint32_t i1 = min(vocab, i0 + slice);
    const float* lr = logits + static_cast<size_t>(row) * vocab;

    uint64_t top_a = 0ull;
    uint64_t top_b = 0ull;

    for (uint32_t base = i0 + wid * 32u; base < i1; base += 256u) {
        const uint32_t idx = base + lane;
        const uint64_t k = (idx < i1) ? f32_id_order_key(lr[idx], idx) : 0ull;
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, k > thr)) {
            const uint64_t c_sorted = warp_bitonic_sort32_desc(k, lane);
            warp_merge_top64_with_32(top_a, top_b, c_sorted, lane);
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        uint64_t* dst = partials + (static_cast<size_t>(row) * kArgmaxTiles + tile) * 64u;
        dst[lane] = top_a;
        dst[32u + lane] = top_b;
    }
}

__global__ void topk_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                                         uint32_t top_k,
                                         int32_t* __restrict__ out_ids,
                                         float* __restrict__ out_vals) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t* row_p = partials + static_cast<size_t>(row) * kArgmaxTiles * 64u;

    uint64_t top_a = row_p[wid * 64u + lane];
    uint64_t top_b = row_p[wid * 64u + 32u + lane];
    for (uint32_t t = wid + 8u; t < kArgmaxTiles; t += 8u) {
        const uint64_t ka = row_p[t * 64u + lane];
        const uint64_t kb = row_p[t * 64u + 32u + lane];
        const uint64_t thr = __shfl_sync(0xffffffffu, top_b, 31);
        if (__any_sync(0xffffffffu, ka > thr)) {
            warp_merge_top64_with_32(top_a, top_b, ka, lane);
            if (__any_sync(0xffffffffu, kb > __shfl_sync(0xffffffffu, top_b, 31))) {
                warp_merge_top64_with_32(top_a, top_b, kb, lane);
            }
        }
    }

    __shared__ uint64_t s_a[8][32];
    __shared__ uint64_t s_b[8][32];
    s_a[wid][lane] = top_a;
    s_b[wid][lane] = top_b;
    __syncthreads();

    if (wid == 0u) {
        for (uint32_t w = 1u; w < 8u; ++w) {
            warp_merge_top64_with_32(top_a, top_b, s_a[w][lane], lane);
            warp_merge_top64_with_32(top_a, top_b, s_b[w][lane], lane);
        }
        int32_t* id_dst = out_ids + static_cast<size_t>(row) * top_k;
        float* val_dst = out_vals + static_cast<size_t>(row) * top_k;
        if (lane < top_k) {
            id_dst[lane] = order_key_to_id(top_a);
            val_dst[lane] = order_key_to_f32(top_a);
        }
        if (32u + lane < top_k) {
            id_dst[32u + lane] = order_key_to_id(top_b);
            val_dst[32u + lane] = order_key_to_f32(top_b);
        }
    }
}

// Threshold-bounded top-20 + 4-instruction shfl_up insert fast path (top_k <= 20).
constexpr uint32_t kTop20Cap = 20u;

__device__ __forceinline__ uint64_t topk20_warp_insert1(uint64_t top20, uint64_t k_new, uint32_t lane) {
    const uint32_t gt_mask = __ballot_sync(0xffffffffu, lane < kTop20Cap && top20 > k_new);
    const uint32_t pos = static_cast<uint32_t>(__popc(gt_mask));
    const uint64_t shifted = __shfl_up_sync(0xffffffffu, top20, 1);
    return (lane < pos) ? top20 : ((lane == pos) ? k_new : shifted);
}

__device__ __forceinline__ uint64_t topk20_warp_merge_from32(uint64_t top20,
                                                             uint64_t in_key,
                                                             uint32_t cap,
                                                             uint32_t lane) {
    const uint64_t thresh = __shfl_sync(0xffffffffu, top20, static_cast<int>(cap - 1u));
    uint32_t mask = __ballot_sync(0xffffffffu, in_key > thresh);
    if (mask == 0u) return top20;
    if (__popc(mask) <= 4) {
        while (mask != 0u) {
            const int src = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const uint64_t k_new = __shfl_sync(0xffffffffu, in_key, src);
            top20 = topk20_warp_insert1(top20, k_new, lane);
        }
        return top20;
    }
    if (mask & 0x00000FFFu) {
        const uint64_t s = __shfl_sync(0xffffffffu, in_key, (lane >= 20u) ? static_cast<int>(lane - 20u) : 0);
        top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : s, lane);
    }
    if (mask & 0x00FFF000u) {
        const uint64_t s = __shfl_sync(0xffffffffu, in_key, (lane >= 20u) ? static_cast<int>(lane - 8u) : 0);
        top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : s, lane);
    }
    if (mask & 0xFF000000u) {
        const uint64_t s =
            __shfl_sync(0xffffffffu, in_key, (lane >= 20u && lane < 28u) ? static_cast<int>(lane + 4u) : 0);
        top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : ((lane < 28u) ? s : 0ull), lane);
    }
    return top20;
}

__device__ __forceinline__ uint64_t topk20_warp_merge(uint64_t top20,
                                                      uint64_t cand20,
                                                      uint32_t cap,
                                                      uint32_t lane) {
    const uint64_t thresh = __shfl_sync(0xffffffffu, top20, static_cast<int>(cap - 1u));
    const uint32_t mask = __ballot_sync(0xffffffffu, lane < cap && cand20 > thresh);
    if (mask == 0u) return top20;
    const int cnt = __popc(mask);
    if (cnt <= 4) {
        for (int i = 0; i < cnt; ++i) {
            const uint64_t k_new = __shfl_sync(0xffffffffu, cand20, i);
            top20 = topk20_warp_insert1(top20, k_new, lane);
        }
        return top20;
    }
    const uint64_t lo12 = __shfl_sync(0xffffffffu, cand20, (lane >= 20u) ? static_cast<int>(lane - 20u) : 0);
    top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : lo12, lane);
    if (mask & 0x000FF000u) {
        const uint64_t thresh2 = __shfl_sync(0xffffffffu, top20, static_cast<int>(cap - 1u));
        const uint64_t c12 = __shfl_sync(0xffffffffu, cand20, 12);
        if (c12 > thresh2) {
            const uint64_t hi8 =
                __shfl_sync(0xffffffffu, cand20, (lane >= 20u && lane < 28u) ? static_cast<int>(lane - 8u) : 0);
            top20 = warp_bitonic_sort32_desc((lane < 20u) ? top20 : ((lane < 28u) ? hi8 : 0ull), lane);
        }
    }
    return top20;
}

__device__ __forceinline__ uint64_t topk20_block_merge(uint64_t top20,
                                                       uint32_t cap,
                                                       uint32_t wid,
                                                       uint32_t lane,
                                                       uint64_t (&smem)[8][kTop20Cap]) {
    if (lane < kTop20Cap) smem[wid][lane] = top20;
    __syncthreads();
#pragma unroll
    for (uint32_t stride = 4u; stride > 0u; stride >>= 1) {
        if (wid < stride) {
            const uint64_t cand = (lane < kTop20Cap) ? smem[wid + stride][lane] : 0ull;
            top20 = topk20_warp_merge(top20, cand, cap, lane);
            if (stride > 1u && lane < kTop20Cap) smem[wid][lane] = top20;
        }
        if (stride > 1u) __syncthreads();
    }
    return top20;
}

__device__ __forceinline__ bool topk20_tile_fast(const float* __restrict__ lr,
                                                 uint32_t i0,
                                                 uint32_t i1,
                                                 uint32_t cap,
                                                 uint32_t tid,
                                                 uint32_t wid,
                                                 uint32_t lane,
                                                 uint64_t& out_warp0_top20) {
    constexpr uint32_t kFastCandCap = 256u;
    if (((reinterpret_cast<uintptr_t>(lr) & 15u) != 0u) || ((i0 & 3u) != 0u) || (i1 - i0 > 4096u)) {
        return false;
    }

    __shared__ float s_w3[8];
    __shared__ uint32_t s_cnt;
    __shared__ uint64_t s_cand[kFastCandCap];

    const float neg_inf = __int_as_float(static_cast<int>(0xff800000u));
    float reg[16];
    float my_max = neg_inf;
    const float4* row4 = reinterpret_cast<const float4*>(lr);
#pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t v0 = i0 + (it * 256u + tid) * 4u;
        if (v0 + 4u <= i1) {
            const float4 f = ld_cs_f4(row4 + (v0 >> 2));
            reg[it * 4u + 0u] = f.x;
            reg[it * 4u + 1u] = f.y;
            reg[it * 4u + 2u] = f.z;
            reg[it * 4u + 3u] = f.w;
            my_max = fmaxf(my_max, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t v = v0 + j;
                if (v < i1) {
                    const float x = lr[v];
                    reg[it * 4u + j] = x;
                    my_max = fmaxf(my_max, x);
                } else {
                    reg[it * 4u + j] = neg_inf;
                }
            }
        }
    }

    auto warp_argmax_lane = [&](float val) -> uint32_t {
        float bv = val;
        uint32_t bi = lane;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 32);
            const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        return bi;
    };
    float m = my_max;
    const uint32_t w0 = warp_argmax_lane(m);
    if (lane == w0) m = neg_inf;
    const uint32_t w1 = warp_argmax_lane(m);
    if (lane == w1) m = neg_inf;
    float m3 = detail::warp_reduce_max_f32(m);
    if (lane == 0u) s_w3[wid] = m3;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();

    float thresh_f = s_w3[0];
#pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) thresh_f = fminf(thresh_f, s_w3[w]);

    if (my_max >= thresh_f) {
#pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t v0 = i0 + (it * 256u + tid) * 4u;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t v = v0 + j;
                if (v < i1 && reg[it * 4u + j] >= thresh_f) {
                    const uint32_t slot = atomicAdd(&s_cnt, 1u);
                    if (slot < kFastCandCap) {
                        s_cand[slot] = f32_id_order_key(reg[it * 4u + j], v);
                    }
                }
            }
        }
    }
    __syncthreads();

    const uint32_t cnt = s_cnt;
    if (cnt > kFastCandCap) return false;

    if (wid == 0u) {
        uint64_t top20 = 0ull;
        for (uint32_t base = 0u; base < cnt; base += 32u) {
            const uint32_t idx = base + lane;
            const uint64_t key = (idx < cnt) ? s_cand[idx] : 0ull;
            top20 = topk20_warp_merge_from32(top20, key, cap, lane);
        }
        out_warp0_top20 = top20;
    }
    return true;
}

__global__ void __launch_bounds__(256)
topk20_batch_stage1_kernel(const float* __restrict__ logits,
                           uint32_t vocab,
                           uint32_t top_k,
                           uint64_t* __restrict__ partials) {
    const uint32_t tile = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t tile_len = ((vocab + kArgmaxTiles - 1u) / kArgmaxTiles + 3u) & ~3u;
    const uint32_t i0 = tile * tile_len;
    const uint32_t i1 = min(vocab, i0 + tile_len);
    uint64_t* dst = partials + (static_cast<size_t>(row) * kArgmaxTiles + tile) * kTop20Cap;
    if (i0 >= i1) {
        if (wid == 0u && lane < top_k) dst[lane] = 0ull;
        return;
    }
    const float* lr = logits + static_cast<size_t>(row) * vocab;
    uint64_t merged = 0ull;
    if (!topk20_tile_fast(lr, i0, i1, top_k, tid, wid, lane, merged)) {
        uint64_t top20 = 0ull;
        float thresh_f = __int_as_float(static_cast<int>(0xff800000u));
        for (uint32_t base = i0 + wid * 32u; base < i1; base += 256u) {
            const uint32_t idx = base + lane;
            const bool in = (idx < i1);
            const float x = in ? lr[idx] : __int_as_float(static_cast<int>(0xff800000u));
            if (__any_sync(0xffffffffu, in && x >= thresh_f)) {
                const uint64_t key = (in && x >= thresh_f) ? f32_id_order_key(x, idx) : 0ull;
                top20 = topk20_warp_merge_from32(top20, key, top_k, lane);
                const uint64_t tu = __shfl_sync(0xffffffffu, top20, static_cast<int>(top_k - 1u));
                thresh_f = (tu == 0ull) ? __int_as_float(static_cast<int>(0xff800000u)) : order_key_to_f32(tu);
            }
        }
        __shared__ uint64_t s_m[8][kTop20Cap];
        merged = topk20_block_merge(top20, top_k, wid, lane, s_m);
    }
    if (wid == 0u && lane < top_k) {
        dst[lane] = merged;
    }
}

__global__ void __launch_bounds__(256)
topk20_batch_stage2_kernel(const uint64_t* __restrict__ partials,
                           uint32_t top_k,
                           int32_t* __restrict__ out_ids,
                           float* __restrict__ out_vals) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wid = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t* row_p = partials + static_cast<size_t>(row) * kArgmaxTiles * kTop20Cap;

    uint64_t top20 = 0ull;
    for (uint32_t t = wid; t < kArgmaxTiles; t += 8u) {
        const uint64_t cand = (lane < top_k) ? row_p[t * kTop20Cap + lane] : 0ull;
        top20 = topk20_warp_merge(top20, cand, top_k, lane);
    }
    __shared__ uint64_t s_m[8][kTop20Cap];
    const uint64_t merged = topk20_block_merge(top20, top_k, wid, lane, s_m);
    if (wid == 0u && lane < top_k) {
        out_ids[static_cast<size_t>(row) * top_k + lane] = order_key_to_id(merged);
        out_vals[static_cast<size_t>(row) * top_k + lane] = order_key_to_f32(merged);
    }
}

__global__ void apply_repetition_penalty_batch_kernel(float* __restrict__ logits,
                                                      uint32_t vocab,
                                                      const int32_t* __restrict__ pen_ids,
                                                      const uint32_t* __restrict__ pen_counts,
                                                      uint32_t n_pen,
                                                      const int32_t* __restrict__ draft_ids,
                                                      uint32_t n_draft,
                                                      float rp) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = blockIdx.y;
    if (idx >= n_pen) return;
    const int32_t tok = pen_ids[idx];
    if (tok < 0 || static_cast<uint32_t>(tok) >= vocab) return;
    uint32_t c = pen_counts[idx];
    if (draft_ids != nullptr && row > 0u) {
        const uint32_t lim = (row < n_draft) ? row : n_draft;
        for (uint32_t j = 0u; j < lim; ++j) {
            if (draft_ids[j] == tok) ++c;
        }
    }
    if (c == 0u) return;
    float* slot = logits + static_cast<size_t>(row) * vocab + static_cast<uint32_t>(tok);
    float x = *slot;
    for (uint32_t k = 0u; k < c; ++k) {
        x = (x > 0.0f) ? __fdiv_rn(x, rp) : __fmul_rn(x, rp);
    }
    *slot = x;
}

}  // namespace

bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err) {
    argmax_f32_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, n, out_idx_dev);
    return check_cuda("argmax_f32", err);
}

bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    argmax_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_cuda("argmax_batch_stage1", err)) return false;
    argmax_batch_stage2_kernel<<<batch, kArgmaxTiles, 0, cs>>>(partials, out_ids_dev);
    return check_cuda("argmax_batch_stage2", err);
}

bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err) {
    if (batch == 0u || vocab == 0u) return true;
    if (top_k == 0u || top_k > 64u) {
        err = "topk_batch_f32 requires 1 <= top_k <= 64";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    auto* partials = static_cast<uint64_t*>(scratch_dev);
    if (top_k <= kTop20Cap) {
        topk20_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, top_k, partials);
        if (!check_cuda("topk20_batch_stage1", err)) return false;
        topk20_batch_stage2_kernel<<<batch, 256u, 0, cs>>>(partials, top_k, out_ids_dev, out_vals_dev);
        return check_cuda("topk20_batch_stage2", err);
    }
    topk_batch_stage1_kernel<<<dim3(kArgmaxTiles, batch), 256u, 0, cs>>>(logits_dev, vocab, partials);
    if (!check_cuda("topk_batch_stage1", err)) return false;
    topk_batch_stage2_kernel<<<batch, 256u, 0, cs>>>(partials, top_k, out_ids_dev, out_vals_dev);
    return check_cuda("topk_batch_stage2", err);
}

bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err) {
    if (batch == 0u || vocab == 0u || n_pen == 0u || repetition_penalty == 1.0f) return true;
    auto cs = static_cast<cudaStream_t>(stream);
    apply_repetition_penalty_batch_kernel<<<dim3((n_pen + 127u) / 128u, batch), 128u, 0, cs>>>(
        logits_dev, vocab, pen_ids_dev, pen_counts_dev, n_pen, draft_ids_dev, n_draft, repetition_penalty);
    return check_cuda("apply_repetition_penalty_batch", err);
}

}  // namespace extensa::ops
