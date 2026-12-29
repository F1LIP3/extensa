// Shared GPU MoE routing kernels:
//   - BF16->FP32 router GEMV/GEMM & linear projection
//   - Normalized-sigmoid top-K router with score/logit bias space (arbitrary E <= 4096)
//   - Host-mapped mailbox slot resolution & fused SMEM small-B grouping
//   - General-E grouped routing plan builder
//   - Softmax top-8 router (E=256) and fused top-8 + device GPU-hit route planner

#include "extensa/ops/moe_routing.hpp"
#include "extensa/core/pdl.cuh"
#include "extensa/ops/gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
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

inline uint64_t align256(uint64_t n) {
    return (n + 255ull) & ~255ull;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, v, off, 32);
        if (other > v) v = other;
    }
    return v;
}

// Overflow-safe FP32 sigmoid: never produces Inf/NaN even at extreme logits (+/-1e6) under --use_fast_math.
__device__ __forceinline__ float safe_sigmoid_f32(float z) {
    if (z >= 0.0f) {
        const float ez = expf(-z);
        return 1.0f / (1.0f + ez);
    }
    const float ez = expf(z);
    return ez / (1.0f + ez);
}

// Order-preserving monotonic uint64 key: larger float wins; ties broken strictly by lowest expert_id.
__device__ __forceinline__ uint64_t make_router_order_key(float key, uint32_t expert_id, uint32_t num_experts) {
    if (isnan(key)) key = -FLT_MAX;
    if (key == 0.0f) key = 0.0f;
    const uint32_t bits = __float_as_uint(key);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(num_experts - 1u - expert_id);
}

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

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

// =============================================================================
// 1. BF16 Linear Projection (W[out_dim, in_dim] @ x[batch, in_dim] + optional add)
// =============================================================================

template <bool HasAdd>
__global__ void __launch_bounds__(256)
linear_bf16_f32_batch_kernel(const uint16_t* __restrict__ w_bf16,
                             const float* __restrict__ x_f32,
                             const float* __restrict__ add_f32,
                             float* __restrict__ out_f32,
                             uint32_t batch,
                             uint32_t out_dim,
                             uint32_t in_dim) {
    const uint32_t row = blockIdx.x * 8u + threadIdx.y;
    if (row >= out_dim) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t b0 = blockIdx.y * 8u;
    const uint32_t bc = (batch - b0 < 8u) ? (batch - b0) : 8u;

    const uint16_t* w_row = w_bf16 + static_cast<size_t>(row) * in_dim;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if ((in_dim & 7u) == 0u) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
        const uint32_t n_u4 = in_dim >> 3;
        for (uint32_t i = lane; i < n_u4; i += 32u) {
            const uint4 wv = __ldg(w4 + i);
            const float2 f0 = bf16x2_to_f32x2(wv.x);
            const float2 f1 = bf16x2_to_f32x2(wv.y);
            const float2 f2 = bf16x2_to_f32x2(wv.z);
            const float2 f3 = bf16x2_to_f32x2(wv.w);
#pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi >= bc) break;
                const float4* x4 = reinterpret_cast<const float4*>(
                    x_f32 + static_cast<size_t>(b0 + bi) * in_dim) + i * 2u;
                const float4 x0 = __ldg(x4 + 0);
                const float4 x1 = __ldg(x4 + 1);
                float a = acc[bi];
                a = fmaf(f0.x, x0.x, a);
                a = fmaf(f0.y, x0.y, a);
                a = fmaf(f1.x, x0.z, a);
                a = fmaf(f1.y, x0.w, a);
                a = fmaf(f2.x, x1.x, a);
                a = fmaf(f2.y, x1.y, a);
                a = fmaf(f3.x, x1.z, a);
                a = fmaf(f3.y, x1.w, a);
                acc[bi] = a;
            }
        }
    } else {
        for (uint32_t i = lane; i < in_dim; i += 32u) {
            const float wf = bf16_to_f32(__ldg(w_row + i));
#pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi >= bc) break;
                acc[bi] = fmaf(wf, __ldg(x_f32 + static_cast<size_t>(b0 + bi) * in_dim + i), acc[bi]);
            }
        }
    }

#pragma unroll
    for (uint32_t bi = 0u; bi < 8u; ++bi) {
        if (bi >= bc) break;
        const float sum = warp_sum_f32(acc[bi]);
        if (lane == 0u) {
            const size_t dst_idx = static_cast<size_t>(b0 + bi) * out_dim + row;
            if constexpr (HasAdd) {
                out_f32[dst_idx] = sum + add_f32[dst_idx];
            } else {
                out_f32[dst_idx] = sum;
            }
        }
    }
}

// =============================================================================
// 2. Deterministic Top-K Sigmoid/Bias Router Kernel (E <= 4096, top_k <= 32)
// =============================================================================

template <bool ScoreSpace>
__global__ void __launch_bounds__(256)
router_topk_sigmoid_bias_kernel(const float* __restrict__ logits_f32,
                                const float* __restrict__ bias_f32,
                                int32_t* __restrict__ topk_ids,
                                float* __restrict__ topk_weights,
                                uint32_t num_experts,
                                uint32_t top_k,
                                float routed_scale) {
    extern __shared__ uint8_t s_raw[];
    auto* s_keys = reinterpret_cast<uint64_t*>(s_raw);
    auto* s_scores = reinterpret_cast<float*>(s_keys + num_experts);

    __shared__ uint64_t s_warp_max[8];
    __shared__ int32_t s_sel_ids[32];
    __shared__ float s_sel_scores[32];

    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* z_row = logits_f32 + static_cast<size_t>(tok) * num_experts;
    for (uint32_t e = tid; e < num_experts; e += 256u) {
        const float z = z_row[e];
        const float s = safe_sigmoid_f32(z);
        const float b = bias_f32 ? bias_f32[e] : 0.0f;
        const float sel = ScoreSpace ? (s + b) : (z + b);
        s_scores[e] = s;
        s_keys[e] = make_router_order_key(sel, e, num_experts);
    }
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; ++k) {
        uint64_t best = 0ull;
        for (uint32_t e = tid; e < num_experts; e += 256u) {
            const uint64_t kv = s_keys[e];
            if (kv > best) best = kv;
        }
        best = warp_max_u64(best);
        if (lane == 0u) s_warp_max[warp] = best;
        __syncthreads();

        if (tid == 0u) {
            uint64_t gbest = s_warp_max[0];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (s_warp_max[w] > gbest) gbest = s_warp_max[w];
            }
            const uint32_t best_id = (num_experts - 1u) - static_cast<uint32_t>(gbest & 0xFFFFFFFFull);
            s_sel_ids[k] = static_cast<int32_t>(best_id);
            s_sel_scores[k] = s_scores[best_id];
            s_keys[best_id] = 0ull;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            denom += s_sel_scores[k];
        }
        const float norm_scale = routed_scale / (denom + 1e-20f);
        int32_t* out_id = topk_ids + static_cast<size_t>(tok) * top_k;
        float* out_w = topk_weights + static_cast<size_t>(tok) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            out_id[k] = s_sel_ids[k];
            out_w[k] = s_sel_scores[k] * norm_scale;
        }
    }
}

// =============================================================================
// 3. Host-Mapped Mailbox Slot Resolution + Fused SMEM Small-B Grouping
// =============================================================================

template <bool GroupRoutes>
__global__ void __launch_bounds__(GroupRoutes ? 128 : 1)
resolve_slots_kernel(const int32_t* __restrict__ topk_ids,
                     const float* __restrict__ topk_weights,
                     const uint8_t* const volatile* expert_slots,
                     const uint8_t** __restrict__ slot_table,
                     volatile uint32_t* mailbox,
                     volatile uint32_t* control,
                     const uint8_t* fallback,
                     uint32_t batch,
                     uint32_t top_k,
                     uint32_t num_experts,
                     const uint8_t** __restrict__ out_unique_slots,
                     uint32_t* __restrict__ out_unique_off,
                     uint32_t* __restrict__ out_unique_cnt,
                     uint32_t* __restrict__ out_pair_tok,
                     float* __restrict__ out_pair_w,
                     uint32_t* __restrict__ out_pair_pos,
                     uint32_t* __restrict__ out_num_unique) {
    constexpr long long kMaxWaitCycles = 1ll << 33;  // about 3 s
    if constexpr (!GroupRoutes) {
        const uint32_t total_pairs = top_k;
        for (uint32_t j = 0u; j < total_pairs; ++j) mailbox[1u + j] = static_cast<uint32_t>(topk_ids[j]);
        __threadfence_system();
        mailbox[0] = 1u;
        const long long start = clock64();
        for (uint32_t j = 0u; j < total_pairs; ++j) {
            const uint32_t id = static_cast<uint32_t>(topk_ids[j]);
            const uint8_t* slot = nullptr;
            if (id < num_experts) {
                while ((slot = expert_slots[id]) == nullptr && control[0] == 0u && control[1] == 0u) {
                    if (clock64() - start > kMaxWaitCycles) {
                        control[1] = 1u;
                        break;
                    }
                }
            }
            slot_table[j] = slot ? slot : fallback;
        }
        return;
    }

    constexpr uint32_t kMaxPairs = 512u;
    constexpr uint32_t kHashSize = 1024u;
    constexpr uint32_t kHashMask = kHashSize - 1u;
    constexpr uint32_t kEmptyKey = 0xFFFFFFFFu;

    __shared__ uint32_t s_ids[kMaxPairs];
    __shared__ uint32_t s_unique_id[kMaxPairs];
    __shared__ const uint8_t* s_unique_slot[kMaxPairs];
    __shared__ uint32_t s_unique_cnt[kMaxPairs];
    __shared__ uint32_t s_unique_off[kMaxPairs];
    __shared__ uint32_t s_pair_u[kMaxPairs];
    __shared__ uint32_t s_pair_rank[kMaxPairs];
    __shared__ uint32_t s_ht_key[kHashSize];
    __shared__ uint32_t s_ht_u[kHashSize];
    __shared__ uint32_t s_num_unique;

    const uint32_t tid = threadIdx.x;
    const uint32_t total_pairs = batch * top_k;

    for (uint32_t j = tid; j < total_pairs; j += 128u) {
        const uint32_t id = static_cast<uint32_t>(topk_ids[j]);
        s_ids[j] = id;
        mailbox[1u + j] = id;
    }
    for (uint32_t h = tid; h < kHashSize; h += 128u) {
        s_ht_key[h] = kEmptyKey;
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        mailbox[0] = 1u;
    }

    if (tid == 0u) {
        uint32_t u_cnt = 0u;
        const bool direct_map = (num_experts <= kHashSize);
        for (uint32_t j = 0u; j < total_pairs; ++j) {
            const uint32_t id = s_ids[j];
            uint32_t u = u_cnt;
            if (id < num_experts) {
                if (direct_map) {
                    if (s_ht_key[id] == kEmptyKey) {
                        s_ht_key[id] = id;
                        s_ht_u[id] = u_cnt;
                        s_unique_id[u_cnt] = id;
                        s_unique_cnt[u_cnt] = 1u;
                        s_pair_u[j] = u_cnt;
                        s_pair_rank[j] = 0u;
                        ++u_cnt;
                    } else {
                        u = s_ht_u[id];
                        s_pair_u[j] = u;
                        s_pair_rank[j] = s_unique_cnt[u]++;
                    }
                } else {
                    uint32_t h = (id * 2654435761u) & kHashMask;
                    for (uint32_t probe = 0u; probe < kHashSize; ++probe) {
                        const uint32_t cur = s_ht_key[h];
                        if (cur == kEmptyKey) {
                            s_ht_key[h] = id;
                            s_ht_u[h] = u_cnt;
                            s_unique_id[u_cnt] = id;
                            s_unique_cnt[u_cnt] = 1u;
                            s_pair_u[j] = u_cnt;
                            s_pair_rank[j] = 0u;
                            ++u_cnt;
                            break;
                        }
                        if (cur == id) {
                            u = s_ht_u[h];
                            s_pair_u[j] = u;
                            s_pair_rank[j] = s_unique_cnt[u]++;
                            break;
                        }
                        h = (h + 1u) & kHashMask;
                    }
                }
            } else {
                s_unique_id[u_cnt] = id;
                s_unique_cnt[u_cnt] = 1u;
                s_pair_u[j] = u_cnt;
                s_pair_rank[j] = 0u;
                ++u_cnt;
            }
        }
        uint32_t running_off = 0u;
        for (uint32_t u = 0u; u < u_cnt; ++u) {
            s_unique_off[u] = running_off;
            running_off += s_unique_cnt[u];
        }
        s_num_unique = u_cnt;
        *out_num_unique = u_cnt;
    }
    __syncthreads();

    const uint32_t num_unique = s_num_unique;

    for (uint32_t j = tid; j < total_pairs; j += 128u) {
        const uint32_t u = s_pair_u[j];
        const uint32_t dst = s_unique_off[u] + s_pair_rank[j];
        out_pair_tok[dst] = j / top_k;
        if (out_pair_w && topk_weights) out_pair_w[dst] = topk_weights[j];
        if (out_pair_pos) out_pair_pos[j] = dst;
    }

    const long long start = clock64();
    for (uint32_t u = tid; u < num_unique; u += 128u) {
        const uint32_t id = s_unique_id[u];
        const uint8_t* slot = nullptr;
        if (id < num_experts) {
            while ((slot = expert_slots[id]) == nullptr && control[0] == 0u && control[1] == 0u) {
                if (clock64() - start > kMaxWaitCycles) {
                    control[1] = 1u;
                    break;
                }
            }
        }
        const uint8_t* resolved = slot ? slot : fallback;
        s_unique_slot[u] = resolved;
        out_unique_slots[u] = resolved;
        out_unique_off[u] = s_unique_off[u];
        out_unique_cnt[u] = s_unique_cnt[u];
    }
    if (slot_table) {
        __syncthreads();
        for (uint32_t j = tid; j < total_pairs; j += 128u) {
            slot_table[j] = s_unique_slot[s_pair_u[j]];
        }
    }
}

// =============================================================================
// 4. General-E GPU Grouped Routing Plan Builder
// =============================================================================

__global__ void __launch_bounds__(256)
route_count_experts_kernel(const int32_t* __restrict__ topk_ids,
                           uint32_t total_pairs,
                           uint32_t num_experts,
                           uint32_t* __restrict__ expert_cnt) {
    for (uint32_t p = blockIdx.x * 256u + threadIdx.x; p < total_pairs; p += gridDim.x * 256u) {
        const int32_t e = topk_ids[p];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            atomicAdd(expert_cnt + static_cast<uint32_t>(e), 1u);
        }
    }
}

__global__ void __launch_bounds__(256)
route_compact_prefix_kernel(const uint32_t* __restrict__ expert_cnt,
                            const uint8_t* const* __restrict__ expert_slot_table,
                            uint32_t num_experts,
                            uint32_t* __restrict__ expert_write_off,
                            const uint8_t** __restrict__ out_unique_slots,
                            uint32_t* __restrict__ out_unique_off,
                            uint32_t* __restrict__ out_unique_cnt,
                            uint32_t* __restrict__ out_num_unique) {
    if (threadIdx.x != 0u) return;
    uint32_t u = 0u;
    uint32_t running_off = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        const uint32_t c = expert_cnt[e];
        if (c > 0u) {
            expert_write_off[e] = running_off;
            out_unique_slots[u] = expert_slot_table[e];
            out_unique_off[u] = running_off;
            out_unique_cnt[u] = c;
            running_off += c;
            ++u;
        } else {
            expert_write_off[e] = 0u;
        }
    }
    *out_num_unique = u;
}

__global__ void __launch_bounds__(256)
route_scatter_pairs_kernel(const int32_t* __restrict__ topk_ids,
                           const float* __restrict__ topk_weights,
                           uint32_t total_pairs,
                           uint32_t top_k,
                           uint32_t num_experts,
                           uint32_t* __restrict__ expert_write_off,
                           uint32_t* __restrict__ out_pair_tok,
                           float* __restrict__ out_pair_w,
                           uint32_t* __restrict__ out_pair_pos) {
    for (uint32_t p = blockIdx.x * 256u + threadIdx.x; p < total_pairs; p += gridDim.x * 256u) {
        const int32_t e = topk_ids[p];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            const uint32_t dst = atomicAdd(expert_write_off + static_cast<uint32_t>(e), 1u);
            out_pair_tok[dst] = p / top_k;
            out_pair_w[dst] = topk_weights[p];
            if (out_pair_pos) out_pair_pos[p] = dst;
        }
    }
}

// =============================================================================
// 5. E=256 Softmax Top-8 Router & Device GPU-Hit Route Planner
// =============================================================================

__global__ void moe_router_top8_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ ids,
                                       float* __restrict__ weights) {
    const uint32_t b = blockIdx.x;
    const float* lr = logits + static_cast<size_t>(b) * 256u;
    int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
    float* w_out = weights + static_cast<size_t>(b) * 8u;
    const uint32_t lane = threadIdx.x;
    uint64_t keys[8];
    uint64_t lane_best = 0ull;
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        float v = lr[lane + i * 32u];
        if (isnan(v)) v = -FLT_MAX;
        keys[i] = f32_id_order_key(v, lane + i * 32u);
        if (keys[i] > lane_best) lane_best = keys[i];
    }

    float sel_logit = -FLT_MAX;
    for (uint32_t rank = 0; rank < 8u; ++rank) {
        uint64_t best_k = lane_best;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
            if (ok > best_k) best_k = ok;
        }
        const int32_t best_id = order_key_to_id(best_k);
        const float best_v = order_key_to_f32(best_k);
        if ((best_id & 31) == static_cast<int32_t>(lane)) {
            const uint32_t win_slot = static_cast<uint32_t>(best_id >> 5);
            lane_best = 0ull;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                if (i == win_slot) keys[i] = 0ull;
                if (keys[i] > lane_best) lane_best = keys[i];
            }
            id_out[rank] = best_id;
        }
        if (rank == lane) sel_logit = best_v;
    }
    const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
    float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
    float sel_sum = sel_w;
    sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
    sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
    sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
    sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
    if (lane < 8u) {
        w_out[lane] = sel_w / sel_sum;
    }
}

__global__ void __launch_bounds__(256)
moe_plan_route_batch_kernel(const int32_t* __restrict__ router_ids,
                            const float* __restrict__ router_weights,
                            const int32_t* __restrict__ layer_expert_to_slot,
                            const uint8_t* cache_base,
                            uint64_t slot_bytes,
                            uint32_t batch,
                            const uint8_t** __restrict__ out_unique_slots,
                            uint32_t* __restrict__ out_unique_off,
                            uint32_t* __restrict__ out_unique_cnt,
                            uint32_t* __restrict__ out_pair_tok,
                            float* __restrict__ out_pair_w,
                            uint32_t* __restrict__ out_num_unique_hits) {
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t e = threadIdx.x;
    const uint32_t total_pairs = batch * 8u;
    if (e < total_pairs) {
        s_ids[e] = router_ids[e];
        s_w[e] = router_weights[e];
    }
    if (e == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }
    const int32_t slot = layer_expert_to_slot[e];
    __syncthreads();

    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(e)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
            out_unique_off[u] = base;
            out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(e)) {
                    out_pair_tok[base] = i >> 3;
                    out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (e == 0u) {
        *out_num_unique_hits = s_num_u;
    }
}

__global__ void __launch_bounds__(256)
moe_router_top8_and_plan_batch_kernel(const float* __restrict__ logits,
                                      int32_t* __restrict__ ids,
                                      float* __restrict__ weights,
                                      const int32_t* __restrict__ layer_expert_to_slot,
                                      const uint8_t* cache_base,
                                      uint64_t slot_bytes,
                                      uint32_t batch,
                                      const uint8_t** __restrict__ out_unique_slots,
                                      uint32_t* __restrict__ out_unique_off,
                                      uint32_t* __restrict__ out_unique_cnt,
                                      uint32_t* __restrict__ out_pair_tok,
                                      float* __restrict__ out_pair_w,
                                      uint32_t* __restrict__ out_num_unique_hits,
                                      bool pack_weights_after_ids) {
    __shared__ int32_t s_ids[128];
    __shared__ float s_w[128];
    __shared__ uint32_t s_num_u;
    __shared__ uint32_t s_tot_p;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const int32_t slot = layer_expert_to_slot[tid];
    ::extensa::pdl_wait();
    ::extensa::pdl_trigger();
    if (tid == 0u) {
        s_num_u = 0u;
        s_tot_p = 0u;
    }

    for (uint32_t b = warp; b < batch; b += 8u) {
        const float* lr = logits + static_cast<size_t>(b) * 256u;
        int32_t* id_out = ids + static_cast<size_t>(b) * 8u;
        float* w_out = weights + static_cast<size_t>(b) * 8u;
        uint64_t keys[8];
        uint64_t lane_best = 0ull;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float v = lr[lane + i * 32u];
            if (isnan(v)) v = -FLT_MAX;
            keys[i] = f32_id_order_key(v, lane + i * 32u);
            if (keys[i] > lane_best) lane_best = keys[i];
        }

        float sel_logit = -FLT_MAX;
        for (uint32_t rank = 0u; rank < 8u; ++rank) {
            uint64_t best_k = lane_best;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint64_t ok = __shfl_xor_sync(0xffffffffu, best_k, off, 32);
                if (ok > best_k) best_k = ok;
            }
            const int32_t best_id = order_key_to_id(best_k);
            const float best_v = order_key_to_f32(best_k);
            if ((best_id & 31) == static_cast<int32_t>(lane)) {
                const uint32_t best_slot = static_cast<uint32_t>(best_id >> 5);
                lane_best = 0ull;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    if (i == best_slot) keys[i] = 0ull;
                    if (keys[i] > lane_best) lane_best = keys[i];
                }
                id_out[rank] = best_id;
                s_ids[b * 8u + rank] = best_id;
            }
            if (rank == lane) sel_logit = best_v;
        }
        const float max_l = __shfl_sync(0xffffffffu, sel_logit, 0, 32);
        float sel_w = (lane < 8u) ? expf(sel_logit - max_l) : 0.0f;
        float sel_sum = sel_w;
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 4, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 2, 32);
        sel_sum += __shfl_xor_sync(0xffffffffu, sel_sum, 1, 32);
        sel_sum = fmaxf(sel_sum, 6.103515625e-5f);
        if (lane < 8u) {
            const float wn = sel_w / sel_sum;
            w_out[lane] = wn;
            if (pack_weights_after_ids && batch <= 8u) {
                reinterpret_cast<float*>(ids + static_cast<size_t>(batch) * 8u)[b * 8u + lane] = wn;
            }
            s_w[b * 8u + lane] = wn;
        }
    }
    __syncthreads();

    const uint32_t total_pairs = batch * 8u;
    if (slot >= 0) {
        uint32_t cnt = 0u;
        for (uint32_t i = 0u; i < total_pairs; ++i) {
            if (s_ids[i] == static_cast<int32_t>(tid)) ++cnt;
        }
        if (cnt > 0u) {
            const uint32_t u = atomicAdd(&s_num_u, 1u);
            uint32_t base = atomicAdd(&s_tot_p, cnt);
            out_unique_slots[u] = cache_base + static_cast<uint64_t>(slot) * slot_bytes;
            out_unique_off[u] = base;
            out_unique_cnt[u] = cnt;
            for (uint32_t i = 0u; i < total_pairs; ++i) {
                if (s_ids[i] == static_cast<int32_t>(tid)) {
                    out_pair_tok[base] = i >> 3;
                    out_pair_w[base] = s_w[i];
                    ++base;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        *out_num_unique_hits = s_num_u;
    }
}

}  // namespace

bool linear_bf16_f32_batch(const uint16_t* w_bf16_dev,
                           const float* x_f32_dev,
                           const float* add_f32_dev,
                           float* out_f32_dev,
                           uint32_t batch,
                           uint32_t out_dim,
                           uint32_t in_dim,
                           void* stream,
                           std::string& err) {
    if (batch == 0u || out_dim == 0u) return true;
    if (in_dim == 0u) {
        err = "linear_bf16_f32_batch requires in_dim > 0";
        return false;
    }
    const dim3 grid((out_dim + 7u) >> 3, (batch + 7u) >> 3);
    const dim3 block(32u, 8u);
    auto cs = static_cast<cudaStream_t>(stream);
    if (add_f32_dev != nullptr) {
        linear_bf16_f32_batch_kernel<true><<<grid, block, 0, cs>>>(
            w_bf16_dev, x_f32_dev, add_f32_dev, out_f32_dev, batch, out_dim, in_dim);
    } else {
        linear_bf16_f32_batch_kernel<false><<<grid, block, 0, cs>>>(
            w_bf16_dev, x_f32_dev, nullptr, out_f32_dev, batch, out_dim, in_dim);
    }
    return check_cuda("linear_bf16_f32_batch", err);
}

bool router_gate_gemv_bf16_f32(const uint16_t* w_gate_bf16_dev,
                               const float* x_f32_dev,
                               float* logits_f32_dev,
                               uint32_t batch,
                               uint32_t num_experts,
                               uint32_t dim,
                               void* stream,
                               std::string& err,
                               BlasContext* blas,
                               uint16_t* x_bf16_scratch_dev) {
    if (batch == 0u || num_experts == 0u) return true;
    if (dim == 0u) {
        err = "router_gate_gemv_bf16_f32 requires dim > 0";
        return false;
    }
    if (blas != nullptr && x_bf16_scratch_dev != nullptr && batch >= kRouterCublasMinBatch) {
        return blas->gemm_bf16_batch(
            w_gate_bf16_dev, x_f32_dev, logits_f32_dev, batch, num_experts, dim, x_bf16_scratch_dev, stream, err);
    }
    return linear_bf16_f32_batch(
        w_gate_bf16_dev, x_f32_dev, nullptr, logits_f32_dev, batch, num_experts, dim, stream, err);
}

bool router_gate_gemm_bf16_f32(BlasContext& blas,
                               const uint16_t* w_gate_bf16_dev,
                               const float* x_f32_dev,
                               uint16_t* x_bf16_scratch_dev,
                               float* logits_f32_dev,
                               uint32_t batch,
                               uint32_t num_experts,
                               uint32_t dim,
                               void* stream,
                               std::string& err) {
    if (batch == 0u || num_experts == 0u) return true;
    if (dim == 0u) {
        err = "router_gate_gemm_bf16_f32 requires dim > 0";
        return false;
    }
    if (batch >= kRouterCublasMinBatch) {
        if (!x_bf16_scratch_dev) {
            err = "router_gate_gemm_bf16_f32 requires non-null x_bf16_scratch_dev for batch >= 16";
            return false;
        }
        return blas.gemm_bf16_batch(
            w_gate_bf16_dev, x_f32_dev, logits_f32_dev, batch, num_experts, dim, x_bf16_scratch_dev, stream, err);
    }
    return router_gate_gemv_bf16_f32(w_gate_bf16_dev, x_f32_dev, logits_f32_dev, batch, num_experts, dim, stream, err);
}

bool router_gate_gemm_bf16_raw_f32(BlasContext& blas,
                                   const uint16_t* w_gate_bf16_dev,
                                   const uint16_t* x_bf16_dev,
                                   float* logits_f32_dev,
                                   uint32_t batch,
                                   uint32_t num_experts,
                                   uint32_t dim,
                                   void* stream,
                                   std::string& err) {
    if (batch == 0u || num_experts == 0u) return true;
    if (dim == 0u) {
        err = "router_gate_gemm_bf16_raw_f32 requires dim > 0";
        return false;
    }
    return blas.gemm_bf16_raw(w_gate_bf16_dev, x_bf16_dev, logits_f32_dev, batch, num_experts, dim, stream, err);
}

bool router_topk_sigmoid_bias(const float* logits_f32_dev,
                              const float* bias_f32_dev,
                              int32_t* topk_ids_dev,
                              float* topk_weights_dev,
                              uint32_t batch,
                              uint32_t num_experts,
                              uint32_t top_k,
                              RouterBiasSpace bias_space,
                              float routed_scale,
                              void* stream,
                              std::string& err) {
    if (batch == 0u) return true;
    if (num_experts == 0u || top_k == 0u || top_k > 32u || top_k > num_experts) {
        err = "router_topk_sigmoid_bias requires 1 <= top_k <= min(32, num_experts)";
        return false;
    }
    if (num_experts > 4096u) {
        err = "router_topk_sigmoid_bias supports num_experts <= 4096";
        return false;
    }
    const size_t smem_bytes = static_cast<size_t>(num_experts) * (sizeof(uint64_t) + sizeof(float));
    auto cs = static_cast<cudaStream_t>(stream);
    if (bias_space == RouterBiasSpace::Score) {
        router_topk_sigmoid_bias_kernel<true><<<batch, 256u, smem_bytes, cs>>>(
            logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
            num_experts, top_k, routed_scale);
    } else {
        router_topk_sigmoid_bias_kernel<false><<<batch, 256u, smem_bytes, cs>>>(
            logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
            num_experts, top_k, routed_scale);
    }
    return check_cuda("router_topk_sigmoid_bias_kernel", err);
}

bool router_gemv_topk_sigmoid_bias(const uint16_t* w_gate_bf16_dev,
                                   const float* bias_f32_dev,
                                   const float* x_f32_dev,
                                   float* logits_f32_dev,
                                   int32_t* topk_ids_dev,
                                   float* topk_weights_dev,
                                   uint32_t batch,
                                   uint32_t num_experts,
                                   uint32_t top_k,
                                   uint32_t dim,
                                   RouterBiasSpace bias_space,
                                   float routed_scale,
                                   void* stream,
                                   std::string& err,
                                   BlasContext* blas,
                                   uint16_t* x_bf16_scratch_dev) {
    if (!router_gate_gemv_bf16_f32(w_gate_bf16_dev, x_f32_dev, logits_f32_dev,
                                   batch, num_experts, dim, stream, err, blas, x_bf16_scratch_dev)) {
        return false;
    }
    return router_topk_sigmoid_bias(logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
                                    batch, num_experts, top_k, bias_space, routed_scale, stream, err);
}

bool router_gemm_topk_sigmoid_bias(BlasContext& blas,
                                   const uint16_t* w_gate_bf16_dev,
                                   const float* bias_f32_dev,
                                   const float* x_f32_dev,
                                   uint16_t* x_bf16_scratch_dev,
                                   float* logits_f32_dev,
                                   int32_t* topk_ids_dev,
                                   float* topk_weights_dev,
                                   uint32_t batch,
                                   uint32_t num_experts,
                                   uint32_t top_k,
                                   uint32_t dim,
                                   RouterBiasSpace bias_space,
                                   float routed_scale,
                                   void* stream,
                                   std::string& err) {
    if (!router_gate_gemm_bf16_f32(blas, w_gate_bf16_dev, x_f32_dev, x_bf16_scratch_dev,
                                   logits_f32_dev, batch, num_experts, dim, stream, err)) {
        return false;
    }
    return router_topk_sigmoid_bias(logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
                                    batch, num_experts, top_k, bias_space, routed_scale, stream, err);
}

bool moe_resolve_slots(const int32_t* topk_ids_dev,
                       const uint8_t* const* expert_slots_dev,
                       const uint8_t** slot_table_dev,
                       uint32_t* mailbox_mapped,
                       uint32_t* control_mapped,
                       const uint8_t* fallback_slot_dev,
                       uint32_t num_experts,
                       uint32_t top_k,
                       void* stream,
                       std::string& err) {
    if (top_k == 0u || top_k >= kRouteMailboxWords) {
        err = "moe_resolve_slots requires 1 <= top_k < mailbox words";
        return false;
    }
    resolve_slots_kernel<false><<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        topk_ids_dev, nullptr, expert_slots_dev, slot_table_dev, mailbox_mapped, control_mapped, fallback_slot_dev,
        1u, top_k, num_experts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return check_cuda("moe_resolve_slots", err);
}

bool moe_resolve_and_group_slots(const int32_t* topk_ids_dev,
                                 const float* topk_weights_dev,
                                 const uint8_t* const* expert_slots_dev,
                                 uint32_t* mailbox_mapped,
                                 uint32_t* control_mapped,
                                 const uint8_t* fallback_slot_dev,
                                 uint32_t batch,
                                 uint32_t top_k,
                                 uint32_t num_experts,
                                 const uint8_t** out_unique_slots_dev,
                                 uint32_t* out_unique_off_dev,
                                 uint32_t* out_unique_cnt_dev,
                                 uint32_t* out_pair_tok_dev,
                                 float* out_pair_w_dev,
                                 uint32_t* out_pair_pos_dev,
                                 uint32_t* out_num_unique_dev,
                                 void* stream,
                                 std::string& err,
                                 const uint8_t** out_slot_table_dev) {
    const uint64_t total_pairs = static_cast<uint64_t>(batch) * top_k;
    if (batch == 0u || top_k == 0u || total_pairs > kMaxSmallGroupPairs || total_pairs >= kRouteMailboxWords) {
        err = "moe_resolve_and_group_slots requires 1 <= batch * top_k <= min(kMaxSmallGroupPairs, kRouteMailboxWords - 1)";
        return false;
    }
    resolve_slots_kernel<true><<<1, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        topk_ids_dev, topk_weights_dev, expert_slots_dev, out_slot_table_dev, mailbox_mapped, control_mapped,
        fallback_slot_dev, batch, top_k, num_experts, out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
        out_pair_tok_dev, out_pair_w_dev, out_pair_pos_dev, out_num_unique_dev);
    return check_cuda("moe_resolve_and_group_slots", err);
}

uint64_t routing_plan_scratch_bytes(uint32_t /*total_pairs*/, uint32_t num_experts) {
    return align256(static_cast<uint64_t>(num_experts) * sizeof(uint32_t)) * 2ull;
}

bool moe_build_routing_plan(const int32_t* topk_ids_dev,
                            const float* topk_weights_dev,
                            const uint8_t* const* expert_slot_table_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t num_experts,
                            void* scratch_dev,
                            const uint8_t** out_unique_slots_dev,
                            uint32_t* out_unique_off_dev,
                            uint32_t* out_unique_cnt_dev,
                            uint32_t* out_pair_tok_dev,
                            float* out_pair_w_dev,
                            uint32_t* out_num_unique_dev,
                            void* stream,
                            std::string& err,
                            uint32_t* out_pair_pos_dev) {
    if (batch == 0u || top_k == 0u || num_experts == 0u) {
        if (out_num_unique_dev) {
            const cudaError_t e = cudaMemsetAsync(out_num_unique_dev, 0, sizeof(uint32_t), static_cast<cudaStream_t>(stream));
            if (e != cudaSuccess) {
                err = std::string("moe_build_routing_plan memset: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    const uint64_t cnt_bytes = align256(static_cast<uint64_t>(num_experts) * sizeof(uint32_t));
    auto* base = static_cast<uint8_t*>(scratch_dev);
    auto* expert_cnt = reinterpret_cast<uint32_t*>(base);
    auto* expert_write_off = reinterpret_cast<uint32_t*>(base + cnt_bytes);

    const cudaError_t e = cudaMemsetAsync(expert_cnt, 0, static_cast<size_t>(num_experts) * sizeof(uint32_t), cs);
    if (e != cudaSuccess) {
        err = std::string("moe_build_routing_plan memset expert_cnt: ") + cudaGetErrorString(e);
        return false;
    }

    const uint32_t total_pairs = batch * top_k;
    const uint32_t pair_blocks = std::min<uint32_t>((total_pairs + 255u) >> 8, 1024u);
    route_count_experts_kernel<<<pair_blocks, 256u, 0, cs>>>(
        topk_ids_dev, total_pairs, num_experts, expert_cnt);
    if (!check_cuda("route_count_experts_kernel", err)) return false;

    route_compact_prefix_kernel<<<1u, 256u, 0, cs>>>(
        expert_cnt, expert_slot_table_dev, num_experts, expert_write_off,
        out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev, out_num_unique_dev);
    if (!check_cuda("route_compact_prefix_kernel", err)) return false;

    route_scatter_pairs_kernel<<<pair_blocks, 256u, 0, cs>>>(
        topk_ids_dev, topk_weights_dev, total_pairs, top_k, num_experts,
        expert_write_off, out_pair_tok_dev, out_pair_w_dev, out_pair_pos_dev);
    return check_cuda("route_scatter_pairs_kernel", err);
}

bool moe_router_top8(const float* logits_dev,
                     int32_t* ids_dev,
                     float* weights_dev,
                     void* stream,
                     std::string& err,
                     uint32_t batch) {
    moe_router_top8_kernel<<<batch, 32u, 0, static_cast<cudaStream_t>(stream)>>>(logits_dev, ids_dev, weights_dev);
    return check_cuda("moe_router_top8", err);
}

bool moe_plan_route_batch(const int32_t* router_ids_dev,
                          const float* router_weights_dev,
                          const int32_t* layer_expert_to_slot_dev,
                          const uint8_t* cache_base_dev,
                          uint64_t slot_bytes,
                          uint32_t batch,
                          const uint8_t** out_unique_slots_dev,
                          uint32_t* out_unique_off_dev,
                          uint32_t* out_unique_cnt_dev,
                          uint32_t* out_pair_tok_dev,
                          float* out_pair_w_dev,
                          uint32_t* out_num_unique_hits_dev,
                          void* stream,
                          std::string& err) {
    if (batch == 0u || batch > 16u) {
        err = "moe_plan_route_batch requires 1 <= batch <= 16";
        return false;
    }
    moe_plan_route_batch_kernel<<<1u, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        router_ids_dev, router_weights_dev, layer_expert_to_slot_dev, cache_base_dev, slot_bytes, batch,
        out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev, out_pair_tok_dev, out_pair_w_dev,
        out_num_unique_hits_dev);
    return check_cuda("moe_plan_route_batch", err);
}

bool moe_router_top8_and_plan_batch(const float* logits_dev,
                                    int32_t* ids_dev,
                                    float* weights_dev,
                                    const int32_t* layer_expert_to_slot_dev,
                                    const uint8_t* cache_base,
                                    uint64_t slot_bytes,
                                    uint32_t batch,
                                    const uint8_t** out_unique_slots_dev,
                                    uint32_t* out_unique_off_dev,
                                    uint32_t* out_unique_cnt_dev,
                                    uint32_t* out_pair_tok_dev,
                                    float* out_pair_w_dev,
                                    uint32_t* out_num_unique_hits_dev,
                                    void* stream,
                                    std::string& err,
                                    bool pack_weights_after_ids) {
    if (batch == 0u || batch > 16u) {
        err = "moe_router_top8_and_plan_batch requires 1 <= batch <= 16";
        return false;
    }
    return ::extensa::pdl_launch("moe_router_top8_and_plan_batch", err, moe_router_top8_and_plan_batch_kernel,
                                 dim3(1u), dim3(256u), 0, static_cast<cudaStream_t>(stream),
                                 logits_dev, ids_dev, weights_dev, layer_expert_to_slot_dev,
                                 cache_base, slot_bytes, batch,
                                 out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
                                 out_pair_tok_dev, out_pair_w_dev, out_num_unique_hits_dev,
                                 pack_weights_after_ids);
}

}  // namespace extensa::ops
