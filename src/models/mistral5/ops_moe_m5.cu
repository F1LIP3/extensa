// Module: Mistral 5 MoE router (score/logit bias space, deterministic top-K), Clamped ReLU^2,
// general-E (E=512+) grouped routing plan builder, and Latent-Shortcut epilogue
// (GPU + optional CPU latent sum -> post-expert RMSNorm(latent_dim) -> up_proj + shared_experts).

#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::ops {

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

// Clamped ReLU^2 in strict FP32: y = (max(0, c * tanh(x / c)))^2, range [0, c^2].
__device__ __forceinline__ float clamped_relu2_scalar(float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float t = tanhf(x * inv_clamp_scale);
    const float y = fminf(fmaxf(0.0f, clamp_scale * t), clamp_scale);
    return y * y;
}

// Order-preserving monotonic uint64 key: larger float wins; ties broken strictly by lowest expert_id.
__device__ __forceinline__ uint64_t make_router_order_key(float key, uint32_t expert_id, uint32_t num_experts) {
    if (isnan(key)) key = -FLT_MAX;
    if (key == 0.0f) key = 0.0f;  // canonicalize -0.0f and +0.0f so lowest index wins ties
    const uint32_t bits = __float_as_uint(key);
    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ordered) << 32) | static_cast<uint64_t>(num_experts - 1u - expert_id);
}

__device__ __forceinline__ float2 bf16x2_to_f32x2(uint32_t pair) {
    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pair);
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    const __nv_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// =============================================================================
// 1. Clamped ReLU^2 Kernels
// =============================================================================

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

// =============================================================================
// 2. BF16 Linear Projection (W[out_dim, in_dim] @ x[batch, in_dim] + optional add)
//    Used by both FP32 Router (W_gate @ x) and Latent Up/Down Proj (+ shared_out).
//    Reuses each BF16 weight load across up to 8 tokens per pass in strict FP32!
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
        const uint32_t n_u4 = in_dim >> 3;  // 8 BF16 weights per uint4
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
// 3. Mistral 5 Deterministic Top-K Router Kernel
//    1 block of 256 threads per token; dynamic SMEM holds E floats (sigmoid scores)
//    + E uint64_t (order keys with lowest-index tie-break).
// =============================================================================

template <bool ScoreSpace>
__global__ void __launch_bounds__(256)
router_topk_m5_kernel(const float* __restrict__ logits_f32,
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
            s_keys[best_id] = 0ull;  // mark selected so remaining iterations ignore it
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

// Fused GPU slot resolve + optional SMEM small-B unique-expert route grouping (0 extra launches!).
// Volatile accesses on expert_slots/mailbox/control bypass L1 so updates written by the copy engine
// become visible immediately.
// When GroupRoutes=false (legacy moe_resolve_slots_m5), launches with 1 thread and resolves slot_table[0..total_pairs).
// When GroupRoutes=true (moe_resolve_and_group_slots_m5), launches with 128 threads:
//   1. Publishes all total_pairs IDs to host-mapped mailbox in parallel so host DMA starts immediately.
//   2. Builds exact deterministic unique-expert grouping in SMEM (direct map for E<=1024, open-address hash
//      table otherwise) and writes pair_tok, pair_w, and pair_pos (for zero-atomic router-order reduce).
//   3. Waits in parallel across unique experts for VRAM residency and outputs unique_slots/off/cnt/num_unique.
template <bool GroupRoutes>
__global__ void __launch_bounds__(GroupRoutes ? 128 : 1)
resolve_slots_m5_kernel(const int32_t* __restrict__ topk_ids,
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
        const uint32_t total_pairs = top_k;  // legacy caller passes total_pairs in top_k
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

    // 1. Publish routed expert IDs to host-mapped mailbox immediately so host DMA overlaps SMEM dedup.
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

    // 2. Deterministic SMEM hash/dedup in first-seen router order (0 collisions for E<=1024).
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
                // Out-of-range expert ID gets its own entry resolved to fallback.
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

    // 3. Scatter grouped pair metadata in parallel (overlapped with host cold-miss handling).
    for (uint32_t j = tid; j < total_pairs; j += 128u) {
        const uint32_t u = s_pair_u[j];
        const uint32_t dst = s_unique_off[u] + s_pair_rank[j];
        out_pair_tok[dst] = j / top_k;
        if (out_pair_w && topk_weights) out_pair_w[dst] = topk_weights[j];
        if (out_pair_pos) out_pair_pos[j] = dst;
    }

    // 4. Wait in parallel across unique experts for VRAM residency (copy engine updates dev_slots_).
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
// 4. General-E (E=512+) GPU Grouped Routing Plan Builder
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

// Single-CTA prefix scan + compaction over all E experts (supports arbitrary E, e.g. 512).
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
// 5. Fused Latent Partial Sum + Post-Expert RMSNorm(latent_dim, eps)
//    y_lat = gpu_latent + (cpu_latent ? cpu_latent : 0)
//    y_norm = RMSNorm(y_lat, routed_expert_norm, eps)
// =============================================================================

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

    // Fast single-pass register path when latent_dim <= 2048 (covers both Nano 768 and Flash 1536!).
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

bool router_gate_gemv_bf16_f32(const uint16_t* w_gate_bf16_dev,
                               const float* x_f32_dev,
                               float* logits_f32_dev,
                               uint32_t batch,
                               uint32_t num_experts,
                               uint32_t dim,
                               void* stream,
                               std::string& err,
                               extensa::ops::BlasContext* blas,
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
    const dim3 grid((num_experts + 7u) >> 3, (batch + 7u) >> 3);
    const dim3 block(32u, 8u);
    linear_bf16_f32_batch_kernel<false><<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        w_gate_bf16_dev, x_f32_dev, nullptr, logits_f32_dev, batch, num_experts, dim);
    return check_cuda("router_gate_gemv_bf16_f32", err);
}

bool router_gate_gemm_bf16_f32(extensa::ops::BlasContext& blas,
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

bool router_gate_gemm_bf16_raw_f32(extensa::ops::BlasContext& blas,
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

bool router_topk_m5(const float* logits_f32_dev,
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
        err = "router_topk_m5 requires 1 <= top_k <= min(32, num_experts)";
        return false;
    }
    if (num_experts > 4096u) {
        err = "router_topk_m5 supports num_experts <= 4096";
        return false;
    }
    const size_t smem_bytes = static_cast<size_t>(num_experts) * (sizeof(uint64_t) + sizeof(float));
    auto cs = static_cast<cudaStream_t>(stream);
    if (bias_space == RouterBiasSpace::Score) {
        router_topk_m5_kernel<true><<<batch, 256u, smem_bytes, cs>>>(
            logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
            num_experts, top_k, routed_scale);
    } else {
        router_topk_m5_kernel<false><<<batch, 256u, smem_bytes, cs>>>(
            logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
            num_experts, top_k, routed_scale);
    }
    return check_cuda("router_topk_m5_kernel", err);
}

bool router_gemv_topk_m5(const uint16_t* w_gate_bf16_dev,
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
                         extensa::ops::BlasContext* blas,
                         uint16_t* x_bf16_scratch_dev) {
    if (!router_gate_gemv_bf16_f32(w_gate_bf16_dev, x_f32_dev, logits_f32_dev,
                                   batch, num_experts, dim, stream, err, blas, x_bf16_scratch_dev)) {
        return false;
    }
    return router_topk_m5(logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
                          batch, num_experts, top_k, bias_space, routed_scale, stream, err);
}

bool router_gemm_topk_m5(extensa::ops::BlasContext& blas,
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
    return router_topk_m5(logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
                          batch, num_experts, top_k, bias_space, routed_scale, stream, err);
}

bool moe_resolve_slots_m5(const int32_t* topk_ids_dev,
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
        err = "moe_resolve_slots_m5 requires 1 <= top_k < mailbox words";
        return false;
    }
    resolve_slots_m5_kernel<false><<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
        topk_ids_dev, nullptr, expert_slots_dev, slot_table_dev, mailbox_mapped, control_mapped, fallback_slot_dev,
        1u, top_k, num_experts, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    return check_cuda("moe_resolve_slots_m5", err);
}

bool moe_resolve_and_group_slots_m5(const int32_t* topk_ids_dev,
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
        err = "moe_resolve_and_group_slots_m5 requires 1 <= batch * top_k <= min(kMaxSmallGroupPairs, kRouteMailboxWords - 1)";
        return false;
    }
    resolve_slots_m5_kernel<true><<<1, 128u, 0, static_cast<cudaStream_t>(stream)>>>(
        topk_ids_dev, topk_weights_dev, expert_slots_dev, out_slot_table_dev, mailbox_mapped, control_mapped,
        fallback_slot_dev, batch, top_k, num_experts, out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
        out_pair_tok_dev, out_pair_w_dev, out_pair_pos_dev, out_num_unique_dev);
    return check_cuda("moe_resolve_and_group_slots_m5", err);
}

uint64_t routing_plan_scratch_bytes(uint32_t /*total_pairs*/, uint32_t num_experts) {
    return align256(static_cast<uint64_t>(num_experts) * sizeof(uint32_t)) * 2ull;
}

bool moe_build_routing_plan_m5(const int32_t* topk_ids_dev,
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
                err = std::string("moe_build_routing_plan_m5 memset: ") + cudaGetErrorString(e);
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
        err = std::string("moe_build_routing_plan_m5 memset expert_cnt: ") + cudaGetErrorString(e);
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

bool moe_latent_sum_rmsnorm_m5(const float* gpu_latent_dev,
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
        err = "moe_latent_sum_rmsnorm_m5 requires latent_dim > 0";
        return false;
    }
    if ((norm_weight_f32_dev == nullptr) == (norm_weight_bf16_dev == nullptr)) {
        err = "moe_latent_sum_rmsnorm_m5 requires exactly one of norm_weight_f32_dev or norm_weight_bf16_dev";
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

bool moe_up_proj_add_shared_m5(const uint16_t* w_up_bf16_dev,
                               const float* y_norm_dev,
                               const float* shared_out_dev,
                               float* out_dev,
                               uint32_t batch,
                               uint32_t out_dim,
                               uint32_t in_dim,
                               void* stream,
                               std::string& err) {
    if (batch == 0u || out_dim == 0u) return true;
    if (in_dim == 0u) {
        err = "moe_up_proj_add_shared_m5 requires in_dim > 0";
        return false;
    }
    const dim3 grid((out_dim + 7u) >> 3, (batch + 7u) >> 3);
    const dim3 block(32u, 8u);
    auto cs = static_cast<cudaStream_t>(stream);
    if (shared_out_dev != nullptr) {
        linear_bf16_f32_batch_kernel<true><<<grid, block, 0, cs>>>(
            w_up_bf16_dev, y_norm_dev, shared_out_dev, out_dev, batch, out_dim, in_dim);
    } else {
        linear_bf16_f32_batch_kernel<false><<<grid, block, 0, cs>>>(
            w_up_bf16_dev, y_norm_dev, nullptr, out_dev, batch, out_dim, in_dim);
    }
    return check_cuda("moe_up_proj_add_shared_m5", err);
}

bool moe_latent_epilogue_m5(const float* gpu_latent_dev,
                            const float* cpu_latent_dev,
                            const float* norm_weight_f32_dev,
                            const uint16_t* norm_weight_bf16_dev,
                            const uint16_t* w_up_bf16_dev,
                            const float* shared_out_dev,
                            float* y_norm_scratch_dev,
                            float* out_dev,
                            uint32_t batch,
                            uint32_t latent_dim,
                            uint32_t model_dim,
                            float eps,
                            void* stream,
                            std::string& err) {
    if (!moe_latent_sum_rmsnorm_m5(gpu_latent_dev, cpu_latent_dev,
                                   norm_weight_f32_dev, norm_weight_bf16_dev,
                                   y_norm_scratch_dev, batch, latent_dim, eps, stream, err)) {
        return false;
    }
    return moe_up_proj_add_shared_m5(w_up_bf16_dev, y_norm_scratch_dev, shared_out_dev,
                                     out_dev, batch, model_dim, latent_dim, stream, err);
}

}  // namespace extensa::models::mistral5::ops
