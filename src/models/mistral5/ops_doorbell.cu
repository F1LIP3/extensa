// Doorbell-gated hybrid CUDA graph kernels (`moeg` + `AheadArg`) for Mistral 5:
//   - moe_router_and_plan_e512: fused E<=1024 normalized-sigmoid top-K router, deterministic
//     VRAM-hit grouped plan builder, conditional latent_in copy, and system-release publish.
//   - moe_sum_rmsnorm_doorbell: ld.acquire.sys host-doorbell wait with %globaltimer timeout guard,
//     sharded single-pass VRAM-only AheadArg L2 prefetch, NaN-safe zero-hit guard, and fused
//     gpu + cpu latent RMSNorm (bit-identical to moe_latent_sum_rmsnorm).
// Targets: sm_61, sm_75, sm_86, sm_89, sm_120a (0 STACK / 0 LOCAL spills).

#include "extensa/models/mistral5/ops_doorbell.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace extensa::models::mistral5::kernels {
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

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, v, off, 32);
        if (other > v) v = other;
    }
    return v;
}

// Overflow-safe FP32 sigmoid (identical to src/ops/moe_routing.cu).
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

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b));
}

// SM-frequency-invariant wall-clock nanosecond timer (PTX ISA 3.1+, sm_61..sm_120a).
__device__ __forceinline__ uint64_t read_global_timer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t sys_load_acquire_u32(const uint32_t* ptr) {
#if __CUDA_ARCH__ >= 700
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    const uint32_t v = __ldcv(ptr);
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ void sys_store_release_u32(uint32_t* ptr, uint32_t val) {
#if __CUDA_ARCH__ >= 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
    __threadfence_system();
#endif
}

__device__ __forceinline__ void device_spin_backoff_ns(uint32_t ns) {
#if __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(ns));
#else
    (void)ns;
#endif
}

// =============================================================================
// 1. Fused E<=1024 Top-K Router + GPU-Hit Plan Builder + Doorbell Publisher
// =============================================================================

template <bool ScoreSpace>
__global__ void __launch_bounds__(256)
moe_router_and_plan_e512_kernel(const float* __restrict__ logits_f32,
                                const float* __restrict__ bias_f32,
                                const uint8_t* const* __restrict__ expert_slots_layer,
                                const float* __restrict__ latent_dev,
                                const uint32_t* __restrict__ step_gen_dev,
                                uint8_t* __restrict__ mail_slot_dev,
                                DoorbellSlotLayout layout,
                                uint32_t batch,
                                uint32_t num_experts,
                                uint32_t top_k,
                                uint32_t latent_dim,
                                float routed_scale,
                                int32_t* __restrict__ topk_ids,
                                float* __restrict__ topk_weights,
                                const uint8_t** __restrict__ out_unique_slots,
                                uint32_t* __restrict__ out_unique_off,
                                uint32_t* __restrict__ out_unique_cnt,
                                uint32_t* __restrict__ out_pair_tok,
                                uint32_t* __restrict__ out_pair_pos,
                                float* __restrict__ out_hit_weights,
                                uint32_t* __restrict__ out_num_unique_hits,
                                uint32_t* __restrict__ out_has_miss,
                                uint32_t* __restrict__ out_has_gpu_hits) {
    if (batch == 0u) return;

    __shared__ uint64_t s_keys[kDoorbellMaxExperts];
    __shared__ float s_scores[kDoorbellMaxExperts];
    __shared__ uint64_t s_warp_max[8];
    __shared__ int32_t s_ids[kDoorbellMaxPairs];
    __shared__ float s_w[kDoorbellMaxPairs];
    __shared__ uint32_t s_expert_cnt[kDoorbellMaxExperts];
    __shared__ uint32_t s_expert_off[kDoorbellMaxExperts];
    __shared__ uint32_t s_expert_u[kDoorbellMaxExperts];
    __shared__ uint32_t s_miss_pairs;
    __shared__ uint32_t s_num_u;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t total_pairs = batch * top_k;

    for (uint32_t e = tid; e < num_experts; e += 256u) {
        s_expert_cnt[e] = 0u;
    }

    // Phase 1: Exact normalized-sigmoid top-K selection per token row (bit-identical to moe_routing.cu).
    for (uint32_t tok = 0u; tok < batch; ++tok) {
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

        const uint32_t row_base = tok * top_k;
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
                s_ids[row_base + k] = static_cast<int32_t>(best_id);
                s_w[row_base + k] = s_scores[best_id];
                s_keys[best_id] = 0ull;
            }
            __syncthreads();
        }

        if (tid == 0u) {
            float denom = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                denom += s_w[row_base + k];
            }
            const float norm_scale = routed_scale / (denom + 1e-20f);
            for (uint32_t k = 0u; k < top_k; ++k) {
                s_w[row_base + k] *= norm_scale;
            }
        }
        __syncthreads();
    }

    // Phase 2: Build deterministic GPU-hit grouped routing plan in ascending expert-ID order.
    if (tid == 0u) {
        uint32_t miss_cnt = 0u;
        for (uint32_t p = 0u; p < total_pairs; ++p) {
            const uint32_t eid = static_cast<uint32_t>(s_ids[p]);
            if (eid < num_experts && expert_slots_layer[eid] != nullptr) {
                ++s_expert_cnt[eid];
            } else {
                ++miss_cnt;
            }
        }

        uint32_t u_cnt = 0u;
        uint32_t run_off = 0u;
        for (uint32_t e = 0u; e < num_experts; ++e) {
            const uint32_t c = s_expert_cnt[e];
            if (c > 0u) {
                s_expert_u[e] = u_cnt;
                s_expert_off[e] = run_off;
                out_unique_slots[u_cnt] = expert_slots_layer[e];
                out_unique_off[u_cnt] = run_off;
                out_unique_cnt[u_cnt] = c;
                run_off += c;
                ++u_cnt;
            } else {
                s_expert_u[e] = 0xFFFFFFFFu;
                s_expert_off[e] = 0u;
            }
        }

        for (uint32_t p = 0u; p < total_pairs; ++p) {
            const uint32_t eid = static_cast<uint32_t>(s_ids[p]);
            if (eid < num_experts && s_expert_u[eid] != 0xFFFFFFFFu) {
                const uint32_t dst = s_expert_off[eid]++;
                out_pair_tok[dst] = p / top_k;
                out_pair_pos[p] = dst;
                out_hit_weights[p] = s_w[p];
            } else {
                out_pair_pos[p] = 0u;
                out_hit_weights[p] = 0.0f;
            }
        }

        *out_num_unique_hits = u_cnt;
        *out_has_miss = (miss_cnt > 0u) ? 1u : 0u;
        *out_has_gpu_hits = (u_cnt > 0u) ? 1u : 0u;
        s_miss_pairs = miss_cnt;
        s_num_u = u_cnt;
    }
    __syncthreads();

    // Phase 3: Write device router outputs + host-mapped doorbell payload.
    auto* mail_ids = reinterpret_cast<int32_t*>(mail_slot_dev + layout.off_ids);
    auto* mail_w = reinterpret_cast<float*>(mail_slot_dev + layout.off_weights);
    for (uint32_t p = tid; p < total_pairs; p += 256u) {
        const int32_t eid = s_ids[p];
        const float w = s_w[p];
        if (topk_ids) topk_ids[p] = eid;
        if (topk_weights) topk_weights[p] = w;
        mail_ids[p] = eid;
        mail_w[p] = w;
    }

    // Copy latent_dev -> host-mapped latent_in ONLY when misses exist (0 PCIe traffic on 100%-hit layers).
    if (s_miss_pairs > 0u && latent_dev != nullptr) {
        const uint32_t total_f32 = batch * latent_dim;
        auto* dst_f32 = reinterpret_cast<float*>(mail_slot_dev + layout.off_latent_in);
        if ((total_f32 & 3u) == 0u) {
            const uint32_t total_f4 = total_f32 >> 2;
            const auto* src4 = reinterpret_cast<const float4*>(latent_dev);
            auto* dst4 = reinterpret_cast<float4*>(dst_f32);
            for (uint32_t i = tid; i < total_f4; i += 256u) {
                dst4[i] = src4[i];
            }
        } else {
            for (uint32_t i = tid; i < total_f32; i += 256u) {
                dst_f32[i] = latent_dev[i];
            }
        }
    }
    __syncthreads();

    // Phase 4: Publish header metadata and release-store route_seq = step_gen to wake host pump.
    if (tid == 0u) {
        auto* hdr = reinterpret_cast<DoorbellRouteHeader*>(mail_slot_dev + layout.off_route_hdr);
        hdr->batch_rows = batch;
        hdr->miss_pair_count = s_miss_pairs;
        hdr->gpu_unique_count = s_num_u;
        const uint32_t gen = step_gen_dev ? *step_gen_dev : 1u;
        sys_store_release_u32(&hdr->route_seq, gen);
    }
}

// =============================================================================
// 2. Doorbell-Gated Latent Sum + RMSNorm with %globaltimer Timeout & AheadArg
// =============================================================================

template <bool Bf16Weight>
__global__ void __launch_bounds__(256)
moe_sum_rmsnorm_doorbell_kernel(const float* __restrict__ gpu_latent,
                                const float* __restrict__ cpu_latent_mapped,
                                const float* __restrict__ w_f32,
                                const uint16_t* __restrict__ w_bf16,
                                float* __restrict__ y_norm,
                                const uint32_t* __restrict__ bell_mapped,
                                DoorbellControl* __restrict__ ctrl_mapped,
                                const uint32_t* __restrict__ step_gen_dev,
                                const uint32_t* __restrict__ has_miss_dev,
                                const uint32_t* __restrict__ has_gpu_hits_dev,
                                const uint8_t* __restrict__ ahead_ptr,
                                uint32_t ahead_bytes,
                                uint32_t layer_idx,
                                uint32_t latent_dim,
                                float eps,
                                uint64_t timeout_ns) {
    if (latent_dim == 0u) return;

    const uint32_t tok = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_use_cpu;
    __shared__ uint32_t s_use_gpu;
    __shared__ uint32_t s_need_prefetch;
    __shared__ float s_warp[8];

    if (tid == 0u) {
        const uint32_t has_miss = has_miss_dev ? *has_miss_dev : 1u;
        const uint32_t has_gpu = has_gpu_hits_dev ? *has_gpu_hits_dev : 1u;
        s_use_gpu = (has_gpu != 0u) ? 1u : 0u;
        s_use_cpu = 0u;
        s_need_prefetch = 0u;

        if (has_miss != 0u && bell_mapped != nullptr && ctrl_mapped != nullptr) {
            const uint32_t want_gen = step_gen_dev ? *step_gen_dev : 1u;
            const uint32_t ab = sys_load_acquire_u32(&ctrl_mapped->host_abort);
            const uint32_t to = sys_load_acquire_u32(&ctrl_mapped->gpu_timeout);
            if (ab == 0u && to == 0u) {
                if (sys_load_acquire_u32(bell_mapped) == want_gen) {
                    s_use_cpu = 1u;
                } else {
                    s_need_prefetch = 1u;
                }
            }
        }
    }
    __syncthreads();

    // If CPU is still running on a miss layer, issue ONE sharded VRAM-only L2 prefetch pass
    // across CTAs before thread 0 finishes polling the doorbell (0 GDDR7 power loop burn).
    if (s_need_prefetch != 0u) {
#if __CUDA_ARCH__ >= 750
        if (ahead_ptr != nullptr && ahead_bytes > 0u) {
            const uint32_t capped =
                (ahead_bytes > kDoorbellMaxAheadBytes) ? kDoorbellMaxAheadBytes : ahead_bytes;
            const uint32_t stride = gridDim.x * 256u * 128u;
            const uint32_t base_off = (blockIdx.x * 256u + tid) * 128u;
            for (uint32_t off = base_off; off < capped; off += stride) {
                const uint8_t* p = ahead_ptr + off;
                asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
            }
        }
#else
        (void)ahead_ptr;
        (void)ahead_bytes;
#endif

        if (tid == 0u) {
            const uint32_t want_gen = step_gen_dev ? *step_gen_dev : 1u;
            const uint64_t t0 = read_global_timer_ns();
            bool ready = false;
            bool local_timeout = false;

            while (true) {
                if (sys_load_acquire_u32(bell_mapped) == want_gen) {
                    ready = true;
                    break;
                }
                if (sys_load_acquire_u32(&ctrl_mapped->host_abort) != 0u ||
                    sys_load_acquire_u32(&ctrl_mapped->gpu_timeout) != 0u) {
                    break;
                }
                if ((read_global_timer_ns() - t0) > timeout_ns) {
                    local_timeout = true;
                    ctrl_mapped->timeout_layer = layer_idx;
                    sys_store_release_u32(&ctrl_mapped->gpu_timeout, 1u);
                    break;
                }
                device_spin_backoff_ns(256u);
            }

            // Re-check gpu_timeout & host_abort in EVERY CTA after exiting the spin loop so no
            // CTA reads partial/stale y_cpu if another CTA timed out concurrently with host arrival.
            const uint32_t final_to = sys_load_acquire_u32(&ctrl_mapped->gpu_timeout);
            const uint32_t final_ab = sys_load_acquire_u32(&ctrl_mapped->host_abort);
            s_use_cpu = (ready && !local_timeout && final_to == 0u && final_ab == 0u) ? 1u : 0u;
        }
        __syncthreads();
    }

    const bool use_gpu = (s_use_gpu != 0u) && (gpu_latent != nullptr);
    const bool use_cpu = (s_use_cpu != 0u) && (cpu_latent_mapped != nullptr);

    const size_t row_off = static_cast<size_t>(tok) * latent_dim;
    const float* g_row = use_gpu ? (gpu_latent + row_off) : nullptr;
    const float* c_row = use_cpu ? (cpu_latent_mapped + row_off) : nullptr;
    float* out_row = y_norm + row_off;

    // Fast single-pass register path when latent_dim <= 2048 (768 = 3 iter, 0 spills, bit-exact).
    if (latent_dim <= 2048u) {
        float vals[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t i = tid + static_cast<uint32_t>(k) * 256u;
            float v = 0.0f;
            if (i < latent_dim) {
                if (use_gpu) v = g_row[i];
                if (use_cpu) v += __ldcv(c_row + i);
                ss = fmaf(v, v, ss);
            }
            vals[k] = v;
        }
        ss = warp_sum_f32(ss);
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
    float ss = 0.0f;
    for (uint32_t i = tid; i < latent_dim; i += 256u) {
        float v = use_gpu ? g_row[i] : 0.0f;
        if (use_cpu) v += __ldcv(c_row + i);
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_f32(ss);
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
        float v = use_gpu ? g_row[i] : 0.0f;
        if (use_cpu) v += __ldcv(c_row + i);
        const float gamma = Bf16Weight ? bf16_to_f32(w_bf16[i]) : w_f32[i];
        out_row[i] = v * inv_rms * gamma;
    }
}

__global__ void __launch_bounds__(1) doorbell_noop_warmup_kernel() {}

}  // namespace

bool doorbell_stream_is_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &status);
    return e == cudaSuccess && status != cudaStreamCaptureStatusNone;
}

bool doorbell_flush_stream(void* stream, std::string& err) {
    const cudaError_t e = cudaStreamQuery(static_cast<cudaStream_t>(stream));
    if (e == cudaSuccess || e == cudaErrorNotReady) return true;
    err = std::string("doorbell_flush_stream: ") + cudaGetErrorString(e);
    return false;
}

bool doorbell_warmup_kernels(void* stream, std::string& err) {
    auto cs = static_cast<cudaStream_t>(stream);
    // Warm up module loading for all doorbell templates with batch=0 / 0-wait no-op launches
    // so CUDA lazy module sync can NEVER collide with an active doorbell waiter.
    doorbell_noop_warmup_kernel<<<1u, 1u, 0, cs>>>();
    if (!check_cuda("doorbell_noop_warmup_kernel", err)) return false;
    const DoorbellSlotLayout empty_lay{};
    moe_router_and_plan_e512_kernel<true><<<1u, 256u, 0, cs>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, empty_lay,
        0u, 0u, 0u, 0u, 1.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    if (!check_cuda("doorbell_warmup_router_score", err)) return false;
    moe_router_and_plan_e512_kernel<false><<<1u, 256u, 0, cs>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, empty_lay,
        0u, 0u, 0u, 0u, 1.0f, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    if (!check_cuda("doorbell_warmup_router_logit", err)) return false;
    // Touch both RMSNorm weight templates (dim=0 exits cleanly with 0 memory dereferences).
    moe_sum_rmsnorm_doorbell_kernel<true><<<1u, 256u, 0, cs>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, 0u, 0u, 0u, 1e-5f, 1000ull);
    if (!check_cuda("doorbell_warmup_sum_bf16", err)) return false;
    moe_sum_rmsnorm_doorbell_kernel<false><<<1u, 256u, 0, cs>>>(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, 0u, 0u, 0u, 1e-5f, 1000ull);
    if (!check_cuda("doorbell_warmup_sum_f32", err)) return false;
    return cuda_stream_sync(stream, err);
}

bool moe_router_and_plan_e512(const float* logits_f32_dev,
                              const float* bias_f32_dev,
                              const uint8_t* const* expert_slots_layer_dev,
                              const float* latent_dev,
                              const uint32_t* step_gen_dev,
                              uint8_t* mail_slot_mapped_dev,
                              const DoorbellSlotLayout& slot_layout,
                              uint32_t batch,
                              uint32_t num_experts,
                              uint32_t top_k,
                              uint32_t latent_dim,
                              bool score_space,
                              float routed_scale,
                              int32_t* topk_ids_dev,
                              float* topk_weights_dev,
                              const uint8_t** out_unique_slots_dev,
                              uint32_t* out_unique_off_dev,
                              uint32_t* out_unique_cnt_dev,
                              uint32_t* out_pair_tok_dev,
                              uint32_t* out_pair_pos_dev,
                              float* out_hit_weights_dev,
                              uint32_t* out_num_unique_hits_dev,
                              uint32_t* out_has_miss_dev,
                              uint32_t* out_has_gpu_hits_dev,
                              void* stream,
                              std::string& err) {
    if (batch == 0u) return true;
    if (batch > kDoorbellMaxBatch || batch > slot_layout.max_batch ||
        num_experts == 0u || num_experts > kDoorbellMaxExperts ||
        top_k == 0u || top_k > kDoorbellMaxTopK || top_k > num_experts || top_k > slot_layout.top_k ||
        batch * top_k > kDoorbellMaxPairs || latent_dim == 0u || latent_dim > slot_layout.latent_dim) {
        err = "moe_router_and_plan_e512: invalid dimensions or exceeds doorbell slot capacity";
        return false;
    }
    if (!logits_f32_dev || !expert_slots_layer_dev || !mail_slot_mapped_dev ||
        !out_unique_slots_dev || !out_unique_off_dev || !out_unique_cnt_dev ||
        !out_pair_tok_dev || !out_pair_pos_dev || !out_hit_weights_dev ||
        !out_num_unique_hits_dev || !out_has_miss_dev || !out_has_gpu_hits_dev) {
        err = "moe_router_and_plan_e512: null device pointer";
        return false;
    }
    auto cs = static_cast<cudaStream_t>(stream);
    if (score_space) {
        moe_router_and_plan_e512_kernel<true><<<1u, 256u, 0, cs>>>(
            logits_f32_dev, bias_f32_dev, expert_slots_layer_dev, latent_dev, step_gen_dev,
            mail_slot_mapped_dev, slot_layout, batch, num_experts, top_k, latent_dim, routed_scale,
            topk_ids_dev, topk_weights_dev, out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
            out_pair_tok_dev, out_pair_pos_dev, out_hit_weights_dev, out_num_unique_hits_dev,
            out_has_miss_dev, out_has_gpu_hits_dev);
    } else {
        moe_router_and_plan_e512_kernel<false><<<1u, 256u, 0, cs>>>(
            logits_f32_dev, bias_f32_dev, expert_slots_layer_dev, latent_dev, step_gen_dev,
            mail_slot_mapped_dev, slot_layout, batch, num_experts, top_k, latent_dim, routed_scale,
            topk_ids_dev, topk_weights_dev, out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
            out_pair_tok_dev, out_pair_pos_dev, out_hit_weights_dev, out_num_unique_hits_dev,
            out_has_miss_dev, out_has_gpu_hits_dev);
    }
    return check_cuda("moe_router_and_plan_e512", err);
}

bool moe_sum_rmsnorm_doorbell(const float* gpu_latent_dev,
                              const float* cpu_latent_mapped_dev,
                              const float* norm_weight_f32_dev,
                              const uint16_t* norm_weight_bf16_dev,
                              float* y_norm_dev,
                              const uint32_t* bell_mapped_dev,
                              DoorbellControl* ctrl_mapped_dev,
                              const uint32_t* step_gen_dev,
                              const uint32_t* has_miss_dev,
                              const uint32_t* has_gpu_hits_dev,
                              DoorbellAheadArg ahead,
                              uint32_t layer_idx,
                              uint32_t batch,
                              uint32_t latent_dim,
                              float eps,
                              uint64_t timeout_us,
                              void* stream,
                              std::string& err) {
    if (batch == 0u) return true;
    if (latent_dim == 0u || !y_norm_dev) {
        err = "moe_sum_rmsnorm_doorbell: invalid latent_dim or null output";
        return false;
    }
    if ((norm_weight_f32_dev == nullptr) == (norm_weight_bf16_dev == nullptr)) {
        err = "moe_sum_rmsnorm_doorbell: requires exactly one of norm_weight_f32_dev or norm_weight_bf16_dev";
        return false;
    }
    const uint64_t timeout_ns = (timeout_us > 0ull ? timeout_us : kDoorbellDefaultTimeoutUs) * 1000ull;
    const uint32_t ahead_bytes = std::min<uint32_t>(ahead.bytes, kDoorbellMaxAheadBytes);
    auto cs = static_cast<cudaStream_t>(stream);
    if (norm_weight_bf16_dev != nullptr) {
        moe_sum_rmsnorm_doorbell_kernel<true><<<batch, 256u, 0, cs>>>(
            gpu_latent_dev, cpu_latent_mapped_dev, nullptr, norm_weight_bf16_dev, y_norm_dev,
            bell_mapped_dev, ctrl_mapped_dev, step_gen_dev, has_miss_dev, has_gpu_hits_dev,
            ahead.ptr, ahead_bytes, layer_idx, latent_dim, eps, timeout_ns);
    } else {
        moe_sum_rmsnorm_doorbell_kernel<false><<<batch, 256u, 0, cs>>>(
            gpu_latent_dev, cpu_latent_mapped_dev, norm_weight_f32_dev, nullptr, y_norm_dev,
            bell_mapped_dev, ctrl_mapped_dev, step_gen_dev, has_miss_dev, has_gpu_hits_dev,
            ahead.ptr, ahead_bytes, layer_idx, latent_dim, eps, timeout_ns);
    }
    return check_cuda("moe_sum_rmsnorm_doorbell", err);
}

// =============================================================================
// 3. DoorbellGraphState Lifecycle & Step-Gen Ring
// =============================================================================

bool DoorbellGraphState::init_doorbell(uint32_t num_layers,
                                       uint32_t max_batch,
                                       uint32_t top_k,
                                       uint32_t latent_dim,
                                       void* warmup_stream,
                                       std::string& err) {
    if (num_layers == 0u || max_batch == 0u || top_k == 0u || latent_dim == 0u) {
        err = "DoorbellGraphState::init_doorbell: zero dimension";
        return false;
    }
    const uint32_t clamped_b = std::min<uint32_t>(max_batch, kDoorbellMaxBatch);
    layout_ = DoorbellSlotLayout::compute(clamped_b, top_k, latent_dim);
    num_layers_ = num_layers;

    void* hc = nullptr;
    void* dc = nullptr;
    if (!cuda_alloc_pinned_mapped(hc, dc, sizeof(DoorbellControl), err)) return false;
    h_ctrl_ = static_cast<DoorbellControl*>(hc);
    d_ctrl_ = static_cast<DoorbellControl*>(dc);
    *h_ctrl_ = DoorbellControl{};

    const uint64_t slots_bytes = static_cast<uint64_t>(num_layers) * layout_.slot_stride_bytes;
    void* hs = nullptr;
    void* ds = nullptr;
    if (!cuda_alloc_pinned_mapped(hs, ds, slots_bytes, err)) {
        release();
        return false;
    }
    h_slots_ = static_cast<uint8_t*>(hs);
    d_slots_ = static_cast<uint8_t*>(ds);
    std::memset(h_slots_, 0, static_cast<size_t>(slots_bytes));

    const uint64_t pairs_bytes = align_up(static_cast<uint64_t>(clamped_b) * top_k * sizeof(float), 256ull);
    const uint64_t flags_bytes = align_up(static_cast<uint64_t>(num_layers) * sizeof(uint32_t), 256ull);
    const uint64_t dev_bytes = 256ull + 2ull * flags_bytes + pairs_bytes;
    if (!dev_arena_.init(dev_bytes, err)) {
        release();
        return false;
    }
    d_step_gen_ = static_cast<uint32_t*>(dev_arena_.alloc(sizeof(uint32_t), 256));
    d_has_miss_ = static_cast<uint32_t*>(dev_arena_.alloc(static_cast<uint64_t>(num_layers) * sizeof(uint32_t), 256));
    d_has_gpu_hits_ = static_cast<uint32_t*>(dev_arena_.alloc(static_cast<uint64_t>(num_layers) * sizeof(uint32_t), 256));
    d_hit_weights_ = static_cast<float*>(dev_arena_.alloc(static_cast<uint64_t>(clamped_b) * top_k * sizeof(float), 256));

    void* hg = nullptr;
    if (!cuda_alloc_pinned_small(hg, kGenRingSlots * 64ull, err)) {
        release();
        return false;
    }
    h_gen_ring_ = static_cast<uint32_t*>(hg);
    std::memset(h_gen_ring_, 0, kGenRingSlots * 64ull);
    for (size_t i = 0u; i < kGenRingSlots; ++i) {
        if (!cuda_event_create_disable_timing(gen_events_[i], err)) {
            release();
            return false;
        }
        gen_recorded_[i] = false;
    }
    gen_ring_idx_ = 0u;
    next_gen_ = 1u;

    if (warmup_stream != nullptr && !doorbell_warmup_kernels(warmup_stream, err)) {
        release();
        return false;
    }
    return true;
}

bool DoorbellGraphState::init_promote_stream(uint64_t slot_bytes, std::string& err) {
    if (is_promote_ready()) return true;
    // Create low-priority async stream (priority 0 = normal/lower than main stream -1) + events.
    if (!cuda_stream_create(promote_stream_, err, 0) ||
        !cuda_event_create_disable_timing(promote_ready_ev_, err) ||
        !cuda_event_create_disable_timing(promote_done_ev_, err)) {
        return false;
    }
    if (slot_bytes > 0ull) {
        // Dedicated 4-slot pinned host staging buffer (~12.75 MiB on Nano) so async tail promotions
        // never contend with bulk_compact_stage_ or copy_stream_. Non-fatal if RAM is tight.
        std::string pin_err;
        (void)promote_stage_.init(static_cast<uint64_t>(kDoorbellPromoMaxMoves) * slot_bytes, false, pin_err);
    }
    promote_in_flight = false;
    promote_pending_cnt = 0u;
    return true;
}

void DoorbellGraphState::release() {
    if (h_ctrl_ != nullptr) {
        std::atomic_ref<uint32_t>(h_ctrl_->host_abort).store(1u, std::memory_order_release);
    }
    std::string ignored;
    if (promote_stream_ != nullptr) {
        (void)cuda_stream_sync(promote_stream_, ignored);
    }
    promote_in_flight = false;
    promote_pending_cnt = 0u;
    promote_stage_.release();
    if (promote_done_ev_ != nullptr) {
        cuda_event_destroy(promote_done_ev_);
        promote_done_ev_ = nullptr;
    }
    if (promote_ready_ev_ != nullptr) {
        cuda_event_destroy(promote_ready_ev_);
        promote_ready_ev_ = nullptr;
    }
    if (promote_stream_ != nullptr) {
        cuda_stream_destroy(promote_stream_);
        promote_stream_ = nullptr;
    }
    for (size_t i = 0u; i < kGenRingSlots; ++i) {
        if (gen_events_[i] != nullptr) {
            cuda_event_destroy(gen_events_[i]);
            gen_events_[i] = nullptr;
        }
        gen_recorded_[i] = false;
    }
    if (h_gen_ring_ != nullptr) {
        cuda_free_pinned_small(h_gen_ring_);
        h_gen_ring_ = nullptr;
    }
    dev_arena_.release();
    d_step_gen_ = nullptr;
    d_has_miss_ = nullptr;
    d_has_gpu_hits_ = nullptr;
    d_hit_weights_ = nullptr;
    if (h_slots_ != nullptr) {
        cuda_free_pinned_small(h_slots_);
        h_slots_ = nullptr;
    }
    d_slots_ = nullptr;
    if (h_ctrl_ != nullptr) {
        cuda_free_pinned_small(h_ctrl_);
        h_ctrl_ = nullptr;
    }
    d_ctrl_ = nullptr;
    num_layers_ = 0u;
    layout_ = {};
    pool_budget.reset_usage();
}

bool DoorbellGraphState::advance_step_gen(void* stream, uint32_t& out_gen, std::string& err) {
    if (!is_doorbell_ready() || h_gen_ring_ == nullptr) {
        err = "DoorbellGraphState::advance_step_gen: doorbell not initialized";
        return false;
    }
    const uint32_t slot = gen_ring_idx_;
    gen_ring_idx_ = (gen_ring_idx_ + 1u) % static_cast<uint32_t>(kGenRingSlots);
    if (gen_recorded_[slot] && !cuda_event_sync(gen_events_[slot], err)) return false;
    uint32_t gen = next_gen_++;
    if (gen == 0u) gen = next_gen_++;  // never 0 (matches zero-initialized headers)
    uint32_t* h_slot = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(h_gen_ring_) + slot * 64ull);
    *h_slot = gen;
    if (!cuda_copy_h2d_async(d_step_gen_, h_slot, sizeof(uint32_t), stream, err) ||
        !cuda_event_record(gen_events_[slot], stream, err)) {
        return false;
    }
    gen_recorded_[slot] = true;
    out_gen = gen;
    return true;
}

void DoorbellGraphState::reset_control_flags() noexcept {
    if (h_ctrl_ == nullptr) return;
    std::atomic_ref<uint32_t>(h_ctrl_->host_abort).store(0u, std::memory_order_release);
    std::atomic_ref<uint32_t>(h_ctrl_->gpu_timeout).store(0u, std::memory_order_release);
    h_ctrl_->timeout_layer = 0xFFFFFFFFu;
}

void DoorbellGraphState::abort_and_reset(void* main_stream, void* aux_stream) {
    if (h_ctrl_ != nullptr) {
        std::atomic_ref<uint32_t>(h_ctrl_->host_abort).store(1u, std::memory_order_release);
    }
    std::string ignored;
    if (aux_stream != nullptr) (void)cuda_stream_sync(aux_stream, ignored);
    if (main_stream != nullptr) (void)cuda_stream_sync(main_stream, ignored);
    if (promote_stream_ != nullptr) (void)cuda_stream_sync(promote_stream_, ignored);
    promote_in_flight = false;
    promote_pending_cnt = 0u;
    reset_control_flags();
}

}  // namespace extensa::models::mistral5::kernels
