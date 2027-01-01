// Module: Qwen4Engine decode MoE routing, hybrid CPU/GPU dispatch, device-join sync, and promotion.
// Siblings: engine_decode.cpp (forward_token/forward_chunk), engine_decode_spec.cpp (speculative_step).
// Entry points: Qwen4Engine::{drain_promo_ring,resolve_and_run_moe,ensure_device_join_arena,resolve_and_run_moe_batch}.

#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/gemv_moe_nvfp4_wide.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#include <thread>

namespace extensa::models::qwen4_moe {

namespace {

inline void host_cpu_pause() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    _mm_pause();
#endif
}

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
inline uint64_t host_rdtsc() { return __rdtsc(); }
inline uint64_t host_tsc_per_us() {
    static const uint64_t cached = []() -> uint64_t {
        int r[4] = {0, 0, 0, 0};
        __cpuid(r, 0);
        const uint32_t max_leaf = static_cast<uint32_t>(r[0]);
        if (max_leaf >= 0x15u) {
            __cpuidex(r, 0x15, 0);
            const uint32_t denom = static_cast<uint32_t>(r[0]);
            const uint32_t num = static_cast<uint32_t>(r[1]);
            const uint32_t crystal = static_cast<uint32_t>(r[2]);
            if (denom > 0u && num > 0u && crystal > 0u) {
                const uint64_t hz = (static_cast<uint64_t>(crystal) * num) / denom;
                if (hz >= 500000000ull && hz <= 10000000000ull) return std::max<uint64_t>(500ull, hz / 1000000ull);
            }
        }
        if (max_leaf >= 0x16u) {
            __cpuidex(r, 0x16, 0);
            const uint32_t mhz = static_cast<uint32_t>(r[0]) & 0xFFFFu;
            if (mhz >= 500u && mhz <= 10000u) return static_cast<uint64_t>(mhz);
        }
        return 3000ull;
    }();
    return cached;
}
#if defined(__clang__)
__attribute__((target("waitpkg")))
#endif
inline void host_umwait_c02_u32_lt(uint32_t* addr, uint32_t target, uint64_t deadline_tsc) {
    _umonitor(static_cast<void*>(addr));
    if (static_cast<int32_t>(std::atomic_ref<uint32_t>(*addr).load(std::memory_order_acquire) - target) < 0) {
        // Control bit 0 = 0 -> C0.2 deep power saving (preserves Dynamic Boost TDP) with instant PCIe snoop wake!
        (void) _umwait(0u, deadline_tsc);
    }
}
#define EXTENSA_DECODE_HAS_WAITPKG 1
#elif (defined(__x86_64__) || defined(__i386__)) && \
      ((defined(__GNUC__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 9))
inline uint64_t host_rdtsc() { return __builtin_ia32_rdtsc(); }
inline uint64_t host_tsc_per_us() {
    static const uint64_t cached = []() -> uint64_t {
        const uint32_t max_leaf = static_cast<uint32_t>(__get_cpuid_max(0u, nullptr));
        if (max_leaf >= 0x15u) {
            uint32_t denom = 0, num = 0, crystal = 0, edx = 0;
            __cpuid_count(0x15u, 0u, denom, num, crystal, edx);
            if (denom > 0u && num > 0u && crystal > 0u) {
                const uint64_t hz = (static_cast<uint64_t>(crystal) * num) / denom;
                if (hz >= 500000000ull && hz <= 10000000000ull) return std::max<uint64_t>(500ull, hz / 1000000ull);
            }
        }
        if (max_leaf >= 0x16u) {
            uint32_t base_mhz = 0, max_mhz = 0, bus_mhz = 0, edx = 0;
            __cpuid_count(0x16u, 0u, base_mhz, max_mhz, bus_mhz, edx);
            const uint32_t mhz = base_mhz & 0xFFFFu;
            if (mhz >= 500u && mhz <= 10000u) return static_cast<uint64_t>(mhz);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint64_t c0 = host_rdtsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto t1 = std::chrono::steady_clock::now();
        const uint64_t c1 = host_rdtsc();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (us > 100.0 && c1 > c0) {
            return std::clamp<uint64_t>(static_cast<uint64_t>((c1 - c0) / us), 500ull, 10000ull);
        }
        return 3000ull;
    }();
    return cached;
}
__attribute__((target("waitpkg")))
inline void host_umwait_c02_u32_lt(uint32_t* addr, uint32_t target, uint64_t deadline_tsc) {
    _umonitor(static_cast<void*>(addr));
    if (static_cast<int32_t>(std::atomic_ref<uint32_t>(*addr).load(std::memory_order_acquire) - target) < 0) {
        // Control bit 0 = 0 -> C0.2 deep power saving (preserves Dynamic Boost TDP) with instant PCIe snoop wake!
        (void) _umwait(0u, deadline_tsc);
    }
}
#define EXTENSA_DECODE_HAS_WAITPKG 1
#else
inline uint64_t host_rdtsc() { return 0ull; }
inline uint64_t host_tsc_per_us() { return 3000ull; }
inline void host_umwait_c02_u32_lt(uint32_t*, uint32_t, uint64_t) { host_cpu_pause(); }
#define EXTENSA_DECODE_HAS_WAITPKG 0
#endif

bool wait_mapped_seq_u32(uint32_t& field, uint32_t target, void* stream, bool kick_on_wait, std::string& err) {
    std::atomic_ref<uint32_t> ref(field);
    if (static_cast<int32_t>(ref.load(std::memory_order_acquire) - target) >= 0) return true;
    if (kick_on_wait) {
        if (!kernels::device_join_kick_stream(stream, err)) return false;
        if (static_cast<int32_t>(ref.load(std::memory_order_acquire) - target) >= 0) return true;
    }
    const bool use_waitpkg = (EXTENSA_DECODE_HAS_WAITPKG != 0) && ops::cpu_low_power_cuda_wait_enabled();
    const uint64_t tpu = host_tsc_per_us();
    const uint64_t spin_tsc = static_cast<uint64_t>(device_join_spin_us()) * tpu;
    const uint64_t umwait_slice_tsc = 15ull * tpu;
    const uint64_t t_start_tsc = host_rdtsc();
    uint32_t sleep_iters = 0u;
    uint32_t poll_iter = 0u;
    std::chrono::steady_clock::time_point t0{};
    while (static_cast<int32_t>(ref.load(std::memory_order_acquire) - target) < 0) {
        // Hybrid wait: P-core short-spin (EXTENSA_PCORE_SPIN_US), then UMWAIT C0.2 slices; pure pause without WAITPKG.
        if (!use_waitpkg) {
            host_cpu_pause();
            ++poll_iter;
            if ((poll_iter & 65535u) == 0u) ++sleep_iters;
        } else {
            const uint64_t now = host_rdtsc();
            if (spin_tsc > 0ull && (now - t_start_tsc) < spin_tsc) {
                // Keep Core 0 P-core boosted at max turbo across tight inter-layer waits (matches EXTENSA_PCORE_SPIN_US).
                host_cpu_pause();
                continue;
            }
            // Deep C0.2 UMONITOR/UMWAIT: matches TPAUSE C0.2 Dynamic Boost savings AND wakes instantly on PCIe snoop!
            host_umwait_c02_u32_lt(&field, target, now + umwait_slice_tsc);
            ++sleep_iters;
        }
        if (sleep_iters > 0u && (sleep_iters & 255u) == 0u) {
            if (t0 == std::chrono::steady_clock::time_point{}) t0 = std::chrono::steady_clock::now();
            if (!kernels::device_join_kick_stream(stream, err)) return false;
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - t0).count();
            if (ms > 5000) {
                err = "device_join host doorbell wait timed out (>5000 ms)";
                return false;
            }
        }
    }
    return true;
}

}  // namespace

// All ring copies share copy_stream_. Wait once on the first active slot when
// blocking, then publish in ring order regardless of individual DMA timing.
bool Qwen4Engine::drain_promo_ring(bool blocking, bool update_device_map, std::string& err) {
    bool synced = false;
    for (auto& ps : promo_ring_) {
        if (!ps.active) continue;
        if (blocking) {
            if (!synced && !cuda_stream_sync(dev_.copy_stream, err)) return false;
            synced = true;
        } else if (!cuda_event_query_ready(ps.ev_done)) {
            continue;
        }
        if (ps.vram_slot < active_expert_slots_) {
            slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
            expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
            heap_push(ps.vram_slot);
            if (update_device_map) device_expert_map_dirty_ = true;
        }
        ps.active = false;
    }
    return true;
}

bool Qwen4Engine::resolve_and_run_moe(uint32_t layer_idx, std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = shared_.w->layers[layer_idx];

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(dev_.ev_a, dev_.stream, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(dev_.ev_b, dev_.stream, err);
            acc += cuda_event_elapsed_ms(dev_.ev_a, dev_.ev_b);
        }
    };

    // Dedicated zero-sync all_vram path for B=1 decode on 24-96 GB GPUs:
    // 0 D2H, 0 ev_router_ syncs, 0 host grouping, 0 LRFU/heap updates!
    const auto& el = shared_.w->expert_layout;
    const bool all_vram_1 = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                             shared_.w->sc6_outlier_count == 0u &&
                             d_expert_to_slot_ != nullptr && shared_.w->expert_cache_vram.base() != nullptr);
    if (all_vram_1) {
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), dev_.stream, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        prof_start();
        if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6(lw.router_gate_q6, d_mixed_, d_router_logits_, dev_.stream, err)) return false;
        } else {
            if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, dev_.stream, err))
                return false;
        }
        if (!kernels::moe_router_top8_and_plan_batch(
                d_router_logits_, d_router_ids_, d_router_weights_,
                d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                shared_.w->expert_cache_vram.base(), el.slot_bytes, 1u,
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, err)) {
            return false;
        }
        if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, dev_.stream, err)) return false;
        if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, dev_.stream, err)) return false;
        if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, dev_.stream, err)) return false;
        if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, dev_.stream, err)) return false;
        if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, dev_.stream, err))
            return false;
        prof_end(stats_.prof_router_shared_ms);

        prof_start();
        const bool use_sm61_q8 = dev_.blas.is_sm61();
        bool ok_hits = false;
        if (use_sm61_q8) {
            auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
            const size_t x_q8_bytes = (static_cast<size_t>(S::kHiddenSize) + 255ull) & ~255ull;
            auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
            auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
            const size_t inter_q8_bytes = (static_cast<size_t>(S::kTopK) * S::kMoeInter + 255ull) & ~255ull;
            auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_block_out_,
                1u, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_mixed_, d_b_moe_inter_, d_block_out_,
                1u, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/false,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) return false;
        prof_end(stats_.prof_moe_gpu_ms);
        stats_.expert_cache_hits += S::kTopK;
        stats_.decode_expert_hits += S::kTopK;
        return kernels::add_gated_shared_batch(d_block_out_, d_shared_out_, d_shared_gate_scalar_, nullptr,
                                               1u, 0u, S::kHiddenSize, 1u, dev_.stream, err);
    }

    // 1. Router logits -> top-8 IDs & weights, start async D2H of IDs, weights, and mixed[2048] (8 KB).
    //    Record ev_router_ BEFORE shared_expert so CPU wakes up while shared_expert runs on GPU!
    prof_start();
    if (lw.router_gate_q6.blocks != nullptr) {
        if (!ops::gemv_q6(lw.router_gate_q6, d_mixed_, d_router_logits_, dev_.stream, err)) return false;
    } else {
        if (!ops::gemv_bf16(lw.router_gate, d_mixed_, d_router_logits_, S::kNumExperts, S::kHiddenSize, dev_.stream, err)) return false;
    }
    if (!kernels::moe_router_top8(d_router_logits_, d_router_ids_, d_router_weights_, dev_.stream, err)) return false;
    if (!cuda_copy_d2h_async(h_router_ids_, d_router_ids_, S::kTopK * sizeof(int32_t), dev_.stream, err)) return false;
    if (!cuda_copy_d2h_async(h_router_weights_, d_router_weights_, S::kTopK * sizeof(float), dev_.stream, err)) return false;
    if (!cuda_copy_d2h_async(h_mixed_, d_mixed_, S::kHiddenSize * sizeof(float), dev_.stream, err)) return false;
    if (!cuda_event_record(dev_.ev_router, dev_.stream, err)) return false;

    // 2. Queue shared expert on GPU immediately (overlaps with CPU router classification + AVX2 misses!).
    if (!ops::gemv_mxfp8(lw.shared_gate, d_mixed_, d_shared_gate_, dev_.stream, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_up, d_mixed_, d_shared_up_, dev_.stream, err)) return false;
    if (!kernels::swiglu(d_shared_gate_, d_shared_up_, d_shared_inter_, S::kSharedInter, dev_.stream, err)) return false;
    if (!ops::gemv_mxfp8(lw.shared_down, d_shared_inter_, d_shared_out_, dev_.stream, err)) return false;
    if (!ops::gemv_bf16(lw.shared_expert_gate, d_mixed_, d_shared_gate_scalar_, 1, S::kHiddenSize, dev_.stream, err)) return false;
    prof_end(stats_.prof_router_shared_ms);

    // Wait ONLY for router D2H (shared_expert continues executing on GPU!).
    if (!profile_) {
        if (!cuda_event_sync(dev_.ev_router, err)) return false;
    }

    if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
    if (!drain_promo_ring(deterministic_promotions_, /*update_device_map=*/deterministic_promotions_, err)) return false;

    // 3. Classify the 8 experts into VRAM hits (GPU) vs host RAM misses (parallel AVX2 CPU!).
    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = shared_.w->expert_cache_vram.base();
    const uint8_t* host_base = shared_.w->pinned_experts.host_base();

    uint32_t n_hit = 0;
    uint32_t n_miss = 0;
    const uint8_t* miss_slots[S::kTopK];
    float miss_weights[S::kTopK];
    uint32_t miss_gids[S::kTopK];
    int32_t used_vram_slots[S::kTopK];

    if (layer_idx == 0 && (++lrfu_step_counter_ & 15ull) == 0) {
        lrfu_inv_decay_ /= 0.96;
        maybe_rescale_lrfu();
    }
    const float tok_inc = static_cast<float>(lrfu_inv_decay_);

    for (uint32_t k = 0; k < S::kTopK; ++k) {
        const uint32_t gid = layer_idx * S::kNumExperts + static_cast<uint32_t>(h_router_ids_[k]);
        expert_lrfu_[gid] += tok_inc;
        expert_session_hits_[gid] += 1.0;
        const int32_t slot = expert_to_slot_[gid];
        if (slot >= 0) {
            heap_update(static_cast<uint32_t>(slot));
            h_slot_ptrs_[n_hit] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
            h_hit_weights_[n_hit] = h_router_weights_[k];
            used_vram_slots[n_hit] = slot;
            ++n_hit;
            ++stats_.expert_cache_hits;
            ++stats_.decode_expert_hits;
        } else {
            if (host_base == nullptr) {
                err = "expert cache miss with host expert arena released";
                return false;
            }
            miss_slots[n_miss] = host_base + static_cast<uint64_t>(gid) * el.slot_bytes;
            miss_weights[n_miss] = h_router_weights_[k];
            miss_gids[n_miss] = gid;
            ++n_miss;
            ++stats_.expert_cache_misses;
            ++stats_.decode_expert_misses;
        }
    }

    // --expert-store mmap: queue async readahead for every missed slot up front (overlaps with GPU hits)
    // so the CPU pool faults whole in-flight slots instead of ~430 serial 4 KiB MADV_RANDOM faults each.
    if (shared_.w->pinned_experts.is_file_backed()) {
        for (uint32_t i = 0; i < n_miss; ++i) {
            shared_.w->pinned_experts.advise_willneed_if_cold(static_cast<uint64_t>(miss_gids[i]) * el.slot_bytes,
                                                       el.slot_bytes);
        }
    }

    // 4. Launch GPU hits IMMEDIATELY so GPU executes VRAM hits while CPU executes host misses in parallel!
    prof_start();
    if (n_hit > 0) {
        if (!cuda_copy_h2d_async(d_slot_ptrs_, h_slot_ptrs_, n_hit * sizeof(const uint8_t*), dev_.stream, err)) return false;
        if (!cuda_copy_h2d_async(d_hit_weights_, h_hit_weights_, n_hit * sizeof(float), dev_.stream, err)) return false;
        if (!ops::nvfp4_experts_topk(d_slot_ptrs_, d_hit_weights_, d_mixed_, d_moe_inter_, d_block_out_,
                                     n_hit, S::kHiddenSize, S::kMoeInter,
                                     el.gate_data_off, el.gate_scale_off,
                                     el.up_data_off, el.up_scale_off,
                                     el.down_data_off, el.down_scale_off,
                                     el.meta_off, dev_.stream, err)) {
            return false;
        }
    }

    // 5. Simultaneously compute any cold misses on 8-thread AVX2 CPU pool (zero weight PCIe traffic!).
    if (n_miss > 0) {
        const auto t_cpu0 = std::chrono::steady_clock::now();
        dev_.cpu_pool.run_experts(miss_slots, miss_weights, n_miss, h_mixed_, h_cpu_moe_out_,
                              S::kHiddenSize, S::kMoeInter,
                              el.gate_data_off, el.gate_scale_off,
                              el.up_data_off, el.up_scale_off,
                              el.down_data_off, el.down_scale_off,
                              el.meta_off);
        stats_.miss_h2d_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();

        // Upload only 8 KB result vector!
        if (!cuda_copy_h2d_async(d_cpu_moe_out_, h_cpu_moe_out_, S::kHiddenSize * sizeof(float), dev_.stream, err)) return false;
    }

    // 6. Fuse GPU hits + CPU misses + gated shared expert in one kernel.
    if (!kernels::add_gated_shared(d_block_out_, d_shared_out_, d_shared_gate_scalar_, S::kHiddenSize,
                                   dev_.stream, err, n_miss > 0 ? d_cpu_moe_out_ : nullptr, n_hit > 0)) {
        return false;
    }
    prof_end(stats_.prof_moe_gpu_ms);

    // 7. Race-free async Second-Chance Clock promotion on copy_stream_ (8-slot ring, tracks live working set!).
    if (n_miss > 0 && n_slots >= S::kTopK) {
        auto is_in_flight = [&](uint32_t gid) {
            for (const auto& ps : promo_ring_) {
                if (ps.active && ps.expert_gid == gid) return true;
            }
            return false;
        };
        auto is_used_slot = [&](int32_t s) {
            for (uint32_t i = 0; i < n_hit; ++i) {
                if (used_vram_slots[i] == s) return true;
            }
            for (const auto& ps : promo_ring_) {
                if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
            }
            return false;
        };

        for (uint32_t m = 0; m < n_miss; ++m) {
            const uint32_t gid = miss_gids[m];
            if (shared_.w->is_expert_cpu_only(gid)) continue;
            if (is_in_flight(gid)) continue;

            // Once all VRAM slots are full, require a 2nd miss before promoting (prevents one-hit-wonder memcpy thrash!)
            if (free_slot_cursor_ >= n_slots) {
                if (miss_seen_bit_[gid] == 0) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }
                miss_seen_bit_[gid] = 0;
            }

            PromoSlot* free_ps = nullptr;
            for (auto& ps : promo_ring_) {
                if (!ps.active) { free_ps = &ps; break; }
            }
            if (!free_ps) break;

            int32_t victim = -1;
            if (free_slot_cursor_ < n_slots) {
                victim = static_cast<int32_t>(free_slot_cursor_++);
            } else if (!lrfu_policy_.empty()) {
                // Exact O(log N) global minimum victim from kit::LrfuMinHeapPolicy.
                const uint32_t cand = lrfu_policy_.top_slot();
                if (!is_used_slot(static_cast<int32_t>(cand)) && expert_lrfu_[gid] >= heap_min_score() * 1.05f) {
                    victim = heap_pop_min();
                }
            }
            if (victim < 0) continue;

            const int32_t old_exp = slot_to_expert_[victim];
            if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
            slot_to_expert_[victim] = -1;

            if (!cuda_event_record(free_ps->ev_wait, dev_.stream, err)) return false;
            if (!cuda_stream_wait_event(dev_.copy_stream, free_ps->ev_wait, err)) return false;

            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
            if (shared_.w->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes)) {
                if (!shared_.w->pinned_experts.copy_h2d_async(dst_vram, exp_off, el.slot_bytes, dev_.copy_stream, err)) return false;
            } else {
                std::memcpy(free_ps->h_bounce, host_base + exp_off, el.slot_bytes);
                if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, el.slot_bytes, dev_.copy_stream, err)) return false;
            }
            if (!cuda_event_record(free_ps->ev_done, dev_.copy_stream, err)) return false;
            free_ps->vram_slot = static_cast<uint32_t>(victim);
            free_ps->expert_gid = gid;
            free_ps->active = true;
        }
        // Publish this layer's promotions before the next layer or token can select victims.
        if (deterministic_promotions_ && !drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Engine::ensure_device_join_arena(std::string& err) {
    if (dev_.device_join.h_arena != nullptr) return true;
    if (dev_.device_join.init_failed) return false;
    if (!kernels::device_join_gpu_supported()) {
        dev_.device_join.init_failed = true;
        return false;
    }
    void* hp = nullptr;
    void* dp = nullptr;
    std::string alloc_err;
    if (!cuda_alloc_pinned_mapped(hp, dp, sizeof(DeviceJoinArena), alloc_err)) {
        (void) err;
        dev_.device_join.init_failed = true;
        return false;
    }
    std::memset(hp, 0, sizeof(DeviceJoinArena));
    dev_.device_join.h_arena = static_cast<DeviceJoinArena*>(hp);
    dev_.device_join.d_arena = static_cast<DeviceJoinArena*>(dp);
    dev_.device_join.slot_seq[0] = 0u;
    dev_.device_join.slot_seq[1] = 0u;
    dev_.device_join.slot_q8_target[0] = 0u;
    dev_.device_join.slot_q8_target[1] = 0u;
    return true;
}

bool Qwen4Engine::resolve_and_run_moe_batch(uint32_t layer_idx, uint32_t batch, std::string& err, bool verify_mode, bool pre_moe_graphed,
                                            bool mlp_x_f16_ready, PendingMoeCombine* pending_combine) {
    using S = Qwen4A3BShape;
    const auto& lw = shared_.w->layers[layer_idx];
    const auto& el = shared_.w->expert_layout;

    const uint32_t n_slots = active_expert_slots_;
    uint8_t* cache_base = shared_.w->expert_cache_vram.base();
    const uint8_t* host_base = shared_.w->pinned_experts.host_base();
    const bool all_vram = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                           shared_.w->sc6_outlier_count == 0u);
    const bool join_prof = (profile_ && verify_mode);

    // Dedicated zero-sync all_vram path for 24-96 GB GPUs where all 10,240 experts fit in VRAM!
    // Uses moe_router_top8_and_plan_batch directly on d_expert_to_slot_ (identity gid -> gid) with
    // 0 D2H copies, 0 ev_router_ syncs, 0 host grouping, and 0 LRFU/heap updates!
    if (all_vram && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
        batch <= verify_window_cap_) {
        if (device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), dev_.stream, err)) {
                return false;
            }
            device_expert_map_dirty_ = false;
        }
        const uint16_t* router_x_f16 = (mlp_x_f16_ready && !dev_.blas.is_sm61()) ? d_x_bf16_scratch_ : nullptr;
        if (lw.router_gate_q6.blocks != nullptr) {
            if (batch <= 8u) {
                if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, dev_.stream, err, router_x_f16)) return false;
            } else if (!ops::gemv_q6_verify_tc_b32_f16in(lw.router_gate_q6, d_b_mixed_, router_x_f16, d_b_small_a_, batch, dev_.stream, err)) {
                return false;
            }
        } else if (batch > 8u) {
            if (!ops::gemv_bf16_verify_tc_b32(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, dev_.stream, err))
                return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, dev_.stream, err))
                return false;
        }
        if (batch <= 16u) {
            if (!kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, err)) {
                return false;
            }
        } else {
            if (!ops::moe_router_top8_and_plan_wide(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, err)) {
                return false;
            }
        }
        for (uint32_t off = 0u; off < batch; off += 16u) {
            const uint32_t b = std::min<uint32_t>(16u, batch - off);
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_b_small_b_ + off, b, dev_.stream, err,
                                                      /*x_f16_ready=*/mlp_x_f16_ready && !dev_.blas.is_sm61())) {
                return false;
            }
        }
        const bool use_sm61_q8 = dev_.blas.is_sm61();
        bool ok_hits = false;
        if (use_sm61_q8) {
            auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
            const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
            auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
            auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
            const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
            auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);
            ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, err, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        } else if (batch > 8u) {
            ok_hits = ops::nvfp4_experts_batch_grouped_wide(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                std::min<uint32_t>(batch * S::kTopK, S::kNumExperts), d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/true,
                /*num_unique_dev=*/d_num_unique_hits_);
        } else {
            ok_hits = ops::nvfp4_experts_batch_grouped(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, err, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/true,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (!ok_hits) return false;
        const uint32_t all_gpu_mask = (batch >= 32u) ? 0xFFFFFFFFu : ((1u << batch) - 1u);
        stats_.expert_cache_hits += static_cast<uint64_t>(batch) * S::kTopK;
        if (verify_mode) stats_.decode_expert_hits += static_cast<uint64_t>(batch) * S::kTopK;
        if (pending_combine != nullptr && pending_combine->defer_combine) {
            pending_combine->has_gpu_mask = all_gpu_mask;
            pending_combine->has_cpu_mask = 0u;
            pending_combine->valid = true;
            return true;
        }
        return kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                               nullptr, all_gpu_mask, 0u, S::kHiddenSize, batch, dev_.stream, err);
    }

    EXTENSA_ASSERT(batch <= kMaxPrefillBatch);
    const bool use_device_plan = (verify_mode && !all_vram &&
                                  batch <= kMaxPrefillBatch && d_expert_to_slot_ != nullptr && cache_base != nullptr &&
                                  free_slot_cursor_ >= n_slots && !device_expert_map_dirty_);
    const bool fused_router_plan = (use_device_plan && batch <= 16u);
    const bool use_gpu_q8_f16 = (verify_mode && !all_vram &&
                                 d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr && h_b_cpu_out_f16_ != nullptr &&
                                 !(igpu_enabled_ && dev_.vk_igpu.is_ready()));
    const uint32_t q8_ng = S::kHiddenSize >> 4;
    const size_t q8_even_bytes = static_cast<size_t>(batch) * q8_ng * 8u;
    const size_t q8_odd_off = q8_even_bytes;
    const size_t q8_bias_off = q8_even_bytes * 2u;
    const size_t q8_scale_off = q8_bias_off + static_cast<size_t>(batch) * q8_ng * sizeof(int32_t);
    const size_t q8_total_bytes = q8_scale_off + static_cast<size_t>(batch) * q8_ng * sizeof(float);
    const bool probe_gpu_arm = (!pre_moe_graphed && verify_mode && !all_vram && !join_prof && !dev_.arm_probe_pending &&
                                dev_.ev_arm_start != nullptr && dev_.ev_arm_end != nullptr &&
                                (layer_idx == (static_cast<uint32_t>(rounds_since_prefill_) % S::kNumLayers)));
    const bool use_sm61_q8 = dev_.blas.is_sm61();
    auto* d_x_q8 = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes);
    auto* d_inter_q8 = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes);

    const bool use_mapped_pub = (!pre_moe_graphed && fused_router_plan &&
                                 !all_vram && use_gpu_q8_f16 && !use_sm61_q8 && batch >= 1u && batch <= 8u &&
                                 ensure_device_join_arena(err));
    const uint32_t mapped_slot_idx = layer_idx & 1u;
    DeviceJoinSlot* h_mapped_slot = use_mapped_pub ? &dev_.device_join.h_arena->slots[mapped_slot_idx] : nullptr;
    DeviceJoinSlot* d_mapped_slot = use_mapped_pub ? &dev_.device_join.d_arena->slots[mapped_slot_idx] : nullptr;
    uint32_t mapped_pub_seq = 0u;
    uint32_t mapped_q8_target = 0u;

    const bool overlap_q8 = (!pre_moe_graphed && !use_mapped_pub && !all_vram && use_gpu_q8_f16 &&
                             verify_mode && !join_prof && dev_.copy_stream != nullptr &&
                             dev_.ev_pre_h2d != nullptr && dev_.ev_pcie_dma_done != nullptr);
    const bool fuse_router_q8 = (!pre_moe_graphed && !use_mapped_pub && !overlap_q8 && fused_router_plan && !all_vram &&
                                 use_gpu_q8_f16 && batch <= 8u && kernels::fuse_router_hc_enabled());
    const bool pack_router_d2h = (!pre_moe_graphed && !use_mapped_pub && !fuse_router_q8 && fused_router_plan && batch <= 8u);

    if (!pre_moe_graphed) {
        // Overlap Q8 activation quantize + 20 KB D2H on copy_stream_ with router_gate + top8_plan!
        if (overlap_q8) {
            if (!cuda_event_record(dev_.ev_pre_h2d, dev_.stream, err)) return false;
            if (!cuda_stream_wait_event(dev_.copy_stream, dev_.ev_pre_h2d, err)) return false;
            if (!kernels::quantize_f32_to_q8_16_interleaved(
                    d_b_mixed_,
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                    reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                    reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                    S::kHiddenSize, batch, dev_.copy_stream, err)) {
                return false;
            }
            if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_bytes, dev_.copy_stream, err)) return false;
            if (!cuda_event_record(dev_.ev_pcie_dma_done, dev_.copy_stream, err)) return false;
        }
        // 1. Batched Router + top-8 (+ fused device route plan) + direct mapped publication or packed D2H!
        const uint16_t* router_x_f16 = (mlp_x_f16_ready && !use_sm61_q8) ? d_x_bf16_scratch_ : nullptr;
        if (lw.router_gate_q6.blocks != nullptr) {
            if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, dev_.stream, err, router_x_f16)) return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, dev_.stream, err))
                return false;
        }
        if (use_mapped_pub) {
            const uint32_t prev_seq = dev_.device_join.slot_seq[mapped_slot_idx];
            const uint32_t prev_q8_target = dev_.device_join.slot_q8_target[mapped_slot_idx];
            mapped_pub_seq = prev_seq + 1u;
            mapped_q8_target = prev_q8_target + batch;
            dev_.device_join.slot_seq[mapped_slot_idx] = mapped_pub_seq;
            dev_.device_join.slot_q8_target[mapped_slot_idx] = mapped_q8_target;
            if (!kernels::moe_router_top8_q8_plan_publish(
                    d_b_small_a_, d_b_mixed_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, S::kHiddenSize, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_,
                    d_mapped_slot->router_ids, d_mapped_slot->router_weights,
                    d_mapped_slot->q8_even, d_mapped_slot->q8_odd,
                    d_mapped_slot->q8_bias12, d_mapped_slot->q8_scales,
                    &d_mapped_slot->gpu_router_seq, &d_mapped_slot->gpu_q8_done,
                    mapped_pub_seq, dev_.stream, err)) {
                dev_.device_join.slot_seq[mapped_slot_idx] = prev_seq;
                dev_.device_join.slot_q8_target[mapped_slot_idx] = prev_q8_target;
                return false;
            }
        } else if (fuse_router_q8) {
            if (!kernels::moe_router_top8_gate_q8_plan_batch(
                    d_b_small_a_, d_b_mixed_, /*shared_expert_gate_bf16_dev=*/nullptr,
                    d_b_router_ids_, d_b_router_weights_, /*shared_gate_scalar_dev=*/nullptr,
                    S::kHiddenSize, batch, dev_.stream, err,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_,
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                    reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                    reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                    reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                    /*out_mixed_f16_dev=*/nullptr)) {
                return false;
            }
        } else if (fused_router_plan) {
            if (!kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                    cache_base, el.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, err,
                    pack_router_d2h)) {
                return false;
            }
        } else {
            if (!kernels::moe_router_top8(d_b_small_a_, d_b_router_ids_, d_b_router_weights_, dev_.stream, err, batch)) {
                return false;
            }
        }
        if (!use_mapped_pub) {
            if (pack_router_d2h) {
                if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * (sizeof(int32_t) + sizeof(float)),
                                         dev_.stream, err)) {
                    return false;
                }
            } else {
                if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), dev_.stream, err)) return false;
                if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), dev_.stream, err)) return false;
            }
            if (!all_vram && !overlap_q8) {
                if (use_gpu_q8_f16) {
                    if (!fuse_router_q8) {
                        if (!kernels::quantize_f32_to_q8_16_interleaved(
                                d_b_mixed_,
                                reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                                reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_off),
                                reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_off),
                                reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_off),
                                S::kHiddenSize, batch, dev_.stream, err)) {
                            return false;
                        }
                    }
                    if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_bytes, dev_.stream, err)) return false;
                } else {
                    if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), dev_.stream, err)) return false;
                }
            }
        }
        if (!use_mapped_pub || join_prof) {
            if (!cuda_event_record(dev_.ev_router, dev_.stream, err)) return false;
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(dev_.ev_arm_start, dev_.stream, err)) return false;
        }

        // 2. Batched Shared Expert (overlaps with router D2H & CPU classification!)
        if (use_device_plan && !fused_router_plan) {
            if (!kernels::moe_plan_route_batch(d_b_router_ids_, d_b_router_weights_,
                                               d_expert_to_slot_ + static_cast<size_t>(layer_idx) * S::kNumExperts,
                                               cache_base, el.slot_bytes, batch,
                                               d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                                               d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, err)) {
                return false;
            }
        }
        for (uint32_t off = 0u; off < batch; off += 16u) {
            const uint32_t b = std::min<uint32_t>(16u, batch - off);
            if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                      lw.shared_expert_gate,
                                                      d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                      d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                      d_b_small_b_ + off, b, dev_.stream, err,
                                                      /*x_f16_ready=*/mlp_x_f16_ready && !dev_.blas.is_sm61())) {
                return false;
            }
        }

        if (use_device_plan) {
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, dev_.stream, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, dev_.stream, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true,
                    /*num_unique_dev=*/d_num_unique_hits_);
            }
            if (!ok_hits) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(dev_.ev_gpu_done, dev_.stream, err)) return false;
            }
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(dev_.ev_arm_end, dev_.stream, err)) return false;
        }
    }

    if (use_mapped_pub) {
        if (!wait_mapped_seq_u32(h_mapped_slot->gpu_router_seq, mapped_pub_seq, dev_.stream, /*kick_on_wait=*/true, err)) return false;
    } else {
        if (!cuda_event_sync(dev_.ev_router, err)) return false;
        if (pack_router_d2h) {
            std::memcpy(h_b_weights_, h_b_ids_ + static_cast<size_t>(batch) * S::kTopK,
                        static_cast<size_t>(batch) * S::kTopK * sizeof(float));
        }
    }
    const int32_t* rtr_ids_ptr = use_mapped_pub ? h_mapped_slot->router_ids : h_b_ids_;
    const float* rtr_w_ptr = use_mapped_pub ? h_mapped_slot->router_weights : h_b_weights_;
    const auto t_rtr_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Drain completed inter-round and legacy ring promotions (when not frozen by use_device_plan)
    if (!use_device_plan) {
        if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
        if (!drain_promo_ring(deterministic_promotions_, /*update_device_map=*/true, err)) return false;
    }

    // 3. Group BOTH VRAM hits (GPU) AND host misses (CPU) by unique expert ID using zero-heap stack arrays!
    uint8_t tok_has_miss[kMaxPrefillBatch]{};
    uint32_t tok_n_hit[kMaxPrefillBatch]{};
    int32_t layer_used_slots[kMaxPrefillBatch * S::kTopK]{};
    uint32_t n_used_slots = 0;

    uint32_t hit_tok[S::kNumExperts][kMaxPrefillBatch];
    float hit_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t hit_cnt[S::kNumExperts]{};
    uint32_t active_hit_exps[S::kNumExperts];
    uint32_t num_unique_hits = 0;

    uint32_t miss_tok[S::kNumExperts][kMaxPrefillBatch];
    float miss_w[S::kNumExperts][kMaxPrefillBatch];
    uint8_t miss_cnt[S::kNumExperts]{};
    uint32_t active_miss_exps[S::kNumExperts];
    uint32_t num_unique_misses = 0;

    // O(1) lazy global LRFU decay (stable 0.996 in steady state; gentle 0.990
    // ONLY during severe cold spikes so core hot experts are never eroded on T>0 workloads!).
    if (layer_idx == 0) {
        if (round_log_has_pending_) {
            apply_deferred_round_bookkeeping();
        }
        if (verify_mode) {
            round_decode_hits_ = 0;
            round_decode_misses_ = 0;
        }
        ++lrfu_step_counter_;
        const bool cold_spike = (verify_mode && (decode_miss_ema_ >= 0.42f ||
                                                 (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f)));
        const double decay = cold_spike ? 0.990 : 0.996;
        lrfu_inv_decay_ /= decay;
        maybe_rescale_lrfu();
    }

    uint32_t layer_hit_pairs = 0;
    uint32_t layer_miss_pairs = 0;
    for (uint32_t t = 0; t < batch; ++t) {
        uint32_t n_hit = 0;
        uint32_t n_miss = 0;
        for (uint32_t k = 0; k < S::kTopK; ++k) {
            const uint32_t e = static_cast<uint32_t>(rtr_ids_ptr[t * S::kTopK + k]);
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) {
                const uint8_t c = hit_cnt[e];
                if (c == 0) {
                    active_hit_exps[num_unique_hits++] = e;
                    layer_used_slots[n_used_slots++] = slot;
                }
                if (!use_device_plan) {
                    hit_tok[e][c] = t;
                    hit_w[e][c] = rtr_w_ptr[t * S::kTopK + k];
                }
                hit_cnt[e] = c + 1u;
                ++n_hit;
                ++layer_hit_pairs;
                ++stats_.expert_cache_hits;
                if (verify_mode) ++stats_.decode_expert_hits;
            } else {
                const uint8_t c = miss_cnt[e];
                if (c == 0) active_miss_exps[num_unique_misses++] = e;
                miss_tok[e][c] = t;
                miss_w[e][c] = rtr_w_ptr[t * S::kTopK + k];
                miss_cnt[e] = c + 1u;
                ++n_miss;
                ++layer_miss_pairs;
                ++stats_.expert_cache_misses;
                if (verify_mode) ++stats_.decode_expert_misses;
            }
        }
        tok_n_hit[t] = n_hit;
        tok_has_miss[t] = n_miss > 0 ? 1 : 0;
    }
    if (verify_mode) {
        round_decode_hits_ += layer_hit_pairs;
        round_decode_misses_ += layer_miss_pairs;
    }
    // --expert-store mmap: queue async readahead for cold missed slots up front (overlaps with GPU hits);
    // B5 mincore gate skips redundant page-table walks on page-cache-hot misses.
    if (shared_.w->pinned_experts.is_file_backed()) {
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            shared_.w->pinned_experts.advise_willneed_if_cold(
                static_cast<uint64_t>(layer_idx * S::kNumExperts + active_miss_exps[u]) * el.slot_bytes,
                el.slot_bytes);
        }
    }

    // Launch grouped GPU hits IMMEDIATELY (skipped when device moe_plan already launched them!)
    uint32_t total_hit_pairs = 0;
    if (!use_device_plan) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const int32_t slot = expert_to_slot_[gid];
            h_g_unique_slots_[u] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
            h_g_unique_off_[u] = total_hit_pairs;
            const uint32_t cnt = hit_cnt[e];
            h_g_unique_cnt_[u] = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                h_g_pair_tok_[total_hit_pairs] = hit_tok[e][i];
                h_g_pair_w_[total_hit_pairs] = hit_w[e][i];
                ++total_hit_pairs;
            }
        }

        if (num_unique_hits > 0) {
            // Single contiguous 6 KB H2D copy for all 5 grouped metadata arrays (replaces 5 separate CUDA calls!)
            if (!cuda_copy_h2d_async(d_g_unique_slots_, h_g_unique_slots_, 6144u, dev_.stream, err)) return false;
            bool ok_hits = false;
            if (use_sm61_q8) {
                ok_hits = ops::nvfp4_experts_batch_grouped_q8(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, dev_.stream, err, /*zero_out=*/true,
                    /*x_q8_ready=*/false);
            } else {
                ok_hits = ops::nvfp4_experts_batch_grouped(
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_, num_unique_hits,
                    d_g_pair_tok_, d_g_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, dev_.stream, err, /*zero_out=*/true,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_hits) {
                return false;
            }
        }
        if (join_prof) {
            if (!cuda_event_record(dev_.ev_gpu_done, dev_.stream, err)) return false;
        }
        if (probe_gpu_arm) {
            if (!cuda_event_record(dev_.ev_arm_end, dev_.stream, err)) return false;
        }
    } else if (join_prof) {
        for (uint32_t u = 0; u < num_unique_hits; ++u) total_hit_pairs += hit_cnt[active_hit_exps[u]];
    }
    if (probe_gpu_arm) {
        dev_.arm_probe_hits = num_unique_hits;
        dev_.arm_probe_pending = true;
    }

    // 4. Selective Multi-Token PCIe Miss-Splitting + Promote-in-Place + Concurrent AVX-VNNI CPU!
    //    LPT-sort misses by descending token count: route high-multiplicity pinned misses (cnt >= threshold)
    //    ONCE over copy_stream_ to a promote-in-place victim slot or staging buffer on Blackwell, while
    //    cpu_pool_ crunches cnt < threshold (or unpinned) misses concurrently!
    double layer_cpu_compute_ms = 0.0;
    uint32_t total_miss_pairs_prof = 0;
    uint8_t tok_has_pcie_miss[kMaxPrefillBatch]{};
    uint8_t tok_has_cpu_miss[kMaxPrefillBatch]{};
    const bool direct_mapped_cpu_ret = use_mapped_pub;
    if (overlap_q8) {
        if (num_unique_misses > 0) {
            if (!cuda_event_sync(dev_.ev_pcie_dma_done, err)) return false;
        } else {
            if (!cuda_stream_wait_event(dev_.stream, dev_.ev_pcie_dma_done, err)) return false;
        }
    }
    if (num_unique_misses > 0) {
        if (num_unique_misses > 1u) {
            std::sort(active_miss_exps, active_miss_exps + num_unique_misses, [&](uint32_t a, uint32_t b) {
                return miss_cnt[a] > miss_cnt[b];
            });
        }

        const bool can_pcie_split = (verify_mode && !all_vram && decode_pcie_min_cnt_ > 0u &&
                                     d_decode_pcie_stage_ != nullptr && d_p_unique_slots_ != nullptr &&
                                     cache_base != nullptr && host_base != nullptr);
        const bool severe_spike_now =
            (decode_miss_ema_ >= 0.42f || (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
        const float inplace_hyst = severe_spike_now ? 1.06f : 1.15f;
        const bool gpu_out_zeroed = (use_device_plan || num_unique_hits > 0u);

        uint32_t u_pcie = 0u;
        uint32_t stage_used = 0u;
        uint32_t total_pcie_pairs = 0u;
        PinnedArena::H2DBatchCopy pcie_copies[kMaxDecodePciePerLayer];

        const uint8_t* m_slots[S::kNumExperts];
        uint32_t m_off[S::kNumExperts];
        uint32_t m_cnt[S::kNumExperts];
        uint32_t m_ptok[kMaxPrefillBatch * S::kTopK];
        float m_pw[kMaxPrefillBatch * S::kTopK];
        uint32_t u_cpu_total = 0u;
        uint32_t total_cpu_pairs = 0u;

        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            if (host_base == nullptr) {
                err = "expert cache miss with host expert arena released";
                return false;
            }
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            const uint32_t cnt = miss_cnt[e];
            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            const uint8_t* src_host = host_base + exp_off;
            total_miss_pairs_prof += cnt;

            const bool exp_pinned = can_pcie_split && !shared_.w->is_expert_cpu_only(gid) &&
                                    shared_.w->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes);
            uint8_t* pcie_dst = nullptr;
            if (can_pcie_split && !shared_.w->is_expert_cpu_only(gid) && u_pcie < kMaxDecodePciePerLayer &&
                should_pcie_split_decode_miss(cnt, decode_pcie_min_cnt_, exp_pinned, /*has_target_slot=*/true)) {
                // Promote-in-place first: if this multi-token miss qualifies for VRAM promotion, DMA straight into
                // a race-free victim slot (empty or earlier layer < layer_idx) to eliminate a second PCIe copy!
                if (n_slots >= S::kTopK && promo_queued_bit_[gid] == 0) {
                    const float proj_sc =
                        expert_lrfu_[gid] + static_cast<float>(static_cast<double>(cnt) * lrfu_inv_decay_);
                    const int32_t victim = try_claim_inplace_victim(layer_idx, proj_sc, inplace_hyst);
                    if (victim >= 0) {
                        pcie_dst = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
                        promo_queued_bit_[gid] = 1;
                        in_place_round_promos_.push_back(PendingPromo{static_cast<uint32_t>(victim), gid});
                        ++stats_.decode_pcie_inplace_promos;
                    }
                }
                if (pcie_dst == nullptr && stage_used < decode_pcie_stage_slots_) {
                    pcie_dst = d_decode_pcie_stage_ + static_cast<uint64_t>(stage_used++) * el.slot_bytes;
                }
            }

            if (pcie_dst != nullptr) {
                pcie_copies[u_pcie] = PinnedArena::H2DBatchCopy{pcie_dst, exp_off, el.slot_bytes};
                h_p_unique_slots_[u_pcie] = pcie_dst;
                h_p_unique_off_[u_pcie] = total_pcie_pairs;
                h_p_unique_cnt_[u_pcie] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    h_p_pair_tok_[total_pcie_pairs] = tok;
                    h_p_pair_w_[total_pcie_pairs] = miss_w[e][i];
                    tok_has_pcie_miss[tok] = 1u;
                    ++total_pcie_pairs;
                }
                ++u_pcie;
                ++stats_.decode_pcie_split_experts;
            } else {
                m_slots[u_cpu_total] = src_host;
                m_off[u_cpu_total] = total_cpu_pairs;
                m_cnt[u_cpu_total] = cnt;
                for (uint32_t i = 0; i < cnt; ++i) {
                    const uint32_t tok = miss_tok[e][i];
                    m_ptok[total_cpu_pairs] = tok;
                    m_pw[total_cpu_pairs] = miss_w[e][i];
                    tok_has_cpu_miss[tok] = 1u;
                    ++total_cpu_pairs;
                }
                ++u_cpu_total;
            }
        }

        // Launch PCIe-split GPU misses IMMEDIATELY on stream_ (batched DMA on copy_stream_ overlaps Blackwell compute with cpu_pool_!)
        if (u_pcie > 0u) {
            if (!shared_.w->pinned_experts.copy_h2d_batch_async(pcie_copies, u_pcie, dev_.copy_stream, err)) return false;
            if (!cuda_event_record(dev_.ev_pcie_dma_done, dev_.copy_stream, err)) return false;
            if (!cuda_copy_h2d_async(d_p_unique_slots_, h_p_unique_slots_, 6144u, dev_.stream, err)) return false;
            if (!cuda_stream_wait_event(dev_.stream, dev_.ev_pcie_dma_done, err)) return false;
            bool ok_pcie = false;
            if (use_sm61_q8) {
                ok_pcie = ops::nvfp4_experts_batch_grouped_q8(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie,
                    d_p_pair_tok_, d_p_pair_w_,
                    d_b_mixed_, d_x_q8, d_x_sc, d_inter_q8, d_inter_sc, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, dev_.stream, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_q8_ready=*/gpu_out_zeroed);
            } else {
                ok_pcie = ops::nvfp4_experts_batch_grouped(
                    d_p_unique_slots_, d_p_unique_off_, d_p_unique_cnt_, u_pcie,
                    d_p_pair_tok_, d_p_pair_w_, d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, dev_.stream, err, /*zero_out=*/!gpu_out_zeroed,
                    /*x_f16_dev=*/d_x_bf16_scratch_,
                    /*x_f16_ready=*/true);
            }
            if (!ok_pcie) {
                return false;
            }
            if (join_prof) {
                if (!cuda_event_record(dev_.ev_gpu_done, dev_.stream, err)) return false;
            }
            if (probe_gpu_arm) {
                if (!cuda_event_record(dev_.ev_arm_end, dev_.stream, err)) return false;
            }
        }

        // Concurrently compute remaining cnt < threshold (or unpinned) misses on AVX-VNNI CPU pool!
        if (u_cpu_total > 0u) {
            if (use_mapped_pub) {
                if (!wait_mapped_seq_u32(h_mapped_slot->gpu_q8_done, mapped_q8_target, dev_.stream, /*kick_on_wait=*/false, err)) return false;
            }
            const auto t_cpu0 = std::chrono::steady_clock::now();
            bool igpu_dispatched = false;
            uint32_t u_igpu = 0u;
            if (igpu_enabled_ && dev_.vk_igpu.is_ready() && u_cpu_total >= igpu_min_u_ &&
                batch <= ops::VkIgpuNvfp4::kMaxBatch) {
                if (igpu_frac_ >= 0.99f) {
                    u_igpu = std::min<uint32_t>(u_cpu_total, ops::VkIgpuNvfp4::kMaxUnique);
                } else {
                    u_igpu = std::clamp<uint32_t>(
                        static_cast<uint32_t>(std::lround(static_cast<float>(u_cpu_total) * igpu_frac_)),
                        1u, std::min<uint32_t>(u_cpu_total - 1u, ops::VkIgpuNvfp4::kMaxUnique));
                }
                igpu_dispatched = dev_.vk_igpu.submit_grouped_misses(
                    m_slots, m_off, m_cnt, u_igpu, m_ptok, m_pw, h_b_mixed_, batch);
                if (!igpu_dispatched) u_igpu = 0u;
            }
            const uint32_t u_cpu = u_cpu_total - u_igpu;
            if (u_cpu > 0u) {
                if (use_gpu_q8_f16 && !igpu_dispatched) {
                    const int8_t* q_even_p = use_mapped_pub ? h_mapped_slot->q8_even : reinterpret_cast<const int8_t*>(h_b_q8_pkt_);
                    const int8_t* q_odd_p = use_mapped_pub ? h_mapped_slot->q8_odd : reinterpret_cast<const int8_t*>(h_b_q8_pkt_ + q8_odd_off);
                    const int32_t* q_bias_p = use_mapped_pub ? h_mapped_slot->q8_bias12 : reinterpret_cast<const int32_t*>(h_b_q8_pkt_ + q8_bias_off);
                    const float* q_sc_p = use_mapped_pub ? h_mapped_slot->q8_scales : reinterpret_cast<const float*>(h_b_q8_pkt_ + q8_scale_off);
                    uint16_t* dst_f16_p = direct_mapped_cpu_ret ? h_mapped_slot->cpu_out_f16 : h_b_cpu_out_f16_;
                    dev_.cpu_pool.run_grouped_misses_q8_f16(
                        m_slots, m_off, m_cnt, u_cpu, m_ptok, m_pw,
                        q_even_p, q_odd_p, q_bias_p, q_sc_p,
                        h_b_cpu_out_, dst_f16_p,
                        batch, S::kHiddenSize, S::kMoeInter,
                        el.gate_data_off, el.gate_scale_off,
                        el.up_data_off, el.up_scale_off,
                        el.down_data_off, el.down_scale_off,
                        el.meta_off,
                        join_prof ? &stats_.cpu_prof : nullptr);
                } else {
                    dev_.cpu_pool.run_grouped_misses(m_slots + u_igpu, m_off + u_igpu, m_cnt + u_igpu, u_cpu, m_ptok, m_pw,
                                                 h_b_mixed_, h_b_cpu_out_, batch, S::kHiddenSize, S::kMoeInter,
                                                 el.gate_data_off, el.gate_scale_off,
                                                 el.up_data_off, el.up_scale_off,
                                                 el.down_data_off, el.down_scale_off,
                                                 el.meta_off,
                                                 join_prof ? &stats_.cpu_prof : nullptr);
                }
            }
            if (igpu_dispatched) {
                dev_.vk_igpu.wait_and_accum(h_b_cpu_out_, batch, S::kHiddenSize, /*overwrite=*/(u_cpu == 0u));
            }
            const double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cpu0).count();
            layer_cpu_compute_ms = cpu_ms;
            stats_.miss_h2d_ms += cpu_ms;
            if (join_prof) {
                if (!cuda_event_record(dev_.ev_pre_h2d, dev_.stream, err)) return false;
            }
            if (use_gpu_q8_f16 && !igpu_dispatched) {
                if (direct_mapped_cpu_ret) {
                    std::atomic_thread_fence(std::memory_order_release);
                } else if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_f16_, batch * S::kHiddenSize * sizeof(uint16_t), dev_.stream, err)) {
                    return false;
                }
            } else {
                if (!cuda_copy_h2d_async(d_b_tmp8192_, h_b_cpu_out_, batch * S::kHiddenSize * sizeof(float), dev_.stream, err))
                    return false;
            }
        } else if (join_prof) {
            if (!cuda_event_record(dev_.ev_pre_h2d, dev_.stream, err)) return false;
        }
    } else {
        if (join_prof) {
            if (!cuda_event_record(dev_.ev_pre_h2d, dev_.stream, err)) return false;
        }
    }
    const auto t_cpu_ready = join_prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

    // Defer heap_update() and promo_queue_ scanning
    // out of the per-layer join bubble into a flat L1-resident 40x128 RoundLayerLog flushed during idle-DDR5!
    const bool defer_bookkeeping = (verify_mode && !all_vram);
    if (defer_bookkeeping) {
        auto& log = round_layer_log_[layer_idx];
        log.valid = 1u;
        log.cpu_compute_ms = static_cast<float>(layer_cpu_compute_ms);
        const uint32_t nh = std::min<uint32_t>(num_unique_hits, kRoundLogMaxEntries);
        log.n_hits = static_cast<uint8_t>(nh);
        for (uint32_t u = 0u; u < nh; ++u) {
            const uint32_t e = active_hit_exps[u];
            log.hit_exp[u] = static_cast<uint8_t>(e);
            log.hit_cnt[u] = hit_cnt[e];
            expert_session_hits_[layer_idx * S::kNumExperts + e] += static_cast<double>(hit_cnt[e]);
        }
        const uint32_t nm = std::min<uint32_t>(num_unique_misses, kRoundLogMaxEntries);
        log.n_misses = static_cast<uint8_t>(nm);
        for (uint32_t u = 0u; u < nm; ++u) {
            const uint32_t e = active_miss_exps[u];
            log.miss_exp[u] = static_cast<uint8_t>(e);
            log.miss_cnt[u] = miss_cnt[e];
            expert_session_hits_[layer_idx * S::kNumExperts + e] += static_cast<double>(miss_cnt[e]);
        }
        round_log_has_pending_ = true;
    } else {
        const double est_gpu_ms = 0.023 + 0.00644 * static_cast<double>(num_unique_hits);
        const double exp_mult = (num_unique_misses > 0 && layer_cpu_compute_ms > est_gpu_ms) ? 1.25 : 1.00;
        const double scale = exp_mult * lrfu_inv_decay_;
        for (uint32_t u = 0; u < num_unique_hits; ++u) {
            const uint32_t e = active_hit_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += static_cast<double>(hit_cnt[e]);
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(hit_cnt[e]) * scale);
            const int32_t slot = expert_to_slot_[gid];
            if (slot >= 0) heap_update(static_cast<uint32_t>(slot));
        }
        for (uint32_t u = 0; u < num_unique_misses; ++u) {
            const uint32_t e = active_miss_exps[u];
            const uint32_t gid = layer_idx * S::kNumExperts + e;
            expert_session_hits_[gid] += static_cast<double>(miss_cnt[e]);
            expert_lrfu_[gid] += static_cast<float>(static_cast<double>(miss_cnt[e]) * scale);
        }
    }

    // 5. Fuse GPU hits + PCIe-split GPU misses + CPU misses + gated shared expert for ALL tokens in ONE launch
    //    (or defer directly into forward_chunk()'s fused moe_combine_post_residual_rmsnorm).
    (void) tok_has_miss;
    uint32_t has_gpu_mask = 0u;
    uint32_t has_cpu_mask = 0u;
    for (uint32_t t = 0; t < batch; ++t) {
        if (tok_n_hit[t] > 0 || tok_has_pcie_miss[t] != 0u) has_gpu_mask |= (1u << t);
        if (tok_has_cpu_miss[t] != 0u) has_cpu_mask |= (1u << t);
    }
    const bool cpu_ret_f16 = (has_cpu_mask != 0u && use_gpu_q8_f16);
    if (pending_combine != nullptr && pending_combine->defer_combine) {
        pending_combine->has_gpu_mask = has_gpu_mask;
        pending_combine->has_cpu_mask = has_cpu_mask;
        pending_combine->cpu_out_f16 = cpu_ret_f16;
        pending_combine->mapped_cpu_out_f16 =
            (direct_mapped_cpu_ret && d_mapped_slot != nullptr) ? d_mapped_slot->cpu_out_f16 : nullptr;
        pending_combine->valid = true;
    } else if (cpu_ret_f16) {
        if (direct_mapped_cpu_ret) {
            if (!kernels::add_gated_shared_batch_f16_cpu_mapped(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                                                d_mapped_slot->cpu_out_f16,
                                                                has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, dev_.stream, err)) {
                return false;
            }
        } else if (!kernels::add_gated_shared_batch_f16_cpu(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                                            reinterpret_cast<const uint16_t*>(d_b_tmp8192_),
                                                            has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, dev_.stream, err)) {
            return false;
        }
    } else {
        if (!kernels::add_gated_shared_batch(d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                                             has_cpu_mask ? d_b_tmp8192_ : nullptr,
                                             has_gpu_mask, has_cpu_mask, S::kHiddenSize, batch, dev_.stream, err)) {
            return false;
        }
    }
    if (join_prof) {
        if (!cuda_event_record(dev_.ev_combine_done, dev_.stream, err)) return false;
        if (!cuda_event_sync(dev_.ev_combine_done, err)) return false;
        const double g_ms = static_cast<double>(cuda_event_elapsed_ms(dev_.ev_router, dev_.ev_gpu_done));
        update_gpu_arm_ema(gpu_base_ms_, gpu_per_hit_ms_, num_unique_hits, g_ms);
        const double join_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(dev_.ev_router, dev_.ev_pre_h2d));
        const double cpu_bubble_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(dev_.ev_gpu_done, dev_.ev_pre_h2d)));
        const double ret_comb_ms = std::max(0.0, static_cast<double>(cuda_event_elapsed_ms(dev_.ev_pre_h2d, dev_.ev_combine_done)));
        const double c_ms = std::chrono::duration<double, std::milli>(t_cpu_ready - t_rtr_ready).count();
        auto& lj = stats_.layer_join[layer_idx];
        lj.calls += 1;
        lj.hit_pairs += total_hit_pairs;
        lj.miss_pairs += total_miss_pairs_prof;
        lj.unique_hits += num_unique_hits;
        lj.unique_misses += num_unique_misses;
        lj.gpu_arm_ms += g_ms;
        lj.cpu_arm_ms += c_ms;
        lj.cpu_compute_ms += layer_cpu_compute_ms;
        lj.join_max_ms += std::max(g_ms, c_ms);
        lj.join_gpu_ms += join_gpu_ms;
        lj.cpu_bubble_ms += cpu_bubble_ms;
        lj.gpu_excess_ms += std::max(0.0, g_ms - c_ms);
        lj.return_combine_ms += ret_comb_ms;
        if (c_ms > g_ms) lj.cpu_bound_calls += 1;
    }

    // 6. Reuse-Gated Round-Boundary Expert Promotion (planned off-path after lm_head!):
    //    deferred to apply_deferred_round_bookkeeping() in idle-DDR5 window.
    if (!defer_bookkeeping && num_unique_misses > 0 && n_slots >= S::kTopK) {
        if (expert_last_miss_step_.size() != S::kTotalExperts) {
            expert_last_miss_step_.assign(S::kTotalExperts, 0u);
        }
        const uint32_t cur_step = static_cast<uint32_t>(lrfu_step_counter_);
        const bool cache_full = (free_slot_cursor_ >= n_slots);
        if (cache_full && verify_mode) {
            const bool severe_spike = (decode_miss_ema_ >= 0.42f ||
                                       (rounds_since_prefill_ <= 4u && decode_miss_ema_ >= 0.30f));
            const float min_victim_sc = heap_min_score();
            constexpr uint32_t kMaxLayerPromoCand = 2u;
            uint32_t cand_gids[kMaxLayerPromoCand]{};
            float cand_scores[kMaxLayerPromoCand]{};
            uint32_t n_cand = 0u;

            for (uint32_t mi = 0; mi < num_unique_misses; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (shared_.w->is_expert_cpu_only(gid)) continue;
                const uint32_t prev_step = expert_last_miss_step_[gid];
                expert_last_miss_step_[gid] = cur_step;
                const uint32_t steps_since =
                    (prev_step > 0u && cur_step >= prev_step) ? (cur_step - prev_step) : 0xFFFFFFFFu;
                const float sc = expert_lrfu_[gid];
                if (promo_queued_bit_[gid] != 0) continue;
                if (!should_admit_expert_swap(sc, min_victim_sc, miss_cnt[e], steps_since, severe_spike)) {
                    miss_seen_bit_[gid] = 1;
                    continue;
                }

                // Keep top kMaxLayerPromoCand candidates in this layer by LRFU score.
                if (n_cand < kMaxLayerPromoCand) {
                    uint32_t pos = n_cand++;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                } else if (sc > cand_scores[kMaxLayerPromoCand - 1u]) {
                    uint32_t pos = kMaxLayerPromoCand - 1u;
                    while (pos > 0u && cand_scores[pos - 1u] < sc) {
                        cand_scores[pos] = cand_scores[pos - 1u];
                        cand_gids[pos] = cand_gids[pos - 1u];
                        --pos;
                    }
                    cand_scores[pos] = sc;
                    cand_gids[pos] = gid;
                }
            }
            for (uint32_t ci = 0u; ci < n_cand; ++ci) {
                const uint32_t gid = cand_gids[ci];
                promo_queued_bit_[gid] = 1;
                promo_queue_.push_back(gid);
            }
        } else {
            auto is_used = [&](int32_t s) {
                for (uint32_t i = 0; i < n_used_slots; ++i) if (layer_used_slots[i] == s) return true;
                for (const auto& ps : promo_ring_) if (ps.active && static_cast<int32_t>(ps.vram_slot) == s) return true;
                return false;
            };
            uint32_t promoted_this_layer = 0;
            const uint32_t max_promo = cache_full ? 1u : 8u;
            for (uint32_t mi = 0; mi < num_unique_misses && promoted_this_layer < max_promo; ++mi) {
                const uint32_t e = active_miss_exps[mi];
                const uint32_t gid = layer_idx * S::kNumExperts + e;
                if (shared_.w->is_expert_cpu_only(gid)) continue;
                if (promo_queued_bit_[gid] != 0) continue;
                if (cache_full && miss_cnt[e] < 2u) {
                    if (miss_seen_bit_[gid] == 0) {
                        miss_seen_bit_[gid] = 1;
                        continue;
                    }
                    miss_seen_bit_[gid] = 0;
                }
                bool in_flight = false;
                PromoSlot* free_ps = nullptr;
                for (auto& ps : promo_ring_) {
                    if (ps.active && ps.expert_gid == gid) in_flight = true;
                    if (!ps.active && !free_ps) free_ps = &ps;
                }
                if (in_flight) continue;
                if (!free_ps) break;

                int32_t victim = -1;
                if (free_slot_cursor_ < n_slots) {
                    victim = static_cast<int32_t>(free_slot_cursor_++);
                } else if (!lrfu_policy_.empty()) {
                    const float min_sc = heap_min_score();
                    if (expert_lrfu_[gid] >= min_sc * 1.05f) {
                        // Fixed stack scratch: at most kMaxHeapSkip slots are popped before giving up.
                        constexpr uint32_t kMaxHeapSkip = 16u;
                        std::array<uint32_t, kMaxHeapSkip> skipped{};
                        uint32_t n_skipped = 0u;
                        while (!lrfu_policy_.empty()) {
                            const int32_t cand = heap_pop_min();
                            if (cand < 0) break;
                            if (!is_used(cand)) {
                                const int32_t eg = slot_to_expert_[cand];
                                const float sc = (eg >= 0) ? expert_lrfu_[eg] : -1.0f;
                                if (expert_lrfu_[gid] >= sc * 1.05f) {
                                    victim = cand;
                                } else {
                                    EXTENSA_ASSERT(n_skipped < kMaxHeapSkip);
                                    skipped[n_skipped++] = static_cast<uint32_t>(cand);
                                }
                                break;
                            }
                            EXTENSA_ASSERT(n_skipped < kMaxHeapSkip);
                            skipped[n_skipped++] = static_cast<uint32_t>(cand);
                            if (n_skipped >= kMaxHeapSkip) break;
                        }
                        for (uint32_t si = 0u; si < n_skipped; ++si) heap_push(skipped[si]);
                    }
                }
                if (victim < 0) continue;

                const int32_t old_exp = slot_to_expert_[victim];
                if (old_exp >= 0) expert_to_slot_[old_exp] = -1;
                slot_to_expert_[victim] = -1;
                device_expert_map_dirty_ = true;
                if (!cuda_event_record(free_ps->ev_wait, dev_.stream, err)) return false;
                if (!cuda_stream_wait_event(dev_.copy_stream, free_ps->ev_wait, err)) return false;
                const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(victim) * el.slot_bytes;
                if (shared_.w->pinned_experts.is_range_fully_pinned(exp_off, el.slot_bytes)) {
                    if (!shared_.w->pinned_experts.copy_h2d_async(dst_vram, exp_off, el.slot_bytes, dev_.copy_stream, err)) return false;
                } else {
                    std::memcpy(free_ps->h_bounce, host_base + exp_off, el.slot_bytes);
                    if (!cuda_copy_h2d_async(dst_vram, free_ps->h_bounce, el.slot_bytes, dev_.copy_stream, err)) return false;
                }
                if (!cuda_event_record(free_ps->ev_done, dev_.copy_stream, err)) return false;
                free_ps->vram_slot = static_cast<uint32_t>(victim);
                free_ps->expert_gid = gid;
                free_ps->active = true;
                ++promoted_this_layer;
            }
            if (deterministic_promotions_ && !drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
