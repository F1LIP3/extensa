#include "engine_prefill_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include <cstring>

namespace extensa::models::qwen4_moe {

PrefillMoeSplit plan_prefill_moe_split(const uint32_t* sorted_miss_cnts,
                                       uint32_t n_miss,
                                       uint32_t batch,
                                       uint32_t resident_pairs,
                                       float env_cpu_share,
                                       bool fp4_tc_active,
                                       bool experts_pinned,
                                       float s57_cpu_pace) {
    PrefillMoeSplit out{};
    if (n_miss == 0u || batch == 0u || sorted_miss_cnts == nullptr) return out;
    uint32_t total_miss_pairs = 0u;
    for (uint32_t i = 0u; i < n_miss; ++i) total_miss_pairs += sorted_miss_cnts[i];
    out.gpu_experts = n_miss;
    out.gpu_pairs = total_miss_pairs;

    if (env_cpu_share == 0.0f) return out;
    if (env_cpu_share > 0.0f) {
        const float pace = std::clamp(s57_cpu_pace, PrefillS57Pacer::kMinScale, PrefillS57Pacer::kMaxScale);
        const float clamped = std::clamp(env_cpu_share * pace, 0.0f, 1.0f);
        const uint32_t want = static_cast<uint32_t>(std::lround(static_cast<double>(n_miss) * clamped));
        const uint32_t n_cpu = std::min<uint32_t>(n_miss, want);
        uint32_t c_pairs = 0u;
        for (uint32_t i = 0u; i < n_cpu; ++i) c_pairs += sorted_miss_cnts[i];
        out.cpu_experts = n_cpu;
        out.gpu_experts = n_miss - n_cpu;
        out.cpu_pairs = c_pairs;
        out.gpu_pairs = total_miss_pairs - c_pairs;
        return out;
    }

    // Calibrated auto-tuned split:
    // - On pinned RAM + Blackwell FP4 TC at batch >= 1024, GPU MoE runs at ~70-100+ TFLOPS and 4x32=128 missed experts
    //   prefetch asynchronously during dense compute at ~24 GB/s; offloading low-multiplicity misses to CPU adds a
    //   2-way activation PCIe round-trip (BF16 D2H + FP16 H2D), steals 1 prefetch stage buffer (-32 free prefetched
    //   experts), and contends on host DDR5 with PCIe DMA. Keep 100% of misses on GPU in auto mode!
    // - On pageable/mmap host RAM (no async top-of-layer prefetch overlap, slower ~11 GB/s PCIe), offload up to 50%
    //   of low-multiplicity misses to CPU (budget_frac = 0.85), paced dynamically by Stage 57 closed-loop feedback.
    // - On pinned RAM without FP4 TC at large batches (>2048), cap CPU at <=25% of misses (<=48 experts) with strict
    //   0.55x wall-time headroom AND require saved weight bytes >= 1.5x the FP16 output H2D bytes.
    if (experts_pinned && fp4_tc_active && batch >= 1024u) {
        return out;
    }
    const double pace = static_cast<double>(
        std::clamp(s57_cpu_pace, PrefillS57Pacer::kMinScale, PrefillS57Pacer::kMaxScale));
    const bool pinned_large = experts_pinned && (batch > 2048u);
    const uint32_t max_cpu_exps = pinned_large
                                      ? std::min<uint32_t>(n_miss / 4u, 48u)
                                      : std::max<uint32_t>(1u, (n_miss + 1u) / 2u);
    const double gpu_ms_per_pair = fp4_tc_active ? 0.00010 : 0.00048;
    const double pcie_ms_per_exp = experts_pinned ? 0.068 : 0.145;
    const double budget_frac = std::clamp((pinned_large ? 0.55 : (experts_pinned ? 0.70 : 0.85)) * pace, 0.12, 1.15);
    const double cpu_base_ms = 0.0004 * static_cast<double>(batch);

    uint32_t best_cpu = 0u;
    uint32_t best_cpu_pairs = 0u;
    uint32_t run_cpu_pairs = 0u;
    for (uint32_t i = 0u; i < max_cpu_exps; ++i) {
        run_cpu_pairs += sorted_miss_cnts[i];
        const uint32_t c_exps = i + 1u;
        const uint32_t g_exps = n_miss - c_exps;
        const uint32_t g_pairs = resident_pairs + (total_miss_pairs - run_cpu_pairs);

        const double est_cpu_ms = cpu_base_ms + 0.055 * static_cast<double>(c_exps) +
                                  0.0042 * static_cast<double>(run_cpu_pairs);
        const double est_pcie_ms = pcie_ms_per_exp * static_cast<double>(g_exps);
        const double est_gpu_comp_ms = 0.012 * static_cast<double>(g_exps) +
                                       gpu_ms_per_pair * static_cast<double>(g_pairs);
        const double est_gpu_ms = std::max(est_pcie_ms, est_gpu_comp_ms);
        if (est_cpu_ms <= est_gpu_ms * budget_frac) {
            best_cpu = c_exps;
            best_cpu_pairs = run_cpu_pairs;
        } else {
            break;
        }
    }

    // On pinned RAM, require saved weight PCIe bytes to comfortably exceed the FP16 activation H2D copy.
    if (experts_pinned && best_cpu > 0u && batch > 512u) {
        const uint64_t saved_weight_bytes = static_cast<uint64_t>(best_cpu) * Qwen4A3BShape::kExpertSlotBytes;
        const uint64_t act_h2d_bytes = static_cast<uint64_t>(batch) * Qwen4A3BShape::kHiddenSize * sizeof(uint16_t);
        const uint64_t min_saved = pinned_large ? (act_h2d_bytes * 3ull / 2ull) : (act_h2d_bytes * 5ull / 4ull);
        if (saved_weight_bytes < min_saved) {
            best_cpu = 0u;
            best_cpu_pairs = 0u;
        }
    }

    out.cpu_experts = best_cpu;
    out.gpu_experts = n_miss - best_cpu;
    out.cpu_pairs = best_cpu_pairs;
    out.gpu_pairs = total_miss_pairs - best_cpu_pairs;
    return out;
}

// Safety net for >4K chunked prefill: streams any deferred low-water tail slots back from host
// so cancellation / error / fallback / reset exits never leave scratch-overwritten "resident" slots.
bool Qwen4Engine::flush_deferred_borrowed_slots(std::string& err) {
    if (deferred_active_slots_ == 0xFFFFFFFFu) return true;
    if (deferred_active_slots_ >= active_expert_slots_) {
        deferred_active_slots_ = 0xFFFFFFFFu;
        return true;
    }
    const uint8_t* host_base = shared_.w->pinned_experts.host_base();
    uint8_t* cache_base = shared_.w->expert_cache_vram.base();
    const uint64_t slot_bytes = shared_.w->expert_layout.slot_bytes;
    const bool file_backed = shared_.w->pinned_experts.is_file_backed();
    if (host_base == nullptr || cache_base == nullptr) {
        deferred_active_slots_ = 0xFFFFFFFFu;
        return true;
    }
    auto invalidate_deferred_tail = [&]() {
        for (uint32_t s = deferred_active_slots_; s < active_expert_slots_; ++s) {
            const int32_t gid = slot_to_expert_[s];
            if (gid >= 0) {
                expert_to_slot_[gid] = -1;
                slot_to_expert_[s] = -1;
            }
        }
        if (free_slot_cursor_ > deferred_active_slots_) free_slot_cursor_ = deferred_active_slots_;
        device_expert_map_dirty_ = true;
        heap_rebuild();
    };
    if (!cuda_stream_sync(dev_.stream, err)) { invalidate_deferred_tail(); return false; }
    dev_.arm_probe_pending = false;  // stream_ synced; ev_arm_start_/end_ free for Stage 57 prefill pacing
    if (!cuda_stream_sync(dev_.copy_stream, err)) { invalidate_deferred_tail(); return false; }
    for (uint32_t s = deferred_active_slots_; s < active_expert_slots_; ++s) {
        const int32_t gid = slot_to_expert_[s];
        if (gid < 0) continue;
        const uint64_t exp_off = static_cast<uint64_t>(gid) * slot_bytes;
        if (file_backed) {
            shared_.w->pinned_experts.advise_willneed(exp_off, slot_bytes);
        }
        uint8_t* dst = cache_base + static_cast<uint64_t>(s) * slot_bytes;
        if (!shared_.w->pinned_experts.copy_h2d_async(dst, exp_off, slot_bytes, dev_.copy_stream, err)) {
            invalidate_deferred_tail();
            return false;
        }
    }
    device_expert_map_dirty_ = true;
    if (!cuda_stream_sync(dev_.copy_stream, err)) {
        invalidate_deferred_tail();
        return false;
    }
    deferred_active_slots_ = 0xFFFFFFFFu;
    return true;
}

void Qwen4Engine::PrefillChunk::init_prompt_hits() {
    // Stage 4 C2: Track per-expert prompt hits separately so long prefills never poison expert_lrfu_ scale,
    // and seed the n_borrow restored tail slots with the hottest prompt experts at 0 ms extra TTFT!
    prompt_hits.assign(S::kTotalExperts, 0.0f);
    // Capacity alone isn't residency: tail borrowing and partial warm profiles
    // can leave holes. Only a complete map makes stage 0 idle for the whole pass.
    resident_map = active_slots >= S::kTotalExperts && !has_sc6_outliers &&
        engine.d_expert_to_slot_ && ws.h_route_hits != nullptr &&
        std::all_of(engine.expert_to_slot_.begin(), engine.expert_to_slot_.end(), [limit = active_slots](int32_t s) {
            return s >= 0 && static_cast<uint32_t>(s) < limit;
        });
}

void Qwen4Engine::PrefillChunk::collect_gpu_hits() {
    if (!have_gpu_hits) return;
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        if (!gpu_routed[l]) continue;
        for (uint32_t e = 0; e < S::kNumExperts; ++e) {
            const uint32_t gid = l * S::kNumExperts + e;
            prompt_hits[gid] = ws.h_route_hits[gid];
            engine.expert_session_hits_[gid] += ws.h_route_hits[gid];
        }
    }
}

// Restore or seed the borrowed tail, and detach the BLAS workspace.
bool Qwen4Engine::PrefillChunk::restore_borrowed_slots(std::string& rerr, bool apply_prompt_seed) {
    uint32_t uncertain_from = active_slots;
    engine.deferred_active_slots_ = std::min(engine.deferred_active_slots_, uncertain_from);
    auto invalidate_uncertain_tail = [&]() {
        engine.deferred_active_slots_ = std::min(engine.deferred_active_slots_, uncertain_from);
        for (uint32_t s = uncertain_from; s < n_slots; ++s) {
            const int32_t gid = engine.slot_to_expert_[s];
            if (gid >= 0) {
                engine.expert_to_slot_[gid] = -1;
                engine.slot_to_expert_[s] = -1;
            }
        }
        if (engine.free_slot_cursor_ > uncertain_from) engine.free_slot_cursor_ = uncertain_from;
        engine.device_expert_map_dirty_ = true;
        engine.heap_rebuild();
    };
    if (!engine.sync_commit_stream(rerr)) {
        std::string berr;
        (void) engine.dev_.blas.set_workspace(nullptr, 0, berr);
        invalidate_uncertain_tail();
        return false;
    }
    if (!cuda_stream_sync(engine.dev_.stream, rerr)) {
        std::string berr;
        (void) engine.dev_.blas.set_workspace(nullptr, 0, berr);
        invalidate_uncertain_tail();
        return false;
    }
    if (!cuda_stream_sync(engine.dev_.copy_stream, rerr)) {
        std::string berr;
        (void) engine.dev_.blas.set_workspace(nullptr, 0, berr);
        invalidate_uncertain_tail();
        return false;
    }
    if (!engine.dev_.blas.set_workspace(nullptr, 0, rerr)) {
        invalidate_uncertain_tail();
        return false;
    }

    if (!apply_prompt_seed) {
        if (file_backed_experts) {
            for (uint32_t s = active_slots; s < n_slots; ++s) {
                const int32_t gid = engine.slot_to_expert_[s];
                if (gid >= 0) {
                    engine.shared_.w->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * el.slot_bytes,
                                                       el.slot_bytes);
                }
            }
        }
        std::vector<PinnedArena::H2DBatchCopy> restore_copies;
        restore_copies.reserve(n_slots - active_slots);
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t gid = engine.slot_to_expert_[s];
            if (gid >= 0) {
                const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * el.slot_bytes;
                restore_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            }
        }
        if (!restore_copies.empty()) {
            if (!engine.shared_.w->pinned_experts.copy_h2d_batch_async(restore_copies.data(), restore_copies.size(), engine.dev_.copy_stream, rerr)) {
                invalidate_uncertain_tail();
                return false;
            }
        }
        if (!cuda_stream_sync(engine.dev_.copy_stream, rerr)) {
            invalidate_uncertain_tail();
            return false;
        }
        engine.deferred_active_slots_ = 0xFFFFFFFFu;
        return true;
    }

    collect_gpu_hits();
    // Normalize prompt hits and blend with normalized warm/prior LRFU scores (bounded, scale-free!)
    float p_max = 0.0f;
    float w_max = 0.0f;
    for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
        if (prompt_hits[g] > p_max) p_max = prompt_hits[g];
        if (engine.expert_lrfu_[g] > w_max) w_max = engine.expert_lrfu_[g];
    }
    if (p_max > 0.0f) {
        const float alpha = std::min(0.75f, static_cast<float>(batch) / 512.0f);
        const float inv_p = 1.0f / p_max;
        if (w_max > 0.0f) {
            const float inv_w = 1.0f / w_max;
            for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                engine.expert_lrfu_[g] = 12.0f * ((1.0f - alpha) * (engine.expert_lrfu_[g] * inv_w) + alpha * (prompt_hits[g] * inv_p));
            }
        } else {
            for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                engine.expert_lrfu_[g] = 12.0f * (prompt_hits[g] * inv_p);
            }
        }
        engine.lrfu_inv_decay_ = 1.0;
        engine.rounds_since_prefill_ = 0;
        engine.decode_miss_ema_ = 0.25f;
    }

    // Collect all non-resident candidates sorted descending by blended prompt+warm score.
    // First detach any previously occupied borrowed tail slots [active_slots .. n_slots-1].
    uint32_t borrowed_occupied = 0u;
    for (uint32_t s = active_slots; s < n_slots; ++s) {
        const int32_t old_gid = engine.slot_to_expert_[s];
        if (old_gid >= 0) {
            engine.expert_to_slot_[old_gid] = -1;
            engine.slot_to_expert_[s] = -1;
            ++borrowed_occupied;
        }
    }
    std::vector<uint32_t> cand_nonres;
    cand_nonres.reserve(S::kTotalExperts);
    for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
        if (engine.expert_to_slot_[g] < 0 && !engine.shared_.w->is_expert_cpu_only(g) && engine.expert_lrfu_[g] > 0.0f) cand_nonres.push_back(g);
    }

    if (engine.free_slot_cursor_ < n_slots) {
        // Cold-start / partially-filled cache: NEVER jump free_slot_cursor_ over empty slots!
        // If free_slot_cursor_ overlapped borrowed tail [active_slots..n_slots-1], rewind to active_slots first.
        if (engine.free_slot_cursor_ > active_slots) engine.free_slot_cursor_ = active_slots;
        // Track the earliest slot modified by cold-fill so copy/sync failure invalidates [uncertain_from..n_slots).
        uncertain_from = std::min(uncertain_from, engine.free_slot_cursor_);
        engine.deferred_active_slots_ = std::min(engine.deferred_active_slots_, uncertain_from);
        // Fill up to min(eff_borrow, remaining_free) contiguous slots starting at free_slot_cursor_
        // with the hottest prompt experts (~30 ms), keeping the rest genuinely free for decode!
        const uint32_t fill_n = std::min<uint32_t>({n_slots - engine.free_slot_cursor_, eff_borrow,
                                                    static_cast<uint32_t>(cand_nonres.size())});
        if (fill_n > 0u) {
            std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + fill_n, cand_nonres.end(),
                              [&](uint32_t a, uint32_t b) { return engine.expert_lrfu_[a] > engine.expert_lrfu_[b]; });
            if (file_backed_experts) {
                for (uint32_t i = 0u; i < fill_n; ++i) {
                    engine.shared_.w->pinned_experts.advise_willneed(static_cast<uint64_t>(cand_nonres[i]) * el.slot_bytes,
                                                       el.slot_bytes);
                }
            }
            std::vector<PinnedArena::H2DBatchCopy> fill_copies;
            fill_copies.reserve(fill_n);
            for (uint32_t i = 0u; i < fill_n; ++i) {
                const uint32_t s = engine.free_slot_cursor_++;
                const uint32_t gid = cand_nonres[i];
                engine.slot_to_expert_[s] = static_cast<int32_t>(gid);
                engine.expert_to_slot_[gid] = static_cast<int32_t>(s);
                const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
                uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * el.slot_bytes;
                fill_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            }
            if (!fill_copies.empty()) {
                if (!engine.shared_.w->pinned_experts.copy_h2d_batch_async(fill_copies.data(), fill_copies.size(), engine.dev_.copy_stream, rerr)) {
                    invalidate_uncertain_tail();
                    return false;
                }
            }
        }
    } else {
        // Full warm cache: refill the eff_borrow borrowed tail slots [active_slots .. n_slots-1]
        // with the top non-resident blended experts (0 ms extra TTFT vs naive restore!).
        const uint32_t want_top = std::min<uint32_t>(static_cast<uint32_t>(cand_nonres.size()), eff_borrow);
        if (want_top > 0u) {
            std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + want_top, cand_nonres.end(),
                              [&](uint32_t a, uint32_t b) { return engine.expert_lrfu_[a] > engine.expert_lrfu_[b]; });
        }
        if (file_backed_experts) {
            for (uint32_t i = 0u; i < want_top && active_slots + i < n_slots; ++i) {
                engine.shared_.w->pinned_experts.advise_willneed(static_cast<uint64_t>(cand_nonres[i]) * el.slot_bytes,
                                                   el.slot_bytes);
            }
        }
        uint32_t c_idx = 0u;
        std::vector<PinnedArena::H2DBatchCopy> refill_copies;
        refill_copies.reserve(want_top);
        for (uint32_t s = active_slots; s < n_slots && c_idx < want_top; ++s, ++c_idx) {
            const uint32_t gid = cand_nonres[c_idx];
            engine.slot_to_expert_[s] = static_cast<int32_t>(gid);
            engine.expert_to_slot_[gid] = static_cast<int32_t>(s);
            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            uint8_t* dst_vram = cache_base + static_cast<uint64_t>(s) * el.slot_bytes;
            refill_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
        }
        if (!refill_copies.empty()) {
            if (!engine.shared_.w->pinned_experts.copy_h2d_batch_async(refill_copies.data(), refill_copies.size(), engine.dev_.copy_stream, rerr)) {
                invalidate_uncertain_tail();
                return false;
            }
        }
        (void) borrowed_occupied;
    }

    engine.device_expert_map_dirty_ = true;
    engine.heap_rebuild();
    engine.seed_promo_backlog(prompt_hits);
    if (!cuda_stream_sync(engine.dev_.copy_stream, rerr)) {
        invalidate_uncertain_tail();
        return false;
    }
    engine.deferred_active_slots_ = 0xFFFFFFFFu;
    return true;
}

void Qwen4Engine::PrefillChunk::init_moe() {
    res_waves.reserve(8);
    miss_waves.reserve(16);
    if (hybrid_cpu_enabled || has_sc6_outliers) {
        cpu_slots.reserve(S::kNumExperts);
        cpu_uoff.reserve(S::kNumExperts);
        cpu_ucnt.reserve(S::kNumExperts);
    }
    if (has_sc6_outliers) {
        for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
            for (uint32_t e = 0u; e < S::kNumExperts; ++e) {
                if (engine.shared_.w->is_expert_cpu_only(l * S::kNumExperts + e)) {
                    layer_has_cpu_only[l] = 1u;
                    break;
                }
            }
        }
    }

    for (uint32_t s = 0; s < kMaxStageBufs; ++s) {
        ev_h2d[s] = engine.promo_ring_[s].ev_done;
        ev_comp[s] = engine.promo_ring_[s].ev_wait;
    }
    ev_bounce[0] = engine.promo_ring_[6].ev_done;
    ev_bounce[1] = engine.promo_ring_[7].ev_done;
    moe_subprofile = engine.shared_.cfg.moe_subprofile;

    {
        std::string derr;
        (void) cuda_get_device(cur_cuda_dev, derr);
    }
}

void Qwen4Engine::PrefillChunk::configure_moe_dispatch() {
    use_fp4_opt =
        !pf_f32 && (batch >= 1024u) && ops::prefill_fp4_tc_enabled() &&
        ((S::kHiddenSize & 127u) == 0u) && ((S::kMoeInter & 127u) == 0u) &&
        (ops::nvfp4_opt_act_scratch_bytes(batch, S::kHiddenSize) <= (32ull << 20)) &&
        (ops::nvfp4_opt_inter_scratch_bytes(kMaxWavePairs, S::kMoeInter, 2048u) <= (32ull << 20));
    // The optimized kernels use packed intermediates in primary, not the 16K-pair
    // half buffer. Amortize tile-table builds and tail waves on large-L2 devices.
    constexpr uint32_t kPackedWavePairs = 3u * kMaxWavePairs;
    fallback_wave_cap = large_tiles && use_fp4_opt &&
        ops::nvfp4_opt_inter_scratch_bytes(kPackedWavePairs, S::kMoeInter,
                                           S::kNumExperts + (kPackedWavePairs >> 7)) <= (32ull << 20)
        ? kPackedWavePairs : kMaxWavePairs;
    // After shared-down, primary and extra are both dead up to the BLAS workspace.
    // Pack X at the high end so the 40 MiB + table intermediate can span both.
    packed_x = ops::nvfp4_opt_act_scratch_bytes(batch, S::kHiddenSize);
    packed_inter = ops::nvfp4_opt_inter_scratch_bytes(
        ws.total_pairs_cap, S::kMoeInter, S::kNumExperts + (ws.total_pairs_cap >> 7));
    full_wave_fits = large_tiles && use_fp4_opt && packed_x + packed_inter <= ws.packed_capacity;

    // Only run speculative top-of-layer prefetch when host experts are truly pinned (true async DMA),
    // OR for unpinned tail layers via the 2x4-slot pinned h_promo_bounce_ background feeder thread!
    enable_expert_prefetch = (batch >= 512u) && experts_pinned;
    can_unpinned_bounce =
        !file_backed_experts && (batch >= 512u) && (engine.h_promo_bounce_ != nullptr);
    build_layer_prefetch_plan(0u, cur_plan);
}

void Qwen4Engine::PrefillChunk::build_layer_prefetch_plan(uint32_t layer_idx, LayerPrefetchPlan& out) {
    out.layer_pinned = engine.shared_.w->pinned_experts.is_range_fully_pinned(
        static_cast<uint64_t>(layer_idx) * S::kNumExperts * el.slot_bytes,
        static_cast<uint64_t>(S::kNumExperts) * el.slot_bytes);
    out.layer_hybrid_cpu =
        hybrid_cpu_enabled && !(env_cpu_share < 0.0f && out.layer_pinned && use_fp4_opt && batch >= 1024u);
    out.use_bounce = (!out.layer_pinned && can_unpinned_bounce);
    const bool allow_pref = (enable_expert_prefetch && out.layer_pinned) || out.use_bounce;
    out.layer_pref_bufs = (!allow_pref)
                              ? 0u
                              : ((out.layer_hybrid_cpu && env_cpu_share >= 0.999f)
                                     ? 0u
                                     : (out.layer_hybrid_cpu
                                            ? ((ws.n_stage_bufs >= 4u) ? (ws.n_stage_bufs - 1u) : 1u)
                                            : ws.n_stage_bufs));
    std::memset(out.pref_n, 0, sizeof(out.pref_n));
    std::memset(out.pref_buf_of_e, -1, sizeof(out.pref_buf_of_e));
    if (out.layer_pref_bufs == 0u) return;

    std::array<uint32_t, S::kNumExperts> nonres_e{};
    uint32_t n_nonres = 0u;
    bool any_warm_score = false;
    for (uint32_t e = 0; e < S::kNumExperts; ++e) {
        const uint32_t gid = layer_idx * S::kNumExperts + e;
        if (engine.shared_.w->is_expert_cpu_only(gid)) continue;
        const int32_t slot = engine.expert_to_slot_[gid];
        if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) continue;
        nonres_e[n_nonres++] = e;
        if (engine.expert_lrfu_[gid] > 0.0f) any_warm_score = true;
    }
    const uint32_t want_pref = std::min<uint32_t>(n_nonres, out.layer_pref_bufs * kStageHalf);
    if (want_pref == 0u) return;
    if (any_warm_score && want_pref < n_nonres) {
        std::partial_sort(nonres_e.begin(), nonres_e.begin() + want_pref, nonres_e.begin() + n_nonres,
                          [&](uint32_t a, uint32_t b) {
                              const float sa = engine.expert_lrfu_[layer_idx * S::kNumExperts + a];
                              const float sb = engine.expert_lrfu_[layer_idx * S::kNumExperts + b];
                              return (sa != sb) ? (sa > sb) : (a < b);
                          });
        std::sort(nonres_e.begin(), nonres_e.begin() + want_pref);
    }
    uint32_t cur_b = 0u;
    for (uint32_t i = 0u; i < want_pref; ++i) {
        const uint32_t e = nonres_e[i];
        const uint32_t gid = layer_idx * S::kNumExperts + e;
        while (cur_b < out.layer_pref_bufs && out.pref_n[cur_b] >= kStageHalf) ++cur_b;
        if (cur_b >= out.layer_pref_bufs) break;
        const uint32_t p_idx = out.pref_n[cur_b]++;
        out.pref_gids[cur_b][p_idx] = gid;
        out.pref_buf_of_e[e] = static_cast<int8_t>(cur_b);
    }
}

bool Qwen4Engine::PrefillChunk::enqueue_gids_h2d(const uint32_t* gids, uint32_t count, uint32_t stage_buf) {
    uint8_t* dst_base = ws.d_stage[stage_buf];
    if (file_backed_experts) {
        // --expert-store mmap (MADV_RANDOM): queue readahead for the whole wave before the copies fault it in.
        for (uint32_t j = 0; j < count; ++j) {
            engine.shared_.w->pinned_experts.advise_willneed(static_cast<uint64_t>(gids[j]) * el.slot_bytes,
                                               el.slot_bytes);
        }
    }
    PinnedArena::H2DBatchCopy copies[kStageHalf];
    size_t n_copies = 0u;
    uint32_t i = 0;
    while (i < count) {
        uint32_t run_end = i + 1u;
        while (run_end < count && gids[run_end] == gids[run_end - 1u] + 1u) ++run_end;
        const uint32_t run_len = run_end - i;
        const uint64_t bytes = static_cast<uint64_t>(run_len) * el.slot_bytes;
        const uint64_t off0 = static_cast<uint64_t>(gids[i]) * el.slot_bytes;
        uint8_t* dst = dst_base + static_cast<uint64_t>(i) * el.slot_bytes;
        copies[n_copies++] = PinnedArena::H2DBatchCopy{dst, off0, bytes};
        total_streamed_bytes += bytes;
        i = run_end;
    }
    if (n_copies > 0u) {
        if (!engine.shared_.w->pinned_experts.copy_h2d_batch_async(copies, n_copies, engine.dev_.copy_stream, err)) return false;
    }
    return cuda_event_record(ev_h2d[stage_buf], engine.dev_.copy_stream, err);
}

bool Qwen4Engine::PrefillChunk::enqueue_gids_bounced(const uint32_t* gids, uint32_t count, uint32_t stage_buf) {
    constexpr uint32_t kBounceHalf = 4u;
    uint8_t* dst_base = ws.d_stage[stage_buf];
    uint32_t half = 0u;
    uint32_t chunk_idx = 0u;
    for (uint32_t i = 0u; i < count; i += kBounceHalf, ++chunk_idx) {
        const uint32_t n = std::min<uint32_t>(kBounceHalf, count - i);
        if (chunk_idx >= 2u) {
            if (!cuda_event_sync(ev_bounce[half], err)) return false;
        }
        uint8_t* hb = engine.h_promo_bounce_ + static_cast<size_t>(half) * kBounceHalf * el.slot_bytes;
        for (uint32_t j = 0u; j < n; ++j) {
            const uint64_t exp_off = static_cast<uint64_t>(gids[i + j]) * el.slot_bytes;
            std::memcpy(hb + static_cast<size_t>(j) * el.slot_bytes,
                        host_base + exp_off, el.slot_bytes);
        }
        const size_t cbytes = static_cast<size_t>(n) * el.slot_bytes;
        uint8_t* dst = dst_base + static_cast<size_t>(i) * el.slot_bytes;
        if (!cuda_copy_h2d_async(dst, hb, cbytes, engine.dev_.copy_stream, err)) return false;
        if (!cuda_event_record(ev_bounce[half], engine.dev_.copy_stream, err)) return false;
        total_streamed_bytes += cbytes;
        half ^= 1u;
    }
    if (!cuda_event_record(ev_h2d[stage_buf], engine.dev_.copy_stream, err)) return false;
    if (chunk_idx >= 1u) {
        if (!cuda_event_sync(ev_bounce[(chunk_idx - 1u) & 1u], err)) return false;
    }
    if (chunk_idx >= 2u) {
        if (!cuda_event_sync(ev_bounce[(chunk_idx - 2u) & 1u], err)) return false;
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::prefetch_layer_experts(uint32_t l, bool has_next_layer) {
    if (resident_map) EXTENSA_ASSERT(!layer_has_cpu_only[l]);
    const uint32_t layer_pref_bufs = cur_plan.layer_pref_bufs;
    auto& pref_gids = cur_plan.pref_gids;
    auto& pref_n = cur_plan.pref_n;
    // Pre-plan Layer l+1 so cross-layer PCIe prefetch can start as soon as each d_stage[b] finishes Layer l!
    if (has_next_layer) {
        build_layer_prefetch_plan(l + 1u, next_plan);
    }

    // Phase 8C: Start streaming any not-yet-cross-layer-prefetched buffers of layer `l` on copy_stream_!
    // For unpinned tail layers, stream through the 2x4-slot pinned h_promo_bounce_ on a background feeder thread
    // overlapped with Layer l's dense compute (joined before MoE waves touch copy_stream_ or cpu_pool_!).
    const auto tpref0 = pf_t0();
    if (layer_pref_bufs > 0u) {
        if (cur_plan.use_bounce) {
            uint64_t bounce_bytes = 0u;
            for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
                bounce_bytes += static_cast<uint64_t>(pref_n[b_idx]) * el.slot_bytes;
            }
            if (bounce_bytes > 0u) {
                total_streamed_bytes += bounce_bytes;
                ++sub_unpinned_bounce_layers;
                bounce_pref_ok = true;
                bounce_pref_err.clear();
                bounce_pref_thread = std::thread([this, layer_pref_bufs]() {
                    if (!cuda_set_device(cur_cuda_dev, bounce_pref_err)) {
                        bounce_pref_ok = false;
                        return;
                    }
                    constexpr uint32_t kBounceHalf = 4u;
                    uint32_t half = 0u;
                    uint32_t chunk_idx = 0u;
                    for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
                        const uint32_t cnt = cur_plan.pref_n[b_idx];
                        if (cnt == 0u) continue;
                        uint8_t* dst_base = ws.d_stage[b_idx];
                        for (uint32_t i = 0u; i < cnt; i += kBounceHalf, ++chunk_idx) {
                            const uint32_t n = std::min<uint32_t>(kBounceHalf, cnt - i);
                            if (chunk_idx >= 2u) {
                                if (!cuda_event_sync(ev_bounce[half], bounce_pref_err)) {
                                    bounce_pref_ok = false;
                                    return;
                                }
                            }
                            uint8_t* hb = engine.h_promo_bounce_ +
                                          static_cast<size_t>(half) * kBounceHalf * el.slot_bytes;
                            for (uint32_t j = 0u; j < n; ++j) {
                                const uint64_t exp_off =
                                    static_cast<uint64_t>(cur_plan.pref_gids[b_idx][i + j]) * el.slot_bytes;
                                std::memcpy(hb + static_cast<size_t>(j) * el.slot_bytes,
                                            host_base + exp_off, el.slot_bytes);
                            }
                            const size_t cbytes = static_cast<size_t>(n) * el.slot_bytes;
                            uint8_t* dst = dst_base + static_cast<size_t>(i) * el.slot_bytes;
                            if (!cuda_copy_h2d_async(dst, hb, cbytes, engine.dev_.copy_stream, bounce_pref_err)) {
                                bounce_pref_ok = false;
                                return;
                            }
                            if (!cuda_event_record(ev_bounce[half], engine.dev_.copy_stream, bounce_pref_err)) {
                                bounce_pref_ok = false;
                                return;
                            }
                            half ^= 1u;
                        }
                        if (!cuda_event_record(ev_h2d[b_idx], engine.dev_.copy_stream, bounce_pref_err)) {
                            bounce_pref_ok = false;
                            return;
                        }
                    }
                    if (chunk_idx >= 1u) {
                        if (!cuda_event_sync(ev_bounce[(chunk_idx - 1u) & 1u], bounce_pref_err)) {
                            bounce_pref_ok = false;
                            return;
                        }
                    }
                    if (chunk_idx >= 2u) {
                        if (!cuda_event_sync(ev_bounce[(chunk_idx - 2u) & 1u], bounce_pref_err)) {
                            bounce_pref_ok = false;
                            return;
                        }
                    }
                });
            }
        } else {
            for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
                if (pref_n[b_idx] > 0u && !cur_buf_prefetched[b_idx]) {
                    if (!enqueue_gids_h2d(pref_gids[b_idx], pref_n[b_idx], b_idx)) return fail();
                }
            }
        }
    }
    if (engine.profile_) {
        pf_pref_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpref0).count();
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::run_moe(uint32_t l, const LayerWeights& lw, bool has_next_layer,
                                       const uint8_t* d_m_mlp_fp8, const float* d_m_mlp_sc) {
    const bool layer_pinned = cur_plan.layer_pinned;
    const bool layer_hybrid_cpu = cur_plan.layer_hybrid_cpu;
    const bool mlp_fp8_prequant = use_fp8_tc;
    const bool all_vram_gpu_route = resident_map && !layer_hybrid_cpu;
    const bool full_wave = all_vram_gpu_route && full_wave_fits;
    const uint32_t wave_cap = full_wave ? ws.total_pairs_cap : fallback_wave_cap;
    const uint32_t layer_pref_bufs = cur_plan.layer_pref_bufs;
    auto& pref_gids = cur_plan.pref_gids;
    auto& pref_n = cur_plan.pref_n;
    auto& pref_buf_of_e = cur_plan.pref_buf_of_e;
    // Only run standalone F32->BF16 conversion on sm_61 FP32 hybrid CPU (non-pf_f32 already emitted it fused above!).
    const bool need_cpu_d2h = layer_hybrid_cpu || layer_has_cpu_only[l] != 0u;
    if (pf_f32 && need_cpu_d2h) {
        if (!engine.dev_.blas.convert_f32_to_bf16(ws.d_m_mixed, ws.d_m_mixed_bf16, batch * S::kHiddenSize, engine.dev_.stream, err)) return fail();
    }

    // Start async BF16 D2H of d_m_mixed_bf16 on idle commit_stream_ (2x smaller PCIe transfer, overlaps Router + Shared!)
    bool d2h_mixed_in_flight = false;
    if (need_cpu_d2h) {
        EXTENSA_ASSERT(engine.h_prefill_cpu_mixed_ && engine.h_prefill_cpu_out_ && engine.h_prefill_cpu_cap_toks_ >= batch);
        if (!cuda_event_record(engine.dev_.ev_commit_fork, engine.dev_.stream, err)) return fail();
        if (!cuda_stream_wait_event(engine.dev_.commit_stream, engine.dev_.ev_commit_fork, err)) return fail();
        if (!cuda_copy_d2h_async(engine.h_prefill_cpu_mixed_, ws.d_m_mixed_bf16,
                                 static_cast<size_t>(batch) * S::kHiddenSize * sizeof(uint16_t), engine.dev_.commit_stream, err)) {
            return fail();
        }
        if (!cuda_event_record(engine.dev_.ev_commit_done, engine.dev_.commit_stream, err)) return fail();
        d2h_mixed_in_flight = true;
    }

    // 1. Router + top-8 using idle d_w_bf16_extra (4096-token tile -> 16x fewer launches!)
    {
        constexpr uint32_t kRouterTile = 4096u;  // 4096 * 256 * 4 = 4 MiB <= 32 MiB d_w_bf16_extra
        auto* d_r_logits = reinterpret_cast<float*>(ws.d_w_bf16_extra);
        auto* d_r_w_bf16 = ws.d_w_bf16_extra + (4ull << 20) / sizeof(uint16_t);  // 1 MiB scratch inside 32 MiB extra
        const uint16_t* router_w_bf16 = lw.router_gate;
        if (lw.router_gate_q6.blocks != nullptr) {
            if (pf_f32) {
                if (!engine.dev_.blas.dequant_q6_to_f32(lw.router_gate_q6, ws.d_w_small_f32, engine.dev_.stream, err)) return fail();
            } else {
                if (!engine.dev_.blas.dequant_q6_to_bf16(lw.router_gate_q6, d_r_w_bf16, engine.dev_.stream, err)) return fail();
                router_w_bf16 = d_r_w_bf16;
            }
        } else if (pf_f32) {
            if (!engine.dev_.blas.convert_bf16_to_f32(lw.router_gate, ws.d_w_small_f32, S::kNumExperts * S::kHiddenSize, engine.dev_.stream, err))
                return fail();
        }
        for (uint32_t off = 0u; off < batch; off += kRouterTile) {
            const uint32_t tc = std::min<uint32_t>(kRouterTile, batch - off);
            if (pf_f32) {
                const float* mx_f32 = ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
                if (!engine.dev_.blas.gemm_f32_raw(ws.d_w_small_f32, mx_f32, d_r_logits, tc, S::kNumExperts, S::kHiddenSize, engine.dev_.stream, err))
                    return fail();
            } else {
                const uint16_t* mx_bf16 = ws.d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                if (!engine.dev_.blas.gemm_bf16_raw(router_w_bf16, mx_bf16, d_r_logits, tc, S::kNumExperts, S::kHiddenSize, engine.dev_.stream, err))
                    return fail();
            }
            if (!kernels::moe_router_top8(d_r_logits,
                                          ws.d_m_router_ids + static_cast<size_t>(off) * S::kTopK,
                                          ws.d_m_router_w + static_cast<size_t>(off) * S::kTopK,
                                          engine.dev_.stream, err, tc))
                return fail();
        }
    }
    if (!all_vram_gpu_route) {
        if (!cuda_copy_d2h_async(ws.h_ids, ws.d_m_router_ids, static_cast<size_t>(ws.total_pairs_cap) * sizeof(int32_t), engine.dev_.stream, err))
            return fail();
        if (!cuda_copy_d2h_async(ws.h_w, ws.d_m_router_w, static_cast<size_t>(ws.total_pairs_cap) * sizeof(float), engine.dev_.stream, err))
            return fail();
        if (!cuda_event_record(engine.dev_.ev_router, engine.dev_.stream, err)) return fail();
    }

    // 2. Shared Expert (Phase 7A: FP8-TC + 4096-token tile / sm_61 FP32 raw Sgemm, overlapping router D2H & host grouping!)
    if (pf_f32) {
        float* w_sg_f32 = ws.d_w_f32_primary;                                                     // 4 MiB
        float* w_su_f32 = w_sg_f32 + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;    // 4 MiB
        float* w_sd_f32 = w_su_f32 + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;    // 4 MiB
        if (!engine.dev_.blas.dequant_mxfp8_to_f32(lw.shared_gate, w_sg_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_mxfp8_to_f32(lw.shared_up, w_su_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_mxfp8_to_f32(lw.shared_down, w_sd_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.convert_bf16_to_f32(lw.shared_expert_gate, ws.d_w_small_f32, S::kHiddenSize, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.gemm_f32_raw(ws.d_w_small_f32, ws.d_m_mixed, ws.d_m_shared_gate, batch, 1u, S::kHiddenSize, engine.dev_.stream, err))
            return fail();
        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            const float* mx_f32 = ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
            if (!engine.dev_.blas.gemm_f32_raw(w_sg_f32, mx_f32, ws.d_t_tmp512, tc, S::kSharedInter, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_su_f32, mx_f32, ws.d_t_tmp512_b, tc, S::kSharedInter, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!kernels::swiglu(ws.d_t_tmp512, ws.d_t_tmp512_b, ws.d_t_tmp512_c, tc * S::kSharedInter, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_sd_f32, ws.d_t_tmp512_c, ws.d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                    tc, S::kHiddenSize, S::kSharedInter, engine.dev_.stream, err))
                return fail();
        }
    } else {
        // Full-batch shared_expert_gate in ONE call (BF16)!
        if (!engine.dev_.blas.gemm_bf16_raw(lw.shared_expert_gate, ws.d_m_mixed_bf16, ws.d_m_shared_gate, batch, 1u, S::kHiddenSize, engine.dev_.stream, err))
            return fail();
        if (use_fp8_tc) {
        auto* wp = reinterpret_cast<uint8_t*>(ws.d_w_bf16_primary);
        uint8_t* w_sg = wp;                                                               //  1 MiB (512 x 2048)
        uint8_t* w_su = wp + (1ull << 20);                                                //  1 MiB (512 x 2048)
        uint8_t* w_sd = wp + (2ull << 20);                                                //  1 MiB (2048 x 512)
        auto* w_sg_sc = reinterpret_cast<float*>(wp + (3ull << 20));                      //  2 KiB
        auto* w_su_sc = reinterpret_cast<float*>(wp + (3ull << 20) + 4096ull);            //  2 KiB
        auto* w_sd_sc = reinterpret_cast<float*>(wp + (3ull << 20) + 8192ull);            //  8 KiB
        uint8_t* d_mx_fp8 = wp + (4ull << 20);                                            //  8 MiB (4096 x 2048)
        auto* d_mx_sc = reinterpret_cast<float*>(wp + (12ull << 20));                     // 16 KiB
        if (!engine.dev_.blas.dequant_mxfp8_to_fp8(lw.shared_gate, w_sg, w_sg_sc, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_mxfp8_to_fp8(lw.shared_up, w_su, w_su_sc, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_mxfp8_to_fp8(lw.shared_down, w_sd, w_sd_sc, engine.dev_.stream, err)) return fail();

        constexpr uint32_t kSharedTile = 4096u;
        auto* ex = reinterpret_cast<uint8_t*>(ws.d_w_bf16_extra);
        auto* d_sg_out = reinterpret_cast<float*>(ex);                                    //  8 MiB (4096 x 512)
        auto* d_su_out = reinterpret_cast<float*>(ex + (8ull << 20));                     //  8 MiB (4096 x 512)
        uint8_t* d_si_fp8 = ex + (24ull << 20);                                           //  2 MiB (4096 x 512)
        auto* d_si_sc = reinterpret_cast<float*>(ex + (26ull << 20));                     // 16 KiB -> 26.02 MiB <= 32 MiB
        for (uint32_t off = 0u; off < batch; off += kSharedTile) {
            const uint32_t tc = std::min<uint32_t>(kSharedTile, batch - off);
            const uint8_t* cur_mx_fp8 = d_mx_fp8;
            const float* cur_mx_sc = d_mx_sc;
            if (mlp_fp8_prequant) {
                cur_mx_fp8 = d_m_mlp_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                cur_mx_sc = d_m_mlp_sc + off;
            } else {
                const uint16_t* mx_bf16 = ws.d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
                if (!engine.dev_.blas.quantize_bf16_to_fp8_rowwise(mx_bf16, d_mx_fp8, d_mx_sc, tc, S::kHiddenSize, engine.dev_.stream, err))
                    return fail();
            }
            if (!dense_fp8(w_sg, w_sg_sc, cur_mx_fp8, cur_mx_sc, d_sg_out,
                           tc, S::kSharedInter, S::kHiddenSize, 1.0f, engine.dev_.stream, err))
                return fail();
            if (!dense_fp8(w_su, w_su_sc, cur_mx_fp8, cur_mx_sc, d_su_out,
                           tc, S::kSharedInter, S::kHiddenSize, 1.0f, engine.dev_.stream, err))
                return fail();
            if (!kernels::swiglu_quantize_f32_to_fp8_rowwise(d_sg_out, d_su_out, d_si_fp8, d_si_sc,
                                                             tc, S::kSharedInter, engine.dev_.stream, err))
                return fail();
            if (!dense_fp8(w_sd, w_sd_sc, d_si_fp8, d_si_sc,
                           ws.d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                           tc, S::kHiddenSize, S::kSharedInter, 1.0f, engine.dev_.stream, err)) {
                return fail();
            }
        }
    } else {
        uint16_t* w_sg = ws.d_w_bf16_primary;                                                      // 2 MiB
        uint16_t* w_su = w_sg + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;           // 2 MiB
        uint16_t* w_sd = w_su + static_cast<size_t>(S::kSharedInter) * S::kHiddenSize;           // 2 MiB
        if (!engine.dev_.blas.dequant_mxfp8_to_bf16(lw.shared_gate, w_sg, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_mxfp8_to_bf16(lw.shared_up, w_su, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_mxfp8_to_bf16(lw.shared_down, w_sd, engine.dev_.stream, err)) return fail();
        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            const uint16_t* mx_bf16 = ws.d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
            if (!engine.dev_.blas.gemm_bf16_raw(w_sg, mx_bf16, ws.d_t_tmp512, tc, S::kSharedInter, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_su, mx_bf16, ws.d_t_tmp512_b, tc, S::kSharedInter, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!kernels::swiglu(ws.d_t_tmp512, ws.d_t_tmp512_b, ws.d_t_tmp512_c, tc * S::kSharedInter, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.convert_f32_to_bf16(ws.d_t_tmp512_c, ws.d_t_x_bf16, tc * S::kSharedInter, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_sd, ws.d_t_x_bf16, ws.d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                     tc, S::kHiddenSize, S::kSharedInter, engine.dev_.stream, err))
                return fail();
        }
    }
    }

    uint32_t n_cpu_exps = 0u, cpu_total_pairs = 0u, u_cur = 0u, p_cur = 0u;
    bool buf_has_pref_wave[kMaxStageBufs]{};
    res_waves.clear();
    miss_waves.clear();
    if (all_vram_gpu_route) {
        static_assert(S::kNumExperts == 256 && S::kNumExperts * sizeof(const uint8_t*) <= 2048);
        EXTENSA_ASSERT(hit_bytes <= kStageHalf * el.slot_bytes);
        EXTENSA_ASSERT(((wave_cap + 255ull) & ~255ull) * sizeof(uint32_t) <= ws.moe_inter_bytes);
        if (engine.device_expert_map_dirty_) {
            if (!cuda_copy_h2d_async(engine.d_expert_to_slot_, engine.expert_to_slot_.data(),
                                     S::kTotalExperts * sizeof(int32_t), engine.dev_.stream, err)) return fail();
            engine.device_expert_map_dirty_ = false;
        }
        have_gpu_hits = gpu_routed[l] = true;
        engine.stats_.expert_cache_hits += ws.total_pairs_cap;
    } else {
        if (!cuda_event_sync(engine.dev_.ev_router, err)) return fail();
        // Join background unpinned bounce feeder thread before touching copy_stream_, h_promo_bounce_, or cpu_pool_!
        if (bounce_pref_thread.joinable()) {
            bounce_pref_thread.join();
            if (!bounce_pref_ok) {
                err = bounce_pref_err.empty() ? "async unpinned expert bounce prefetch failed" : bounce_pref_err;
                return fail();
            }
        }
        const auto t_mg0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};

        // Count first. Wave packing below computes the exclusive offsets in scheduling
        // order, so the stable scatter can write directly into the pinned metadata.
        std::array<uint32_t, S::kNumExperts> counts{};
        std::array<uint32_t, S::kNumExperts> cursor{};
        for (uint32_t i = 0; i < ws.total_pairs_cap; ++i) {
            EXTENSA_ASSERT(ws.h_ids[i] >= 0 && static_cast<uint32_t>(ws.h_ids[i]) < S::kNumExperts);
            ++counts[ws.h_ids[i]];
        }

        // Split active missed experts into low-multiplicity CPU misses vs high-multiplicity GPU misses!
        // Stage 57 Closed-Loop Pacing: harvest previous layer's GPU wave time (zero extra stream sync!)
        if (s57_probe_pending && engine.dev_.ev_arm_start != nullptr && engine.dev_.ev_arm_end != nullptr &&
            cuda_event_query_ready(engine.dev_.ev_arm_end)) {
            const double prev_gpu_ms = static_cast<double>(cuda_event_elapsed_ms(engine.dev_.ev_arm_start, engine.dev_.ev_arm_end));
            s57_pacer.observe(s57_pending_cpu_ms, prev_gpu_ms);
            s57_probe_pending = false;
        }
        uint8_t is_cpu_miss[S::kNumExperts]{};
        cpu_slots.clear();
        cpu_uoff.clear();
        cpu_ucnt.clear();
        if (layer_has_cpu_only[l] != 0u && host_base != nullptr) {
            for (uint32_t e = 0u; e < S::kNumExperts; ++e) {
                const uint32_t cnt = counts[e];
                if (cnt == 0u) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                if (!engine.shared_.w->is_expert_cpu_only(gid)) continue;
                is_cpu_miss[e] = 1u;
                prompt_hits[gid] += static_cast<float>(cnt);
                engine.expert_session_hits_[gid] += static_cast<double>(cnt);
                engine.stats_.expert_cache_misses += cnt;
                cpu_slots.push_back(host_base + static_cast<uint64_t>(gid) * el.slot_bytes);
                cpu_uoff.push_back(cpu_total_pairs);
                cpu_ucnt.push_back(cnt);
                cursor[e] = cpu_total_pairs;
                cpu_total_pairs += cnt;
                ++n_cpu_exps;
                ++total_cpu_miss_exps;
            }
        }
        if (layer_hybrid_cpu) {
            struct MissCand {
                uint32_t cnt;
                uint32_t e;
            };
            std::array<MissCand, S::kNumExperts> miss_cands{};
            uint32_t n_miss_cands = 0u;
            uint32_t resident_pairs = 0u;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (is_cpu_miss[e]) continue;
                const uint32_t cnt = counts[e];
                if (cnt == 0u) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = engine.expert_to_slot_[gid];
                if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) {
                    resident_pairs += cnt;
                } else if (pref_buf_of_e[e] >= 0 && env_cpu_share < 0.999f) {
                    // Already prefetched into VRAM d_stage during dense compute — never discard free prefetched weights!
                    resident_pairs += cnt;
                } else {
                    miss_cands[n_miss_cands++] = {cnt, e};
                }
            }
            if (n_miss_cands > 0u) {
                std::sort(miss_cands.begin(), miss_cands.begin() + n_miss_cands,
                          [](const MissCand& a, const MissCand& b) {
                              return (a.cnt != b.cnt) ? (a.cnt < b.cnt) : (a.e < b.e);
                          });
                std::array<uint32_t, S::kNumExperts> sorted_cnts{};
                for (uint32_t i = 0u; i < n_miss_cands; ++i) sorted_cnts[i] = miss_cands[i].cnt;
                const PrefillMoeSplit split = plan_prefill_moe_split(
                    sorted_cnts.data(), n_miss_cands, batch, resident_pairs, env_cpu_share,
                    /*fp4_tc_active=*/use_fp4_opt, /*experts_pinned=*/layer_pinned,
                    /*s57_cpu_pace=*/s57_pacer.pace_scale);
                const uint32_t n_split_cpu = split.cpu_experts;
                for (uint32_t i = 0u; i < n_split_cpu; ++i) {
                    const uint32_t e = miss_cands[i].e;
                    const uint32_t cnt = miss_cands[i].cnt;
                    const uint32_t gid = l * S::kNumExperts + e;
                    is_cpu_miss[e] = 1u;
                    prompt_hits[gid] += static_cast<float>(cnt);
                    engine.expert_session_hits_[gid] += static_cast<double>(cnt);
                    engine.stats_.expert_cache_misses += cnt;
                    cpu_slots.push_back(host_base + static_cast<uint64_t>(gid) * el.slot_bytes);
                    if (file_backed_experts) {
                        // --expert-store mmap: queue async readahead for CPU-routed prefill misses before GPU waves run.
                        engine.shared_.w->pinned_experts.advise_willneed(static_cast<uint64_t>(gid) * el.slot_bytes,
                                                           el.slot_bytes);
                    }
                    cpu_uoff.push_back(cpu_total_pairs);
                    cpu_ucnt.push_back(cnt);
                    cursor[e] = cpu_total_pairs;
                    cpu_total_pairs += cnt;
                }
                n_cpu_exps += n_split_cpu;
                total_cpu_miss_exps += n_split_cpu;
                total_gpu_miss_exps += split.gpu_experts;
            }
        }


        // Pack resident hit waves first (heaviest-first ordering crushes Zipf tail-wave stalls!)
        {
            std::array<uint32_t, S::kNumExperts> res_order{};
            uint32_t n_res = 0u;
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (counts[e] == 0u) continue;
                if (is_cpu_miss[e]) continue;  // CPU-routed experts never join a resident GPU wave
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = engine.expert_to_slot_[gid];
                if (slot < 0 || static_cast<uint32_t>(slot) >= active_slots) continue;
                res_order[n_res++] = e;
            }
            if (n_res > 1u) {
                std::sort(res_order.begin(), res_order.begin() + n_res, [&](uint32_t a, uint32_t b) {
                    const uint32_t ca = counts[a];
                    const uint32_t cb = counts[b];
                    return (ca != cb) ? (ca > cb) : (a < b);
                });
            }
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            for (uint32_t ri = 0u; ri < n_res; ++ri) {
                const uint32_t e = res_order[ri];
                const uint32_t cnt = counts[e];
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = engine.expert_to_slot_[gid];
                prompt_hits[gid] += static_cast<float>(cnt);
                engine.expert_session_hits_[gid] += static_cast<double>(cnt);
                engine.stats_.expert_cache_hits += cnt;

                if (cur.nu > 0 && cur.np + cnt > wave_cap) {
                    res_waves.push_back(cur);
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                }
                ws.h_all_slots[u_cur] = cache_base + static_cast<uint64_t>(slot) * el.slot_bytes;
                ws.h_all_uoff[u_cur] = cur.np;  // 0-based within this wave's pair slice!
                ws.h_all_ucnt[u_cur] = cnt;
                cursor[e] = p_cur;
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
                cur.max_cnt = std::max(cur.max_cnt, cnt);
            }
            if (cur.nu > 0) res_waves.push_back(cur);
        }

        // Pack prefetched GPU miss waves (already streamed into d_stage[0..layer_pref_bufs-1] during dense compute!)
        for (uint32_t b_idx = 0u; b_idx < layer_pref_bufs; ++b_idx) {
            if (pref_n[b_idx] == 0u) continue;
            std::array<uint32_t, kStageHalf> pref_ord{};
            uint32_t n_active_pref = 0u;
            for (uint32_t pi = 0u; pi < pref_n[b_idx]; ++pi) {
                const uint32_t e = pref_gids[b_idx][pi] - l * S::kNumExperts;
                if (is_cpu_miss[e] || counts[e] == 0u) continue;
                pref_ord[n_active_pref++] = pi;
            }
            if (n_active_pref == 0u) continue;
            if (n_active_pref > 1u) {
                std::sort(pref_ord.begin(), pref_ord.begin() + n_active_pref, [&](uint32_t a, uint32_t b) {
                    const uint32_t ea = pref_gids[b_idx][a] - l * S::kNumExperts;
                    const uint32_t eb = pref_gids[b_idx][b] - l * S::kNumExperts;
                    const uint32_t ca = counts[ea];
                    const uint32_t cb = counts[eb];
                    return (ca != cb) ? (ca > cb) : (a < b);
                });
            }
            const size_t first_wave_idx = miss_waves.size();
            MoeWave cur{};
            cur.u0 = u_cur;
            cur.p0 = p_cur;
            cur.stage_buf = b_idx;
            cur.prefetched = true;
            cur.h2d_enqueued = true;
            for (uint32_t oi = 0u; oi < n_active_pref; ++oi) {
                const uint32_t pi = pref_ord[oi];
                const uint32_t gid = pref_gids[b_idx][pi];
                const uint32_t e = gid - l * S::kNumExperts;
                const uint32_t cnt = counts[e];
                prompt_hits[gid] += static_cast<float>(cnt);
                engine.expert_session_hits_[gid] += static_cast<double>(cnt);
                engine.stats_.expert_cache_misses += cnt;

                if (cur.nu > 0u && cur.np + cnt > wave_cap) {
                    cur.last_for_buf = false;
                    miss_waves.push_back(cur);
                    cur = MoeWave{};
                    cur.u0 = u_cur;
                    cur.p0 = p_cur;
                    cur.stage_buf = b_idx;
                    cur.prefetched = true;
                    cur.first_for_buf = false;
                    cur.h2d_enqueued = true;
                }
                ws.h_all_slots[u_cur] = ws.d_stage[b_idx] + static_cast<uint64_t>(pi) * el.slot_bytes;
                ws.h_all_uoff[u_cur] = cur.np;
                ws.h_all_ucnt[u_cur] = cnt;
                cursor[e] = p_cur;
                ++u_cur;
                p_cur += cnt;
                ++cur.nu;
                cur.np += cnt;
                cur.max_cnt = std::max(cur.max_cnt, cnt);
            }
            if (cur.nu > 0u) {
                cur.last_for_buf = true;
                miss_waves.push_back(cur);
                buf_has_pref_wave[b_idx] = true;
            } else if (miss_waves.size() > first_wave_idx) {
                miss_waves.back().last_for_buf = true;
                buf_has_pref_wave[b_idx] = true;
            }
        }

        // Pack remaining non-prefetched GPU missed expert waves, prioritizing immediately-free stage buffers first!
        // Keep cur.gids ascending for contiguous PCIe DMA while packing GPU metadata heaviest-first!
        {
            uint32_t buf_order[kMaxStageBufs]{};
            uint32_t n_ord = 0u;
            for (uint32_t b_idx = 0u; b_idx < ws.n_stage_bufs; ++b_idx) {
                if (!buf_has_pref_wave[b_idx]) buf_order[n_ord++] = b_idx;
            }
            for (uint32_t b_idx = 0u; b_idx < ws.n_stage_bufs; ++b_idx) {
                if (buf_has_pref_wave[b_idx]) buf_order[n_ord++] = b_idx;
            }
            uint32_t rem_wave_seq = 0u;
            MoeWave cur{};
            cur.stage_buf = buf_order[0];
            auto flush_nonpref_wave = [&]() {
                if (cur.nu == 0u) return;
                cur.u0 = u_cur;
                cur.p0 = p_cur;
                std::array<uint32_t, kStageHalf> local_ord{};
                for (uint32_t k = 0u; k < cur.nu; ++k) local_ord[k] = k;
                if (cur.nu > 1u) {
                    std::sort(local_ord.begin(), local_ord.begin() + cur.nu, [&](uint32_t a, uint32_t b) {
                        const uint32_t ea = cur.gids[a] - l * S::kNumExperts;
                        const uint32_t eb = cur.gids[b] - l * S::kNumExperts;
                        const uint32_t ca = counts[ea];
                        const uint32_t cb = counts[eb];
                        return (ca != cb) ? (ca > cb) : (a < b);
                    });
                }
                uint32_t local_np = 0u;
                uint32_t local_max = 0u;
                for (uint32_t oi = 0u; oi < cur.nu; ++oi) {
                    const uint32_t slot_pos = local_ord[oi];
                    const uint32_t e = cur.gids[slot_pos] - l * S::kNumExperts;
                    const uint32_t cnt = counts[e];
                    ws.h_all_slots[u_cur] = ws.d_stage[cur.stage_buf] + static_cast<uint64_t>(slot_pos) * el.slot_bytes;
                    ws.h_all_uoff[u_cur] = local_np;
                    ws.h_all_ucnt[u_cur] = cnt;
                    cursor[e] = p_cur;
                    ++u_cur;
                    p_cur += cnt;
                    local_np += cnt;
                    local_max = std::max(local_max, cnt);
                }
                cur.max_cnt = local_max;
                miss_waves.push_back(cur);
            };
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (pref_buf_of_e[e] >= 0 || is_cpu_miss[e]) continue;
                const uint32_t cnt = counts[e];
                if (cnt == 0) continue;
                const uint32_t gid = l * S::kNumExperts + e;
                const int32_t slot = engine.expert_to_slot_[gid];
                if (slot >= 0 && static_cast<uint32_t>(slot) < active_slots) continue;
                prompt_hits[gid] += static_cast<float>(cnt);
                engine.expert_session_hits_[gid] += static_cast<double>(cnt);
                engine.stats_.expert_cache_misses += cnt;

                if (cur.nu > 0 && (cur.nu >= kStageHalf || cur.np + cnt > wave_cap)) {
                    flush_nonpref_wave();
                    ++rem_wave_seq;
                    cur = MoeWave{};
                    cur.stage_buf = buf_order[rem_wave_seq % ws.n_stage_bufs];
                }
                cur.gids[cur.nu] = gid;
                ++cur.nu;
                cur.np += cnt;
            }
            flush_nonpref_wave();
        }

        // CPU pairs occupy the unused tail of each GPU array, in cpu_uoff order.
        EXTENSA_ASSERT(p_cur + cpu_total_pairs == ws.total_pairs_cap);
        if (cpu_total_pairs != 0u) {
            for (uint32_t e = 0; e < S::kNumExperts; ++e) {
                if (is_cpu_miss[e]) cursor[e] += p_cur;
            }
        }
        for (uint32_t i = 0; i < ws.total_pairs_cap; ++i) {
            const uint32_t dst = cursor[ws.h_ids[i]]++;
            ws.h_all_ptok[dst] = i / S::kTopK;
            ws.h_all_pw[dst] = ws.h_w[i];
        }

        if (moe_subprofile) {
            sub_moe_group_ms += std::chrono::duration<double, std::milli>(pf_t0() - t_mg0).count();
        }
    }
    const auto t_mw0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};

    auto enqueue_layer_wave = [&](const uint32_t* gids, uint32_t count, uint32_t stage_buf) -> bool {
        if (cur_plan.use_bounce) {
            return enqueue_gids_bounced(gids, count, stage_buf);
        }
        return enqueue_gids_h2d(gids, count, stage_buf);
    };

    // 4. Upload ALL GPU metadata for this layer in ONE H2D copy on stream_, AND kick off any free stage_bufs on copy_stream_!
    if (u_cur > 0u) {
        if (!cuda_copy_h2d_async(ws.d_m_g_meta, ws.h_meta, ws.meta_total_bytes, engine.dev_.stream, err)) return fail();
    }
    const bool any_wave_needs_f16 = !pf_f32 && !use_fp4_opt && (!res_waves.empty() || !miss_waves.empty());
    // Ensure commit_stream_ BF16 D2H of d_m_mixed_bf16 completes only if MoE will overwrite aliased d_m_mixed_f16!
    if (d2h_mixed_in_flight && any_wave_needs_f16) {
        if (!cuda_stream_wait_event(engine.dev_.stream, engine.dev_.ev_commit_done, err)) return fail();
    }

    const bool cross_layer_ok = has_next_layer &&
                                next_plan.layer_pinned && (next_plan.layer_pref_bufs > 0u);
    std::memset(next_buf_prefetched, 0, sizeof(next_buf_prefetched));

    // If a stage_buf has no prefetched GPU compute wave, kick off its first non-prefetched wave immediately;
    // if completely unused by Layer l, kick off Layer l+1's cross-layer prefetch immediately!
    for (uint32_t b_idx = 0u; b_idx < ws.n_stage_bufs; ++b_idx) {
        if (buf_has_pref_wave[b_idx]) continue;
        bool enqueued_cur = false;
        for (auto& mw : miss_waves) {
            if (!mw.h2d_enqueued && mw.stage_buf == b_idx) {
                if (!enqueue_layer_wave(mw.gids.data(), mw.nu, b_idx)) return fail();
                mw.h2d_enqueued = true;
                enqueued_cur = true;
                break;
            }
        }
        if (!enqueued_cur && cross_layer_ok && b_idx < next_plan.layer_pref_bufs && next_plan.pref_n[b_idx] > 0u) {
            if (!enqueue_gids_h2d(next_plan.pref_gids[b_idx], next_plan.pref_n[b_idx], b_idx)) return fail();
            next_buf_prefetched[b_idx] = true;
            ++sub_cross_layer_bufs;
        }
    }

    // GPU routed experts accumulate exactly into d_m_moe_acc (repeatable bits); one pass adds it after the waves.
    if (ws.d_m_moe_acc && !cuda_memset_zero_async(ws.d_m_moe_acc, static_cast<uint64_t>(batch) * S::kHiddenSize * 2u * sizeof(float),
                                               engine.dev_.stream, err))
        return fail();
    bool out_zeroed = false;
    bool x_f16_ready = false;
    bool x_fp4_ready = false;
    bool x_q8_ready = false;
    auto* d_x_fp4_scratch = use_fp4_opt ? reinterpret_cast<uint8_t*>(ws.d_w_bf16_extra) : nullptr;
    auto* d_inter_fp4_scratch = use_fp4_opt ? reinterpret_cast<uint8_t*>(ws.d_w_bf16_primary) : nullptr;
    if (full_wave) {
        d_x_fp4_scratch = ws.d_blas_ws - packed_x;
        EXTENSA_ASSERT(d_inter_fp4_scratch + packed_inter <= d_x_fp4_scratch);
    }

    auto launch_moe_wave = [&](const MoeWave& w) -> bool {
        if (pf_f32) {
            if (!ops::nvfp4_experts_batch_grouped_q8(ws.d_all_slots + w.u0, ws.d_all_uoff + w.u0, ws.d_all_ucnt + w.u0, w.nu,
                                                     ws.d_all_ptok + w.p0, ws.d_all_pw + w.p0,
                                                     ws.d_m_mixed, ws.d_m_x_q8, ws.d_m_x_sc, ws.d_m_inter_q8, ws.d_m_inter_sc, ws.d_m_block_out,
                                                     batch, S::kHiddenSize, S::kMoeInter,
                                                     el.gate_data_off, el.gate_scale_off,
                                                     el.up_data_off, el.up_scale_off,
                                                     el.down_data_off, el.down_scale_off,
                                                     el.meta_off, engine.dev_.stream, err,
                                                     /*zero_out=*/!out_zeroed,
                                                     /*x_q8_ready=*/x_q8_ready,
                                                     /*num_unique_dev=*/nullptr,
                                                     /*gate_softcap=*/0.0f,
                                                     /*up_softcap=*/0.0f,
                                                     /*max_cnt=*/w.max_cnt)) {
                return false;
            }
            out_zeroed = true;
            x_q8_ready = true;
            return true;
        }
        if (use_fp4_opt) {
            if (!ops::nvfp4_experts_batch_grouped_opt(
                    ws.d_all_slots + w.u0, ws.d_all_uoff + w.u0, ws.d_all_ucnt + w.u0, w.nu,
                    ws.d_all_ptok + w.p0, ws.d_all_pw + w.p0,
                    ws.d_m_mixed, ws.d_m_block_out,
                    batch, S::kHiddenSize, S::kMoeInter,
                    el.gate_data_off, el.gate_scale_off,
                    el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off,
                    el.meta_off, engine.dev_.stream, err,
                    /*zero_out=*/!out_zeroed,
                    /*gate_softcap=*/0.0f,
                    /*up_softcap=*/0.0f,
                    /*x_opt_scratch_dev=*/d_x_fp4_scratch,
                    /*x_opt_ready=*/x_fp4_ready,
                    /*inter_opt_scratch_dev=*/d_inter_fp4_scratch,
                    /*wave_total_pairs=*/w.np,
                    /*fixed_acc_dev=*/ws.d_m_moe_acc)) {
                return false;
            }
            out_zeroed = true;
            x_fp4_ready = true;
            return true;
        }
        if (!ops::nvfp4_experts_batch_grouped(ws.d_all_slots + w.u0, ws.d_all_uoff + w.u0, ws.d_all_ucnt + w.u0, w.nu,
                                              ws.d_all_ptok + w.p0, ws.d_all_pw + w.p0,
                                              ws.d_m_mixed, ws.d_m_moe_inter, ws.d_m_block_out,
                                              batch, S::kHiddenSize, S::kMoeInter,
                                              el.gate_data_off, el.gate_scale_off,
                                              el.up_data_off, el.up_scale_off,
                                              el.down_data_off, el.down_scale_off,
                                              el.meta_off, engine.dev_.stream, err,
                                              /*zero_out=*/!out_zeroed,
                                              /*x_f16_dev=*/ws.d_m_mixed_f16,
                                              /*x_f16_ready=*/x_f16_ready,
                                              /*num_unique_dev=*/nullptr,
                                              /*gate_softcap=*/0.0f,
                                              /*up_softcap=*/0.0f,
                                              /*fixed_acc_dev=*/ws.d_m_moe_acc)) {
            return false;
        }
        out_zeroed = true;
        x_f16_ready = true;
        return true;
    };

    // 5. Optimal PCIe-hiding wave order + Cross-Layer PCIe Expert Prefetch:
    //    5a) Prefetched miss waves FIRST -> frees d_stage[0] immediately so copy_stream_ begins streaming
    //        remaining non-prefetched misses at t ≈ 0.7 ms instead of sitting idle during res_waves!
    //    5b) Resident hit waves SECOND -> overlaps 100% of remaining PCIe H2D with zero VRAM-stage dependency!
    //    5c) Non-prefetched miss waves THIRD -> as each d_stage[b] finishes its final Layer l wave, copy_stream_
    //        waits ONLY on ev_comp[b] and immediately prefetches Layer l+1's experts into d_stage[b]!
    size_t n_pref_waves = 0u;
    while (n_pref_waves < miss_waves.size() && miss_waves[n_pref_waves].prefetched) ++n_pref_waves;

    bool buf_comp_recorded[kMaxStageBufs]{};
    auto run_miss_wave = [&](size_t wi) -> bool {
        auto& mw = miss_waves[wi];
        if (mw.first_for_buf) {
            if (!cuda_stream_wait_event(engine.dev_.stream, ev_h2d[mw.stage_buf], err)) return false;
        }
        if (!launch_moe_wave(mw)) return false;
        if (mw.last_for_buf) {
            if (!cuda_event_record(ev_comp[mw.stage_buf], engine.dev_.stream, err)) return false;
            buf_comp_recorded[mw.stage_buf] = true;
            // Immediately enqueue the next unqueued Layer l wave targeting this freed stage_buf!
            bool enqueued_more_cur = false;
            for (size_t nj = std::max(wi + 1u, n_pref_waves); nj < miss_waves.size(); ++nj) {
                if (!miss_waves[nj].h2d_enqueued && miss_waves[nj].stage_buf == mw.stage_buf) {
                    if (!cuda_stream_wait_event(engine.dev_.copy_stream, ev_comp[mw.stage_buf], err)) return false;
                    if (!enqueue_layer_wave(miss_waves[nj].gids.data(), miss_waves[nj].nu, mw.stage_buf)) return false;
                    miss_waves[nj].h2d_enqueued = true;
                    enqueued_more_cur = true;
                    break;
                }
            }
            // If this was the LAST wave on mw.stage_buf in Layer l, start Layer l+1's prefetch RIGHT NOW!
            if (!enqueued_more_cur && cross_layer_ok &&
                mw.stage_buf < next_plan.layer_pref_bufs && next_plan.pref_n[mw.stage_buf] > 0u &&
                !next_buf_prefetched[mw.stage_buf]) {
                if (!cuda_stream_wait_event(engine.dev_.copy_stream, ev_comp[mw.stage_buf], err)) return false;
                if (!enqueue_gids_h2d(next_plan.pref_gids[mw.stage_buf], next_plan.pref_n[mw.stage_buf], mw.stage_buf))
                    return false;
                next_buf_prefetched[mw.stage_buf] = true;
                ++sub_cross_layer_bufs;
            }
        }
        return true;
    };

    const bool record_s57_probe =
        (n_cpu_exps > 0u) && !s57_probe_pending &&
        (engine.dev_.ev_arm_start != nullptr) && (engine.dev_.ev_arm_end != nullptr);
    if (record_s57_probe) {
        if (!cuda_event_record(engine.dev_.ev_arm_start, engine.dev_.stream, err)) return fail();
    }
    for (size_t wi = 0u; wi < n_pref_waves; ++wi) {
        if (!run_miss_wave(wi)) return fail();
    }
    if (all_vram_gpu_route) {
        // Split the input, not the sorted list. Each wave reuses the same
        // metadata, and the dead FP16 intermediate holds its block prefixes.
        const uint32_t gid0 = l * S::kNumExperts;
        MoeWave wave{};
        wave.nu = S::kNumExperts;
        // wave.max_cnt stays 0: tiled dispatch needs a host-known max count.
        for (uint32_t p = 0; p < ws.total_pairs_cap; p += wave_cap) {
            wave.np = std::min(wave_cap, ws.total_pairs_cap - p);
            if (!ops::moe_build_all_vram_prefill_routing(
                    ws.d_m_router_ids + p, ws.d_m_router_w + p, wave.np, S::kTopK,
                    ws.d_all_uoff, ws.d_all_ucnt, ws.d_all_ptok, ws.d_all_pw,
                    reinterpret_cast<uint32_t*>(ws.d_m_moe_inter), engine.dev_.stream, err, p,
                    engine.d_expert_to_slot_ + gid0, cache_base, el.slot_bytes, ws.d_all_slots, ws.d_route_hits + gid0))
                return fail();
            if (!launch_moe_wave(wave)) return fail();
        }
    }
    for (const auto& rw : res_waves) {
        if (!launch_moe_wave(rw)) return fail();
    }
    for (size_t wi = n_pref_waves; wi < miss_waves.size(); ++wi) {
        if (!run_miss_wave(wi)) return fail();
    }
    if (record_s57_probe) {
        if (!cuda_event_record(engine.dev_.ev_arm_end, engine.dev_.stream, err)) return fail();
    }
    // Make copy_stream_ wait for this layer's last compute on any used stage_buf not yet cross-layer prefetched!
    for (uint32_t b_idx = 0u; b_idx < ws.n_stage_bufs; ++b_idx) {
        if (buf_comp_recorded[b_idx] && !next_buf_prefetched[b_idx]) {
            if (!cuda_stream_wait_event(engine.dev_.copy_stream, ev_comp[b_idx], err)) return fail();
        }
    }
    if (moe_subprofile) {
        pf_add(t_mw0, sub_moe_waves_ms);
    }
    // Drop dead MoE activation/intermediate scratch from L2 without DRAM write-back before next layer!
    if (use_l2_discard && use_fp4_opt && x_fp4_ready) {
        const size_t x_sc_b = static_cast<size_t>(ops::nvfp4_opt_act_scratch_bytes(batch, S::kHiddenSize));
        if (!ops::discard_l2_buffer(d_x_fp4_scratch, x_sc_b, engine.dev_.stream, err)) return fail();
        const size_t i_sc_b = static_cast<size_t>(
            ops::nvfp4_opt_inter_scratch_bytes(std::min(ws.total_pairs_cap, wave_cap), S::kMoeInter));
        if (!ops::discard_l2_buffer(d_inter_fp4_scratch, i_sc_b, engine.dev_.stream, err)) return fail();
    }

    // 6b. Concurrently compute low-multiplicity missed experts on CPU pool while GPU + PCIe DMA run!
    if (n_cpu_exps > 0u) {
        if (d2h_mixed_in_flight) {
            if (!cuda_event_sync(engine.dev_.ev_commit_done, err)) return fail();
            d2h_mixed_in_flight = false;
        }
        const bool time_cpu = engine.profile_ || record_s57_probe;
        const auto t_c0 = time_cpu ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        engine.dev_.cpu_pool.run_prefill_misses_bf16_f16(cpu_slots.data(), cpu_uoff.data(), cpu_ucnt.data(), n_cpu_exps,
                                              ws.h_all_ptok + p_cur, ws.h_all_pw + p_cur, cpu_total_pairs,
                                              engine.h_prefill_cpu_mixed_, engine.h_prefill_cpu_out_,
                                              batch, S::kHiddenSize, S::kMoeInter,
                                              el.gate_data_off, el.gate_scale_off,
                                              el.up_data_off, el.up_scale_off,
                                              el.down_data_off, el.down_scale_off,
                                              el.meta_off);
        if (time_cpu) {
            const double c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c0).count();
            if (engine.profile_) pf_cpu_moe_ms += c_ms;
            if (record_s57_probe) {
                s57_pending_cpu_ms = c_ms;
                s57_probe_pending = true;
            }
        }
    } else if (d2h_mixed_in_flight) {
        if (!cuda_stream_wait_event(engine.dev_.stream, engine.dev_.ev_commit_done, err)) return fail();
        d2h_mixed_in_flight = false;
    }

    if (ws.d_m_moe_acc && out_zeroed &&
        !ops::moe_fixed_acc_add_f32(ws.d_m_moe_acc, ws.d_m_block_out, static_cast<size_t>(batch) * S::kHiddenSize, engine.dev_.stream, err))
        return fail();
    // 7. Combine GPU routed + FP16 CPU routed (if any, tiled through idle 32 MiB d_w_bf16_primary!) + gated shared expert + MLP HC Write!
    const uint32_t gpu_mask = out_zeroed ? 0xFFFFFFFFu : 0u;
    if (n_cpu_exps > 0u) {
        constexpr uint32_t kCpuOutTile = 8192u;  // 8192 * 2048 * 2 = 32 MiB == d_w_bf16_primary (0 extra VRAM!)
        uint16_t* d_cpu_tile = ws.d_w_bf16_primary;
        for (uint32_t off = 0u; off < batch; off += kCpuOutTile) {
            const uint32_t tc = std::min<uint32_t>(kCpuOutTile, batch - off);
            if (!cuda_copy_h2d_async(d_cpu_tile,
                                     engine.h_prefill_cpu_out_ + static_cast<size_t>(off) * S::kHiddenSize,
                                     static_cast<size_t>(tc) * S::kHiddenSize * sizeof(uint16_t), engine.dev_.stream, err)) {
                return fail();
            }
            if (!kernels::add_gated_shared_batch_f16_cpu(ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                         ws.d_m_shared_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                         ws.d_m_shared_gate + off, d_cpu_tile,
                                                         gpu_mask, 0xFFFFFFFFu, S::kHiddenSize, tc, engine.dev_.stream, err)) {
                return fail();
            }
        }
    } else {
        if (!kernels::add_gated_shared_batch(ws.d_m_block_out, ws.d_m_shared_out, ws.d_m_shared_gate, nullptr,
                                             gpu_mask, 0u, S::kHiddenSize, batch, engine.dev_.stream, err))
            return fail();
    }
    // d_m_shared_out (batch * 8 KiB, up to 32 MiB) is dead until next layer's shared expert overwrites it.
    if (use_l2_discard) {
        if (!ops::discard_l2_buffer(ws.d_m_shared_out, static_cast<size_t>(batch) * S::kHiddenSize * sizeof(float),
                                    engine.dev_.stream, err))
            return fail();
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::finish() {
    // Phase 14C: Overlap ~91% of borrowed-slot PCIe restore on copy_stream_ with DFlash2 commit_from_taps + final_logits on stream_!
    // One 40 KiB copy for warm-profile accounting; consume at the existing
    // chunk fence. A fully resident map has no occupied tail slots to restore.
    if (have_gpu_hits && !cuda_copy_d2h_async(ws.h_route_hits, ws.d_route_hits, hit_bytes, engine.dev_.stream, err)) return fail();
    const bool can_overlap_restore = !have_gpu_hits && !defer_restore && experts_pinned && !file_backed_experts &&
                                     (eff_borrow > 0u) && ((engine.shared_.drafter && ws.keep_taps > 0u) || compute_last_logits);
    if (can_overlap_restore) {
        const auto tr0 = pf_t0();
        if (!engine.sync_commit_stream(err)) return fail();
        if (compute_last_logits) {
            const float* last_R = ws.d_m_R + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
            if (!cuda_copy_d2d_async(engine.d_R_, last_R, static_cast<size_t>(S::kHcStreamDim) * sizeof(float), engine.dev_.stream, err))
                return fail();
        }
        if (!cuda_event_record(ev_comp[0], engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.set_workspace(nullptr, 0, err)) return fail();

        // Plan prompt-seeded tail slots on host while GPU finishes Layer 39 tail.
        float p_max = 0.0f;
        float w_max = 0.0f;
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (prompt_hits[g] > p_max) p_max = prompt_hits[g];
            if (engine.expert_lrfu_[g] > w_max) w_max = engine.expert_lrfu_[g];
        }
        if (p_max > 0.0f) {
            const float alpha = std::min(0.75f, static_cast<float>(batch) / 512.0f);
            const float inv_p = 1.0f / p_max;
            if (w_max > 0.0f) {
                const float inv_w = 1.0f / w_max;
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    engine.expert_lrfu_[g] = 12.0f * ((1.0f - alpha) * (engine.expert_lrfu_[g] * inv_w) + alpha * (prompt_hits[g] * inv_p));
                }
            } else {
                for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
                    engine.expert_lrfu_[g] = 12.0f * (prompt_hits[g] * inv_p);
                }
            }
            engine.lrfu_inv_decay_ = 1.0;
            engine.rounds_since_prefill_ = 0;
            engine.decode_miss_ema_ = 0.25f;
        }
        for (uint32_t s = active_slots; s < n_slots; ++s) {
            const int32_t old_gid = engine.slot_to_expert_[s];
            if (old_gid >= 0) {
                engine.expert_to_slot_[old_gid] = -1;
                engine.slot_to_expert_[s] = -1;
            }
        }
        std::vector<uint32_t> cand_nonres;
        cand_nonres.reserve(S::kTotalExperts);
        for (uint32_t g = 0; g < S::kTotalExperts; ++g) {
            if (engine.expert_to_slot_[g] < 0 && !engine.shared_.w->is_expert_cpu_only(g) && engine.expert_lrfu_[g] > 0.0f) cand_nonres.push_back(g);
        }

        const uint64_t taps_lo = (engine.shared_.drafter && ws.keep_taps > 0u) ? (ws.taps_offset) : 0ull;
        const uint64_t taps_hi = (engine.shared_.drafter && ws.keep_taps > 0u)
            ? (taps_lo + static_cast<uint64_t>(ws.keep_taps) * NT * S::kHiddenSize * sizeof(float))
            : 0ull;

        std::vector<PinnedArena::H2DBatchCopy> early_copies;
        std::vector<PinnedArena::H2DBatchCopy> late_copies;
        early_copies.reserve(eff_borrow);
        late_copies.reserve(64u);
        auto push_slot_copy = [&](uint32_t s, uint32_t gid) {
            engine.slot_to_expert_[s] = static_cast<int32_t>(gid);
            engine.expert_to_slot_[gid] = static_cast<int32_t>(s);
            const uint64_t exp_off = static_cast<uint64_t>(gid) * el.slot_bytes;
            const uint64_t s_lo = static_cast<uint64_t>(s) * el.slot_bytes;
            const uint64_t s_hi = s_lo + el.slot_bytes;
            uint8_t* dst_vram = cache_base + s_lo;
            const bool overlaps_taps = (taps_hi > taps_lo) && (s_lo < taps_hi) && (s_hi > taps_lo);
            if (overlaps_taps) {
                late_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            } else {
                early_copies.push_back(PinnedArena::H2DBatchCopy{dst_vram, exp_off, el.slot_bytes});
            }
        };

        uint32_t uncertain_from = active_slots;
        if (engine.free_slot_cursor_ < n_slots) {
            if (engine.free_slot_cursor_ > active_slots) engine.free_slot_cursor_ = active_slots;
            uncertain_from = std::min(uncertain_from, engine.free_slot_cursor_);
            const uint32_t fill_n = std::min<uint32_t>({n_slots - engine.free_slot_cursor_, eff_borrow,
                                                        static_cast<uint32_t>(cand_nonres.size())});
            if (fill_n > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + fill_n, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return engine.expert_lrfu_[a] > engine.expert_lrfu_[b]; });
                for (uint32_t i = 0u; i < fill_n; ++i) {
                    push_slot_copy(engine.free_slot_cursor_++, cand_nonres[i]);
                }
            }
        } else {
            const uint32_t want_top = std::min<uint32_t>(static_cast<uint32_t>(cand_nonres.size()), eff_borrow);
            if (want_top > 0u) {
                std::partial_sort(cand_nonres.begin(), cand_nonres.begin() + want_top, cand_nonres.end(),
                                  [&](uint32_t a, uint32_t b) { return engine.expert_lrfu_[a] > engine.expert_lrfu_[b]; });
            }
            for (uint32_t i = 0u; i < want_top && active_slots + i < n_slots; ++i) {
                push_slot_copy(active_slots + i, cand_nonres[i]);
            }
        }
        engine.deferred_active_slots_ = std::min(engine.deferred_active_slots_, uncertain_from);
        engine.device_expert_map_dirty_ = true;

        bool ok_ov = true;
        if (!early_copies.empty()) {
            if (!cuda_stream_wait_event(engine.dev_.copy_stream, ev_comp[0], err) ||
                !engine.shared_.w->pinned_experts.copy_h2d_batch_async(early_copies.data(), early_copies.size(), engine.dev_.copy_stream, err)) {
                ok_ov = false;
            }
        }

        // 3. Commit DFlash2 taps on stream_ CONCURRENTLY with early_copies PCIe DMA on copy_stream_!
        if (ok_ov && engine.shared_.drafter && ws.keep_taps > 0) {
            for (uint32_t off = 0; off < ws.keep_taps; off += 32u) {
                const uint32_t cnt = std::min<uint32_t>(32u, ws.keep_taps - off);
                if (!engine.shared_.drafter->commit_from_taps(ws.d_m_taps + static_cast<size_t>(off) * NT * S::kHiddenSize,
                                                cnt, base_pos + static_cast<int32_t>(tap_start + off), engine.dev_.stream, err)) {
                    ok_ov = false;
                    break;
                }
            }
        }
        if (ok_ov && !late_copies.empty()) {
            if (!cuda_event_record(ev_comp[1], engine.dev_.stream, err) ||
                !cuda_stream_wait_event(engine.dev_.copy_stream, ev_comp[1], err) ||
                !engine.shared_.w->pinned_experts.copy_h2d_batch_async(late_copies.data(), late_copies.size(), engine.dev_.copy_stream, err)) {
                ok_ov = false;
            }
        }

        // 4. Final logits on stream_ (from persistent d_R_) CONCURRENTLY with copy_stream_ restore!
        if (ok_ov && compute_last_logits) {
            const auto& hc = engine.shared_.w->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(engine.d_R_, hc.hc_norm, engine.d_xn_, S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err) ||
                !ops::gemv_q6(hc.down, engine.d_xn_, engine.d_hc_lo_, engine.dev_.stream, err) ||
                !kernels::gr_down_silu(engine.d_hc_lo_, S::kHcLowRank, S::kHcCount, engine.dev_.stream, err) ||
                !ops::gemv_fp8(hc.up, engine.d_hc_lo_, engine.d_hc_gate_, engine.dev_.stream, err) ||
                !kernels::gr_pre_gated_mix(engine.d_xn_, engine.d_hc_gate_, engine.d_mixed_, S::kHiddenSize, S::kHcCount, engine.dev_.stream, err) ||
                !ops::gemv_q6(engine.shared_.w->lm_head, engine.d_mixed_, engine.d_logits_, engine.dev_.stream, err)) {
                ok_ov = false;
            }
        }

        // Rebuild host LRFU heap while GPU + PCIe DMA run in parallel!
        engine.heap_rebuild();
        engine.seed_promo_backlog(prompt_hits);

        // Always drain both streams so no DMA or compute remains in flight on error.
        std::string serr;
        if (!cuda_stream_sync(engine.dev_.stream, serr) && ok_ov) { err = serr; ok_ov = false; }
        if (!cuda_stream_sync(engine.dev_.copy_stream, serr) && ok_ov) { err = serr; ok_ov = false; }
        if (!ok_ov) {
            engine.deferred_active_slots_ = std::min(engine.deferred_active_slots_, uncertain_from);
            for (uint32_t s = uncertain_from; s < n_slots; ++s) {
                const int32_t gid = engine.slot_to_expert_[s];
                if (gid >= 0) {
                    engine.expert_to_slot_[gid] = -1;
                    engine.slot_to_expert_[s] = -1;
                }
            }
            if (engine.free_slot_cursor_ > uncertain_from) engine.free_slot_cursor_ = uncertain_from;
            engine.device_expert_map_dirty_ = true;
            engine.heap_rebuild();
            return false;
        }
        engine.deferred_active_slots_ = 0xFFFFFFFFu;
        pf_add(tr0, pf_rest_ms);
    } else {
        // 3. Commit DFlash2 taps in 32-token slices (100% bit-exact sliding-window KV ring!)
        if (engine.shared_.drafter && ws.keep_taps > 0) {
            for (uint32_t off = 0; off < ws.keep_taps; off += 32u) {
                const uint32_t cnt = std::min<uint32_t>(32u, ws.keep_taps - off);
                if (!engine.shared_.drafter->commit_from_taps(ws.d_m_taps + static_cast<size_t>(off) * NT * S::kHiddenSize,
                                                cnt, base_pos + static_cast<int32_t>(tap_start + off), engine.dev_.stream, err))
                    return fail();
            }
        }

        // 4. Final logits for the last token if requested
        if (compute_last_logits) {
            const float* last_R = ws.d_m_R + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
            const auto& hc = engine.shared_.w->final_hc_mixer;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, engine.d_xn_, S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err)) return fail();
            if (!ops::gemv_q6(hc.down, engine.d_xn_, engine.d_hc_lo_, engine.dev_.stream, err)) return fail();
            if (!kernels::gr_down_silu(engine.d_hc_lo_, S::kHcLowRank, S::kHcCount, engine.dev_.stream, err)) return fail();
            if (!ops::gemv_fp8(hc.up, engine.d_hc_lo_, engine.d_hc_gate_, engine.dev_.stream, err)) return fail();
            if (!kernels::gr_pre_gated_mix(engine.d_xn_, engine.d_hc_gate_, engine.d_mixed_, S::kHiddenSize, S::kHcCount, engine.dev_.stream, err)) return fail();
            if (!ops::gemv_q6(engine.shared_.w->lm_head, engine.d_mixed_, engine.d_logits_, engine.dev_.stream, err)) return fail();
        }

        // 5. Restore / prompt-seed borrowed tail expert slots (~16-30 ms over PCIe, 0 ms extra TTFT!)
        //    Deferred between consecutive >4K GPU-prefill chunks so the PCIe restore only runs once.
        const auto tr0 = pf_t0();
        if (!defer_restore) {
            if (!restore_borrowed_slots(err, /*apply_prompt_seed=*/true)) return false;
        } else {
            engine.deferred_active_slots_ = active_slots;
            if (!cuda_stream_sync(engine.dev_.stream, err)) { flush_ignore(); return false; }
            if (!cuda_stream_sync(engine.dev_.copy_stream, err)) { flush_ignore(); return false; }
            collect_gpu_hits();
            if (!engine.dev_.blas.set_workspace(nullptr, 0, err)) { flush_ignore(); return false; }
        }
        pf_add(tr0, pf_rest_ms);
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
