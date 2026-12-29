#include "engine_prefill_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include "engine_internal.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>

namespace extensa::models::qwen4_moe {

// Per-device cache of the >= 64 MiB L2 test (2 bits per device: known, allows) for the current CUDA device.
bool has_large_prefill_l2() {
    static std::atomic<uint64_t> known_mask{0ull};
    static std::atomic<uint64_t> allow_mask{0ull};
    int dev_id = 0;
    std::string derr;
    if (!cuda_get_device(dev_id, derr) || dev_id < 0 || dev_id >= 64) return false;
    const uint64_t bit = 1ull << static_cast<uint32_t>(dev_id);
    if ((known_mask.load(std::memory_order_acquire) & bit) != 0ull) {
        return (allow_mask.load(std::memory_order_relaxed) & bit) != 0ull;
    }
    DeviceInfo dev{};
    const bool ok = query_device_info(dev_id, dev, derr) && dev.l2_cache_bytes >= (64ull << 20);
    if (ok) allow_mask.fetch_or(bit, std::memory_order_relaxed);
    known_mask.fetch_or(bit, std::memory_order_release);
    return ok;
}

namespace {

// Smallest batch worth a GPU mega-batch pass (matches gpu_prefill_min in engine_prefill_cache.cpp).
constexpr uint32_t kGpuPrefillMinBatch = 96u;

struct PrefillVramLayout {
    uint32_t T{0u};
    uint32_t n_stage_bufs{2u};
    uint32_t keep_taps{0u};
    uint32_t total_pairs_cap{0u};
    bool need_sparse_qsa{false};
    uint32_t sparse_scores_stride{0u};
    uint32_t idx_score_rows{0u};

    uint64_t off_stage[PrefillMegaBatchPlan::kMaxStageBufs]{};
    uint64_t off_R{0u};
    uint64_t off_mixed{0u};
    uint64_t off_mixed_16{0u};  // Aliased between d_m_mixed_bf16 (dense/router/shared) and d_m_mixed_f16 (MoE)
    uint64_t off_block_out{0u};
    uint64_t off_moe_acc{0u};  // fixed-point routed-MoE accumulator [batch x hidden x 2] floats if moe_fixed_acc
    uint64_t off_shared_out{0u};
    uint64_t off_shared_gate{0u};
    uint64_t off_hc_inject{0u};
    uint64_t off_router_ids{0u};
    uint64_t off_router_w{0u};
    uint64_t off_moe_inter{0u};
    uint64_t meta_slots_off{0u};
    uint64_t meta_uoff_off{2048u};
    uint64_t meta_ucnt_off{3072u};
    uint64_t meta_ptok_off{4096u};
    uint64_t meta_pw_off{0u};
    uint64_t meta_total_bytes{0u};
    uint64_t off_g_meta{0u};
    uint64_t off_taps{0u};

    uint64_t off_t_emb{0u};
    uint64_t off_t_ple{0u};
    uint64_t off_t_xn{0u};
    uint64_t off_t_hc_lo{0u};
    uint64_t off_t_hc_gate{0u};
    uint64_t off_t_tmp8192{0u};
    uint64_t off_t_tmp4096{0u};
    uint64_t off_t_tmp2048{0u};
    uint64_t off_t_tmp512{0u};
    uint64_t off_t_tmp512_b{0u};
    uint64_t off_t_tmp512_c{0u};
    uint64_t off_t_small_a{0u};
    uint64_t off_t_small_b{0u};
    uint64_t off_t_x_bf16{0u};
    uint64_t off_w_primary{0u};
    uint64_t off_w_extra{0u};
    uint64_t off_w_small_f32{0u};
    uint64_t off_blas_ws{0u};
    uint64_t off_t_idx_scores{0u};
    uint64_t off_t_idx_cells{0u};

    uint64_t total_bytes{0u};
    uint32_t n_borrow_slots{0u};
};

// Deterministic all-VRAM GPU prefill accumulates routed experts in fixed point so repeat runs give identical bits.
// It costs 16 KiB/token and ~13% prefill speed (atomic traffic doubles), so it is opt-in. Hybrid setups never use
// it: their CPU expert share is paced by timing and is not repeatable anyway.
bool prefill_moe_fixed_acc(bool pf_f32, bool host_released, bool deterministic) {
    return deterministic && host_released && !pf_f32;
}

PrefillVramLayout compute_prefill_vram_layout(uint32_t batch,
                                              uint32_t n_stage_bufs,
                                              uint32_t cur_pos,
                                              uint32_t indexer_budget,
                                              uint32_t drafter_window,
                                              uint32_t drafter_num_taps,
                                              bool pf_f32 = false,
                                              uint64_t expert_slot_bytes = Qwen4A3BShape::kExpertSlotBytes,
                                              bool moe_fixed_acc = false) {
    using S = Qwen4A3BShape;
    PrefillVramLayout L{};
    L.T = std::min<uint32_t>(batch, PrefillMegaBatchPlan::kDenseTile);
    L.n_stage_bufs = std::clamp(n_stage_bufs, 2u, PrefillMegaBatchPlan::kMaxStageBufs);
    L.keep_taps = (drafter_num_taps > 0u) ? std::min<uint32_t>(batch, drafter_window) : 0u;
    L.total_pairs_cap = batch * S::kTopK;

    uint64_t b_off = 0;
    auto bump = [&](uint64_t bytes) -> uint64_t {
        b_off = (b_off + 255ull) & ~255ull;
        const uint64_t r = b_off;
        b_off += bytes;
        return r;
    };

    for (uint32_t s = 0u; s < L.n_stage_bufs; ++s) {
        L.off_stage[s] = bump(static_cast<uint64_t>(PrefillMegaBatchPlan::kStageHalf) * expert_slot_bytes);
    }
    L.off_R = bump(static_cast<uint64_t>(batch) * S::kHcStreamDim * sizeof(float));
    L.off_mixed = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    L.off_mixed_16 = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(uint16_t));
    L.off_block_out = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    L.off_shared_out = bump(static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(float));
    L.off_moe_acc = moe_fixed_acc ? bump(static_cast<uint64_t>(batch) * S::kHiddenSize * 2u * sizeof(float)) : 0ull;
    L.off_shared_gate = bump(static_cast<uint64_t>(batch) * sizeof(float));
    L.off_hc_inject = bump(static_cast<uint64_t>(batch) * S::kHcCount * sizeof(float));
    L.off_router_ids = bump(static_cast<uint64_t>(L.total_pairs_cap) * sizeof(int32_t));
    L.off_router_w = bump(static_cast<uint64_t>(L.total_pairs_cap) * sizeof(float));
    L.off_moe_inter = bump(static_cast<uint64_t>(PrefillMegaBatchPlan::kMaxWavePairs) * S::kMoeInter * sizeof(uint16_t));

    L.meta_slots_off = 0u;
    L.meta_uoff_off = 2048u;
    L.meta_ucnt_off = 3072u;
    L.meta_ptok_off = 4096u;
    L.meta_pw_off = 4096u + ((static_cast<uint64_t>(L.total_pairs_cap) * sizeof(uint32_t) + 255ull) & ~255ull);
    L.meta_total_bytes = L.meta_pw_off + static_cast<uint64_t>(L.total_pairs_cap) * sizeof(float);
    L.off_g_meta = bump(L.meta_total_bytes);

    L.off_taps = L.keep_taps > 0u
        ? bump(static_cast<uint64_t>(L.keep_taps) * drafter_num_taps * S::kHiddenSize * sizeof(float))
        : 0u;

    // Dense sub-tile scratch [T <= 256]
    const uint32_t T = L.T;
    L.off_t_emb = bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(uint16_t));
    L.off_t_ple = bump(static_cast<uint64_t>(T) * S::kPleEmbedDim);
    L.off_t_xn = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    L.off_t_hc_lo = bump(static_cast<uint64_t>(T) * S::kHcLowRank * sizeof(float));
    L.off_t_hc_gate = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    L.off_t_tmp8192 = bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(float));
    L.off_t_tmp4096 = bump(static_cast<uint64_t>(T) * S::kGdnValDim * sizeof(float));
    L.off_t_tmp2048 = bump(static_cast<uint64_t>(T) * S::kHiddenSize * sizeof(float));
    L.off_t_tmp512 = bump(static_cast<uint64_t>(T) * S::kIdxProjOut * sizeof(float));
    L.off_t_tmp512_b = bump(static_cast<uint64_t>(T) * S::kQsaKvDim * sizeof(float));
    L.off_t_tmp512_c = bump(static_cast<uint64_t>(T) * S::kSharedInter * sizeof(float));
    L.off_t_small_a = bump(static_cast<uint64_t>(T) * S::kNumExperts * sizeof(float));
    L.off_t_small_b = bump(static_cast<uint64_t>(T) * S::kGdnValHeads * sizeof(float));
    L.off_t_x_bf16 = pf_f32 ? 0ull : bump(static_cast<uint64_t>(T) * S::kHcStreamDim * sizeof(uint16_t));

    // Borrowed weight dequant buffers: 2 x 64 MiB FP32 + 3 MiB small-weight FP32 (0 cuBLAS ws) on sm_61;
    // 2 x 32 MiB BF16/FP8 + 32 MiB cuBLASLt workspace on sm_80+.
    L.off_w_primary = bump(pf_f32 ? (64ull << 20) : (32ull << 20));
    L.off_w_extra = bump(pf_f32 ? (64ull << 20) : (32ull << 20));
    L.off_w_small_f32 = pf_f32 ? bump(3ull << 20) : 0ull;
    L.off_blas_ws = pf_f32 ? 0ull : bump(32ull << 20);

    L.need_sparse_qsa = (cur_pos + batch > indexer_budget);
    L.sparse_scores_stride = L.need_sparse_qsa
        ? ((cur_pos + batch) / S::kIdxCompressRatio + 16u)
        : 0u;
    // Phase 13B: Sub-tile d_t_idx_scores to 64 rows past 128K (256 -> 64 MiB at 1M, saving 114 slots!)
    // while keeping T=256 completely untouched at <= 128K (0.00% small-job tax).
    L.idx_score_rows = L.need_sparse_qsa
        ? (((cur_pos + batch) > 131072u) ? std::min<uint32_t>(T, 64u) : T)
        : 0u;
    L.off_t_idx_scores = L.need_sparse_qsa
        ? bump(static_cast<uint64_t>(L.idx_score_rows) * L.sparse_scores_stride * sizeof(float))
        : 0u;
    L.off_t_idx_cells = L.need_sparse_qsa
        ? bump(static_cast<uint64_t>(T) * indexer_budget * sizeof(int32_t))
        : 0u;

    L.total_bytes = b_off;
    L.n_borrow_slots = static_cast<uint32_t>((b_off + expert_slot_bytes - 1ull) / expert_slot_bytes);
    return L;
}

}  // namespace

// Slot count handed to compute_prefill_megabatch_plan(): with the host expert arena released (24 GB+ all-VRAM),
// only slots above the 10,240 resident experts are borrowable, so present exactly that budget to the planner
// (hard_max_borrow = active - 64) and let it shrink the batch instead of over-planning and falling back.
// With host backing (8-16 GB GPUs) the planner keeps its original active-slot view unchanged.
uint32_t prefill_plan_slots(uint32_t active_expert_slots, bool host_released) {
    using S = Qwen4A3BShape;
    if (!host_released || active_expert_slots < S::kTotalExperts) return active_expert_slots;
    return (active_expert_slots - S::kTotalExperts) + 64u;
}

void warn_chunked_prefill_fallback_once(uint32_t active_expert_slots, uint32_t batch) {
    static std::atomic<bool> warned{false};
    if (warned.exchange(true, std::memory_order_relaxed)) return;
    std::fprintf(stderr,
                 "[extensa] warning: GPU mega-batch prefill scratch unavailable (active_slots=%u, batch=%u); "
                 "falling back to 16-token chunked prefill (expect ~10x slower prefill)\n",
                 active_expert_slots, batch);
}

PrefillMegaBatchPlan compute_prefill_megabatch_plan(uint32_t requested_batch,
                                                    uint32_t active_expert_slots,
                                                    uint32_t cur_pos,
                                                    uint32_t indexer_budget,
                                                    uint32_t drafter_window,
                                                    uint32_t drafter_num_taps,
                                                    bool hybrid_cpu_enabled,
                                                    uint32_t max_batch_cap,
                                                    bool pf_f32,
                                                    uint64_t expert_slot_bytes,
                                                    bool host_released,
                                                    bool deterministic_prefill) {
    PrefillMegaBatchPlan plan{};
    const uint32_t cap = std::min<uint32_t>(max_batch_cap, PrefillMegaBatchPlan::kHardMaxBatch);
    const uint32_t req = std::min<uint32_t>(requested_batch, cap);
    if (req == 0u || active_expert_slots <= 64u) return plan;

    const uint32_t hard_max_borrow = active_expert_slots - 64u;
    // Preserve at least 25% of VRAM expert slots (min 64) when sizing large >4K mega-batches
    // so warm resident hits remain high while streaming cold experts once!
    const uint32_t soft_min_keep = std::max<uint32_t>(64u, active_expert_slots / 4u);
    // Host arena released (all-VRAM): active_expert_slots is already the pure-scratch view above all 10,240 resident
    // experts (prefill_plan_slots), so there is no warm residency to protect and the full hard limit is borrowable.
    const uint32_t soft_max_borrow =
        host_released ? hard_max_borrow
                      : ((active_expert_slots > soft_min_keep) ? (active_expert_slots - soft_min_keep) : hard_max_borrow);

    auto preferred_stage_bufs = [&](uint32_t b) -> uint32_t {
        // Keep stage buffers <= 4 for large >= 4K batches so 64 extra hot experts stay resident in VRAM
        // (saves 64 misses/layer + 64 slot restores while 4x32=128 staged experts still saturate PCIe!).
        if (hybrid_cpu_enabled || b >= 4096u) {
            return (b >= 1024u && active_expert_slots >= 768u) ? 4u : 2u;
        }
        if (b >= 2048u && active_expert_slots >= 1280u) return 6u;
        if (b >= 1024u && active_expert_slots >= 768u) return 4u;
        return 2u;
    };

    auto try_fit = [&](uint32_t b, uint32_t borrow_limit, PrefillVramLayout& out_lay) -> bool {
        const uint32_t pref = preferred_stage_bufs(b);
        const uint32_t candidates[3] = {pref, (pref > 4u) ? 4u : 2u, 2u};
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            const uint32_t nsb = candidates[ci];
            if (ci > 0u && nsb == candidates[ci - 1u]) continue;
            const PrefillVramLayout lay = compute_prefill_vram_layout(
                b, nsb, cur_pos, indexer_budget, drafter_window, drafter_num_taps, pf_f32, expert_slot_bytes,
                prefill_moe_fixed_acc(pf_f32, host_released, deterministic_prefill));
            if (lay.n_borrow_slots <= borrow_limit) {
                out_lay = lay;
                return true;
            }
        }
        return false;
    };

    PrefillVramLayout chosen{};
    // 1. Try the full requested batch within soft headroom (for >4K) or hard headroom (for <=4K)
    const uint32_t req_limit = (req > 4096u) ? soft_max_borrow : hard_max_borrow;
    if (try_fit(req, req_limit, chosen)) {
        plan.mega_batch = req;
        plan.dense_tile = chosen.T;
        plan.n_stage_bufs = chosen.n_stage_bufs;
        plan.n_borrow_slots = chosen.n_borrow_slots;
        plan.borrow_bytes = chosen.total_bytes;
        return plan;
    }

    // 2. Binary search the largest batch <= req that fits in soft_max_borrow (then hard_max_borrow if < 1024)
    auto search_max_batch = [&](uint32_t limit, uint32_t& out_b, PrefillVramLayout& out_lay) -> bool {
        if (!try_fit(1u, limit, out_lay)) return false;
        uint32_t lo = 1u;
        uint32_t hi = req;
        PrefillVramLayout best_lay = out_lay;
        uint32_t best_b = 1u;
        while (lo <= hi) {
            const uint32_t mid = lo + ((hi - lo) >> 1);
            PrefillVramLayout cand{};
            if (try_fit(mid, limit, cand)) {
                best_b = mid;
                best_lay = cand;
                lo = mid + 1u;
            } else {
                hi = mid - 1u;
            }
        }
        // Align large split chunks down to clean 256-token dense tile boundaries when splitting
        if (best_b < req && best_b >= 512u) {
            const uint32_t aligned = best_b & ~255u;
            if (aligned >= 256u && try_fit(aligned, limit, best_lay)) {
                best_b = aligned;
            }
        }
        out_b = best_b;
        out_lay = best_lay;
        return true;
    };

    uint32_t best_b = 0u;
    if (search_max_batch(soft_max_borrow, best_b, chosen) && best_b >= 1024u) {
        plan.mega_batch = best_b;
        plan.dense_tile = chosen.T;
        plan.n_stage_bufs = chosen.n_stage_bufs;
        plan.n_borrow_slots = chosen.n_borrow_slots;
        plan.borrow_bytes = chosen.total_bytes;
        return plan;
    }
    if (search_max_batch(hard_max_borrow, best_b, chosen)) {
        plan.mega_batch = best_b;
        plan.dense_tile = chosen.T;
        plan.n_stage_bufs = chosen.n_stage_bufs;
        plan.n_borrow_slots = chosen.n_borrow_slots;
        plan.borrow_bytes = chosen.total_bytes;
    }
    return plan;
}

bool Qwen4Engine::forward_prefill_gpu_impl(const int32_t* token_ids,
                                           uint32_t batch,
                                           bool compute_last_logits,
                                           std::string& err,
                                           CancelCheck cancel,
                                           bool* out_cancelled,
                                           const uint16_t* vision_embs_bf16,
                                           uint32_t* vision_cursor,
                                           uint32_t vision_emb_count,
                                           const int32_t* d_mrope_pos3d_all,
                                           bool defer_restore) {
    using S = Qwen4A3BShape;
    constexpr uint32_t kMaxMegaBatch = PrefillMegaBatchPlan::kHardMaxBatch;
    auto flush_ignore = [&]() {
        std::string ferr;
        (void) flush_deferred_borrowed_slots(ferr);
    };

    if (out_cancelled) *out_cancelled = false;
    if (batch == 0) return true;
    if (cancel.is_cancelled()) {
        std::string ferr;
        if (!flush_deferred_borrowed_slots(ferr)) {
            if (out_cancelled) *out_cancelled = false;
            err = "cancelled, and deferred borrowed-slot flush failed: " + ferr;
            return false;
        }
        if (out_cancelled) *out_cancelled = true;
        err = "cancelled";
        return false;
    }
    if (batch > kMaxMegaBatch) {
        err = "forward_prefill_gpu batch exceeds kMaxMegaBatch";
        flush_ignore();
        return false;
    }
    if (seq_.pos < 0 || static_cast<uint32_t>(seq_.pos) + batch > shared_.max_ctx) {
        err = "context length exceeded in forward_prefill_gpu";
        flush_ignore();
        return false;
    }
    if (shared_.drafter && shared_.drafter->has_pending_commit()) {
        if (!shared_.drafter->flush_pending_commit(dev_.stream, err)) {
            flush_ignore();
            return false;
        }
    }

    const auto pf_setup_t0 = std::chrono::steady_clock::now();

    // Validate the whole batch before any KV/PLE/VRAM side effect.
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            flush_ignore();
            return false;
        }
    }

    // Drain any in-flight overlapped state commit & LRFU promotions & ensure stream_ is done with tail expert slots before borrowing them!
    if (!sync_commit_stream(err)) { flush_ignore(); return false; }
    if (!drain_round_promotions(/*blocking=*/true, err)) { flush_ignore(); return false; }
    if (!cuda_stream_sync(dev_.copy_stream, err)) { flush_ignore(); return false; }
    for (auto& ps : promo_ring_) {
        if (ps.active) {
            if (ps.vram_slot < active_expert_slots_) {
                slot_to_expert_[ps.vram_slot] = static_cast<int32_t>(ps.expert_gid);
                expert_to_slot_[ps.expert_gid] = static_cast<int32_t>(ps.vram_slot);
                heap_push(ps.vram_slot);
            }
            ps.active = false;
        }
    }
    if (!cuda_stream_sync(dev_.stream, err)) { flush_ignore(); return false; }
    dev_.arm_probe_pending = false;  // stream_ synced; ev_arm_start_/end_ free for Stage 57 prefill pacing

    const bool pf_f32 = dev_.blas.is_sm61();
    const auto& el = shared_.w->expert_layout;
    const uint32_t NT = shared_.drafter ? static_cast<uint32_t>(shared_.drafter->config().target_layer_ids.size()) : 0u;
    const uint32_t drafter_win = shared_.drafter ? shared_.drafter->config().sliding_window : 0u;
    const bool host_released = (shared_.w->pinned_experts.host_base() == nullptr);

    auto plan_for = [&](uint32_t slots, bool hybrid) -> PrefillMegaBatchPlan {
        return compute_prefill_megabatch_plan(batch, prefill_plan_slots(slots, host_released),
                                              static_cast<uint32_t>(seq_.pos), shared_.w->config.indexer_budget, drafter_win, NT,
                                              hybrid, kMaxMegaBatch, pf_f32, el.slot_bytes, host_released,
                                              deterministic_prefill_);
    };
    auto plan_fits = [&](const PrefillMegaBatchPlan& p, uint32_t slots) -> bool {
        return p.mega_batch >= batch && p.n_borrow_slots + 64u <= slots &&
               !(host_released && slots >= S::kTotalExperts && p.n_borrow_slots > slots - S::kTotalExperts);
    };
    // Borrowable scratch only fits a smaller mega-batch: split into GPU sub-batches instead of dropping to 16-token
    // chunks (each sub-call allocates only its own KV pages and re-plans; strictly smaller batches terminate).
    auto run_split = [&](uint32_t sub_batch) -> bool {
        EXTENSA_ASSERT(sub_batch >= kGpuPrefillMinBatch && sub_batch < batch);
        uint32_t off = 0u;
        while (off < batch) {
            const uint32_t c = std::min<uint32_t>(sub_batch, batch - off);
            const bool last = (off + c == batch);
            if (!forward_prefill_gpu(token_ids + off, c, last && compute_last_logits, err, cancel, out_cancelled,
                                     vision_embs_bf16, vision_cursor, vision_emb_count, d_mrope_pos3d_all,
                                     last ? defer_restore : true)) {
                return false;
            }
            off += c;
        }
        return true;
    };

    // Pre-plan against the slot count left after this batch's KV pages are carved, BEFORE allocating them, so an
    // oversized batch splits immediately without paying full-batch KV allocation.
    const float env_cpu_share_pre = shared_.cfg.prefill_cpu_share;
    const bool hybrid_candidate = (env_cpu_share_pre != 0.0f) && (dev_.cpu_pool.num_threads() > 0u) &&
                                  !host_released && (batch >= prefill_hybrid_min_batch(env_cpu_share_pre));
    {
        const uint32_t est_slots = estimate_active_slots_after_kv(static_cast<uint32_t>(seq_.pos) + batch);
        const PrefillMegaBatchPlan pre = plan_for(est_slots, hybrid_candidate);
        if (!plan_fits(pre, est_slots) && pre.mega_batch >= kGpuPrefillMinBatch && pre.mega_batch < batch) {
            return run_split(pre.mega_batch);
        }
    }

    // Ensure KV pages for this chunk only so active_expert_slots_ reflects final borrowable VRAM
    // without pre-allocating empty future pages across a multi-chunk 512K-1M prompt!
    if (!ensure_kv_pages(static_cast<uint32_t>(seq_.pos) + batch, err)) {
        flush_ignore();
        return false;
    }
    if (deferred_active_slots_ != 0xFFFFFFFFu && deferred_active_slots_ > active_expert_slots_) {
        deferred_active_slots_ = active_expert_slots_;
    }

    const float env_cpu_share = shared_.cfg.prefill_cpu_share;
    const bool experts_pinned = shared_.w->pinned_experts.is_pinned() || shared_.w->pinned_experts.is_partially_pinned();
    const bool auto_disable_hybrid_pinned_fp4 =
        (env_cpu_share < 0.0f) && !pf_f32 && (batch >= 1024u) &&
        shared_.w->pinned_experts.is_pinned() && ops::prefill_fp4_tc_enabled();
    const bool has_sc6_outliers = (shared_.w->sc6_outlier_count > 0u);
    const uint32_t hybrid_min_batch = prefill_hybrid_min_batch(env_cpu_share);
    bool hybrid_cpu_enabled = (env_cpu_share != 0.0f) && !auto_disable_hybrid_pinned_fp4 &&
                              (dev_.cpu_pool.num_threads() > 0u) &&
                              (shared_.w->pinned_experts.host_base() != nullptr) && (batch >= hybrid_min_batch);
    const bool need_cpu_bufs = hybrid_cpu_enabled || has_sc6_outliers;
    if (need_cpu_bufs && h_prefill_cpu_cap_toks_ < batch) {
        const uint64_t each_bytes = static_cast<uint64_t>(batch) * S::kHiddenSize * sizeof(uint16_t);
        uint64_t mem_tot = 0, mem_avail = 0, swap_free = 0;
        compat::query_host_mem_bytes(mem_tot, mem_avail, swap_free);
        if (!has_sc6_outliers && mem_avail < each_bytes * 2ull + (1ull << 30)) {
            hybrid_cpu_enabled = false;
        } else {
            if (h_prefill_cpu_mixed_) {
                cuda_free_pinned_small(h_prefill_cpu_mixed_);
                h_prefill_cpu_mixed_ = nullptr;
            }
            if (h_prefill_cpu_out_) {
                cuda_free_pinned_small(h_prefill_cpu_out_);
                h_prefill_cpu_out_ = nullptr;
            }
            h_prefill_cpu_cap_toks_ = 0u;
            void* pm = nullptr;
            void* po = nullptr;
            std::string perr;
            bool oom = false;
            if (cuda_alloc_pinned_small(pm, each_bytes, perr, &oom) &&
                cuda_alloc_pinned_small(po, each_bytes, perr, &oom)) {
                h_prefill_cpu_mixed_ = static_cast<uint16_t*>(pm);
                h_prefill_cpu_out_ = static_cast<uint16_t*>(po);
                h_prefill_cpu_cap_toks_ = batch;
            } else {
                if (pm) cuda_free_pinned_small(pm);
                if (po) cuda_free_pinned_small(po);
                if (has_sc6_outliers || !oom) {
                    err = has_sc6_outliers ? "SC6 CPU-only experts require prefill staging buffers: " + perr : perr;
                    flush_ignore();
                    return false;
                }
                hybrid_cpu_enabled = false;
            }
        }
    }

    const uint32_t n_slots = active_expert_slots_;
    const PrefillMegaBatchPlan plan = plan_for(n_slots, hybrid_cpu_enabled);

    if (!plan_fits(plan, n_slots)) {
        if (plan.mega_batch >= kGpuPrefillMinBatch && plan.mega_batch < batch) return run_split(plan.mega_batch);
        // Fallback to standard chunked prefill if VRAM expert pool is tiny (flush deferred tail first).
        warn_chunked_prefill_fallback_once(n_slots, batch);
        if (!flush_deferred_borrowed_slots(err)) return false;
        uint32_t off = 0;
        while (off < batch) {
            if (cancel.is_cancelled()) {
                if (out_cancelled) *out_cancelled = true;
                err = "cancelled";
                return false;
            }
            const uint32_t c = std::min<uint32_t>(kMaxDecodeChunk, batch - off);
            if (!forward_chunk(token_ids + off, c, (off + c == batch) && compute_last_logits, err,
                               false, false, nullptr, nullptr, nullptr, 0u, 0u,
                               vision_embs_bf16, vision_cursor, vision_emb_count, d_mrope_pos3d_all)) return false;
            off += c;
        }
        return true;
    }

    PrefillChunk chunk{*this, err, el, token_ids, batch, compute_last_logits, cancel, out_cancelled,
                       vision_embs_bf16, vision_cursor, vision_emb_count, d_mrope_pos3d_all, defer_restore,
                       pf_f32, NT, drafter_win, host_released, env_cpu_share, experts_pinned,
                       has_sc6_outliers, hybrid_cpu_enabled, n_slots};
    return chunk.run(plan, pf_setup_t0);
}

Qwen4Engine::PrefillChunk::~PrefillChunk() {
    if (bounce_pref_thread.joinable()) bounce_pref_thread.join();
    if (ple_fetch_thread.joinable()) ple_fetch_thread.join();
}

void Qwen4Engine::PrefillChunk::flush_ignore() {
        std::string ferr;
        (void) engine.flush_deferred_borrowed_slots(ferr);
}

bool Qwen4Engine::PrefillChunk::fail() {
    if (bounce_pref_thread.joinable()) bounce_pref_thread.join();
    if (ple_fetch_thread.joinable()) ple_fetch_thread.join();
    std::string tmp;
    if (!restore_borrowed_slots(tmp, false)) {
        if (out_cancelled) *out_cancelled = false;
        if (!tmp.empty()) {
            err = err.empty() ? tmp : (err + "; borrowed-slot restore failed: " + tmp);
        }
    }
    return false;
}

// Start PLE after the leaf GPU batch is confirmed so the fetch overlaps setup and layer 0.
bool Qwen4Engine::PrefillChunk::start_ple_async() {
    ple_rows.resize(static_cast<size_t>(batch) * S::kPleNumHeads);
    next_prev_tok1 = engine.seq_.prev_tok1;
    next_prev_tok2 = engine.seq_.prev_tok2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        compute_ple_row_ids(tok, next_prev_tok1, next_prev_tok2, engine.shared_.w->ple,
                            ple_rows.data() + static_cast<size_t>(t) * S::kPleNumHeads);
        next_prev_tok2 = next_prev_tok1;
        next_prev_tok1 = tok;
    }
    const size_t ple_mega_bytes = static_cast<size_t>(batch) * S::kPleEmbedDim;
    if (engine.ple_mega_buf_.size() < ple_mega_bytes) engine.ple_mega_buf_.resize(ple_mega_bytes);
    ple_fetch_ok = false;
    ple_fetch_err.clear();
    ple_fetch_stats = {};
    ple_fetch_thread = std::thread([this]() {
        ple_fetch_ok = engine.fetch_ple_batch_with_cache(ple_rows.data(), batch, engine.ple_mega_buf_.data(),
                                                         ple_fetch_err, &ple_fetch_stats);
    });
    return true;
}

namespace {

struct WorkspaceRegion {
    uint8_t* base;
    uint64_t bytes;

    template <typename Element>
    Element* slice(uint64_t offset, uint64_t count) const {
        EXTENSA_ASSERT(base != nullptr && offset <= bytes);
        EXTENSA_ASSERT(count <= (bytes - offset) / sizeof(Element));
        uint8_t* ptr = base + offset;
        EXTENSA_ASSERT(reinterpret_cast<uintptr_t>(ptr) % alignof(Element) == 0u);
        return reinterpret_cast<Element*>(ptr);
    }
};

}  // namespace

bool Qwen4Engine::PrefillChunk::bind_workspace(const PrefillMegaBatchPlan& plan) {
    const PrefillVramLayout L = compute_prefill_vram_layout(
        batch, plan.n_stage_bufs, static_cast<uint32_t>(engine.seq_.pos), engine.shared_.w->config.indexer_budget, drafter_win, NT, pf_f32, el.slot_bytes,
        prefill_moe_fixed_acc(pf_f32, host_released, engine.deterministic_prefill_));
    ws.T = L.T;
    ws.n_stage_bufs = L.n_stage_bufs;
    ws.keep_taps = L.keep_taps;
    ws.total_pairs_cap = L.total_pairs_cap;
    ws.need_sparse_qsa = L.need_sparse_qsa;
    ws.sparse_scores_stride = L.sparse_scores_stride;
    ws.idx_score_rows = L.idx_score_rows;
    ws.meta_total_bytes = L.meta_total_bytes;
    tap_start = batch - ws.keep_taps;
    n_borrow = L.n_borrow_slots;

    // Dynamically size pinned host scratch for double-buffered embed/PLE + up to 16K router & MoE metadata!
    uint64_t hp_off = 0u;
    auto hp_bump = [&](uint64_t bytes) -> uint64_t {
        hp_off = (hp_off + 255ull) & ~255ull;
        const uint64_t r = hp_off;
        hp_off += bytes;
        return r;
    };
    const uint64_t hp_emb0 = hp_bump(static_cast<uint64_t>(ws.T) * S::kHiddenSize * sizeof(uint16_t));
    const uint64_t hp_emb1 = hp_bump(static_cast<uint64_t>(ws.T) * S::kHiddenSize * sizeof(uint16_t));
    const uint64_t hp_ple0 = hp_bump(static_cast<uint64_t>(ws.T) * S::kPleEmbedDim);
    const uint64_t hp_ple1 = hp_bump(static_cast<uint64_t>(ws.T) * S::kPleEmbedDim);
    const uint64_t hp_ids = hp_bump(static_cast<uint64_t>(ws.total_pairs_cap) * sizeof(int32_t));
    const uint64_t hp_w = hp_bump(static_cast<uint64_t>(ws.total_pairs_cap) * sizeof(float));
    const uint64_t hp_meta = hp_bump(ws.meta_total_bytes);
    const uint64_t hp_need = (hp_off + 4095ull) & ~4095ull;
    if (!engine.h_mega_pinned_ || engine.h_mega_pinned_bytes_ < hp_need) {
        engine.release_mega_host();
        std::string perr;
        bool oom = false;
        if (!cuda_alloc_pinned_small(engine.h_mega_pinned_, hp_need, perr, &oom)) {
            if (oom) engine.h_mega_pinned_ = compat::aligned_alloc_bytes(4096, hp_need);
            if (!engine.h_mega_pinned_) {
                err = perr;
                if (oom) err += " and pageable prefill staging allocation failed";
                flush_ignore();
                return false;
            }
            engine.h_mega_pinned_is_pageable_ = true;
        }
        engine.h_mega_pinned_bytes_ = hp_need;
    }
    const WorkspaceRegion pinned{static_cast<uint8_t*>(engine.h_mega_pinned_), hp_need};

    const uint64_t emb_elems = static_cast<uint64_t>(ws.T) * S::kHiddenSize;
    const uint64_t ple_bytes = static_cast<uint64_t>(ws.T) * S::kPleEmbedDim;
    ws.h_emb_bufs[0] = pinned.slice<uint16_t>(hp_emb0, emb_elems);
    ws.h_emb_bufs[1] = pinned.slice<uint16_t>(hp_emb1, emb_elems);
    ws.h_ple_bufs[0] = pinned.slice<uint8_t>(hp_ple0, ple_bytes);
    ws.h_ple_bufs[1] = pinned.slice<uint8_t>(hp_ple1, ple_bytes);
    ws.h_ids = pinned.slice<int32_t>(hp_ids, ws.total_pairs_cap);
    ws.h_w = pinned.slice<float>(hp_w, ws.total_pairs_cap);
    ws.h_meta = pinned.slice<uint8_t>(hp_meta, L.meta_total_bytes);
    ws.h_route_hits = hp_emb1 - hp_emb0 >= hit_bytes
        ? WorkspaceRegion{pinned.base, hp_emb1}.slice<float>(hp_emb0, S::kTotalExperts) : nullptr;

    // A previous chunk may have overwritten slots still mapped to resident experts.
    // Clamp residency to its low-water mark while borrowing this chunk's own tail.
    EXTENSA_ASSERT(el.slot_bytes != 0u && n_borrow <= n_slots);
    EXTENSA_ASSERT(n_slots <= engine.shared_.w->expert_cache_vram.capacity() / el.slot_bytes);
    const uint64_t borrow_capacity = static_cast<uint64_t>(n_borrow) * el.slot_bytes;
    const uint64_t borrow_offset = static_cast<uint64_t>(n_slots - n_borrow) * el.slot_bytes;
    EXTENSA_ASSERT(L.total_bytes <= borrow_capacity);
    active_slots = std::min(n_slots - n_borrow, engine.deferred_active_slots_);
    eff_borrow = n_slots - active_slots;
    cache_base = engine.shared_.w->expert_cache_vram.base();
    host_base = engine.shared_.w->pinned_experts.host_base();
    const WorkspaceRegion arena{cache_base, engine.shared_.w->expert_cache_vram.capacity()};
    const WorkspaceRegion device{arena.slice<uint8_t>(borrow_offset, L.total_bytes), L.total_bytes};
    file_backed_experts = engine.shared_.w->pinned_experts.is_file_backed();

    const uint64_t stage_bytes = static_cast<uint64_t>(kStageHalf) * el.slot_bytes;
    EXTENSA_ASSERT(ws.n_stage_bufs >= 2u && ws.n_stage_bufs <= kMaxStageBufs);
    for (uint32_t s = 0u; s < ws.n_stage_bufs; ++s) {
        ws.d_stage[s] = device.slice<uint8_t>(L.off_stage[s], stage_bytes);
    }
    ws.d_route_hits = stage_bytes >= hit_bytes
        ? WorkspaceRegion{ws.d_stage[0], stage_bytes}.slice<float>(0, S::kTotalExperts) : nullptr;
    const uint64_t tile = ws.T;
    const uint64_t hidden_elems = static_cast<uint64_t>(batch) * S::kHiddenSize;
    const uint64_t inter_elems = static_cast<uint64_t>(kMaxWavePairs) * S::kMoeInter;
    const uint64_t dequant_bytes = pf_f32 ? (64ull << 20) : (32ull << 20);
    ws.d_m_R = device.slice<float>(L.off_R, static_cast<uint64_t>(batch) * S::kHcStreamDim);
    ws.d_m_mixed = device.slice<float>(L.off_mixed, hidden_elems);
    ws.d_m_mixed_bf16 = device.slice<uint16_t>(L.off_mixed_16, hidden_elems);
    ws.d_m_block_out = device.slice<float>(L.off_block_out, hidden_elems);
    ws.d_m_shared_out = device.slice<float>(L.off_shared_out, hidden_elems);
    ws.d_m_moe_acc = L.off_moe_acc
        ? device.slice<float>(L.off_moe_acc, hidden_elems * 2u) : nullptr;
    ws.d_m_shared_gate = device.slice<float>(L.off_shared_gate, batch);
    ws.d_m_hc_inject = device.slice<float>(L.off_hc_inject, static_cast<uint64_t>(batch) * S::kHcCount);
    ws.d_m_router_ids = device.slice<int32_t>(L.off_router_ids, ws.total_pairs_cap);
    ws.d_m_router_w = device.slice<float>(L.off_router_w, ws.total_pairs_cap);
    ws.d_m_moe_inter = device.slice<float>(L.off_moe_inter, inter_elems / 2u);
    ws.d_m_g_meta = device.slice<uint8_t>(L.off_g_meta, L.meta_total_bytes);
    ws.d_m_taps = ws.keep_taps
        ? device.slice<float>(L.off_taps, static_cast<uint64_t>(ws.keep_taps) * NT * S::kHiddenSize) : nullptr;
    ws.d_t_emb = device.slice<uint16_t>(L.off_t_emb, emb_elems);
    ws.d_t_ple = device.slice<uint8_t>(L.off_t_ple, ple_bytes);
    ws.d_t_xn = device.slice<float>(L.off_t_xn, tile * S::kHcStreamDim);
    ws.d_t_hc_lo = device.slice<float>(L.off_t_hc_lo, tile * S::kHcLowRank);
    ws.d_t_hc_gate = device.slice<float>(L.off_t_hc_gate, tile * S::kHcStreamDim);
    ws.d_t_tmp8192 = device.slice<float>(L.off_t_tmp8192, tile * S::kHcStreamDim);
    ws.d_t_tmp4096 = device.slice<float>(L.off_t_tmp4096, tile * S::kGdnValDim);
    ws.d_t_tmp2048 = device.slice<float>(L.off_t_tmp2048, tile * S::kHiddenSize);
    ws.d_t_tmp512 = device.slice<float>(L.off_t_tmp512, tile * S::kIdxProjOut);
    ws.d_t_tmp512_b = device.slice<float>(L.off_t_tmp512_b, tile * S::kQsaKvDim);
    ws.d_t_tmp512_c = device.slice<float>(L.off_t_tmp512_c, tile * S::kSharedInter);
    ws.d_t_small_a = device.slice<float>(L.off_t_small_a, tile * S::kNumExperts);
    ws.d_t_small_b = device.slice<float>(L.off_t_small_b, tile * S::kGdnValHeads);
    ws.d_t_x_bf16 = !pf_f32
        ? device.slice<uint16_t>(L.off_t_x_bf16, tile * S::kHcStreamDim) : nullptr;
    ws.d_w_bf16_primary = device.slice<uint16_t>(L.off_w_primary, dequant_bytes / sizeof(uint16_t));
    ws.d_w_bf16_extra = device.slice<uint16_t>(L.off_w_extra, dequant_bytes / sizeof(uint16_t));
    ws.d_w_small_f32 = pf_f32
        ? device.slice<float>(L.off_w_small_f32, (3ull << 20) / sizeof(float)) : nullptr;
    ws.d_blas_ws = !pf_f32
        ? device.slice<uint8_t>(L.off_blas_ws, 32ull << 20) : nullptr;
    ws.d_t_idx_scores = ws.need_sparse_qsa
        ? device.slice<float>(L.off_t_idx_scores, static_cast<uint64_t>(ws.idx_score_rows) * ws.sparse_scores_stride) : nullptr;
    ws.d_t_idx_cells = ws.need_sparse_qsa
        ? device.slice<int32_t>(L.off_t_idx_cells, tile * engine.shared_.w->config.indexer_budget) : nullptr;

    ws.d_m_mixed_f16 = ws.d_m_mixed_bf16;
    ws.d_w_f32_primary = reinterpret_cast<float*>(ws.d_w_bf16_primary);
    ws.d_w_f32_extra = reinterpret_cast<float*>(ws.d_w_bf16_extra);

    // FP32 execution reuses the 16-bit slabs for packed INT8 values and row scales.
    const uint64_t x_q8_bytes = (hidden_elems + 255ull) & ~255ull;
    const uint64_t inter_q8_bytes = (inter_elems + 255ull) & ~255ull;
    ws.d_m_x_q8 = reinterpret_cast<uint8_t*>(ws.d_m_mixed_f16);
    ws.d_m_x_sc = WorkspaceRegion{ws.d_m_x_q8, hidden_elems * sizeof(uint16_t)}.slice<float>(x_q8_bytes, batch);
    ws.d_m_inter_q8 = reinterpret_cast<uint8_t*>(ws.d_m_moe_inter);
    ws.d_m_inter_sc =
        WorkspaceRegion{ws.d_m_inter_q8, inter_elems * sizeof(uint16_t)}.slice<float>(inter_q8_bytes, kMaxWavePairs);

    // The host and device metadata have the same layout for one batched upload.
    const WorkspaceRegion host_meta{ws.h_meta, L.meta_total_bytes};
    const WorkspaceRegion device_meta{ws.d_m_g_meta, L.meta_total_bytes};
    ws.h_all_slots = host_meta.slice<const uint8_t*>(L.meta_slots_off, S::kNumExperts);
    ws.h_all_uoff = host_meta.slice<uint32_t>(L.meta_uoff_off, S::kNumExperts);
    ws.h_all_ucnt = host_meta.slice<uint32_t>(L.meta_ucnt_off, S::kNumExperts);
    ws.h_all_ptok = host_meta.slice<uint32_t>(L.meta_ptok_off, ws.total_pairs_cap);
    ws.h_all_pw = host_meta.slice<float>(L.meta_pw_off, ws.total_pairs_cap);
    ws.d_all_slots = device_meta.slice<const uint8_t*>(L.meta_slots_off, S::kNumExperts);
    ws.d_all_uoff = device_meta.slice<uint32_t>(L.meta_uoff_off, S::kNumExperts);
    ws.d_all_ucnt = device_meta.slice<uint32_t>(L.meta_ucnt_off, S::kNumExperts);
    ws.d_all_ptok = device_meta.slice<uint32_t>(L.meta_ptok_off, ws.total_pairs_cap);
    ws.d_all_pw = device_meta.slice<float>(L.meta_pw_off, ws.total_pairs_cap);

    ws.mixed_bytes = L.off_mixed_16 - L.off_mixed;
    ws.moe_inter_bytes = L.off_g_meta - L.off_moe_inter;
    ws.weight_extra_bytes = ws.d_blas_ws ? L.off_blas_ws - L.off_w_extra : 0u;
    ws.packed_capacity = ws.d_blas_ws ? L.off_blas_ws - L.off_w_primary : 0u;
    ws.taps_offset = borrow_offset + L.off_taps;

    // Detach the borrowed cuBLASLt workspace when restoring the slots.
    if (!engine.dev_.blas.set_workspace(ws.d_blas_ws, pf_f32 ? 0ull : (32ull << 20), err)) {
        flush_ignore();
        return false;
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::upload_embeddings() {
    // Commit the early PLE token history and upload embeddings.
    engine.seq_.prev_tok1 = next_prev_tok1;
    engine.seq_.prev_tok2 = next_prev_tok2;

    ev_tile_h2d[0] = engine.dev_.ev_a;
    ev_tile_h2d[1] = engine.dev_.ev_b;
    for (uint32_t off = 0, tile_idx = 0; off < batch; off += ws.T, ++tile_idx) {
        const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
        const uint32_t buf_i = tile_idx & 1u;
        if (tile_idx >= 2u) {
            if (!cuda_event_sync(ev_tile_h2d[buf_i], err)) { std::string tmp; restore_borrowed_slots(tmp, false); return false; }
        }
        uint16_t* h_emb = ws.h_emb_bufs[buf_i];
        for (uint32_t t = 0; t < tc; ++t) {
            const int32_t tok = token_ids[off + t];
            if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
                tok == engine.vision_.config().image_token_id) {
                if (*vision_cursor >= vision_emb_count) {
                    err = "vision embedding cursor overflow in forward_prefill_gpu";
                    std::string tmp; restore_borrowed_slots(tmp, false); return false;
                }
                std::memcpy(h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                            vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                            S::kHiddenSize * sizeof(uint16_t));
            } else {
                std::memcpy(h_emb + static_cast<size_t>(t) * S::kHiddenSize,
                            engine.shared_.w->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                            S::kHiddenSize * sizeof(uint16_t));
            }
        }
        if (!cuda_copy_h2d_async(ws.d_t_emb, h_emb, static_cast<size_t>(tc) * S::kHiddenSize * sizeof(uint16_t), engine.dev_.stream, err)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
        if (!cuda_event_record(ev_tile_h2d[buf_i], engine.dev_.stream, err)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
        if (!kernels::replicate_embed_bf16_to_hc(ws.d_t_emb,
                                                 ws.d_m_R + static_cast<size_t>(off) * S::kHcStreamDim,
                                                 S::kHiddenSize, S::kHcCount, engine.dev_.stream, err, tc)) {
            std::string tmp; restore_borrowed_slots(tmp, false); return false;
        }
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::run_ple() {
    const auto tp0 = pf_t0();
    uint8_t* w_ple_k_fp8 = reinterpret_cast<uint8_t*>(ws.d_w_bf16_primary);  // 16 MiB
    uint8_t* w_ple_v_fp8 = w_ple_k_fp8 + (16ull << 20);                   // 4 MiB
    auto* d_ple_x_sc = reinterpret_cast<float*>(w_ple_k_fp8 + (20ull << 20));
    uint16_t* w_ple_k_bf16 = ws.d_w_bf16_primary;                            // 32 MiB
    uint16_t* w_ple_v_bf16 = ws.d_w_bf16_extra;                              // 8 MiB
    float* w_ple_k_f32 = ws.d_w_f32_primary;                                 // 64 MiB
    float* w_ple_v_f32 = ws.d_w_f32_extra;                                   // 16 MiB
    if (pf_f32) {
        if (!engine.dev_.blas.dequant_q6_to_f32(engine.shared_.w->ple_key_proj, w_ple_k_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(engine.shared_.w->ple_val_proj, w_ple_v_f32, engine.dev_.stream, err)) return fail();
    } else if (use_fp8_tc) {
        if (!engine.dev_.blas.dequant_q6_to_fp8(engine.shared_.w->ple_key_proj, w_ple_k_fp8, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(engine.shared_.w->ple_val_proj, w_ple_v_fp8, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.fill_f32(d_ple_x_sc, engine.shared_.w->ple.weight_scale, ws.T, engine.dev_.stream, err)) return fail();
    } else {
        if (!engine.dev_.blas.dequant_q6_to_bf16(engine.shared_.w->ple_key_proj, w_ple_k_bf16, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(engine.shared_.w->ple_val_proj, w_ple_v_bf16, engine.dev_.stream, err)) return fail();
    }

    // Join background deduplicated+coalesced mega-batch PLE fetch launched at top of forward_prefill_gpu!
    const auto t_ple_join0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};
    if (ple_fetch_thread.joinable()) ple_fetch_thread.join();
    // Merge worker stats on the GPU owner thread after join (eliminates data race on engine.stats_).
    engine.stats_.ple_ram_hits += ple_fetch_stats.ram_hits;
    engine.stats_.ple_ssd_reads += ple_fetch_stats.ssd_reads;
    engine.stats_.ple_io_ms += ple_fetch_stats.io_ms;
    ple_fetch_stats = {};
    if (moe_subprofile) {
        sub_ple_wait_ms += std::chrono::duration<double, std::milli>(pf_t0() - t_ple_join0).count();
    }
    if (!ple_fetch_ok) {
        err = ple_fetch_err.empty() ? "async PLE fetch failed" : ple_fetch_err;
        return fail();
    }

    const auto t_ple_gpu0 = moe_subprofile ? pf_t0() : std::chrono::steady_clock::time_point{};
    const uint32_t n_ple_tiles = (batch + ws.T - 1u) / ws.T;
    uint8_t* d_ple_alt = use_fp8_tc
                             ? reinterpret_cast<uint8_t*>(ws.d_w_bf16_extra)
                             : (pf_f32 ? (reinterpret_cast<uint8_t*>(ws.d_w_f32_extra) + (16ull << 20))
                                       : (reinterpret_cast<uint8_t*>(ws.d_w_bf16_extra) + (8ull << 20)));
    uint8_t* d_ple_dev[2] = {ws.d_t_ple, d_ple_alt};
    void* ev_tile_comp[2] = {engine.dev_.ev_commit_fork, engine.dev_.ev_commit_done};
    const bool use_ple_overlap = (engine.dev_.commit_stream != nullptr) && (n_ple_tiles > 1u);

    auto enqueue_ple_tile_commit = [&](uint32_t tile_idx) -> bool {
        const uint32_t buf_i = tile_idx & 1u;
        const uint32_t off = tile_idx * ws.T;
        const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
        if (tile_idx >= 2u) {
            if (!cuda_event_sync(ev_tile_h2d[buf_i], err)) return false;
            if (!cuda_stream_wait_event(engine.dev_.commit_stream, ev_tile_comp[buf_i], err)) return false;
        }
        uint8_t* h_ple = ws.h_ple_bufs[buf_i];
        std::memcpy(h_ple, engine.ple_mega_buf_.data() + static_cast<size_t>(off) * S::kPleEmbedDim,
                    static_cast<size_t>(tc) * S::kPleEmbedDim);
        if (!cuda_copy_h2d_async(d_ple_dev[buf_i], h_ple, static_cast<size_t>(tc) * S::kPleEmbedDim,
                                 engine.dev_.commit_stream, err)) {
            return false;
        }
        return cuda_event_record(ev_tile_h2d[buf_i], engine.dev_.commit_stream, err);
    };

    if (use_ple_overlap) {
        // Ensure stream_ finished Layer 0's d_w_bf16_extra use before commit_stream_ stages tile 1 into d_ple_alt!
        if (!cuda_event_record(engine.dev_.ev_commit_fork, engine.dev_.stream, err)) return fail();
        if (!cuda_stream_wait_event(engine.dev_.commit_stream, engine.dev_.ev_commit_fork, err)) return fail();
        if (!enqueue_ple_tile_commit(0u)) return fail();
    }

    for (uint32_t tile_idx = 0; tile_idx < n_ple_tiles; ++tile_idx) {
        const uint32_t off = tile_idx * ws.T;
        const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
        const uint32_t buf_i = tile_idx & 1u;
        uint8_t* d_cur_ple = use_ple_overlap ? d_ple_dev[buf_i] : ws.d_t_ple;
        if (use_ple_overlap) {
            if (!cuda_stream_wait_event(engine.dev_.stream, ev_tile_h2d[buf_i], err)) return fail();
        } else {
            if (tile_idx >= 2u) {
                if (!cuda_event_sync(ev_tile_h2d[buf_i], err)) return fail();
            }
            uint8_t* h_ple = ws.h_ple_bufs[buf_i];
            std::memcpy(h_ple, engine.ple_mega_buf_.data() + static_cast<size_t>(off) * S::kPleEmbedDim,
                        static_cast<size_t>(tc) * S::kPleEmbedDim);
            if (!cuda_copy_h2d_async(d_cur_ple, h_ple, static_cast<size_t>(tc) * S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
            if (!cuda_event_record(ev_tile_h2d[buf_i], engine.dev_.stream, err)) return fail();
        }

        float* val_tile = ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize;
        if (pf_f32) {
            if (!kernels::ple_dequant_fp8(d_cur_ple, engine.shared_.w->ple.weight_scale, ws.d_t_tmp2048, tc * S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_ple_k_f32, ws.d_t_tmp2048, ws.d_t_tmp8192, tc, S::kHcStreamDim, S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_ple_v_f32, ws.d_t_tmp2048, val_tile, tc, S::kHiddenSize, S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
        } else if (use_fp8_tc) {
            // d_cur_ple is ALREADY FP8-E4M3 with uniform scale w_->ple.weight_scale (skips dequant + BF16 convert!)
            if (!engine.dev_.blas.gemm_fp8_raw(w_ple_k_fp8, engine.shared_.w->ple_key_proj.row_scales, d_cur_ple, d_ple_x_sc, ws.d_t_tmp8192,
                                    tc, S::kHcStreamDim, S::kPleEmbedDim, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_fp8_raw(w_ple_v_fp8, engine.shared_.w->ple_val_proj.row_scales, d_cur_ple, d_ple_x_sc,
                                    val_tile, tc, S::kHiddenSize, S::kPleEmbedDim, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                return fail();
        } else {
            if (!kernels::ple_dequant_fp8(d_cur_ple, engine.shared_.w->ple.weight_scale, ws.d_t_tmp2048, tc * S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.convert_f32_to_bf16(ws.d_t_tmp2048, ws.d_t_x_bf16, tc * S::kPleEmbedDim, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_ple_k_bf16, ws.d_t_x_bf16, ws.d_t_tmp8192, tc, S::kHcStreamDim, S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_ple_v_bf16, ws.d_t_x_bf16, val_tile, tc, S::kHiddenSize, S::kPleEmbedDim, engine.dev_.stream, err))
                return fail();
        }

        if (use_ple_overlap) {
            if (!cuda_event_record(ev_tile_comp[buf_i], engine.dev_.stream, err)) return fail();
            if (tile_idx + 1u < n_ple_tiles) {
                if (!enqueue_ple_tile_commit(tile_idx + 1u)) return fail();
            }
        }

        float* R_tile = ws.d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
        // Phase 8C fused PLE post-GEMM: 1 register-cached norm+gate+conv_norm kernel + gated dilated conv
        // (eliminates 3 kernel launches and 275 MiB materialized gated buffer!).
        if (!kernels::ple_norm_gate_conv_norm(ws.d_t_tmp8192, R_tile, val_tile,
                                              engine.shared_.w->ple_norm_key, engine.shared_.w->ple_norm_query, engine.shared_.w->ple_norm_conv,
                                              ws.d_t_xn, ws.d_t_small_b, S::kHiddenSize, S::kHcCount,
                                              eps, engine.dev_.stream, err, tc))
            return fail();
        if (!kernels::ple_dilated_conv_residual_gated_window(engine.seq_.d_ple_hist, ws.d_t_xn, engine.shared_.w->ple_conv1d,
                                                             val_tile, ws.d_t_small_b, R_tile,
                                                             S::kHiddenSize, S::kHcCount, tc, engine.dev_.stream, err))
            return fail();
    }
    if (moe_subprofile) {
        pf_add(t_ple_gpu0, sub_ple_gpu_ms);
    }
    pf_add(tp0, pf_ple_ms);
    return true;
}

}  // namespace extensa::models::qwen4_moe
