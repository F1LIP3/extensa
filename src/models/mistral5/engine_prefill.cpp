#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/gemm_blackwell_mxfp4.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <numeric>
#include <thread>

namespace extensa::models::mistral5 {
namespace gpu = extensa::ops;

bool Mistral5Engine::grouped_experts(uint32_t base, uint32_t n, std::string& err) {
    auto& m = cfg_.moe;
    const uint32_t pairs = n * m.top_k;
    // The device plan compacts in ascending expert order. Give each cold
    // expert a reusable staging address, then consume that plan in waves.
    auto first = ids_.begin();
    std::sort(first, first + pairs);
    const uint32_t used = static_cast<uint32_t>(std::unique(first, first + pairs) - first);
    uint32_t cold = 0;
    // Admission needs room for every expert this layer uses at once, so that no victim is among them.
    const bool admit = lru_ && !three_tier_compact_ && active_expert_slots() >= used;
    swaps_.clear();
    slots_dirty_ = true;
    if (lru_)
        for (uint32_t j = 0; j < used; j++)
            if (slots_[base + ids_[j]])
                lru_touch(base + ids_[j]);
    for (uint32_t j = 0; j < used; j++) {
        auto id = ids_[j];
        auto slot = slots_[base + id];
        missing_[j] = !slot;
        if (!slot && admit) {
            plan_swap(base + id);
            slot = slots_[base + id];
        } else if (!slot) {
            slot = lru_ ? spare_vram_[cold++ % m.top_k] : stage_ + (cold++ % m.top_k) * layout_.slot_bytes;
        }
        table_[id] = slot;
    }
    if (cold && lru_ && !cuda_stream_wait_event(stream_, evicted_, err))
        return false;
    uint32_t swapped = 0;
    if (!cuda_copy_h2d_async(slot_table_, table_.data(), table_.size() * sizeof(uint8_t*), stream_, err) ||
        !ops::moe_build_routing_plan_m5(routes_, route_w_, slot_table_, n, m.top_k, m.num_experts, routing_, unique_,
                                        off_, count_, pair_tok_, pair_w_, num_unique_, stream_, err))
        return false;
    for (uint32_t begin = 0; begin < used;) {
        uint32_t end = begin, miss = 0;
        while (end < used) {
            auto id = base + ids_[end];
            if (missing_[end]) {
                if (miss == m.top_k)
                    break;
                cold_[miss++] = id;
            }
            end++;
        }
        // Sync stream_ before overwriting stage_: in 3-tier mode we must also sync on begin == 0 because
        // cuda_copy_h2d runs on stream 0 while stream_ is cudaStreamNonBlocking and may still be executing
        // the prior layer's grouped kernel against stage_.
        if (miss && (three_tier_compact_ || (io_base_ && begin)) && !cuda_stream_sync(stream_, err))
            return false;
        if (miss) {
            if (three_tier_compact_) {
                // Pass ALL cold_[0..miss-1] into fetch_and_admit_cold_misses so already-in-RAM siblings
                // in this wave are victim-locked (gid_last_hit_round_) and cannot be evicted while admitting
                // SSD misses on a full CompactRamArena.
                if (!tier_mgr_.fetch_and_admit_cold_misses(cold_reader_, cold_.data(), miss, miss_handles_scratch_,
                                                           err))
                    return false;
                uint8_t* expand_base = nullptr;
                const size_t need_bytes = static_cast<size_t>(miss) * layout_.slot_bytes;
                if (bulk_compact_stage_.host_base() && miss <= kBulkStage) {
                    if (!cuda_stream_sync(copy_stream_, err))
                        return false;
                    expand_base = bulk_compact_stage_.host_base();
                } else {
                    if (promo_expand_buf_.size() < need_bytes)
                        promo_expand_buf_.resize(need_bytes);
                    expand_base = promo_expand_buf_.data();
                }
                std::atomic<bool> expand_ok{true};
                cold_reader_.parallel_for(miss, [&](uint32_t j) {
                    const uint32_t h = miss_handles_scratch_[j];
                    if (h == extensa::kit::CompactRamArena::kInvalidSlot ||
                        !tier_mgr_.ram_arena().expand_to_canonical(h, expand_base + j * layout_.slot_bytes,
                                                                   layout_.slot_bytes)) {
                        expand_ok.store(false, std::memory_order_relaxed);
                    }
                });
                if (!expand_ok.load(std::memory_order_relaxed)) {
                    err = "grouped_experts(3-tier): expand_to_canonical failed";
                    return false;
                }
                if (!cuda_copy_h2d(stage_, expand_base, need_bytes, err))
                    return false;
            } else if (!(admit ? run_swaps(swapped, swapped + miss, stream_, err) : stage_slots(miss, stream_, err))) {
                return false;
            }
        }
        swapped += miss;
        if (!gpu::mxfp4_experts_batch_grouped(unique_ + begin, off_ + begin, count_ + begin, end - begin, pair_tok_,
                                              pair_w_, latent_, experts_, gpu_, n, pairs, layout_,
                                              cfg_.squared_relu_tanh_clamp_scale, stream_, err,
                                              gpu::MxFp4Path::PortableW4A16, begin == 0, nullptr, false, det_acc_))
            return false;
        begin = end;
    }
    if (det_acc_ && !gpu::mxfp4_det_acc_finalize_f32(det_acc_, gpu_, uint64_t(n) * m.expert_latent_dim, stream_, err))
        return false;
    return true;
}

// Workspace of a bulk pass over n tokens. Leaves the live pointers alone.
uint64_t Mistral5Engine::bulk_bytes(uint32_t n) {
    bulk_n_ = n;
    // Sizing run: workspace() overwrites its pointers, so point them back at the regular allocation.
    const uint64_t bytes = workspace(nullptr);
    bulk_n_ = 0;
    workspace(ws_base_);
    return bytes;
}

uint32_t Mistral5Engine::bulk_slots(uint32_t n) {
    return uint32_t((bulk_bytes(n) + layout_.slot_bytes - 1) / layout_.slot_bytes);
}

// Move the experts out of the first `count` unpinned cache slots (past any prefix pinned slots).
// The LRU order is untouched, so reclaim_slots() restores the exact previous state.
bool Mistral5Engine::lend_slots(uint32_t count, std::string& err) {
    if (!cold_index_.empty() && (!lender_.has_host_parking() || count > lender_.host_parking_capacity())) {
        err = "lend_slots: requested slots exceed cold-only host parking capacity";
        return false;
    }
    if (!cuda_stream_sync(stream_, err) || !cuda_stream_sync(moe_aux_stream_, err))
        return false;
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const uint32_t pinned = static_cast<uint32_t>(
        std::count(pinned_slot_.begin(), pinned_slot_.end(), uint8_t{1u}));
    uint8_t* unpinned_base = cache_.base() + static_cast<uint64_t>(pinned) * layout_.slot_bytes;
    const uint32_t first = lender_.has_host_parking() ? (spare_host_base_ + uint32_t(spare_vram_.size())) : 0u;
    const bool ok = lender_.lend_prefix(unpinned_base, count, layout_.slot_bytes, stride, first, host_.host_base(),
                                        slots_, cold_index_, copy_stream_, evict_stream_, err);
    slots_dirty_ = true;
    return ok;
}

bool Mistral5Engine::reclaim_slots(std::string& err) {
    if (three_tier_compact_) {
        // Fast RAM-only restore (0 SSD stall) for borrowed 3-tier slots (Vision / cancel).
        tier_mgr_.set_refill_ssd_cap_override(0u);
        return finish_3tier_bulk_refill(err);
    }
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const bool ok =
        lender_.reclaim_prefix(layout_.slot_bytes, stride, host_.host_base(), slots_, cold_index_, copy_stream_, err);
    slots_dirty_ = true;
    return ok;
}

// 3-tier bulk-prefill slot vacation (vacate_drop=true -> 0 D2H traffic!).
// Reuses any already-parked vacated prefix cleanly and expands ONLY the delta when count grows,
// eliminating the per-request RAM->VRAM->SSD drain across back-to-back prefill calls.
bool Mistral5Engine::lend_slots_3tier(uint32_t count, std::string& err) {
    if (!three_tier_compact_)
        return lend_slots(count, err);
    if (!cuda_stream_sync(stream_, err) || !cuda_stream_sync(moe_aux_stream_, err) ||
        !cuda_stream_sync(copy_stream_, err) || !cuda_stream_sync(evict_stream_, err))
        return false;
    const uint32_t already_vacated = tier_mgr_.vacated_vram_count();
    if (already_vacated >= count) {
        if (history_.empty())
            prefill_prompt_hits_.assign(slots_.size(), 0u);
        pending_post_ingest_refill_ = true;
        post_ingest_decode_tokens_ = 0u;
        return true;
    }
    const uint32_t vacated = tier_mgr_.expand_vacated_vram_prefix(count, /*vacate_drop=*/true);
    if (vacated > 0u) {
        const uint32_t start = tier_mgr_.vacated_vram_start();
        const uint8_t* base = cache_.base() + static_cast<uint64_t>(start) * layout_.slot_bytes;
        const uint8_t* end = base + static_cast<uint64_t>(vacated) * layout_.slot_bytes;
        for (size_t id = 0; id < slots_.size(); ++id) {
            if (slots_[id] >= base && slots_[id] < end)
                slots_[id] = nullptr;
        }
        slots_dirty_ = true;
    }
    if (vacated < count) {
        if (already_vacated == 0u && vacated == 0u)
            tier_mgr_.finish_post_ingest_refill();
        else if (vacated > 0u)
            pending_post_ingest_refill_ = true;
        err = "lend_slots_3tier: insufficient unpinned VRAM slots for bulk prefill workspace";
        return false;
    }
    if (already_vacated == 0u || history_.empty())
        prefill_prompt_hits_.assign(slots_.size(), 0u);
    pending_post_ingest_refill_ = true;
    post_ingest_decode_tokens_ = 0u;
    return true;
}

// Post-ingest refill of vacated 3-tier VRAM prefix slots, combining prompt hits + pre-vacate LRFU.
bool Mistral5Engine::finish_3tier_bulk_refill(std::string& err) {
    if (!three_tier_compact_)
        return true;
    const uint32_t vacated = tier_mgr_.vacated_vram_count();
    if (!pending_post_ingest_refill_ && vacated == 0u)
        return true;
    if (vacated == 0u) {
        tier_mgr_.finish_post_ingest_refill();
        pending_post_ingest_refill_ = false;
        post_ingest_decode_tokens_ = 0u;
        return true;
    }
    if (!cuda_stream_sync(stream_, err) || !cuda_stream_sync(moe_aux_stream_, err) ||
        !cuda_stream_sync(copy_stream_, err))
        return false;

    const uint32_t ssd_override = tier_mgr_.refill_ssd_cap_override();
    const uint32_t max_ssd = (ssd_override != UINT32_MAX) ? std::min<uint32_t>(vacated, ssd_override)
                                                          : std::min<uint32_t>(vacated / 3u, 64u);
    if (ssd_override == UINT32_MAX && !prefill_prompt_hits_.empty()) {
        tier_mgr_.record_prefill_hits(prefill_prompt_hits_, 0.25);
    }
    tier_mgr_.plan_post_ingest_refill(prefill_prompt_hits_, max_ssd, post_ingest_plan_);

    uint8_t* stage_base = bulk_compact_stage_.host_base();
    const uint32_t stage_cap = stage_base ? kBulkStage : 1u;
    if (!stage_base) {
        if (promo_expand_buf_.size() < layout_.slot_bytes)
            promo_expand_buf_.resize(layout_.slot_bytes);
        stage_base = promo_expand_buf_.data();
    }

    // Separate RAM-sourced refill items from SSD-sourced items so SSD items batch cleanly.
    std::vector<extensa::kit::PostIngestRefillItem> ram_items, ssd_items;
    ram_items.reserve(post_ingest_plan_.size());
    ssd_items.reserve(max_ssd);
    for (const auto& item : post_ingest_plan_) {
        if (item.from_ram)
            ram_items.push_back(item);
        else
            ssd_items.push_back(item);
    }

    // 1. Expand RAM refill items in parallel batches and H2D into their target VRAM slots.
    for (size_t off = 0; off < ram_items.size(); off += stage_cap) {
        const size_t cnt = std::min<size_t>(stage_cap, ram_items.size() - off);
        std::atomic<bool> ram_ok{true};
        cold_reader_.parallel_for(static_cast<uint32_t>(cnt), [&](uint32_t i) {
            const auto& item = ram_items[off + i];
            uint8_t* host_dst = stage_base + i * layout_.slot_bytes;
            if (!tier_mgr_.ram_arena().expand_to_canonical(item.ram_handle, host_dst, layout_.slot_bytes)) {
                ram_ok.store(false, std::memory_order_relaxed);
            }
        });
        if (!ram_ok.load(std::memory_order_relaxed)) {
            err = "finish_3tier_bulk_refill: expand_to_canonical failed";
            tier_mgr_.finish_post_ingest_refill();
            pending_post_ingest_refill_ = false;
            return false;
        }
        for (size_t i = 0; i < cnt; ++i) {
            const auto& item = ram_items[off + i];
            uint8_t* host_dst = stage_base + i * layout_.slot_bytes;
            uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(item.vram_slot) * layout_.slot_bytes;
            if (!cuda_copy_h2d_async(vram_dst, host_dst, layout_.slot_bytes, copy_stream_, err)) {
                tier_mgr_.finish_post_ingest_refill();
                pending_post_ingest_refill_ = false;
                return false;
            }
        }
        if (!cuda_stream_sync(copy_stream_, err)) {
            tier_mgr_.finish_post_ingest_refill();
            pending_post_ingest_refill_ = false;
            return false;
        }
        for (size_t i = 0; i < cnt; ++i) {
            const auto& item = ram_items[off + i];
            if (tier_mgr_.commit_post_ingest_refill(item) && item.gid < slots_.size()) {
                slots_[item.gid] = cache_.base() + static_cast<uint64_t>(item.vram_slot) * layout_.slot_bytes;
            }
        }
    }

    // 2. Fetch capped SSD refill items directly into canonical staging (0 compact encode/decode round-trip!).
    if (!ssd_items.empty()) {
        // Sort SSD refill items by (shard, offset) to maximize O_DIRECT span coalescing.
        std::sort(ssd_items.begin(), ssd_items.end(), [&](const auto& a, const auto& b) {
            const auto& la = cold_reader_.location(a.gid);
            const auto& lb = cold_reader_.location(b.gid);
            if (la.w1_nib.shard_index != lb.w1_nib.shard_index)
                return la.w1_nib.shard_index < lb.w1_nib.shard_index;
            return la.w1_nib.file_offset < lb.w1_nib.file_offset;
        });
        const size_t batch_cap = std::min<size_t>(stage_cap, cold_reader_.max_batch());
        std::vector<uint32_t> gids(batch_cap);

        for (size_t off = 0; off < ssd_items.size(); off += batch_cap) {
            const size_t cnt = std::min<size_t>(batch_cap, ssd_items.size() - off);
            for (size_t i = 0; i < cnt; ++i)
                gids[i] = ssd_items[off + i].gid;
            if (!cold_reader_.fetch_raw_canonical_batch(gids.data(), static_cast<uint32_t>(cnt), stage_base,
                                                        layout_.slot_bytes, err)) {
                tier_mgr_.finish_post_ingest_refill();
                pending_post_ingest_refill_ = false;
                return false;
            }
            for (size_t i = 0; i < cnt; ++i) {
                const auto& item = ssd_items[off + i];
                uint8_t* host_dst = stage_base + i * layout_.slot_bytes;
                uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(item.vram_slot) * layout_.slot_bytes;
                if (!cuda_copy_h2d_async(vram_dst, host_dst, layout_.slot_bytes, copy_stream_, err)) {
                    tier_mgr_.finish_post_ingest_refill();
                    pending_post_ingest_refill_ = false;
                    return false;
                }
            }
            if (!cuda_stream_sync(copy_stream_, err)) {
                tier_mgr_.finish_post_ingest_refill();
                pending_post_ingest_refill_ = false;
                return false;
            }
            for (size_t i = 0; i < cnt; ++i) {
                const auto& item = ssd_items[off + i];
                if (tier_mgr_.commit_post_ingest_refill(item) && item.gid < slots_.size()) {
                    slots_[item.gid] = cache_.base() + static_cast<uint64_t>(item.vram_slot) * layout_.slot_bytes;
                }
            }
        }
    }

    tier_mgr_.finish_post_ingest_refill();
    slots_dirty_ = true;
    pending_post_ingest_refill_ = false;
    post_ingest_decode_tokens_ = 0u;
    return true;
}

// Background continuous layer-ahead multi-thread O_DIRECT SSD streamer for 3-tier bulk prefill.
// Reads ONLY an immutable per-layer SSD snapshot into `bulk_ssd_ring_` (zero CUDA calls off main
// thread, zero `tier_mgr_`/`ram_arena_` mutation off main thread), with RAII abort+join teardown.
struct Mistral5Engine::PrefillSsdStreamer {
    struct BatchJob {
        uint32_t moe_layer{0u};
        uint32_t count{0u};
        std::array<uint32_t, kBulkStage> gids{};
    };

    Mistral5Engine* engine{nullptr};
    const extensa::kit::SafetensorsColdReader* reader{nullptr};
    uint8_t* ring_base{nullptr};
    uint32_t ring_slots{0u};
    uint64_t slot_bytes{0ull};
    std::vector<BatchJob> jobs;
    std::vector<std::pair<size_t, size_t>> layer_range;

    std::mutex mu;
    std::condition_variable cv_prod;
    std::condition_variable cv_cons;
    std::vector<int64_t> slot_job;  // -1 = free for producer; >= 0 = ready job id
    std::atomic<bool> abort{false};
    bool prod_failed{false};
    std::string prod_err;
    std::thread worker;

    PrefillSsdStreamer(Mistral5Engine* eng, uint32_t n) : engine(eng) {
        if (!eng || !eng->three_tier_compact_ || n < 2048u || eng->bulk_ssd_ring_slots_ < 2u ||
            !eng->bulk_ssd_ring_.host_base() || eng->cfg_.num_moe_layers == 0u) {
            return;
        }
        reader = &eng->cold_reader_;
        ring_base = eng->bulk_ssd_ring_.host_base();
        ring_slots = eng->bulk_ssd_ring_slots_;
        slot_bytes = eng->layout_.slot_bytes;
        const uint32_t num_layers = eng->cfg_.num_moe_layers;
        const uint32_t E = eng->cfg_.moe.num_experts;
        layer_range.assign(num_layers, {0u, 0u});
        std::vector<uint32_t> layer_gids;
        layer_gids.reserve(E);
        for (uint32_t ml = 0u; ml < num_layers; ++ml) {
            layer_gids.clear();
            const uint32_t base = eng->cfg_.expert_slot_id(ml, 0u);
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t gid = base + e;
                if (!eng->slots_[gid] && eng->tier_mgr_.tier_of(gid) == extensa::kit::ExpertTier::Ssd) {
                    layer_gids.push_back(gid);
                }
            }
            std::sort(layer_gids.begin(), layer_gids.end(), [&](uint32_t a, uint32_t b) {
                const auto& la = reader->location(a);
                const auto& lb = reader->location(b);
                if (la.w1_nib.shard_index != lb.w1_nib.shard_index)
                    return la.w1_nib.shard_index < lb.w1_nib.shard_index;
                return la.w1_nib.file_offset < lb.w1_nib.file_offset;
            });
            const size_t begin = jobs.size();
            for (size_t off = 0u; off < layer_gids.size(); off += kBulkStage) {
                BatchJob job{};
                job.moe_layer = ml;
                job.count = static_cast<uint32_t>(std::min<size_t>(kBulkStage, layer_gids.size() - off));
                for (uint32_t c = 0u; c < job.count; ++c)
                    job.gids[c] = layer_gids[off + c];
                jobs.push_back(job);
            }
            layer_range[ml] = {begin, jobs.size()};
        }
        if (jobs.empty())
            return;
        slot_job.assign(ring_slots, -1);
        worker = std::thread([this]() { run_producer(); });
        eng->bulk_ssd_streamer_ = this;
    }

    ~PrefillSsdStreamer() { stop(); }

    PrefillSsdStreamer(const PrefillSsdStreamer&) = delete;
    PrefillSsdStreamer& operator=(const PrefillSsdStreamer&) = delete;

    void stop() {
        if (engine && engine->bulk_ssd_streamer_ == this)
            engine->bulk_ssd_streamer_ = nullptr;
        abort.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
        }
        cv_prod.notify_all();
        cv_cons.notify_all();
        if (worker.joinable())
            worker.join();
    }

    bool active() const noexcept { return !jobs.empty() && worker.joinable(); }

    void run_producer() {
        std::array<uint8_t*, kBulkStage> dst_ptrs{};
        for (size_t jid = 0u; jid < jobs.size(); ++jid) {
            const uint32_t r = static_cast<uint32_t>(jid % ring_slots);
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_prod.wait(lk, [&]() { return abort.load(std::memory_order_acquire) || slot_job[r] == -1; });
                if (abort.load(std::memory_order_acquire))
                    return;
            }
            const BatchJob& job = jobs[jid];
            uint8_t* slot_base = ring_base + static_cast<uint64_t>(r) * kBulkStage * slot_bytes;
            for (uint32_t c = 0u; c < job.count; ++c)
                dst_ptrs[c] = slot_base + static_cast<uint64_t>(c) * slot_bytes;
            std::string lerr;
            const bool ok = reader->fetch_raw_canonical_parallel(
                job.gids.data(), job.count, dst_ptrs.data(), static_cast<size_t>(slot_bytes), 0u, lerr, &abort);
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok) {
                    if (!abort.load(std::memory_order_acquire)) {
                        prod_failed = true;
                        prod_err = lerr.empty() ? "PrefillSsdStreamer: parallel SSD fetch failed" : std::move(lerr);
                    }
                    cv_cons.notify_all();
                    return;
                }
                slot_job[r] = static_cast<int64_t>(jid);
            }
            cv_cons.notify_all();
        }
    }

    bool acquire_job(size_t jid, uint32_t& out_slot, uint8_t*& out_buf, std::string& err) {
        const uint32_t r = static_cast<uint32_t>(jid % ring_slots);
        std::unique_lock<std::mutex> lk(mu);
        cv_cons.wait(lk, [&]() {
            return slot_job[r] == static_cast<int64_t>(jid) || prod_failed || abort.load(std::memory_order_acquire);
        });
        if (slot_job[r] != static_cast<int64_t>(jid)) {
            err = prod_failed ? prod_err : "PrefillSsdStreamer aborted";
            return false;
        }
        out_slot = r;
        out_buf = ring_base + static_cast<uint64_t>(r) * kBulkStage * slot_bytes;
        return true;
    }

    void release_slot(uint32_t r) {
        {
            std::lock_guard<std::mutex> lk(mu);
            slot_job[r] = -1;
        }
        cv_prod.notify_one();
    }
};

// Run one layer's experts for a whole pass on the auxiliary stream. In 3-tier mode, waves are
// ordered cleanly into 3 buckets (VRAM -> RAM -> SSD) so VRAM/RAM GPU waves overlap with the
// background multi-thread O_DIRECT SSD streamer (`PrefillSsdStreamer`). Any single super-hot
// expert with `uses[id] > kBulkPairs` splits cleanly across consecutive sub-waves so `experts_`
// scratch is never overrun even at n = 32K..64K.
bool Mistral5Engine::bulk_experts(uint32_t moe_layer, uint32_t base, uint32_t n, std::string& err, bool routes_copied) {
    const auto& m = cfg_.moe;
    const uint32_t pairs = n * m.top_k, limit = std::min(bulk_n_ * m.top_k, kBulkPairs);
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const uint64_t entries_cap = bulk_entries_cap(bulk_max_);
    auto* ids = reinterpret_cast<int32_t*>(bulk_host_.host_base());
    auto* weights = reinterpret_cast<float*>(ids + uint64_t(bulk_max_) * m.top_k);
    auto* tok = reinterpret_cast<uint32_t*>(weights + uint64_t(bulk_max_) * m.top_k);
    auto* pair_w = reinterpret_cast<float*>(tok + uint64_t(bulk_max_) * m.top_k);
    auto* slot = reinterpret_cast<const uint8_t**>(pair_w + uint64_t(bulk_max_) * m.top_k);
    auto* off = reinterpret_cast<uint32_t*>(slot + entries_cap);
    auto* count = off + entries_cap;
    if (routes_copied) {
        // Routes were queued on copy_stream_ before b.down; wait only for copy_stream_ so PCIe DMA overlaps b.down.
        if (!cuda_stream_sync(copy_stream_, err))
            return false;
    } else if (!cuda_copy_d2h_async(ids, routes_, 4ull * pairs, stream_, err) ||
               !cuda_copy_d2h_async(weights, route_w_, 4ull * pairs, stream_, err) || !cuda_stream_sync(stream_, err))
        return false;

    std::vector<uint32_t> uses(m.num_experts), next(m.num_experts);
    for (uint32_t j = 0; j < pairs; ++j) {
        if (uint32_t(ids[j]) >= m.num_experts) {
            err = "invalid router index";
            return false;
        }
        ++uses[ids[j]];
    }
    if (three_tier_compact_) {
        for (uint32_t id = 0; id < m.num_experts; ++id) {
            if (uses[id] && (base + id) < prefill_prompt_hits_.size())
                prefill_prompt_hits_[base + id] += uses[id];
        }
    }

    enum class WaveKind : uint8_t { Vram = 0, Ram = 1, SsdStream = 2, SsdSync = 3, TwoTierCold = 4 };
    struct Wave {
        WaveKind kind{WaveKind::Vram};
        uint32_t entry{0u}, entries{0u}, pair{0u}, pairs{0u};
        uint32_t cold{0u}, colds{0u};
        uint32_t stage_buf{0u};
        size_t ssd_job_id{SIZE_MAX};
        bool start_transfer{false};
        bool end_transfer{false};
    };
    std::vector<Wave> waves;
    std::vector<uint32_t> cold;
    uint32_t entry = 0u, pair = 0u;
    uint32_t plan_stage_seq = bulk_wave_;

    // Emit one expert (splitting cleanly across consecutive waves if uses[id] > limit).
    auto append_expert_chunks = [&](uint32_t id, const uint8_t* src, WaveKind kind, uint32_t stage_buf,
                                    bool& batch_open) {
        next[id] = pair;
        uint32_t rem = uses[id];
        while (rem > 0u) {
            const uint32_t take = std::min(rem, limit);
            if (!batch_open || waves.back().pairs + take > limit) {
                waves.push_back(Wave{kind, entry, 0u, pair, 0u, 0u, 0u, stage_buf, SIZE_MAX, false, false});
                batch_open = true;
            }
            auto& w = waves.back();
            slot[entry] = src;
            off[entry] = w.pairs;
            count[entry] = take;
            ++entry;
            ++w.entries;
            w.pairs += take;
            pair += take;
            rem -= take;
        }
    };

    if (three_tier_compact_) {
        // Bucket 0: VRAM-resident experts (0 host work, 0 H2D).
        bool vram_open = false;
        for (uint32_t id = 0u; id < m.num_experts; ++id) {
            if (!uses[id] || !slots_[base + id])
                continue;
            stats_.expert_cache_hits += uses[id];
            append_expert_chunks(id, slots_[base + id], WaveKind::Vram, 0u, vram_open);
        }

        // Bucket 1: Compact-RAM experts packed into full <= kBulkStage transfer batches.
        std::vector<uint32_t> ram_ids;
        ram_ids.reserve(m.num_experts);
        for (uint32_t id = 0u; id < m.num_experts; ++id) {
            if (!uses[id] || slots_[base + id])
                continue;
            if (tier_mgr_.tier_of(base + id) == extensa::kit::ExpertTier::Ram)
                ram_ids.push_back(id);
        }
        for (size_t off_r = 0u; off_r < ram_ids.size(); off_r += kBulkStage) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(kBulkStage, ram_ids.size() - off_r));
            const uint32_t buf = (++plan_stage_seq) & 1u;
            const uint32_t cold_start = static_cast<uint32_t>(cold.size());
            const size_t first_wave = waves.size();
            bool batch_open = false;
            for (uint32_t c = 0u; c < cnt; ++c) {
                const uint32_t id = ram_ids[off_r + c];
                cold.push_back(base + id);
                stats_.expert_cache_misses += uses[id];
                const uint8_t* src = bulk_stage_ + (buf * kBulkStage + c) * layout_.slot_bytes;
                append_expert_chunks(id, src, WaveKind::Ram, buf, batch_open);
            }
            waves[first_wave].cold = cold_start;
            waves[first_wave].colds = cnt;
            waves[first_wave].start_transfer = true;
            waves.back().end_transfer = true;
        }

        // Bucket 2: SSD-tier experts (continuous layer-ahead stream when active, else sorted parallel O_DIRECT).
        if (bulk_ssd_streamer_ && moe_layer < bulk_ssd_streamer_->layer_range.size()) {
            const auto [jbegin, jend] = bulk_ssd_streamer_->layer_range[moe_layer];
            for (size_t jid = jbegin; jid < jend; ++jid) {
                const auto& job = bulk_ssd_streamer_->jobs[jid];
                uint32_t active_in_job = 0u;
                for (uint32_t c = 0u; c < job.count; ++c) {
                    const uint32_t id = job.gids[c] - base;
                    if (id < m.num_experts && uses[id])
                        ++active_in_job;
                }
                if (active_in_job == 0u) {
                    // Drain unused pre-fetched ring slot cleanly with 0 H2D / 0 kernel launches.
                    waves.push_back(Wave{WaveKind::SsdStream, entry, 0u, pair, 0u, 0u, 0u, 0u, jid, true, true});
                    continue;
                }
                const uint32_t buf = (++plan_stage_seq) & 1u;
                const size_t first_wave = waves.size();
                bool batch_open = false;
                for (uint32_t c = 0u; c < job.count; ++c) {
                    const uint32_t id = job.gids[c] - base;
                    if (id >= m.num_experts || !uses[id])
                        continue;
                    stats_.expert_cache_misses += uses[id];
                    const uint8_t* src = bulk_stage_ + (buf * kBulkStage + c) * layout_.slot_bytes;
                    append_expert_chunks(id, src, WaveKind::SsdStream, buf, batch_open);
                }
                waves[first_wave].colds = job.count;
                waves[first_wave].ssd_job_id = jid;
                waves[first_wave].start_transfer = true;
                waves.back().end_transfer = true;
            }
        } else {
            std::vector<uint32_t> ssd_ids;
            ssd_ids.reserve(m.num_experts);
            for (uint32_t id = 0u; id < m.num_experts; ++id) {
                if (!uses[id] || slots_[base + id])
                    continue;
                if (tier_mgr_.tier_of(base + id) != extensa::kit::ExpertTier::Ram)
                    ssd_ids.push_back(id);
            }
            std::sort(ssd_ids.begin(), ssd_ids.end(), [&](uint32_t a, uint32_t b) {
                const auto& la = cold_reader_.location(base + a);
                const auto& lb = cold_reader_.location(base + b);
                if (la.w1_nib.shard_index != lb.w1_nib.shard_index)
                    return la.w1_nib.shard_index < lb.w1_nib.shard_index;
                return la.w1_nib.file_offset < lb.w1_nib.file_offset;
            });
            for (size_t off_s = 0u; off_s < ssd_ids.size(); off_s += kBulkStage) {
                const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(kBulkStage, ssd_ids.size() - off_s));
                const uint32_t buf = (++plan_stage_seq) & 1u;
                const uint32_t cold_start = static_cast<uint32_t>(cold.size());
                const size_t first_wave = waves.size();
                bool batch_open = false;
                for (uint32_t c = 0u; c < cnt; ++c) {
                    const uint32_t id = ssd_ids[off_s + c];
                    cold.push_back(base + id);
                    stats_.expert_cache_misses += uses[id];
                    const uint8_t* src = bulk_stage_ + (buf * kBulkStage + c) * layout_.slot_bytes;
                    append_expert_chunks(id, src, WaveKind::SsdSync, buf, batch_open);
                }
                waves[first_wave].cold = cold_start;
                waves[first_wave].colds = cnt;
                waves[first_wave].start_transfer = true;
                waves.back().end_transfer = true;
            }
        }
    } else {
        // 2-tier DMA / all-VRAM mode: VRAM first, then pinned host RAM cold experts.
        bool vram_open = false;
        for (uint32_t id = 0u; id < m.num_experts; ++id) {
            if (!uses[id] || !slots_[base + id])
                continue;
            stats_.expert_cache_hits += uses[id];
            append_expert_chunks(id, slots_[base + id], WaveKind::Vram, 0u, vram_open);
        }
        std::vector<uint32_t> cold_ids;
        cold_ids.reserve(m.num_experts);
        for (uint32_t id = 0u; id < m.num_experts; ++id) {
            if (uses[id] && !slots_[base + id])
                cold_ids.push_back(id);
        }
        for (size_t off_c = 0u; off_c < cold_ids.size(); off_c += kBulkStage) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(kBulkStage, cold_ids.size() - off_c));
            const uint32_t buf = (++plan_stage_seq) & 1u;
            const uint32_t cold_start = static_cast<uint32_t>(cold.size());
            const size_t first_wave = waves.size();
            bool batch_open = false;
            for (uint32_t c = 0u; c < cnt; ++c) {
                const uint32_t id = cold_ids[off_c + c];
                cold.push_back(base + id);
                stats_.expert_cache_misses += uses[id];
                const uint8_t* src = bulk_stage_ + (buf * kBulkStage + c) * layout_.slot_bytes;
                append_expert_chunks(id, src, WaveKind::TwoTierCold, buf, batch_open);
            }
            waves[first_wave].cold = cold_start;
            waves[first_wave].colds = cnt;
            waves[first_wave].start_transfer = true;
            waves.back().end_transfer = true;
        }
    }

    EXTENSA_ASSERT(entry <= entries_cap);
    for (uint32_t j = 0; j < pairs; ++j) {
        const uint32_t dst = next[ids[j]]++;
        tok[dst] = j / m.top_k;
        pair_w[dst] = weights[j];
    }
    auto s = moe_aux_stream_;
    if (!cuda_copy_h2d_async(pair_tok_, tok, 4ull * pairs, s, err) ||
        !cuda_copy_h2d_async(pair_w_, pair_w, 4ull * pairs, s, err) ||
        !cuda_copy_h2d_async(unique_, slot, 8ull * entry, s, err) ||
        !cuda_copy_h2d_async(off_, off, 4ull * entry, s, err) ||
        !cuda_copy_h2d_async(count_, count, 4ull * entry, s, err))
        return false;
    if (routes_copied && !cuda_stream_wait_event(s, down_done_, err))
        return false;

    const uint32_t l_dim = m.expert_latent_dim;
    const uint32_t i_dim = m.expert_hidden_dim;
    const gpu::MxFp4Path grouped_path =
        (bulk_path_ == gpu::MxFp4Path::PortableW4A16)
            ? gpu::MxFp4Path::PortableW4A16
            : ((gpu::mxfp4_prefill_moe_v2_enabled() && (l_dim % 128u == 0u) && (i_dim % 128u == 0u))
                   ? gpu::MxFp4Path::BlackwellW4A8
                   : gpu::MxFp4Path::Auto);
    const uint64_t avail_experts_bytes =
        gpu::mxfp4_grouped_scratch_bytes(bulk_n_ ? bulk_n_ : n, limit, l_dim, i_dim, grouped_path);
    const bool use_w4a4_moe =
        (n >= kBulkMinTokens) && (bulk_path_ != gpu::MxFp4Path::PortableW4A16) &&
        gpu::m5_prefill_fp4_moe_enabled() && ((l_dim & 127u) == 0u) && ((i_dim & 127u) == 0u) &&
        (gpu::mxfp4_prefill_w4a4_scratch_bytes(n, limit, m.num_experts, l_dim, i_dim) <= avail_experts_bytes);

    // Opportunistic main-thread CompactRamArena top-up (zero evictions, zero extra SSD reads):
    // runs strictly while CompactRamArena has free slot/chunk capacity, and latches off on the
    // first admission failure so a full arena incurs 0 allocations and 0 AVX2 encodes.
    std::vector<std::vector<uint8_t>> topup_comp_bufs;
    std::array<size_t, kBulkStage> topup_enc_bytes{};
    const size_t max_compact_rec =
        three_tier_compact_ ? gpu::compact_mxfp4_max_bytes(l_dim, i_dim) : 0u;
    if (!three_tier_compact_ || !tier_mgr_.ram_arena().has_free_capacity())
        bulk_ram_topup_full_ = true;
    auto maybe_topup_ram = [&](const uint32_t* gids, uint32_t cnt, const uint8_t* host_buf) {
        if (bulk_ram_topup_full_ || !three_tier_compact_ || cnt == 0u || max_compact_rec == 0u || !host_buf)
            return;
        if (!tier_mgr_.ram_arena().has_free_capacity()) {
            bulk_ram_topup_full_ = true;
            return;
        }
        std::array<uint32_t, kBulkStage> cand_idx{};
        uint32_t ncand = 0u;
        for (uint32_t c = 0u; c < cnt; ++c) {
            if (tier_mgr_.tier_of(gids[c]) == extensa::kit::ExpertTier::Ssd)
                cand_idx[ncand++] = c;
        }
        if (ncand == 0u)
            return;
        if (topup_comp_bufs.size() < ncand)
            topup_comp_bufs.resize(ncand, std::vector<uint8_t>(max_compact_rec));
        cold_reader_.parallel_for(ncand, [&](uint32_t k_idx) {
            const uint8_t* raw = host_buf + static_cast<uint64_t>(cand_idx[k_idx]) * layout_.slot_bytes;
            topup_enc_bytes[k_idx] = gpu::compact_mxfp4_encode_parts(
                raw + layout_.w1_data_off, raw + layout_.w1_scale_off,
                raw + layout_.w2_data_off, raw + layout_.w2_scale_off,
                l_dim, i_dim, topup_comp_bufs[k_idx].data(), topup_comp_bufs[k_idx].size());
        });
        for (uint32_t k_idx = 0u; k_idx < ncand; ++k_idx) {
            const size_t enc = topup_enc_bytes[k_idx];
            if (enc == 0u)
                continue;
            if (!tier_mgr_.try_admit_initial_ram(gids[cand_idx[k_idx]], topup_comp_bufs[k_idx].data(), enc)) {
                bulk_ram_topup_full_ = true;
                break;
            }
        }
    };

    // Track in-flight streamed SSD ring slots per GPU staging half [0..1] so slots return to the
    // producer the instant copy_stream_ finishes DMA (zero CUDA calls off main thread!).
    struct HeldRingSlot {
        int32_t slot{-1};
        size_t job_id{SIZE_MAX};
        uint8_t* host_buf{nullptr};
    };
    HeldRingSlot held_ring[2]{};
    auto release_held_ring = [&](uint32_t buf, bool sync_event, std::string& rerr) -> bool {
        if (held_ring[buf].slot < 0)
            return true;
        if (sync_event && !cuda_event_sync(bulk_ready_[buf], rerr))
            return false;
        if (bulk_ssd_streamer_ && held_ring[buf].job_id < bulk_ssd_streamer_->jobs.size()) {
            const auto& prev_job = bulk_ssd_streamer_->jobs[held_ring[buf].job_id];
            maybe_topup_ram(prev_job.gids.data(), prev_job.count, held_ring[buf].host_buf);
            bulk_ssd_streamer_->release_slot(static_cast<uint32_t>(held_ring[buf].slot));
        }
        held_ring[buf] = {};
        return true;
    };
    struct RingReleaseGuard {
        Mistral5Engine* self;
        HeldRingSlot (&held)[2];
        ~RingReleaseGuard() {
            if (!self->bulk_ssd_streamer_)
                return;
            std::string ignored;
            for (uint32_t b_i = 0u; b_i < 2u; ++b_i) {
                if (held[b_i].slot >= 0) {
                    (void)cuda_event_sync(self->bulk_ready_[b_i], ignored);
                    self->bulk_ssd_streamer_->release_slot(static_cast<uint32_t>(held[b_i].slot));
                    held[b_i] = {};
                }
            }
        }
    } ring_guard{this, held_ring};

    bool first_gpu_wave = true;
    for (size_t j = 0; j < waves.size(); ++j) {
        const auto& w = waves[j];
        const uint32_t buf = w.stage_buf;
        if (w.start_transfer) {
            if (w.kind == WaveKind::Ram) {
                if (!cuda_event_sync(bulk_ready_[buf], err) || !release_held_ring(buf, false, err))
                    return false;
                uint8_t* host_buf = bulk_compact_stage_.host_base() + buf * kBulkStage * layout_.slot_bytes;
                std::atomic<bool> ram_ok{true};
                cold_reader_.parallel_for(w.colds, [&](uint32_t c) {
                    const uint32_t gid = cold[w.cold + c];
                    const uint32_t handle = tier_mgr_.ram_handle_of(gid);
                    if (!tier_mgr_.ram_arena().expand_to_canonical(
                            handle, host_buf + static_cast<uint64_t>(c) * layout_.slot_bytes, layout_.slot_bytes)) {
                        ram_ok.store(false, std::memory_order_relaxed);
                    }
                });
                if (!ram_ok.load(std::memory_order_relaxed)) {
                    err = "bulk_experts(3-tier): expand_to_canonical failed";
                    return false;
                }
                if (!cuda_stream_wait_event(copy_stream_, bulk_done_[buf], err) ||
                    !cuda_copy_h2d_async(bulk_stage_ + buf * kBulkStage * layout_.slot_bytes, host_buf,
                                         uint64_t(w.colds) * layout_.slot_bytes, copy_stream_, err) ||
                    !cuda_event_record(bulk_ready_[buf], copy_stream_, err) ||
                    !cuda_stream_wait_event(s, bulk_ready_[buf], err))
                    return false;
            } else if (w.kind == WaveKind::SsdStream) {
                // Always release the target ring slot (and `buf`'s previous held slot) BEFORE waiting
                // on `acquire_job` so `ring_slots == 2` can never deadlock and `ring_slots == 4` gets
                // maximum producer lookahead.
                const int32_t target_rslot =
                    static_cast<int32_t>(w.ssd_job_id % bulk_ssd_streamer_->ring_slots);
                for (uint32_t b_i = 0u; b_i < 2u; ++b_i) {
                    if (held_ring[b_i].slot == target_rslot) {
                        if (!release_held_ring(b_i, true, err))
                            return false;
                    }
                }
                if (w.entries > 0u) {
                    if (!cuda_event_sync(bulk_ready_[buf], err) || !release_held_ring(buf, false, err))
                        return false;
                }
                uint32_t rslot = 0u;
                uint8_t* ring_buf = nullptr;
                if (!bulk_ssd_streamer_->acquire_job(w.ssd_job_id, rslot, ring_buf, err))
                    return false;
                if (w.entries == 0u) {
                    const auto& job = bulk_ssd_streamer_->jobs[w.ssd_job_id];
                    maybe_topup_ram(job.gids.data(), job.count, ring_buf);
                    bulk_ssd_streamer_->release_slot(rslot);
                    continue;
                }
                if (!cuda_stream_wait_event(copy_stream_, bulk_done_[buf], err) ||
                    !cuda_copy_h2d_async(bulk_stage_ + buf * kBulkStage * layout_.slot_bytes, ring_buf,
                                         uint64_t(w.colds) * layout_.slot_bytes, copy_stream_, err) ||
                    !cuda_event_record(bulk_ready_[buf], copy_stream_, err) ||
                    !cuda_stream_wait_event(s, bulk_ready_[buf], err)) {
                    std::string ignored;
                    (void)cuda_stream_sync(copy_stream_, ignored);
                    bulk_ssd_streamer_->release_slot(rslot);
                    return false;
                }
                held_ring[buf] = {static_cast<int32_t>(rslot), w.ssd_job_id, ring_buf};
            } else if (w.kind == WaveKind::SsdSync) {
                if (!cuda_event_sync(bulk_ready_[buf], err) || !release_held_ring(buf, false, err))
                    return false;
                uint8_t* host_buf = bulk_compact_stage_.host_base() + buf * kBulkStage * layout_.slot_bytes;
                std::array<uint8_t*, kBulkStage> dst_ptrs{};
                for (uint32_t c = 0u; c < w.colds; ++c)
                    dst_ptrs[c] = host_buf + static_cast<uint64_t>(c) * layout_.slot_bytes;
                if (!cold_reader_.fetch_raw_canonical_parallel(&cold[w.cold], w.colds, dst_ptrs.data(),
                                                               layout_.slot_bytes, 0u, err))
                    return false;
                if (!cuda_stream_wait_event(copy_stream_, bulk_done_[buf], err) ||
                    !cuda_copy_h2d_async(bulk_stage_ + buf * kBulkStage * layout_.slot_bytes, host_buf,
                                         uint64_t(w.colds) * layout_.slot_bytes, copy_stream_, err) ||
                    !cuda_event_record(bulk_ready_[buf], copy_stream_, err) ||
                    !cuda_stream_wait_event(s, bulk_ready_[buf], err))
                    return false;
                maybe_topup_ram(&cold[w.cold], w.colds, host_buf);
            } else if (w.kind == WaveKind::TwoTierCold) {
                if (!cuda_stream_wait_event(copy_stream_, bulk_done_[buf], err))
                    return false;
                for (uint32_t c = 0; c < w.colds; ++c) {
                    const uint32_t id = cold[w.cold + c];
                    if (!cuda_copy_h2d_async(bulk_stage_ + (buf * kBulkStage + c) * layout_.slot_bytes,
                                             host_.host_base() + (cold_index_.empty() ? id : cold_index_[id]) * stride,
                                             layout_.slot_bytes, copy_stream_, err))
                        return false;
                }
                if (!cuda_event_record(bulk_ready_[buf], copy_stream_, err) ||
                    !cuda_stream_wait_event(s, bulk_ready_[buf], err))
                    return false;
            }
        }
        if (w.entries > 0u) {
            const bool wave_ok =
                use_w4a4_moe
                    ? gpu::mxfp4_experts_batch_grouped_w4a4(unique_ + w.entry, off_ + w.entry, count_ + w.entry,
                                                            w.entries, pair_tok_ + w.pair, pair_w_ + w.pair, latent_,
                                                            experts_, gpu_, n, w.pairs, layout_,
                                                            cfg_.squared_relu_tanh_clamp_scale, s, err, first_gpu_wave,
                                                            nullptr, !first_gpu_wave, det_acc_)
                    : gpu::mxfp4_experts_batch_grouped(unique_ + w.entry, off_ + w.entry, count_ + w.entry, w.entries,
                                                       pair_tok_ + w.pair, pair_w_ + w.pair, latent_, experts_, gpu_, n,
                                                       w.pairs, layout_, cfg_.squared_relu_tanh_clamp_scale, s, err,
                                                       bulk_path_, first_gpu_wave, nullptr, !first_gpu_wave, det_acc_);
            if (!wave_ok)
                return false;
            first_gpu_wave = false;
        }
        if (w.end_transfer && !cuda_event_record(bulk_done_[buf], s, err))
            return false;
    }
    // Release held SSD ring slots immediately once copy_stream_ finishes H2D (~<=4 ms, overlapped
    // with the final GPU MoE wave) so the producer gets all ring slots for layer L+1 during GDP/DSA!
    for (uint32_t b_i = 0u; b_i < 2u; ++b_i) {
        if (!release_held_ring(b_i, true, err))
            return false;
    }
    if (det_acc_ && !gpu::mxfp4_det_acc_finalize_f32(det_acc_, gpu_, uint64_t(n) * m.expert_latent_dim, s, err))
        return false;
    bulk_wave_ = plan_stage_seq;
    return cuda_event_record(done_, s, err);
}

// Dequantize one dense weight matrix ONCE per layer into ws_w_ (either FP8-E4M3 for cublasLt FP8-TC or BF16).
bool Mistral5Engine::prepare_bulk_matrix(const Matrix& w, bool is_qat, uint64_t& cur, uint64_t cap,
                                         PreparedMatrix& out, std::string& err) {
    out = {};
    out.rows = w.rows;
    out.cols = w.cols;
    out.rht128 = w.rht128;
    if (blas_.is_sm61()) {
        out.fallback = &w;
        return true;
    }
    // Native sm_120a scale_vec::4X NVFP4 prefill (+ TMA) consumes 0 bytes of ws_w_ and reads
    // row-major Nvfp4Matrix weights directly (strictly prefill-only; tail count < 64 uses ws_w_-free GEMV).
    if (w.nvfp4.data && !w.nvfp4.colmajor && !verifying_ && ((w.cols & 127u) == 0u) && ((w.rows & 15u) == 0u) &&
        gpu::m5_prefill_fp4_dense_enabled()) {
        const auto fp4_mode = gpu::m5_prefill_fp4_mode();
        if (fp4_mode != gpu::M5PrefillFp4Mode::Auto || prefill_fp8_dense_ != PrefillFp8DenseMode::Off) {
            out.fallback = &w;
            return true;
        }
    }
    auto* base = reinterpret_cast<uint8_t*>(ws_w_);
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const bool use_fp8 =
        allow_bulk_fp8(is_qat) && blas_.fp8_tc_supported() && ((w.rows & 15u) == 0u) && ((w.cols & 15u) == 0u);
    if (use_fp8) {
        const bool reuse_row_scales = (w.q6.blocks != nullptr || w.q6_256.blocks != nullptr);
        const uint64_t w_bytes = align256(uint64_t(w.rows) * w.cols);
        const uint64_t sc_bytes = reuse_row_scales ? 0ull : align256(uint64_t(w.rows) * sizeof(float));
        if (cur + w_bytes + sc_bytes <= cap) {
            uint8_t* dst_fp8 = base + cur;
            cur += w_bytes;
            if (w.q6.blocks) {
                if (!blas_.dequant_q6_to_fp8(w.q6, dst_fp8, stream_, err))
                    return false;
                out.fp8 = true;
                out.fp8_w = dst_fp8;
                out.fp8_w_scales = w.q6.row_scales;
                out.fp8_alpha = gpu::BlasContext::kQ6Fp8Alpha;
                return true;
            }
            if (w.q6_256.blocks) {
                if (!blas_.dequant_q6_256_to_fp8(w.q6_256, dst_fp8, stream_, err))
                    return false;
                out.fp8 = true;
                out.fp8_w = dst_fp8;
                out.fp8_w_scales = w.q6_256.row_scales;
                out.fp8_alpha = gpu::BlasContext::kQ6Fp8Alpha;
                return true;
            }
            auto* dst_sc = reinterpret_cast<float*>(base + cur);
            cur += sc_bytes;
            if (w.nvfp4.data) {
                if (!blas_.dequant_nvfp4_to_fp8(w.nvfp4, dst_fp8, dst_sc, stream_, err))
                    return false;
            } else if (w.mx.data) {
                if (!blas_.dequant_mxfp8_to_fp8(w.mx, dst_fp8, dst_sc, stream_, err))
                    return false;
            } else if (!blas_.quantize_bf16_to_fp8_rowwise(w.bf, dst_fp8, dst_sc, w.rows, w.cols, stream_, err)) {
                return false;
            }
            out.fp8 = true;
            out.fp8_w = dst_fp8;
            out.fp8_w_scales = dst_sc;
            out.fp8_alpha = 1.0f;
            return true;
        }
    }
    if (w.bf) {
        out.bf = w.bf;
        return true;
    }
    const uint64_t bf_bytes = align256(2ull * w.rows * w.cols);
    if (cur + bf_bytes <= cap) {
        auto* dst_bf = reinterpret_cast<uint16_t*>(base + cur);
        cur += bf_bytes;
        if (w.mx.data) {
            if (!blas_.dequant_mxfp8_to_bf16(w.mx, dst_bf, stream_, err))
                return false;
        } else if (w.q6.blocks) {
            if (!blas_.dequant_q6_to_bf16(w.q6, dst_bf, stream_, err))
                return false;
        } else if (w.q6_256.blocks) {
            if (!blas_.dequant_q6_256_to_bf16(w.q6_256, dst_bf, stream_, err))
                return false;
        } else if (w.nvfp4.data) {
            if (!blas_.dequant_nvfp4_to_bf16(w.nvfp4, dst_bf, stream_, err))
                return false;
        } else {
            err = "prepare_bulk_matrix: unsupported matrix format";
            return false;
        }
        out.bf = dst_bf;
        return true;
    }
    out.fallback = &w;
    return true;
}

bool Mistral5Engine::run_prepared(const PreparedMatrix& pm, const float* x_f32, float* y_f32, uint32_t count,
                                  std::string& err, const uint8_t* x_fp8, const float* x_sc,
                                  const uint16_t* x_bf16) {
    if (count == 0u)
        return true;
    // Native sm_120a scale_vec::4X NVFP4 dense prefill (+ fused RHT-128 & TMA): strictly prefill-only
    // (count >= 64, !verifying_, caller not holding shared x_fp8/x_bf16 inside ws_x_).
    if (pm.fallback && pm.fallback->nvfp4.data && !pm.fallback->nvfp4.colmajor && count >= 64u && !verifying_ &&
        !blas_.is_sm61() && x_fp8 == nullptr && x_bf16 == nullptr && ((pm.cols & 127u) == 0u) &&
        ((pm.rows & 15u) == 0u) && gpu::m5_prefill_fp4_dense_enabled() &&
        gpu::nvfp4_prefill_act_scratch_bytes(count, pm.cols) <= 2ull * ws_x_elements_) {
        const auto fp4_mode = gpu::m5_prefill_fp4_mode();
        if (fp4_mode != gpu::M5PrefillFp4Mode::Auto || prefill_fp8_dense_ != PrefillFp8DenseMode::Off) {
            const bool apply_rht = pm.rht128 && (x_f32 != x_rht_);
            return gpu::nvfp4_prefill_dense_gemm(pm.fallback->nvfp4, x_f32, apply_rht,
                                                 reinterpret_cast<uint8_t*>(ws_x_), ws_x_sc_, y_f32, count, stream_,
                                                 err);
        }
    }
    // Rotate activations via RHT-128 when the weight is RHT-128 packed and caller did not already
    // supply pre-rotated activations (x_f32 == x_rht_, or pre-quantized x_fp8/x_bf16 for hoisted mats).
    const bool need_rht = pm.rht128 && x_f32 != x_rht_ &&
                          (pm.fallback != nullptr || (x_fp8 == nullptr && x_bf16 == nullptr));
    if (need_rht) {
        if (!x_rht_ || pm.cols > std::max<uint32_t>(cfg_.dim, g_.z_dim())) {
            err = "run_prepared: missing or undersized RHT-128 activation scratch";
            return false;
        }
        if (!gpu::rht128_rotate_f32(x_f32, x_rht_, count, pm.cols, stream_, err))
            return false;
        x_f32 = x_rht_;
    }
    if (pm.fallback) {
        const Matrix& w = *pm.fallback;
        if (blas_.is_sm61()) {
            // On sm_61, prepare_bulk_matrix() never hoists weights into ws_w_, and BlasContext
            // uses its own sm_61 SGEMM staging buffer rather than ws_w_.
            return linear(w, x_f32, y_f32, count, err, nullptr, nullptr, pm.rht128 ? x_f32 : nullptr);
        }
        // Never invoke linear() -> blas_.gemm_*_batch(..., ws_w_, ...) on non-sm_61 GPUs: sibling
        // PreparedMatrix entries in the same layer own live hoisted weights/scales in ws_w_ starting
        // at offset 0. Every fallback path below touches 0 bytes of ws_w_ (and 0 bytes of ws_x_ when
        // the caller holds shared x_fp8/x_bf16 inside ws_x_).
        if (w.nvfp4.data) {
            return gpu::gemv_nvfp4_batch_exact(w.nvfp4, x_f32, y_f32, count, stream_, err);
        }
        if (w.bf) {
            if (x_bf16 != nullptr)
                return blas_.gemm_bf16_raw(w.bf, x_bf16, y_f32, count, w.rows, w.cols, stream_, err);
            if (x_fp8 == nullptr)
                return blas_.gemm_bf16_batch(w.bf, x_f32, y_f32, count, w.rows, w.cols, ws_x_, stream_, err);
            return gpu::gemv_bf16_batch_exact(w.bf, x_f32, y_f32, count, w.rows, w.cols, stream_, err);
        }
        if (w.mx.data) {
            return gpu::gemv_mxfp8_batch(w.mx, x_f32, y_f32, count, stream_, err);
        }
        if (w.q6_256.blocks) {
            return gpu::gemv_q6_256_batch_exact(w.q6_256, x_f32, y_f32, count, stream_, err);
        }
        if (w.q6.blocks) {
            // Chunk to <= 32 rows so optional DP4A scratch stays bounded even if ws_w_ overflowed on a large tile.
            constexpr uint32_t kQ6FallbackChunk = 32u;
            for (uint32_t off = 0u; off < count; off += kQ6FallbackChunk) {
                const uint32_t chunk = std::min(kQ6FallbackChunk, count - off);
                if (!gpu::gemv_q6_batch_exact(w.q6, x_f32 + static_cast<size_t>(off) * w.cols,
                                              y_f32 + static_cast<size_t>(off) * w.rows, chunk, stream_, err))
                    return false;
            }
            return true;
        }
        err = "run_prepared: unsupported fallback matrix format";
        return false;
    }
    if (pm.fp8) {
        if (!x_fp8) {
            auto* dst_fp8 = reinterpret_cast<uint8_t*>(ws_x_);
            if (!blas_.quantize_f32_to_fp8_rowwise(x_f32, dst_fp8, ws_x_sc_, count, pm.cols, stream_, err))
                return false;
            x_fp8 = dst_fp8;
            x_sc = ws_x_sc_;
        }
        return blas_.gemm_fp8_raw(pm.fp8_w, pm.fp8_w_scales, x_fp8, x_sc, y_f32, count, pm.rows, pm.cols,
                                  pm.fp8_alpha, stream_, err);
    }
    if (!x_bf16) {
        if (!blas_.convert_f32_to_bf16(x_f32, ws_x_, count * pm.cols, stream_, err))
            return false;
        x_bf16 = ws_x_;
    }
    return blas_.gemm_bf16_raw(pm.bf, x_bf16, y_f32, count, pm.rows, pm.cols, stream_, err);
}

// One GDP layer over n rows. Hoists qkv_gate and wo dequantization once per layer.
bool Mistral5Engine::bulk_gdp(const Block& b, uint32_t n, std::string& err) {
    using namespace kernels;
    const uint32_t d = cfg_.dim;
    const size_t blk_idx = static_cast<size_t>(&b - blocks_.data());
    const int8_t tap_slot =
        (dflash2_active_ && dflash2_ && bulk_dflash_taps_ &&
         dflash2_->config().tap_mode == extensa::kit::DFlash2TapMode::Readout &&
         blk_idx < dflash2_block_tap_slot_.size())
            ? dflash2_block_tap_slot_[blk_idx]
            : -1;
    const uint32_t tap_tail_rows = bulk_dflash_tap_rows_;
    const uint32_t tap_tail_start = (tap_slot >= 0 && n > tap_tail_rows) ? (n - tap_tail_rows) : 0u;

    const uint32_t stride = b.qkv_gate.rows, ab = b.decay_beta.rows, channels = g_.qkv_channels(), z = g_.z_dim();
    auto s = stream_;
    uint64_t cur = 0;
    const uint64_t cap = 2ull * ws_elements_;
    PreparedMatrix pm_qkv, pm_wo;
    // GDP qkv_gate and wo are BF16-native in the checkpoint (is_qat = false).
    if (!prepare_bulk_matrix(b.qkv_gate, false, cur, cap, pm_qkv, err) ||
        !prepare_bulk_matrix(b.wo, false, cur, cap, pm_wo, err))
        return false;
    auto prepare = [&](uint32_t t, uint32_t count, uint32_t set) {
        auto& r = gdp_rows_[set];
        if (!wide_res_read_rmsnorm(h_ + 3ull * d * t, b.mix.read, b.mix.norm, nullptr, x_, d, count, cfg_.norm_eps, s,
                                   err))
            return false;
        if (tap_slot >= 0 && t + count > tap_tail_start) {
            const uint32_t ov_begin = std::max(t, tap_tail_start);
            const uint32_t ov_cnt = (t + count) - ov_begin;
            float* dst = bulk_dflash_taps_ +
                         (static_cast<size_t>(tap_slot) * tap_tail_rows + (ov_begin - tap_tail_start)) * d;
            if (!cuda_copy_d2d_async(dst, x_ + static_cast<size_t>(ov_begin - t) * d,
                                     static_cast<uint64_t>(ov_cnt) * d * sizeof(float), s, err))
                return false;
        }
        if (pm_qkv.rht128) {
            // b.decay_beta MUST see unrotated x_; pm_qkv rotates x_ -> x_rht_ inside run_prepared().
            if (!linear(b.decay_beta, x_, ab_, count, err) || !run_prepared(pm_qkv, x_, r.qkv, count, err))
                return false;
        } else if (pm_qkv.fp8 && 3ull * count * d <= 2ull * ws_x_elements_) {
            auto* x_fp8 = reinterpret_cast<uint8_t*>(ws_x_);
            const uint64_t fp8_off = (uint64_t(count) * d + 255ull) & ~255ull;
            auto* x_bf16 = reinterpret_cast<uint16_t*>(x_fp8 + fp8_off);
            if (!blas_.quantize_f32_to_fp8_and_bf16(x_, x_fp8, ws_x_sc_, x_bf16, count, d, s, err) ||
                !run_prepared(pm_qkv, x_, r.qkv, count, err, x_fp8, ws_x_sc_) ||
                !blas_.gemm_bf16_raw(b.decay_beta.bf, x_bf16, ab_, count, ab, d, s, err))
                return false;
        } else if (!pm_qkv.fp8 && !pm_qkv.fallback) {
            if (!blas_.convert_f32_to_bf16(x_, ws_x_, count * d, s, err) ||
                !run_prepared(pm_qkv, x_, r.qkv, count, err, nullptr, nullptr, ws_x_) ||
                !blas_.gemm_bf16_raw(b.decay_beta.bf, ws_x_, ab_, count, ab, d, s, err))
                return false;
        } else if (!run_prepared(pm_qkv, x_, r.qkv, count, err) || !linear(b.decay_beta, x_, ab_, count, err)) {
            return false;
        }
        return gdp_conv_silu_prefill(b.ring, r.qkv, b.conv, r.conv, g_, count, stride, channels, true, s, err) &&
               gdp_wy_prefill_prep(r.conv, ab_, ab_ + g_.h_v, b.alog, b.dt, r.wy, g_, count, channels, ab, ab, s,
                                   err) &&
               cuda_event_record(scan_ready_[set], s, err) &&
               cuda_stream_wait_event(scan_stream_, scan_ready_[set], err) &&
               gdp_wy_prefill_scan(b.state, r.conv, r.wy, r.out, g_, count, channels, z, true, scan_stream_, err) &&
               cuda_event_record(scan_done_[set], scan_stream_, err);
    };
    auto finish = [&](uint32_t t, uint32_t count, uint32_t set) {
        auto& r = gdp_rows_[set];
        return cuda_stream_wait_event(s, scan_done_[set], err) &&
               gdp_mamba2_gated_rmsnorm(r.out, r.qkv + channels, b.onorm, r.out, g_, count, z, stride, z, s, err) &&
               run_prepared(pm_wo, r.out, delta_, count, err) &&
               wide_res_write(h_ + 3ull * d * t, delta_, nullptr, false, b.mix.write, b.mix.retention, d, count,
                              cfg_.wide_residual.retention_max_forget, s, err);
    };
    const uint32_t bulk_rows = bulk_dense_rows();
    for (uint32_t t = 0; t < n; t += bulk_rows) {
        const uint32_t set = (t / bulk_rows) & 1;
        if (!prepare(t, std::min(bulk_rows, n - t), set) || (t && !finish(t - bulk_rows, bulk_rows, set ^ 1)))
            return false;
    }
    const uint32_t last = (n - 1) / bulk_rows * bulk_rows;
    return finish(last, n - last, (last / bulk_rows) & 1);
}

// One DSA layer over n rows. Hoists all 6 projection weights once per layer and shares x_ quantization.
bool Mistral5Engine::bulk_dsa(const Block& b, uint32_t n, std::string& err) {
    using namespace kernels;
    const auto& dsa = cfg_.dsa;
    const uint32_t d = cfg_.dim;
    const size_t blk_idx = static_cast<size_t>(&b - blocks_.data());
    const uint32_t dsa_idx = cfg_.blocks[blk_idx].dsa_index;
    const auto kv_view = block_kv_view(b, dsa_idx);
    const auto idx_view = block_idx_view(b, dsa_idx);

    const int8_t tap_slot =
        (dflash2_active_ && dflash2_ && bulk_dflash_taps_ &&
         dflash2_->config().tap_mode == extensa::kit::DFlash2TapMode::Readout &&
         blk_idx < dflash2_block_tap_slot_.size())
            ? dflash2_block_tap_slot_[blk_idx]
            : -1;
    const uint32_t tap_tail_rows = bulk_dflash_tap_rows_;
    const uint32_t tap_tail_start = (tap_slot >= 0 && n > tap_tail_rows) ? (n - tap_tail_rows) : 0u;

    const uint32_t topk = dsa.topk, heads = dsa.indexer_heads, srows = score_rows();
    auto s = stream_;
    uint64_t cur = 0;
    const uint64_t cap = 2ull * ws_elements_;
    PreparedMatrix pm_wq, pm_wk, pm_wv, pm_wo, pm_iq, pm_ik;
    // wq/wk/wv/wo/iq are QAT-MXFP8 in the checkpoint; ik (indexer.wk) is BF16-native.
    if (!prepare_bulk_matrix(b.wq, true, cur, cap, pm_wq, err) ||
        !prepare_bulk_matrix(b.wk, true, cur, cap, pm_wk, err) ||
        !prepare_bulk_matrix(b.wv, true, cur, cap, pm_wv, err) ||
        !prepare_bulk_matrix(b.wo, true, cur, cap, pm_wo, err) ||
        !prepare_bulk_matrix(b.iq, true, cur, cap, pm_iq, err) ||
        !prepare_bulk_matrix(b.ik, false, cur, cap, pm_ik, err))
        return false;
    const bool qkv_rht = pm_wq.rht128 && pm_wk.rht128 && pm_wv.rht128;
    const bool fp4_dense_ok =
        !verifying_ && !blas_.is_sm61() && gpu::m5_prefill_fp4_dense_enabled() &&
        (gpu::m5_prefill_fp4_mode() != gpu::M5PrefillFp4Mode::Auto ||
         prefill_fp8_dense_ != PrefillFp8DenseMode::Off);
    auto is_native_nvfp4 = [&](const PreparedMatrix& pm, uint32_t cnt) {
        return fp4_dense_ok && cnt >= 64u && pm.fallback && pm.fallback->nvfp4.data && !pm.fallback->nvfp4.colmajor &&
               ((pm.cols & 127u) == 0u) && ((pm.rows & 15u) == 0u) &&
               gpu::nvfp4_prefill_act_scratch_bytes(cnt, pm.cols) <= 2ull * ws_x_elements_;
    };

    const uint32_t bulk_rows = bulk_dense_rows();
    const uint64_t base_pos0 = static_cast<uint64_t>(current_pos());
    const uint64_t max_seq_layer = base_pos0 + n;
    const uint64_t split_scale_off = (max_seq_layer * sizeof(DsaFp8KvCodes) + 255ull) & ~255ull;
    const uint64_t gather_bytes = split_scale_off + max_seq_layer * sizeof(DsaFp8KvScales);
    const bool kv_spilled_to_nvme = (kv_pager_active_ && kv_pager_.has_nvme_spilled_pages());
    const bool use_vram_fp8_gather =
        dsa.fp8_kv_cache && !blas_.is_sm61() && kv_view.has_host_pages && !kv_spilled_to_nvme &&
        kv_ws_ != nullptr && split_scale_off > 0ull && (gather_bytes <= kv_ws_bytes_);
    DsaKvView gather_kv_view{};
    if (use_vram_fp8_gather) {
        gather_kv_view.contiguous = reinterpret_cast<uint8_t*>(kv_ws_);
        gather_kv_view.format = DsaKvFormat::Fp8_528_Split;
        gather_kv_view.split_scale_offset_bytes = split_scale_off;
        gather_kv_view.has_host_pages = false;
        const uint64_t src_cap_rows =
            kv_pager_active_
                ? static_cast<uint64_t>(kv_pager_.allocated_pages()) * Mistral5KvPager::kPageTokens
                : static_cast<uint64_t>(max_ctx());
        if (base_pos0 > 0ull &&
            !dsa_kv_gather_fp8_to_split_range(kv_view, gather_kv_view, 0ull, base_pos0,
                                              max_seq_layer, src_cap_rows, s, err))
            return false;
    }

    for (uint32_t t = 0; t < n; t += bulk_rows) {
        const uint32_t count = std::min(bulk_rows, n - t);
        const uint32_t pos = current_pos() + t;
        uint16_t* h = h_ + 3ull * d * t;
        if (!wide_res_read_rmsnorm(h, b.mix.read, b.mix.norm, nullptr, x_, d, count, cfg_.norm_eps, s, err))
            return false;
        // Capture tlwu Readout tap (already-normalized DSA mixer input x_, 0 extra RMSNorms!).
        if (tap_slot >= 0 && t + count > tap_tail_start) {
            const uint32_t ov_begin = std::max(t, tap_tail_start);
            const uint32_t ov_cnt = (t + count) - ov_begin;
            float* dst = bulk_dflash_taps_ +
                         (static_cast<size_t>(tap_slot) * tap_tail_rows + (ov_begin - tap_tail_start)) * d;
            if (!cuda_copy_d2d_async(dst, x_ + static_cast<size_t>(ov_begin - t) * d,
                                     static_cast<uint64_t>(ov_cnt) * d * sizeof(float), s, err))
                return false;
        }

        const bool qkv_same_rht = (pm_wq.rht128 == pm_wk.rht128) && (pm_wk.rht128 == pm_wv.rht128);
        if (qkv_same_rht && is_native_nvfp4(pm_wk, count) && is_native_nvfp4(pm_wv, count) &&
            is_native_nvfp4(pm_wq, count)) {
            // Single-read fused RHT-128 (when qkv_rht) + NVFP4 quantize shared across wk/wv/wq!
            auto* x_fp4 = reinterpret_cast<uint8_t*>(ws_x_);
            const uint64_t x_data_bytes = (static_cast<uint64_t>(count) * (d >> 1) + 255ull) & ~255ull;
            uint8_t* x_gsc = x_fp4 + x_data_bytes;
            if (!gpu::nvfp4_quantize_act_f32_prefill(x_, x_fp4, x_gsc, ws_x_sc_, count, static_cast<uint32_t>(d),
                                                     qkv_rht, s, err) ||
                !gpu::nvfp4_prefill_dense_gemm_prequant(pm_wk.fallback->nvfp4, x_fp4, x_gsc, ws_x_sc_, k_, count, s,
                                                        err) ||
                !gpu::nvfp4_prefill_dense_gemm_prequant(pm_wv.fallback->nvfp4, x_fp4, x_gsc, ws_x_sc_, v_, count, s,
                                                        err) ||
                !dsa_kv_append(k_, v_, false, kv_view, pos, count, s, err) ||
                (use_vram_fp8_gather && !dsa_kv_append(k_, v_, false, gather_kv_view, pos, count, s, err)) ||
                !gpu::nvfp4_prefill_dense_gemm_prequant(pm_wq.fallback->nvfp4, x_fp4, x_gsc, ws_x_sc_, q_, count, s,
                                                        err) ||
                !run_prepared(pm_ik, x_, ik_, count, err) ||
                !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, idx_view, pos, count, dsa.indexer_eps, s, err))
                return false;
        } else if (qkv_rht) {
            // Rotate x_ ONCE into x_rht_ and share its quantized representation across wk/wv/wq;
            // keep unrotated x_ for pm_ik, dsa_layernorm, and dsa_indexer_weights_proj_f32!
            if (!x_rht_ || !gpu::rht128_rotate_f32(x_, x_rht_, count, static_cast<uint32_t>(d), s, err))
                return false;
            const uint8_t* xr_fp8 = nullptr;
            const float* xr_sc = nullptr;
            const uint16_t* xr_bf16 = nullptr;
            const bool need_fp8 = pm_wq.fp8 || pm_wk.fp8 || pm_wv.fp8;
            const bool need_bf16 = (!pm_wq.fp8 && !pm_wq.fallback) || (!pm_wk.fp8 && !pm_wk.fallback) ||
                                   (!pm_wv.fp8 && !pm_wv.fallback);
            if (need_fp8 && need_bf16 && 3ull * count * d <= 2ull * ws_x_elements_) {
                auto* fp8_buf = reinterpret_cast<uint8_t*>(ws_x_);
                const uint64_t fp8_off = (uint64_t(count) * d + 255ull) & ~255ull;
                auto* bf16_buf = reinterpret_cast<uint16_t*>(fp8_buf + fp8_off);
                if (!blas_.quantize_f32_to_fp8_and_bf16(x_rht_, fp8_buf, ws_x_sc_, bf16_buf, count, d, s, err))
                    return false;
                xr_fp8 = fp8_buf;
                xr_sc = ws_x_sc_;
                xr_bf16 = bf16_buf;
            } else if (need_fp8 && !need_bf16) {
                auto* fp8_buf = reinterpret_cast<uint8_t*>(ws_x_);
                if (!blas_.quantize_f32_to_fp8_rowwise(x_rht_, fp8_buf, ws_x_sc_, count, d, s, err))
                    return false;
                xr_fp8 = fp8_buf;
                xr_sc = ws_x_sc_;
            } else if (!need_fp8 && need_bf16) {
                if (!blas_.convert_f32_to_bf16(x_rht_, ws_x_, count * d, s, err))
                    return false;
                xr_bf16 = ws_x_;
            }
            if (!run_prepared(pm_wk, x_rht_, k_, count, err, xr_fp8, xr_sc, xr_bf16) ||
                !run_prepared(pm_wv, x_rht_, v_, count, err, xr_fp8, xr_sc, xr_bf16) ||
                !dsa_kv_append(k_, v_, false, kv_view, pos, count, s, err) ||
                (use_vram_fp8_gather && !dsa_kv_append(k_, v_, false, gather_kv_view, pos, count, s, err)) ||
                !run_prepared(pm_wq, x_rht_, q_, count, err, xr_fp8, xr_sc, xr_bf16) ||
                !run_prepared(pm_ik, x_, ik_, count, err) ||
                !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, idx_view, pos, count, dsa.indexer_eps, s, err))
                return false;
        } else {
            const uint8_t* x_fp8 = nullptr;
            const float* x_sc = nullptr;
            const uint16_t* x_bf16 = nullptr;
            const bool any_rht = pm_wq.rht128 || pm_wk.rht128 || pm_wv.rht128 || pm_ik.rht128;
            const bool need_fp8 = !any_rht && (pm_wq.fp8 || pm_wk.fp8 || pm_wv.fp8 || pm_ik.fp8);
            const bool need_bf16 =
                !any_rht && ((!pm_wq.fp8 && !pm_wq.fallback) || (!pm_wk.fp8 && !pm_wk.fallback) ||
                             (!pm_wv.fp8 && !pm_wv.fallback) || (!pm_ik.fp8 && !pm_ik.fallback));
            if (need_fp8 && need_bf16 && 3ull * count * d <= 2ull * ws_x_elements_) {
                auto* fp8_buf = reinterpret_cast<uint8_t*>(ws_x_);
                const uint64_t fp8_off = (uint64_t(count) * d + 255ull) & ~255ull;
                auto* bf16_buf = reinterpret_cast<uint16_t*>(fp8_buf + fp8_off);
                if (!blas_.quantize_f32_to_fp8_and_bf16(x_, fp8_buf, ws_x_sc_, bf16_buf, count, d, s, err))
                    return false;
                x_fp8 = fp8_buf;
                x_sc = ws_x_sc_;
                x_bf16 = bf16_buf;
            } else if (need_fp8 && !need_bf16) {
                auto* fp8_buf = reinterpret_cast<uint8_t*>(ws_x_);
                if (!blas_.quantize_f32_to_fp8_rowwise(x_, fp8_buf, ws_x_sc_, count, d, s, err))
                    return false;
                x_fp8 = fp8_buf;
                x_sc = ws_x_sc_;
            } else if (!need_fp8 && need_bf16) {
                if (!blas_.convert_f32_to_bf16(x_, ws_x_, count * d, s, err))
                    return false;
                x_bf16 = ws_x_;
            }
            if (!run_prepared(pm_wk, x_, k_, count, err, x_fp8, x_sc, x_bf16) ||
                !run_prepared(pm_wv, x_, v_, count, err, x_fp8, x_sc, x_bf16) ||
                !dsa_kv_append(k_, v_, false, kv_view, pos, count, s, err) ||
                (use_vram_fp8_gather && !dsa_kv_append(k_, v_, false, gather_kv_view, pos, count, s, err)) ||
                !run_prepared(pm_ik, x_, ik_, count, err, x_fp8, x_sc, x_bf16) ||
                !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, idx_view, pos, count, dsa.indexer_eps, s, err) ||
                !run_prepared(pm_wq, x_, q_, count, err, x_fp8, x_sc, x_bf16))
                return false;
        }

        const int32_t* selection = nullptr;
        if (pos + count > topk) {
            if (!dsa_layernorm(x_, false, b.qgamma, b.qbias, nullptr, norm_, d, count, dsa.indexer_eps, s, err) ||
                !run_prepared(pm_iq, norm_, iq_, count, err) ||
                !dsa_indexer_weights_proj_f32(x_, false, b.idx_weights, raw_, d, heads, count, s, err) ||
                !dsa_indexer_prep_q(iq_, false, raw_, fp8_, scaled_, heads, count, s, err))
                return false;
            for (uint32_t r0 = 0; r0 < count; r0 += srows) {
                const uint32_t rows = std::min(srows, count - r0);
                if (!dsa_indexer_score_fp8(fp8_ + size_t(r0) * heads * 128, scaled_ + size_t(r0) * heads, idx_view,
                                           scores_, max_ctx(), pos + r0, rows, heads, topk, s, err) ||
                    !dsa_indexer_topk_select(scores_, max_ctx(), selected_ + size_t(r0) * topk, pos + r0, rows, topk,
                                             s, err))
                    return false;
            }
            selection = selected_;
        }
        if (kv_spilled_to_nvme) {
            const bool all_sparse = (selection != nullptr && pos >= topk);
            if (!kv_pager_.stage_nvme_pages(dsa_idx, all_sparse ? selection : nullptr,
                                            all_sparse ? (count * topk) : 0u, pos + count - 1u, s, err))
                return false;
        }
        const DsaKvView mqa_kv_view = use_vram_fp8_gather ? gather_kv_view : kv_view;
        DsaBf16KvRow* bf16_ws =
            (!use_vram_fp8_gather && dsa.fp8_kv_cache && (pos + count) <= 65536u && !kv_spilled_to_nvme) ? kv_ws_
                                                                                                         : nullptr;
        if (!dsa_mqa_prefill(q_, false, mqa_kv_view, selection, out_, false, pos, count, dsa.n_heads, topk,
                             kDsaDefaultSoftmaxScale, bf16_ws, s, err) ||
            !run_prepared(pm_wo, out_, delta_, count, err) ||
            !wide_res_write(h, delta_, nullptr, false, b.mix.write, b.mix.retention, d, count,
                            cfg_.wide_residual.retention_max_forget, s, err))
            return false;
    }
    return true;
}

bool Mistral5Engine::bulk_block(size_t j, uint32_t n, std::string& err) {
    const auto& b = blocks_[j];
    const auto& desc = cfg_.blocks[j];
    const auto& m = cfg_.moe;
    const uint32_t d = cfg_.dim;
    const bool moe = desc.ffn == FfnKind::Moe;
    const uint32_t bulk_rows = bulk_dense_rows();
    auto rows = [&](auto&& body) {
        for (uint32_t t = 0; t < n; t += bulk_rows)
            if (!body(t, std::min(bulk_rows, n - t), h_ + 3ull * d * t))
                return false;
        return true;
    };
    auto read = [&](const Connection& c, const uint16_t* h, uint32_t count) {
        return kernels::wide_res_read_rmsnorm(h, c.read, c.norm, nullptr, x_, d, count, cfg_.norm_eps, stream_, err);
    };
    auto write = [&](const Connection& c, uint16_t* h, const float* delta, uint32_t count,
                     const float* add = nullptr) {
        return kernels::wide_res_write(h, delta, add, false, c.write, c.retention, d, count,
                                       cfg_.wide_residual.retention_max_forget, stream_, err);
    };
    if (moe) {
        const auto space =
            m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
        // L3a + L5: Run cuBLAS router across all chunks first, then kick off routes D2H on copy_stream_
        // BEFORE hoisted b.down so cold-expert PCIe DMA overlaps with down-projection compute.
        if (!rows([&](uint32_t t, uint32_t count, uint16_t* h) {
                return kernels::wide_res_read_rmsnorm(h, b.shortcut, b.pre_norm, nullptr, route_x_, d, count,
                                                      cfg_.norm_eps, stream_, err) &&
                       blas_.gemm_bf16_batch(b.gate, route_x_, router_, count, m.num_experts, d, ws_x_, stream_, err) &&
                       ops::router_topk_m5(router_, b.bias, routes_ + uint64_t(t) * m.top_k,
                                           route_w_ + uint64_t(t) * m.top_k, count, m.num_experts, m.top_k, space,
                                           m.routed_scale, stream_, err);
            }))
            return false;
        const uint32_t pairs = n * m.top_k;
        auto* ids = reinterpret_cast<int32_t*>(bulk_host_.host_base());
        auto* weights = reinterpret_cast<float*>(ids + uint64_t(bulk_max_) * m.top_k);
        if (!cuda_event_record(ready_, stream_, err) || !cuda_stream_wait_event(copy_stream_, ready_, err) ||
            !cuda_copy_d2h_async(ids, routes_, 4ull * pairs, copy_stream_, err) ||
            !cuda_copy_d2h_async(weights, route_w_, 4ull * pairs, copy_stream_, err))
            return false;
        uint64_t cur = 0;
        PreparedMatrix pm_down;
        if (!prepare_bulk_matrix(b.down, false, cur, 2ull * ws_elements_, pm_down, err))
            return false;
        // Last chunk's normalized input is still live in route_x_ from the router pass.
        const uint32_t last_t = ((n - 1) / bulk_rows) * bulk_rows;
        if (!run_prepared(pm_down, route_x_, latent_ + uint64_t(last_t) * m.expert_latent_dim, n - last_t, err))
            return false;
        for (uint32_t t = 0; t < last_t; t += bulk_rows) {
            if (!kernels::wide_res_read_rmsnorm(h_ + 3ull * d * t, b.shortcut, b.pre_norm, nullptr, route_x_, d,
                                                bulk_rows, cfg_.norm_eps, stream_, err) ||
                !run_prepared(pm_down, route_x_, latent_ + uint64_t(t) * m.expert_latent_dim, bulk_rows, err))
                return false;
        }
        if (!cuda_event_record(down_done_, stream_, err) ||
            !bulk_experts(desc.moe_index, cfg_.expert_slot_id(desc.moe_index, 0), n, err, true))
            return false;
    }
    if (b.state ? !bulk_gdp(b, n, err) : !bulk_dsa(b, n, err))
        return false;
    if (desc.ffn != FfnKind::None) {
        uint64_t cur = 0;
        const uint64_t cap = 2ull * ws_elements_;
        PreparedMatrix pm_w1, pm_w2, pm_up;
        const auto* up = b.up.bf ? b.up.bf : b.up_exact;
        // Dense and shared FFN w1/w2 are QAT-MXFP8; up is BF16-native (or Q6_256 in S2/S3).
        if (!prepare_bulk_matrix(b.w1, true, cur, cap, pm_w1, err) ||
            !prepare_bulk_matrix(b.w2, true, cur, cap, pm_w2, err) ||
            (moe && !up && !prepare_bulk_matrix(b.up, false, cur, cap, pm_up, err)))
            return false;
        if (moe && !cuda_stream_wait_event(stream_, done_, err))
            return false;
        if (!rows([&](uint32_t t, uint32_t count, uint16_t* h) {
                if (!read(b.ffn, h, count) || !run_prepared(pm_w1, x_, hidden_, count, err) ||
                    !ops::clamped_relu2_f32(hidden_, hidden_, size_t(count) * b.w1.rows,
                                            cfg_.squared_relu_tanh_clamp_scale, stream_, err) ||
                    !run_prepared(pm_w2, hidden_, delta_, count, err))
                    return false;
                if (!moe)
                    return write(b.ffn, h, delta_, count);
                return ops::moe_latent_sum_rmsnorm_m5(gpu_ + uint64_t(t) * m.expert_latent_dim, nullptr, nullptr,
                                                      b.latent_norm, normalized_, count, m.expert_latent_dim,
                                                      cfg_.norm_eps, stream_, err) &&
                       (up ? blas_.gemm_bf16_batch(up, normalized_, x_, count, d, m.expert_latent_dim, ws_x_, stream_,
                                                   err)
                           : run_prepared(pm_up, normalized_, x_, count, err)) &&
                       write(b.ffn, h, x_, count, delta_);
            }))
            return false;
    }

    // Optional BlockReadout DFlash2 tap (TensorFold compatibility).
    if (dflash2_active_ && dflash2_ && bulk_dflash_taps_ &&
        dflash2_->config().tap_mode == extensa::kit::DFlash2TapMode::BlockReadout &&
        j < dflash2_block_tap_slot_.size() && dflash2_block_tap_slot_[j] >= 0) {
        const uint32_t tap_slot = static_cast<uint32_t>(dflash2_block_tap_slot_[j]);
        const uint32_t tap_tail_rows = bulk_dflash_tap_rows_;
        const uint32_t tap_tail_start = (n > tap_tail_rows) ? (n - tap_tail_rows) : 0u;
        for (uint32_t t = tap_tail_start; t < n; t += bulk_rows) {
            const uint32_t count = std::min(bulk_rows, n - t);
            float* dst = bulk_dflash_taps_ + (static_cast<size_t>(tap_slot) * tap_tail_rows + (t - tap_tail_start)) * d;
            if (!kernels::wide_res_read_rmsnorm(h_ + 3ull * d * t, readout_, final_norm_, nullptr, dst, d, count,
                                                cfg_.norm_eps, stream_, err))
                return false;
        }
    }
    return true;
}

bool Mistral5Engine::dump_last_hidden_rows(std::span<const int32_t> tokens, const float* hidden_dev,
                                           uint32_t seq_pos_base, std::string& err) {
    const size_t count = tokens.size();
    if (count == 0)
        return true;
    const uint32_t d = cfg_.dim;
    const uint32_t k = std::min<uint32_t>(kMtpHiddenTopK, cfg_.vocab_size);
    if (!hidden_writer_.is_open() &&
        !hidden_writer_.open(dump_last_hidden_path_, d, k, cfg_.vocab_size,
                             kMtpHiddenFlagTopK | kMtpHiddenFlagPostNorm, err))
        return false;
    const bool use_q6_topk = head_.q6.blocks != nullptr && head_.q6.bf16_ref == nullptr && (d & 1023u) == 0u;
    if (use_q6_topk) {
        constexpr uint32_t kMaxTile = 8u;
        const uint64_t sb = align_up(gpu::gemv_q6_lmhead_topk_scratch_bytes(d, kMaxTile, k), 256);
        const uint64_t need = sb + align_up(uint64_t(kMaxTile) * k * sizeof(int32_t), 256) +
                              align_up(uint64_t(kMaxTile) * k * sizeof(float), 256);
        if (!hidden_dump_scratch_.base() || hidden_dump_scratch_.capacity() < need) {
            hidden_dump_scratch_.release();
            if (!hidden_dump_scratch_.init(need, err))
                return false;
        }
        hidden_dump_scratch_.reset();
        void* topk_ws = hidden_dump_scratch_.alloc(sb);
        auto* ids_dev = static_cast<int32_t*>(hidden_dump_scratch_.alloc(uint64_t(kMaxTile) * k * sizeof(int32_t)));
        auto* vals_dev = static_cast<float*>(hidden_dump_scratch_.alloc(uint64_t(kMaxTile) * k * sizeof(float)));
        std::vector<float> h_f32(size_t(kMaxTile) * d);
        std::vector<uint16_t> h_bf16(size_t(kMaxTile) * d);
        std::vector<int32_t> topk_ids(size_t(kMaxTile) * k);
        std::vector<float> topk_vals(size_t(kMaxTile) * k);
        for (size_t off = 0; off < count; off += kMaxTile) {
            const uint32_t b = static_cast<uint32_t>(std::min<size_t>(kMaxTile, count - off));
            if (!gpu::gemv_q6_lmhead_topk_batch(head_.q6, hidden_dev + off * d, b, k, topk_ws, ids_dev, vals_dev,
                                                stream_, err) ||
                !cuda_copy_d2h_async(h_f32.data(), hidden_dev + off * d, uint64_t(b) * d * sizeof(float), stream_,
                                     err) ||
                !cuda_copy_d2h_async(topk_ids.data(), ids_dev, uint64_t(b) * k * sizeof(int32_t), stream_, err) ||
                !cuda_copy_d2h_async(topk_vals.data(), vals_dev, uint64_t(b) * k * sizeof(float), stream_, err) ||
                !cuda_stream_sync(stream_, err))
                return false;
            for (size_t i = 0; i < size_t(b) * d; ++i)
                h_bf16[i] = f32_to_bf16_rne(h_f32[i]);
            if (!hidden_writer_.write_rows(tokens.subspan(off, b), seq_pos_base + static_cast<uint32_t>(off),
                                           std::span<const uint16_t>(h_bf16.data(), size_t(b) * d),
                                           std::span<const int32_t>(topk_ids.data(), size_t(b) * k),
                                           std::span<const float>(topk_vals.data(), size_t(b) * k), err))
                return false;
        }
    } else {
        const uint64_t need = uint64_t(cfg_.vocab_size) * sizeof(float);
        if (!hidden_dump_scratch_.base() || hidden_dump_scratch_.capacity() < need) {
            hidden_dump_scratch_.release();
            if (!hidden_dump_scratch_.init(need, err))
                return false;
        }
        hidden_dump_scratch_.reset();
        auto* row_logits_dev = static_cast<float*>(hidden_dump_scratch_.alloc(need));
        std::vector<float> h_f32(d), row_logits(cfg_.vocab_size);
        std::vector<uint16_t> h_bf16(d);
        std::vector<int32_t> order(cfg_.vocab_size), topk_ids(k);
        std::vector<float> topk_vals(k);
        for (size_t off = 0; off < count; ++off) {
            if (!linear(head_, hidden_dev + off * d, row_logits_dev, 1, err) ||
                !cuda_copy_d2h_async(h_f32.data(), hidden_dev + off * d, uint64_t(d) * sizeof(float), stream_, err) ||
                !cuda_copy_d2h_async(row_logits.data(), row_logits_dev, need, stream_, err) ||
                !cuda_stream_sync(stream_, err))
                return false;
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
                return row_logits[a] == row_logits[b] ? a < b : row_logits[a] > row_logits[b];
            });
            for (uint32_t j = 0; j < k; ++j) {
                topk_ids[j] = order[j];
                topk_vals[j] = row_logits[order[j]];
            }
            for (uint32_t i = 0; i < d; ++i)
                h_bf16[i] = f32_to_bf16_rne(h_f32[i]);
            if (!hidden_writer_.write_rows(tokens.subspan(off, 1), seq_pos_base + static_cast<uint32_t>(off), h_bf16,
                                           topk_ids, topk_vals, err))
                return false;
        }
    }
    return hidden_writer_.flush_header(err);
}

bool Mistral5Engine::run_bulk(std::span<const int32_t> tokens, std::string& err, CancelCheck cancel, bool* cancelled,
                              const BulkEmbedOverride* embed_override) {
    if (!ensure_operable_state(err))
        return false;
    const uint32_t n = static_cast<uint32_t>(tokens.size());
    const uint32_t d = cfg_.dim;
    for (auto token : tokens)
        if (uint32_t(token) >= cfg_.vocab_size) {
            err = "token outside vocabulary";
            return false;
        }
    MutationGuard mut_guard(engine_state_);
    logits_valid_ = false;
    // Demand-allocate KV pages BEFORE lending/vacating expert slots (carve_vram_tail requires vacated == 0).
    if (!ensure_kv_pages_for(static_cast<uint32_t>(history_.size()) + n, err))
        return false;
    if (dflash2_active_ && dflash2_ && !dflash2_->flush_pending_commit(stream_, err))
        return false;
    if (!cuda_stream_sync(stream_, err) || !cuda_stream_sync(moe_aux_stream_, err))
        return false;
    const uint32_t need_slots = bulk_slots(n);
    if (three_tier_compact_) {
        if (!lend_slots_3tier(need_slots, err))
            return false;
    } else if (!lend_slots(need_slots, err)) {
        return false;
    }
    bulk_n_ = n;
    workspace(three_tier_compact_
                  ? (cache_.base() + static_cast<uint64_t>(tier_mgr_.vacated_vram_start()) * layout_.slot_bytes)
                  : lender_.lent_base());
    bool blas_ws_bound = false;
    const size_t before = history_.size();
    const uint32_t bulk_rows = bulk_dense_rows();
    bulk_ram_topup_full_ = !three_tier_compact_ || !tier_mgr_.ram_arena().has_free_capacity();
    PrefillSsdStreamer ssd_streamer(this, n);
    auto pass = [&] {
        if (blas_ws_ && !blas_.set_workspace(blas_ws_, kBulkBlasWsBytes, err))
            return false;
        blas_ws_bound = blas_ws_ != nullptr;
        std::vector<uint16_t> input(std::min<uint64_t>(n, bulk_rows) * d);
        std::vector<uint32_t> embed_tile_ids;
        if (hot_embed_active_)
            embed_tile_ids.reserve(std::min<uint64_t>(n, bulk_rows));
        for (uint32_t t = 0; t < n; t += bulk_rows) {
            const uint32_t rows = std::min(bulk_rows, n - t);
            if (hot_embed_active_) {
                embed_tile_ids.clear();
                for (uint32_t j = 0; j < rows; ++j) {
                    if (embed_override && embed_override->get_row &&
                        embed_override->get_row(embed_override->ctx, t + j) != nullptr)
                        continue;
                    embed_tile_ids.push_back(static_cast<uint32_t>(tokens[t + j]));
                }
                if (!embed_tile_ids.empty() &&
                    !hot_embed_.prefetch_rows(embed_tile_ids.data(), static_cast<uint32_t>(embed_tile_ids.size()), err))
                    return false;
            }
            for (uint32_t j = 0; j < rows; ++j) {
                if (embed_override && embed_override->get_row) {
                    if (const uint16_t* ov = embed_override->get_row(embed_override->ctx, t + j)) {
                        std::memcpy(input.data() + size_t(j) * d, ov, size_t(d) * sizeof(uint16_t));
                        continue;
                    }
                }
                if (!fetch_embed_row(tokens[t + j], input.data() + size_t(j) * d, err))
                    return false;
            }
            // The source is reused, so wait for the copy.
            if (!cuda_copy_h2d_async(emb_, input.data(), 2ull * rows * d, stream_, err) ||
                !cuda_stream_sync(stream_, err) ||
                !kernels::wide_res_init(emb_, h_ + 3ull * d * t, d, rows, stream_, err))
                return false;
        }
        for (size_t j = 0; j < blocks_.size(); ++j) {
            if (cancel.is_cancelled()) {
                if (cancelled)
                    *cancelled = true;
                err = "prefill cancelled";
                return false;
            }
            if (!bulk_block(j, n, err))
                return false;
        }
        const bool want_dflash_taps = (dflash2_active_ && dflash2_ && bulk_dflash_taps_ && bulk_dflash_tap_rows_ > 0u);
        const uint32_t tap_tail_rows = want_dflash_taps ? bulk_dflash_tap_rows_ : 0u;
        const uint32_t tap_tail_start = (want_dflash_taps && n > tap_tail_rows) ? (n - tap_tail_rows) : 0u;
        const bool want_trunk = mtp_active() || !dump_last_hidden_path_.empty() ||
                                (want_dflash_taps && dflash2_final_tap_slot_ >= 0);
        for (uint32_t t = 0; want_trunk && t < n; t += bulk_rows) {
            const uint32_t part_len = std::min(bulk_rows, n - t);
            const auto part = tokens.subspan(t, part_len);
            const bool need_this_tile =
                mtp_active() || !dump_last_hidden_path_.empty() ||
                (want_dflash_taps && dflash2_final_tap_slot_ >= 0 && t + part_len > tap_tail_start);
            if (!need_this_tile)
                continue;
            float* h_dst = mtp_active() ? trunk_ : x_;
            if (!kernels::wide_res_read_rmsnorm(h_ + 3ull * d * t, readout_, final_norm_, nullptr, h_dst, d, part_len,
                                                cfg_.norm_eps, stream_, err))
                return false;
            if (want_dflash_taps && dflash2_final_tap_slot_ >= 0 && t + part_len > tap_tail_start) {
                const uint32_t ov_begin = std::max(t, tap_tail_start);
                const uint32_t ov_cnt = (t + part_len) - ov_begin;
                float* dst = bulk_dflash_taps_ +
                             (static_cast<size_t>(dflash2_final_tap_slot_) * tap_tail_rows +
                              (ov_begin - tap_tail_start)) *
                                 d;
                if (!cuda_copy_d2d_async(dst, h_dst + static_cast<size_t>(ov_begin - t) * d,
                                         static_cast<uint64_t>(ov_cnt) * d * sizeof(float), stream_, err))
                    return false;
            }
            if (!dump_last_hidden_path_.empty() &&
                !dump_last_hidden_rows(part, h_dst, static_cast<uint32_t>(before + t), err))
                return false;
            if (mtp_active()) {
                if (!catchup(part, err))
                    return false;
                history_.insert(history_.end(), part.begin(), part.end());
            }
        }
        // Commit the last <= SW=2048 tokens from bulk_dflash_taps_ into DFlash2 in <=32-row chunks.
        if (want_dflash_taps) {
            const uint32_t num_taps = static_cast<uint32_t>(dflash2_->config().target_layer_ids.size());
            const uint32_t commit_rows = n - tap_tail_start;
            for (uint32_t c0 = 0; c0 < commit_rows; c0 += extensa::kit::DFlash2Drafter::kMaxTapBatch) {
                const uint32_t chunk =
                    std::min<uint32_t>(extensa::kit::DFlash2Drafter::kMaxTapBatch, commit_rows - c0);
                for (uint32_t s_idx = 0; s_idx < num_taps; ++s_idx) {
                    const float* slot_ptr =
                        bulk_dflash_taps_ + (static_cast<size_t>(s_idx) * tap_tail_rows + c0) * d;
                    if (!dflash2_->record_tap(slot_ptr, chunk, s_idx, stream_, err))
                        return false;
                }
                if (!dflash2_->commit(chunk, static_cast<int32_t>(before + tap_tail_start + c0), stream_, err))
                    return false;
            }
            dflash2_->add_supplement_tokens(tokens.data(), n);
        }
        return true;
    };
    bool ok = pass();
    // Always stop and join background SSD streamer BEFORE draining streams / rebinding workspace!
    ssd_streamer.stop();
    // Nothing may still touch the borrowed slots when their experts return.
    std::string restore_err;
    for (auto s : {copy_stream_, moe_aux_stream_, scan_stream_, stream_})
        if (!cuda_stream_sync(s, restore_err) && ok) {
            err = restore_err;
            ok = false;
        }
    if (blas_ws_bound && !blas_.set_workspace(nullptr, 0, restore_err) && ok) {
        err = restore_err;
        ok = false;
    }
    bulk_n_ = 0;
    workspace(ws_base_);
    if (!three_tier_compact_) {
        if (!reclaim_slots(restore_err) && ok) {
            err = restore_err;
            ok = false;
        }
    }
    if (!ok) {
        // Recover cleanly via reset() (preserves parked 3-tier prefix without draining CompactRamArena);
        // leave mut_guard uncommitted so engine_state_ is guaranteed Dirty even if reset() fails.
        reset(restore_err);
        return false;
    }
    history_.resize(before);
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    stats_.tokens_processed += n;
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::prefill_tokens(std::span<const int32_t> ids, std::string& err, CancelCheck cancel,
                                    bool* cancelled, bool capture_pre_tail_anchor) {
    if (!ensure_operable_state(err))
        return false;
    if (ids.empty())
        return true;
    MutationGuard mut_guard(engine_state_);
    const uint32_t total_needed_tokens = static_cast<uint32_t>(history_.size() + ids.size());
    const uint32_t total_needed_pages =
        (total_needed_tokens + Mistral5KvPager::kPageTokens - 1u) / Mistral5KvPager::kPageTokens;
    const bool defer_kv_alloc_for_nvme_spill =
        kv_pager_active_ && kv_pager_.nvme_spill_enabled() &&
        (total_needed_pages > kv_pager_.hot_vram_window() + kv_pager_.kv_ram_cap_pages());
    if (!defer_kv_alloc_for_nvme_spill) {
        // Demand-allocate all KV/Indexer pages for this prompt segment at the boundary BEFORE any bulk vacation.
        if (!ensure_kv_pages_for(total_needed_tokens, err))
            return false;
    }

    bool ran_bulk = false;
    auto cleanup_bulk_on_fail = [&]() {
        if (ran_bulk && three_tier_compact_) {
            std::string rerr;
            tier_mgr_.set_refill_ssd_cap_override(0u);
            (void)finish_3tier_bulk_refill(rerr);
        }
    };
    while (!ids.empty()) {
        if (cancel.is_cancelled()) {
            if (cancelled)
                *cancelled = true;
            err = "prefill cancelled";
            cleanup_bulk_on_fail();
            return false;
        }
        uint32_t eff_bulk_max = bulk_max_;
        auto clamp_bulk_to_active_vram = [&]() {
            if (eff_bulk_max && three_tier_compact_) {
                // Respect live unpinned active VRAM slots after any KV tail carving.
                const uint32_t pinned = static_cast<uint32_t>(
                    std::count(pinned_slot_.begin(), pinned_slot_.end(), uint8_t{1u}));
                const uint32_t active_slots = tier_mgr_.active_vram_slots();
                const uint32_t avail_slots = active_slots > pinned ? (active_slots - pinned) : 0u;
                while (eff_bulk_max >= kBulkMinTokens && bulk_slots(eff_bulk_max) > avail_slots)
                    eff_bulk_max >>= 1;
                if (eff_bulk_max < kBulkMinTokens)
                    eff_bulk_max = 0u;
            }
        };
        clamp_bulk_to_active_vram();
        if (defer_kv_alloc_for_nvme_spill) {
            // Allocate only this chunk's KV/Indexer pages so completed pages from prior chunks
            // spill to NVMe cleanly and host RAM stays bounded up to 512K-1M context.
            uint32_t chunk_cap = std::max<uint32_t>(eff_bulk_max ? eff_bulk_max : chunk_, chunk_);
            if (kv_pager_.kv_ram_cap_pages() < 16u) {
                const uint32_t spill_chunk = std::max<uint32_t>(
                    kBulkMinTokens,
                    std::max<uint32_t>(1u, kv_pager_.kv_ram_cap_pages()) * Mistral5KvPager::kPageTokens);
                chunk_cap = std::min<uint32_t>(chunk_cap, spill_chunk);
                if (eff_bulk_max > chunk_cap)
                    eff_bulk_max = chunk_cap;
            }
            const uint32_t step_need =
                static_cast<uint32_t>(history_.size() + std::min<size_t>(ids.size(), chunk_cap));
            if (!ensure_kv_pages_for(step_need, err)) {
                cleanup_bulk_on_fail();
                return false;
            }
            clamp_bulk_to_active_vram();
        }
        size_t n = std::min<size_t>(chunk_, ids.size());
        if (eff_bulk_max && ids.size() > kBulkMinTokens) {
            // The last token takes the regular path, which leaves its logits in the regular workspace.
            n = std::min<size_t>(eff_bulk_max, ids.size() - 1);
            if (n % bulk_dense_rows() == 1)
                --n;  // single rows select the decode kernels
            if (!run_bulk(ids.first(n), err, cancel, cancelled))
                return false;
            ran_bulk = true;
        } else {
            // Keep non-bulk run() batches <= kMaxTapBatch (32) when DFlash2 tap capture is active.
            if (dflash2_active_ && dflash2_)
                n = std::min<size_t>(n, extensa::kit::DFlash2Drafter::kMaxTapBatch);
            if (capture_pre_tail_anchor && cache_adapter_active_ && n == ids.size() &&
                ids.size() >= kBulkMinTokens && history_.empty()) {
                // Single-chunk non-bulk prompt (>= kBulkMinTokens): leave the final token as the tail
                // so the pre-tail TurnAnchor captures cleanly before the tail even when run_bulk() never ran.
                n = ids.size() - 1u;
            }
            if (capture_pre_tail_anchor && cache_adapter_active_ && n == ids.size() && !history_.empty()) {
                // Capture a 0-KV GDP turn anchor right before the final tail token(s) so an identical
                // repeat of this prompt (after generation appends tokens and lookup uses allow_exact=false)
                // hits TurnAnchorRewind instead of resetting live KV and re-prefilling from 0.
                // Best-effort: log and continue on failure so an optional cache capture never fails a request.
                cache_adapter_.note_live_history(history_);
                std::string anchor_err;
                if (!cache_adapter_.capture_turn_anchor(history_, anchor_err)) {
                    std::fprintf(stderr, "[m5] warning: pre-tail TurnAnchor capture failed (%s)\n",
                                 anchor_err.c_str());
                }
                capture_pre_tail_anchor = false;
            }
            if (!run(ids.first(n), n == ids.size(), err)) {
                cleanup_bulk_on_fail();
                return false;
            }
            if (dflash2_active_ && dflash2_)
                dflash2_->add_supplement_tokens(ids.data(), static_cast<uint32_t>(n));
            if (!dump_last_hidden_path_.empty()) {
                const uint32_t rows = static_cast<uint32_t>(n);
                float* h_src = mtp_active() ? trunk_ : x_;
                if (!mtp_active() &&
                    !kernels::wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, h_src, cfg_.dim, rows,
                                                    cfg_.norm_eps, stream_, err)) {
                    cleanup_bulk_on_fail();
                    return false;
                }
                if (!dump_last_hidden_rows(ids.first(n), h_src, static_cast<uint32_t>(history_.size() - n), err)) {
                    cleanup_bulk_on_fail();
                    return false;
                }
            }
        }
        ids = ids.subspan(n);
    }
    if (!finish_sync(err)) {
        cleanup_bulk_on_fail();
        return false;
    }
    // Defer 3-tier post-ingest VRAM refill past token 2 (`IngestRefill::after(tok=2)`) so TTFT
    // is never stalled. Set `EXTENSA_M5_DEFER_REFILL=0` for immediate post-prefill refill.
    const char* defer_env = std::getenv("EXTENSA_M5_DEFER_REFILL");
    const bool defer_refill = (!defer_env || !*defer_env || std::atoi(defer_env) != 0);
    if (three_tier_compact_ && (ran_bulk || tier_mgr_.vacated_vram_count() > 0u) && !defer_refill &&
        !finish_3tier_bulk_refill(err))
        return false;
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::prefill(std::span<const int32_t> ids, std::string& err) {
    if (engine_state_ == EngineState::Uninitialized) {
        err = "Mistral5Engine is not initialized";
        return false;
    }
    if (ids.empty() || ids.size() > max_ctx()) {
        err = "empty or oversized prompt";
        return false;
    }
    if (!reset(err))
        return false;
    MutationGuard mut_guard(engine_state_);
    if (!prefill_tokens(ids, err))
        return false;
    if (cache_adapter_active_)
        cache_adapter_.note_live_history(history_);
    mut_guard.commit();
    return true;
}

server::CompactPrefixStatus Mistral5Engine::compact_prefix(const std::vector<int32_t>& base_tokens,
                                                           const std::vector<int32_t>& suffix_tokens,
                                                           CancelCheck cancel,
                                                           bool& out_engine_dirty,
                                                           std::string& err) {
    using Status = server::CompactPrefixStatus;
    out_engine_dirty = false;
    err.clear();
    if (cancel.is_cancelled())
        return Status::Preempted;
    if (engine_state_ != EngineState::Clean || !cache_adapter_active_ || !cuda_is_healthy() ||
        base_tokens.empty() || suffix_tokens.empty())
        return Status::Skipped;
    if (base_tokens.size() >= max_ctx() || suffix_tokens.size() >= max_ctx() - base_tokens.size())
        return Status::Skipped;

    std::vector<int32_t> target_tokens;
    target_tokens.reserve(base_tokens.size() + suffix_tokens.size());
    target_tokens.insert(target_tokens.end(), base_tokens.begin(), base_tokens.end());
    target_tokens.insert(target_tokens.end(), suffix_tokens.begin(), suffix_tokens.end());

    // Already live at exact compacted prefix.
    if (history_.size() == target_tokens.size() &&
        std::equal(history_.begin(), history_.end(), target_tokens.begin())) {
        return Status::Skipped;
    }

    const bool already_at_base = (history_.size() == base_tokens.size() &&
                                  std::equal(history_.begin(), history_.end(), base_tokens.begin()));
    if (!already_at_base) {
        // Only compact when base_tokens is a strict prefix of the current live conversation so we
        // never clobber an unrelated branch on a miss.
        if (base_tokens.size() >= history_.size() ||
            !std::equal(base_tokens.begin(), base_tokens.end(), history_.begin())) {
            return Status::Skipped;
        }
    }

    MutationGuard mut_guard(engine_state_);
    cache_adapter_.note_live_history(history_);
    if (!already_at_base) {
        // Park the uncompacted live branch in RAM (deduped, 0 disk writes in Lazy mode) first.
        std::string park_err;
        if (!cache_adapter_.capture_checkpoint(history_, CheckpointPinRole::Normal, park_err)) {
            err = park_err.empty() ? "failed to park live branch before compaction" : park_err;
            out_engine_dirty = true;
            return Status::Error;
        }
        if (cancel.is_cancelled()) {
            mut_guard.commit();
            return Status::Preempted;
        }

        extensa::kit::PrefixLookupResult lres{};
        if (!cache_adapter_.lookup_and_restore(base_tokens, /*allow_exact=*/true, lres, err, {},
                                               /*materialize_outgoing_on_diverge=*/false)) {
            out_engine_dirty = true;
            return Status::Error;
        }
        if (lres.matched_tokens != base_tokens.size()) {
            std::string rerr;
            if (!reset(rerr)) {
                out_engine_dirty = true;
                err = rerr;
                return Status::Error;
            }
            mut_guard.commit_as(EngineState::Clean);
            return Status::Skipped;
        }
        history_ = base_tokens;
        logits_valid_ = false;
        lookup_drafter_.clear();
        shadow_sam_.reset();
        sam_skip_greedy_.reset();
        sam_skip_stoch_.reset();
        adaptive_.reset();
        mtp_anchor_cached_ = false;
        if (mtp_hot_quant_active_) {
            mtp_kv_ring_len_ = 0u;
            mtp_kv_ring_base_pos_ = static_cast<uint32_t>(base_tokens.size());
        } else if (plan_.mtp_enabled && !kv_pager_.mtp_enabled() &&
                   (lres.mode == extensa::kit::PrefixCacheHitMode::RadixRam ||
                    lres.mode == extensa::kit::PrefixCacheHitMode::RadixNvme)) {
            if ((mtp_.kv.contiguous &&
                 !cuda_memset_zero_async(mtp_.kv.contiguous, sizeof(kernels::DsaBf16KvRow) * max_ctx(), stream_, err)) ||
                (mtp_.index.contiguous &&
                 !cuda_memset_zero_async(mtp_.index.contiguous, sizeof(kernels::DsaIdxKRow) * max_ctx(), stream_, err))) {
                out_engine_dirty = true;
                return Status::Error;
            }
        }
        if (dflash2_active_ && dflash2_) {
            dflash2_->reset_supplement();
            if (!history_.empty())
                dflash2_->add_supplement_tokens(history_.data(), static_cast<uint32_t>(history_.size()));
        }
        if (kv_pager_active_) {
            for (size_t j = 0; j < blocks_.size(); ++j) {
                if (cfg_.blocks[j].mixer == SublayerKind::Dsa) {
                    const uint32_t di = cfg_.blocks[j].dsa_index;
                    blocks_[j].kv = kv_pager_.main_kv_view(di);
                    blocks_[j].index = kv_pager_.main_idx_view(di);
                }
            }
            if (kv_pager_.mtp_enabled()) {
                mtp_.kv = kv_pager_.mtp_kv_view();
                mtp_.index = kv_pager_.mtp_idx_view();
            }
        }
    }

    if (cancel.is_cancelled()) {
        mut_guard.commit();
        return Status::Preempted;
    }

    bool cancelled = false;
    if (!prefill_tokens(suffix_tokens, err, cancel, &cancelled)) {
        std::string rerr;
        if (!reset(rerr)) {
            out_engine_dirty = true;
            err = rerr.empty() ? "post-cancel engine reset failed" : ("post-cancel engine reset failed: " + rerr);
            return Status::Error;
        }
        mut_guard.commit_as(EngineState::Clean);
        return cancelled ? Status::Preempted : Status::Error;
    }

    cache_adapter_.note_live_history(history_);
    if (cancel.is_cancelled()) {
        mut_guard.commit();
        return Status::Compacted;
    }

    if (!cache_adapter_.capture_checkpoint(history_, CheckpointPinRole::Normal, err)) {
        out_engine_dirty = true;
        return Status::Error;
    }
    mut_guard.commit();
    return Status::Compacted;
}

bool Mistral5Engine::prefill_cached(const std::vector<int32_t>& ids, uint32_t& cached, std::string& err,
                                    uint32_t sys_prefix_hint, const std::vector<uint32_t>& extra_ckpt_hints,
                                    CancelCheck cancel, bool* cancelled) {
    if (cancelled)
        *cancelled = false;
    cached = 0;
    if (engine_state_ == EngineState::Uninitialized) {
        err = "Mistral5Engine is not initialized";
        return false;
    }
    if (ids.empty() || ids.size() > max_ctx()) {
        err = "empty or oversized prompt";
        return false;
    }
    if (cancel.is_cancelled()) {
        if (cancelled)
            *cancelled = true;
        err = "prefill cancelled";
        return false;
    }

    // If a prior turn left live GPU/KV state dirty (error or mid-prefill cancel),
    // wipe live state & invalidate live KV epoch BEFORE prefix lookup so we never
    // match ExactLive, rewind on corrupted live KV, or materialize dirty state.
    if (engine_state_ == EngineState::Dirty) {
        if (!reset(err))
            return false;
    }

    MutationGuard mut_guard(engine_state_);

    // Track live LCP for /metrics diagnostics.
    size_t lcp = 0;
    const size_t lcp_lim = std::min(history_.size(), ids.size());
    while (lcp < lcp_lim && history_[lcp] == ids[lcp])
        ++lcp;
    live_lcp_ = static_cast<int32_t>(lcp);
    radix_lcp_ = -1;

    if (!cache_adapter_active_) {
        // Fallback path when elastic KV / prefix cache adapter is disabled.
        if (history_.size() <= ids.size() && (history_.size() < ids.size() || logits_valid_) &&
            std::equal(history_.begin(), history_.end(), ids.begin()))
            cached = static_cast<uint32_t>(history_.size());
        else if (!reset(err))
            return false;
        if (!prefill_tokens(std::span(ids).subspan(cached), err, cancel, cancelled))
            return false;
        mut_guard.commit();
        return true;
    }

    cache_adapter_.note_live_history(history_);
    const bool exact_live_match =
        logits_valid_ && history_.size() == ids.size() && std::equal(history_.begin(), history_.end(), ids.begin());
    extensa::kit::PrefixLookupResult lres{};
    if (!cache_adapter_.lookup_and_restore(ids, /*allow_exact=*/exact_live_match, lres, err))
        return false;

    if (lres.mode != extensa::kit::PrefixCacheHitMode::ExactLive) {
        history_.assign(ids.begin(), ids.begin() + lres.matched_tokens);
        logits_valid_ = false;
        lookup_drafter_.clear();
        shadow_sam_.reset();
        sam_skip_greedy_.reset();
        sam_skip_stoch_.reset();
        adaptive_.reset();
        mtp_anchor_cached_ = false;
        if (mtp_hot_quant_active_) {
            mtp_kv_ring_len_ = 0u;
            mtp_kv_ring_base_pos_ = lres.matched_tokens;
        } else if (plan_.mtp_enabled && !kv_pager_.mtp_enabled() &&
                   (lres.mode == extensa::kit::PrefixCacheHitMode::RadixRam ||
                    lres.mode == extensa::kit::PrefixCacheHitMode::RadixNvme)) {
            if ((mtp_.kv.contiguous &&
                 !cuda_memset_zero_async(mtp_.kv.contiguous, sizeof(kernels::DsaBf16KvRow) * max_ctx(), stream_, err)) ||
                (mtp_.index.contiguous &&
                 !cuda_memset_zero_async(mtp_.index.contiguous, sizeof(kernels::DsaIdxKRow) * max_ctx(), stream_, err)))
                return false;
        }
        if (dflash2_active_ && dflash2_) {
            dflash2_->reset_supplement();
            if (!history_.empty())
                dflash2_->add_supplement_tokens(history_.data(), static_cast<uint32_t>(history_.size()));
        }
        if (lres.mode == extensa::kit::PrefixCacheHitMode::TurnAnchorRewind ||
            lres.mode == extensa::kit::PrefixCacheHitMode::RadixRam ||
            lres.mode == extensa::kit::PrefixCacheHitMode::RadixNvme) {
            radix_lcp_ = static_cast<int32_t>(lres.matched_tokens);
        }
        // Refresh block views from kv_pager_ after any page restore or reset.
        if (kv_pager_active_) {
            for (size_t j = 0; j < blocks_.size(); ++j) {
                if (cfg_.blocks[j].mixer == SublayerKind::Dsa) {
                    const uint32_t di = cfg_.blocks[j].dsa_index;
                    blocks_[j].kv = kv_pager_.main_kv_view(di);
                    blocks_[j].index = kv_pager_.main_idx_view(di);
                }
            }
            if (kv_pager_.mtp_enabled()) {
                mtp_.kv = kv_pager_.mtp_kv_view();
                mtp_.index = kv_pager_.mtp_idx_view();
            }
        }
    }

    cached = lres.matched_tokens;
    if (cached == ids.size()) {
        mut_guard.commit();
        return true;
    }

    // Prefill remaining suffix with at most one Root checkpoint (sys_prefix_hint) and one intermediate
    // TurnAnchor (the latest historical turn boundary) so cold multi-turn prompts avoid extra expert passes.
    size_t start = cached;
    if (sys_prefix_hint >= 8u && sys_prefix_hint > start && sys_prefix_hint < ids.size()) {
        if (!prefill_tokens(std::span(ids).subspan(start, sys_prefix_hint - start), err, cancel, cancelled))
            return false;
        cache_adapter_.note_live_history(history_);
        if (!cache_adapter_.capture_checkpoint(history_, CheckpointPinRole::Root, err))
            return false;
        start = sys_prefix_hint;
    }

    uint32_t last_turn_hint = 0u;
    for (uint32_t h : extra_ckpt_hints) {
        if (h >= 32u && h > start && h < ids.size() && h > last_turn_hint)
            last_turn_hint = h;
    }
    if (last_turn_hint > start && last_turn_hint < ids.size()) {
        if (!prefill_tokens(std::span(ids).subspan(start, last_turn_hint - start), err, cancel, cancelled))
            return false;
        cache_adapter_.note_live_history(history_);
        if (!cache_adapter_.capture_turn_anchor(history_, err))
            return false;
        start = last_turn_hint;
    }

    if (!prefill_tokens(std::span(ids).subspan(start), err, cancel, cancelled, /*capture_pre_tail_anchor=*/true))
        return false;
    cache_adapter_.note_live_history(history_);
    // Capture a lightweight 30.19 MiB GDP-only turn anchor (0 B KV duped) at the completed prompt
    // for ~4 ms turn-rewind & idle [THINK] compaction.
    if (!cache_adapter_.capture_turn_anchor(history_, err))
        return false;
    mut_guard.commit();
    return true;
}
} // namespace extensa::models::mistral5
