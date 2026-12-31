#include "extensa/kit/prefix_cache_coordinator.hpp"

#include <algorithm>
#include <cstring>
#include <memory>
#include <utility>

namespace extensa::kit {

const char* prefix_cache_hit_mode_name(PrefixCacheHitMode mode) noexcept {
    switch (mode) {
        case PrefixCacheHitMode::Cold: return "cold";
        case PrefixCacheHitMode::ExactLive: return "exact";
        case PrefixCacheHitMode::TurnAnchorRewind: return "turn-rewind";
        case PrefixCacheHitMode::RadixRam: return "radix-ram";
        case PrefixCacheHitMode::RadixNvme: return "radix-nvme";
    }
    return "cold";
}

uint32_t PrefixCacheCoordinator::pages_for_tokens(uint32_t token_count) const {
    if (token_count == 0u || cfg_.kv_page_tokens == 0u) return 0u;
    return (token_count + cfg_.kv_page_tokens - 1u) / cfg_.kv_page_tokens;
}

bool PrefixCacheCoordinator::configure(const PrefixCacheCoordinatorConfig& cfg,
                                       const DiskPrefixCacheOptions& disk_opts,
                                       const DiskPrefixCacheContext& disk_ctx,
                                       std::string& err,
                                       DiskPrefixCache::FreeSpaceFn free_space_fn) {
    close();
    cfg_ = cfg;
    if (cfg_.kv_page_tokens == 0u) cfg_.kv_page_tokens = 1024u;
    if (cfg_.max_ram_checkpoints == 0u) cfg_.max_ram_checkpoints = 1u;
    live_kv_epoch_ = 1u;
    diag_ = {};
    diag_.live_kv_epoch = live_kv_epoch_;

    if (disk_opts.enabled()) {
        if (!disk_.open(disk_opts, disk_ctx, err, std::move(free_space_fn))) {
            return false;
        }
    }
    return true;
}

void PrefixCacheCoordinator::close() {
    disk_.close();
    radix_.clear();
    live_tokens_.clear();
    live_image_spans_.clear();
    live_kv_epoch_ = 1u;
    diag_ = {};
    diag_.live_kv_epoch = live_kv_epoch_;
}

bool PrefixCacheCoordinator::clear(bool clear_disk, std::string* err) {
    radix_.clear();
    live_tokens_.clear();
    live_image_spans_.clear();
    ++live_kv_epoch_;
    diag_.live_kv_epoch = live_kv_epoch_;
    diag_.gdp_only_anchors = 0u;
    if (clear_disk && disk_.enabled()) {
        // Clear all disk entries while keeping the cache open and usable for subsequent turns.
        return disk_.clear(err);
    }
    return true;
}

void PrefixCacheCoordinator::invalidate_live_kv() {
    const uint64_t stale = live_kv_epoch_;
    (void)radix_.invalidate_state_only_for_epoch(stale, /*all_epochs=*/false);
    live_tokens_.clear();
    live_image_spans_.clear();
    ++live_kv_epoch_;
    diag_.live_kv_epoch = live_kv_epoch_;
    diag_.gdp_only_anchors = radix_.count_state_only_anchors();
}

void PrefixCacheCoordinator::note_live_history(const std::vector<int32_t>& live_tokens) {
    live_tokens_ = live_tokens;
}

bool PrefixCacheCoordinator::spill_evicted_leaf(const PrefixCheckpoint& victim,
                                                bool is_leaf,
                                                const std::vector<int32_t>& pending_tokens) {
    if (!disk_.enabled() || !is_leaf || victim.state_only_live_kv) return true;
    if (!victim.image_spans.empty()) return true;  // disk v3 manifests are pure-text
    const uint64_t before = disk_.bytes_written_total();
    std::string derr;
    bool saved = false;
    (void)persist_evicted_ram_leaf(victim, is_leaf, &pending_tokens, disk_, derr, &saved);
    const uint64_t after = disk_.bytes_written_total();
    if (after > before) {
        diag_.active_turn_disk_writes += (after - before);
    }
    return true;
}

void PrefixCacheCoordinator::evict_excess_turn_anchors(uint32_t max_keep) {
    while (radix_.count_state_only_anchors() > max_keep) {
        if (!radix_.evict_oldest_state_only_anchor()) break;
    }
    diag_.gdp_only_anchors = radix_.count_state_only_anchors();
}

bool PrefixCacheCoordinator::capture_turn_anchor(const std::vector<int32_t>& tokens,
                                                 const PrefixCacheOps& ops,
                                                 std::string& err,
                                                 const std::vector<ImageSpanKey>& image_spans) {
    if (tokens.empty() || ops.capture_state == nullptr) return true;
    if (tokens == live_tokens_) {
        live_image_spans_ = image_spans;
    }
    if (cfg_.max_turn_anchors == 0u) return true;

    // Never overwrite a full materialized checkpoint with a state-only anchor at the same position
    // when image spans match.
    if (auto* existing = radix_.find_exact(tokens); existing != nullptr && existing->image_spans == image_spans) {
        existing->last_used_seq = radix_.next_lru();
        if (existing->pin_role == CheckpointPinRole::Normal) {
            existing->pin_role = CheckpointPinRole::TurnAnchor;
        }
        return true;
    }

    auto cp = std::make_unique<PrefixCheckpoint>();
    cp->tokens = tokens;
    cp->pos = static_cast<int32_t>(tokens.size());
    cp->image_spans = image_spans;
    cp->state_only_live_kv = true;
    cp->live_kv_epoch = live_kv_epoch_;
    cp->pin_role = CheckpointPinRole::TurnAnchor;
    cp->kv_pages = 0u;  // 0 B KV duplicated in RAM!
    cp->last_used_seq = radix_.next_lru();

    if (!ops.capture_state(ops.ctx, cp->state_bytes, cp->dflash_ring_bytes, err)) {
        return false;
    }

    const uint64_t need = cp->metadata_bytes();
    if (need > cfg_.ram_budget_bytes) {
        return true;  // gracefully skip if single state exceeds tiny test budget
    }

    // Evict excess turn anchors down to (max_turn_anchors - 1) BEFORE reserve_transaction()
    // so the 9th turn anchor frees the oldest anchor's RAM first instead of forcing trim()
    // to evict and SSD-spill materialized leaves!
    evict_excess_turn_anchors(cfg_.max_turn_anchors - 1u);

    auto on_evict = [&](const PrefixCheckpoint& victim, bool is_leaf) {
        (void)spill_evicted_leaf(victim, is_leaf, tokens);
    };
    const uint32_t effective_max_ckpts = cfg_.max_ram_checkpoints + cfg_.max_turn_anchors;
    auto guard = radix_.reserve_transaction(*cp, /*unallocated=*/0u, RadixPrefixCache::Role::Optional,
                                            effective_max_ckpts, cfg_.ram_budget_bytes, on_evict);
    if (!guard.ok()) {
        return true;  // best-effort anchor; do not fail request
    }
    radix_.insert(std::move(cp));
    guard.commit();
    evict_excess_turn_anchors(cfg_.max_turn_anchors);
    diag_.gdp_only_anchors = radix_.count_state_only_anchors();
    return true;
}

bool PrefixCacheCoordinator::capture_checkpoint(const std::vector<int32_t>& tokens,
                                                const PrefixCacheOps& ops,
                                                CheckpointPinRole role,
                                                std::string& err,
                                                const std::vector<ImageSpanKey>& image_spans) {
    return capture_checkpoint_impl(tokens, ops, role, err, image_spans, /*protect_ckpt=*/nullptr);
}

bool PrefixCacheCoordinator::capture_checkpoint_impl(const std::vector<int32_t>& tokens,
                                                     const PrefixCacheOps& ops,
                                                     CheckpointPinRole role,
                                                     std::string& err,
                                                     const std::vector<ImageSpanKey>& image_spans,
                                                     const PrefixCheckpoint* protect_ckpt) {
    if (tokens.empty() || ops.capture_state == nullptr || ops.export_kv_page == nullptr) return true;
    if (tokens == live_tokens_) {
        live_image_spans_ = image_spans;
    }
    // Never overwrite the exact radix node of a protected incoming restore target.
    if (protect_ckpt != nullptr && protect_ckpt->tokens == tokens) return true;
    const uint32_t num_pages = pages_for_tokens(static_cast<uint32_t>(tokens.size()));
    const uint32_t completed_pages =
        (cfg_.kv_page_tokens > 0u) ? static_cast<uint32_t>(tokens.size() / cfg_.kv_page_tokens) : 0u;

    // If an identical materialized checkpoint (with matching image spans) already exists, refresh its LRU & role.
    if (auto* existing = radix_.find_exact(tokens);
        existing != nullptr && !existing->state_only_live_kv && existing->image_spans == image_spans) {
        existing->last_used_seq = radix_.next_lru();
        if (role == CheckpointPinRole::Root) existing->pin_role = CheckpointPinRole::Root;
        return true;
    }

    // Deduplicate completed immutable 1,024-token pages from the deepest materialized ancestor
    // whose `image_spans` match `image_spans` (preventing cross-image KV sharing on identical [IMG] tokens!).
    const auto ancestor = radix_.find_longest_prefix_valid_shared(
        tokens, /*allow_exact=*/false, /*active_kv_epoch=*/0u, /*live_kv_valid_pos=*/0, &image_spans);

    auto cp = std::make_unique<PrefixCheckpoint>();
    cp->tokens = tokens;
    cp->pos = static_cast<int32_t>(tokens.size());
    cp->image_spans = image_spans;
    cp->state_only_live_kv = false;
    cp->live_kv_epoch = live_kv_epoch_;
    cp->pin_role = role;
    cp->kv_pages = num_pages;
    cp->kv_page_data.resize(num_pages);
    cp->last_used_seq = radix_.next_lru();

    uint32_t shared_pages = 0u;
    if (ancestor != nullptr && ancestor->kv_page_data.size() >= 1u &&
        image_spans_match_prefix(ancestor->image_spans, image_spans, ancestor->tokens.size())) {
        const uint32_t anc_completed =
            (cfg_.kv_page_tokens > 0u) ? static_cast<uint32_t>(ancestor->tokens.size() / cfg_.kv_page_tokens) : 0u;
        shared_pages = std::min(completed_pages, anc_completed);
        shared_pages = std::min<uint32_t>(shared_pages, static_cast<uint32_t>(ancestor->kv_page_data.size()));
        for (uint32_t p = 0u; p < shared_pages; ++p) {
            cp->kv_page_data[p] = ancestor->kv_page_data[p];
        }
    }

    if (!ops.capture_state(ops.ctx, cp->state_bytes, cp->dflash_ring_bytes, err)) {
        return false;
    }

    const uint32_t pages_to_alloc = (num_pages > shared_pages) ? (num_pages - shared_pages) : 0u;
    const uint64_t unallocated_bytes = static_cast<uint64_t>(pages_to_alloc) * cfg_.kv_page_bytes;

    const RadixPrefixCache::Role pin_role =
        (role == CheckpointPinRole::Root) ? RadixPrefixCache::Role::System : RadixPrefixCache::Role::Optional;

    auto on_evict = [&](const PrefixCheckpoint& victim, bool is_leaf) {
        (void)spill_evicted_leaf(victim, is_leaf, tokens);
    };

    const uint32_t effective_max_ckpts = cfg_.max_ram_checkpoints + cfg_.max_turn_anchors;
    auto guard = radix_.reserve_transaction(*cp, unallocated_bytes, pin_role,
                                            effective_max_ckpts, cfg_.ram_budget_bytes, on_evict, protect_ckpt);
    if (!guard.ok()) {
        // Does not fit in RAM budget (e.g. tight 32 GB RAM cap). In Eager mode or when > min_persist_tokens
        // and caller explicitly requested NVMe fallback, stream directly to NVMe v3 without doubling RAM.
        if (disk_.enabled() && !disk_.is_lazy_write_mode() && image_spans.empty() &&
            tokens.size() >= disk_.min_persist_tokens()) {
            DiskCheckpointMeta meta{};
            meta.tokens = &cp->tokens;
            meta.pos = cp->pos;
            meta.state_bytes = &cp->state_bytes;
            meta.dflash_ring_bytes = &cp->dflash_ring_bytes;
            meta.kv_pages = num_pages;
            meta.kv_page_bytes = cfg_.kv_page_bytes;
            bool saved = false;
            const uint64_t before = disk_.bytes_written_total();
            if (!disk_.save_streaming(
                    meta,
                    [&](uint32_t page_idx, uint8_t* dst, uint64_t pbytes, std::string& perr) {
                        return ops.export_kv_page(ops.ctx, page_idx, dst, pbytes, perr);
                    },
                    err, &saved)) {
                return false;
            }
            if (saved) {
                disk_.prune_superseded_ancestors(tokens);
                diag_.active_turn_disk_writes += (disk_.bytes_written_total() - before);
            }
        }
        return true;
    }

    for (uint32_t p = shared_pages; p < num_pages; ++p) {
        auto buf = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(cfg_.kv_page_bytes));
        if (!ops.export_kv_page(ops.ctx, p, buf->data(), cfg_.kv_page_bytes, err)) {
            return false;  // guard rolls back pins_ automatically!
        }
        cp->kv_page_data[p] = std::move(buf);
    }

    PrefixCheckpoint* inserted = radix_.insert(std::move(cp));
    guard.commit();
    if (role == CheckpointPinRole::Root && inserted != nullptr) {
        radix_.protect(RadixPrefixCache::Role::System, inserted,
                       RadixPrefixCache::protect_cap_for(cfg_.ram_budget_bytes));
    }

    // In Eager mode only, persist immediately (Lazy mode = 0 B active-turn SSD writes!).
    if (disk_.enabled() && !disk_.is_lazy_write_mode() && inserted != nullptr && image_spans.empty() &&
        tokens.size() >= disk_.min_persist_tokens()) {
        bool saved = false;
        const uint64_t before = disk_.bytes_written_total();
        if (!disk_.save(*inserted, err, &saved)) return false;
        if (saved) {
            disk_.prune_superseded_ancestors(tokens);
            diag_.active_turn_disk_writes += (disk_.bytes_written_total() - before);
        }
    }
    diag_.gdp_only_anchors = radix_.count_state_only_anchors();
    return true;
}

bool PrefixCacheCoordinator::lookup_and_restore(const std::vector<int32_t>& prompt,
                                                bool allow_exact,
                                                const PrefixCacheOps& ops,
                                                PrefixLookupResult& out,
                                                std::string& err,
                                                const std::vector<ImageSpanKey>& prompt_image_spans,
                                                bool materialize_outgoing_on_diverge) {
    out = {};
    if (prompt.empty()) {
        out.miss_reason = "empty_prompt";
        diag_.last_mode = PrefixCacheHitMode::Cold;
        diag_.last_miss_reason = out.miss_reason;
        ++diag_.cold_misses;
        radix_.record_miss();
        return true;
    }

    // 1. Check live exact continuation (`live_tokens_` is already a prefix of `prompt`!).
    const bool live_can_match =
        !live_tokens_.empty() &&
        (live_tokens_.size() < prompt.size() || (allow_exact && live_tokens_.size() == prompt.size())) &&
        std::equal(live_tokens_.begin(), live_tokens_.end(), prompt.begin()) &&
        image_spans_match_prefix(live_image_spans_, prompt_image_spans, live_tokens_.size());
    if (live_can_match) {
        out.mode = PrefixCacheHitMode::ExactLive;
        out.matched_tokens = static_cast<uint32_t>(live_tokens_.size());
        out.miss_reason = "none";
        diag_.last_mode = out.mode;
        diag_.last_miss_reason = "none";
        ++diag_.live_exact_hits;
        radix_.record_hit(out.matched_tokens);
        return true;
    }

    // Compute live common prefix length so we know whether a state-only turn anchor is valid.
    size_t live_lcp = 0u;
    const size_t max_live = std::min(live_tokens_.size(), prompt.size());
    while (live_lcp < max_live && live_tokens_[live_lcp] == prompt[live_lcp]) ++live_lcp;
    // Clamp live_lcp before any differing or straddling image span between live KV and prompt.
    {
        size_t i_live = 0u;
        size_t i_prompt = 0u;
        while (i_live < live_image_spans_.size() || i_prompt < prompt_image_spans.size()) {
            const bool has_l = (i_live < live_image_spans_.size() && live_image_spans_[i_live].start_pos < live_lcp);
            const bool has_p =
                (i_prompt < prompt_image_spans.size() && prompt_image_spans[i_prompt].start_pos < live_lcp);
            if (!has_l && !has_p) break;
            if (has_l && has_p && live_image_spans_[i_live] == prompt_image_spans[i_prompt] &&
                static_cast<size_t>(live_image_spans_[i_live].start_pos) +
                        live_image_spans_[i_live].token_count <=
                    live_lcp) {
                ++i_live;
                ++i_prompt;
                continue;
            }
            const size_t cut =
                std::min(has_l ? static_cast<size_t>(live_image_spans_[i_live].start_pos) : live_lcp,
                         has_p ? static_cast<size_t>(prompt_image_spans[i_prompt].start_pos) : live_lcp);
            live_lcp = std::min(live_lcp, cut);
            break;
        }
    }

    // 2. Check Radix RAM (both valid state-only turn anchors on active epoch AND materialized branches).
    // Holds a shared_ptr to prevent use-after-free during outgoing materialization, and skips mismatched
    // multimodal nodes so lookups cleanly fall back to any matching text-only ancestor.
    std::shared_ptr<PrefixCheckpoint> ram_best = radix_.find_longest_prefix_valid_shared(
        prompt, allow_exact, live_kv_epoch_, static_cast<int32_t>(live_lcp), &prompt_image_spans);
    const uint32_t ram_len = ram_best ? static_cast<uint32_t>(ram_best->tokens.size()) : 0u;

    // 3. Check v3 NVMe disk cache (pure-text checkpoints only) to see if disk has a deeper match than RAM.
    const uint32_t disk_len =
        (disk_.enabled() && prompt_image_spans.empty())
            ? disk_.find_longest_prefix_len(prompt, allow_exact)
            : 0u;

    // Case A: State-only GDP turn anchor wins (>= disk_len) — rewind in-place without touching live KV!
    if (ram_best != nullptr && ram_best->state_only_live_kv && ram_len >= disk_len) {
        if (ops.restore_state != nullptr) {
            if (!ops.restore_state(ops.ctx,
                                   ram_best->state_bytes.data(),
                                   ram_best->state_bytes.size(),
                                   ram_best->dflash_ring_bytes.data(),
                                   ram_best->dflash_ring_bytes.size(),
                                   ram_best->pos,
                                   err)) {
                return false;
            }
        }
        // Drop deeper / sibling dead-branch state-only anchors on this epoch so they neither waste RAM
        // nor occupy the top-3 freshest TurnAnchor protection slots after rewinding live KV.
        (void)radix_.prune_state_only_not_prefix_of(live_kv_epoch_, ram_best->tokens);
        diag_.gdp_only_anchors = radix_.count_state_only_anchors();
        live_tokens_ = ram_best->tokens;
        live_image_spans_ = ram_best->image_spans;
        out.mode = PrefixCacheHitMode::TurnAnchorRewind;
        out.matched_tokens = ram_len;
        out.restored_state = true;
        out.restored_kv = false;  // live KV [0..ram_len) already intact!
        out.miss_reason = "none";
        diag_.last_mode = out.mode;
        diag_.last_miss_reason = "none";
        ++diag_.turn_rewind_hits;
        radix_.record_hit(ram_len);
        return true;
    }

    // Before diverging off the current live conversation branch onto a different branch or cold reset,
    // materialize the outgoing active leaf into RAM (deduped) so switching back later is an instant hit!
    // Protect `ram_best` so tight-RAM eviction never evicts the incoming restore target.
    if (materialize_outgoing_on_diverge && live_tokens_.size() >= cfg_.min_materialize_tokens &&
        ops.capture_state != nullptr && ops.export_kv_page != nullptr) {
        std::string mat_err;
        (void)capture_checkpoint_impl(live_tokens_, ops, CheckpointPinRole::Normal, mat_err,
                                      live_image_spans_, /*protect_ckpt=*/ram_best.get());
    }

    // Case B: Materialized Radix RAM branch wins (>= disk_len).
    if (ram_best != nullptr && !ram_best->state_only_live_kv && ram_len >= disk_len) {
        const uint32_t npages = static_cast<uint32_t>(ram_best->kv_page_data.size());
        if (ops.prepare_kv_pages && !ops.prepare_kv_pages(ops.ctx, npages, err)) return false;
        if (ops.import_kv_page) {
            for (uint32_t p = 0u; p < npages; ++p) {
                if (!ram_best->kv_page_data[p]) continue;
                if (!ops.import_kv_page(ops.ctx, p, ram_best->kv_page_data[p]->data(),
                                        ram_best->kv_page_data[p]->size(), err)) {
                    return false;
                }
            }
        }
        if (ops.restore_state) {
            if (!ops.restore_state(ops.ctx,
                                   ram_best->state_bytes.data(),
                                   ram_best->state_bytes.size(),
                                   ram_best->dflash_ring_bytes.data(),
                                   ram_best->dflash_ring_bytes.size(),
                                   ram_best->pos,
                                   err)) {
                return false;
            }
        }
        // Branch switch invalidates old epoch's state-only turn anchors.
        (void)radix_.invalidate_state_only_for_epoch(live_kv_epoch_, /*all_epochs=*/false);
        ++live_kv_epoch_;
        diag_.live_kv_epoch = live_kv_epoch_;
        diag_.gdp_only_anchors = radix_.count_state_only_anchors();
        live_tokens_ = ram_best->tokens;
        live_image_spans_ = ram_best->image_spans;

        out.mode = PrefixCacheHitMode::RadixRam;
        out.matched_tokens = ram_len;
        out.restored_state = true;
        out.restored_kv = true;
        out.miss_reason = "none";
        diag_.last_mode = out.mode;
        diag_.last_miss_reason = "none";
        ++diag_.ram_hits;
        radix_.record_hit(ram_len);
        return true;
    }

    // Case C: v3 NVMe `.kvpg` streaming restore.
    if (disk_len > 0u && disk_.enabled()) {
        DiskCheckpointHeaderInfo info{};
        std::string derr;
        const bool ok = disk_.load_longest_prefix_streaming(
            prompt, allow_exact,
            [&](const DiskCheckpointHeaderInfo& hdr, std::string& perr) {
                return !ops.prepare_kv_pages || ops.prepare_kv_pages(ops.ctx, hdr.kv_pages, perr);
            },
            [&](uint32_t page_idx, const uint8_t* src, uint64_t pbytes, std::string& perr) {
                return !ops.import_kv_page || ops.import_kv_page(ops.ctx, page_idx, src, pbytes, perr);
            },
            info, derr);
        if (ok && !info.tokens.empty()) {
            if (ops.restore_state &&
                !ops.restore_state(ops.ctx,
                                   info.state_bytes.data(),
                                   info.state_bytes.size(),
                                   info.dflash_ring_bytes.data(),
                                   info.dflash_ring_bytes.size(),
                                   info.pos,
                                   err)) {
                return false;
            }
            (void)radix_.invalidate_state_only_for_epoch(live_kv_epoch_, /*all_epochs=*/false);
            ++live_kv_epoch_;
            diag_.live_kv_epoch = live_kv_epoch_;
            diag_.gdp_only_anchors = radix_.count_state_only_anchors();
            live_tokens_ = info.tokens;
            live_image_spans_.clear();

            out.mode = PrefixCacheHitMode::RadixNvme;
            out.matched_tokens = static_cast<uint32_t>(info.tokens.size());
            out.restored_state = true;
            out.restored_kv = true;
            out.miss_reason = "none";
            diag_.last_mode = out.mode;
            diag_.last_miss_reason = "none";
            ++diag_.nvme_hits;
            radix_.record_hit(out.matched_tokens);
            return true;
        }
    }

    // Case D: Cold miss -> reset live state & advance KV epoch.
    if (ops.reset_live && !ops.reset_live(ops.ctx, err)) {
        return false;
    }
    invalidate_live_kv();
    out.mode = PrefixCacheHitMode::Cold;
    out.matched_tokens = 0u;
    out.miss_reason = live_lcp > 0u ? "prefix_diverged" : "cold";
    diag_.last_mode = out.mode;
    diag_.last_miss_reason = out.miss_reason;
    ++diag_.cold_misses;
    radix_.record_miss();
    return true;
}

bool PrefixCacheCoordinator::flush_for_idle_sleep(const PrefixCacheOps* live_ops,
                                                  std::string& err,
                                                  uint32_t* out_flushed_ckpts) {
    if (out_flushed_ckpts) *out_flushed_ckpts = 0u;
    if (!disk_.enabled()) {
        invalidate_live_kv();
        return true;
    }

    uint32_t flushed = 0u;

    // 1. Stream active live leaf directly to NVMe v3 if eligible and not yet superseded on disk.
    if (live_ops != nullptr && live_ops->capture_state != nullptr && live_ops->export_kv_page != nullptr &&
        live_image_spans_.empty() && live_tokens_.size() >= disk_.min_persist_tokens() &&
        !disk_.has_exact_or_longer_descendant(live_tokens_)) {
        std::vector<uint8_t> state_buf;
        std::vector<uint8_t> dflash_buf;
        if (!live_ops->capture_state(live_ops->ctx, state_buf, dflash_buf, err)) {
            return false;
        }
        DiskCheckpointMeta meta{};
        meta.tokens = &live_tokens_;
        meta.pos = static_cast<int32_t>(live_tokens_.size());
        meta.state_bytes = &state_buf;
        meta.dflash_ring_bytes = &dflash_buf;
        meta.kv_pages = pages_for_tokens(static_cast<uint32_t>(live_tokens_.size()));
        meta.kv_page_bytes = cfg_.kv_page_bytes;
        bool saved = false;
        if (!disk_.save_streaming(
                meta,
                [&](uint32_t page_idx, uint8_t* dst, uint64_t pbytes, std::string& perr) {
                    return live_ops->export_kv_page(live_ops->ctx, page_idx, dst, pbytes, perr);
                },
                err, &saved)) {
            return false;
        }
        if (saved) {
            disk_.prune_superseded_ancestors(live_tokens_);
            ++flushed;
        }
    }

    // 2. Flush all materialized RAM leaf checkpoints (collect_leaf_checkpoints skips state_only_live_kv!).
    uint32_t ram_flushed = 0u;
    if (!flush_radix_leaves_to_disk(radix_, disk_, err, &ram_flushed, /*prune_superseded_ancestors=*/true)) {
        return false;
    }
    flushed += ram_flushed;

    // 3. Invalidate volatile live-KV anchors since idle-sleep tears down live VRAM KV.
    invalidate_live_kv();
    ++diag_.idle_sleep_flushes;
    if (out_flushed_ckpts) *out_flushed_ckpts = flushed;
    return true;
}

RadixCacheStats PrefixCacheCoordinator::stats() const {
    RadixCacheStats st = radix_.stats();
    disk_.fill_stats(st);
    return st;
}

PrefixCoordinatorDiagnostics PrefixCacheCoordinator::diagnostics() const {
    PrefixCoordinatorDiagnostics d = diag_;
    d.gdp_only_anchors = radix_.count_state_only_anchors();
    d.live_kv_epoch = live_kv_epoch_;
    return d;
}

}  // namespace extensa::kit
