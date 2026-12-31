#include "extensa/models/mistral5/engine_cache.hpp"

#include <utility>

namespace extensa::models::mistral5 {

bool Mistral5CacheAdapter::configure(const Mistral5CacheConfig& cfg,
                                     Mistral5KvPager* pager,
                                     const Mistral5StateOps& state_ops,
                                     std::string& err,
                                     DiskPrefixCache::FreeSpaceFn free_space_fn) {
    close();
    if (pager == nullptr) {
        err = "Mistral5CacheAdapter::configure: pager is required";
        return false;
    }
    cfg_ = cfg;
    pager_ = pager;
    state_ops_ = state_ops;

    mtp_in_pages_ = cfg_.include_mtp_in_pages && pager_->mtp_enabled();
    const uint64_t packed_bytes = pager_->packed_page_bytes(mtp_in_pages_);
    kv_mode_ = encode_mistral5_kv_mode(pager_->main_layout(), mtp_in_pages_,
                                       pager_->mtp_fp8_kv(), cfg_.gdp_state_fp16);

    kit::PrefixCacheCoordinatorConfig ccfg{};
    ccfg.ram_budget_bytes = cfg_.ram_budget_bytes;
    ccfg.max_ram_checkpoints = cfg_.max_ram_checkpoints;
    ccfg.max_turn_anchors = cfg_.max_turn_anchors;
    ccfg.kv_page_tokens = Mistral5KvPager::kPageTokens;
    ccfg.kv_page_bytes = packed_bytes;
    ccfg.state_bytes = cfg_.gdp_state_bytes;
    ccfg.dflash_ring_bytes = cfg_.dflash_ring_bytes;
    ccfg.min_materialize_tokens = cfg_.min_materialize_tokens;

    DiskPrefixCacheContext dctx{};
    dctx.model_fingerprint = cfg_.model_fingerprint;
    dctx.kv_mode = kv_mode_;
    dctx.state_bytes = cfg_.gdp_state_bytes;
    dctx.kv_page_bytes = packed_bytes;
    dctx.dflash_ring_bytes = cfg_.dflash_ring_bytes;
    dctx.check_dflash_bytes = true;

    return coord_.configure(ccfg, cfg_.disk_opts, dctx, err, std::move(free_space_fn));
}

void Mistral5CacheAdapter::close() {
    coord_.close();
    pager_ = nullptr;
    state_ops_ = {};
    kv_mode_ = 0u;
    mtp_in_pages_ = false;
}

bool Mistral5CacheAdapter::clear(bool clear_disk, std::string* err) {
    return coord_.clear(clear_disk, err);
}

void Mistral5CacheAdapter::invalidate_live_kv() {
    coord_.invalidate_live_kv();
}

void Mistral5CacheAdapter::note_live_history(const std::vector<int32_t>& history) {
    coord_.note_live_history(history);
}

kit::PrefixCacheOps Mistral5CacheAdapter::make_ops() {
    kit::PrefixCacheOps ops{};
    ops.ctx = this;
    ops.capture_state = [](void* raw,
                           std::vector<uint8_t>& out_state,
                           std::vector<uint8_t>& out_dflash,
                           std::string& err) -> bool {
        auto* self = static_cast<Mistral5CacheAdapter*>(raw);
        out_dflash.clear();
        if (self->state_ops_.capture_gdp_state &&
            !self->state_ops_.capture_gdp_state(self->state_ops_.ctx, out_state, err)) {
            return false;
        }
        if (self->state_ops_.capture_dflash_ring &&
            !self->state_ops_.capture_dflash_ring(self->state_ops_.ctx, out_dflash, err)) {
            return false;
        }
        return true;
    };
    ops.restore_state = [](void* raw,
                           const uint8_t* state_data,
                           uint64_t state_bytes,
                           const uint8_t* dflash_data,
                           uint64_t dflash_bytes,
                           int32_t pos,
                           std::string& err) -> bool {
        auto* self = static_cast<Mistral5CacheAdapter*>(raw);
        if (self->state_ops_.restore_gdp_state &&
            !self->state_ops_.restore_gdp_state(self->state_ops_.ctx, state_data, state_bytes, pos, err)) {
            return false;
        }
        if (self->state_ops_.restore_dflash_ring &&
            !self->state_ops_.restore_dflash_ring(self->state_ops_.ctx, dflash_data, dflash_bytes, err)) {
            return false;
        }
        return true;
    };
    ops.export_kv_page = [](void* raw,
                            uint32_t page_idx,
                            uint8_t* dst,
                            uint64_t page_bytes,
                            std::string& err) -> bool {
        auto* self = static_cast<Mistral5CacheAdapter*>(raw);
        if (!self->pager_) return false;
        return self->pager_->export_packed_page(page_idx, dst, page_bytes, err, self->mtp_in_pages_);
    };
    ops.prepare_kv_pages = [](void* raw, uint32_t num_pages, std::string& err) -> bool {
        auto* self = static_cast<Mistral5CacheAdapter*>(raw);
        if (!self->pager_) return false;
        if (!self->pager_->reset(err)) return false;
        return self->pager_->ensure_pages(num_pages, /*written_pages=*/0u, err, /*allow_spill_unwritten=*/true);
    };
    ops.import_kv_page = [](void* raw,
                            uint32_t page_idx,
                            const uint8_t* src,
                            uint64_t page_bytes,
                            std::string& err) -> bool {
        auto* self = static_cast<Mistral5CacheAdapter*>(raw);
        if (!self->pager_) return false;
        return self->pager_->import_packed_page(page_idx, src, page_bytes, err, self->mtp_in_pages_);
    };
    ops.reset_live = [](void* raw, std::string& err) -> bool {
        auto* self = static_cast<Mistral5CacheAdapter*>(raw);
        if (self->pager_ && !self->pager_->reset(err)) return false;
        if (self->state_ops_.reset_live_state) {
            return self->state_ops_.reset_live_state(self->state_ops_.ctx, err);
        }
        return true;
    };
    return ops;
}

bool Mistral5CacheAdapter::capture_turn_anchor(const std::vector<int32_t>& tokens,
                                               std::string& err,
                                               const std::vector<ImageSpanKey>& image_spans) {
    const auto ops = make_ops();
    return coord_.capture_turn_anchor(tokens, ops, err, image_spans);
}

bool Mistral5CacheAdapter::capture_checkpoint(const std::vector<int32_t>& tokens,
                                              CheckpointPinRole role,
                                              std::string& err,
                                              const std::vector<ImageSpanKey>& image_spans) {
    const auto ops = make_ops();
    return coord_.capture_checkpoint(tokens, ops, role, err, image_spans);
}

bool Mistral5CacheAdapter::lookup_and_restore(const std::vector<int32_t>& prompt,
                                              bool allow_exact,
                                              kit::PrefixLookupResult& out,
                                              std::string& err,
                                              const std::vector<ImageSpanKey>& prompt_image_spans,
                                              bool materialize_outgoing_on_diverge) {
    const auto ops = make_ops();
    return coord_.lookup_and_restore(prompt, allow_exact, ops, out, err, prompt_image_spans,
                                     materialize_outgoing_on_diverge);
}

bool Mistral5CacheAdapter::flush_for_idle_sleep(std::string& err, uint32_t* out_flushed_ckpts) {
    const auto ops = make_ops();
    return coord_.flush_for_idle_sleep(&ops, err, out_flushed_ckpts);
}

RadixCacheStats Mistral5CacheAdapter::radix_cache_stats() const {
    return coord_.stats();
}

kit::PrefixCoordinatorDiagnostics Mistral5CacheAdapter::diagnostics() const {
    return coord_.diagnostics();
}

}  // namespace extensa::models::mistral5
