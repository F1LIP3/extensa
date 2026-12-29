#include "extensa/models/qwen4_moe/decode_graph.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/runtime_config.hpp"

#include <atomic>
#include <cstdio>

namespace extensa::models::qwen4_moe {

namespace {
std::atomic<int> g_decode_graph_override{-1};

int decode_graph_env_mode() {
    if (const auto ov = extensa::env::parse_env_opt_bool("EXTENSA_DECODE_GRAPH"); ov.has_value()) {
        return *ov ? 1 : 0;
    }
    return -1;
}

bool resolve_graph_mode(int env_mode, bool all_vram) {
    const int ov = g_decode_graph_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return env_mode >= 0 ? env_mode != 0 : all_vram;
}

bool enqueue_layer(const LayerPreMoeCallbacks& cbs, bool is_sparse, std::string& err) {
    bool ok = true;
    if (ok && cbs.record_pre_branch) ok = cbs.record_pre_branch(err);
    if (ok && cbs.is_qsa) {
        const auto& branch_fn = is_sparse ? cbs.record_qsa_sparse : cbs.record_qsa_dense;
        if (branch_fn) ok = branch_fn(err);
        if (ok && cbs.record_post_qsa_to_shared) ok = cbs.record_post_qsa_to_shared(err);
    }
    if (ok && cbs.record_moe_hits) ok = cbs.record_moe_hits(err);
    return ok;
}

void warn_capture_fallback(const DecodeGraphKey& key, const std::string& cap_err) {
    std::fprintf(stderr,
                 "[extensa] WARNING: CUDA graph capture/instantiation failed (batch=%u, all_vram=%d): %s. "
                 "Using eager decode for this bucket for the session.\n",
                 key.batch, int(key.all_vram), cap_err.c_str());
}
}  // namespace

bool decode_graph_enabled(bool all_vram) {
    return resolve_graph_mode(decode_graph_env_mode(), all_vram);
}

bool DecodeGraphManager::enabled(bool all_vram) const {
    return resolve_graph_mode(env_mode_, all_vram);
}

void decode_graph_set_override(int mode) {
    g_decode_graph_override.store(mode, std::memory_order_relaxed);
}

bool DecodeGraphManager::init(std::string& err) {
    env_mode_ = decode_graph_env_mode();
    return core_.init(kMaxCachedBuckets, err, kMaxCachedAllVramBuckets);
}

void DecodeGraphManager::invalidate_graphs() {
    core_.invalidate_graphs();
}

void DecodeGraphManager::release() {
    core_.release();
}

bool DecodeGraphManager::update_round_params(const DecodeGraphParams& params, void* stream, std::string& err) {
    return core_.update_params(params, stream, err);
}

bool DecodeGraphManager::run_or_capture_layer_pre_moe(const DecodeGraphKey& key,
                                                      uint32_t layer_idx,
                                                      bool is_sparse_now,
                                                      const LayerPreMoeCallbacks& cbs,
                                                      void* stream,
                                                      std::string& err) {
    if (!is_initialized() || layer_idx >= kNumLayers || key.batch == 0u) {
        err = "DecodeGraphManager::run_or_capture_layer_pre_moe invalid state/layer/batch";
        return false;
    }

    const uint8_t lru_class = key.all_vram ? 1u : 0u;
    const bool use_cond = uses_conditional_nodes();
    const uint32_t variant = (!use_cond && cbs.is_qsa && is_sparse_now) ? 1u : 0u;

    auto eager = [&](std::string& e) -> bool { return enqueue_layer(cbs, is_sparse_now, e); };
    if (!use_cond) {
        return core_.run_or_capture(key, layer_idx, variant, stream, eager, err, lru_class, nullptr,
                                    warn_capture_fallback);
    }

    auto call_opt = [](const LayerPreMoeCallbacks::StepFn& fn, std::string& e) -> bool {
        return fn ? fn(e) : true;
    };
    const uint32_t* b1_cond = cbs.is_qsa ? device_is_sparse_ptr() : nullptr;
    const bool has_hits_branch =
        (cbs.has_conditional_hits && cbs.d_num_unique_hits != nullptr && cbs.record_moe_hits && cbs.record_moe_zero);
    const uint32_t* b2_cond = has_hits_branch ? cbs.d_num_unique_hits : nullptr;

    return core_.run_or_capture_conditional(
        key, layer_idx, 0u, stream,
        [&](std::string& e) { return call_opt(cbs.record_pre_branch, e); },
        b1_cond,
        [&](std::string& e) { return call_opt(cbs.record_qsa_sparse, e); },
        [&](std::string& e) { return call_opt(cbs.record_qsa_dense, e); },
        [&](std::string& e) { return call_opt(cbs.record_post_qsa_to_shared, e); },
        b2_cond,
        [&](std::string& e) { return call_opt(cbs.record_moe_hits, e); },
        [&](std::string& e) { return call_opt(cbs.record_moe_zero, e); },
        eager, err, lru_class, nullptr, warn_capture_fallback);
}

bool DecodeGraphManager::run_or_capture_all_vram_verify(const DecodeGraphKey& key,
                                                        bool is_sparse_now,
                                                        const AllVramLayerCallbacks& cbs,
                                                        void* stream,
                                                        std::string& err) {
    return run_or_capture_all_vram_segment(key, 0u, 0u, kNumLayers, is_sparse_now, cbs, stream, err);
}

bool DecodeGraphManager::run_or_capture_all_vram_segment(const DecodeGraphKey& key,
                                                         uint32_t segment,
                                                         uint32_t layer_begin,
                                                         uint32_t layer_end,
                                                         bool is_sparse_now,
                                                         const AllVramLayerCallbacks& cbs,
                                                         void* stream,
                                                         std::string& err) {
    if (!is_initialized() || key.batch == 0u) {
        err = "DecodeGraphManager::run_or_capture_all_vram_segment not initialized or invalid batch";
        return false;
    }
    EXTENSA_ASSERT(segment < kMaxAllVramSegments);
    EXTENSA_ASSERT(layer_begin < layer_end && layer_end <= kNumLayers);
    EXTENSA_ASSERT(cbs.record_pre_qsa && cbs.record_qsa_body && cbs.record_post_qsa);
    EXTENSA_ASSERT(!(key.dense_only && is_sparse_now));
    const bool with_tail = (layer_end == kNumLayers && key.b1_lmhead_mode != 0u);
    EXTENSA_ASSERT(key.b1_lmhead_mode <= 2u && (key.b1_lmhead_mode == 0u || !key.verify_mode));
    EXTENSA_ASSERT(!with_tail || static_cast<bool>(cbs.record_tail));

    const uint32_t seg_idx = kNumLayers + segment;
    const uint8_t lru_class = key.all_vram ? 1u : 0u;
    uint32_t cached_begin = 0u;
    uint32_t cached_end = 0u;
    if (core_.has_cached_segment(key, seg_idx, cached_begin, cached_end)) {
        EXTENSA_ASSERT(cached_begin == layer_begin && cached_end == layer_end);
    }

    auto enqueue_segment = [&](std::string& e) -> bool {
        bool ok = true;
        for (uint32_t l = layer_begin; l < layer_end && ok; ++l) {
            const bool qsa = cbs.is_qsa_layer ? cbs.is_qsa_layer(l) : false;
            ok = cbs.record_pre_qsa(l, e);
            if (ok && qsa) ok = cbs.record_qsa_body(l, is_sparse_now, e);
            if (ok) ok = cbs.record_post_qsa(l, e);
        }
        if (ok && with_tail) ok = cbs.record_tail(e);
        return ok;
    };

    const uint32_t variant = is_sparse_now ? 1u : 0u;
    const bool ok = core_.run_or_capture(key, seg_idx, variant, stream, enqueue_segment, err, lru_class, nullptr,
                                         warn_capture_fallback);
    if (ok && !core_.is_failed(key)) {
        core_.set_segment_meta(key, seg_idx, layer_begin, layer_end);
    }
    return ok;
}

}  // namespace extensa::models::qwen4_moe
