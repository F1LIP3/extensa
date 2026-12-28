#include "extensa/models/qwen4_moe/decode_graph.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace extensa::models::qwen4_moe {

namespace {
std::atomic<int> g_decode_graph_override{-1};
std::atomic<int> g_full_cuda_graph_override{-1};

int decode_graph_env_mode() {
    const char* env = std::getenv("EXTENSA_DECODE_GRAPH");
    return env && env[0] != '\0' ? int(std::atoi(env) != 0) : -1;
}

int full_cuda_graph_env_mode() {
    const char* env = std::getenv("EXTENSA_FULL_CUDA_GRAPH");
    return env && env[0] != '\0' ? int(std::atoi(env) != 0) : -1;
}

bool resolve_full_mode(int env_mode, int full_env_mode, bool all_vram) {
    // Explicit decode_graph=0 acts as master kill-switch for all decode graphs.
    const int ov = g_decode_graph_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0 && env_mode == 0) return false;
    const int fov = g_full_cuda_graph_override.load(std::memory_order_relaxed);
    if (fov >= 0) return fov != 0;
    if (full_env_mode >= 0) return full_env_mode != 0;
    // Default ON when safe (all_vram on sm_75+; or if decode_graph was explicitly forced on).
    return ov > 0 || env_mode > 0 || all_vram;
}

bool resolve_graph_mode(int env_mode, int full_env_mode, bool all_vram) {
    const int ov = g_decode_graph_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (env_mode >= 0) return env_mode != 0;
    const int fov = g_full_cuda_graph_override.load(std::memory_order_relaxed);
    if (fov > 0) return true;
    if (fov < 0 && full_env_mode > 0) return true;
    return all_vram;
}
}  // namespace

bool decode_graph_enabled(bool all_vram) {
    return resolve_graph_mode(decode_graph_env_mode(), full_cuda_graph_env_mode(), all_vram);
}

bool full_cuda_graph_enabled(bool all_vram) {
    return resolve_full_mode(decode_graph_env_mode(), full_cuda_graph_env_mode(), all_vram);
}

bool DecodeGraphManager::enabled(bool all_vram) const {
    return resolve_graph_mode(env_mode_, full_env_mode_, all_vram);
}

bool DecodeGraphManager::full_enabled(bool all_vram) const {
    return resolve_full_mode(env_mode_, full_env_mode_, all_vram);
}

void decode_graph_set_override(int mode) {
    g_decode_graph_override.store(mode, std::memory_order_relaxed);
}

void full_cuda_graph_set_override(int mode) {
    g_full_cuda_graph_override.store(mode, std::memory_order_relaxed);
}

namespace {
std::atomic<int> g_wide_verify_graph_override{-1};
int wide_verify_graph_env_mode() {
    static const int mode = [] {
        const char* v = std::getenv("EXTENSA_WIDE_VERIFY_GRAPH");
        if (!v || v[0] == '\0') return -1;
        return std::atoi(v);
    }();
    return mode;
}
}  // namespace

int wide_verify_graph_mode(bool all_vram) {
    return wide_verify_graph_mode_active(
        ops::large_blackwell_decode(), all_vram,
        wide_verify_graph_env_mode(),
        g_wide_verify_graph_override.load(std::memory_order_relaxed));
}

void wide_verify_graph_set_override(int mode) {
    g_wide_verify_graph_override.store(mode, std::memory_order_relaxed);
}

bool DecodeGraphManager::init(std::string& err) {
    release();
    env_mode_ = decode_graph_env_mode();
    full_env_mode_ = full_cuda_graph_env_mode();
    if (!params_vram_.init(256ull, err)) {
        return false;
    }
    d_params_ = static_cast<DecodeGraphParams*>(params_vram_.alloc(sizeof(DecodeGraphParams), 64));
    void* hp = nullptr;
    if (!cuda_alloc_pinned_small(hp, sizeof(DecodeGraphParams) * kParamRingSlots, err)) {
        params_vram_.release();
        d_params_ = nullptr;
        return false;
    }
    h_params_ = static_cast<DecodeGraphParams*>(hp);
    for (size_t i = 0; i < kParamRingSlots; ++i) {
        h_params_[i] = DecodeGraphParams{};
    }
    param_ring_idx_ = 0u;
    for (size_t i = 0; i < kParamRingSlots; ++i) {
        if (!cuda_event_create_disable_timing(param_events_[i], err)) {
            release();
            return false;
        }
        param_event_recorded_[i] = false;
    }
    if (!cuda_copy_h2d(d_params_, &h_params_[0], sizeof(DecodeGraphParams), err)) {
        release();
        return false;
    }
    use_conditionals_ = cuda_graph_conditionals_supported();
    // Host-only bucket table: reserve both LRU classes up front so bucket pointers never move mid-round.
    buckets_.reserve(kMaxCachedBuckets + kMaxCachedAllVramBuckets);
    return true;
}

void DecodeGraphManager::destroy_bucket(GraphBucket& b) {
    for (auto& sl : b.layers) {
        cuda_graph_exec_destroy(sl.unified_exec);
        sl.unified_exec = nullptr;
        cuda_graph_exec_destroy(sl.sparse_exec);
        sl.sparse_exec = nullptr;
    }
    for (auto& seg : b.all_vram) {
        cuda_graph_exec_destroy(seg.unified_exec);
        cuda_graph_exec_destroy(seg.sparse_exec);
        seg = AllVramSegment{};
    }
}

bool DecodeGraphManager::eager_only(const DecodeGraphKey& key) const {
    return std::find(failed_keys_.begin(), failed_keys_.end(), key) != failed_keys_.end();
}

bool DecodeGraphManager::recover_capture(GraphBucket* bucket, void* stream, std::string& err) {
    // Never retry a launch failure: the graph may already have modified recurrent state.
    if (!cuda_stream_recover_capture(stream, err)) return false;
    std::fprintf(stderr, "[extensa] WARNING: CUDA graph capture/instantiation failed (batch=%u, all_vram=%d): %s. "
                         "Using eager decode for this bucket for the session.\n",
                 bucket->key.batch, int(bucket->key.all_vram), err.c_str());
    failed_keys_.push_back(bucket->key);
    destroy_bucket(*bucket);
    buckets_.erase(buckets_.begin() + (bucket - buckets_.data()));
    err.clear();
    return true;
}

void DecodeGraphManager::invalidate_wide_verify() {
    for (auto it = buckets_.begin(); it != buckets_.end();) {
        if (it->key.all_vram && it->key.batch == kWideVerifyBatch) {
            destroy_bucket(*it);
            it = buckets_.erase(it);
        } else {
            ++it;
        }
    }
}

void DecodeGraphManager::invalidate_graphs() {
    for (auto& b : buckets_) {
        destroy_bucket(b);
    }
    buckets_.clear();
    lru_tick_ = 0;
}

void DecodeGraphManager::release() {
    invalidate_graphs();
    failed_keys_.clear();
    if (h_params_ != nullptr) {
        cuda_free_pinned_small(h_params_);
        h_params_ = nullptr;
    }
    params_vram_.release();
    d_params_ = nullptr;
    for (size_t i = 0; i < kParamRingSlots; ++i) {
        if (param_events_[i] != nullptr) cuda_event_destroy(param_events_[i]);
        param_events_[i] = nullptr;
        param_event_recorded_[i] = false;
    }
    param_ring_idx_ = 0u;
    use_conditionals_ = false;
    l2_window_ = L2AccessPolicyWindow{};
    total_l2_policy_nodes_ = 0u;
}

bool DecodeGraphManager::update_round_params(const DecodeGraphParams& params, void* stream, std::string& err) {
    if (!is_initialized()) {
        err = "DecodeGraphManager not initialized";
        return false;
    }
    const uint32_t slot = param_ring_idx_;
    param_ring_idx_ = (param_ring_idx_ + 1u) % static_cast<uint32_t>(kParamRingSlots);
    // Fence: the previous async H2D that read this pinned slot must have completed before it is overwritten.
    if (param_event_recorded_[slot] && !cuda_event_sync(param_events_[slot], err)) return false;
    h_params_[slot] = params;
    if (params.n_tok == kWideVerifyBatch) {
        EXTENSA_ASSERT(params.base_pos >= 0 && params.base_pos <= INT32_MAX - 8);
        h_params_[slot].second_base_pos = params.base_pos + 8;
    }
    if (!cuda_copy_h2d_async(d_params_, &h_params_[slot], sizeof(DecodeGraphParams), stream, err)) return false;
    if (!cuda_event_record(param_events_[slot], stream, err)) return false;
    param_event_recorded_[slot] = true;
    return true;
}

DecodeGraphManager::GraphBucket* DecodeGraphManager::find_bucket(const DecodeGraphKey& key) {
    ++lru_tick_;
    for (auto& b : buckets_) {
        if (b.key == key) {
            b.last_use = lru_tick_;
            return &b;
        }
    }
    return nullptr;
}

DecodeGraphManager::GraphBucket* DecodeGraphManager::create_bucket(const DecodeGraphKey& key,
                                                                   void* stream,
                                                                   std::string& err) {
    // Hybrid per-layer and all_vram buckets are separate LRU classes so neither can evict the other.
    const size_t class_cap = key.all_vram ? kMaxCachedAllVramBuckets : kMaxCachedBuckets;
    const size_t class_count = static_cast<size_t>(
        std::count_if(buckets_.begin(), buckets_.end(),
                      [&](const GraphBucket& b) { return b.key.all_vram == key.all_vram; }));
    EXTENSA_ASSERT(class_count <= class_cap);
    if (class_count >= class_cap) {
        // Synchronize stream before destroying an evicted executable graph so no in-flight
        // conditional or multi-layer graph exec is torn down while still executing on GPU.
        if (stream != nullptr && !cuda_stream_sync(stream, err)) {
            return nullptr;
        }
        GraphBucket* victim = nullptr;
        for (auto& b : buckets_) {
            if (b.key.all_vram != key.all_vram) continue;
            if (victim == nullptr || b.last_use < victim->last_use) victim = &b;
        }
        EXTENSA_ASSERT(victim != nullptr);
        destroy_bucket(*victim);
        *victim = GraphBucket{};
        victim->key = key;
        victim->last_use = lru_tick_;
        ++total_evictions_;
        return victim;
    }
    buckets_.push_back(GraphBucket{});
    buckets_.back().key = key;
    buckets_.back().last_use = lru_tick_;
    return &buckets_.back();
}

bool DecodeGraphManager::capture_layer_conditional(const LayerPreMoeCallbacks& cbs,
                                                   void* stream,
                                                   void*& out_exec,
                                                   std::string& err) {
    out_exec = nullptr;

    void* graph = nullptr;
    if (!cuda_graph_create(graph, err)) return false;

    auto cleanup_graph = [&]() {
        cuda_graph_destroy(graph);
        graph = nullptr;
    };

    auto capture_segment = [&](void* target_graph, const LayerPreMoeCallbacks::StepFn& fn) -> bool {
        if (!fn) return true;
        if (!cuda_stream_begin_capture_to_graph(stream, target_graph, err)) return false;
        const bool ok = fn(err);
        std::string end_err;
        const bool end_ok = cuda_stream_end_capture_to_graph(stream, end_err);
        if (!ok) return false;
        if (!end_ok) {
            err = end_err;
            return false;
        }
        return true;
    };

    // 1. Pre-branch segment (PLE if l==1, Attn HC, tap, and either GDN or QSA prep/append)
    if (!capture_segment(graph, cbs.record_pre_branch)) {
        cleanup_graph();
        return false;
    }

    // 2. For QSA layers: CUDA 12.8+ IF/ELSE conditional node branching sparse (is_sparse!=0) vs dense (is_sparse==0)
    if (cbs.is_qsa) {
        void* sparse_graph = nullptr;
        void* dense_graph = nullptr;
        if (!cuda_graph_add_if_node(graph, &d_params_->is_sparse, /*want_else=*/true,
                                    sparse_graph, dense_graph, err)) {
            cleanup_graph();
            return false;
        }
        if (!capture_segment(sparse_graph, cbs.record_qsa_sparse) ||
            !capture_segment(dense_graph, cbs.record_qsa_dense)) {
            cleanup_graph();
            return false;
        }
        if (l2_window_.enabled) {
            uint32_t n_sp = 0u, n_dn = 0u;
            if (!cuda_graph_apply_l2_access_policy(sparse_graph, l2_window_, &n_sp, err) ||
                !cuda_graph_apply_l2_access_policy(dense_graph, l2_window_, &n_dn, err)) {
                cleanup_graph();
                return false;
            }
            total_l2_policy_nodes_ += static_cast<uint64_t>(n_sp + n_dn);
        }
        if (!capture_segment(graph, cbs.record_post_qsa_to_shared)) {
            cleanup_graph();
            return false;
        }
    }

    // 3. Device-planned GPU MoE hits: optional IF/ELSE conditional on (*d_num_unique_hits != 0)
    if (cbs.has_conditional_hits && cbs.d_num_unique_hits != nullptr && cbs.record_moe_hits && cbs.record_moe_zero) {
        void* hits_graph = nullptr;
        void* zero_graph = nullptr;
        if (!cuda_graph_add_if_node(graph, cbs.d_num_unique_hits, /*want_else=*/true,
                                    hits_graph, zero_graph, err)) {
            cleanup_graph();
            return false;
        }
        if (!capture_segment(hits_graph, cbs.record_moe_hits) ||
            !capture_segment(zero_graph, cbs.record_moe_zero)) {
            cleanup_graph();
            return false;
        }
        if (l2_window_.enabled) {
            uint32_t n_h = 0u, n_z = 0u;
            if (!cuda_graph_apply_l2_access_policy(hits_graph, l2_window_, &n_h, err) ||
                !cuda_graph_apply_l2_access_policy(zero_graph, l2_window_, &n_z, err)) {
                cleanup_graph();
                return false;
            }
            total_l2_policy_nodes_ += static_cast<uint64_t>(n_h + n_z);
        }
    } else if (cbs.record_moe_hits) {
        if (!capture_segment(graph, cbs.record_moe_hits)) {
            cleanup_graph();
            return false;
        }
    }

    uint32_t root_l2_nodes = 0u;
    const bool inst_ok = cuda_graph_instantiate(
        graph, out_exec, err, l2_window_.enabled ? &l2_window_ : nullptr, &root_l2_nodes);
    if (inst_ok) total_l2_policy_nodes_ += root_l2_nodes;
    cleanup_graph();
    return inst_ok;
}

static bool enqueue_layer(const LayerPreMoeCallbacks& cbs, bool is_sparse, std::string& err) {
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

bool DecodeGraphManager::capture_layer_linear(const LayerPreMoeCallbacks& cbs,
                                              bool is_sparse,
                                              void* stream,
                                              void*& out_exec,
                                              std::string& err) {
    out_exec = nullptr;
    if (!cuda_stream_begin_capture(stream, err)) return false;

    const bool ok = enqueue_layer(cbs, is_sparse, err);
    std::string end_err;
    void* exec = nullptr;
    uint32_t l2_nodes = 0u;
    const bool end_ok = cuda_stream_end_capture_instantiate(
        stream, exec, end_err, l2_window_.enabled ? &l2_window_ : nullptr, &l2_nodes);
    if (!ok) {
        cuda_graph_exec_destroy(exec);
        return false;
    }
    if (!end_ok) {
        err = end_err;
        return false;
    }
    total_l2_policy_nodes_ += l2_nodes;
    out_exec = exec;
    return true;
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

    if (eager_only(key)) return enqueue_layer(cbs, is_sparse_now, err);
    GraphBucket* bucket = find_bucket(key);
    if (!bucket) bucket = create_bucket(key, stream, err);
    if (bucket == nullptr) return false;
    LayerSlot& slot = bucket->layers[layer_idx];

    const bool use_cond = use_conditionals_ && !cbs.prefer_flat_linear;
    void*& target_exec = (!use_cond && cbs.is_qsa && is_sparse_now) ? slot.sparse_exec : slot.unified_exec;

    if (target_exec == nullptr) {
        if (!cuda_stream_sync(stream, err)) return false;
        const bool cap_ok = use_cond ? capture_layer_conditional(cbs, stream, target_exec, err)
                                     : capture_layer_linear(cbs, is_sparse_now, stream, target_exec, err);
        if (!cap_ok) {
            target_exec = nullptr;
            return recover_capture(bucket, stream, err) && enqueue_layer(cbs, is_sparse_now, err);
        }
        ++total_captures_;
    }

    if (!cuda_graph_launch(target_exec, stream, err)) {
        return false;
    }
    ++total_replays_;
    return true;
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
    // Legacy dense-only keys never contain the sparse QSA body; callers must route their sparse rounds eager.
    EXTENSA_ASSERT(!(key.dense_only && is_sparse_now));
    // Full-step prologue (embed->HC + L0 norm) and lm_head tails are part of the bucket key so cached graphs
    // always match their callbacks.
    const bool with_prologue = (layer_begin == 0u && key.full_step_prologue);
    EXTENSA_ASSERT(!with_prologue || static_cast<bool>(cbs.record_prologue));
    const bool with_b1_tail = (layer_end == kNumLayers && key.b1_lmhead_mode != 0u);
    const bool with_verify_tail = (layer_end == kNumLayers && key.verify_lmhead_mode != 0u);
    const bool with_tail = with_b1_tail || with_verify_tail;
    EXTENSA_ASSERT(key.b1_lmhead_mode <= 2u && (key.b1_lmhead_mode == 0u || !key.verify_mode));
    EXTENSA_ASSERT(key.verify_lmhead_mode <= 3u && (key.verify_lmhead_mode == 0u || key.verify_mode));
    EXTENSA_ASSERT(!(with_b1_tail && with_verify_tail));
    EXTENSA_ASSERT(!with_tail || static_cast<bool>(cbs.record_tail));

    // Execute the same callbacks without capture. Never repeat an earlier segment.
    auto enqueue_segment = [&]() {
        bool ok = true;
        if (with_prologue) ok = cbs.record_prologue(err);
        for (uint32_t l = layer_begin; l < layer_end && ok; ++l) {
            const bool qsa = cbs.is_qsa_layer ? cbs.is_qsa_layer(l) : false;
            ok = cbs.record_pre_qsa(l, err);
            if (ok && qsa) ok = cbs.record_qsa_body(l, is_sparse_now, err);
            if (ok) ok = cbs.record_post_qsa(l, err);
        }
        if (ok && with_tail) ok = cbs.record_tail(err);
        return ok;
    };
    if (eager_only(key)) return enqueue_segment();
    // Dense and sparse graphs share a bucket but capture independently.
    const bool use_cond = false;
    auto select_exec = [&](AllVramSegment& seg) -> void*& {
        return (!use_cond && is_sparse_now) ? seg.sparse_exec : seg.unified_exec;
    };
    GraphBucket* bucket = find_bucket(key);
    if (key.batch > 8u) {
        // Check before allocating an LRU slot. Never pad a shorter verify
        // window or let an ineligible round evict a warm narrow graph.
        TreeSpecDesc tree{};
        static_assert(sizeof(tree) == sizeof(key.tree_bytes));
        std::memcpy(&tree, key.tree_bytes.data(), sizeof(tree));
        const bool linear_greedy = key.verify_mode && key.verify_lmhead_mode == 1u &&
                                   key.branch_split == 0u && !tree.has_branch();
        if (key.batch != kWideVerifyBatch || !key.all_vram || !key.full_step_prologue ||
            !key.single_segment || !linear_greedy || !ops::large_blackwell_decode()) return enqueue_segment();
        if (!bucket || !select_exec(bucket->all_vram[segment])) {
            uint64_t free_bytes = 0, total_bytes = 0;
            std::string query_err;
            if (!query_vram_usage(free_bytes, total_bytes, query_err) ||
                !wide_verify_eligible(key.batch, key.all_vram, linear_greedy, key.single_segment, free_bytes))
                return enqueue_segment();
        }
    }
    if (!bucket) bucket = create_bucket(key, stream, err);
    if (bucket == nullptr) return false;
    AllVramSegment& seg = bucket->all_vram[segment];
    if (seg.unified_exec != nullptr || seg.sparse_exec != nullptr) {
        EXTENSA_ASSERT(seg.layer_begin == layer_begin && seg.layer_end == layer_end);
    }
    seg.layer_begin = layer_begin;
    seg.layer_end = layer_end;

    // Whole-step all_vram segments always know is_sparse_now on the host and
    // already hold separate dense/sparse exec slots; flat single-capture graphs
    // avoid 10x nested CUDA conditional child-graph dispatch overhead (~1 ms/round
    // measured on RTX 5090 Blackwell).
    void*& target_exec = select_exec(seg);

    auto capture = [&]() -> bool {
        if (use_cond) {
            void* graph = nullptr;
            if (!cuda_graph_create(graph, err)) return false;
            auto cleanup = [&]() { cuda_graph_destroy(graph); };
            auto cap = [&](void* tg, const std::function<bool(std::string&)>& fn) -> bool {
                if (!cuda_stream_begin_capture_to_graph(stream, tg, err)) return false;
                const bool ok = fn(err);
                std::string ee;
                const bool eok = cuda_stream_end_capture_to_graph(stream, ee);
                if (!ok) return false;
                if (!eok) { err = ee; return false; }
                return true;
            };

            if (with_prologue && !cap(graph, [&](std::string& e) { return cbs.record_prologue(e); })) {
                cleanup();
                return false;
            }
            for (uint32_t l = layer_begin; l < layer_end; ++l) {
                const bool qsa = cbs.is_qsa_layer ? cbs.is_qsa_layer(l) : false;
                if (!cap(graph, [&](std::string& e) { return cbs.record_pre_qsa(l, e); })) {
                    cleanup();
                    return false;
                }
                if (qsa) {
                    void* sp_g = nullptr;
                    void* dn_g = nullptr;
                    if (!cuda_graph_add_if_node(graph, &d_params_->is_sparse, /*want_else=*/true, sp_g, dn_g, err)) {
                        cleanup();
                        return false;
                    }
                    if (!cap(sp_g, [&](std::string& e) { return cbs.record_qsa_body(l, true, e); }) ||
                        !cap(dn_g, [&](std::string& e) { return cbs.record_qsa_body(l, false, e); })) {
                        cleanup();
                        return false;
                    }
                }
                if (!cap(graph, [&](std::string& e) { return cbs.record_post_qsa(l, e); })) {
                    cleanup();
                    return false;
                }
            }
            if (with_tail && !cap(graph, [&](std::string& e) { return cbs.record_tail(e); })) {
                cleanup();
                return false;
            }
            uint32_t l2_nodes = 0u;
            const bool iok = cuda_graph_instantiate(
                graph, target_exec, err, l2_window_.enabled ? &l2_window_ : nullptr, &l2_nodes);
            if (iok) total_l2_policy_nodes_ += l2_nodes;
            cleanup();
            if (!iok) return false;
        } else {
            if (!cuda_stream_begin_capture(stream, err)) return false;
            const bool ok = enqueue_segment();
            std::string ee;
            void* exec = nullptr;
            uint32_t l2_nodes = 0u;
            const bool eok = cuda_stream_end_capture_instantiate(
                stream, exec, ee, l2_window_.enabled ? &l2_window_ : nullptr, &l2_nodes);
            if (!ok) {
                cuda_graph_exec_destroy(exec);
                return false;
            }
            if (!eok) {
                err = ee;
                return false;
            }
            total_l2_policy_nodes_ += l2_nodes;
            target_exec = exec;
        }
        return true;
    };
    if (target_exec == nullptr) {
        if (!cuda_stream_sync(stream, err)) return false;
        if (!capture()) {
            target_exec = nullptr;
            return recover_capture(bucket, stream, err) && enqueue_segment();
        }
        ++total_captures_;
    }

    if (!cuda_graph_launch(target_exec, stream, err)) return false;
    ++total_replays_;
    return true;
}

}  // namespace extensa::models::qwen4_moe
