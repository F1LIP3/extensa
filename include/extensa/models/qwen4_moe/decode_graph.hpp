#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// Short text prefill needs spare slots above the complete resident map.
// Keep the streaming/hybrid and diagnostic paths at the original crossover.
constexpr uint32_t gpu_prefill_min_batch(bool resident_scratch, bool large_blackwell) {
    return resident_scratch && large_blackwell ? 16u : 96u;
}

// Wide V=16 greedy verify CUDA Graph policy (EXTENSA_WIDE_VERIFY_GRAPH):
//   0 = legacy eager V=10..16 (and strictly 0 on 8 GB / RTX 5060 / hybrid hosts)
//   1 = default on large Blackwell all_vram: capture/replay linear greedy V=16 graph + snap V in 9..15 -> 8
//   2 = cap greedy SAM/Shadow-SAM/Suffix-cache verify width at 8 (direct A/B vs V=16 graph)
constexpr int wide_verify_graph_mode_active(bool large_blackwell, bool all_vram, int env_val, int override_val) {
    if (!large_blackwell || !all_vram) return 0;
    const int raw = (override_val >= 0) ? override_val : ((env_val >= 0) ? env_val : 1);
    return (raw == 0 || raw == 1 || raw == 2) ? raw : 1;
}
int wide_verify_graph_mode(bool all_vram);
void wide_verify_graph_set_override(int mode);

// Runtime toggle for D3 per-layer pre-MoE CUDA Graphs + all_vram 40L decode/verify graphs.
// Precedence: decode_graph_set_override (>= 0) > EXTENSA_DECODE_GRAPH=0/1 >
//             full_cuda_graph_set_override/EXTENSA_FULL_CUDA_GRAPH=1 > default.
// Default: ON only when the caller passes `all_vram` (every expert VRAM-resident, 24-96 GB GPUs, sm_75+);
// OFF on hybrid CPU/GPU expert GPUs unless explicitly enabled.
// Override: <0 = env/default, 0 = eager, >0 = graph.
bool decode_graph_enabled(bool all_vram = false);
void decode_graph_set_override(int mode);

// Runtime toggle for full-step CUDA Graph capture extensions (EXTENSA_FULL_CUDA_GRAPH):
// in-graph embed+L0 prologue, in-graph B=2..8 verify lm_head tail, device-side rope_delta replay,
// and flat non-conditional hybrid per-layer graphs (B=1 & B=8).
// Precedence: decode_graph=0 (master off) > full_cuda_graph_set_override (>= 0) >
//             EXTENSA_FULL_CUDA_GRAPH=0/1 > default (ON when safe, i.e. all_vram on sm_75+).
bool full_cuda_graph_enabled(bool all_vram = false);
void full_cuda_graph_set_override(int mode);

// Compact 64-byte per-round dynamic parameter block (d_step_meta; updated ONCE per step via a single
// 64 B H2D copy so captured graphs NEVER need recapture as `base_pos`, `seq_len`, or `rope_delta` change!).
struct alignas(64) DecodeGraphParams {
    int32_t base_pos{0};         // Dynamic token position (read by QSA kernels via *d_base_pos)
    uint32_t n_tok{0};           // Active batch / verify window size V
    uint32_t is_sparse{0};       // 0 = dense (base_pos + n_tok <= budget), 1 = sparse (> budget)
    uint32_t has_hits{1};        // 1 = GPU MoE hits active, 0 = skip
    int32_t rope_delta{0};       // Dynamic RoPE delta (read by QSA kernels via *d_rope_delta)
    int32_t seq_len{0};          // Dynamic kv_len / seq_len = base_pos + n_tok
    uint32_t step_seq{0};        // Monotonic step counter
    uint32_t flags{0};           // Reserved per-step flags
    int32_t second_base_pos{0};  // Second eight-row sparse indexer launch for linear V=16
    uint32_t pad[7]{};           // Pad to 64 B (<= 256 B)
};
static_assert(sizeof(DecodeGraphParams) == 64);

// Cache key for a set of 40 per-layer pre-MoE graphs (or a full 40L all_vram verify graph).
struct DecodeGraphKey {
    uint32_t batch{0};
    bool q4_kv{false};
    bool gdn_fp16{true};
    bool fuse_v2{true};
    bool has_drafter{false};
    bool all_vram{false};
    bool pdl_active{false};
    bool use_sm61_q8{false};
    const void* idx_scores_ptr{nullptr};
    const void* stream_ptr{nullptr};
    // Optional extended keying fields (default-initialized for aggregate-init compatibility):
    // distinguishes KV page table bases, B6 null-vs-nonnull verify_gdn_qkv, and Q8 CPU packet mode
    // so pointer/mode changes trigger clean recapture instead of IMA.
    const void* kv_page_ptrs{nullptr};
    const void* idx_page_ptrs{nullptr};
    const void* gdn_verify_qkv_ptr{nullptr};
    bool use_gpu_q8_f16{false};
    // all_vram decode/verify graph shape: verify (immutable GDN/PLE state) vs B=1 decode (in-place writes),
    // the by-value 64 B TreeSpecDesc bytes baked into tree-aware kernels, and the linear Branch-B split.
    bool verify_mode{true};
    // Legacy opt-in: true = capture ONLY the dense QSA body (sparse rounds must run eager). Production all_vram
    // rounds keep this false: branching (tree / branch_split) graphs capture both dense and sparse bodies, since the
    // graph-mode indexer and sparse split-KV attention read *base_pos_dev and bake the tree shape by value.
    bool dense_only{false};
    uint32_t branch_split{0};
    std::array<uint8_t, 64> tree_bytes{};
    // all_vram layout: true = ONE flat 40-layer graph (RAM-resident PLE H2D queued before replay), false = the
    // 2-segment layer 0 | layers 1..39 split around the NVMe PLE wait. Keyed so a mid-session false -> true flip
    // captures a fresh bucket instead of replaying a segment with a different layer range.
    bool single_segment{false};
    // all_vram B=1 decode tail captured after layer 39 (in the segment ending at kNumLayers):
    // 0 = none (verify / prefill / no logits), 1 = final_hc_mixer + full lm_head into d_logits_,
    // 2 = final_hc_mixer + greedy (screened) lm_head argmax into d_argmax_id_.
    uint8_t b1_lmhead_mode{0};
    // all_vram large-Blackwell fused MoE down + shared + 4-stream residual epilogue active in captured graph.
    bool fused_moe_epilogue{false};
    // Large-Blackwell B=1 vector MoE and B=1 plain-decode fusions active in captured graph.
    bool b1_moe_vec{false};
    bool b1_fusions{false};
    bool b1_gdn_recurrent{false};
    bool b1_lmhead_vec{false};
    // CUDA L2 persisting access policy window active in captured graph nodes.
    bool l2_persist_active{false};
    // Full-step CUDA Graph capture extensions (EXTENSA_FULL_CUDA_GRAPH):
    // - full_step_prologue: embed->HC (+ L0 norm) captured inside segment 0 before layer 0.
    // - verify_lmhead_mode: all_vram verify tail captured after layer 39 (0=none, 1=argmax, 2=topk, 3=full logits).
    // - verify_topk_k / verify_out_ptr / verify_out_vals_ptr: verify lm_head tail shape & output targets.
    // - flat_hybrid_graph: hybrid per-layer graph captured flat (no nested conditional child-graph overhead).
    bool full_step_prologue{false};
    uint8_t verify_lmhead_mode{0};
    uint16_t verify_topk_k{0};
    const void* verify_out_ptr{nullptr};
    const void* verify_out_vals_ptr{nullptr};
    bool flat_hybrid_graph{false};
    // Sparse graph indexer dispatch mode: true when graph-mode multi-CTA GVR is selected
    // (always true on large Blackwell; flips at base_pos >= 16384 on smaller GPUs).
    bool sparse_idx_gvr{false};

    bool operator==(const DecodeGraphKey& o) const {
        return batch == o.batch && q4_kv == o.q4_kv && gdn_fp16 == o.gdn_fp16 &&
               fuse_v2 == o.fuse_v2 && has_drafter == o.has_drafter && all_vram == o.all_vram &&
               pdl_active == o.pdl_active &&
               use_sm61_q8 == o.use_sm61_q8 && idx_scores_ptr == o.idx_scores_ptr &&
               stream_ptr == o.stream_ptr && kv_page_ptrs == o.kv_page_ptrs &&
               idx_page_ptrs == o.idx_page_ptrs && gdn_verify_qkv_ptr == o.gdn_verify_qkv_ptr &&
               use_gpu_q8_f16 == o.use_gpu_q8_f16 && verify_mode == o.verify_mode &&
               dense_only == o.dense_only && branch_split == o.branch_split && tree_bytes == o.tree_bytes &&
               single_segment == o.single_segment && b1_lmhead_mode == o.b1_lmhead_mode &&
               fused_moe_epilogue == o.fused_moe_epilogue &&
               b1_moe_vec == o.b1_moe_vec && b1_fusions == o.b1_fusions &&
               b1_gdn_recurrent == o.b1_gdn_recurrent && b1_lmhead_vec == o.b1_lmhead_vec &&
               l2_persist_active == o.l2_persist_active &&
               full_step_prologue == o.full_step_prologue &&
               verify_lmhead_mode == o.verify_lmhead_mode &&
               verify_topk_k == o.verify_topk_k &&
               verify_out_ptr == o.verify_out_ptr &&
               verify_out_vals_ptr == o.verify_out_vals_ptr &&
               flat_hybrid_graph == o.flat_hybrid_graph &&
               sparse_idx_gvr == o.sparse_idx_gvr;
    }
};

// Structured capture callbacks for one layer's pre-MoE execution segment.
// Allows DecodeGraphManager to insert CUDA 12.8+ IF conditional nodes (QSA dense/sparse and
// MoE hits > 0) cleanly without duplicating model kernel dispatch logic.
struct LayerPreMoeCallbacks {
    using StepFn = std::function<bool(std::string&)>;

    bool is_qsa{false};
    bool has_conditional_hits{false};
    // When true, capture a flat single-level linear graph (separate dense/sparse slots, zero nested
    // CUDA 12.8+ conditional child-graph overhead; requires record_moe_hits to handle *d_num_unique_hits == 0).
    bool prefer_flat_linear{false};
    const uint32_t* d_num_unique_hits{nullptr};

    // Non-QSA (GDN) layers: record_pre_branch holds everything up to router D2H + ev_router_ + shared_expert.
    // QSA layers: record_pre_branch holds pre-attention up through qsa_indexer_append_k_window;
    //             record_qsa_dense / record_qsa_sparse hold the two attention branches;
    //             record_post_qsa_to_shared holds qsa_o + MLP HC + router + D2H + ev_router_ + shared_expert.
    StepFn record_pre_branch;
    StepFn record_qsa_dense;
    StepFn record_qsa_sparse;
    StepFn record_post_qsa_to_shared;
    StepFn record_moe_hits;
    StepFn record_moe_zero;
};

// Manages per-layer pre-MoE CUDA Graphs (40 graphs per cached hybrid bucket) plus all_vram multi-layer
// decode/verify graph segments for 24-96 GB GPUs (layer 0 | layers 1..39 split around the PLE wait, or one flat
// 40-layer graph when PLE is RAM-resident; see DecodeGraphKey::single_segment).
// Properly destroys all graph handles on release() (--idle-sleep teardown/wake safe!).
class DecodeGraphManager {
public:
    static constexpr uint32_t kNumLayers = Qwen4A3BShape::kNumLayers;
    static constexpr uint32_t kWideVerifyBatch = 16u;
    static constexpr bool wide_verify_eligible(uint32_t batch, bool large_all_vram,
                                               bool linear_greedy, bool ram_ple, uint64_t free_bytes) {
        return batch == kWideVerifyBatch && large_all_vram && linear_greedy && ram_ple &&
               free_bytes >= (2ull << 30);
    }
    // Hybrid per-layer buckets: covers Causal Verify Trimming widths V=1..8 (+ dense/sparse variants)
    // without LRU thrashing (~8 MiB max driver metadata).
    static constexpr size_t kMaxCachedBuckets = 16u;
    // all_vram buckets (separate LRU class): linear V=1..8 + tree / branch_split shapes + B=1 decode. Each bucket
    // holds both dense and sparse exec slots, so sparse branching rounds past 2,048 ctx add no buckets.
    static constexpr size_t kMaxCachedAllVramBuckets = 32u;
    // all_vram graph segments per bucket: [0] = layer 0 (pre-PLE) or full 40L, [1] = layers 1..39.
    static constexpr uint32_t kMaxAllVramSegments = 2u;
    // Small pinned host ring prevents host overwrite races across back-to-back async H2D param updates.
    static constexpr size_t kParamRingSlots = 4u;

    DecodeGraphManager() = default;
    ~DecodeGraphManager() { release(); }

    DecodeGraphManager(const DecodeGraphManager&) = delete;
    DecodeGraphManager& operator=(const DecodeGraphManager&) = delete;

    // Allocate the tiny 64 B pinned host + device DecodeGraphParams buffer (outside runtime_vram_).
    bool init(std::string& err);
    // Destroy all cached cudaGraphExec_t handles AND free DecodeGraphParams (safe across --idle-sleep!).
    void release();
    // Destroy all cached cudaGraphExec_t handles while keeping DecodeGraphParams allocated.
    void invalidate_graphs();
    // Call after the reset stream fence. Preserve the narrow and hybrid caches.
    void invalidate_wide_verify();

    bool enabled(bool all_vram) const;
    bool full_enabled(bool all_vram) const;
    bool is_initialized() const { return d_params_ != nullptr && h_params_ != nullptr; }
    bool uses_conditional_nodes() const { return use_conditionals_; }
    DecodeGraphParams* device_params() const { return d_params_; }
    DecodeGraphParams* device_step_meta() const { return d_params_; }
    const int32_t* device_base_pos_ptr() const { return d_params_ ? &d_params_->base_pos : nullptr; }
    const uint32_t* device_n_tok_ptr() const { return d_params_ ? &d_params_->n_tok : nullptr; }
    const uint32_t* device_is_sparse_ptr() const { return d_params_ ? &d_params_->is_sparse : nullptr; }
    const uint32_t* device_has_hits_ptr() const { return d_params_ ? &d_params_->has_hits : nullptr; }
    const int32_t* device_rope_delta_ptr() const { return d_params_ ? &d_params_->rope_delta : nullptr; }
    const int32_t* device_seq_len_ptr() const { return d_params_ ? &d_params_->seq_len : nullptr; }

    // Update dynamic per-round scalars via ONE 64-byte async H2D copy.
    bool update_round_params(const DecodeGraphParams& params, void* stream, std::string& err);

    // Capture (on cache miss) and launch layer `layer_idx`'s pre-MoE CUDA Graph on `stream`.
    // Uses CUDA 12.8+ IF conditional nodes when supported; otherwise caches dense/sparse graphs cleanly.
    bool run_or_capture_layer_pre_moe(const DecodeGraphKey& key,
                                      uint32_t layer_idx,
                                      bool is_sparse_now,
                                      const LayerPreMoeCallbacks& cbs,
                                      void* stream,
                                      std::string& err);

    // Full 40-layer verify graph hook for all_vram (24-96 GB GPUs, 0 host router syncs, 0 D2H copies):
    // `record_all_layers(is_sparse_variant, use_cond_if)` records all 40 layers + combines onto `stream`.
    // When CUDA 12.8+ conditional nodes are supported, builds 1 unified graph with per-QSA-layer IF nodes;
    // otherwise caches dense and sparse 40-layer graphs cleanly.
    struct AllVramLayerCallbacks {
        using LayerFn = std::function<bool(uint32_t layer_idx, std::string&)>;
        using QsaBranchFn = std::function<bool(uint32_t layer_idx, bool sparse, std::string&)>;
        LayerFn record_pre_qsa;      // For layer l: PLE (l==1) + Attn HC + tap + (GDN or QSA prep/append)
        QsaBranchFn record_qsa_body; // For QSA layer l: dense (sparse=false) or sparse (sparse=true) attention
        LayerFn record_post_qsa;     // For layer l: (qsa_o if QSA) + MLP HC + router/plan + shared + MoE + combine
        std::function<bool(uint32_t layer_idx)> is_qsa_layer;
        // Optional pre-layer-0 prologue (embed->HC + L0 norm), recorded only into the segment whose
        // layer_begin == 0 when DecodeGraphKey::full_step_prologue is true (asserted).
        std::function<bool(std::string&)> record_prologue;
        // Optional post-layer-39 tail (final_hc_mixer + lm_head), recorded only into the segment whose
        // layer_end == kNumLayers. Must be set iff b1_lmhead_mode != 0 or verify_lmhead_mode != 0 (asserted).
        std::function<bool(std::string&)> record_tail;
    };
    bool run_or_capture_all_vram_verify(const DecodeGraphKey& key,
                                        bool is_sparse_now,
                                        const AllVramLayerCallbacks& cbs,
                                        void* stream,
                                        std::string& err);
    // Capture (on miss) and launch layers [layer_begin, layer_end) as all_vram graph segment `segment`.
    // A cached segment must always be replayed with the same layer range (asserted).
    bool run_or_capture_all_vram_segment(const DecodeGraphKey& key,
                                         uint32_t segment,
                                         uint32_t layer_begin,
                                         uint32_t layer_end,
                                         bool is_sparse_now,
                                         const AllVramLayerCallbacks& cbs,
                                         void* stream,
                                         std::string& err);

    void set_l2_access_policy(const L2AccessPolicyWindow& window) { l2_window_ = window; }
    const L2AccessPolicyWindow& l2_access_policy() const { return l2_window_; }
    size_t cached_bucket_count() const { return buckets_.size(); }
    uint64_t total_captures() const { return total_captures_; }
    uint64_t total_replays() const { return total_replays_; }
    uint64_t total_evictions() const { return total_evictions_; }
    uint64_t total_l2_policy_nodes() const { return total_l2_policy_nodes_; }

private:
    int env_mode_{-1};
    int full_env_mode_{-1};
    struct LayerSlot {
        void* unified_exec{nullptr};  // Used for GDN layers AND CUDA 12.8+ conditional QSA layers
        void* sparse_exec{nullptr};   // Used for QSA sparse fallback when CUDA < 12.8
    };
    struct AllVramSegment {
        void* unified_exec{nullptr};  // CUDA 12.8+ conditional graph, dense-only graph, or dense fallback
        void* sparse_exec{nullptr};   // Sparse fallback when CUDA < 12.8
        uint32_t layer_begin{0};
        uint32_t layer_end{0};
    };
    struct GraphBucket {
        DecodeGraphKey key{};
        uint64_t last_use{0};
        std::array<LayerSlot, kNumLayers> layers{};
        std::array<AllVramSegment, kMaxAllVramSegments> all_vram{};
    };

    static void destroy_bucket(GraphBucket& b);
    bool eager_only(const DecodeGraphKey& key) const;
    bool recover_capture(GraphBucket* bucket, void* stream, std::string& err);
    GraphBucket* find_bucket(const DecodeGraphKey& key);
    GraphBucket* create_bucket(const DecodeGraphKey& key, void* stream, std::string& err);

    bool capture_layer_conditional(const LayerPreMoeCallbacks& cbs,
                                   void* stream,
                                   void*& out_exec,
                                   std::string& err);
    bool capture_layer_linear(const LayerPreMoeCallbacks& cbs,
                              bool is_sparse,
                              void* stream,
                              void*& out_exec,
                              std::string& err);

    VramArena params_vram_;
    DecodeGraphParams* d_params_{nullptr};
    DecodeGraphParams* h_params_{nullptr};  // kParamRingSlots contiguous 64 B pinned slots
    // Per-slot fence: recorded after each async H2D from h_params_[slot]; synced before the slot is rewritten so
    // the host never overwrites pinned memory a still-queued copy is reading (> kParamRingSlots rounds in flight).
    std::array<void*, kParamRingSlots> param_events_{};
    std::array<bool, kParamRingSlots> param_event_recorded_{};
    uint32_t param_ring_idx_{0};
    bool use_conditionals_{false};
    L2AccessPolicyWindow l2_window_{};
    uint64_t lru_tick_{0};
    uint64_t total_captures_{0};
    uint64_t total_replays_{0};
    uint64_t total_evictions_{0};
    uint64_t total_l2_policy_nodes_{0};
    std::vector<GraphBucket> buckets_;
    std::vector<DecodeGraphKey> failed_keys_;  // Survives LRU eviction and graph invalidation.
};

}  // namespace extensa::models::qwen4_moe
