#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/kit/cuda_graph_manager.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe {

// Runtime toggle for D3 per-layer pre-MoE CUDA Graphs + all_vram 40L decode/verify graphs.
// Precedence: decode_graph_set_override (>= 0) > EXTENSA_DECODE_GRAPH=0/1 > default.
// Default: ON only when the caller passes `all_vram` (every expert VRAM-resident, 24-96 GB GPUs, sm_75+);
// OFF on hybrid CPU/GPU expert GPUs (8 GB RTX 5060 A/B/B/A regressed, see docs/HISTORY.md).
bool decode_graph_enabled(bool all_vram = false);
void decode_graph_set_override(int mode);

// 64-byte per-round dynamic GPU parameter block (shared POD layout from extensa::kit).
using DecodeGraphParams = ::extensa::kit::StandardGraphParams;
static_assert(sizeof(DecodeGraphParams) == 64u);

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
    const void* kv_page_ptrs{nullptr};
    const void* idx_page_ptrs{nullptr};
    const void* gdn_verify_qkv_ptr{nullptr};
    bool use_gpu_q8_f16{false};
    bool verify_mode{true};
    bool dense_only{false};
    uint32_t branch_split{0};
    std::array<uint8_t, 64> tree_bytes{};
    bool single_segment{false};
    uint8_t b1_lmhead_mode{0};

    bool operator==(const DecodeGraphKey& o) const {
        return batch == o.batch && q4_kv == o.q4_kv && gdn_fp16 == o.gdn_fp16 &&
               fuse_v2 == o.fuse_v2 && has_drafter == o.has_drafter && all_vram == o.all_vram &&
               pdl_active == o.pdl_active &&
               use_sm61_q8 == o.use_sm61_q8 && idx_scores_ptr == o.idx_scores_ptr &&
               stream_ptr == o.stream_ptr && kv_page_ptrs == o.kv_page_ptrs &&
               idx_page_ptrs == o.idx_page_ptrs && gdn_verify_qkv_ptr == o.gdn_verify_qkv_ptr &&
               use_gpu_q8_f16 == o.use_gpu_q8_f16 && verify_mode == o.verify_mode &&
               dense_only == o.dense_only && branch_split == o.branch_split && tree_bytes == o.tree_bytes &&
               single_segment == o.single_segment && b1_lmhead_mode == o.b1_lmhead_mode;
    }
};

// Structured capture callbacks for one layer's pre-MoE execution segment.
struct LayerPreMoeCallbacks {
    using StepFn = std::function<bool(std::string&)>;

    bool is_qsa{false};
    bool has_conditional_hits{false};
    const uint32_t* d_num_unique_hits{nullptr};

    StepFn record_pre_branch;
    StepFn record_qsa_dense;
    StepFn record_qsa_sparse;
    StepFn record_post_qsa_to_shared;
    StepFn record_moe_hits;
    StepFn record_moe_zero;
};

// Thin Qwen4 facade over extensa::kit::CudaGraphManager<DecodeGraphKey, DecodeGraphParams>.
// Segments [0..kNumLayers-1] store hybrid per-layer pre-MoE graphs (LRU class 0, cap 16);
// segments [kNumLayers..kNumLayers+kMaxAllVramSegments-1] store all_vram segments (LRU class 1, cap 32).
class DecodeGraphManager {
public:
    static constexpr uint32_t kNumLayers = Qwen4A3BShape::kNumLayers;
    static constexpr size_t kMaxCachedBuckets = 16u;
    static constexpr size_t kMaxCachedAllVramBuckets = 32u;
    static constexpr uint32_t kMaxAllVramSegments = 2u;
    static constexpr size_t kParamRingSlots = ::extensa::kit::detail::ParamRingBuffer::kSlots;

    using CoreManager =
        ::extensa::kit::CudaGraphManager<DecodeGraphKey, DecodeGraphParams, kNumLayers + kMaxAllVramSegments, 2u>;

    DecodeGraphManager() = default;
    ~DecodeGraphManager() { release(); }

    DecodeGraphManager(const DecodeGraphManager&) = delete;
    DecodeGraphManager& operator=(const DecodeGraphManager&) = delete;

    bool init(std::string& err);
    void release();
    void invalidate_graphs();

    bool enabled(bool all_vram) const;
    bool is_initialized() const { return core_.is_initialized(); }
    bool uses_conditional_nodes() const { return core_.uses_conditional_nodes(); }
    DecodeGraphParams* device_params() const { return core_.device_params(); }
    const int32_t* device_base_pos_ptr() const {
        auto* p = core_.device_params();
        return p ? &p->base_pos : nullptr;
    }
    const uint32_t* device_n_tok_ptr() const {
        auto* p = core_.device_params();
        return p ? &p->n_tok : nullptr;
    }
    const uint32_t* device_is_sparse_ptr() const {
        auto* p = core_.device_params();
        return p ? &p->is_sparse : nullptr;
    }
    const uint32_t* device_has_hits_ptr() const {
        auto* p = core_.device_params();
        return p ? &p->has_hits : nullptr;
    }
    const int32_t* device_rope_delta_ptr() const {
        auto* p = core_.device_params();
        return p ? &p->rope_delta : nullptr;
    }

    bool update_round_params(const DecodeGraphParams& params, void* stream, std::string& err);

    bool run_or_capture_layer_pre_moe(const DecodeGraphKey& key,
                                      uint32_t layer_idx,
                                      bool is_sparse_now,
                                      const LayerPreMoeCallbacks& cbs,
                                      void* stream,
                                      std::string& err);

    struct AllVramLayerCallbacks {
        using LayerFn = std::function<bool(uint32_t layer_idx, std::string&)>;
        using QsaBranchFn = std::function<bool(uint32_t layer_idx, bool sparse, std::string&)>;
        LayerFn record_pre_qsa;
        QsaBranchFn record_qsa_body;
        LayerFn record_post_qsa;
        std::function<bool(uint32_t layer_idx)> is_qsa_layer;
        std::function<bool(std::string&)> record_tail;
    };

    bool run_or_capture_all_vram_verify(const DecodeGraphKey& key,
                                        bool is_sparse_now,
                                        const AllVramLayerCallbacks& cbs,
                                        void* stream,
                                        std::string& err);

    bool run_or_capture_all_vram_segment(const DecodeGraphKey& key,
                                         uint32_t segment,
                                         uint32_t layer_begin,
                                         uint32_t layer_end,
                                         bool is_sparse_now,
                                         const AllVramLayerCallbacks& cbs,
                                         void* stream,
                                         std::string& err);

    // Zero-std::function templated hot-path overload for direct capture/replay of any flat segment.
    template <typename RecordFn>
    bool run_or_capture_flat(const DecodeGraphKey& key,
                             uint32_t segment_idx,
                             uint32_t variant_idx,
                             void* stream,
                             RecordFn&& record_fn,
                             std::string& err) {
        const uint8_t lru_class = key.all_vram ? 1u : 0u;
        return core_.run_or_capture(key, segment_idx, variant_idx, stream,
                                    std::forward<RecordFn>(record_fn), err, lru_class);
    }

    size_t cached_bucket_count() const { return core_.cached_bucket_count(); }
    uint64_t total_captures() const { return core_.total_captures(); }
    uint64_t total_replays() const { return core_.total_replays(); }
    uint64_t total_evictions() const { return core_.total_evictions(); }

private:
    int env_mode_{-1};
    CoreManager core_;
};

}  // namespace extensa::models::qwen4_moe
