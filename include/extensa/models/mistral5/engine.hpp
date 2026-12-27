#pragma once
#include "extensa/core/io_uring_store.hpp"
#include "extensa/models/mistral5/weights.hpp"
#include "extensa/models/mistral5/mtp.hpp"
#include "extensa/models/mistral5/lora.hpp"
#include "extensa/models/mistral5/ops_gdp.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/ops/cpu_mxfp4.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "extensa/server/engine_iface.hpp"

namespace extensa::models::mistral5 {
struct EngineOptions {
    uint32_t ctx_tokens = 16384;
    uint32_t cache_slots = UINT32_MAX;
    uint32_t chunk_tokens = 64;
    std::optional<DenseQuantMode> dense_mode;
    ExpertStoreOptions expert_store;
    bool bf16_kv = false;
    float min_p = 0;
    std::string lora_dir;
    float lora_scale = 1;
    bool lora_partial = false;
    std::optional<uint32_t> draft_k; // absent: auto, 0: disabled
    float min_draft_prob = 0.75f; // an extra verify row costs about half a decode step
    uint64_t headroom_bytes = 256ull << 20;
    // Resident experts in LRU order: read at init, written on destruction. Empty disables either side.
    std::string warm_profile_in, warm_profile_out;
};

class Mistral5Engine {
  public:
    ~Mistral5Engine();
    bool init(const std::string&, const EngineOptions&, std::string&);
    const Mistral5MemoryPlan& plan() const { return plan_; }
    const Mistral5Config& config() const { return cfg_; }
    uint32_t max_ctx() const { return plan_.ctx_tokens; }
    int32_t current_pos() const { return static_cast<int32_t>(history_.size()); }
    uint32_t active_expert_slots() const { return plan_.expert_cache_slots; }
    // Suffix drafts stay available when the cost gate has switched the MTP layer off.
    bool has_drafter() const { return plan_.mtp_enabled; }
    uint64_t graph_replays() const { return graph_replays_; }
    const server::ServeEngineStats& stats() const { return stats_; }
    RadixCacheStats radix_cache_stats() const { return {}; }
    uint32_t kv_page_tokens() const { return kKvPageTokens; }
    uint32_t kv_vram_cap_pages() const { return plan_.kv_pages; }
    bool reset(std::string&);
    bool reset_state(std::string& err) { return reset(err); }
    bool prefill(std::span<const int32_t>, std::string&);
    bool prefill_cached(const std::vector<int32_t>&, uint32_t&, std::string&, uint32_t = 0,
                        const std::vector<uint32_t>& = {}, CancelCheck = {}, bool* = nullptr);
    bool forward_token(int32_t, bool, std::string&);
    bool copy_logits_to_host(std::vector<float>&, std::string&);
    bool sample_next(const SamplingParams&, const std::vector<int32_t>&, int32_t&, std::string&,
                     const server::JsonGrammarRunner* = nullptr, server::ToolChoiceRunner* = nullptr);
    bool forward_token_and_sample(int32_t, const SamplingParams&, const std::vector<int32_t>&, int32_t&, std::string&,
                                  const server::JsonGrammarRunner* = nullptr, server::ToolChoiceRunner* = nullptr);
    bool speculative_step(int32_t, uint32_t, const SamplingParams&, const std::vector<int32_t>&, std::vector<int32_t>&,
                          std::string& err, server::JsonGrammarRunner* = nullptr, server::ToolChoiceRunner* = nullptr);

  private:
    friend struct MtpEngineTest;
    struct Matrix {
        uint32_t rows{}, cols{};
        uint16_t* bf{};
        extensa::ops::MxFp8Matrix mx{};
        extensa::ops::Q6Matrix q6{};
    };
    struct Connection {
        float *read{}, *write{}, *retention{}, *norm{};
    };
    struct Block {
        Connection mix, ffn;
        Matrix qkv_gate, decay_beta, wo, wq, wk, wv, iq, ik, w1, w2, down, up;
        float *conv{}, *onorm{}, *alog{}, *dt{}, *state{}, *ring{};
        float *qgamma{}, *qbias{}, *kgamma{}, *kbias{};
        uint16_t *idx_weights{}, *gate{}, *latent_norm{}, *up_exact{};
        float *bias{}, *shortcut{}, *pre_norm{};
        kernels::DsaKvView kv;
        kernels::DsaIdxKvView index;
    };
    bool load_weights(const SafeTensorsArchive&, const WeightMap&, Mistral5LoraAdapter&, std::string&);
    bool init_store(const SafeTensorsArchive&, const std::string&, const EngineOptions&, std::string&);
    uint64_t workspace(uint8_t*);
    bool linear(const Matrix&, const float*, float*, uint32_t, std::string&, void* stream = nullptr);
    bool run(std::span<const int32_t>, bool, std::string&);
    bool mix_gdp(const Block&, uint32_t, std::string&);
    bool mix_dsa(const Block&, uint32_t, uint32_t, std::string&, bool keys_only = false);
    bool mtp_step(int32_t, uint32_t, const float*, MtpStepMode, std::string&);
    bool catchup(std::span<const int32_t>, std::string&, bool drafted = false);
    bool greedy(const float*, uint32_t, std::string&);
    bool mtp_active() const { return plan_.mtp_enabled && !gated_; }
    // Rows of the largest verify window. One route mailbox must hold every row's experts.
    uint32_t window_rows() const {
        return plan_.mtp_enabled ? std::max(drafter_.max_depth() + 1, std::min(kMaxWindow, 63u / cfg_.moe.top_k)) : 1;
    }
    bool can_screen(const SamplingParams&) const;
    bool draft_token(int32_t&, float&, std::string&);
    bool verify(std::span<const int32_t>, const SamplingParams&, const std::vector<int32_t>&, std::vector<int32_t>&,
                std::string&, bool drafted = false);
    bool sample_row(const SamplingParams&, std::span<const int32_t>, uint64_t, int32_t&, std::string&,
                    const server::JsonGrammarRunner* = nullptr, server::ToolChoiceRunner* = nullptr);
    bool shared_ffn(const Block&, uint32_t, std::string&);
    bool route(const Block&, const float*, uint32_t, uint32_t, std::string&);
    bool run_block(size_t, uint32_t, std::string&);
    bool run_graph(size_t, size_t, std::string&);
    bool decode_experts(uint32_t, std::string&);
    bool queue_experts(const Block&, const float*, uint32_t, uint32_t, std::string&);
    bool serve_routes(size_t, bool, std::string&);
    void abort_routes();
    bool upload_slots(std::string&);
    bool finish_sync(std::string&);
    bool grouped_experts(uint32_t, uint32_t, std::string&);
    bool stage_slots(uint32_t, void*, std::string&);
    std::vector<uint32_t> initial_hot_set(uint32_t num_slots, uint32_t layers, const std::string& profile) const;
    void save_warm_profile() const;
    void lru_touch(uint32_t);
    void plan_swap(uint32_t);
    bool run_swaps(uint32_t, uint32_t, void*, std::string&);
    bool finish_moe(const Block&, uint32_t, std::string&);
    bool prefill_tokens(std::span<const int32_t>, std::string&, CancelCheck = {}, bool* = nullptr);
    uint64_t bulk_bytes(uint32_t);
    uint32_t bulk_slots(uint32_t);
    bool lend_slots(uint32_t, std::string&);
    bool reclaim_slots(std::string&);
    bool run_bulk(std::span<const int32_t>, std::string&, CancelCheck, bool*);
    bool bulk_block(size_t, uint32_t, std::string&);
    bool bulk_gdp(const Block&, uint32_t, std::string&);
    bool bulk_experts(uint32_t, uint32_t, std::string&);

    Mistral5Config cfg_;
    Mistral5MemoryPlan plan_;
    server::ServeEngineStats stats_;
    kernels::GdpParams g_;
    extensa::ops::MxFp4ExpertLayout layout_;
    VramArena arena_, cache_;
    PinnedArena host_, io_buffer_;
    IoUringStore io_;
    extensa::ops::CpuMxfp4Pool cpu_;
    extensa::ops::BlasContext blas_;
    void *stream_{}, *moe_aux_stream_{}, *copy_stream_{}, *evict_stream_{}, *ready_{}, *done_{}, *copied_{}, *evicted_{};
    bool serial_{}, dma_{}, cpu_pending_{}, logits_valid_{};
    float min_p_{};
    uint32_t chunk_{};
    std::vector<Block> blocks_;
    std::vector<uint16_t> embedding_, input_;
    std::vector<int32_t> history_, order_, ids_;
    std::vector<float> logits_, weights_, host_x_, partial_, miss_weights_;
    std::vector<const uint8_t*> slots_, table_, misses_;
    std::vector<uint32_t> cold_, cold_index_;
    std::vector<uint8_t> missing_;
    std::vector<IoReadReq> requests_;
    // Runtime VRAM expert cache. A miss lands in a spare VRAM slot and becomes resident; the least recently
    // used expert's slot becomes the next spare. When host RAM holds only the cold experts, the victim is
    // written back to a spare host slot in the opposite PCIe direction.
    struct Swap {
        const uint8_t* src{};       // pinned host payload of the missing expert
        uint8_t* dst{};             // spare VRAM slot it becomes resident in
        const uint8_t* victim{};    // evicted VRAM slot, null when host RAM already holds a copy
        uint8_t* writeback{};       // spare host slot receiving the victim
    };
    bool lru_{};
    // GPU-resolved decode routing. Each layer's resolve kernel posts its expert IDs to a mapped mailbox and
    // continues on its own when all are resident. The host replays the mailboxes in layer order, so the LRU sees
    // the same sequence as a per-layer sync would, and touches the GPU only for misses.
    // A missing expert stalls the GPU in that layer, so no later layer can be reading the victim.
    static constexpr size_t kMaxQueuedRoutes = 12; // keeps queued launches far below the driver's queue depth
    bool gpu_route_{}, slots_dirty_{true}, capturing_{};
    const uint8_t** dev_slots_{};
    uint32_t *mail_{}, *mail_dev_{};       // block 0 = abort and timeout flags, block 1 + layer = mailbox
    struct Route {
        uint32_t layer, rows;
    };
    std::vector<Route> routes_queued_;     // MoE layers in launch order
    size_t routes_served_{};
    // CUDA graphs of consecutive GDP blocks, indexed by first block. DSA kernels take the position by value.
    bool graph_{};
    uint64_t graph_replays_{};
    std::vector<void*> graphs_;
    // Bulk prefill runs up to kBulkTokens through one layer at a time, so each cold expert crosses PCIe once per
    // pass. Its workspace is borrowed from a contiguous run of expert cache slots and returned afterwards.
    // Dense layers and mixers still work on kBulkRows at a time.
    static constexpr uint32_t kBulkTokens = 16384, kBulkRows = 2048, kBulkMinTokens = 128;
    static constexpr uint32_t kBulkPairs = 16384;  // pairs per expert launch, at least kBulkTokens
    static constexpr uint32_t kBulkStage = 48;     // cold experts per staging buffer, two buffers
    static constexpr uint32_t kBulkPiece = 32;     // tokens per launched expert entry, keeps popular experts parallel
    static constexpr uint32_t kScoreRows = 256;    // rows of indexer scores held at once
    extensa::ops::MxFp4Path bulk_path_{extensa::ops::MxFp4Path::Auto};
    uint8_t* ws_base_{};
    uint32_t spare_host_base_{};
    uint32_t bulk_n_{}, bulk_max_{}, bulk_wave_{};
    uint8_t* bulk_stage_{};
    kernels::DsaBf16KvRow* kv_ws_{};  // BF16 copy of one layer's KV for tensor-core attention, bulk passes only
    void *bulk_ready_[2]{}, *bulk_done_[2]{};
    // The GDP scan is sequential and leaves most of the GPU idle, so it gets its own stream. The main stream prepares
    // the next rows meanwhile, which needs a second set of scan inputs.
    void *scan_stream_{}, *scan_ready_[2]{}, *scan_done_[2]{};
    struct GdpRows {
        float *qkv{}, *conv{}, *out{};
        void* wy{};
    } gdp_rows_[2];
    PinnedArena bulk_host_;
    std::vector<uint32_t> lent_, lent_host_;  // expert per borrowed slot, expert whose copy each host slot holds
    uint8_t* lent_base_{};
    std::string warm_profile_out_;
    uint32_t spare_cursor_{};
    std::vector<uint8_t*> spare_vram_;
    std::vector<uint32_t> spare_host_, victims_, lru_next_, lru_prev_;
    std::vector<Swap> swaps_;
    // Decode attention is split along the KV rows once there are enough of them to share out.
    static constexpr uint32_t kDsaSplits = 16, kDsaSplitMinPos = 256;
    // Single rows this long select their KV entries with the tiled kernels.
    static constexpr uint32_t kTiledSelectMinSeq = 8192;
    void* select_{};
    uint8_t *io_base_{}, *stage_{};
    Matrix head_, mtp_linear_;
    Block mtp_;
    Mistral5MtpDrafter drafter_;
    static constexpr uint32_t kDraftTopK = 16, kMaxWindow = 6, kGateRounds = 16;
    SuffixDrafter suffix_;
    void *residual_blas_{}, *draft_topk_{};
    bool verifying_{}, gated_{}, automatic_{}, expand_up_{};
    uint32_t verify_layer_{}, timed_rounds_{};
    MtpSpecCost cost_;
    double emitted_{};
    std::vector<int32_t> recent_;
    float *norm_e_{}, *norm_h_{}, *mtp_norm_{}, *concat_{}, *residual_{}, *draft_hidden_{};
    float *last_hidden_{}, *trunk_{}, *verify_qkv_{}, *verify_ab_{}, *shortcut_rows_{}, *shared_rows_{};
    float *readout_{}, *final_norm_{};
    uint16_t *h_{}, *emb_{}, *ws_w_{}, *ws_x_{};
    uint64_t ws_elements_{};
    float *x_{}, *route_x_{}, *delta_{}, *hidden_{}, *q_{}, *k_{}, *v_{}, *out_{}, *conv_{}, *ab_{};
    float *iq_{}, *ik_{}, *norm_{}, *raw_{}, *scaled_{}, *scores_{}, *device_logits_{};
    uint8_t* fp8_{};
    int32_t *selected_{}, *routes_{};
    float *router_{}, *route_w_{}, *latent_{}, *gpu_{}, *cpu_out_{}, *normalized_{};
    const uint8_t **slot_table_{}, **unique_{};
    uint32_t *off_{}, *count_{}, *pair_tok_{}, *num_unique_{};
    float* pair_w_{};
    void *wy_{}, *routing_{}, *experts_{}, *screen_{}, *split_{};
};
} // namespace extensa::models::mistral5
