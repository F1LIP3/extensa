#pragma once
#include <algorithm>
#include <array>
#include <memory>
#include "extensa/core/io_uring_store.hpp"
#include "extensa/kit/cuda_graph_manager.hpp"
#include "extensa/kit/dflash2_drafter.hpp"
#include "extensa/kit/dfly2_drafter.hpp"
#include "extensa/kit/expert_tier_manager.hpp"
#include "extensa/kit/moe_cache.hpp"
#include "extensa/kit/moe_mailbox.hpp"
#include "extensa/kit/spec_cost.hpp"
#include "extensa/kit/spec_lookup.hpp"
#include "extensa/kit/workspace_binder.hpp"
#include "extensa/models/mistral5/engine_cache.hpp"
#include "extensa/models/mistral5/kv_pager.hpp"
#include "extensa/models/mistral5/vision.hpp"
#include "extensa/models/mistral5/weights.hpp"
#include "extensa/models/mistral5/hidden_dump.hpp"
#include "extensa/models/mistral5/mtp.hpp"
#include "extensa/models/mistral5/mtp_fast_draft.hpp"
#include "extensa/models/mistral5/lora.hpp"
#include "extensa/models/mistral5/ops_gdp.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/models/mistral5/ops_doorbell.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/cpu_mxfp4.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "extensa/ops/gemv_moe_mxfp4_decode_tc.hpp"
#include "extensa/ops/gemv_nvfp4.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"
#include "extensa/ops/gemv_q2_lmhead.hpp"
#include "extensa/server/engine_iface.hpp"

namespace extensa::models::mistral5 {

// Explicit live GPU/KV/GDP state lifecycle (mirrors Qwen4Engine::EngineState).
enum class EngineState : uint8_t {
    Uninitialized = 0,
    Clean,     // Live GDP/DSA/KV/drafter state matches history_ exactly
    Mutating,  // Mid-mutation (prefill/forward/verify/restore/reset in progress)
    Dirty,     // Partial/failed/cancelled mutation — MUST reset() before reuse or checkpointing
};

// Nested-safe RAII guard for GPU/KV state mutations. Any early/error return before commit() leaves state Dirty.
class MutationGuard {
  public:
    explicit MutationGuard(EngineState& state, EngineState success_state = EngineState::Clean) noexcept
        : state_(&state), success_state_(success_state), owned_(state != EngineState::Mutating) {
        if (owned_) *state_ = EngineState::Mutating;
    }
    MutationGuard(const MutationGuard&) = delete;
    MutationGuard& operator=(const MutationGuard&) = delete;
    ~MutationGuard() {
        if (state_ != nullptr) *state_ = EngineState::Dirty;
    }

    void commit() noexcept {
        if (state_ != nullptr) {
            if (owned_ && *state_ == EngineState::Mutating) *state_ = success_state_;
            state_ = nullptr;
        }
    }

    void commit_as(EngineState s) noexcept {
        if (state_ != nullptr) {
            if (owned_) *state_ = s;
            state_ = nullptr;
        }
    }

  private:
    EngineState* state_{nullptr};
    EngineState success_state_{EngineState::Clean};
    bool owned_{true};
};

struct EngineOptions {
    uint32_t ctx_tokens = 16384;
    uint32_t cache_slots = UINT32_MAX;
    uint32_t chunk_tokens = 64;
    std::optional<DenseQuantMode> dense_mode;
    ExpertStoreOptions expert_store;
    bool bf16_kv = false;
    bool elastic_kv = true;
    float min_p = 0;
    std::string lora_dir;
    float lora_scale = 1;
    bool lora_partial = false;
    std::optional<uint32_t> draft_k; // absent: auto, 0: disabled
    std::string dflash_dir;
    uint32_t spec_window = 8;
    float min_draft_prob = 0.52f; // tuned for batched verify; overridable via EXTENSA_M5_MIN_DRAFT_PROB
    uint64_t headroom_bytes = 256ull << 20;
    DiskPrefixCacheOptions prefix_cache_opts;
    uint64_t prefix_cache_ram_bytes = 512ull << 20;
    // Resident experts in LRU order: read at init, written on destruction. Empty disables either side.
    std::string warm_profile_in, warm_profile_out;
    // Optional EXTMTP01 hidden-state dump path populated during Mistral 5 prefill.
    std::string dump_last_hidden_path;
};

class Mistral5Engine {
  public:
    Mistral5Engine() {
        dflash2_block_tap_slot_.fill(-1);
        dfly2_block_sel_slot_.fill(-1);
        dfly2_layer_sel_slot_.fill(0u);
    }
    ~Mistral5Engine();
    bool init(const std::string&, const EngineOptions&, std::string&);
    const Mistral5MemoryPlan& plan() const { return plan_; }
    const Mistral5Config& config() const { return cfg_; }
    EngineState engine_state() const noexcept { return engine_state_; }
    uint32_t max_ctx() const { return plan_.ctx_tokens; }
    int32_t current_pos() const { return static_cast<int32_t>(history_.size()); }
    uint32_t active_expert_slots() const { return plan_.expert_cache_slots; }
    bool dflash2_active() const { return dflash2_active_; }
    bool dfly2_active() const { return dfly2_active_; }
    bool three_tier_compact() const { return three_tier_compact_; }
    // Suffix/lookup drafts stay available when MTP/DFlash2/DFly2 are disabled or gated off.
    bool has_drafter() const { return dflash2_active_ || dfly2_active_ || plan_.mtp_enabled || suffix_enabled_; }
    void set_deterministic_prefill(bool enabled) { deterministic_prefill_ = enabled; }
    bool deterministic_prefill() const { return deterministic_prefill_; }
    void set_dump_last_hidden(std::string path) { dump_last_hidden_path_ = std::move(path); }
    extensa::kit::LookupDrafterAdapter& lookup_drafter() { return lookup_drafter_; }
    const extensa::kit::LookupDrafterAdapter& lookup_drafter() const { return lookup_drafter_; }
    extensa::kit::CrossRequestSuffixCache& suffix_cache() { return suffix_cache_; }
    const extensa::kit::CrossRequestSuffixCache& suffix_cache() const { return suffix_cache_; }
    void configure_suffix_cache_persistence(const std::string& path, uint64_t model_fingerprint);
    void flush_suffix_cache();
    int64_t seed_suffix_cache_from_dir(const std::string& dir,
                                       const extensa::tokenizer::TiktokenTokenizer& tokenizer);
    void note_suffix_cache_request_completed();
    // Exact T>0 top-K sampler over descending (id, logit) candidates with exact min_p tail certificate
    // when top_k == 0 && min_p > 0. Returns false when caller must fall back to full-vocab logits.
    static bool sample_topk_candidates(const int32_t* ids,
                                       const float* vals,
                                       uint32_t k,
                                       uint32_t vocab_size,
                                       const SamplingParams& p,
                                       float min_p,
                                       uint64_t seed,
                                       int32_t& out_token);
    // Full-vocab CPU sampler used by sample_row(). Skips sorting when top_p >= 1 and min_p <= 0.
    static bool sample_logits_cpu(std::vector<float>& logits,
                                  std::vector<int32_t>& order,
                                  const SamplingParams& p,
                                  float min_p,
                                  std::span<const int32_t> recent,
                                  uint64_t seed,
                                  int32_t& result,
                                  std::string& err,
                                  const server::JsonGrammarRunner* grammar = nullptr,
                                  server::ToolChoiceRunner* tc = nullptr);
    uint64_t graph_replays() const;
    bool doorbell_graph_active() const noexcept { return doorbell_graph_; }
    uint32_t verify_graph_max_batch() const noexcept { return verify_graph_max_batch_; }
    uint64_t graph_pool_used_bytes() const noexcept { return doorbell_.pool_budget.used_bytes(); }
    uint64_t graph_pool_cap_bytes() const noexcept { return doorbell_.pool_budget.cap_bytes(); }
    const server::ServeEngineStats& stats() const { return stats_; }
    RadixCacheStats radix_cache_stats() const {
        return cache_adapter_active_ ? cache_adapter_.radix_cache_stats() : RadixCacheStats{};
    }
    uint32_t kv_page_tokens() const { return kKvPageTokens; }
    uint32_t kv_vram_cap_pages() const { return kv_pager_active_ ? kv_pager_.hot_vram_window() : plan_.hot_kv_pages; }
    uint32_t kv_spill_pages() const {
        if (!kv_pager_active_) return 0u;
        const auto st = kv_pager_.stats();
        return st.host_kv_pages + st.nvme_kv_pages;
    }
    int32_t live_lcp() const { return live_lcp_; }
    int32_t radix_lcp() const { return radix_lcp_; }
    bool configure_prefix_cache(const DiskPrefixCacheOptions& disk_opts, uint64_t model_fingerprint, std::string& err);
    bool flush_prefix_cache_for_sleep(std::string& err);
    server::CompactPrefixStatus compact_prefix(const std::vector<int32_t>& base_tokens,
                                               const std::vector<int32_t>& suffix_tokens,
                                               CancelCheck cancel,
                                               bool& out_engine_dirty,
                                               std::string& err);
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
    friend struct L1DmaTest;
    struct Matrix {
        uint32_t rows{}, cols{};
        uint16_t* bf{};
        extensa::ops::MxFp8Matrix mx{};
        extensa::ops::Q6Matrix q6{};
        extensa::ops::Q6_256Matrix q6_256{};
        extensa::ops::Nvfp4Matrix nvfp4{};
        extensa::ops::Q2LmheadMatrix q2{};
        bool rht128{false};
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
    bool init_mtp_hot_experts(const SafeTensorsArchive&, std::string&);
    bool fetch_embed_row(int32_t token_id, uint16_t* dst_bf16, std::string& err);
    static bool dflash2_fetch_embed_cb(void* ctx, int32_t token_id, uint16_t* dst_bf16);
    kernels::DsaKvView block_kv_view(const Block& b, uint32_t dsa_index) const noexcept;
    kernels::DsaIdxKvView block_idx_view(const Block& b, uint32_t dsa_index) const noexcept;
    kernels::DsaKvView mtp_kv_view() const noexcept;
    kernels::DsaIdxKvView mtp_idx_view() const noexcept;
    bool ensure_kv_pages_for(uint32_t needed_tokens, std::string& err);
    uint8_t* carve_kv_tail_slots(uint32_t num_slots);
    void reclaim_kv_tail_slots();
    bool capture_gdp_state_host(std::vector<uint8_t>& out_state, std::string& err);
    bool restore_gdp_state_host(const uint8_t* state, uint64_t bytes, int32_t pos, std::string& err);
    bool capture_dflash_ring_host(std::vector<uint8_t>& out_ring, std::string& err);
    bool restore_dflash_ring_host(const uint8_t* data, uint64_t bytes, std::string& err);
    uint64_t workspace(uint8_t*);
    bool ensure_operable_state(std::string& err) const;
    bool linear(const Matrix&, const float*, float*, uint32_t, std::string&, void* stream = nullptr,
                const extensa::ops::Q8_1Vec* x_q8 = nullptr, const float* x_rht = nullptr);
    bool run(std::span<const int32_t>, bool, std::string&);
    bool mix_gdp(const Block&, uint32_t, std::string&);
    bool mix_dsa(const Block&, uint32_t, uint32_t, std::string&, bool keys_only = false);
    bool mtp_step(int32_t, uint32_t, const float*, MtpStepMode, std::string&);
    bool mtp_route_hot_q2_q3(const float* x, std::string& err);
    bool maybe_slide_mtp_kv_ring(uint32_t& pos_in_ring, std::string& err);
    bool catchup(std::span<const int32_t>, std::string&, bool drafted = false, bool exact = false);
    bool greedy(const float*, uint32_t, std::string&);
    bool mtp_active() const { return plan_.mtp_enabled && !gated_; }
    bool verify_enabled() const { return dflash2_active_ || dfly2_active_ || plan_.mtp_enabled || suffix_enabled_; }
    // Rows of the largest verify window. One route mailbox must hold every row's experts.
    uint32_t window_rows() const {
        if (!verify_enabled())
            return 1;
        const uint32_t max_mail_rows =
            cfg_.moe.top_k ? std::max(1u, (extensa::models::mistral5::ops::kRouteMailboxWords - 1u) / cfg_.moe.top_k)
                           : 1u;
        const uint32_t mtp_rows = plan_.mtp_enabled ? drafter_.max_depth() + 1u : 1u;
        const uint32_t dflash_rows =
            (dflash2_active_ && dflash2_)
                ? std::min<uint32_t>(kMaxWindow, std::max<uint32_t>(dflash2_->active_block_size(), spec_window_))
                : 1u;
        const uint32_t dfly_rows =
            (dfly2_active_ && dfly2_)
                ? std::min<uint32_t>(kMaxWindow, std::max<uint32_t>(dfly2_->active_query_width(), spec_window_))
                : 1u;
        const uint32_t lookup_rows = suffix_enabled_ ? std::min(kMaxWindow, max_mail_rows) : 1u;
        return std::max({mtp_rows, dflash_rows, dfly_rows, lookup_rows});
    }
    uint32_t score_rows() const { return max_ctx() > 32768u ? 64u : kScoreRows; }
    bool q2_lmhead_active() const { return head_.q2.codes != nullptr && q2_ws_ != nullptr; }
    bool q2_lmhead_topk(const float*, uint32_t, uint32_t, int32_t*, float*, std::string&);
    bool can_screen(const SamplingParams&) const;
    bool can_gpu_topk_sample(const SamplingParams&) const;
    bool lmhead_topk_unscreened(const float*, uint32_t, uint32_t, int32_t*, float*, std::string&,
                                float min_p_delta);
    void record_suffix_tokens(int32_t anchor, std::span<const int32_t> emitted);
    bool draft_token(int32_t&, float&, std::string&);
    bool verify(std::span<const int32_t>, const SamplingParams&, const std::vector<int32_t>&, std::vector<int32_t>&,
                std::string&, bool drafted = false, bool used_suffix = false);
    bool verify_dflash2(std::span<const int32_t> window, const SamplingParams& p, const std::vector<int32_t>& recent,
                        const extensa::kit::DFlash2DraftOutput& draft_out, uint32_t eff_k,
                        std::vector<int32_t>& out, std::string& err);
    bool verify_dfly2(std::span<const int32_t> window, const SamplingParams& p, const std::vector<int32_t>& recent,
                      const extensa::kit::DFly2DraftOutput& draft_out, uint32_t eff_k,
                      std::vector<int32_t>& out, std::string& err);
    bool record_dflash2_block_tap(size_t block_idx, const float* x_dev, uint32_t n, std::string& err);
    bool record_dflash2_final_tap(const float* trunk_dev, uint32_t n, std::string& err);
    bool sample_row(const SamplingParams&, std::span<const int32_t>, uint64_t, int32_t&, std::string&,
                    const server::JsonGrammarRunner* = nullptr, server::ToolChoiceRunner* = nullptr);
    bool shared_ffn(const Block&, uint32_t, std::string&);
    bool route(const Block&, const float*, uint32_t, uint32_t, std::string&);
    bool route_begin_eager_3tier(const Block&, const float*, uint32_t, uint32_t, std::string&);
    bool route_finish_eager_3tier(uint32_t, uint32_t, std::string&);
    bool route_hybrid_verify(uint32_t base, uint32_t layer, uint32_t n, std::string& err);
    bool ensure_doorbell_and_graphs_init(std::string& err);
    bool queue_doorbell_experts(const Block& b, const float* x, uint32_t layer, uint32_t n, std::string& err);
    bool finish_doorbell_moe(const Block& b, size_t block_idx, uint32_t layer, uint32_t n, std::string& err);
    bool pump_doorbell_layers(size_t begin, size_t end, uint32_t n, uint32_t gen, std::string& err);
    bool launch_tail_promotions_async(void* wait_stream, std::string& err);
    bool drain_pending_promotions(std::string& err);
    kernels::DoorbellAheadArg next_block_ahead_arg(size_t block_idx) const noexcept;
    bool run_tail_promotions(std::string& err);
    bool run_block(size_t, uint32_t, std::string&);
    bool run_graph(size_t, size_t, uint32_t, std::string&);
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
    void plan_swap(uint32_t id) { plan_swap(id, stream_); } // Prefill admission
    void plan_swap(uint32_t id, void* stream);
    bool run_swaps(uint32_t, uint32_t, void*, std::string&);
    bool finish_moe(const Block&, uint32_t, std::string&, size_t block_idx = SIZE_MAX,
                    uint32_t moe_layer = UINT32_MAX);
    bool prefill_tokens(std::span<const int32_t>, std::string&, CancelCheck = {}, bool* = nullptr,
                        bool capture_pre_tail_anchor = false);
    uint32_t bulk_dense_rows() const noexcept { return three_tier_compact_ ? kBulkRows3Tier : kBulkRows; }
    uint64_t bulk_entries_cap(uint32_t max_tokens) const noexcept {
        return uint64_t(cfg_.moe.num_experts) + (uint64_t(max_tokens) * cfg_.moe.top_k) / kBulkPairs + 1ull;
    }
    uint64_t bulk_bytes(uint32_t);
    uint32_t bulk_slots(uint32_t);
    bool lend_slots(uint32_t, std::string&);
    bool reclaim_slots(std::string&);
    bool lend_slots_3tier(uint32_t count, std::string& err);
    bool finish_3tier_bulk_refill(std::string& err);
    struct BulkEmbedOverride {
        const uint16_t* (*get_row)(void* ctx, uint32_t rel_idx){nullptr};
        void* ctx{nullptr};
    };
    struct PrefillSsdStreamer;
    bool run_bulk(std::span<const int32_t>, std::string&, CancelCheck, bool*,
                  const BulkEmbedOverride* embed_override = nullptr);
    struct PreparedMatrix {
        uint32_t rows{}, cols{};
        bool fp8{};
        bool rht128{};
        const uint16_t* bf{};
        const uint8_t* fp8_w{};
        const float* fp8_w_scales{};
        float fp8_alpha{1.0f};
        const Matrix* fallback{};
    };
    enum class PrefillFp8DenseMode : uint8_t { Off = 0, All = 1, QatOnly = 2 };
    bool allow_bulk_fp8(bool is_qat) const {
        return prefill_fp8_dense_ == PrefillFp8DenseMode::All ||
               (prefill_fp8_dense_ == PrefillFp8DenseMode::QatOnly && is_qat);
    }
    bool prepare_bulk_matrix(const Matrix&, bool is_qat, uint64_t& cur, uint64_t cap, PreparedMatrix&, std::string&);
    bool run_prepared(const PreparedMatrix&, const float*, float*, uint32_t, std::string&,
                      const uint8_t* x_fp8 = nullptr, const float* x_sc = nullptr,
                      const uint16_t* x_bf16 = nullptr);
    bool bulk_block(size_t, uint32_t, std::string&);
    bool bulk_gdp(const Block&, uint32_t, std::string&);
    bool bulk_dsa(const Block&, uint32_t, std::string&);
    bool bulk_experts(uint32_t, uint32_t, uint32_t, std::string&, bool routes_copied = false);
    bool dump_last_hidden_rows(std::span<const int32_t>, const float*, uint32_t, std::string&);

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
    void *stream_{}, *moe_aux_stream_{}, *copy_stream_{}, *evict_stream_{}, *ready_{}, *done_{}, *copied_{},
        *evicted_{}, *route_ready_{};
    // Small pre-allocated pinned staging arena (~320 KiB) for eager 3-tier decode D2H/H2D
    // (eliminates ~252 pageable host staging bounces per decode round).
    PinnedArena decode_pin_;
    uint32_t decode_pin_rows_{0u};
    int32_t* pin_ids_{nullptr};
    float* pin_weights_{nullptr};
    float* pin_host_x_{nullptr};
    float* pin_partial_{nullptr};
    const uint8_t** pin_gpu_slots_{nullptr};
    uint32_t* pin_gpu_off_{nullptr};
    uint32_t* pin_gpu_cnt_{nullptr};
    uint32_t* pin_pair_tok_{nullptr};
    uint32_t* pin_pair_pos_{nullptr};
    float* pin_pair_w_{nullptr};
    bool serial_{}, dma_{}, cpu_pending_{}, logits_valid_{}, deterministic_prefill_{}, initialized_{};
    uint64_t cuda_epoch_{0ull};
    EngineState engine_state_{EngineState::Uninitialized};
    // Opt-in hybrid cold-miss execution (EXTENSA_M5_DMA_CPU_MISS): DMA mode keeps its pinned host
    // store and VRAM expert cache, but cold misses are computed on the CPU pool next to GPU hits.
    bool dma_cpu_miss_{};
    // Uncommitted L-1 predictions live outside the cache. Only a true miss can
    // exchange a staged buffer for a FIFO spare, in the original LRU order.
    struct L1Dma {
        static constexpr uint32_t capacity = 6;
        static constexpr bool eligible(bool dma, bool cpu, bool compact) {
            return dma && !cpu && !compact;
        }
        VramArena arena;
        float* input{};
        uint32_t budget{}, count{};
        std::array<uint32_t, capacity> ids{};
        std::array<uint8_t*, capacity> buffers{};
        std::vector<uint32_t> next_block;
        uint64_t issued{}, hits{};

        bool take(uint32_t id, uint8_t*& spare) {
            for (uint32_t i = 0; i < count; ++i) {
                if (ids[i] == id) {
                    std::swap(buffers[i], spare);
                    ids[i] = UINT32_MAX;
                    ++hits;
                    return true;
                }
            }
            return false;
        }
    } l1_;
    bool prefetch_next(uint32_t layer, uint32_t rows, std::string& err);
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
    uint32_t *dev_dummy_mail_{}, *dev_dummy_ctrl_{}; // VRAM-only sink for fully-resident pinned layers
    std::vector<uint8_t> fully_resident_, pinned_slot_; // per-layer and per-expert permanent VRAM pins
    extensa::kit::GpuRouteMailbox mailbox_;
    // CUDA graphs over consecutive blocks (including dynamic-pos dense DSA & hybrid doorbell),
    // managed by kit::CudaGraphManager with bounded per-tier VRAM pool caps (DEAD_ENDS #8 / #39).
    static constexpr uint32_t kVerifyGraphMaxBatch = 32;
    static constexpr uint32_t kMaxGraphSegments = 64;
    static constexpr size_t kMaxGraphBuckets = 32;
    struct GraphKey {
        uint32_t batch{0};
        uint8_t dsa_mode{0};  // 0 = GDP-only, 1 = dense DSA single-split (pos+n <= 256), 2 = dense DSA split-K
        bool verifying{false};
        bool doorbell{false};
        bool operator==(const GraphKey& o) const {
            return batch == o.batch && dsa_mode == o.dsa_mode && verifying == o.verifying &&
                   doorbell == o.doorbell;
        }
    };
    bool graph_{}, verify_graph_{}, dsa_graph_active_{};
    bool doorbell_graph_{false}, doorbell_capturing_{false}, promoted_this_round_{false};
    uint8_t dsa_graph_mode_{0};
    uint32_t verify_graph_max_batch_{8u};
    uint32_t active_doorbell_gen_{0u};
    kernels::DoorbellGraphState doorbell_;
    extensa::kit::CudaGraphManager<GraphKey, extensa::kit::StandardGraphParams, kMaxGraphSegments, 1u> graphs_;
    // Bulk prefill runs up to kBulkTokens (2-tier) or 64K (3-tier) through one layer at a time, so each cold
    // expert crosses PCIe/NVMe once per pass. Dense layers and mixers tile over bulk_dense_rows() (2048 in 2-tier;
    // 512 in 3-tier so 32K-64K single-sweep passes fit comfortably inside 8 GB VRAM while saturating 26 SMs).
    static constexpr uint32_t kBulkTokens = 16384, kBulkRows = 2048, kBulkRows3Tier = 512, kBulkMinTokens = 128;
    static constexpr uint32_t kBulkPairs = 16384;  // pairs per expert launch, at least kBulkTokens
    static constexpr uint32_t kBulkStage = 32;     // cold experts per staging buffer, two buffers
    static constexpr uint32_t kScoreRows = 256;    // rows of indexer scores held at once
    static constexpr uint64_t kBulkBlasWsBytes = 16ull << 20;
    extensa::ops::MxFp4Path bulk_path_{extensa::ops::MxFp4Path::Auto};
    PrefillFp8DenseMode prefill_fp8_dense_{PrefillFp8DenseMode::Off};
    uint8_t* ws_base_{};
    uint32_t spare_host_base_{};
    uint32_t bulk_n_{}, bulk_max_{}, bulk_wave_{};
    uint8_t* bulk_stage_{};
    void* blas_ws_{};
    kernels::DsaBf16KvRow* kv_ws_{};  // VRAM KV gather workspace (FP8 split on sm_80+, BF16 on sm_61/75), bulk passes only
    uint64_t kv_ws_bytes_{0ull};
    PrefillSsdStreamer* bulk_ssd_streamer_{nullptr};
    void *bulk_ready_[2]{}, *bulk_done_[2]{}, *down_done_{};
    // The GDP scan is sequential and leaves most of the GPU idle, so it gets its own stream. The main stream prepares
    // the next rows meanwhile, which needs a second set of scan inputs.
    void *scan_stream_{}, *scan_ready_[2]{}, *scan_done_[2]{};
    struct GdpRows {
        float *qkv{}, *conv{}, *out{};
        void* wy{};
    } gdp_rows_[2];
    PinnedArena bulk_host_;
    extensa::kit::SlotLender lender_;
    std::string warm_profile_out_;
    uint32_t spare_cursor_{};
    std::vector<uint8_t*> spare_vram_;
    std::vector<uint32_t> spare_host_, victims_;
    extensa::kit::LruListPolicy lru_policy_;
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
    MtpAdaptiveDepth adaptive_;
    static constexpr uint32_t kDraftTopK = 16, kSampleTopK = 64, kMaxWindow = 32, kGateRounds = 16;
    static constexpr uint32_t kQ2LmheadMaxBatch = 8, kQ2LmheadMaxCand = 512;
    extensa::kit::LookupDrafterAdapter lookup_drafter_;
    extensa::kit::ShadowViewSam shadow_sam_;
    extensa::kit::SamSkipController sam_skip_greedy_{};
    extensa::kit::SamSkipController sam_skip_stoch_{};
    std::string model_dir_;
    std::shared_ptr<extensa::tokenizer::TiktokenTokenizer> shadow_tok_;
    bool shadow_tok_attempted_{false};
    const extensa::tokenizer::TiktokenTokenizer* ensure_shadow_tokenizer();
    extensa::kit::CrossRequestSuffixCache suffix_cache_{};
    std::string suffix_cache_path_;
    uint32_t suffix_cache_save_interval_{64u};
    std::vector<int32_t> suffix_req_buf_;
    std::vector<int32_t> topk_ids_;
    std::vector<float> topk_vals_;
    void* draft_topk_{};
    bool verifying_{}, gated_{}, automatic_{}, expand_up_{}, suffix_enabled_{}, mtp_anchor_cached_{};
    uint32_t verify_layer_{}, timed_rounds_{}, draft_vocab_rows_{};
    MtpSpecCost cost_;
    double emitted_{};
    std::vector<int32_t> recent_;
    float *gdp_states_base_{}, *gdp_rings_base_{};
    uint64_t gdp_state_stride_{}, gdp_ring_stride_{};
    const float **gdp_conv_ptrs_{}, **gdp_alog_ptrs_{}, **gdp_dt_ptrs_{};
    float *mtp_zero_f32_{};
    float *norm_e_{}, *norm_h_{}, *mtp_norm_{}, *concat_{}, *residual_{}, *draft_hidden_{};
    float *last_hidden_{}, *trunk_{}, *verify_qkv_{}, *verify_ab_{}, *shortcut_rows_{}, *shared_rows_{};
    float *readout_{}, *final_norm_{};
    uint16_t *h_{}, *emb_{}, *ws_w_{}, *ws_x_{};
    uint64_t ws_elements_{}, ws_x_elements_{};
    float* ws_x_sc_{};
    float *x_{}, *route_x_{}, *delta_{}, *hidden_{}, *q_{}, *k_{}, *v_{}, *out_{}, *conv_{}, *ab_{};
    float *iq_{}, *ik_{}, *norm_{}, *raw_{}, *scaled_{}, *scores_{}, *device_logits_{};
    uint8_t* fp8_{};
    int32_t *selected_{}, *routes_{};
    float *router_{}, *route_w_{}, *latent_{}, *gpu_{}, *cpu_out_{}, *normalized_{};
    uint64_t* det_acc_{};
    const uint8_t **slot_table_{}, **unique_{};
    uint32_t *off_{}, *count_{}, *pair_tok_{}, *pair_pos_{}, *num_unique_{};
    float* pair_w_{};
    void *wy_{}, *routing_{}, *experts_{}, *screen_{}, *split_{}, *q2_ws_{}, *x_q8_buf_{}, *route_x_q8_buf_{};
    float *x_rht_{}, *route_x_rht_{}, *bulk_dflash_taps_{};
    uint32_t bulk_dflash_tap_rows_{0u};
    extensa::kit::BlockVerifyResult* d_block_verify_res_{nullptr};

    // Exclusive 3-tier compact RAM arena, cold safetensors reader, and hot-32K embedding cache.
    bool three_tier_compact_{false}, hot_embed_active_{false};
    uint32_t decode_round_id_{0u}, round_ssd_misses_{0u};
    extensa::kit::ExpertTierManager tier_mgr_;
    extensa::kit::SafetensorsColdReader cold_reader_;
    extensa::kit::HotEmbeddingCache hot_embed_;
    std::vector<uint8_t> ram_resident_mask_;
    std::vector<const uint8_t*> cpu_compact_ptrs_;
    std::vector<uint32_t> miss_gids_scratch_, miss_handles_scratch_;
    std::vector<extensa::kit::PromotionMove> promo_moves_;
    std::vector<uint8_t> promo_expand_buf_;
    PinnedArena bulk_compact_stage_;
    PinnedArena bulk_ssd_ring_;
    uint32_t bulk_ssd_ring_slots_{0u};
    bool bulk_ram_topup_full_{false};
    std::vector<uint32_t> prefill_prompt_hits_;
    bool pending_post_ingest_refill_{false};
    uint32_t post_ingest_decode_tokens_{0u};
    std::vector<extensa::kit::PostIngestRefillItem> post_ingest_plan_;

    // Elastic demand-paged KV + unified Radix/NVMe prefix cache adapter.
    bool elastic_kv_{false}, kv_pager_active_{false}, cache_adapter_active_{false};
    int32_t live_lcp_{-1}, radix_lcp_{-1};
    uint64_t model_fingerprint_{0ull};
    DiskPrefixCacheOptions prefix_cache_opts_{};
    uint64_t prefix_cache_ram_bytes_{512ull << 20};
    Mistral5KvPager kv_pager_;
    Mistral5CacheAdapter cache_adapter_;
    uint32_t kv_tail_carved_slots_{0u}, kv_tail_first_slot_{0u};

    // Model-agnostic DFlash2 & 0-KV DFly2 drafters, SSD-aware SpecCostModel, and batched hybrid route plan.
    bool dflash2_active_{false};
    bool dfly2_active_{false};
    uint32_t spec_window_{8u};
    std::unique_ptr<extensa::kit::DFlash2Drafter> dflash2_;
    std::unique_ptr<extensa::kit::DFly2Drafter> dfly2_;
    std::vector<extensa::kit::Mistral5TapPoint> dflash2_taps_;
    std::array<int8_t, 64> dflash2_block_tap_slot_{};
    int8_t dflash2_final_tap_slot_{-1};
    std::array<int8_t, 64> dfly2_block_sel_slot_{};
    std::array<uint8_t, extensa::kit::DFly2TargetKvBinding::kMaxLayers> dfly2_layer_sel_slot_{};
    uint32_t dfly2_num_sel_slots_{0u};
    int32_t* dfly2_sel_work_{nullptr};
    int32_t* dfly2_sel_snap_{nullptr};
    int32_t dfly2_state_pos_{-1};
    size_t dfly2_supp_synced_len_{0u};
    extensa::kit::SpecCostModel spec_cost_greedy_{};
    extensa::kit::SpecCostModel spec_cost_stoch_{};
    HybridVerifyRoutePlan hybrid_route_plan_{};

    // Hot-K quantized MTP experts (Q2_32/Q3_32) and bounded 32K FP8 MTP KV ring.
    bool mtp_hot_quant_active_{false};
    MtpHotExpertPlan mtp_hot_plan_{};
    VramArena mtp_hot_vram_;
    const uint8_t** mtp_hot_slots_dev_{nullptr};
    const uint8_t** mtp_active_ptrs_dev_{nullptr};
    std::vector<const uint8_t*> mtp_hot_slots_host_;
    uint32_t mtp_kv_ring_len_{0u}, mtp_kv_ring_base_pos_{0u};

    std::string dump_last_hidden_path_;
    MtpHiddenWriter hidden_writer_;
    VramArena hidden_dump_scratch_;

  public:
    // Vision, cache-management, and guardrail hooks (implemented in src/models/mistral5/vision.cpp).
    bool init_vision(const std::string& model_dir, std::string& err);
    bool has_vision() const noexcept;
    PixtralVisionStats vision_stats() const;
    Mistral5KvPagerStats kv_pager_stats() const noexcept {
        return kv_pager_active_ ? kv_pager_.stats() : Mistral5KvPagerStats{};
    }
    bool clear_prefix_cache(bool clear_disk = false, std::string* err = nullptr);
    bool apply_guardrails_pressure(const GuardrailDecision& gd, std::string& err);
    bool prefill_multimodal_cached(const std::vector<int32_t>& prompt_ids,
                                   const std::vector<RgbImage>& images,
                                   std::vector<int32_t>& out_expanded_ids,
                                   uint32_t& out_cached_tokens,
                                   std::string& err,
                                   uint32_t sys_prefix_hint = 0u,
                                   CancelCheck cancel = {},
                                   bool* out_cancelled = nullptr);

  private:
    bool host_ram_experts_disabled() const noexcept;
    std::unique_ptr<PixtralVisionEncoder> vision_;
    bool vision_index_cached_{false};
    std::vector<std::string> cached_vision_shards_;
    std::vector<TensorInfo> cached_vision_tensors_;
};
} // namespace extensa::models::mistral5
