#pragma once

#include "extensa/core/memory.hpp"
#include "extensa/kit/spec_cost.hpp"
#include "extensa/models/qwen4_moe/dflash2_ops.hpp"
#include "extensa/models/qwen4_moe/dflash2_types.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace extensa::tokenizer {
class TiktokenTokenizer;
}  // namespace extensa::tokenizer

namespace extensa::models::qwen4_moe {

struct Qwen4Weights;

struct DFlash2Config {
    uint32_t num_hidden_layers{5};
    uint32_t hidden_size{2048};
    uint32_t intermediate_size{6144};
    uint32_t vocab_size{248320};
    uint32_t num_attention_heads{16};
    uint32_t num_key_value_heads{2};
    uint32_t head_dim{128};
    uint32_t sliding_window{2048};
    bool is_causal{true};
    float rms_norm_eps{1e-6f};
    double rope_theta{1e7};

    uint32_t block_size{8};
    int32_t mask_token_id{248077};
    uint32_t conv_kernel_size{2};
    uint32_t conv_group_size{16};
    uint32_t selector_rank{256};
    uint32_t selector_top_k{16};
    float output_multiplier{1.0f};
    bool tree_enabled{false};
    std::vector<uint32_t> target_layer_ids;
};

bool load_dflash2_config(const std::string& dflash_dir, DFlash2Config& out, std::string& err);

struct DFlash2LayerWeights {
    ops::Nvfp4Matrix q;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Q6Matrix kv;        // Fused Q6_32 K+V [512, 2048] (when NVFP4-all inactive)
    ops::Nvfp4Matrix kv_fp4; // Fused NVFP4 (4/6) K+V [512, 2048] (default when shape-eligible)
    ops::Nvfp4Matrix o;      // Four-over-Six NVFP4 [2048, 2048]
    ops::Nvfp4Matrix gate;   // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix up;     // Four-over-Six NVFP4 [6144, 2048]
    ops::Nvfp4Matrix down;   // Four-over-Six NVFP4 [2048, 6144]
    ops::Q6Matrix conv_a;    // Q6_32 [4 * groups, hidden]
    ops::Nvfp4Matrix conv_a_fp4;
    ops::Q6Matrix conv_f;    // Q6_32 [4 * groups, hidden]
    ops::Nvfp4Matrix conv_f_fp4;
    float* input_ln{nullptr};
    float* post_ln{nullptr};
    float* q_norm{nullptr};
    float* k_norm{nullptr};
    float* base_a{nullptr};  // [4, hidden]
    float* base_f{nullptr};  // [4, hidden]
};

using ::extensa::kit::SamSkipController;
using ::extensa::kit::SpecCostModel;

// EXTENSA_DFLASH_PASSES: iterative denoising passes per draft. "1"/"2" force; anything else is auto (0).
uint32_t parse_dflash_passes(const char* value);
// Auto defaults to 1 everywhere (stock MASK-trained drafters regress on pass 2); EXTENSA_DFLASH_PASSES=2 is opt-in.
uint32_t resolve_dflash_passes(uint32_t mode, bool experts_resident);

class DFlash2Drafter {
public:
    void set_experts_resident(bool resident) { experts_resident_ = resident; }
    uint32_t denoise_passes() const { return resolve_dflash_passes(passes_mode_, experts_resident_); }

    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load config.json + model.safetensors from `dflash_dir`.
    bool load(const std::string& dflash_dir, std::string& err);
    void release();

    // Reset sliding-window KV ring (zeroes ring buffer).
    bool reset(void* stream, std::string& err);

    // Return tap slot [0..num_targets-1] if target layer `layer_idx` is tapped, else -1.
    int tap_slot(uint32_t layer_idx) const;

    // Record target taps from HC streams R_dev [batch, 4, hidden] into internal d_taps_ at `slot`.
    bool record_tap(const float* R_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from pre-mixed HC attention input mixed_dev [batch, hidden] into internal d_taps_ at `slot`.
    bool record_tap_mixed(const float* mixed_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    // Record target taps from mixed_dev [batch, hidden] into an external buffer `dst_taps_dev [batch, NT, H]` at `slot`.
    bool record_tap_mixed_to(const float* mixed_dev, float* dst_taps_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);

    // Commit `count` recorded tap rows [0..count-1] (or [0, branch_b_start .. branch_b_start+count-2] when
    // branch_b_start > 0, or arbitrary tree `path_packed` when non-zero) at positions [pos0 .. pos0+count-1].
    bool commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    // Defer commit (1 <= count <= 8) so it fuses into the next draft() cudaGraphExec_t launch!
    // Automatically falls back to immediate commit() when count > 8.
    bool defer_commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                      uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    // Flush any deferred commit before non-draft paths (SAM-skip, checkpoint save, single-token decode).
    bool ring_matches_position(int32_t pos) const {
        return ring_checkpoint_bytes() && (!seq_.pending_commit.count ||
            int64_t(seq_.pending_commit.pos0) + seq_.pending_commit.count == pos);
    }
    bool flush_pending_commit(void* stream, std::string& err);
    bool has_pending_commit() const { return seq_.pending_commit.count > 0u; }
    // Unified spec graph (EXTENSA_UNIFIED_SPEC_GRAPH): the previous round's device-indirect
    // spec-fold accept kernel published this drafter's commit meta + anchor pos + stochastic
    // base_pos directly into the device ctrl slab (d_commit_meta_ / d_anchor_pos_ /
    // d_stoch_params_). arm_unified_reseed() makes the NEXT draft() consume them: fused_commit
    // from the device meta (no host pending_commit roundtrip), no ctrl-slab upload for the
    // device-filled regions, and the anchor embedding row re-seeded on-device by
    // spec_fold_df2_load_anchor_embed_dev instead of the host memcpy + H2D. One-shot: draft()
    // disarms after consumption; overflow rounds (accepted > 8) never arm and keep the unfused
    // commit()/flush_pending_commit path.
    void arm_unified_reseed(int32_t next_anchor) {
        seq_.unified_anchor = next_anchor;
        seq_.unified_reseed_armed = true;
    }
    void disarm_unified_reseed() { seq_.unified_reseed_armed = false; }
    // Engine-managed host mapping of the BF16 embedding table (device-readable rows for the
    // anchor-embed reseed kernel). nullptr = keep the legacy host upload.
    void set_unified_embed_table(const uint16_t* embed_table_mapped_dev) {
        seq_.unified_embed_mapped_dev = embed_table_mapped_dev;
    }
    // device ctrl-slab slots the spec-fold accept kernel publishes into (flags bit 0):
    // DFlashCommitMeta / anchor pos [0]=pos [1]=anchor tok / stochastic base_pos.
    DFlashCommitMeta* unified_commit_meta_dev() const { return d_commit_meta_; }
    int32_t* unified_anchor_pos_dev() const { return d_anchor_pos_; }
    DraftStochParams* unified_stoch_params_dev() const { return d_stoch_params_; }
    // Commit `count` (<= 32) tap rows from an external device buffer `[count, NT, H]` into KV ring.
    bool commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err);

    // Run 8-token parallel draft starting from `anchor_tok` at position `pos`,
    // writing `block_size - 1` (7) speculative draft token IDs to `out_draft`
    // and optional marginal probabilities `exp(cand_lp)` to `out_probs` (for adaptive verify window!).
    // When `draft_temp > 0.0f && out_dists != nullptr`, samples stochastic drafts from the conditional
    // top-16 distribution q(·; T, top_p) using Philox4x32-10 and populates `out_dists[0..B-2]` for
    // exact lossless Leviathan-Chen speculative rejection sampling (min(1, p/q) + max(0, p-q)).
    bool draft(int32_t anchor_tok,
               int32_t pos,
               const Qwen4Weights& target_w,
               float* d_logits_buf,
               void* stream,
               int32_t* out_draft,
               std::string& err,
               float* out_probs = nullptr,
               DraftPosDist* out_dists = nullptr,
               float draft_temp = 0.0f,
               float draft_top_p = 1.0f,
               uint64_t draft_seed = 42ull,
               uint32_t target_top_k = 40u,
               float rep_penalty = 1.0f,
               const int32_t* pen_ids_dev = nullptr,
               const uint32_t* pen_counts_dev = nullptr,
               uint32_t n_pen = 0u,
               float beta_low_h = 0.75f,
               float beta_high_h = 0.85f,
               float fixed_mult = 0.0f,
               bool* out_gpu_stoch_used = nullptr,
               int32_t* out_pos0_alt_tok = nullptr,
               float* out_pos0_alt_prob = nullptr,
               float beta_low_h_p1 = 0.75f,
               float beta_high_h_p1 = 0.85f,
               const DraftTreeConfig* tree_cfg = nullptr,
               TreeSpecDesc* out_tree = nullptr,
               float* out_conf = nullptr,
               float* out_conf_exp = nullptr,
               float top_p_p0_high_h = 0.0f);

    struct StochAltBranch {
        int32_t b0_tok{-1};
        int32_t b1_tok{-1};
        float h0{0.0f};
        float res_mass0{0.0f};
        float top1_nom0{1.0f};
        float b1_prob{0.0f};
    };

    struct GreedyAltBranch {
        int32_t toks[3]{-1, -1, -1};
        float probs[3]{0.0f, 0.0f, 0.0f};
        float sel_probs[3]{0.0f, 0.0f, 0.0f};
        float p0_sel{1.0f};
    };

    const DraftPosDist* draft_dists_dev() const { return d_draft_dists_; }
    const TreeSpecDesc* last_tree_dev() const { return d_out_tree_; }
    const StochAltBranch& last_stoch_alt() const { return last_stoch_alt_; }
    const GreedyAltBranch& last_greedy_alt() const { return last_greedy_alt_; }
    StochBetaController& stoch_beta() { return stoch_beta_; }
    const StochBetaController& stoch_beta() const { return stoch_beta_; }
    float fixed_mult_override() const { return fixed_mult_override_; }
    bool copy_draft_dist_slot(uint32_t dst_slot, uint32_t src_slot, uint32_t count, void* stream, std::string& err);

    ShadowViewSam& shadow_sam() { return shadow_sam_; }
    const ShadowViewSam& shadow_sam() const { return shadow_sam_; }
    void set_shadow_tokenizer(const tokenizer::TiktokenTokenizer* tok) { ext_shadow_tok_ = tok; }
    const tokenizer::TiktokenTokenizer* ensure_shadow_tokenizer(const std::string& model_dir);

    // Online speculative draft-width cost models (separate acceptance EMAs for greedy vs stochastic).
    SpecCostModel& cost_model(bool stochastic) { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    const SpecCostModel& cost_model(bool stochastic) const { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }

    // Adaptive SAM-skip controllers (separate EMAs for greedy vs stochastic decode).
    SamSkipController& sam_skip(bool stochastic) { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    const SamSkipController& sam_skip(bool stochastic) const { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    bool nvfp4_all_active() const { return nvfp4_all_active_; }

    // Save/restore the compact ~10.3 MiB KV ring for server prefix-caching checkpoints.
    bool save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const;
    bool restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err);
    uint64_t ring_checkpoint_bytes() const { return loaded_ ? seq_.ring_total_bytes : 0ull; }

    // 0 = full 248K vocab; otherwise prune draft lm_head to [0..limit) + dynamic 1024-token supplement (64 specials + 1024 context).
    void set_draft_vocab_limit(uint32_t limit);
    uint32_t draft_vocab_limit() const { return draft_vocab_limit_; }
    void reset_supplement();
    void add_supplement_tokens(const int32_t* ids, uint32_t count);
    bool in_supplement(int32_t tok) const;
    uint32_t supplement_count() const { return seq_.supp_count; }
    bool using_gpu_selector() const { return use_gpu_selector_; }

    const DFlash2Config& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    uint32_t block_size() const { return cfg_.block_size; }
    uint32_t num_draft_tokens() const { return cfg_.block_size > 0 ? cfg_.block_size - 1u : 0u; }
    uint64_t vram_bytes() const { return weights_vram_.used() + runtime_vram_.used() + cb_vram_bytes_; }
    bool selector_codebooks_in_vram() const { return d_pred_cb_vram_ != nullptr && d_succ_cb_vram_ != nullptr; }
    double load_sec() const { return load_sec_; }

    static constexpr uint32_t kMaxTapBatch = 32;
    static constexpr uint32_t kSpecialBase = 248044;
    static constexpr uint32_t kSpecialCount = 64;
    static constexpr uint32_t kMaxDynamicSuppTokens = 1024;
    static constexpr uint32_t kMaxSuppTokens = kSpecialCount + kMaxDynamicSuppTokens;  // 1088 (<= kTopkChunk=2048)
    static constexpr uint32_t kDefaultDraftVocabLimit = 40960u;

private:
    struct DraftGraphEntry {
        void* exec{nullptr};
        const void* lm_head{nullptr};
        uint32_t eff_vocab{0};
        const void* logits{nullptr};
        const void* stream{nullptr};
        bool gpu_sel{false};
        bool stochastic{false};
        bool pdl_active{false};
        const void* pen_ids{nullptr};
        const void* pen_counts{nullptr};
        uint32_t k_cand{16u};
        uint32_t row0_k_cand{0u};
        bool fused_commit{false};
        bool tree_mode{false};
    };

    DFlash2Config cfg_{};
    bool loaded_{false};
    bool nvfp4_all_active_{false};
    double load_sec_{0.0};
    uint32_t ring_cap_{2112};

    VramArena weights_vram_;
    VramArena runtime_vram_;

    ops::Q6Matrix fc_;
    ops::Nvfp4Matrix fc_fp4_;
    ops::Q6Matrix sel_h_;
    ops::Nvfp4Matrix sel_h_fp4_;
    float* hidden_norm_{nullptr};
    float* norm_{nullptr};
    std::vector<DFlash2LayerWeights> layers_;

    // Selector codebooks kept in host RAM (0 MiB VRAM!):
    // Prefer GPU-mapped pinned RAM so the GPU lazy selector reads ~60 KB/round directly inside draft_graph_exec_!
    // Falls back gracefully to pageable host vectors + CPU selector on low-RAM machines.
    void* h_pred_cb_mapped_{nullptr};
    void* d_pred_cb_mapped_{nullptr};
    void* h_succ_cb_mapped_{nullptr};
    void* d_succ_cb_mapped_{nullptr};
    bool use_gpu_selector_{false};
    // Large Blackwell (>= 128 SMs) with >= 24 GiB VRAM and >= 4 GiB headroom after the drafter loads: the codebooks
    // are promoted from mapped host RAM into owned device buffers (freed in release()), removing the selector's
    // serial PCIe round-trips. Never used on smaller GPUs; any failure keeps the mapped host path.
    void* d_pred_cb_vram_{nullptr};
    void* d_succ_cb_vram_{nullptr};
    uint64_t cb_vram_bytes_{0};
    void promote_selector_codebooks_to_vram(uint64_t cb_bytes);
    void free_selector_codebook_vram();
    const uint16_t* selector_pred_cb_dev() const {
        return static_cast<const uint16_t*>(d_pred_cb_vram_ ? d_pred_cb_vram_ : d_pred_cb_mapped_);
    }
    const uint16_t* selector_succ_cb_dev() const {
        return static_cast<const uint16_t*>(d_succ_cb_vram_ ? d_succ_cb_vram_ : d_succ_cb_mapped_);
    }
    std::vector<uint16_t> host_pred_cb_;  // Fallback BF16 [vocab, rank]
    std::vector<uint16_t> host_succ_cb_;  // Fallback BF16 [vocab, rank]

    // Per-sequence sliding-window KV ring, deferred commit, unified reseed, and dynamic supplement state.
    // Stored by value (1 slot today; ready for vector<DFlash2SeqState> in v2.0 --concurrency with zero indirection).
    struct DFlash2SeqState {
        bool kv_ring_int8{false};
        uint8_t* d_ring_base{nullptr};
        uint64_t ring_total_bytes{0};
        std::vector<uint16_t*> d_ring_k;      // uint16_t BF16 data when !kv_ring_int8, else int8_t* cast to uint16_t*
        std::vector<uint16_t*> d_ring_v;
        std::vector<uint16_t*> d_ring_k_sc;   // per-(cell, kv_h) FP16 scale when kv_ring_int8, else empty
        std::vector<uint16_t*> d_ring_v_sc;

        DFlashCommitMeta pending_commit{};
        bool unified_reseed_armed{false};
        int32_t unified_anchor{-1};
        const uint16_t* unified_embed_mapped_dev{nullptr};

        std::vector<uint8_t> supp_bitset;
        uint32_t supp_count{0};
        uint32_t supp_ring_cursor{kSpecialCount};
        bool supp_dirty{true};
    };
    DFlash2SeqState seq_{};

    // Device scratch buffers
    float* d_taps_{nullptr};      // [kMaxTapBatch, num_targets * hidden]
    float* d_ctx_raw_{nullptr};   // [kMaxTapBatch, hidden]
    float* d_ctx_{nullptr};       // [kMaxTapBatch, hidden]
    float* d_kvb_{nullptr};       // [kMaxTapBatch, 2 * kv_dim] (fused K+V output)

    uint16_t* d_emb_bf16_{nullptr};  // [block, hidden]
    float* d_x_{nullptr};            // [block, hidden]
    float* d_xn_{nullptr};           // [block, hidden]
    float* d_bh_{nullptr};           // [block, hidden]
    float* d_dyn_{nullptr};          // [block, 4 * groups]
    float* d_q_{nullptr};            // [block, q_dim]
    float* d_qo_{nullptr};           // [block, q_dim]
    float* d_ao_{nullptr};           // [block, q_dim]
    float* d_tmp_{nullptr};          // [block, hidden]
    float* d_gate_{nullptr};         // [block, ff]
    float* d_up_{nullptr};           // [block, ff]
    float* d_mlp_h_{nullptr};        // [block, ff]
    float* d_sel_h_out_{nullptr};    // [block, rank]
    int32_t* d_cand_ids_{nullptr};   // [block, 64]
    float* d_cand_lp_{nullptr};      // [block, 64]
    float* d_cand_lse_{nullptr};     // [block]
    DraftStochParams* d_stoch_params_{nullptr};
    DraftPosDist* d_draft_dists_{nullptr};  // [16]
    DraftTreeConfig* d_tree_cfg_{nullptr};
    TreeSpecDesc* d_out_tree_{nullptr};
    DFlashCommitMeta* d_commit_meta_{nullptr};
    float* d_topk_scratch_{nullptr}; // 2-stage shared-memory topk_logprobs scratch (~160 KB)

    // Small pinned host staging for async D2H/H2D
    void* h_pinned_{nullptr};
    uint16_t* h_emb_{nullptr};
    int32_t* h_cand_ids_{nullptr};
    float* h_cand_lp_{nullptr};
    float* h_cand_lse_{nullptr};
    float* h_sel_h_{nullptr};
    DraftStochParams* h_stoch_params_{nullptr};
    DraftTreeConfig* h_tree_cfg_{nullptr};
    TreeSpecDesc* h_out_tree_{nullptr};
    DFlashCommitMeta* h_commit_meta_{nullptr};
    int32_t* h_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* d_anchor_pos_{nullptr};   // [0]=pos, [1]=anchor_tok
    int32_t* h_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* h_supp_count_{nullptr};  // [1]
    int32_t* d_supp_ids_{nullptr};     // [kMaxSuppTokens]
    uint32_t* d_supp_count_{nullptr};  // [1]
    int32_t* h_out_draft_{nullptr};    // [16] followed by probs[16], conf[16], conf_exp[16] (256 B contiguous)
    float* h_out_probs_{nullptr};      // [16]
    float* h_out_conf_{nullptr};       // [16]
    float* h_out_conf_exp_{nullptr};   // [16]
    int32_t* d_out_draft_{nullptr};    // [16] followed by probs[16], conf[16], conf_exp[16] (256 B contiguous)
    float* d_out_probs_{nullptr};      // [16]
    float* d_out_conf_{nullptr};       // [16]
    float* d_out_conf_exp_{nullptr};   // [16]

    // Cached CUDA Graphs for up to 8 (eff_vocab, selector_mode, pdl) configurations (instant switching, zero recapture!)
    std::vector<DraftGraphEntry> draft_graphs_;
    const void* mask_init_emb_key_{nullptr};
    uint32_t draft_vocab_limit_{kDefaultDraftVocabLimit};  // Pruned [0..40960) + dynamic 1024-token supplement
    float* d_sp_logits_{nullptr};                          // [block, kMaxSuppTokens] dynamic supplement logits scratch

    // Online draft-width cost models & adaptive SAM-skip controllers
    SpecCostModel cost_model_greedy_{};
    SpecCostModel cost_model_stoch_{};
    SamSkipController sam_skip_greedy_{};
    SamSkipController sam_skip_stoch_{};
    StochBetaController stoch_beta_{};
    float fixed_mult_override_{0.0f};
    StochAltBranch last_stoch_alt_{};
    GreedyAltBranch last_greedy_alt_{};

    // Shadow-View SAM + non-owning/lazy tokenizer
    ShadowViewSam shadow_sam_{};
    const tokenizer::TiktokenTokenizer* ext_shadow_tok_{nullptr};
    std::unique_ptr<tokenizer::TiktokenTokenizer> shadow_tok_;
    std::string shadow_tok_dir_;
    bool shadow_tok_tried_{false};
    uint32_t passes_mode_{0};
    bool experts_resident_{true};
    bool in_refine_pass_{false};
};


// CPU rank-256 bilinear candidate path selector (reads ~60 KB from host codebooks in ~20 us).
void dflash2_select_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       uint32_t n_pos,
                                       uint32_t top_k,
                                       uint32_t rank,
                                       int32_t* out_tokens,
                                       float* out_probs = nullptr,
                                       float* out_conf = nullptr,
                                       float* out_conf_exp = nullptr);

// Checked dynamic offsets for DFlash2Drafter's pinned host staging slab (256-byte aligned).
struct DFlash2PinnedLayout {
    uint64_t off_emb{0};
    uint64_t off_cand_ids{0};
    uint64_t off_cand_lp{0};
    uint64_t off_sel_h{0};
    uint64_t off_supp_ids{0};
    uint64_t off_supp_cnt{0};
    uint64_t off_out_slab{0};   // Contiguous 512-byte D2H output slab
    uint64_t off_cand_lse{0};
    uint64_t off_ctrl_slab{0};  // Contiguous 1024-byte H2D control slab
    uint64_t used_bytes{0};
    uint64_t alloc_bytes{0};
};

DFlash2PinnedLayout compute_dflash2_pinned_layout(uint32_t block_size,
                                                  uint32_t hidden_size,
                                                  uint32_t selector_rank,
                                                  uint32_t max_supp_tokens = DFlash2Drafter::kMaxSuppTokens);

// Checked dynamic runtime VRAM arena sizing for DFlash2Drafter (scales cleanly with NT >= 6/7).
struct DFlash2RuntimeLayout {
    uint32_t ring_cap{0};
    uint64_t ring_plane_bytes{0};
    uint64_t scale_plane_bytes{0};
    uint64_t ring_bytes{0};
    uint64_t taps_bytes{0};
    uint64_t used_bytes{0};
    uint64_t cap_bytes{0};
};

// Resolve whether DFlash2 uses an INT8 KV ring vs BF16 KV ring (+5.16 MiB).
// Explicit EXTENSA_DFLASH_KV_INT8 (0/1) wins; auto uses BF16 on >=12 GiB GPUs and follows vram_reclaim on <=8 GiB.
bool resolve_df2_kv_int8(int env_override, bool vram_reclaim, uint64_t total_vram_bytes);

DFlash2RuntimeLayout compute_dflash2_runtime_layout(const DFlash2Config& cfg, bool kv_ring_int8);

// Pulls device-produced stochastic DraftPosDist rows D2H before CPU verification fallback so
// host rejection sampling uses the true draft distribution q(·) instead of zeroed host memory.
bool pull_gpu_draft_dists_for_host_fallback(DraftPosDist* host_out,
                                            const DraftPosDist* dev_in,
                                            uint32_t n_draft_verify,
                                            uint32_t max_rows,
                                            void* stream,
                                            std::string& err);

}  // namespace extensa::models::qwen4_moe
