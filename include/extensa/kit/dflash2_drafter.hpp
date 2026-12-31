#pragma once

// Model-agnostic DFlash2 speculative drafter + DrafterKind auto-detector (--dflash <dir>).
//
// Supports:
//   - Mistral 5 Nano `tlwu/NemoChonk-Nano-95B-A7B-DFlash2` (5L, H=3072, I=6144, 16Q/2KVx128d,
//     SW=2048, is_causal=true, conv_k=2, conv_g=16, block_size=16, selector_top_k=32, rank=256,
//     rope_theta=10000, taps=[5,21,39,57,72] = DSA blocks {3,12,22,32} x_ + final trunk_).
//   - Mistral 5 Nano `TensorFold/NemoChonk-Nano-95B-A7B-DFlash2` compatibility (conv_k=4,
//     is_causal=false, no_rope_layers=[4], full_attention layer 4, block_readout taps).
//   - Auto-detection of `Qwen4DFlash2` and `Mistral5DFly2` (`sharar-project` 0-KV stub) under
//     the single frozen `--dflash <dir>` CLI flag with zero new CLI flags.
//
// Zero virtual dispatch on hot loops; all runtime kernels are zero-spill and self-contained.

#include "extensa/core/memory.hpp"
#include "extensa/kit/spec_cost.hpp"
#include "extensa/kit/spec_tree.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::kit {

enum class DrafterKind : uint8_t {
    Unknown = 0,
    Qwen4DFlash2 = 1,
    Mistral5DFlash2 = 2,
    Mistral5DFly2 = 3,
};

const char* drafter_kind_name(DrafterKind kind);

enum class DFlash2TapMode : uint8_t {
    Hidden = 0,        // Generic hidden states (e.g. Qwen4)
    Readout = 1,       // Mistral 5 `tlwu`: normalized sublayer mixer input `x_` + final `trunk_`
    BlockReadout = 2,  // Mistral 5 `TensorFold`: post-block wide-residual readout
};

struct DFlash2ModelConfig {
    uint32_t num_hidden_layers{5u};
    uint32_t hidden_size{3072u};
    uint32_t intermediate_size{6144u};
    uint32_t vocab_size{262144u};
    uint32_t num_attention_heads{16u};
    uint32_t num_key_value_heads{2u};
    uint32_t head_dim{128u};
    uint32_t sliding_window{2048u};
    bool is_causal{true};
    float rms_norm_eps{1e-6f};
    double rope_theta{10000.0};

    uint32_t block_size{16u};
    uint32_t active_block_size{8u};  // Causal checkpoints can execute B_exec <= block_size with 0 ULP diff on prefix!
    int32_t mask_token_id{999};
    uint32_t conv_kernel_size{2u};
    uint32_t conv_group_size{16u};
    uint32_t selector_rank{256u};
    uint32_t selector_top_k{32u};
    float output_multiplier{1.0f};
    uint32_t num_target_layers{72u};
    DFlash2TapMode tap_mode{DFlash2TapMode::Readout};
    uint64_t no_rope_layer_mask{0ull};    // bit l set => skip RoPE on drafter layer l
    uint64_t full_attn_layer_mask{0ull};  // bit l set => full attention (unbounded window) on layer l
    std::vector<uint32_t> target_layer_ids;

    bool has_no_rope(uint32_t layer) const { return layer < 64u && ((no_rope_layer_mask >> layer) & 1ull) != 0ull; }
    bool is_full_attn(uint32_t layer) const { return layer < 64u && ((full_attn_layer_mask >> layer) & 1ull) != 0ull; }
};

// Parsed DFly2 config metadata (auto-detected under frozen `--dflash <dir>` CLI flag).
struct DFly2ConfigStub {
    uint32_t num_hidden_layers{4u};
    uint32_t hidden_size{3072u};
    uint32_t intermediate_size{9216u};
    uint32_t vocab_size{262144u};
    uint32_t num_attention_heads{16u};
    uint32_t num_key_value_heads{1u};
    uint32_t head_dim{256u};
    float rms_norm_eps{1e-5f};
    int32_t mask_token_id{999};
    uint32_t target_index_topk{2048u};
    uint32_t hidden_correction_intermediate_size{3072u};
    uint32_t context_local_window{0u};
    uint32_t markov_rank{0u};
    double compact_rope_theta{0.0};
    bool tie_word_embeddings{false};
    bool sample_from_anchor{false};
    bool enable_confidence_head{true};
    bool confidence_on_prenorm_hidden{false};
    bool enable_hidden_correction{true};
    bool enable_logit_correction{false};
    bool attentive_correction{false};
    std::string attention_type{"mistral5_mqa"};
    std::string draft_mlp_type{"dense"};
    std::string hidden_act{"silu"};
    std::string mtp_fusion{"slot0"};
    std::vector<uint32_t> target_layer_ids;
    std::vector<uint32_t> target_kv_layers;
    std::vector<uint32_t> target_index_layers;
};

struct DrafterDetection {
    DrafterKind kind{DrafterKind::Unknown};
    DFlash2ModelConfig dflash2{};
    DFly2ConfigStub dfly2{};
};

// Auto-detect drafter family & parse config.json from `drafter_dir` (for `--dflash <dir>`).
bool detect_drafter_kind(const std::string& drafter_dir, DrafterDetection& out, std::string& err);
bool load_dflash2_model_config(const std::string& drafter_dir, DFlash2ModelConfig& out, std::string& err);

// Maps Mistral 5 DFlash2 `target_layer_ids` to exact Mistral 5 engine tap capture points.
enum class Mistral5TapSource : uint8_t {
    BlockMixerInput = 0,  // Already-normalized `x_` entering DSA/GDP block `block_idx` (0 extra RMSNorms!)
    BlockReadout = 1,     // Post-block wide-residual readout after `block_idx`
    FinalTrunk = 2,       // Final trunk output `trunk_` after all 40 blocks
};

struct Mistral5TapPoint {
    uint32_t slot{0u};
    uint32_t raw_target_id{0u};
    Mistral5TapSource source{Mistral5TapSource::BlockMixerInput};
    uint32_t block_idx{0u};
};

// Resolve `cfg.target_layer_ids` against `hybrid_layer_pattern` (empty => default Nano 72-sublayer pattern).
bool resolve_mistral5_tap_points(const DFlash2ModelConfig& cfg,
                                 std::string_view hybrid_layer_pattern,
                                 std::vector<Mistral5TapPoint>& out,
                                 std::string& err);

// Model-agnostic view of target model embedding + lm_head passed to `DFlash2Drafter::draft`.
// Supports either an eager contiguous host BF16 embedding table OR a lazy callback fetcher
// (e.g. hot-32K `emb_cache` + safetensors `pread` on 8 GB / 32 GB RAM hosts).
struct DFlash2TargetView {
    const ops::Q6Matrix* lm_head{nullptr};
    const uint16_t* host_embed_table{nullptr};
    uint32_t embed_vocab_size{0u};
    bool (*fetch_embed_row)(void* ctx, int32_t tok_id, uint16_t* out_bf16){nullptr};
    void* fetch_ctx{nullptr};
};

struct DFlash2DraftRequest {
    int32_t anchor_tok{0};
    int32_t pos{0};
    uint32_t exec_block_size{0u};  // 0 => use cfg.active_block_size (<= cfg.block_size)
    float temperature{0.0f};       // 0.0f => greedy; >0.0f => lossless stochastic proposal
    float top_p{1.0f};
    float min_p{0.0f};             // Mistral 5 live default: 0.005f at T=1.0
    uint32_t target_top_k{32u};
    uint64_t seed{42ull};
    // Fixed entropy-bucketed draft temperature shaping (DEAD_ENDS #13: fixed 0.60 / 0.90, no dual-stratum EMA).
    float beta_low_h{0.60f};
    float beta_high_h{0.90f};
    float fixed_mult{0.0f};        // >0 overrides beta_low_h / beta_high_h
};

struct DFlash2DraftOutput {
    int32_t* draft_tokens{nullptr};      // [exec_block - 1]
    float* draft_probs{nullptr};         // optional [exec_block - 1]
    float* draft_conf{nullptr};          // optional [exec_block - 1]
    DraftPosDist* host_dists{nullptr};   // optional [exec_block - 1] (populated when CPU fallback used)
    bool gpu_stoch_used{false};
};

struct DFlash2LayerWeights {
    ops::Nvfp4Matrix q;
    ops::Q6Matrix kv;
    ops::Nvfp4Matrix kv_fp4;
    ops::Nvfp4Matrix o;
    ops::Nvfp4Matrix gate;
    ops::Nvfp4Matrix up;
    ops::Nvfp4Matrix down;
    ops::Q6Matrix conv_a;
    ops::Nvfp4Matrix conv_a_fp4;
    ops::Q6Matrix conv_f;
    ops::Nvfp4Matrix conv_f_fp4;
    float* input_ln{nullptr};
    float* post_ln{nullptr};
    float* q_norm{nullptr};
    float* k_norm{nullptr};
    float* base_a{nullptr};  // [2 * conv_k, H]
    float* base_f{nullptr};  // [2 * conv_k, H]
};

struct DFlash2PinnedLayout {
    uint64_t off_emb{0};
    uint64_t off_cand_ids{0};
    uint64_t off_cand_lp{0};
    uint64_t off_sel_h{0};
    uint64_t off_supp_ids{0};
    uint64_t off_supp_cnt{0};
    uint64_t off_out_slab{0};
    uint64_t off_cand_lse{0};
    uint64_t off_ctrl_slab{0};
    uint64_t used_bytes{0};
    uint64_t alloc_bytes{0};
};

struct DFlash2RuntimeLayout {
    uint32_t ring_cap{0};
    uint64_t ring_plane_bytes{0};
    uint64_t scale_plane_bytes{0};
    uint64_t ring_bytes{0};
    uint64_t taps_bytes{0};
    uint64_t used_bytes{0};
    uint64_t cap_bytes{0};
};

struct DFlash2VramEstimate {
    uint64_t weights_bytes{0};
    uint64_t kv_ring_bytes{0};
    uint64_t runtime_total_bytes{0};
    uint64_t total_vram_bytes{0};
    uint64_t host_codebook_bytes{0};
    bool nvfp4_all{true};
    bool kv_ring_int8{true};
};

DFlash2PinnedLayout compute_dflash2_pinned_layout(uint32_t block_size,
                                                  uint32_t hidden_size,
                                                  uint32_t selector_rank,
                                                  uint32_t max_supp_tokens);
DFlash2RuntimeLayout compute_dflash2_runtime_layout(const DFlash2ModelConfig& cfg, bool kv_ring_int8);
DFlash2VramEstimate estimate_dflash2_vram(const DFlash2ModelConfig& cfg, bool nvfp4_all, bool kv_ring_int8);

// Lossless Sun et al. Block Verification supporting both `top_p` AND `min_p` (e.g. Mistral 5 T=1.0, min_p=0.005).
// Exact greedy when temperature <= 0.0f; exact lossless rejection + block verification when temperature > 0.0f.
struct BlockVerifyResult {
    uint32_t matched_drafts{0u};
    uint32_t accepted{1u};  // matched_drafts + 1 bonus token
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0u};
    int32_t emitted_tokens[16]{};
};

BlockVerifyResult verify_accept_block_min_p_cpu(const int32_t* tk_ids,
                                                const float* tk_vals,
                                                uint32_t V,
                                                uint32_t eff_k,
                                                const int32_t* draft_ids,
                                                const DraftPosDist* draft_dists,
                                                bool has_stoch_draft,
                                                bool use_block_verify,
                                                float temperature,
                                                float top_p,
                                                float min_p,
                                                uint64_t seed,
                                                int32_t base_pos,
                                                int32_t eos_id,
                                                int32_t eot_id);

bool verify_accept_block_min_p_gpu(const int32_t* tk_ids_dev,
                                   const float* tk_vals_dev,
                                   uint32_t V,
                                   uint32_t eff_k,
                                   const int32_t* draft_ids_dev,
                                   const DraftPosDist* draft_dists_dev,
                                   bool has_stoch_draft,
                                   bool use_block_verify,
                                   float temperature,
                                   float top_p,
                                   float min_p,
                                   uint64_t seed,
                                   int32_t base_pos,
                                   int32_t eos_id,
                                   int32_t eot_id,
                                   BlockVerifyResult* out_res_dev,
                                   void* stream,
                                   std::string& err);

// CPU reference rank-R bilinear candidate selector & stochastic sampler (parity gold + low-RAM fallback).
void dflash2_select_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       uint32_t n_pos,
                                       uint32_t top_k,
                                       uint32_t rank,
                                       uint32_t vocab_size,
                                       int32_t* out_tokens,
                                       float* out_probs = nullptr,
                                       float* out_conf = nullptr);

void dflash2_sample_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       int32_t base_pos,
                                       uint32_t n_pos,
                                       uint32_t cand_stride,
                                       uint32_t target_top_k,
                                       uint32_t rank,
                                       uint32_t vocab_size,
                                       float target_temp,
                                       float top_p,
                                       uint64_t seed,
                                       float beta_low_h,
                                       float beta_high_h,
                                       float fixed_mult,
                                       int32_t* out_tokens,
                                       float* out_probs,
                                       DraftPosDist* out_dists,
                                       float* out_conf = nullptr);

class DFlash2Drafter {
public:
    static constexpr uint32_t kMaxTapBatch = 32u;
    static constexpr uint32_t kMaxDynamicSuppTokens = 1024u;
    static constexpr uint32_t kMaxSuppTokens = 1088u;  // <= kTopkChunk (2048)

    DFlash2Drafter() = default;
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    // Load config.json + safetensors weights from `drafter_dir`.
    // `force_nvfp4_all` / `force_kv_int8`: -1 = auto (env / VRAM tier), 0 = off, 1 = on.
    bool load(const std::string& drafter_dir,
              std::string& err,
              int force_nvfp4_all = -1,
              int force_kv_int8 = -1);
    void release();

    bool reset(void* stream, std::string& err);

    // Tap recording & sliding-window KV ring commits.
    int tap_slot(uint32_t target_layer_id) const;
    bool record_tap(const float* hidden_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err);
    bool commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    bool defer_commit(uint32_t count, int32_t pos0, void* stream, std::string& err,
                      uint32_t branch_b_start = 0u, uint64_t path_packed = 0ull);
    bool flush_pending_commit(void* stream, std::string& err);
    bool has_pending_commit() const { return pending_commit_.count > 0u; }

    // Run parallel speculative draft (B_exec <= cfg_.block_size).
    bool draft(const DFlash2DraftRequest& req,
               const DFlash2TargetView& target,
               float* d_logits_buf,
               void* stream,
               DFlash2DraftOutput& out,
               std::string& err);

    // Prefix-cache ring checkpoint save / restore.
    bool save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const;
    bool restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err);
    uint64_t ring_checkpoint_bytes() const { return loaded_ ? ring_total_bytes_ : 0ull; }

    // Zero-copy prefix draft vocab limit (e.g. 32K/65K Tekken prefix) + 1024-token dynamic OOV supplement.
    void set_draft_vocab_limit(uint32_t limit);
    uint32_t draft_vocab_limit() const { return draft_vocab_limit_; }
    void reset_supplement();
    void add_supplement_tokens(const int32_t* ids, uint32_t count);
    bool in_supplement(int32_t tok) const;
    uint32_t supplement_count() const { return supp_count_; }

    // Online controllers (separate acceptance EMAs for greedy vs stochastic).
    SpecCostModel& cost_model(bool stochastic) { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    const SpecCostModel& cost_model(bool stochastic) const { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    SamSkipController& sam_skip(bool stochastic) { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    const SamSkipController& sam_skip(bool stochastic) const { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    ShadowViewSam& shadow_sam() { return shadow_sam_; }
    const ShadowViewSam& shadow_sam() const { return shadow_sam_; }

    const DraftPosDist* draft_dists_dev() const { return d_draft_dists_; }
    const DFlash2ModelConfig& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    bool nvfp4_all_active() const { return nvfp4_all_active_; }
    bool kv_ring_int8_active() const { return kv_ring_int8_; }
    bool using_gpu_selector() const { return use_gpu_selector_; }
    bool selector_codebooks_in_vram() const { return d_pred_cb_vram_ != nullptr && d_succ_cb_vram_ != nullptr; }
    uint32_t active_block_size() const { return cfg_.active_block_size; }
    uint32_t num_draft_tokens() const { return cfg_.active_block_size > 0u ? (cfg_.active_block_size - 1u) : 0u; }
    uint64_t vram_bytes() const { return weights_vram_.used() + runtime_vram_.used() + cb_vram_bytes_; }
    double load_sec() const { return load_sec_; }

private:
    bool commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err);
    void promote_selector_codebooks_to_vram(uint64_t cb_bytes);
    void free_selector_codebook_vram();
    const uint16_t* selector_pred_cb_dev() const {
        return static_cast<const uint16_t*>(d_pred_cb_vram_ ? d_pred_cb_vram_ : d_pred_cb_mapped_);
    }
    const uint16_t* selector_succ_cb_dev() const {
        return static_cast<const uint16_t*>(d_succ_cb_vram_ ? d_succ_cb_vram_ : d_succ_cb_mapped_);
    }

    struct DraftGraphEntry {
        void* exec{nullptr};
        const void* lm_head{nullptr};
        uint32_t eff_vocab{0u};
        uint32_t exec_block{0u};
        const void* logits{nullptr};
        const void* stream{nullptr};
        bool gpu_sel{false};
        bool stochastic{false};
        bool pdl_active{false};
        bool fused_commit{false};
    };

    DFlash2ModelConfig cfg_{};
    bool loaded_{false};
    bool nvfp4_all_active_{false};
    bool kv_ring_int8_{false};
    bool use_gpu_selector_{false};
    double load_sec_{0.0};
    uint32_t ring_cap_{2112u};
    uint32_t draft_vocab_limit_{65536u};
    float fixed_mult_override_{0.0f};

    VramArena weights_vram_;
    VramArena runtime_vram_;

    ops::Q6Matrix fc_{};
    ops::Nvfp4Matrix fc_fp4_{};
    ops::Q6Matrix sel_h_{};
    ops::Nvfp4Matrix sel_h_fp4_{};
    float* hidden_norm_{nullptr};
    float* norm_{nullptr};
    std::vector<DFlash2LayerWeights> layers_;

    // Host-mapped (or large-GPU VRAM-promoted) selector codebooks.
    void* h_pred_cb_mapped_{nullptr};
    void* d_pred_cb_mapped_{nullptr};
    void* h_succ_cb_mapped_{nullptr};
    void* d_succ_cb_mapped_{nullptr};
    void* d_pred_cb_vram_{nullptr};
    void* d_succ_cb_vram_{nullptr};
    uint64_t cb_vram_bytes_{0ull};
    std::vector<uint16_t> host_pred_cb_;
    std::vector<uint16_t> host_succ_cb_;

    // KV ring + deferred commit + dynamic OOV supplement state.
    uint8_t* d_ring_base_{nullptr};
    uint64_t ring_total_bytes_{0ull};
    std::vector<uint16_t*> d_ring_k_;
    std::vector<uint16_t*> d_ring_v_;
    std::vector<uint16_t*> d_ring_k_sc_;
    std::vector<uint16_t*> d_ring_v_sc_;
    DFlashCommitMeta pending_commit_{};
    std::vector<uint8_t> supp_bitset_;
    uint32_t supp_count_{0u};
    uint32_t supp_ring_cursor_{0u};
    bool supp_dirty_{true};

    // Device scratch buffers.
    float* d_taps_{nullptr};
    float* d_ctx_raw_{nullptr};
    float* d_ctx_{nullptr};
    float* d_kvb_{nullptr};
    uint16_t* d_emb_bf16_{nullptr};
    float* d_x_{nullptr};
    float* d_xn_{nullptr};
    float* d_bh_{nullptr};
    float* d_dyn_{nullptr};
    float* d_q_{nullptr};
    float* d_qo_{nullptr};
    float* d_ao_{nullptr};
    float* d_tmp_{nullptr};
    float* d_gate_{nullptr};
    float* d_up_{nullptr};
    float* d_mlp_h_{nullptr};
    float* d_sel_h_out_{nullptr};
    int32_t* d_cand_ids_{nullptr};
    float* d_cand_lp_{nullptr};
    float* d_cand_lse_{nullptr};
    DraftPosDist* d_draft_dists_{nullptr};
    float* d_topk_scratch_{nullptr};
    float* d_sp_logits_{nullptr};
    int32_t* d_anchor_pos_{nullptr};
    DFlashCommitMeta* d_commit_meta_{nullptr};
    DraftStochParams* d_stoch_params_{nullptr};
    int32_t* d_supp_ids_{nullptr};
    uint32_t* d_supp_count_{nullptr};
    int32_t* d_out_draft_{nullptr};
    float* d_out_probs_{nullptr};
    float* d_out_conf_{nullptr};

    // Pinned host staging.
    void* h_pinned_{nullptr};
    uint16_t* h_emb_{nullptr};
    int32_t* h_cand_ids_{nullptr};
    float* h_cand_lp_{nullptr};
    float* h_cand_lse_{nullptr};
    float* h_sel_h_{nullptr};
    int32_t* h_supp_ids_{nullptr};
    uint32_t* h_supp_count_{nullptr};
    int32_t* h_out_draft_{nullptr};
    float* h_out_probs_{nullptr};
    float* h_out_conf_{nullptr};
    int32_t* h_anchor_pos_{nullptr};
    DFlashCommitMeta* h_commit_meta_{nullptr};
    DraftStochParams* h_stoch_params_{nullptr};

    std::vector<DraftGraphEntry> draft_graphs_;
    const void* mask_init_key_{nullptr};
    uint32_t mask_init_block_{0u};

    SpecCostModel cost_model_greedy_{};
    SpecCostModel cost_model_stoch_{};
    SamSkipController sam_skip_greedy_{};
    SamSkipController sam_skip_stoch_{};
    ShadowViewSam shadow_sam_{};
};

// Self-contained zero-spill CUDA ops for kit::DFlash2Drafter (src/core/kit/dflash2_drafter_ops.cu).
namespace dflash2_ops {

void clear_last_error();
bool try_alloc_device(void*& out_dev, uint64_t bytes);
void free_device(void* dev);
bool fast_tc_supported();

bool tap_copy(const float* src_dev,
              float* taps_dev,
              uint32_t batch,
              uint32_t num_slots,
              uint32_t slot,
              uint32_t hidden,
              void* stream,
              std::string& err);

bool compact_taps_by_meta(const float* src_taps_dev,
                          float* dst_taps_dev,
                          const DFlashCommitMeta* meta_dev,
                          uint32_t max_rows,
                          uint32_t row_floats,
                          void* stream,
                          std::string& err);

bool bf16_to_f32_rmsnorm(const uint16_t* in_bf16,
                         const float* w_dev,
                         float* out_f32,
                         float* out_norm,
                         uint32_t rows,
                         uint32_t cols,
                         float eps,
                         void* stream,
                         std::string& err,
                         uint16_t* out_norm_f16 = nullptr);

bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err,
                  uint16_t* out_f16 = nullptr);

// Dynamic grouped temporal convolution for conv_k in {2, 4}.
bool dyn_conv(const float* x_dev,
              const float* dyn_dev,
              uint32_t ld_dyn,
              const float* base_dev,
              float* out_dev,
              uint32_t T,
              uint32_t H,
              uint32_t conv_k,
              uint32_t group,
              void* stream,
              std::string& err,
              uint16_t* out_f16 = nullptr);

// Fused post-block dyn_conv (conv_k in {2, 4}) + residual add + next RMSNorm.
bool dyn_conv_add_rmsnorm(const float* x_conv_dev,
                          const float* dyn_dev,
                          uint32_t ld_dyn,
                          const float* base_dev,
                          float* resid_inout_dev,
                          const float* ln_w_dev,
                          float* xn_out_dev,
                          uint32_t T,
                          uint32_t H,
                          uint32_t conv_k,
                          uint32_t group,
                          float eps,
                          uint32_t out_row_start,
                          void* stream,
                          std::string& err,
                          uint16_t* xn_out_f16 = nullptr);

// Self-contained NVFP4 (4/6, group=16) batched GEMV & fused Gate+Up+SwiGLU (1 <= batch <= 16, cols % 64 == 0).
// Uses FP16-in TC on sm_80+ when cols % 128 == 0 and x_f16_dev != nullptr; portable FP32 SIMT fallback otherwise.
bool nvfp4_gemv_batch(const ops::Nvfp4Matrix& w,
                      const float* x_f32_dev,
                      const uint16_t* x_f16_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

bool nvfp4_gate_up_swiglu_batch(const ops::Nvfp4Matrix& gate_w,
                                const ops::Nvfp4Matrix& up_w,
                                const float* x_f32_dev,
                                const uint16_t* x_f16_dev,
                                float* out_f32_dev,
                                uint16_t* out_f16_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err);

bool qk_rope_ring_write(const float* q_in,
                        const float* k_in,
                        const float* v_in,
                        const float* q_norm,
                        const float* k_norm,
                        float* q_out,
                        uint16_t* ring_k,
                        uint16_t* ring_v,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t ring_cap,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        float eps,
                        double rope_theta,
                        bool apply_rope,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        uint32_t kv_row_stride = 0u,
                        uint16_t* ring_k_sc = nullptr,
                        uint16_t* ring_v_sc = nullptr,
                        const uint32_t* count_dev = nullptr);

bool sliding_window_gqa(const float* q_dev,
                        const uint16_t* ring_k,
                        const uint16_t* ring_v,
                        float* out_dev,
                        uint32_t T,
                        int32_t pos0,
                        uint32_t window,
                        uint32_t ring_cap,
                        bool causal,
                        uint32_t n_q,
                        uint32_t n_kv,
                        uint32_t head_dim,
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        const uint16_t* ring_k_sc = nullptr,
                        const uint16_t* ring_v_sc = nullptr,
                        uint16_t* out_f16_dev = nullptr);

uint64_t topk_logprobs_scratch_floats(uint32_t rows, uint32_t vocab, uint32_t top_k);

bool topk_logprobs(const float* logits_dev,
                   uint32_t rows,
                   uint32_t vocab,
                   uint32_t top_k,
                   float* scratch_dev,
                   int32_t* out_ids_dev,
                   float* out_lp_dev,
                   void* stream,
                   std::string& err,
                   const float* sp_logits_dev = nullptr,
                   uint32_t sp_count = 0u,
                   const int32_t* sp_ids_dev = nullptr,
                   const uint32_t* sp_count_dev = nullptr,
                   uint32_t total_vocab = 0u,
                   float* out_lse_dev = nullptr,
                   float output_multiplier = 1.0f);

// GPU lazy rank-256 bilinear candidate path selector (supports top_k <= 64, e.g. tlwu top_k=32!).
bool lazy_select_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                uint32_t n_pos,
                                uint32_t top_k,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                float* out_conf_dev,
                                void* stream,
                                std::string& err);

// GPU lazy rank-256 bilinear stochastic candidate path sampler (supports top_k <= 64, 0.60/0.90 shaping).
bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                float* out_conf_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err);

}  // namespace dflash2_ops

}  // namespace extensa::kit
