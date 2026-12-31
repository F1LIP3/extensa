#pragma once

// 0-KV Long-Context DFly2 Speculative Drafter for Mistral 5 (`--dflash <dir>` auto-detected).
//
// Targets `sharar-project/NemoChonk-Nano-95B-A7B-DFly2` (4L, H=3072, I=9216, 16Q/1KVx256d NoPE,
// rms_norm_eps=1e-5, mask_token_id=999, mtp_fusion="slot0", hidden_correction I=3072,
// confidence_head, target_kv_layers=target_index_layer=[22,27,32,36], target_index_topk=2048).
//
// Key architectural invariants:
//   - ZERO extra KV cache VRAM (0 MiB): reads target Mistral 5 DSA `DsaKvView` (Fp8_528,
//     Fp8_528_Split, Bf16_1024; contiguous or paged; VRAM or host-mapped) read-only for
//     context positions [0 .. current_pos()), plus causal draft K/V from tiny scratch VRAM.
//   - Works across BOTH short context (<= 2048, dense DSA) AND long context (> 2048 up to 128K+,
//     sparse top-2048 snapshotted target indexer indices + optional local window).
//   - Zero target KV writes (safe with elastic paging, host-mapped pages, and radix prefix cache).
//   - Reuses base target `tok_embeddings` (0 MiB extra RAM) when verified bit-identical, with
//     lazy bounded `HotEmbeddingCache` fallback if a checkpoint ships distinct embeddings.
//   - ~275 MiB NVFP4-4/6 body, zero virtual dispatch on hot paths, 100% CUDA-free public header.

#include "extensa/core/memory.hpp"
#include "extensa/kit/dflash2_drafter.hpp"
#include "extensa/kit/expert_tier_manager.hpp"
#include "extensa/kit/spec_cost.hpp"
#include "extensa/kit/spec_tree.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace extensa::kit {

enum class DFly2FusionMode : uint8_t {
    Slot0 = 0,
    Slot1 = 1,
    Broadcast = 2,
    Fuse012 = 3,
};

struct DFly2ModelConfig {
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
    DFly2FusionMode mtp_fusion{DFly2FusionMode::Slot0};
    std::string attention_type{"mistral5_mqa"};
    std::string draft_mlp_type{"dense"};
    std::string hidden_act{"silu"};
    std::vector<uint32_t> target_layer_ids;
    std::vector<uint32_t> target_kv_layers;
    std::vector<uint32_t> target_index_layers;
};

bool dfly2_config_from_stub(const DFly2ConfigStub& stub, DFly2ModelConfig& out, std::string& err);
bool load_dfly2_model_config(const std::string& drafter_dir, DFly2ModelConfig& out, std::string& err);
bool validate_dfly2_config(const DFly2ModelConfig& cfg, std::string& err);

// Live read-only target DSA KV + indexer snapshot binding passed to DFly2Drafter::draft().
struct DFly2TargetKvBinding {
    static constexpr uint32_t kMaxLayers = 8u;

    uint32_t num_layers{0u};
    models::mistral5::kernels::DsaKvView target_kv[kMaxLayers]{};
    const int32_t* selected_snap[kMaxLayers]{};  // [target_index_topk] per layer when is_sparse == true
    uint32_t ctx_len{0u};                        // current_pos(): valid target KV positions are [0 .. ctx_len - 1]
    uint32_t target_index_topk{2048u};
    bool is_sparse{false};                       // true iff ctx_len > target_index_topk
    const float* target_hidden_dev{nullptr};     // [hidden_size] final post-norm trunk_ row at pos (ctx_len - 1)
    // Optional per-layer pre-attention hook called right before dual_source_mqa_nope() on layer `l`
    // (used to stage NVMe-spilled target KV pages for aliased target_kv_layers[l] on `stream`).
    bool (*prepare_layer_kv)(void* ctx, uint32_t layer_idx, void* stream, std::string& err){nullptr};
    void* prepare_layer_kv_ctx{nullptr};
};

struct DFly2DraftRequest {
    int32_t anchor_tok{0};
    int32_t pos{0};                // current_pos() == binding.ctx_len
    uint32_t num_draft_tokens{7u}; // N in [1..15]; query_width Q = sample_from_anchor ? N : (N + 1)
    float temperature{0.0f};       // 0.0f => greedy; >0.0f => lossless stochastic proposal
    float top_p{1.0f};
    float min_p{0.0f};             // Mistral 5 live default: 0.005f at T=1.0
    uint32_t target_top_k{64u};
    uint64_t seed{42ull};
    // Fixed entropy-bucketed draft temperature shaping (DEAD_ENDS #13: fixed 0.60 / 0.90).
    float beta_low_h{0.60f};
    float beta_high_h{0.90f};
    float fixed_mult{0.0f};
};

struct DFly2DraftOutput {
    int32_t* draft_tokens{nullptr};      // [num_draft_tokens]
    float* draft_probs{nullptr};         // optional [num_draft_tokens]
    float* draft_conf{nullptr};          // optional [num_draft_tokens] (confidence_head sigmoid when enabled)
    DraftPosDist* host_dists{nullptr};   // optional [num_draft_tokens]
    bool gpu_stoch_used{false};
};

struct DFly2VramEstimate {
    uint64_t weights_bytes{0ull};
    uint64_t runtime_scratch_bytes{0ull};
    uint64_t kv_cache_bytes{0ull};  // Always 0 (0-KV target aliasing!)
    uint64_t total_vram_bytes{0ull};
    bool nvfp4_all{true};
};

DFly2VramEstimate estimate_dfly2_vram(const DFly2ModelConfig& cfg,
                                      bool nvfp4_all,
                                      uint32_t max_query_width = 16u);

// ---------------------------------------------------------------------------
// Portable CPU reference math helpers (unit tests + GPU parity gold)
// ---------------------------------------------------------------------------

void dfly2_mtp_fusion_cpu(float* blocks,
                          const float* target_hidden,
                          const float* enorm,
                          const float* hnorm,
                          const float* eh_proj_rowmajor,
                          const float* gate,
                          const float* mask_gate,
                          const float* gate1,
                          const float* gate2,
                          uint32_t query_width,
                          uint32_t hidden_size,
                          float eps,
                          DFly2FusionMode mode);

void dfly2_hidden_correction_cpu(const float* hidden,
                                 const float* prev_embed,
                                 const float* hidden_norm,
                                 const float* embed_norm,
                                 const float* gate_proj_rowmajor,
                                 const float* up_proj_rowmajor,
                                 const float* down_proj_rowmajor,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 float eps,
                                 float* out_corr);

float dfly2_confidence_sigmoid_cpu(const float* hidden,
                                   const float* proj_w,
                                   float proj_bias,
                                   uint32_t hidden_size);

// Exact FP32 reference for 0-KV dual-source NoPE MQA attending target KV (Fp8_528 / Fp8_528_Split /
// Bf16_1024, dense or sparse + optional local_window) + causal draft self-KV [0..q_off].
void dfly2_dual_source_mqa_cpu(const float* q,
                               const models::mistral5::kernels::DsaKvView& target_kv_host,
                               const int32_t* selected_snap_host,
                               const float* draft_k,
                               const float* draft_v,
                               float* out,
                               uint32_t query_width,
                               uint32_t num_q_heads,
                               uint32_t ctx_len,
                               uint32_t target_index_topk,
                               uint32_t local_window,
                               bool is_sparse,
                               float softmax_scale);

// Exact greedy / stochastic candidate step sampler matching GPU `confidence_and_sample_step`.
void dfly2_sample_candidates_cpu(const int32_t* cand_ids,
                                 const float* cand_scores,
                                 uint32_t cand_count,
                                 bool scores_are_logprobs,
                                 float temperature,
                                 float top_p,
                                 float min_p,
                                 uint32_t target_top_k,
                                 uint64_t seed,
                                 int32_t sample_pos,
                                 float beta_low_h,
                                 float beta_high_h,
                                 float fixed_mult,
                                 int32_t& out_tok,
                                 float& out_prob,
                                 DraftPosDist* out_dist = nullptr);

// ---------------------------------------------------------------------------
// DFly2Drafter runtime class (zero virtual dispatch, 0 MiB extra KV)
// ---------------------------------------------------------------------------

struct DFly2LayerWeights {
    ops::Nvfp4Matrix q;
    ops::Nvfp4Matrix k_fp4;
    ops::Nvfp4Matrix v_fp4;
    ops::Q6Matrix k_q6;
    ops::Q6Matrix v_q6;
    ops::Nvfp4Matrix o;
    ops::Nvfp4Matrix gate;
    ops::Nvfp4Matrix up;
    ops::Nvfp4Matrix down;
    float* input_ln{nullptr};
    float* post_ln{nullptr};
};

class DFly2Drafter {
public:
    static constexpr uint32_t kMaxQueryWidth = 16u;
    static constexpr uint32_t kMaxDraftTokens = 15u;
    static constexpr uint32_t kDefaultHcTopK = 64u;
    static constexpr uint32_t kMaxDynamicSuppTokens = 1024u;
    static constexpr uint32_t kMaxSuppTokens = 1088u;
    static constexpr uint32_t kMaxOwnEmbedCacheRows = 4096u;
    static constexpr uint32_t kMaxMqaSplits = 8u;

    DFly2Drafter() = default;
    ~DFly2Drafter();

    DFly2Drafter(const DFly2Drafter&) = delete;
    DFly2Drafter& operator=(const DFly2Drafter&) = delete;

    // Load config.json + safetensors weights from `drafter_dir`.
    // `force_nvfp4_all`: -1 = auto (env / VRAM tier), 0 = hybrid Q6 small projs, 1 = NVFP4 all.
    // `embed_check`: optional target view to check bit-identical `embed_tokens.weight` reuse (0 MiB extra RAM).
    bool load(const std::string& drafter_dir,
              std::string& err,
              int force_nvfp4_all = -1,
              const DFlash2TargetView* embed_check = nullptr);
    void release();

    bool reset(void* stream, std::string& err);

    bool draft(const DFly2DraftRequest& req,
               const DFly2TargetKvBinding& binding,
               const DFlash2TargetView& target,
               float* d_logits_buf,
               void* stream,
               DFly2DraftOutput& out,
               std::string& err);

    // Zero-copy prefix draft vocab limit (e.g. 65K Tekken prefix) + 1024-token dynamic OOV supplement.
    void set_draft_vocab_limit(uint32_t limit);
    uint32_t draft_vocab_limit() const { return draft_vocab_limit_; }
    void reset_supplement();
    void add_supplement_tokens(const int32_t* ids, uint32_t count);
    bool in_supplement(int32_t tok) const;
    uint32_t supplement_count() const { return supp_count_; }

    // Hidden-correction KxK candidate width (default 64, 0 = full-pruned sequential).
    void set_hc_topk(uint32_t k);
    uint32_t hc_topk() const { return hc_topk_; }

    // Online controllers (separate acceptance EMAs for greedy vs stochastic).
    SpecCostModel& cost_model(bool stochastic) { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    const SpecCostModel& cost_model(bool stochastic) const { return stochastic ? cost_model_stoch_ : cost_model_greedy_; }
    SamSkipController& sam_skip(bool stochastic) { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }
    const SamSkipController& sam_skip(bool stochastic) const { return stochastic ? sam_skip_stoch_ : sam_skip_greedy_; }

    const DraftPosDist* draft_dists_dev() const { return d_draft_dists_; }
    const DFly2ModelConfig& config() const { return cfg_; }
    bool is_loaded() const { return loaded_; }
    bool nvfp4_all_active() const { return nvfp4_all_active_; }
    bool reusing_target_embed() const { return use_target_embed_; }
    uint32_t active_query_width() const { return cfg_.sample_from_anchor ? 8u : 8u; }
    uint32_t default_num_draft_tokens() const { return cfg_.sample_from_anchor ? 8u : 7u; }
    uint64_t weights_vram_bytes() const { return weights_vram_.used(); }
    uint64_t runtime_vram_bytes() const { return runtime_vram_.used(); }
    uint64_t kv_vram_bytes() const { return 0ull; }
    uint64_t vram_bytes() const { return weights_vram_.used() + runtime_vram_.used(); }
    double load_sec() const { return load_sec_; }

private:
    bool fetch_embed_row_internal(int32_t tok_id,
                                  const DFlash2TargetView& target,
                                  uint16_t* dst_bf16,
                                  std::string& err);
    bool run_hidden_correction_step(const float* h_row_dev,
                                    const void* prev_embed_dev,
                                    bool prev_embed_is_bf16,
                                    float* out_corr_dev,
                                    bool fast_tc,
                                    void* stream,
                                    std::string& err);
    bool run_pruned_lmhead_topk(const ops::Q6Matrix& lm_head,
                                const float* h_dev,
                                uint32_t rows,
                                uint32_t top_k,
                                float* d_logits_buf,
                                int32_t* out_ids_dev,
                                float* out_lp_dev,
                                bool fast_tc,
                                void* stream,
                                std::string& err);

    DFly2ModelConfig cfg_{};
    bool loaded_{false};
    bool nvfp4_all_active_{true};
    bool use_target_embed_{true};
    bool has_mask_embed_override_{false};
    bool mask_embed_uploaded_{false};
    const void* mask_embed_target_key_{nullptr};
    double load_sec_{0.0};
    uint32_t draft_vocab_limit_{65536u};
    uint32_t hc_topk_{kDefaultHcTopK};
    float fixed_mult_override_{0.0f};

    // Optional checkpoint-owned embedding fallback (only active if embed_tokens differs from target).
    std::vector<uint16_t> mask_embed_bf16_;
    HotEmbeddingCache own_embed_cache_;

    VramArena weights_vram_;
    VramArena runtime_vram_;

    // MTP fusion weights.
    float* mtp_enorm_{nullptr};
    float* mtp_hnorm_{nullptr};
    ops::Nvfp4Matrix mtp_eh_fp4_{};
    ops::Q6Matrix mtp_eh_q6_{};
    float* mtp_gate_{nullptr};
    float* mtp_mask_gate_{nullptr};
    float* mtp_gate1_{nullptr};
    float* mtp_gate2_{nullptr};

    // Backbone weights.
    std::vector<DFly2LayerWeights> layers_;
    float* final_norm_{nullptr};

    // Optional hidden correction weights.
    float* hc_hidden_norm_{nullptr};
    float* hc_embed_norm_{nullptr};
    ops::Nvfp4Matrix hc_gate_{};
    ops::Nvfp4Matrix hc_up_{};
    ops::Nvfp4Matrix hc_down_{};

    // Optional confidence head weights.
    float* conf_weight_{nullptr};
    float conf_bias_{0.0f};

    // Dynamic OOV supplement state.
    std::vector<uint8_t> supp_bitset_;
    uint32_t supp_count_{0u};
    uint32_t supp_ring_cursor_{0u};
    bool supp_dirty_{true};

    // Runtime device scratch (0 MiB KV cache!).
    uint16_t* d_emb_bf16_{nullptr};      // [H] single-row upload buffer (anchor or prev tok)
    float* d_mask_embed_f32_{nullptr};   // [H] cached mask embedding in FP32
    float* d_anchor_embed_f32_{nullptr}; // [H] preserved raw anchor embedding pre-mtp_fusion
    float* d_x_{nullptr};                // [Q, H]
    float* d_xn_{nullptr};               // [Q, H]
    uint16_t* d_xn_f16_{nullptr};        // [Q, max(2*H, FF)] shared FP16 activation buffer
    float* d_cat_f32_{nullptr};          // [1, 2*H]
    float* d_q_{nullptr};                // [Q, H_q * 256]
    float* d_k_{nullptr};                // [Q, 256]
    float* d_v_{nullptr};                // [Q, 256]
    float* d_ao_{nullptr};               // [Q, H_q * 256]
    uint16_t* d_ao_f16_{nullptr};        // [Q, H_q * 256]
    float* d_tmp_{nullptr};              // [Q, H]
    float* d_mlp_h_{nullptr};            // [Q, max(FF, HC_I)]
    uint16_t* d_mlp_h_f16_{nullptr};     // [Q, max(FF, HC_I)]
    float* d_hidden_{nullptr};           // [Q, H] final post-norm hidden states
    float* d_packed_h_{nullptr};         // [Q, H] packed [c0, h[slot+1..]] for batched lm_head
    float* d_corr_{nullptr};             // [H] current step hidden_correction output
    float* d_step_logits_{nullptr};      // [64] gathered KxK logits for 1 step
    void* d_mqa_split_ws_{nullptr};      // Split-K partial workspace for dual_source_mqa_nope
    int32_t* d_cand_ids_{nullptr};       // [Q, 64]
    float* d_cand_lp_{nullptr};          // [Q, 64]
    float* d_topk_scratch_{nullptr};
    float* d_sp_logits_{nullptr};        // [Q, kMaxSuppTokens]
    int32_t* d_supp_ids_{nullptr};
    uint32_t* d_supp_count_{nullptr};
    uint32_t* d_gather_k_dev_{nullptr};  // device scalar holding K for gemv_q6_gather_batch
    int32_t* d_out_tokens_{nullptr};     // [16]
    float* d_out_probs_{nullptr};        // [16]
    float* d_out_conf_{nullptr};         // [16]
    DraftPosDist* d_draft_dists_{nullptr}; // [16]

    // Pinned host staging.
    void* h_pinned_{nullptr};
    uint16_t* h_emb_{nullptr};
    int32_t* h_supp_ids_{nullptr};
    uint32_t* h_supp_count_{nullptr};
    uint32_t* h_gather_k_{nullptr};
    int32_t* h_out_tokens_{nullptr};
    float* h_out_probs_{nullptr};
    float* h_out_conf_{nullptr};

    SpecCostModel cost_model_greedy_{};
    SpecCostModel cost_model_stoch_{};
    SamSkipController sam_skip_greedy_{};
    SamSkipController sam_skip_stoch_{};
};

// Self-contained zero-spill CUDA ops for kit::DFly2Drafter (src/core/kit/dfly2_drafter_ops.cu).
namespace dfly2_ops {

bool convert_bf16_to_f32_row(const uint16_t* in_bf16,
                             float* out_f32,
                             uint32_t cols,
                             void* stream,
                             std::string& err);

bool fill_anchor_and_mask(const uint16_t* anchor_bf16,
                          const float* mask_f32,
                          float* anchor_f32_out,
                          float* x_out,
                          uint32_t query_width,
                          uint32_t hidden_size,
                          void* stream,
                          std::string& err);

bool dual_rmsnorm_cat(const float* a_f32,
                      const void* b_ptr,
                      bool b_is_bf16,
                      const float* wa,
                      const float* wb,
                      float* out_f32,
                      uint16_t* out_f16,
                      uint32_t rows,
                      uint32_t hidden_size,
                      float eps,
                      void* stream,
                      std::string& err);

bool mtp_fusion_apply(float* blocks,
                      const float* fused,
                      const float* gate,
                      const float* mask_gate,
                      const float* gate1,
                      const float* gate2,
                      uint32_t query_width,
                      uint32_t hidden_size,
                      DFly2FusionMode mode,
                      void* stream,
                      std::string& err);

// If `ln_w != nullptr`: `x += delta; out_f32 = rmsnorm(x, ln_w, eps)` (+ optional `out_f16`).
// If `ln_w == nullptr`: `out_f32 = x + delta` (does not overwrite `x` unless `out_f32 == x`).
bool residual_add_rmsnorm(float* x_inout,
                          const float* delta,
                          const float* ln_w,
                          float* out_f32,
                          uint16_t* out_f16,
                          uint32_t rows,
                          uint32_t hidden_size,
                          float eps,
                          void* stream,
                          std::string& err);

uint64_t dual_source_mqa_splitk_workspace_bytes(uint32_t max_query_width,
                                                uint32_t num_q_heads,
                                                uint32_t max_splits);

// 0-KV Dual-Source NoPE MQA: reads target DSA KV read-only (Fp8_528, Fp8_528_Split, Bf16_1024;
// paged or contiguous; VRAM or host-mapped) + causal draft scratch K/V [0..q_off].
bool dual_source_mqa_nope(const float* q_dev,
                          const models::mistral5::kernels::DsaKvView& target_kv,
                          const int32_t* selected_snap_dev,
                          const float* draft_k_dev,
                          const float* draft_v_dev,
                          float* out_f32_dev,
                          uint16_t* out_f16_dev,
                          uint32_t query_width,
                          uint32_t num_q_heads,
                          uint32_t ctx_len,
                          uint32_t target_index_topk,
                          uint32_t local_window,
                          bool is_sparse,
                          float softmax_scale,
                          void* splitk_ws_dev,
                          uint32_t max_splits,
                          void* stream,
                          std::string& err);

// Single-step confidence sigmoid + exact greedy or stochastic (0.60/0.90 + top_p + min_p)
// candidate selection writing out_tok[step], out_prob[step], out_conf[step], and out_dists[step].
bool confidence_and_sample_step(const int32_t* cand_ids_dev,
                                const float* cand_scores_dev,
                                uint32_t cand_count,
                                bool scores_are_logprobs,
                                const float* hidden_dev,
                                const float* conf_w_dev,
                                float conf_bias,
                                uint32_t hidden_size,
                                float temperature,
                                float top_p,
                                float min_p,
                                uint32_t target_top_k,
                                uint64_t seed,
                                int32_t sample_pos,
                                float beta_low_h,
                                float beta_high_h,
                                float fixed_mult,
                                int32_t* out_tok_dev,
                                float* out_prob_dev,
                                float* out_conf_dev,
                                DraftPosDist* out_dist_dev,
                                void* stream,
                                std::string& err);

}  // namespace dfly2_ops

}  // namespace extensa::kit
