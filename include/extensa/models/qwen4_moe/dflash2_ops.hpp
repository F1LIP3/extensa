#pragma once

#include "extensa/models/qwen4_moe/dflash2_types.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe {

// CUDA kernels used by DFlash2Drafter (also exported for unit testing).
namespace dflash2_kernels {

// Mean of 4 HC streams: taps[b, slot * H + d] = 0.25f * sum_{c=0..3} R[b, c, d].
bool tap_mean_4stream(const float* R_dev,
                      float* taps_dev,
                      uint32_t batch,
                      uint32_t num_slots,
                      uint32_t slot,
                      uint32_t hidden,
                      void* stream,
                      std::string& err);

bool tap_copy_mixed(const float* mixed_dev,
                    float* taps_dev,
                    uint32_t batch,
                    uint32_t num_slots,
                    uint32_t slot,
                    uint32_t hidden,
                    void* stream,
                    std::string& err);

// Convert BF16 [count] -> FP32 [count].
bool bf16_to_f32(const uint16_t* in_bf16, float* out_f32, uint32_t count, void* stream, std::string& err);

// Fused BF16->FP32 unpack + RMSNorm: writes FP32 residual to `out_f32` and RMSNorm(out_f32)*w to `out_norm`
// (and optionally clamped FP16 copy to `out_norm_f16` for FP16-in NVFP4 GEMVs).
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

// Standard RMSNorm (NO +1.0f): out[r, d] = x[r, d] * rsqrt(mean(x[r]^2) + eps) * weight[d].
// When `out_f16` is non-null, writes clamped FP16 directly to `out_f16` (and skips `out_dev` if null).
bool rmsnorm_rows(const float* x_dev,
                  const float* w_dev,
                  float* out_dev,
                  uint32_t rows,
                  uint32_t cols,
                  float eps,
                  void* stream,
                  std::string& err,
                  uint16_t* out_f16 = nullptr);

// In-place residual add: dst[i] += src[i].
bool add_inplace(float* dst_dev, const float* src_dev, uint32_t count, void* stream, std::string& err);

// DFlash2 two-tap grouped dynamic convolution along a block's rows:
//   out[t, c] = (base[0, c] + dyn[t, c / group]) * x[t, c]
//             + (t > 0 ? (base[1, c] + dyn[t, groups + c / group]) * x[t - 1, c] : 0)
// When `out_f16` is non-null, writes clamped FP16 directly to `out_f16` (and skips `out_dev` if null).
bool dyn_conv2(const float* x_dev,
               const float* dyn_dev,
               uint32_t ld_dyn,
               const float* base_dev,
               float* out_dev,
               uint32_t T,
               uint32_t H,
               uint32_t group,
               void* stream,
               std::string& err,
               uint16_t* out_f16 = nullptr);

// Fused DFlash2 post-block dyn_conv2 + in-place residual add + next RMSNorm in ONE launch!
// Updates resid_inout_dev[t, :] += conv_out[t, :] for t in [out_row_start..T) and writes
// xn_out_dev[t - out_row_start, :] = RMSNorm(resid_inout_dev[t, :]) * ln_w_dev
// (plus optional clamped FP16 copy to `xn_out_f16`!).
bool dyn_conv2_add_rmsnorm(const float* x_conv_dev,
                           const float* dyn_dev,
                           uint32_t ld_dyn,
                           const float* base_dev,
                           float* resid_inout_dev,
                           const float* ln_w_dev,
                           float* xn_out_dev,
                           uint32_t T,
                           uint32_t H,
                           uint32_t group,
                           float eps,
                           uint32_t out_row_start,
                           void* stream,
                           std::string& err,
                           uint16_t* xn_out_f16 = nullptr);

// Q/K RMSNorm (NO +1) + full head_dim NeoX half-split RoPE + write K & V (BF16) into circular ring at (pos0+t) % cap.
// If q_in == nullptr (commit mode), only K and V are processed and written to the ring.
// If pos0_dev != nullptr, reads pos0 from device memory (for CUDA Graph capture!).
// If kv_row_stride > 0, k_in and v_in advance by kv_row_stride floats per token (for fused [T, 2*KV] projections).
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
                        void* stream,
                        std::string& err,
                        const int32_t* pos0_dev = nullptr,
                        uint32_t kv_row_stride = 0u,
                        uint16_t* ring_k_sc = nullptr,
                        uint16_t* ring_v_sc = nullptr,
                        const uint32_t* count_dev = nullptr);

// Compact tap rows into dst_taps_dev[0..max_rows-1] according to device commit metadata
// (path_packed or branch_b_start) for graph-fused commit+draft!
bool compact_taps_by_meta(const float* src_taps_dev,
                          float* dst_taps_dev,
                          const DFlashCommitMeta* meta_dev,
                          uint32_t max_rows,
                          uint32_t row_floats,
                          void* stream,
                          std::string& err);

// Sliding-window GQA over BF16 or INT8 circular KV ring (4-warp parallel Split-KV, zero barriers inside KV loop).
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
                        float* split_scratch_dev = nullptr,
                        uint32_t split_scratch_floats = 0u,
                        const uint16_t* ring_k_sc = nullptr,
                        const uint16_t* ring_v_sc = nullptr,
                        uint16_t* out_f16_dev = nullptr);

// Exact 2-stage shared-memory log-softmax + top-K (id, log_prob) selection across vocab logits.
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
                   uint32_t sp_id_base = 0,
                   uint32_t sp_count = 0,
                   const int32_t* sp_ids_dev = nullptr,
                   const uint32_t* sp_count_dev = nullptr,
                   uint32_t total_vocab = 0,
                   float* out_lse_dev = nullptr,
                   uint32_t row0_top_k = 0u,
                   float output_multiplier = 1.0f);

// GPU lazy rank-256 bilinear candidate path selector (1 block x 512 threads).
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
                                void* stream,
                                std::string& err,
                                uint32_t alt_cont_steps = 0u,
                                float* out_conf_dev = nullptr,
                                float* out_conf_exp_dev = nullptr);

// GPU stochastic rank-256 bilinear candidate path sampler (1 block x 512 threads, zero graph recapture).
bool lazy_sample_candidate_path(const int32_t* cand_ids_dev,
                                const float* cand_lp_dev,
                                const float* cand_lse_dev,
                                const float* sel_h_dev,
                                const uint16_t* pred_cb_dev,
                                const uint16_t* succ_cb_dev,
                                const int32_t* anchor_tok_dev,
                                const DraftStochParams* stoch_params_dev,
                                const int32_t* pen_ids_dev,
                                const uint32_t* pen_counts_dev,
                                uint32_t n_pos,
                                uint32_t cand_stride,
                                uint32_t rank,
                                uint32_t vocab_size,
                                int32_t* out_tokens_dev,
                                float* out_probs_dev,
                                DraftPosDist* out_dists_dev,
                                void* stream,
                                std::string& err,
                                const DraftTreeConfig* tree_cfg_dev = nullptr,
                                TreeSpecDesc* out_tree_dev = nullptr,
                                float* out_conf_dev = nullptr,
                                float* out_conf_exp_dev = nullptr);

// Convert per-row top-K raw logits into normalized top-K log-probabilities + optional log-sum-exp (for SpecVocab).
bool topk_vals_to_logprobs(float* vals_inplace_dev,
                           float* out_lse_dev,
                           uint32_t batch,
                           uint32_t k,
                           void* stream,
                           std::string& err);

// Blackwell / Ampere+ FP16-activation NVFP4 DFlash2 GEMV + multi-projection fusion + fused 40K bitplane lm_head.
bool df2_fast_tc_supported();

bool df2_nvfp4_gemv_f16in(const ops::Nvfp4Matrix& w,
                          const uint16_t* x_f16_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);

bool df2_try_alloc_device(void*& out_dev, uint64_t bytes);
void df2_free_device(void* dev);

bool df2_nvfp4_conv_dyn_f16in_f16out(const ops::Nvfp4Matrix& conv_w,
                                     const uint16_t* x_f16_dev,
                                     const float* x_f32_dev,
                                     const float* base_dev,
                                     float* dyn_post_out_dev,
                                     uint32_t ld_dyn,
                                     uint16_t* out_f16_dev,
                                     uint32_t batch,
                                     uint32_t H,
                                     uint32_t group,
                                     void* stream,
                                     std::string& err);

bool df2_nvfp4_qkv_fused_f16in(const ops::Nvfp4Matrix& q_w,
                               const ops::Nvfp4Matrix& kv_w,
                               const uint16_t* x_f16_dev,
                               float* q_out_dev,
                               float* kv_out_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err);

bool df2_nvfp4_gate_up_swiglu_f16in_f16out(const ops::Nvfp4Matrix& gate_w,
                                           const ops::Nvfp4Matrix& up_w,
                                           const uint16_t* x_f16_dev,
                                           uint16_t* out_f16_dev,
                                           uint32_t batch,
                                           void* stream,
                                           std::string& err);

bool df2_nvfp4_commit_fc(const ops::Nvfp4Matrix& fc_w,
                         const float* taps_dev,
                         const DFlashCommitMeta* meta_dev,
                         float* ctx_raw_dev,
                         uint32_t max_rows,
                         void* stream,
                         std::string& err);

bool df2_nvfp4_commit_kv5_f16in(const ops::Nvfp4Matrix* kv_w5,
                                const uint16_t* ctx_f16_dev,
                                float* kv_all_out_dev,
                                const DFlashCommitMeta* meta_dev,
                                uint32_t max_rows,
                                void* stream,
                                std::string& err);

bool df2_qk_rope_ring_write_commit5(const float* kv_all_in_dev,
                                    const float* const* k_norm5,
                                    uint16_t* const* ring_k5,
                                    uint16_t* const* ring_v5,
                                    uint16_t* const* ring_k_sc5,
                                    uint16_t* const* ring_v_sc5,
                                    const DFlashCommitMeta* meta_dev,
                                    uint32_t max_rows,
                                    uint32_t ring_cap,
                                    uint32_t n_kv,
                                    uint32_t head_dim,
                                    float eps,
                                    double rope_theta,
                                    void* stream,
                                    std::string& err);

bool df2_lmhead_bp_topk_lse(const ops::Q6Matrix& lm_head,
                            uint32_t eff_vocab,
                            const int32_t* supp_ids_dev,
                            const uint32_t* supp_count_dev,
                            uint32_t max_supp,
                            const uint16_t* x_f16_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            float* scratch_dev,
                            int32_t* out_ids_dev,
                            float* out_lp_dev,
                            float* out_lse_dev,
                            void* stream,
                            std::string& err,
                            float output_multiplier = 1.0f);

}  // namespace dflash2_kernels

}  // namespace extensa::models::qwen4_moe
