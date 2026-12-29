#pragma once

#include "extensa/models/qwen4_moe/ops_types.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::qwen4_moe {
struct DraftPosDist;
}  // namespace extensa::models::qwen4_moe

namespace extensa::models::qwen4_moe::kernels {

// Fast GPU argmax over vocab logits -> single int32_t token ID on device.
bool argmax_f32(const float* logits_dev, uint32_t n, int32_t* out_idx_dev, void* stream, std::string& err);

// Multi-CTA batched GPU argmax over `batch` rows of `vocab` logits (64 tiles/row across all SMs).
// `scratch_dev` needs >= batch * 64 * 8 bytes (e.g., 4 KB for batch=8).
bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err);

// Multi-CTA batched GPU top-K extraction (top_k <= 64, 64 tiles/row, warp ballot-filtered bitonic merge).
// Eliminates 8 MB pageable logits D2H + CPU nth_element on sampled (temp > 0) decode!
// `scratch_dev` needs >= batch * 64 * 64 * 8 bytes (256 KB for batch=8).
bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err);

// SPEC-09 §3.2: On-GPU exact sequential-equivalent repetition penalty across `batch` verify rows!
// `pen_ids_dev[0..n_pen-1]` must contain UNIQUE token IDs in [0, vocab); `pen_counts_dev[i]` is the base occurrence
// count in recent_tokens (may be 0 for tokens appearing only in `draft_ids_dev`).
// For row r in [0..batch-1], adds occurrences in `draft_ids_dev[0..min(r, n_draft)-1]` and applies `/ rp` or `* rp`
// that many times, bit-exact with sequential host penalty application.
bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err);

// Stage 2 + Track B1/C1/C2 On-GPU Exact Stochastic Verification:
// Supports linear (Token-Level Leviathan-Chen OR Sun et al. Block Verification) AND arbitrary V<=8 multi-branch
// trees (Sequoia without-replacement residual cascade + SpecTr-GBV Traversal Verification), plus 7-warp parallel
// counterfactual overlap telemetry (p=0 & p>=1) and stochastic ReAnchor p_rej capture in ONE CTA launch & ONE D2H!
bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const extensa::models::qwen4_moe::DraftPosDist* draft_dists_dev,
                                    bool has_stoch_draft,
                                    bool use_block_verify,
                                    float temperature,
                                    float top_p,
                                    uint64_t seed,
                                    int32_t base_pos,
                                    int32_t eos_id,
                                    int32_t eot_id,
                                    VerifyAcceptResult* out_res_dev,
                                    void* stream,
                                    std::string& err,
                                    TreeSpecDesc tree = {});

// Unit-test helper: evaluate device philox_u01 across N (seed, pos, purpose) tuples.
bool test_philox_u01_gpu(uint64_t seed,
                         const uint32_t* pos_dev,
                         const uint32_t* purpose_dev,
                         uint32_t count,
                         float* out_u01_dev,
                         void* stream,
                         std::string& err);

}  // namespace extensa::models::qwen4_moe::kernels
