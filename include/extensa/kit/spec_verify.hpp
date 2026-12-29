#pragma once

#include "extensa/kit/spec_tree.hpp"

#include <cstdint>
#include <string>

namespace extensa::kit {

// Extended GPU speculative verify entry point supporting exact linear (Leviathan-Chen / Sun et al.
// Block Verification), arbitrary V<=8 multi-branch trees (Sequoia without-replacement + SpecTr-GBV),
// 7-warp counterfactual overlap telemetry, stochastic ReAnchor capture, and opt-in FLy relaxed mode.
bool verify_accept_stochastic_batch_ex(const int32_t* tk_ids_dev,
                                       const float* tk_vals_dev,
                                       uint32_t V,
                                       uint32_t eff_k,
                                       const int32_t* draft_ids_dev,
                                       const DraftPosDist* draft_dists_dev,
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
                                       TreeSpecDesc tree = {},
                                       float spec_relaxed_tau = 0.0f,
                                       float spec_relaxed_entropy = 1.2f,
                                       bool greedy_relaxed = false);

// Lossless GPU speculative verify wrapper (spec_relaxed_tau == 0.0f).
bool verify_accept_stochastic_batch(const int32_t* tk_ids_dev,
                                    const float* tk_vals_dev,
                                    uint32_t V,
                                    uint32_t eff_k,
                                    const int32_t* draft_ids_dev,
                                    const DraftPosDist* draft_dists_dev,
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

}  // namespace extensa::kit
