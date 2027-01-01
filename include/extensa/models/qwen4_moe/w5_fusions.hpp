#pragma once

#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"

// Unified speculative accept + state-commit CUDA graph (EXTENSA_UNIFIED_SPEC_GRAPH, default OFF):
// on the eligible path, the accept -> GDN/PLE/QSA state-commit -> DFlash2 reseed tail runs as
// device-indirect kernels in ONE lazily-captured CUDA graph (<= 8 keys). When disabled, the
// engine runs the standard verify_accept_stochastic_batch_ex / host-greedy path unchanged.

namespace extensa::models::qwen4_moe {

// Parsed EXACTLY ONCE by unified_spec_graph_init() at engine init; unset/empty/0 = off,
// anything else = on. Never re-read in the token loop.
void unified_spec_graph_init();
bool unified_spec_graph_enabled();

// Pure-host eligibility decision for the unified spec graph (one comment per condition in the
// definition). Returns true only when the round's accept -> state-commit tail can run entirely
// as device-indirect spec-fold kernels inside one CUDA graph; every other round keeps the
// legacy path unchanged.
struct UnifiedSpecGraphInputs {
    bool all_vram_large_blackwell;  // large_blackwell_decode() && every expert VRAM-resident (flat-graph guard)
    bool drafter_active;            // DFlash2 drafter loaded (the tail reseeds its commit/anchor ring)
    bool constrained;               // grammar or tool_choice constraining this round
    bool host_rep_pen;              // repetition penalty NOT applied on GPU (host penalty cannot fold)
    bool greedy_relaxed;            // EXTENSA_SPEC_RELAXED entropy-gated greedy verify
    bool gpu_accept_ready;          // d_verify_res_ / d_verify_draft_ids_ verify slots live
    bool stoch_dists_ready;         // !has_stochastic_draft || the GPU stochastic selector produced dists
    bool gdn_fp16_state;            // FP16 GDN state (f16 / f16_inline fold variants only)
    bool dynamic_rope;             // nonzero multimodal RoPE delta is a captured scalar
    uint32_t eff_k;                 // stochastic target top-k (unified spec graph uses V <= 16 window)
    uint32_t V;                     // verify window size V_A + V_B
};
bool unified_spec_graph_eligible(const UnifiedSpecGraphInputs& in);

// Pure-host fill of one host-pinned VerifyAcceptParams from the round state. Mirrors the scalars
// the legacy greedy host loop / verify_accept_stochastic_batch_ex call receive, so the spec-fold
// kernels reproduce them bit-exactly. verify_ids holds 16 int32 entries (unified spec graph V <= 16).
void unified_spec_fill_params(kernels::VerifyAcceptParams& p,
                              uint64_t seed,
                              int32_t base_pos,
                              uint32_t V,
                              uint32_t V_A,
                              uint32_t V_B,
                              uint32_t eff_k,
                              uint32_t max_accept,
                              uint32_t branch_split,
                              bool has_stoch_draft,
                              bool use_block_verify,
                              float temperature,
                              float top_p,
                              float spec_relaxed_tau,
                              float spec_relaxed_entropy,
                              int32_t eos_id,
                              int32_t eot_id,
                              int32_t stop_tool_close_id,
                              const int32_t* verify_ids,
                              const TreeSpecDesc& tree);

// Host-side mirror of kernels::detail::qsa_rope_theta_scale_arg (ops_common.cuh): the QSA RoPE
// theta scale spec_fold_qsa_compact_and_append_all_layers_dev must receive (NOT raw rope_theta).
// Pure host math, identical formula; defined in engine_init.cpp so the .cpp orchestration code
// never has to include the __device__-bearing .cuh.
float unified_spec_qsa_theta_scale(double rope_theta, uint32_t n_rot);

}  // namespace extensa::models::qwen4_moe