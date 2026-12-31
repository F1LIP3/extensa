#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace extensa::kit {

// Closed-Form Online Speculative Draft-Width Cost Model.
// Tracks live EMA per-slot conditional acceptance probabilities sigma[j] (calibrated against drafter probs)
// and measured step costs (fixed overhead D + fixed GPU verify cost + sublinear CPU MoE miss slope + N=8 TC stair).
// Picks W* = v* + 1 maximizing E[accepted(v) + 1] / (D + V(v + 1)).
struct SpecCostModel {
    static constexpr uint32_t kMaxSlots = 15u;
    static constexpr uint32_t kTcTileN = 8u;

    float sigma[kMaxSlots]{};
    float draft_p_ema[kMaxSlots]{};
    uint32_t slot_obs[kMaxSlots]{};

    float draft_overhead_ms{1.2f};
    float verify_fixed_ms{11.5f};
    float verify_var_unit_ms{0.85f};
    float nvme_miss_unit_ms{0.0f};
    float plain_step_ms{0.0f};
    float gpu_var_ms_per_tok{0.0f};
    float overlap_shadow_ms{0.0f};
    bool overlap_model_active{false};
    uint32_t cost_obs{0u};
    uint32_t plain_obs{0u};
    float dflash2_acc_ema{0.0f};
    uint32_t dflash2_acc_obs{0u};

    SpecCostModel();
    void reset_acceptance();
    void reset_all();

    // Seed hybrid GPU/CPU overlap cost priors (e.g. 8/12/16/32 GB tiers) where CPU+NVMe cold
    // misses hide behind `shadow_ms` of GPU work and expose only max(0, offload(W) - shadow_ms).
    void configure_hybrid_tier(float draft_ms,
                               float gpu_fixed_ms,
                               float gpu_var_ms,
                               float cpu_unit_ms,
                               float shadow_ms);

    static bool enabled();

    float predict_step_ms(uint32_t W) const;
    float calibrated_slot_prob(uint32_t j, float raw_p) const;
    float expected_accepted_drafts(uint32_t max_drafts = 7u) const;
    float expected_accepted_ema() const;
    // When `min_V == 1u`, W=1 (plain decode, zero draft overhead) is evaluated in the candidate set
    // so SSD-miss spikes or collapsing acceptance bypass drafting smoothly with zero thrashing.
    uint32_t choose_verify_window(const float* draft_probs,
                                  uint32_t max_V,
                                  uint32_t min_V = 3u,
                                  bool stochastic = false) const;
    void observe_plain_step(float step_ms, float nvme_miss_ms = 0.0f);
    void observe_round(uint32_t W_verified,
                       uint32_t n_draft_verify,
                       uint32_t matched_drafts,
                       const float* draft_probs,
                       float draft_plus_commit_ms,
                       float verify_ms,
                       float cpu_miss_ms,
                       bool update_acceptance = true,
                       float nvme_miss_ms = 0.0f);
};

// Adaptive SAM-Skip drafter controller (EXTENSA_SAM_SKIP_DRAFT=1/0, default 1;
// EXTENSA_SAM_SKIP_MIN_MATCH, default 5). Tracks live per-mode acceptance EMA, context-scaled
// match confidence, full-window verbatim streak (V<=8 -> V<=16 escalation), and fast backoff.
struct SamSkipController {
    float acc_ema{0.65f};
    uint32_t obs{0u};
    uint32_t cooldown_rounds{0u};
    uint32_t skip_rounds{0u};
    uint32_t backoff_events{0u};
    uint32_t consecutive_full_hits{0u};
    uint32_t momentum_rounds{0u};
    uint32_t miss_streak{0u};
    size_t prompt_len{0u};

    void reset() {
        acc_ema = 0.65f;
        obs = 0u;
        cooldown_rounds = 0u;
        skip_rounds = 0u;
        backoff_events = 0u;
        consecutive_full_hits = 0u;
        momentum_rounds = 0u;
        miss_streak = 0u;
        prompt_len = 0u;
    }

    static bool env_enabled();
    static uint32_t env_min_match();
    static bool env_min_match_explicit();

    bool should_skip(uint32_t match_len,
                     uint32_t min_match,
                     bool stochastic,
                     size_t context_len = 0u,
                     bool explicit_min = false,
                     bool from_prompt = true) const;

    bool allow_wide_window(uint32_t match_len,
                           uint32_t min_match,
                           bool stochastic,
                           bool from_prompt = true) const;

    uint32_t max_skip_verify_window(uint32_t match_len,
                                    uint32_t min_match,
                                    bool stochastic,
                                    uint32_t max_v,
                                    uint32_t max_wide_v,
                                    bool from_prompt = true) const;

    void observe_skip(uint32_t n_draft_verify, uint32_t matched_drafts);
    void observe_branch_b_win(uint32_t matched_drafts);
    void tick_dflash_round();
};

// Analytical MTP speculative depth cost model (cold-expert union + break-even speedup check).
struct MtpSpecCost {
    double target_token_ms{0.0};
    double draft_token_ms{0.0};
    double verify_ms{0.0};
    double miss_per_expert_ms{0.0};
    double commit_ms{0.0};
    uint32_t experts{512};
    uint32_t top_k{10};
    uint32_t moe_layers{28};
};

class MtpSpecCostModel {
public:
    static uint64_t cold_expert_union(uint32_t depth,
                                      uint32_t experts = 512,
                                      uint32_t top_k = 10,
                                      uint32_t moe_layers = 28);
    static double expected_speedup(uint32_t depth,
                                   double expected_accepted_tokens,
                                   const MtpSpecCost& cost);
    static uint32_t recommend_depth(uint32_t max_depth,
                                    std::span<const double> expected_accepted_tokens_by_depth,
                                    const MtpSpecCost& cost);
};

}  // namespace extensa::kit
