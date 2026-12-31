#include "extensa/kit/spec_cost.hpp"

#include "extensa/core/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace extensa::kit {

SpecCostModel::SpecCostModel() { reset_all(); }

void SpecCostModel::reset_acceptance() {
    for (uint32_t j = 0u; j < kMaxSlots; ++j) {
        sigma[j] = 0.65f;
        draft_p_ema[j] = 0.65f;
        slot_obs[j] = 0u;
    }
    dflash2_acc_ema = 0.0f;
    dflash2_acc_obs = 0u;
}

void SpecCostModel::reset_all() {
    reset_acceptance();
    draft_overhead_ms = 1.2f;
    verify_fixed_ms = 11.5f;
    verify_var_unit_ms = 0.85f;
    nvme_miss_unit_ms = 0.0f;
    plain_step_ms = 0.0f;
    gpu_var_ms_per_tok = 0.0f;
    overlap_shadow_ms = 0.0f;
    overlap_model_active = false;
    cost_obs = 0u;
    plain_obs = 0u;
}

void SpecCostModel::configure_hybrid_tier(float draft_ms,
                                          float gpu_fixed_ms,
                                          float gpu_var_ms,
                                          float cpu_unit_ms,
                                          float shadow_ms) {
    if (!std::isfinite(draft_ms) || !std::isfinite(gpu_fixed_ms) || !std::isfinite(gpu_var_ms) ||
        !std::isfinite(cpu_unit_ms) || !std::isfinite(shadow_ms)) {
        return;
    }
    draft_overhead_ms = std::max(0.0f, draft_ms);
    verify_fixed_ms = std::max(0.1f, gpu_fixed_ms);
    gpu_var_ms_per_tok = std::max(0.0f, gpu_var_ms);
    verify_var_unit_ms = std::max(0.0f, cpu_unit_ms);
    overlap_shadow_ms = std::max(0.0f, shadow_ms);
    nvme_miss_unit_ms = 0.0f;
    plain_step_ms = 0.0f;
    overlap_model_active = true;
    cost_obs = 0u;
    plain_obs = 0u;
}

bool SpecCostModel::enabled() {
    return true;
}

float SpecCostModel::predict_step_ms(uint32_t W) const {
    if (W <= 1u) {
        if (overlap_model_active) {
            const float offload_1 = std::max(0.0f, verify_var_unit_ms) + std::max(0.0f, nvme_miss_unit_ms);
            const float exposed_1 = std::max(0.0f, offload_1 - std::max(0.0f, overlap_shadow_ms));
            const float model_1 = std::max(0.1f, verify_fixed_ms + exposed_1);
            const float res = (plain_obs > 0u && plain_step_ms > 0.1f) ? std::max(plain_step_ms, model_1) : model_1;
            return std::isfinite(res) ? std::max(0.1f, res) : 1e30f;
        }
        const float nvme_1 = std::max(0.0f, nvme_miss_unit_ms);
        const float model_1 = std::max(0.1f, verify_fixed_ms + nvme_1);
        const float res = (plain_obs > 0u && plain_step_ms > 0.1f) ? std::max(plain_step_ms, model_1) : model_1;
        return std::isfinite(res) ? std::max(0.1f, res) : 1e30f;
    }
    const uint64_t w_u64 = static_cast<uint64_t>(W);
    const float w_f = static_cast<float>(w_u64);
    const float n_tiles = static_cast<float>((w_u64 + static_cast<uint64_t>(kTcTileN) - 1ull) /
                                             static_cast<uint64_t>(kTcTileN));
    // Warm RAM misses amortize expert weight reads across consecutive tokens in a verify window
    // (~W^0.65 unique experts with Zipf routing locality), whereas cold NVMe misses scale ~linearly
    // with rejected draft tokens (W^1.0) so active SSD spikes never over-draft rejected tokens.
    const float cpu_pow = std::pow(w_f, 0.65f);
    const float nvme_pow = w_f;
    float res = 0.1f;
    if (overlap_model_active) {
        const float gpu_fixed = verify_fixed_ms * (1.0f + 0.55f * (n_tiles - 1.0f));
        const float gpu_var = gpu_var_ms_per_tok * static_cast<float>(w_u64 - 1ull);
        const float offload = std::max(0.0f, verify_var_unit_ms) * cpu_pow +
                              std::max(0.0f, nvme_miss_unit_ms) * nvme_pow;
        const float shadow = std::max(0.0f, overlap_shadow_ms) * n_tiles;
        const float exposed = std::max(0.0f, offload - shadow);
        res = draft_overhead_ms + gpu_fixed + gpu_var + exposed;
    } else {
        const float gpu_fixed = verify_fixed_ms * (1.0f + 0.65f * (n_tiles - 1.0f));
        const float gpu_linear = 0.015f * verify_fixed_ms * static_cast<float>(w_u64 - 2ull);
        const float cpu_var = verify_var_unit_ms * cpu_pow + std::max(0.0f, nvme_miss_unit_ms) * nvme_pow;
        res = draft_overhead_ms + gpu_fixed + gpu_linear + cpu_var;
    }
    return std::isfinite(res) ? std::max(0.1f, res) : 1e30f;
}

float SpecCostModel::calibrated_slot_prob(uint32_t j, float raw_p) const {
    if (!std::isfinite(raw_p)) {
        if (j < kMaxSlots && std::isfinite(sigma[j])) {
            return std::clamp(sigma[j], 0.01f, 0.99f);
        }
        return 0.35f;
    }
    const float rp = std::clamp(raw_p, 0.01f, 0.99f);
    if (j >= kMaxSlots || slot_obs[j] == 0u) return rp;
    const float s = std::isfinite(sigma[j]) ? std::clamp(sigma[j], 0.0f, 1.0f) : 0.65f;
    const float d = std::isfinite(draft_p_ema[j]) ? std::max(draft_p_ema[j], 0.15f) : 0.65f;
    const float n = static_cast<float>(slot_obs[j]);
    const float w = n / (n + 6.0f);
    const float ratio = std::clamp(s / d, 0.45f, 1.75f);
    const float cal = 1.0f + w * (ratio - 1.0f);
    return std::clamp(rp * cal, 0.02f, 0.99f);
}

float SpecCostModel::expected_accepted_drafts(uint32_t max_drafts) const {
    const uint32_t lim = std::min<uint32_t>(max_drafts, kMaxSlots);
    float cum = 1.0f;
    float exp_acc = 0.0f;
    for (uint32_t j = 0u; j < lim; ++j) {
        const float s = std::isfinite(sigma[j]) ? std::clamp(sigma[j], 0.0f, 1.0f) : 0.65f;
        cum *= s;
        exp_acc += cum;
    }
    return exp_acc;
}

float SpecCostModel::expected_accepted_ema() const {
    return (dflash2_acc_obs > 0u) ? dflash2_acc_ema : expected_accepted_drafts(7u);
}

uint32_t SpecCostModel::choose_verify_window(const float* draft_probs,
                                             uint32_t max_V,
                                             uint32_t min_V,
                                             bool stochastic) const {
    if (max_V <= 1u) return max_V;

    const bool allow_plain_bypass = (min_V == 1u);
    const uint32_t eff_min = allow_plain_bypass
                                 ? 2u
                                 : std::min<uint32_t>(std::max<uint32_t>(min_V, 2u), max_V);
    if (!allow_plain_bypass && max_V <= eff_min) return max_V;

    float cum_p = 1.0f;
    float exp_tok = 1.0f;
    uint32_t best_W = allow_plain_bypass ? 1u : eff_min;
    float best_rate = allow_plain_bypass ? (1.0f / predict_step_ms(1u)) : -1.0f;

    for (uint32_t W = 2u; W <= max_V; ++W) {
        const uint32_t j = W - 2u;
        float q_j = (j < kMaxSlots && std::isfinite(sigma[j])) ? std::clamp(sigma[j], 0.01f, 0.99f) : 0.35f;
        if (draft_probs != nullptr) {
            q_j = calibrated_slot_prob(j, draft_probs[j]);
        }
        if (stochastic && j == 0u && draft_probs != nullptr && std::isfinite(draft_probs[0])) {
            q_j = std::max(q_j, std::clamp(draft_probs[0], 0.02f, 0.99f));
        }
        cum_p *= q_j;
        exp_tok += cum_p;
        if (W < eff_min) continue;
        const float step_ms = predict_step_ms(W);
        const float rate = exp_tok / step_ms;
        if (rate > best_rate) {
            best_rate = rate;
            best_W = W;
        }
    }
    return best_W;
}

void SpecCostModel::observe_plain_step(float step_ms, float nvme_miss_ms) {
    if (std::isfinite(step_ms) && step_ms > 0.1f && step_ms < 500.0f) {
        const float alpha = (plain_obs < 8u) ? (1.0f / static_cast<float>(plain_obs + 1u)) : 0.15f;
        plain_step_ms = (plain_obs == 0u) ? step_ms : ((1.0f - alpha) * plain_step_ms + alpha * step_ms);
        ++plain_obs;
    }
    if (std::isfinite(nvme_miss_ms) && nvme_miss_ms >= 0.0f && nvme_miss_ms < 500.0f) {
        // Fast attack on SSD spikes (0.35), smooth decay (0.15) once RAM warms up.
        const float alpha_n = (nvme_miss_ms > nvme_miss_unit_ms) ? 0.35f : 0.15f;
        nvme_miss_unit_ms = (1.0f - alpha_n) * nvme_miss_unit_ms + alpha_n * nvme_miss_ms;
    }
}

void SpecCostModel::observe_round(uint32_t W_verified,
                                  uint32_t n_draft_verify,
                                  uint32_t matched_drafts,
                                  const float* draft_probs,
                                  float draft_plus_commit_ms,
                                  float verify_ms,
                                  float cpu_miss_ms,
                                  bool update_acceptance,
                                  float nvme_miss_ms) {
    if (std::isfinite(verify_ms) && verify_ms > 0.1f && verify_ms < 500.0f && W_verified >= 2u) {
        const float alpha_c = (cost_obs < 8u) ? (1.0f / static_cast<float>(cost_obs + 1u)) : 0.12f;
        if (std::isfinite(draft_plus_commit_ms) && draft_plus_commit_ms > 0.05f && draft_plus_commit_ms < 50.0f) {
            draft_overhead_ms = (cost_obs == 0u)
                ? draft_plus_commit_ms
                : ((1.0f - alpha_c) * draft_overhead_ms + alpha_c * draft_plus_commit_ms);
        }
        const uint64_t w_u64 = static_cast<uint64_t>(W_verified);
        const float w_f = static_cast<float>(w_u64);
        const float cpu_pow = std::pow(w_f, 0.65f);
        const float nvme_pow = w_f;
        const bool nvme_valid = std::isfinite(nvme_miss_ms);
        const float nvme_clamped = nvme_valid ? std::clamp(nvme_miss_ms, 0.0f, verify_ms * 0.90f) : 0.0f;
        if (nvme_valid && (nvme_clamped > 0.0f || nvme_miss_unit_ms > 0.0f)) {
            const float obs_nvme_unit = nvme_clamped / nvme_pow;
            const float alpha_n = (obs_nvme_unit > nvme_miss_unit_ms) ? 0.35f : 0.15f;
            nvme_miss_unit_ms = (1.0f - alpha_n) * nvme_miss_unit_ms + alpha_n * obs_nvme_unit;
        }
        const bool cpu_valid = std::isfinite(cpu_miss_ms);
        const float cpu_clamped = cpu_valid ? std::clamp(cpu_miss_ms, 0.0f, verify_ms * 0.85f) : 0.0f;
        const float n_tiles = static_cast<float>((w_u64 + static_cast<uint64_t>(kTcTileN) - 1ull) /
                                                 static_cast<uint64_t>(kTcTileN));
        if (cpu_valid) {
            if (overlap_model_active) {
                const float obs_var = cpu_clamped / cpu_pow;
                verify_var_unit_ms = (cost_obs == 0u)
                    ? obs_var
                    : ((1.0f - alpha_c) * verify_var_unit_ms + alpha_c * obs_var);
                const float shadow = std::max(0.0f, overlap_shadow_ms) * n_tiles;
                const float exposed_offload = std::max(0.0f, (cpu_clamped + nvme_clamped) - shadow);
                const float gpu_part = std::max(0.25f * verify_ms, verify_ms - exposed_offload);
                const float denom = 1.0f + 0.55f * (n_tiles - 1.0f);
                const float obs_fixed =
                    std::max(0.1f, gpu_part - gpu_var_ms_per_tok * static_cast<float>(w_u64 - 1ull)) / denom;
                verify_fixed_ms = (cost_obs == 0u)
                    ? obs_fixed
                    : ((1.0f - alpha_c) * verify_fixed_ms + alpha_c * obs_fixed);
            } else {
                const float tile_mult =
                    1.0f + 0.65f * (n_tiles - 1.0f) + 0.015f * static_cast<float>(w_u64 - 2ull);
                const float obs_fixed = std::max(verify_ms - cpu_clamped - nvme_clamped, 0.25f * verify_ms) / tile_mult;
                const float obs_var = cpu_clamped / cpu_pow;
                verify_fixed_ms = (cost_obs == 0u)
                    ? obs_fixed
                    : ((1.0f - alpha_c) * verify_fixed_ms + alpha_c * obs_fixed);
                verify_var_unit_ms = (cost_obs == 0u)
                    ? obs_var
                    : ((1.0f - alpha_c) * verify_var_unit_ms + alpha_c * obs_var);
            }
            ++cost_obs;
        }
    }

    if (update_acceptance && n_draft_verify > 0u) {
        const uint32_t lim = std::min<uint32_t>(n_draft_verify, kMaxSlots);
        const uint32_t clamped_matched = std::min<uint32_t>(matched_drafts, lim);
        const uint32_t obs_end = std::min<uint32_t>(clamped_matched + 1u, lim);
        for (uint32_t j = 0u; j < obs_end; ++j) {
            const float acc = (j < clamped_matched) ? 1.0f : 0.0f;
            const float alpha_a = (slot_obs[j] < 10u) ? (1.0f / static_cast<float>(slot_obs[j] + 2u)) : 0.08f;
            sigma[j] = (1.0f - alpha_a) * sigma[j] + alpha_a * acc;
            if (draft_probs != nullptr && std::isfinite(draft_probs[j])) {
                const float rp = std::clamp(draft_probs[j], 0.01f, 0.99f);
                draft_p_ema[j] = (1.0f - alpha_a) * draft_p_ema[j] + alpha_a * rp;
            }
            ++slot_obs[j];
        }
        // When 100% of verified drafts were accepted at a truncated window (lim < kMaxSlots) AND
        // the working set is warm in VRAM+RAM (near-zero SSD misses), gently thaw stale low
        // upper-slot sigma[lim..] so an earlier cold/high-entropy rejection never permanently traps
        // chosen_W at 3-4 while avoiding over-drafting rejected tokens during cold SSD reads.
        if (clamped_matched == lim && lim > 0u && lim < kMaxSlots && nvme_miss_unit_ms < 0.5f) {
            float tail_ref = std::clamp(sigma[lim - 1u], 0.35f, 0.96f);
            for (uint32_t j = lim; j < kMaxSlots; ++j) {
                tail_ref = std::clamp(tail_ref * 0.92f, 0.30f, 0.95f);
                if (sigma[j] < tail_ref) {
                    sigma[j] = 0.85f * sigma[j] + 0.15f * tail_ref;
                }
            }
        }
        const float alpha_e = (dflash2_acc_obs < 10u) ? (1.0f / static_cast<float>(dflash2_acc_obs + 1u)) : 0.08f;
        const float obs_acc = static_cast<float>(clamped_matched);
        dflash2_acc_ema =
            (dflash2_acc_obs == 0u) ? obs_acc : ((1.0f - alpha_e) * dflash2_acc_ema + alpha_e * obs_acc);
        ++dflash2_acc_obs;
    }
}

bool SamSkipController::env_enabled() {
    return extensa::env::parse_env_bool("EXTENSA_SAM_SKIP_DRAFT", true);
}

uint32_t SamSkipController::env_min_match() {
    return static_cast<uint32_t>(
        extensa::env::parse_env_i64("EXTENSA_SAM_SKIP_MIN_MATCH", 5, 3, 64, /*clamp=*/true));
}

bool SamSkipController::env_min_match_explicit() {
    return extensa::env::get_nonempty_env("EXTENSA_SAM_SKIP_MIN_MATCH") != nullptr;
}

bool SamSkipController::should_skip(uint32_t match_len,
                                    uint32_t min_match,
                                    bool stochastic,
                                    size_t context_len,
                                    bool explicit_min,
                                    bool from_prompt) const {
    uint32_t eff_min = min_match;
    if (!explicit_min) {
        if (!from_prompt) {
            eff_min = std::max<uint32_t>(eff_min, 14u);
        } else if (momentum_rounds == 0u) {
            if (context_len >= 4096u) {
                eff_min = std::max<uint32_t>(eff_min, 8u);
            } else if (context_len >= 512u) {
                eff_min = std::max<uint32_t>(eff_min, 6u);
            }
        }
    }
    if (stochastic) {
        const uint32_t stoch_min = std::max<uint32_t>(eff_min + 3u, 8u);
        if (match_len < stoch_min) return false;
        if (cooldown_rounds > 0u) return false;
        if (obs >= 1u && acc_ema < 0.50f) return false;
        return true;
    }
    if (match_len < eff_min) return false;
    if (cooldown_rounds > 0u) {
        if (miss_streak >= 2u || match_len < std::max<uint32_t>(eff_min + 7u, 12u)) return false;
        return true;
    }
    if (obs >= 1u && acc_ema < 0.50f) return false;
    return true;
}

bool SamSkipController::allow_wide_window(uint32_t match_len,
                                          uint32_t min_match,
                                          bool stochastic,
                                          bool from_prompt) const {
    if (stochastic) return false;
    if (from_prompt) {
        return (consecutive_full_hits >= 2u && match_len >= std::max<uint32_t>(min_match + 7u, 12u));
    }
    return (consecutive_full_hits >= 3u && match_len >= std::max<uint32_t>(min_match + 15u, 20u));
}

uint32_t SamSkipController::max_skip_verify_window(uint32_t match_len,
                                                   uint32_t min_match,
                                                   bool stochastic,
                                                   uint32_t max_v,
                                                   uint32_t max_wide_v,
                                                   bool from_prompt) const {
    if (allow_wide_window(match_len, min_match, stochastic, from_prompt)) {
        return max_wide_v;
    }
    if (!stochastic && momentum_rounds == 0u && match_len < min_match + 2u) {
        return std::min<uint32_t>(max_v, 6u);
    }
    return max_v;
}

void SamSkipController::observe_skip(uint32_t n_draft_verify, uint32_t matched_drafts) {
    ++skip_rounds;
    ++obs;
    const uint32_t denom = std::max<uint32_t>(1u, n_draft_verify);
    const float r_acc = std::min(1.0f, static_cast<float>(matched_drafts) / static_cast<float>(denom));
    const float alpha = (r_acc < 0.50f) ? 0.50f : 0.35f;
    acc_ema = (1.0f - alpha) * acc_ema + alpha * r_acc;

    if (n_draft_verify >= 7u && matched_drafts == n_draft_verify) {
        ++consecutive_full_hits;
    } else {
        consecutive_full_hits = 0u;
    }

    if (r_acc >= 0.65f && matched_drafts >= 4u) {
        momentum_rounds = 4u;
        miss_streak = 0u;
        cooldown_rounds = 0u;
    } else if (acc_ema < 0.50f || r_acc < 0.50f) {
        momentum_rounds = 0u;
        ++miss_streak;
        const uint32_t shift = std::min<uint32_t>(miss_streak - 1u, 2u);
        cooldown_rounds = 32u << shift;
        if (acc_ema >= 0.50f) acc_ema = 0.45f;
        ++backoff_events;
    }
}

void SamSkipController::observe_branch_b_win(uint32_t matched_drafts) {
    if (matched_drafts >= 3u) {
        cooldown_rounds = 0u;
        miss_streak = 0u;
        momentum_rounds = 4u;
        if (acc_ema < 0.70f) acc_ema = 0.70f;
    }
}

void SamSkipController::tick_dflash_round() {
    consecutive_full_hits = 0u;
    if (momentum_rounds > 0u) --momentum_rounds;
    if (cooldown_rounds > 0u) {
        --cooldown_rounds;
        if (cooldown_rounds == 0u && acc_ema < 0.55f) {
            acc_ema = 0.55f;
        }
    }
}

uint64_t MtpSpecCostModel::cold_expert_union(uint32_t depth,
                                             uint32_t experts,
                                             uint32_t top_k,
                                             uint32_t moe_layers) {
    const uint64_t touched = std::min<uint64_t>(experts, static_cast<uint64_t>(top_k) * depth);
    return static_cast<uint64_t>(moe_layers) * touched;
}

double MtpSpecCostModel::expected_speedup(uint32_t depth,
                                          double expected_accepted_tokens,
                                          const MtpSpecCost& cost) {
    if (depth == 0 || !std::isfinite(expected_accepted_tokens) || expected_accepted_tokens <= 0.0 ||
        !std::isfinite(cost.target_token_ms) || !std::isfinite(cost.draft_token_ms) ||
        !std::isfinite(cost.verify_ms) || !std::isfinite(cost.miss_per_expert_ms) ||
        !std::isfinite(cost.commit_ms) || cost.target_token_ms <= 0.0 || cost.draft_token_ms < 0.0 ||
        cost.verify_ms < 0.0 || cost.miss_per_expert_ms < 0.0 || cost.commit_ms < 0.0) {
        return 0.0;
    }
    const double saved_ms = expected_accepted_tokens * cost.target_token_ms;
    const double overhead_ms = depth * cost.draft_token_ms + cost.verify_ms +
                               cold_expert_union(depth, cost.experts, cost.top_k, cost.moe_layers) *
                                   cost.miss_per_expert_ms +
                               cost.commit_ms;
    if (!(overhead_ms > 0.0)) return 0.0;
    return saved_ms / overhead_ms;
}

uint32_t MtpSpecCostModel::recommend_depth(uint32_t max_depth,
                                           std::span<const double> expected_accepted_tokens_by_depth,
                                           const MtpSpecCost& cost) {
    max_depth = std::min<uint32_t>(max_depth, 3);
    max_depth = std::min<uint32_t>(max_depth,
                                   expected_accepted_tokens_by_depth.empty()
                                       ? 0u
                                       : static_cast<uint32_t>(expected_accepted_tokens_by_depth.size() - 1));
    for (uint32_t depth = max_depth; depth > 0; --depth) {
        if (expected_speedup(depth, expected_accepted_tokens_by_depth[depth], cost) >= 1.0) return depth;
    }
    return 0;
}

}  // namespace extensa::kit
