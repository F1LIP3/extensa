#include "extensa/models/mistral5/mtp_fast_draft.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace extensa::models::mistral5 {

uint32_t MtpDraftVocabPolicy::align_rows(uint32_t rows) {
    const uint64_t aligned = (static_cast<uint64_t>(rows) + kDraftVocabAlignment - 1u) /
                             kDraftVocabAlignment * kDraftVocabAlignment;
    return static_cast<uint32_t>(std::min<uint64_t>(aligned, UINT32_MAX));
}

uint32_t MtpDraftVocabPolicy::draft_vocab_rows(uint32_t vocab_rows) {
    // Init-time only: integrators cache the result (never call this in the token loop).
    long override_rows = -1;
    if (const char* env = std::getenv("EXTENSA_M5_DRAFT_VOCAB"); env && *env) {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && parsed > 0) override_rows = parsed;
    }
    return draft_vocab_rows_for(vocab_rows, override_rows);
}

uint32_t MtpDraftVocabPolicy::draft_vocab_rows_for(uint32_t vocab_rows, long override_rows) {
    if (vocab_rows == 0) return 0;
    const long requested = override_rows > 0 ? override_rows : static_cast<long>(kDraftVocabDefault);
    if (static_cast<uint64_t>(requested) >= vocab_rows) return vocab_rows;  // full head: pruning off
    uint32_t rows = align_rows(static_cast<uint32_t>(requested));
    rows = std::max(rows, min_rows());
    return std::min(rows, vocab_rows);
}

MtpDraftVocabCoverage MtpDraftVocabPolicy::coverage(uint32_t rows, uint32_t vocab_rows) {
    MtpDraftVocabCoverage cov;
    cov.rows = std::min(rows, vocab_rows);
    cov.special_covered = std::min(cov.rows, kTekkenNumSpecial);
    cov.bytes_covered = cov.rows > kTekkenNumSpecial
                            ? std::min(cov.rows - kTekkenNumSpecial, kTekkenByteTokens)
                            : 0u;
    const uint32_t merges_total = vocab_rows > kTekkenFirstMergeId ? vocab_rows - kTekkenFirstMergeId : 0u;
    cov.merges_total = merges_total;
    cov.merges_covered = cov.rows > kTekkenFirstMergeId
                             ? std::min(cov.rows - kTekkenFirstMergeId, merges_total)
                             : 0u;
    cov.merge_fraction = merges_total ? static_cast<double>(cov.merges_covered) / merges_total : 0.0;
    cov.vocab_fraction = vocab_rows ? static_cast<double>(cov.rows) / vocab_rows : 0.0;
    cov.all_specials = cov.rows >= kTekkenNumSpecial;
    cov.all_bytes = cov.rows >= kTekkenFirstMergeId;
    return cov;
}

bool MtpDraftVocabPolicy::validate(uint32_t rows, uint32_t vocab_rows, std::string& err) {
    if (rows == 0) {
        err = "draft vocab rows must be non-zero";
        return false;
    }
    if (rows % kDraftVocabAlignment != 0) {
        err = "draft vocab rows must be aligned to " + std::to_string(kDraftVocabAlignment);
        return false;
    }
    if (rows < min_rows()) {
        err = "draft vocab rows below " + std::to_string(min_rows()) +
              " would cut into the single-byte token block [1000, 1256)";
        return false;
    }
    if (rows > vocab_rows) {
        err = "draft vocab rows exceed the lm_head row count";
        return false;
    }
    return true;
}

ops::Q6Matrix MtpDraftVocabPolicy::prefix_view(const ops::Q6Matrix& head,
                                                uint32_t rows) {
    if (head.rows == 0 || rows == 0 || rows >= head.rows) return head;  // no-op / invalid input
    ops::Q6Matrix view = head;  // same device pointers: zero copy, zero extra VRAM
    view.rows = rows;
    return view;
}

uint64_t MtpDraftVocabPolicy::prefix_bytes(const ops::Q6Matrix& head, uint32_t rows) {
    const uint64_t n = std::min<uint64_t>(rows, head.rows);
    if (head.is_nvfp4())
        return n * ((head.cols >> 1) + (head.cols >> 4) + sizeof(float));
    return n * (head.row_bytes() + sizeof(float));
}

// ---------------------------------------------------------------------------

MtpAdaptiveDepth::MtpAdaptiveDepth(float ema_alpha) : ema_alpha_(ema_alpha) {
    if (!(ema_alpha_ > 0.0f && ema_alpha_ <= 1.0f)) ema_alpha_ = 0.2f;
}

void MtpAdaptiveDepth::reset() {
    for (uint32_t d = 0; d < kMaxDepth; ++d) {
        p_accept_[d] = 0.0f;
        p_samples_[d] = 0;
    }
    for (uint32_t d = 0; d <= kMaxDepth; ++d) {
        round_ms_ema_[d] = 0.0;
        emitted_ema_[d] = 0.0;
        round_samples_[d] = 0;
    }
    total_rounds_ = 0;
    cooldown_remaining_ = 0;
    cost_ = CostModel{};
    draft_samples_ = verify_samples_ = target_samples_ = 0;
}

namespace {
inline float ema_update(float old, float sample, float alpha) {
    return old + alpha * (sample - old);
}
inline double ema_update(double old, double sample, float alpha) {
    return old + static_cast<double>(alpha) * (sample - old);
}
}  // namespace

void MtpAdaptiveDepth::report_draft_step(float top1_prob, float margin, double draft_ms) {
    (void)top1_prob;
    (void)margin;  // per-step values are judged by should_continue_drafting at proposal time
    if (std::isfinite(draft_ms) && draft_ms > 0.0) {
        cost_.draft_token_ms = draft_samples_ ? ema_update(cost_.draft_token_ms, draft_ms, ema_alpha_)
                                              : draft_ms;
        ++draft_samples_;
    }
}

void MtpAdaptiveDepth::report_verify(uint32_t drafted, uint32_t accepted, double verify_ms,
                                     uint32_t window_tokens) {
    accepted = std::min(accepted, drafted);
    const uint32_t depths = std::min(drafted, kMaxDepth);
    for (uint32_t d = 0; d < depths; ++d) {
        const float sample = accepted > d ? 1.0f : 0.0f;
        p_accept_[d] = p_samples_[d] ? ema_update(p_accept_[d], sample, ema_alpha_) : sample;
        ++p_samples_[d];
    }
    if (std::isfinite(verify_ms) && verify_ms > 0.0 && window_tokens > 0) {
        const double per_token = verify_ms / window_tokens;
        cost_.verify_per_token_ms = verify_samples_
                                        ? ema_update(cost_.verify_per_token_ms, per_token, ema_alpha_)
                                        : per_token;
        ++verify_samples_;
    }
}

void MtpAdaptiveDepth::report_round(uint32_t drafted, uint32_t accepted, double round_ms) {
    if (drafted == 0 || drafted > kMaxDepth) return;
    accepted = std::min(accepted, drafted);
    ++total_rounds_;
    for (uint32_t d = 0; d < drafted; ++d) {
        const float sample = accepted > d ? 1.0f : 0.0f;
        p_accept_[d] = p_samples_[d] ? ema_update(p_accept_[d], sample, ema_alpha_) : sample;
        ++p_samples_[d];
    }
    if (std::isfinite(round_ms) && round_ms > 0.0) {
        const double emitted = 1.0 + static_cast<double>(accepted);
        round_ms_ema_[drafted] = round_samples_[drafted]
                                     ? ema_update(round_ms_ema_[drafted], round_ms, ema_alpha_)
                                     : round_ms;
        emitted_ema_[drafted] = round_samples_[drafted]
                                    ? ema_update(emitted_ema_[drafted], emitted, ema_alpha_)
                                    : emitted;
        ++round_samples_[drafted];
    }
    // Reversible plain-decode floor: only pause MTP if depth-0 acceptance stays below 15% over
    // at least 16 verified rounds, and only for a 32-token cooldown before re-probing.
    constexpr uint32_t kMinFloorSamples = 16;
    constexpr float kCollapseAccept = 0.15f;
    constexpr uint32_t kCooldownTokens = 32;
    if (p_samples_[0] >= kMinFloorSamples && p_accept_[0] < kCollapseAccept) {
        cooldown_remaining_ = kCooldownTokens;
        p_samples_[0] = 0;  // re-evaluate fresh after cooldown
    }
}

void MtpAdaptiveDepth::report_target_step(double target_ms) {
    if (std::isfinite(target_ms) && target_ms > 0.0) {
        cost_.target_token_ms = target_samples_
                                    ? ema_update(cost_.target_token_ms, target_ms, ema_alpha_)
                                    : target_ms;
        ++target_samples_;
    }
}

bool MtpAdaptiveDepth::consume_cooldown_step() {
    if (cooldown_remaining_ == 0) return false;
    --cooldown_remaining_;
    return true;
}

bool MtpAdaptiveDepth::should_keep_draft(uint32_t depth, float top1_prob, float cum_prob) const {
    if (depth >= max_depth_ || depth >= kMaxDepth) return false;
    if (!std::isfinite(top1_prob) || !std::isfinite(cum_prob)) return false;
    if (depth == 0) return top1_prob >= min_prob_;
    return top1_prob >= min_keep_deep_ && cum_prob >= min_prob_;
}

bool MtpAdaptiveDepth::should_chain_next(uint32_t next_depth, float cum_prob) const {
    if (next_depth == 0 || next_depth >= max_depth_ || next_depth >= kMaxDepth) return false;
    if (!std::isfinite(cum_prob) || cum_prob < chain_prob(next_depth)) return false;
    // Once we have enough rounds at both `next_depth` and `next_depth + 1`, verify that chaining
    // actually beats staying at `next_depth` in measured tok/ms (with a periodic re-probe on
    // ultra-confident tokens so phase shifts from prose -> code/JSON recover immediately).
    constexpr uint32_t kMinChainSamples = 4;
    const uint32_t prev_k = next_depth;
    const uint32_t next_k = next_depth + 1;
    if (round_samples_[prev_k] >= kMinChainSamples && round_samples_[next_k] >= kMinChainSamples &&
        round_ms_ema_[prev_k] > 0.0 && round_ms_ema_[next_k] > 0.0) {
        const double tps_prev = emitted_ema_[prev_k] / round_ms_ema_[prev_k];
        const double tps_next = emitted_ema_[next_k] / round_ms_ema_[next_k];
        if (tps_next < tps_prev) {
            const bool reprobe = (total_rounds_ % 32u == 0u) && cum_prob >= 0.96f;
            if (!reprobe) return false;
        }
    }
    // Also guard against collapsing deeper-step acceptance even before full timing stabilization.
    if (p_samples_[next_depth] >= kMinChainSamples && p_accept_[next_depth] < 0.35f) {
        const bool reprobe = (total_rounds_ % 32u == 0u) && cum_prob >= 0.96f;
        if (!reprobe) return false;
    }
    return true;
}

bool MtpAdaptiveDepth::should_continue_drafting(uint32_t depth, float top1_prob, float margin) const {
    if (depth >= max_depth_ || depth >= kMaxDepth) return false;
    if (!std::isfinite(top1_prob) || top1_prob < min_prob_) return false;
    if (!std::isfinite(margin) || margin < min_margin_) return false;
    // Marginal value: one more draft step must save more than it costs in expectation.
    if (cost_.target_token_ms > 0.0 && cost_.draft_token_ms > 0.0 && p_samples_[depth] > 0) {
        if (static_cast<double>(p_accept_[depth]) * cost_.target_token_ms <= cost_.draft_token_ms)
            return false;
    }
    return true;
}

double MtpAdaptiveDepth::expected_accepted(uint32_t depth) const {
    if (depth == 0 || depth > kMaxDepth) return 0.0;
    double expected = 0.0;
    double chain = 1.0;
    for (uint32_t i = 0; i < depth; ++i) {
        const double p = p_samples_[i] ? static_cast<double>(p_accept_[i])
                                       : static_cast<double>(prior_accept_);
        chain *= p;
        expected += chain;
    }
    return expected;
}

double MtpAdaptiveDepth::expected_round_ms(uint32_t depth) const {
    if (depth == 0 || depth > kMaxDepth) return 0.0;
    return depth * cost_.draft_token_ms + cost_.verify_base_ms +
           (depth + 1) * cost_.verify_per_token_ms;
}

double MtpAdaptiveDepth::expected_speedup(uint32_t depth) const {
    if (depth == 0 || depth > kMaxDepth) return 0.0;
    if (!(cost_.target_token_ms > 0.0) || !(cost_.draft_token_ms > 0.0)) return 0.0;
    const double round_ms = expected_round_ms(depth);
    if (!(round_ms > 0.0) || !std::isfinite(round_ms)) return 0.0;
    const double speedup = (1.0 + expected_accepted(depth)) * cost_.target_token_ms / round_ms;
    return std::isfinite(speedup) ? speedup : 0.0;
}

void MtpAdaptiveDepth::set_acceptance_ema(uint32_t depth, float value, uint32_t samples) {
    if (depth >= kMaxDepth) return;
    p_accept_[depth] = std::clamp(value, 0.0f, 1.0f);
    p_samples_[depth] = samples;
}

uint32_t MtpAdaptiveDepth::optimal_max_depth() const {
    // Not enough timing data to judge: keep the configured depth rather than guess.
    if (!(cost_.target_token_ms > 0.0) || !(cost_.draft_token_ms > 0.0) ||
        (!(cost_.verify_base_ms > 0.0) && !(cost_.verify_per_token_ms > 0.0)))
        return max_depth_;
    uint32_t best_depth = 0;
    double best_speedup = 1.0;  // plain-decode floor: only beat it, never drop below it
    for (uint32_t k = 1; k <= max_depth_ && k <= kMaxDepth; ++k) {
        const double speedup = expected_speedup(k);
        if (speedup > best_speedup) {
            best_speedup = speedup;
            best_depth = k;
        }
    }
    return best_depth;
}

}  // namespace extensa::models::mistral5
