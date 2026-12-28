#pragma once

// Lossless draft-vocab pruning + adaptive MTP depth controller for Mistral 5 native MTP (Wave 3).
//
// WHY THIS IS LOSSLESS: the target model's verify() still scores the full 262,144-row vocab, so the
// draft LM head only PROPOSES candidates. Pruning the draft head to a contiguous token-ID prefix
// can change draft quality (speed) but never a single output token.
//
// TEKKEN v15 TOKEN ID LAYOUT (verified against TiktokenTokenizer::load_tekken in
// src/tokenizer/tiktoken_bpe.cpp and tests/test_mistral5_tekken.cpp):
//   IDs [0 .. 999]        special/control tokens (default_num_special_tokens = 1000)
//   IDs [1000 .. 1255]    single-byte tokens (vocab ranks 0..255; the loader enforces rank == byte)
//   IDs [1256 .. 262143]  BPE merges in rank order: vocab rank r takes ID r + 1000, and rank order
//                         IS merge-priority order (lower rank = learned earlier = more frequent in
//                         the training corpus). Total vocab = 262,144.
// A contiguous prefix [0 .. V_draft) with V_draft >= 2048 (1024-aligned, above the byte block)
// therefore covers ALL special tokens + ALL 256 byte tokens + the top (V_draft - 1256) BPE merges.
//
// vs Basalt v0.11.0 (data/draft-vocab/mistral5-mtp.txt): Basalt uses 32,768 SCATTERED ids picked by
// empirical frequency in 417 logged conversations (38,818 distinct tokens observed) — that needs a
// gather indirection in the GEMV. This policy uses the contiguous rank-ordered prefix instead:
// zero copy, zero repacking, zero extra VRAM, and the existing bit-plane registry already accepts
// row-prefix views (lookup_q6_bitplane checks w.rows <= total_rows).
//
// INTEGRATION in src/models/mistral5/engine_decode.cpp draft_token() — 3 lines:
//   1. auto draft_head = MtpDraftVocabPolicy::prefix_view(head_.q6, draft_vocab_rows_);
//      (draft_vocab_rows_ = MtpDraftVocabPolicy::draft_vocab_rows(cfg_.vocab_size), cached at init)
//   2. pass draft_head instead of head_.q6 to gemv_q6_lmhead_screened_topk_batch /
//      gemv_q6_lmhead_topk_batch below; verify() keeps using the full head_.q6 (untouched).
//   3. after each verify round: adaptive_.report_verify(drafted, accepted, verify_ms) and
//      drafter_.set_max_depth(adaptive_.optimal_max_depth()); per draft step call
//      adaptive_.should_continue_drafting(depth, prob, margin) to early-stop the round.
//
// Expected effect (Wave 2 measured ~0.40-0.58 ms per draft step scoring all 262,144 rows / 630 MB):
// V_draft = 32,768 reads 78.8 MB (1/8) -> ~0.055 ms per draft step, saving ~1.0 ms per K=3 round.

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <span>
#include <string>

namespace extensa::models::mistral5 {

// Tekken v15 layout constants (see header comment).
constexpr uint32_t kTekkenNumSpecial = 1000;                     // special/control token IDs [0, 1000)
constexpr uint32_t kTekkenByteTokens = 256;                      // single-byte token IDs [1000, 1256)
constexpr uint32_t kTekkenFirstMergeId = kTekkenNumSpecial + kTekkenByteTokens;  // 1256
constexpr uint32_t kTekkenVocabSize = 262144;                    // Mistral 5 total vocab rows
constexpr uint32_t kDraftVocabAlignment = 1024;                  // row alignment (16 rows/CTA kernels)
constexpr uint32_t kDraftVocabDefault = 65536;                   // EXTENSA_M5_DRAFT_VOCAB default (1/4 vocab)

// Coverage of the contiguous draft prefix [0, rows) over the Tekken ID space.
struct MtpDraftVocabCoverage {
    uint32_t rows{0};            // prefix length (draft LM head rows scored)
    uint32_t special_covered{0}; // special tokens inside the prefix (max 1000)
    uint32_t bytes_covered{0};   // single-byte tokens inside the prefix (max 256)
    uint32_t merges_covered{0};  // top BPE merges (by rank) inside the prefix
    uint32_t merges_total{0};    // total BPE merges in the full vocab
    double merge_fraction{0.0};  // merges_covered / merges_total
    double vocab_fraction{0.0};  // rows / full vocab rows
    bool all_specials{false};    // every special token is draftable
    bool all_bytes{false};       // every byte token is draftable (byte-fallback drafts keep working)
};

// Computes the safe draft-vocab row count and zero-copy Q6Matrix prefix sub-views.
class MtpDraftVocabPolicy {
public:
    // Smallest 1024-aligned prefix that still covers every special and byte token: 2048.
    static constexpr uint32_t min_rows() { return 2 * kDraftVocabAlignment; }

    // Round up to the kernel row alignment (multiple of 1024, hence of the 16-rows/CTA grid).
    static uint32_t align_rows(uint32_t rows);

    // Draft head rows for a model with `vocab_rows` lm_head rows. Reads EXTENSA_M5_DRAFT_VOCAB
    // once (cached): unset/empty/invalid -> kDraftVocabDefault; a value >= vocab_rows disables
    // pruning (full head); a value below min_rows() clamps up to min_rows(). Result is always
    // 1024-aligned and within [min_rows(), vocab_rows] (vocab_rows itself aligned up first).
    static uint32_t draft_vocab_rows(uint32_t vocab_rows);
    // Test hook: same logic with an explicit override (<= 0 = use the default, no env read).
    static uint32_t draft_vocab_rows_for(uint32_t vocab_rows, long override_rows);

    // Coverage report for a prefix length (already aligned/clamped by the caller if desired).
    static MtpDraftVocabCoverage coverage(uint32_t rows, uint32_t vocab_rows = kTekkenVocabSize);

    // Validate a prefix length for a given vocab; fills err on failure.
    static bool validate(uint32_t rows, uint32_t vocab_rows, std::string& err);

    // Zero-copy prefix sub-view of an lm_head Q6Matrix: identical device pointers, only `rows`
    // sliced to the first `rows` entries (clamped to head.rows; no-op when rows >= head.rows).
    // Valid for every layout because each row is self-contained:
    //   Q6Block1024 : row r occupies blocks[r * (cols/1024) * 800 ..] + row_scales[r]
    //   bit-plane   : same per-row layout after the in-place repack; lookup_q6_bitplane explicitly
    //                 accepts prefix views (w.rows <= registered total_rows)
    //   NVFP4       : data/group_scales/row_scales are all per-row
    // The caller must keep the original allocation alive; the view owns nothing.
    static ops::Q6Matrix prefix_view(const ops::Q6Matrix& head, uint32_t rows);

    // Bytes read per draft step for a prefix view (Q6 blocks + row scales), for cost projections.
    static uint64_t prefix_bytes(const ops::Q6Matrix& head, uint32_t rows);
};

// Lightweight zero-alloc adaptive depth controller for native MTP draft rounds.
//
// Tracks live EMAs of the per-depth acceptance probability p_accept[d] (d = 0..3), the draft-step
// time T_draft, and the verify cost, then decides:
//   - should_continue_drafting(depth, top1_prob, margin): per-step early stop inside a round, and
//   - optimal_max_depth(): the K in 1..4 maximizing expected tok/s, or 0 when no K beats plain
//     decode (the plain-decode floor: speculative drafting is disabled rather than slowed down).
//
// Expected-tokens model for depth K (standard speculative-decoding chain):
//   E[accepted]_K = sum_{i=1..K} prod_{j=0..i-1} p_accept[j]   (plus 1 bonus target token)
//   round_ms(K)   = K * T_draft + T_verify_base + (K + 1) * T_verify_per_token
//   speedup(K)    = (1 + E[accepted]_K) * T_target / round_ms(K)
// Depths with no acceptance samples yet use the configurable prior (default 0.5) so the controller
// warm-starts instead of disabling drafting before it has seen a single round.
class MtpAdaptiveDepth {
public:
    static constexpr uint32_t kMaxDepth = 4;

    struct CostModel {
        double target_token_ms{0.0};      // plain decode step (EMA via report_target_step)
        double draft_token_ms{0.0};       // one MTP draft step with the pruned head (EMA)
        double verify_base_ms{0.0};       // caller-set fixed overhead per verify round (default 0)
        double verify_per_token_ms{0.0};  // EMA of verify_ms / window_tokens from report_verify
    };

    explicit MtpAdaptiveDepth(float ema_alpha = 0.2f);

    // Configuration.
    void set_max_depth(uint32_t depth) { max_depth_ = depth > kMaxDepth ? kMaxDepth : depth; }
    uint32_t max_depth() const { return max_depth_; }
    void set_min_draft_prob(float p) { min_prob_ = p; }
    float min_draft_prob() const { return min_prob_; }
    void set_min_margin(float m) { min_margin_ = m; }
    float min_margin() const { return min_margin_; }
    // Cumulative top-k probability thresholds required BEFORE paying for a 2nd/3rd draft step
    // (asymmetric from min_draft_prob: keeping an already-computed draft only pays marginal verify
    // cost, whereas chaining pays an extra mtp_step + draft_token + verify row).
    void set_chain_probs(float chain_prob_1, float chain_prob_2, float min_keep_deep = 0.55f) {
        chain_prob_1_ = chain_prob_1;
        chain_prob_2_ = chain_prob_2;
        min_keep_deep_ = min_keep_deep;
    }
    float chain_prob(uint32_t next_depth) const {
        return next_depth <= 1 ? chain_prob_1_ : chain_prob_2_;
    }
    void set_cost_model(const CostModel& cost) { cost_ = cost; }
    const CostModel& cost_model() const { return cost_; }
    // Prior acceptance probability for depths with no samples yet (warm start).
    void set_prior_accept(float p) { prior_accept_ = p; }
    float prior_accept() const { return prior_accept_; }
    void reset();

    // Feed one draft step: its wall time and the draft distribution's top-1 probability and
    // top1-minus-top2 logit margin (margin < 0 treated as 0). Updates T_draft EMA.
    void report_draft_step(float top1_prob, float margin, double draft_ms);

    // Feed one finished verify round: `drafted` tokens were proposed, `accepted` of them accepted
    // (accepted <= drafted), and the round's verify wall time with its window length. Updates the
    // p_accept[d] EMAs (a draft at depth d counts as accepted iff accepted > d), the verify EMAs
    // and the target-token EMA when plain decode times are reported via report_target_step.
    void report_verify(uint32_t drafted, uint32_t accepted, double verify_ms, uint32_t window_tokens);
    // Feed one finished end-to-end speculative round (draft + verify + commit wall time in ms)
    // when `drafted` tokens in [1..kMaxDepth] were verified and `accepted <= drafted` matched.
    // Updates per-depth acceptance EMAs, observed tok/ms per depth, and the reversible cooldown
    // floor (temporarily pausing MTP for 32 tokens only when depth-0 acceptance collapses below
    // 15% over >= 16 rounds, never permanently disabling speculation on a cold start).
    void report_round(uint32_t drafted, uint32_t accepted, double round_ms);
    void report_target_step(double target_ms);

    // Returns true when MTP is temporarily paused in plain-decode cooldown (consumes 1 step).
    bool consume_cooldown_step();
    bool in_cooldown() const { return cooldown_remaining_ > 0; }

    // Decision 1 (after computing draft at `depth`): keep the already-computed token in the verify
    // window? `cum_prob` is the product of top-k probabilities for steps 0..depth.
    bool should_keep_draft(uint32_t depth, float top1_prob, float cum_prob) const;

    // Decision 2 (before paying for another mtp_step at `next_depth >= 1`): should we chain to
    // `next_depth` given the cumulative probability `cum_prob` of depths 0..next_depth-1?
    // Applies cumulative confidence gating plus an online measured-throughput guard (with
    // periodic re-probing on ultra-confident tokens so the controller adapts across phase shifts).
    bool should_chain_next(uint32_t next_depth, float cum_prob) const;

    // Per-step early stop inside a draft round. Returns false when:
    //   1. depth >= current max_depth (round is long enough), or
    //   2. top1_prob is non-finite or below the probability threshold, or
    //   3. the top1-top2 logit margin is below the margin threshold, or
    //   4. the marginal value check fails: p_accept[depth] * T_target <= T_draft (one more draft
    //      step costs more than it saves in expectation) — only evaluated once both EMAs exist.
    bool should_continue_drafting(uint32_t depth, float top1_prob, float margin) const;

    // Expected accepted tokens (excluding the bonus token) for a round of depth K, from the EMAs.
    double expected_accepted(uint32_t depth) const;
    // Expected round wall time in ms for depth K under the current cost model.
    double expected_round_ms(uint32_t depth) const;
    // Expected speedup vs plain decode for depth K; 0 when the cost model is incomplete.
    double expected_speedup(uint32_t depth) const;
    // Argmax_K expected_speedup(K) over K in 1..max_depth(); returns 0 when no K reaches speedup
    // >= 1 (plain-decode floor). When the cost model has no timing values yet (target/draft/verify
    // all zero) there is not enough data to judge, so it returns max_depth() unchanged.
    uint32_t optimal_max_depth() const;

    // EMA accessors (tests + stats reporting).
    float acceptance_ema(uint32_t depth) const { return depth < kMaxDepth ? p_accept_[depth] : 0.0f; }
    uint32_t acceptance_samples(uint32_t depth) const { return depth < kMaxDepth ? p_samples_[depth] : 0; }
    // State-restore / test hook: set one depth's acceptance EMA directly (value clamped to [0, 1]).
    void set_acceptance_ema(uint32_t depth, float value, uint32_t samples = 1);

private:
    float ema_alpha_;
    uint32_t max_depth_{2};
    float min_prob_{0.25f};
    float min_margin_{0.75f};
    float chain_prob_1_{0.92f};
    float chain_prob_2_{0.90f};
    float min_keep_deep_{0.55f};
    float prior_accept_{0.5f};
    float p_accept_[kMaxDepth]{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t p_samples_[kMaxDepth]{0, 0, 0, 0};
    double round_ms_ema_[kMaxDepth + 1]{};
    double emitted_ema_[kMaxDepth + 1]{};
    uint32_t round_samples_[kMaxDepth + 1]{};
    uint32_t total_rounds_{0};
    uint32_t cooldown_remaining_{0};
    CostModel cost_;
    uint32_t draft_samples_{0};
    uint32_t verify_samples_{0};
    uint32_t target_samples_{0};
};

}  // namespace extensa::models::mistral5
