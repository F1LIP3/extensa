// CPU-only standalone tests for the Mistral 5 lossless draft-vocab pruning policy and the adaptive
// MTP depth controller (include/extensa/models/mistral5/mtp_fast_draft.hpp). No GPU, no CUDA:
//   g++ -O2 -std=c++20 -Iinclude src/models/mistral5/mtp_fast_draft.cpp
//       tests/test_mistral5_mtp_fast_draft.cpp -o /tmp/test_mtp_fast_draft
//   /tmp/test_mtp_fast_draft
#include "extensa/models/mistral5/mtp_fast_draft.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using extensa::models::mistral5::MtpAdaptiveDepth;
using extensa::models::mistral5::MtpDraftVocabCoverage;
using extensa::models::mistral5::MtpDraftVocabPolicy;
using extensa::models::mistral5::kDraftVocabAlignment;
using extensa::models::mistral5::kDraftVocabDefault;
using extensa::models::mistral5::kTekkenByteTokens;
using extensa::models::mistral5::kTekkenFirstMergeId;
using extensa::models::mistral5::kTekkenNumSpecial;
using extensa::models::mistral5::kTekkenVocabSize;
// Fully qualified: GCC's nested-namespace-definition lookup quirk hides `extensa::ops` from
// unqualified-ish lookups inside namespaces (same reason the header uses relative `ops::`).
using ::extensa::ops::Q6Matrix;

int g_failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

bool near(double a, double b, double tol = 1e-9) { return std::fabs(a - b) <= tol; }

// ------------------------------------------------------------- Tekken layout ----

void test_tekken_coverage() {
  std::printf("tekken prefix coverage\n");
  // Full vocab: 1000 specials + 256 bytes + 260888 merges = 262144.
  CHECK(kTekkenNumSpecial == 1000);
  CHECK(kTekkenFirstMergeId == 1256);
  CHECK(kTekkenVocabSize == 262144);
  CHECK(kTekkenVocabSize - kTekkenFirstMergeId == 260888);

  // Default 65536 prefix: all specials + all bytes + top 64280 merges (24.64% of merges, 1/4 vocab).
  const MtpDraftVocabCoverage cov = MtpDraftVocabPolicy::coverage(kDraftVocabDefault);
  CHECK(cov.rows == 65536);
  CHECK(cov.special_covered == 1000);
  CHECK(cov.bytes_covered == 256);
  CHECK(cov.merges_covered == 65536 - 1256);
  CHECK(cov.merges_total == 260888);
  CHECK(cov.all_specials && cov.all_bytes);
  CHECK(near(cov.vocab_fraction, 0.25));
  CHECK(near(cov.merge_fraction, 64280.0 / 260888.0, 1e-12));

  // Minimum valid prefix 2048: still covers every special and byte token + 792 top merges.
  const MtpDraftVocabCoverage min_cov = MtpDraftVocabPolicy::coverage(2048);
  CHECK(min_cov.all_specials && min_cov.all_bytes);
  CHECK(min_cov.merges_covered == 2048 - 1256);

  // Boundary 1256: exactly specials + bytes, zero merges.
  const MtpDraftVocabCoverage boundary = MtpDraftVocabPolicy::coverage(1256);
  CHECK(boundary.all_bytes && boundary.merges_covered == 0);

  // 1024 (below the byte block end): byte coverage is partial -> correctly flagged.
  const MtpDraftVocabCoverage partial = MtpDraftVocabPolicy::coverage(1024);
  CHECK(partial.all_specials && !partial.all_bytes);
  CHECK(partial.bytes_covered == 24);

  // Full vocab covers everything.
  const MtpDraftVocabCoverage full = MtpDraftVocabPolicy::coverage(kTekkenVocabSize);
  CHECK(full.merges_covered == 260888 && near(full.merge_fraction, 1.0) && near(full.vocab_fraction, 1.0));

  // 65536 prefix: top 64280 merges (24.6%).
  const MtpDraftVocabCoverage wide = MtpDraftVocabPolicy::coverage(65536);
  CHECK(wide.merges_covered == 65536 - 1256);
  CHECK(near(wide.merge_fraction, 64280.0 / 260888.0, 1e-12));
}

// ------------------------------------------------------- row policy & env var ----

void test_row_policy() {
  std::printf("draft vocab row policy\n");
  CHECK(MtpDraftVocabPolicy::align_rows(0) == 0);
  CHECK(MtpDraftVocabPolicy::align_rows(1) == 1024);
  CHECK(MtpDraftVocabPolicy::align_rows(1024) == 1024);
  CHECK(MtpDraftVocabPolicy::align_rows(1025) == 2048);
  CHECK(MtpDraftVocabPolicy::align_rows(32768) == 32768);
  CHECK(MtpDraftVocabPolicy::min_rows() == 2048);

  // Default and overrides (pure logic hook, no env).
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, -1) == 65536);
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, 0) == 65536);
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, 32768) == 32768);
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, 50000) == 50176);  // aligned up
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, 1000) == 2048);    // clamped up
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, 262144) == 262144);  // full head
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(kTekkenVocabSize, 999999) == 262144);
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows_for(0, 65536) == 0);

  // Validation.
  std::string err;
  CHECK(MtpDraftVocabPolicy::validate(65536, kTekkenVocabSize, err));
  CHECK(MtpDraftVocabPolicy::validate(32768, kTekkenVocabSize, err));
  CHECK(MtpDraftVocabPolicy::validate(2048, kTekkenVocabSize, err));
  CHECK(!MtpDraftVocabPolicy::validate(0, kTekkenVocabSize, err));
  CHECK(!MtpDraftVocabPolicy::validate(1000, kTekkenVocabSize, err));   // not 1024-aligned
  CHECK(!MtpDraftVocabPolicy::validate(1024, kTekkenVocabSize, err));   // cuts the byte block
  CHECK(!MtpDraftVocabPolicy::validate(263168, kTekkenVocabSize, err)); // exceeds vocab

  // Environment override EXTENSA_M5_DRAFT_VOCAB.
  auto set_env = [](const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
      unsetenv(name);
    } else {
      setenv(name, val, 1);
    }
#endif
  };
  set_env("EXTENSA_M5_DRAFT_VOCAB", nullptr);
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 65536);
  set_env("EXTENSA_M5_DRAFT_VOCAB", "32768");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 32768);
  set_env("EXTENSA_M5_DRAFT_VOCAB", "1000");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 2048);  // clamped to min
  set_env("EXTENSA_M5_DRAFT_VOCAB", "999999");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 262144);  // full head
  set_env("EXTENSA_M5_DRAFT_VOCAB", "abc");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 65536);  // invalid -> default
  set_env("EXTENSA_M5_DRAFT_VOCAB", "12x");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 65536);  // trailing junk -> default
  set_env("EXTENSA_M5_DRAFT_VOCAB", "0");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 65536);  // non-positive -> default
  set_env("EXTENSA_M5_DRAFT_VOCAB", "-5");
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 65536);
  set_env("EXTENSA_M5_DRAFT_VOCAB", nullptr);
  CHECK(MtpDraftVocabPolicy::draft_vocab_rows(kTekkenVocabSize) == 65536);
}

// ------------------------------------------------------------- zero-copy view ----

void test_prefix_view() {
  std::printf("zero-copy Q6 prefix view\n");
  // Realistic Mistral 5 lm_head shape: 262144 rows x 3072 cols Q6Block1024.
  // row_bytes = 3 * 800 = 2400 B + 4 B row scale = 2404 B/row -> 630,194,176 B (~630 MB) full.
  static uint8_t blocks[64];
  static float scales[8];
  Q6Matrix head;
  head.blocks = blocks;
  head.row_scales = scales;
  head.rows = kTekkenVocabSize;
  head.cols = 3072;

  CHECK(head.row_bytes() == 2400);
  CHECK(MtpDraftVocabPolicy::prefix_bytes(head, kTekkenVocabSize) == 262144ull * 2404ull);
  CHECK(MtpDraftVocabPolicy::prefix_bytes(head, 32768) == 32768ull * 2404ull);
  // 630 MB -> 78.8 MB: exactly 1/8 of the draft LM head traffic.
  CHECK(MtpDraftVocabPolicy::prefix_bytes(head, 32768) * 8ull ==
        MtpDraftVocabPolicy::prefix_bytes(head, kTekkenVocabSize));
  CHECK(MtpDraftVocabPolicy::prefix_bytes(head, 32768) == 78774272ull);  // 75.1 MiB

  const Q6Matrix view = MtpDraftVocabPolicy::prefix_view(head, 32768);
  CHECK(view.blocks == head.blocks);          // zero copy: same device pointers
  CHECK(view.row_scales == head.row_scales);
  CHECK(view.rows == 32768);
  CHECK(view.cols == head.cols);
  CHECK(view.bf16_ref == head.bf16_ref);
  CHECK(view.nvfp4_gscales == head.nvfp4_gscales);
  CHECK(view.data_bytes() == 32768ull * 2400ull);

  // No-op cases return the head unchanged.
  CHECK(MtpDraftVocabPolicy::prefix_view(head, 0).rows == head.rows);
  CHECK(MtpDraftVocabPolicy::prefix_view(head, kTekkenVocabSize).rows == head.rows);
  CHECK(MtpDraftVocabPolicy::prefix_view(head, 999999).rows == head.rows);

  // A bit-plane style head (same per-row layout after in-place repack) slices identically;
  // lookup_q6_bitplane in gemv_q6_lmhead.cu accepts w.rows <= registered total_rows.
  Q6Matrix bitplane = head;
  const Q6Matrix bp_view = MtpDraftVocabPolicy::prefix_view(bitplane, 65536);
  CHECK(bp_view.blocks == bitplane.blocks && bp_view.rows == 65536);
}

// ------------------------------------------------- should_continue_drafting ----

void test_early_stop() {
  std::printf("adaptive early-stop decisions\n");
  MtpAdaptiveDepth ctl(0.2f);
  ctl.set_max_depth(4);
  ctl.set_min_draft_prob(0.25f);
  ctl.set_min_margin(0.75f);

  // Probability threshold across the requested p1 values (no cost data yet).
  CHECK(ctl.should_continue_drafting(0, 0.25f, 1.0f));   // boundary: >= min continues
  CHECK(!ctl.should_continue_drafting(0, 0.24f, 1.0f));
  CHECK(ctl.should_continue_drafting(0, 0.58f, 1.0f));
  CHECK(ctl.should_continue_drafting(0, 0.75f, 1.0f));
  CHECK(ctl.should_continue_drafting(0, 0.90f, 1.0f));
  // Margin threshold.
  CHECK(!ctl.should_continue_drafting(0, 0.90f, 0.74f));
  CHECK(ctl.should_continue_drafting(0, 0.90f, 0.75f));  // boundary
  // Depth caps.
  CHECK(!ctl.should_continue_drafting(4, 0.90f, 1.0f));  // kMaxDepth
  ctl.set_max_depth(2);
  CHECK(ctl.should_continue_drafting(1, 0.90f, 1.0f));
  CHECK(!ctl.should_continue_drafting(2, 0.90f, 1.0f));  // max_depth
  ctl.set_max_depth(4);
  // Non-finite inputs never continue.
  CHECK(!ctl.should_continue_drafting(0, NAN, 1.0f));
  CHECK(!ctl.should_continue_drafting(0, 0.90f, NAN));

  // Marginal value check: with timing data, a depth whose acceptance EMA cannot pay for the
  // draft step stops early even with confident logits.
  MtpAdaptiveDepth valued(0.2f);
  valued.set_max_depth(4);
  valued.set_min_draft_prob(0.0f);
  valued.set_min_margin(0.0f);
  MtpAdaptiveDepth::CostModel cost;
  cost.target_token_ms = 5.0;
  cost.draft_token_ms = 0.0625;
  valued.set_cost_model(cost);
  valued.set_acceptance_ema(0, 0.01f);  // 0.01 * 5.0 ms = 0.05 ms saved < 0.0625 ms cost
  CHECK(!valued.should_continue_drafting(0, 0.99f, 5.0f));
  valued.set_acceptance_ema(0, 0.5f);   // 0.5 * 5.0 ms = 2.5 ms saved > cost
  CHECK(valued.should_continue_drafting(0, 0.99f, 5.0f));
  // Depths without samples skip the marginal check (warm start).
  MtpAdaptiveDepth warm(0.2f);
  warm.set_min_draft_prob(0.0f);
  warm.set_min_margin(0.0f);
  warm.set_cost_model(cost);
  CHECK(warm.should_continue_drafting(0, 0.99f, 5.0f));
}

// ----------------------------------------------------- optimal depth selection ----

// Independent reimplementation of the documented cost model, used to cross-check the controller.
struct ExpectedMath {
  double target_ms, draft_ms, verify_base_ms, verify_per_token_ms;
  double p[4];
  double round_ms(uint32_t k) const {
    return k * draft_ms + verify_base_ms + (k + 1) * verify_per_token_ms;
  }
  double expected_accepted(uint32_t k) const {
    double e = 0.0, chain = 1.0;
    for (uint32_t i = 0; i < k; ++i) { chain *= p[i]; e += chain; }
    return e;
  }
  double speedup(uint32_t k) const { return (1.0 + expected_accepted(k)) * target_ms / round_ms(k); }
  uint32_t argmax(uint32_t max_k) const {
    uint32_t best = 0;
    double best_s = 1.0;
    for (uint32_t k = 1; k <= max_k; ++k)
      if (speedup(k) > best_s) { best_s = speedup(k); best = k; }
    return best;
  }
};

void check_depth_case(const char* name, const double p[4], uint32_t want_depth) {
  MtpAdaptiveDepth ctl(0.2f);
  ctl.set_max_depth(4);
  MtpAdaptiveDepth::CostModel cost;
  cost.target_token_ms = 5.0;        // 200 tok/s plain decode
  cost.draft_token_ms = 0.0625;      // pruned head: 0.50 ms full-head step / 8
  cost.verify_base_ms = 5.0;         // one batched target pass over the window
  cost.verify_per_token_ms = 0.5f;   // per-extra-window-token activation cost
  ctl.set_cost_model(cost);
  for (uint32_t d = 0; d < 4; ++d) ctl.set_acceptance_ema(d, static_cast<float>(p[d]));

  ExpectedMath math{5.0, 0.0625, 5.0, 0.5, {p[0], p[1], p[2], p[3]}};
  std::printf("  %-22s p1=%.2f speedups K1..K4: %.3f %.3f %.3f %.3f -> K=%u (want %u)\n", name, p[0],
              math.speedup(1), math.speedup(2), math.speedup(3), math.speedup(4),
              ctl.optimal_max_depth(), want_depth);
  // Cross-check the controller against the independent formula at every depth
  // (acceptance EMAs are stored as float, so allow float-rounding slack).
  for (uint32_t k = 1; k <= 4; ++k) {
    CHECK(near(ctl.expected_accepted(k), math.expected_accepted(k), 1e-5));
    CHECK(near(ctl.expected_round_ms(k), math.round_ms(k), 1e-9));
    CHECK(near(ctl.expected_speedup(k), math.speedup(k), 1e-5));
  }
  CHECK(ctl.optimal_max_depth() == math.argmax(4));
  CHECK(ctl.optimal_max_depth() == want_depth);
}

void test_optimal_depth() {
  std::printf("adaptive optimal max_depth\n");
  // No timing data: keeps the configured depth instead of guessing.
  MtpAdaptiveDepth cold(0.2f);
  cold.set_max_depth(3);
  CHECK(cold.optimal_max_depth() == 3);
  CHECK(cold.expected_speedup(1) == 0.0);

  // The requested p1 sweep: higher acceptance -> deeper optimal draft.
  const double p_low[4] = {0.25, 0.25, 0.25, 0.25};
  const double p_mid[4] = {0.58, 0.50, 0.45, 0.40};
  const double p_high[4] = {0.75, 0.70, 0.65, 0.55};
  const double p_vhigh[4] = {0.90, 0.88, 0.85, 0.82};
  const double p_floor[4] = {0.05, 0.05, 0.05, 0.05};
  check_depth_case("p1=0.25", p_low, 1);
  check_depth_case("p1=0.58", p_mid, 2);
  check_depth_case("p1=0.75", p_high, 3);
  check_depth_case("p1=0.90", p_vhigh, 4);
  check_depth_case("p1=0.05 (floor)", p_floor, 0);  // never below plain decode

  // EMA tracking from real verify reports: accepted > d marks depth d accepted.
  MtpAdaptiveDepth ctl(1.0f);  // alpha = 1: EMA == latest sample, fully deterministic
  ctl.report_verify(/*drafted=*/4, /*accepted=*/2, /*verify_ms=*/7.0, /*window_tokens=*/5);
  CHECK(ctl.acceptance_ema(0) == 1.0f && ctl.acceptance_ema(1) == 1.0f);
  CHECK(ctl.acceptance_ema(2) == 0.0f && ctl.acceptance_ema(3) == 0.0f);
  CHECK(ctl.acceptance_samples(0) == 1 && ctl.acceptance_samples(3) == 1);
  CHECK(near(ctl.cost_model().verify_per_token_ms, 7.0 / 5.0));
  ctl.report_verify(4, 4, 6.0, 5);
  CHECK(ctl.acceptance_ema(3) == 1.0f);
  CHECK(near(ctl.cost_model().verify_per_token_ms, 6.0 / 5.0));
  // accepted clamps to drafted; zero-window reports are ignored for timing.
  ctl.report_verify(2, 9, 5.0, 0);
  CHECK(ctl.acceptance_ema(1) == 1.0f);
  CHECK(near(ctl.cost_model().verify_per_token_ms, 6.0 / 5.0));
  // Draft/target step EMAs.
  ctl.report_draft_step(0.9f, 2.0f, 0.0625);
  ctl.report_target_step(5.0);
  CHECK(near(ctl.cost_model().draft_token_ms, 0.0625));
  CHECK(near(ctl.cost_model().target_token_ms, 5.0));
  ctl.report_draft_step(0.9f, 2.0f, -1.0);  // invalid samples ignored
  ctl.report_target_step(NAN);
  CHECK(near(ctl.cost_model().draft_token_ms, 0.0625));
  CHECK(near(ctl.cost_model().target_token_ms, 5.0));
  // Reset clears EMAs but keeps configuration.
  ctl.reset();
  CHECK(ctl.acceptance_samples(0) == 0 && ctl.cost_model().target_token_ms == 0.0);
  CHECK(ctl.max_depth() == 2);  // default config survived reset
}

// ------------------------------------------------------- projected tok/s math ----

void test_projected_toks_per_sec() {
  std::printf("projected K2/K3 tok/s (pruned vs full draft head)\n");
  // Wave 2 measured draft step scoring all 262144 rows: ~0.40-0.58 ms; use 0.50 ms mid.
  // Pruned to 32768 rows (1/8 of the bytes): 0.50 / 8 = 0.0625 ms.
  const double target_ms = 5.0;       // 200 tok/s plain decode baseline
  const double draft_full_ms = 0.50;
  const double draft_pruned_ms = draft_full_ms / 8.0;
  const double verify_base_ms = 5.0;  // one batched target pass per round
  const double verify_tok_ms = 0.5;
  const double p[3] = {0.75, 0.70, 0.65};

  auto round_toks_per_sec = [&](uint32_t k, double draft_ms) {
    double e = 0.0, chain = 1.0;
    for (uint32_t i = 0; i < k; ++i) { chain *= p[i]; e += chain; }
    const double round_ms = k * draft_ms + verify_base_ms + (k + 1) * verify_tok_ms;
    return (1.0 + e) / round_ms * 1000.0;
  };

  const double plain = 1000.0 / target_ms;
  const double k2_full = round_toks_per_sec(2, draft_full_ms);
  const double k2_pruned = round_toks_per_sec(2, draft_pruned_ms);
  const double k3_full = round_toks_per_sec(3, draft_full_ms);
  const double k3_pruned = round_toks_per_sec(3, draft_pruned_ms);
  std::printf("  plain %.1f | K2 full %.1f -> pruned %.1f | K3 full %.1f -> pruned %.1f tok/s\n",
              plain, k2_full, k2_pruned, k3_full, k3_pruned);

  CHECK(k2_pruned > k2_full);
  CHECK(k3_pruned > k3_full);
  CHECK(k3_pruned > plain);
  // K=3 round draft overhead: 3 x 0.50 = 1.50 ms -> 3 x 0.0625 = 0.1875 ms, saving ~1.31 ms.
  CHECK(near(3 * (draft_full_ms - draft_pruned_ms), 1.3125, 1e-12));
  // Pruning saves ~1.0+ ms per K3 round even at the conservative 0.40 ms full-head measurement.
  CHECK(3 * (0.40 - 0.40 / 8.0) > 1.0);
}

void test_asymmetric_chain_and_cooldown() {
  std::printf("asymmetric chain gating & reversible cooldown\n");
  MtpAdaptiveDepth ctl(0.2f);
  ctl.set_max_depth(3);
  ctl.set_min_draft_prob(0.52f);
  ctl.set_chain_probs(0.92f, 0.90f, 0.55f);

  // Depth 0: uncertain token aborts, medium keeps K=1 without chaining, ultra-high keeps AND chains.
  CHECK(!ctl.should_keep_draft(0, 0.40f, 0.40f));
  CHECK(ctl.should_keep_draft(0, 0.65f, 0.65f));
  CHECK(!ctl.should_chain_next(1, 0.65f));
  CHECK(!ctl.should_chain_next(1, 0.85f));
  CHECK(ctl.should_chain_next(1, 0.94f));
  // Depth 1 -> 2 requires high cumulative prob.
  CHECK(ctl.should_keep_draft(1, 0.70f, 0.94f * 0.70f));
  CHECK(!ctl.should_chain_next(2, 0.94f * 0.70f));
  CHECK(ctl.should_chain_next(2, 0.96f * 0.95f));

  // If K=2 rounds run slower in tok/ms than K=1 rounds over >= 4 rounds, chaining to depth 1
  // throttles off except on periodic ultra-confident re-probes.
  for (int i = 0; i < 6; ++i) {
    ctl.report_round(1, 1, 4.9);  // 2.0 / 4.9 = 0.408 tok/ms
    ctl.report_round(2, 1, 6.2);  // 2.0 / 6.2 = 0.323 tok/ms (< K1)
  }
  CHECK(!ctl.should_chain_next(1, 0.94f));  // throttled

  // Reversible plain-decode cooldown: collapsing depth-0 acceptance (< 15% over 16+ rounds)
  // triggers a 32-token cooldown, then recovers automatically (never permanently killed).
  MtpAdaptiveDepth floor(0.2f);
  floor.set_max_depth(3);
  for (int i = 0; i < 16; ++i) floor.report_round(1, 0, 5.0);
  CHECK(floor.in_cooldown());
  int paused = 0;
  while (floor.consume_cooldown_step()) ++paused;
  CHECK(paused == 32);
  CHECK(!floor.in_cooldown());

  // Reset clears cooldown and all round EMAs.
  floor.report_round(1, 0, 5.0);
  floor.reset();
  CHECK(!floor.in_cooldown() && floor.acceptance_samples(0) == 0);
}

int run_mtp_fast_draft_tests() {
  test_tekken_coverage();
  test_row_policy();
  test_prefix_view();
  test_early_stop();
  test_optimal_depth();
  test_projected_toks_per_sec();
  test_asymmetric_chain_and_cooldown();

  if (g_failures == 0) {
    std::printf("Mistral 5 MTP fast-draft tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "Mistral 5 MTP fast-draft tests failed: %d checks\n", g_failures);
  return 1;
}

}  // namespace

void test_mistral5_mtp_fast_draft() {
  if (run_mtp_fast_draft_tests() != 0) std::abort();
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main() { return run_mtp_fast_draft_tests(); }
#endif
