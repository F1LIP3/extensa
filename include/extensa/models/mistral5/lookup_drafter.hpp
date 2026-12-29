#pragma once

#include "extensa/models/mistral5/mtp.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::tokenizer {
class TiktokenTokenizer;
}  // namespace extensa::tokenizer

namespace extensa::models::mistral5 {

// Which lookup strategy produced a draft (reported through LookupDrafter::draft's out_strategy
// and fed back through record_outcome).
enum class LookupStrategy : uint8_t {
  kNone = 0,
  kSuffix = 1,  // exact multi-length suffix match (n = 16..3, longest first), chained
  kCycle = 2,   // periodic cycle, period 2..128 with >= 2 consecutive repetitions
  kTable = 3,   // delimited-row column template + numeric/alpha step, periodic row stride
                // P in {1,2,3,4,5,6,8} with multi-row chained lookahead (needs vocab codec)
};

// Row strides probed by the table strategy, smallest first. For each P the drafter compares
// row r against rows r-P and r-2P: all non-numeric fields must match exactly and every numeric
// column must step by a constant delta = val(r-P) - val(r-2P). P=1 catches adjacent-row
// arithmetic tables; P=4 catches JSON arrays whose categorical columns cycle with period 4.
constexpr int kTablePeriods[] = {1, 2, 3, 4, 5, 6, 8};
constexpr int kTableNumPeriods = 7;
constexpr int kTableMaxPeriod = 8;

// Greedy pattern / suffix / cycle / numeric-step lookup drafter (Basalt v0.11.0 style, B <= 32).
// Proposes up to kMaxDraft tokens on CPU in microseconds whenever the recent context repeats or
// follows a deterministic pattern. Greedy speculation is mathematically lossless: the target
// model verifies every drafted token against its exact argmax, so a false positive only wastes
// a verify row, never quality. All buffers are pre-allocated; draft() performs zero allocations.
// Single-threaded: one instance per decode stream.
class LookupDrafter {
public:
  static constexpr int kMaxDraft = 31;         // matches a B = 32 verify window
  static constexpr int kMaxMatch = 32;         // longest suffix match considered
  static constexpr uint32_t kMaxPeriod = 128;  // longest cycle period detected

  // ring_capacity: tokens of history retained (rounded up to a power of two, default 64K).
  // table_capacity: ngram hash slots (rounded up to a power of two, default 256K).
  explicit LookupDrafter(size_t ring_capacity = 65536, size_t table_capacity = 262144);

  // Full reset: history, ngram index and the adaptive budget controller.
  void reset();

  // Loads a prompt (resets first). Keeps only the last ring_capacity tokens when n is larger.
  void feed_prompt(const int32_t* tokens, size_t n);
  // Appends one generated/accepted token. Hot path: O(16) rolling-hash updates, no allocation.
  void feed_token(int32_t tok);

  // Optional token<->text codec enabling the table / numeric-step strategy. Called off the hot
  // path. decode must return a view that stays valid until the next decode call; encode appends
  // the tokens of the given text to out and returns false on failure. Without a codec the
  // drafter degrades gracefully to the suffix and cycle strategies.
  void set_vocab_codec(std::function<std::string_view(int32_t)> decode,
                       std::function<bool(std::string_view, std::vector<int32_t>&)> encode);

  // True once both codec halves are installed (i.e. the table strategy can run).
  bool has_vocab_codec() const { return static_cast<bool>(decode_) && static_cast<bool>(encode_); }

  // Proposes up to min(max_draft, kMaxDraft, budget) tokens into out_tokens and returns the
  // count; 0 means no confident pattern (hand off to native MTP / DFlash2 with zero wasted
  // verify rows). out_strategy receives the LookupStrategy that produced the draft (kNone when
  // the count is 0). Const and zero-allocation; uses pre-allocated scratch.
  int draft(int max_draft, int32_t* out_tokens, uint8_t* out_strategy = nullptr) const;

  // Feeds verify results back: proposed = tokens drafted, accepted = tokens the target model
  // accepted, strategy = the out_strategy of that draft. Drives the adaptive budget
  // (k = 4 -> 8 -> 16 -> 31 on consecutive full accepts, back down on rejections), the
  // per-strategy hit-rate EMAs and the per-strategy evidence thresholds.
  void record_outcome(int proposed, int accepted, uint8_t strategy);

  // Current adaptive draft budget (4 / 16 / 31) and per-strategy EMA hit rate, for tuning
  // and tests.
  int budget() const { return kBudget[level_]; }
  float strategy_ema(uint8_t strategy) const;
  size_t context_size() const { return count_; }

private:
  // Fast ramp: 4 -> 16 -> 31 on consecutive full accepts (skips the old 8-token step so
  // structured streams reach the full B=32 verify window after 4 accepts instead of 6).
  static constexpr int kBudget[4] = {4, 16, 31, 31};
  static constexpr uint64_t kHashBase = 0x9E3779B97F4A7C15ull;
  static constexpr uint32_t kInvalidPos = 0xFFFFFFFFu;

  struct Entry {
    uint64_t key;
    uint32_t q0;  // most recent position after an n-gram with this key
    uint32_t q1;  // previous position (kInvalidPos when unused)
  };

  // Token at absolute position abs; positions >= end come from the in-progress draft buffer.
  int32_t at(size_t abs, size_t end, const int32_t* draft_buf) const;
  static uint64_t mix_key(uint64_t h, uint32_t n);

  int draft_suffix(int budget, int32_t* out, int& score) const;
  int draft_cycle(int budget, int32_t* out, int& score) const;
  int draft_table(int budget, int32_t* out, int& score) const;

  std::vector<int32_t> ring_;
  size_t mask_{0};
  size_t fed_{0};         // total tokens ever fed (absolute end of the context)
  size_t count_{0};      // tokens currently retained in ring_
  size_t ring_start_{0}; // absolute position of the oldest retained token
  std::array<uint64_t, 17> roll_{};  // roll_[n] = rolling hash of the last n tokens, n = 1..16

  std::vector<Entry> table_;
  size_t table_mask_{0};

  std::function<std::string_view(int32_t)> decode_;
  std::function<bool(std::string_view, std::vector<int32_t>&)> encode_;

  // Adaptive confidence / budget controller.
  float ema_[4] = {0.25f, 0.25f, 0.25f, 0.25f};
  int level_{0};
  int ok_streak_{0};
  int fail_streak_{0};
  int min_match_{4};           // suffix: minimum verified match length (3..16)
  int cycle_min_evidence_{6};  // cycle: minimum repeated tokens (reps * period)
  int table_min_items_{3};     // table: minimum consecutive template items (2..6)
  mutable int table_period_{0};  // table: last successful row stride (0 = unknown, speeds re-draft)

  // Pre-allocated scratch so draft() stays const and allocation-free.
  mutable int32_t scratch_a_[kMaxDraft];
  mutable int32_t scratch_b_[kMaxDraft];
  mutable int32_t table_best_[kMaxDraft];
  mutable std::string text_;
  mutable std::string pred_text_;
  mutable std::string expected_;
  mutable std::vector<size_t> tok_off_;
  mutable std::vector<int32_t> enc_scratch_;
};

// Adapter plugging the concrete LookupDrafter into Mistral5Engine::set_lookup_drafter(...).
// Incrementally feeds history + anchor into LookupDrafter with zero hot-path allocations.
class LookupDrafterAdapter final : public TokenLookupDrafter {
public:
  explicit LookupDrafterAdapter(size_t ring_capacity = 65536, size_t table_capacity = 262144)
      : inner_(ring_capacity, table_capacity) {}

  LookupDrafter& inner() { return inner_; }
  const LookupDrafter& inner() const { return inner_; }

  // Forwards a token<->text codec to the inner drafter. Called off the hot path.
  void set_vocab_codec(std::function<std::string_view(int32_t)> decode,
                       std::function<bool(std::string_view, std::vector<int32_t>&)> encode) {
    inner_.set_vocab_codec(std::move(decode), std::move(encode));
  }
  bool has_vocab_codec() const { return inner_.has_vocab_codec(); }

  // Strategy of the most recent draft() call (LookupStrategy), for tuning and tests.
  uint8_t last_strategy() const { return last_strategy_; }

  void clear() override {
    inner_.reset();
    fed_ = 0;
    last_tok_ = 0;
    last_strategy_ = 0;
  }

  uint32_t draft(std::span<const int32_t> history, int32_t anchor, std::span<int32_t> out) override {
    if (out.empty()) return 0;
    const size_t n = history.size();
    const bool diverged =
        (fed_ > n + 1) ||
        (fed_ == n + 1 && anchor != last_tok_) ||
        (fed_ > 0 && fed_ <= n && history[fed_ - 1] != last_tok_);
    if (diverged) {
      inner_.reset();
      fed_ = 0;
    }
    if (fed_ == 0) {
      if (n > 0) inner_.feed_prompt(history.data(), n);
      inner_.feed_token(anchor);
      fed_ = n + 1;
      last_tok_ = anchor;
    } else if (fed_ <= n) {
      for (size_t i = fed_; i < n; ++i) inner_.feed_token(history[i]);
      inner_.feed_token(anchor);
      fed_ = n + 1;
      last_tok_ = anchor;
    }
    const int cap = static_cast<int>(
        out.size() < static_cast<size_t>(LookupDrafter::kMaxDraft) ? out.size()
                                                                   : static_cast<size_t>(LookupDrafter::kMaxDraft));
    uint8_t strat = 0;
    const int k = inner_.draft(cap, out.data(), &strat);
    last_strategy_ = strat;
    return k > 0 ? static_cast<uint32_t>(k) : 0u;
  }

  void report(uint32_t drafted, uint32_t accepted) override {
    inner_.record_outcome(static_cast<int>(drafted), static_cast<int>(accepted), last_strategy_);
  }

private:
  LookupDrafter inner_;
  size_t fed_{0};
  int32_t last_tok_{0};
  uint8_t last_strategy_{0};
};

// Installs a precomputed Tekken token<->text codec on the adapter so the table / numeric-step
// strategy (LookupStrategy::kTable) fires on structured JSON/CSV/markdown streams. Built once,
// off the hot path, from the loaded tokenizer; the hot path then performs zero allocations:
// decode is a flat table lookup and encode is a trie walk plus a precomputed digit-run table
// (digits 0..9, 00..99, 000..999, which reproduces Tekken's groups-of-three digit splitting
// exactly). Returns false and leaves the adapter unchanged when the tokenizer is not a Mistral
// Tekken vocab. The model_dir overload loads <model_dir>/tekken.json itself.
bool attach_tekken_vocab_codec(LookupDrafterAdapter& adapter,
                               const tokenizer::TiktokenTokenizer& tok, std::string& err);
bool attach_tekken_vocab_codec(LookupDrafterAdapter& adapter, const std::string& model_dir,
                               std::string& err);

// Mistral Tekken pins its control tokens (the tokenizer loader rejects a vocab that moves
// them): </s> is always id 2 and serves as both EOS and EOT.
constexpr int32_t kTekkenStopTokenId = 2;

// Ends a multi-token speculative emission AT the first stop token (inclusive) so a verify round
// that sampled past EOS never emits tokens beyond it. Returns the new size. Kept here (next to
// the drafter, not in the engine) so the CPU-only tests can exercise the exact production logic.
inline size_t truncate_emission_at_stop(std::vector<int32_t>& out, int32_t stop_id) {
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] == stop_id) {
      out.resize(i + 1);
      break;
    }
  }
  return out.size();
}

}  // namespace extensa::models::mistral5

// Convenience alias so both extensa::mistral5:: and extensa::models::mistral5:: resolve.
#ifndef EXTENSA_MISTRAL5_NAMESPACE_ALIAS
#define EXTENSA_MISTRAL5_NAMESPACE_ALIAS
namespace extensa {
namespace mistral5 = models::mistral5;
}  // namespace extensa
#endif
