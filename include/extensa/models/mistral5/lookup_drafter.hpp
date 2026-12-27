#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::models::mistral5 {

// Which lookup strategy produced a draft (reported through LookupDrafter::draft's out_strategy
// and fed back through record_outcome).
enum class LookupStrategy : uint8_t {
  kNone = 0,
  kSuffix = 1,  // exact multi-length suffix match (n = 16..3, longest first), chained
  kCycle = 2,   // periodic cycle, period 2..128 with >= 2 consecutive repetitions
  kTable = 3,   // delimited-row column template + numeric/alpha step (needs vocab codec)
};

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

  // Current adaptive draft budget (4 / 8 / 16 / 31) and per-strategy EMA hit rate, for tuning
  // and tests.
  int budget() const { return kBudget[level_]; }
  float strategy_ema(uint8_t strategy) const;
  size_t context_size() const { return count_; }

private:
  static constexpr int kBudget[4] = {4, 8, 16, 31};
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

}  // namespace extensa::models::mistral5

// Convenience alias so both extensa::mistral5:: and extensa::models::mistral5:: resolve.
#ifndef EXTENSA_MISTRAL5_NAMESPACE_ALIAS
#define EXTENSA_MISTRAL5_NAMESPACE_ALIAS
namespace extensa {
namespace mistral5 = models::mistral5;
}  // namespace extensa
#endif
