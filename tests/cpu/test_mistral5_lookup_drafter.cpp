// CPU-only standalone tests for the Mistral 5 lookup drafter (suffix / cycle / table strategies,
// B <= 32 verify window, Tekken vocab codec, EOS emission truncation). Build and run from the
// repo root (the Tekken codec tests build a synthetic tekken.json and need the tokenizer):
//   g++ -O2 -std=c++20 -Iinclude src/models/mistral5/lookup_drafter.cpp src/tokenizer/tiktoken_bpe.cpp
//       src/core/json.cpp tests/test_mistral5_lookup_drafter.cpp -lpcre2-8 -o /tmp/test_lookup32
//   /tmp/test_lookup32
#include "extensa/kit/spec_cost.hpp"
#include "extensa/models/mistral5/lookup_drafter.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using extensa::models::mistral5::LookupDrafter;
using extensa::models::mistral5::LookupDrafterAdapter;
using extensa::models::mistral5::LookupStrategy;
using extensa::models::mistral5::attach_tekken_vocab_codec;
using extensa::models::mistral5::kTekkenStopTokenId;
using extensa::models::mistral5::truncate_emission_at_stop;

int g_failures = 0;

// Sanitizer/debug builds compile at -O1/-O0 with heavy instrumentation; keep tight -O3
// latency budgets on bare-metal local runs and scale them under sanitizers or shared CI VMs.
double latency_budget_scale() {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__) || (!defined(_MSC_VER) && !defined(__OPTIMIZE__))
  return 10.0;
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || \
    __has_feature(undefined_behavior_sanitizer)
  return 10.0;
#else
  return std::getenv("CI") != nullptr ? 5.0 : 1.0;
#endif
#else
  return std::getenv("CI") != nullptr ? 5.0 : 1.0;
#endif
}

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

void check_eq(const std::string& got, const std::string& want, int line) {
  if (got == want) return;
  std::fprintf(stderr, "  FAIL line %d\n    got:  %s\n    want: %s\n", line, got.c_str(), want.c_str());
  ++g_failures;
}
#define CHECK_EQ(got, want) check_eq((got), (want), __LINE__)

// ---------------------------------------------------------------- codecs ----

// Char-level codec: token id = byte value.
struct CharCodec {
  std::array<std::string, 256> tbl;
  CharCodec() {
    for (int i = 0; i < 256; ++i) tbl[i] = std::string(1, static_cast<char>(i));
  }
  std::string_view decode(int32_t tok) const { return tbl[static_cast<uint8_t>(tok)]; }
  bool encode(std::string_view s, std::vector<int32_t>& out) const {
    for (unsigned char c : s) out.push_back(static_cast<int32_t>(c));
    return true;
  }
};

std::vector<int32_t> char_tokens(const std::string& s) {
  std::vector<int32_t> out;
  out.reserve(s.size());
  for (unsigned char c : s) out.push_back(static_cast<int32_t>(c));
  return out;
}

std::string char_text(const int32_t* toks, int n) {
  std::string out;
  for (int i = 0; i < n; ++i) out += static_cast<char>(toks[i]);
  return out;
}

void attach_char_codec(LookupDrafter& d, const CharCodec& codec) {
  d.set_vocab_codec([&codec](int32_t t) { return codec.decode(t); },
                    [&codec](std::string_view s, std::vector<int32_t>& out) {
                      return codec.encode(s, out);
                    });
}

// Word-level codec: greedy longest-match over a piece table (realistic subword stand-in).
struct WordCodec {
  std::vector<std::string> pieces;
  std::unordered_map<std::string, int32_t> id_of;
  size_t max_len = 0;
  void add(const std::string& p) {
    if (id_of.count(p)) return;
    id_of[p] = static_cast<int32_t>(pieces.size());
    pieces.push_back(p);
    max_len = std::max(max_len, p.size());
  }
  std::string_view decode(int32_t tok) const { return pieces[static_cast<size_t>(tok)]; }
  bool encode(std::string_view s, std::vector<int32_t>& out) const {
    size_t i = 0;
    while (i < s.size()) {
      bool found = false;
      for (size_t len = std::min(max_len, s.size() - i); len >= 1; --len) {
        auto it = id_of.find(std::string(s.substr(i, len)));
        if (it != id_of.end()) {
          out.push_back(it->second);
          i += len;
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
    return true;
  }
};

void attach_word_codec(LookupDrafter& d, const WordCodec& codec) {
  d.set_vocab_codec([&codec](int32_t t) { return codec.decode(t); },
                    [&codec](std::string_view s, std::vector<int32_t>& out) {
                      return codec.encode(s, out);
                    });
}

// ---------------------------------------------------------------- helpers ----

void ramp_to_max(LookupDrafter& d) {
  for (int i = 0; i < 6; ++i) {
    d.record_outcome(4, 4, static_cast<uint8_t>(LookupStrategy::kSuffix));
  }
}

// ---------------------------------------------------------------- tests -----

// Code edit repetition: the tail matches an earlier occurrence and the drafter copies what
// followed it, filling the whole 31-token budget.
void test_suffix_code_edit() {
  std::printf("test_suffix_code_edit\n");
  const std::string blockA = "def add(a, b):\n    return a + b\n\n";
  const std::string blockB = "def mul(a, b):\n    return a * b\n\n";
  const std::string tail = "def add(a, b):\n    return a";
  const std::string prompt = blockA + blockB + blockA + tail;

  LookupDrafter d;
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int n = d.draft(31, out, &strat);
  CHECK(n == 31);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kSuffix));
  // The 27-char tail matched the start of the second blockA (offset 66), so the draft copies
  // prompt[93..124).
  CHECK_EQ(char_text(out, n), prompt.substr(93, 31));

  // Without ramping, the adaptive budget starts at k = 4.
  LookupDrafter fresh;
  fresh.feed_prompt(toks.data(), toks.size());
  uint8_t strat2 = 0;
  const int n2 = fresh.draft(31, out, &strat2);
  CHECK(n2 == 4);
  CHECK(strat2 == static_cast<uint8_t>(LookupStrategy::kSuffix));
}

// Chaining: a match whose continuation is shorter than the budget keeps extending across
// recently drafted tokens within one call, and keeps working after feeding drafts back.
void test_suffix_chaining() {
  std::printf("test_suffix_chaining\n");
  const std::string unit = "abcdefghXYZ";
  const std::string prompt = unit + unit + "abcdefghXY";  // ends mid-unit
  std::string stream;                                      // the underlying periodic stream
  for (int i = 0; i < 12; ++i) stream += unit;

  LookupDrafter d;
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  size_t fed = prompt.size();
  int32_t out[31];
  for (int round = 0; round < 3; ++round) {
    uint8_t strat = 0;
    const int n = d.draft(31, out, &strat);
    CHECK(n == 31);
    // Round 0 is a pure suffix match; once drafts are fed back the context becomes periodic
    // and the cycle strategy may legitimately outrank it on evidence.
    if (round == 0) CHECK(strat == static_cast<uint8_t>(LookupStrategy::kSuffix));
    CHECK_EQ(char_text(out, n), stream.substr(fed, 31));
    for (int i = 0; i < n; ++i) d.feed_token(out[i]);
    fed += static_cast<size_t>(n);
  }
}

// Periodic cycle: a 20-token block repeated 3x projects the cycle forward and outranks the
// suffix match on evidence (reps * period = 60 > max match 32).
void test_cycle() {
  std::printf("test_cycle\n");
  const std::string block = "abcdefghijABCDEFGHIJ";
  const std::string prompt = block + block + block;

  LookupDrafter d;
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int n = d.draft(31, out, &strat);
  CHECK(n == 31);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kCycle));
  CHECK_EQ(char_text(out, n), (block + block).substr(0, 31));
}

// Numeric-step JSON rows: "id" and "v" both step; the drafter predicts the next rows.
void test_numeric_json() {
  std::printf("test_numeric_json\n");
  CharCodec codec;
  const std::string prompt =
      "{\"id\": 100, \"v\": 10}\n{\"id\": 101, \"v\": 20}\n{\"id\": 102, \"v\": 30}";

  LookupDrafter d;
  attach_char_codec(d, codec);
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int n = d.draft(31, out, &strat);
  CHECK(n == 31);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  const std::string got = char_text(out, n);
  CHECK(got.size() == 31);
  CHECK(got.substr(0, 21) == "\n{\"id\": 103, \"v\": 40}");
  CHECK(got.substr(21) == std::string("\n{\"id\": 10"));  // 2nd row truncated by budget
}

// Zero-padded row counter: row_01, row_02, row_03 -> , row_04 (width preserved).
void test_numeric_rows() {
  std::printf("test_numeric_rows\n");
  CharCodec codec;
  const std::string prompt = "row_01, row_02, row_03";

  LookupDrafter d;
  attach_char_codec(d, codec);
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int n = d.draft(31, out, &strat);
  CHECK(n > 0);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  CHECK_EQ(char_text(out, n).substr(0, 8), ", row_04");
}

// Hex step: 0x10, 0x20, 0x30 -> , 0x40.
void test_hex_step() {
  std::printf("test_hex_step\n");
  CharCodec codec;
  const std::string prompt = "0x10, 0x20, 0x30";

  LookupDrafter d;
  attach_char_codec(d, codec);
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int n = d.draft(31, out, &strat);
  CHECK(n > 0);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  CHECK_EQ(char_text(out, n).substr(0, 6), ", 0x40");
}

// Alphabetic step: A, B, C -> , D (needs the strategy to have proven itself once, which lowers
// the minimum item count from 3 to 2 for the 2-complete-item window here).
void test_alpha_step() {
  std::printf("test_alpha_step\n");
  CharCodec codec;
  const std::string prompt = "list: A, B, C";

  LookupDrafter d;
  attach_char_codec(d, codec);
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());

  int32_t out[31];
  uint8_t strat = 0;
  CHECK(d.draft(31, out, &strat) == 0);  // only 2 usable items at the default threshold

  d.record_outcome(4, 4, static_cast<uint8_t>(LookupStrategy::kTable));
  const int n = d.draft(31, out, &strat);
  CHECK(n > 0);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  CHECK_EQ(char_text(out, n).substr(0, 3), ", D");
}

// Two-item step (0x10, 0x20 -> 0x30) is rejected at the default threshold and accepted after
// one proven success lowers the minimum item count to 2.
void test_two_item_step() {
  std::printf("test_two_item_step\n");
  CharCodec codec;
  const std::string prompt = "0x10, 0x20";

  LookupDrafter d;
  attach_char_codec(d, codec);
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());

  int32_t out[31];
  uint8_t strat = 0;
  CHECK(d.draft(31, out, &strat) == 0);

  // One proven success lowers the minimum item count to 2; further full accepts raise the
  // adaptive budget to 31 so the whole prediction fits.
  for (int i = 0; i < 6; ++i) d.record_outcome(4, 4, static_cast<uint8_t>(LookupStrategy::kTable));
  const int n = d.draft(31, out, &strat);
  CHECK(n == 31);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  CHECK_EQ(char_text(out, n).substr(0, 6), ", 0x30");
}

// Prefix completion: the tail ends mid-row; the drafter completes the row, then predicts the
// next row with the stepped value.
void test_prefix_completion() {
  std::printf("test_prefix_completion\n");
  CharCodec codec;
  const std::string prompt = "\"id\": 100,\n\"id\": 101,\n\"id\": 102";

  LookupDrafter d;
  attach_char_codec(d, codec);
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int n = d.draft(31, out, &strat);
  CHECK(n > 0);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  CHECK_EQ(char_text(out, n).substr(0, 11), ",\n\"id\": 103");
}

// Periodic row-stride multi-counter prediction on the struct.ids patterns from
// the RTX 5090 run. Two real patterns from struct_1024_sample.txt:
//
// 1. [THINK] arithmetic table: "1 7\n2 14\n3 21\n..." — two independent counters per row
//    (+1 and +7), period P=1. Each row is ~4-6 bytes.
//
// 2. JSON array with period-4 categorical columns:
//      {"id":1,"name":"item_1","category":"alpha","value":7,"active":false,"tags":["t1","t2"]},
//      {"id":2,"name":"item_2","category":"beta","value":14,"active":true,"tags":["t1","t2"]},
//      {"id":3,..."category":"gamma","value":21,"active":false,...},
//      {"id":4,..."category":"delta","value":28,"active":true,...},
//      {"id":5,..."category":"alpha","value":35,"active":false,...},  <- same as row 1 + stride
//    category cycles with P=4, active with P=2, id += 1/row (+4 per P=4 stride),
//    value += 7/row (+28 per P=4 stride). Only P=4 makes ALL text fields match.
//
// The test simulates LookupDrafterAdapter round-by-round (draft -> verify against the real
// continuation -> feed accepted -> repeat) and asserts average >= 18.0 tok/round with
// < 30 us average draft() latency.
void test_periodic_stride_struct_ids() {
  std::printf("test_periodic_stride_struct_ids\n");
  CharCodec codec;

  // ---- Pattern 1: [THINK] two-counter arithmetic table (P=1) ----
  {
    std::string full;
    for (int i = 1; i <= 200; ++i) {
      char row[32];
      std::snprintf(row, sizeof row, "%d %d\n", i, i * 7);
      full += row;
    }
    // Prompt: first 5 rows. The drafter must predict rows 6..200.
    std::string prompt;
    for (int i = 1; i <= 5; ++i) {
      char row[32];
      std::snprintf(row, sizeof row, "%d %d\n", i, i * 7);
      prompt += row;
    }

    LookupDrafter d;
    attach_char_codec(d, codec);
    const std::vector<int32_t> all = char_tokens(full);
    const std::vector<int32_t> prompt_toks = char_tokens(prompt);
    d.feed_prompt(prompt_toks.data(), prompt_toks.size());

    // Simulate rounds: draft, verify against the real continuation, feed accepted back.
    size_t pos = prompt_toks.size();
    int rounds = 0;
    int total_drafted = 0;
    double total_us = 0.0;
    int32_t out[31];
    while (pos < all.size() && rounds < 200) {
      uint8_t strat = 0;
      const auto t0 = std::chrono::steady_clock::now();
      const int n = d.draft(31, out, &strat);
      const auto t1 = std::chrono::steady_clock::now();
      total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
      if (n == 0) break;  // drafter gave up
      // Verify: every drafted token must match the real continuation.
      int accepted = 0;
      for (int j = 0; j < n && pos + static_cast<size_t>(j) < all.size(); ++j) {
        if (out[j] != all[pos + static_cast<size_t>(j)]) break;
        ++accepted;
      }
      CHECK(accepted == n);  // the pattern is exact; the whole draft must verify
      for (int j = 0; j < accepted; ++j) d.feed_token(out[j]);
      d.record_outcome(n, accepted, strat);
      pos += static_cast<size_t>(accepted);
      total_drafted += accepted;
      ++rounds;
      // Feed the next real token as the "bonus" (the target model's own sample).
      if (pos < all.size()) {
        d.feed_token(all[pos]);
        ++pos;
      }
    }
    const double avg_tok_per_round = rounds > 0 ? static_cast<double>(total_drafted) / rounds : 0.0;
    const double avg_us = rounds > 0 ? total_us / rounds : 0.0;
    std::printf("  [THINK] table: %d rounds, %.1f tok/round, %.2f us/draft\n",
                rounds, avg_tok_per_round, avg_us);
    CHECK(rounds >= 10);
    CHECK(avg_tok_per_round >= 18.0);
    CHECK(avg_us < 30.0 * latency_budget_scale());
  }

  // ---- Pattern 2: period-4 JSON array (P=4) ----
  {
    const char* const categories[4] = {"alpha", "beta", "gamma", "delta"};
    std::string full = "[\n";
    for (int i = 1; i <= 200; ++i) {
      char row[128];
      std::snprintf(row, sizeof row,
                    "{\"id\":%d,\"name\":\"item_%d\",\"category\":\"%s\",\"value\":%d,"
                    "\"active\":%s,\"tags\":[\"t1\",\"t2\"]}",
                    i, i, categories[(i - 1) % 4], i * 7, (i % 2 == 0) ? "true" : "false");
      full += row;
      full += (i < 200) ? ",\n" : "\n";
    }
    full += "]";

    // Prompt: header + first 6 rows (enough for P=4 verification: need 2*4+1 = 9 rows
    // total, so 6 prompt rows + 3 drafted rows reaches the threshold mid-simulation).
    std::string prompt = "[\n";
    for (int i = 1; i <= 6; ++i) {
      char row[128];
      std::snprintf(row, sizeof row,
                    "{\"id\":%d,\"name\":\"item_%d\",\"category\":\"%s\",\"value\":%d,"
                    "\"active\":%s,\"tags\":[\"t1\",\"t2\"]}",
                    i, i, categories[(i - 1) % 4], i * 7, (i % 2 == 0) ? "true" : "false");
      prompt += row;
      prompt += ",\n";
    }

    LookupDrafter d;
    attach_char_codec(d, codec);
    const std::vector<int32_t> all = char_tokens(full);
    const std::vector<int32_t> prompt_toks = char_tokens(prompt);
    d.feed_prompt(prompt_toks.data(), prompt_toks.size());

    size_t pos = prompt_toks.size();
    int rounds = 0;
    int total_drafted = 0;
    double total_us = 0.0;
    int32_t out[31];
    while (pos < all.size() && rounds < 200) {
      uint8_t strat = 0;
      const auto t0 = std::chrono::steady_clock::now();
      const int n = d.draft(31, out, &strat);
      const auto t1 = std::chrono::steady_clock::now();
      total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
      if (n == 0) {
        // No draft: feed one real token (the model's own sample) and continue.
        d.feed_token(all[pos]);
        ++pos;
        continue;
      }
      int accepted = 0;
      for (int j = 0; j < n && pos + static_cast<size_t>(j) < all.size(); ++j) {
        if (out[j] != all[pos + static_cast<size_t>(j)]) break;
        ++accepted;
      }
      for (int j = 0; j < accepted; ++j) d.feed_token(out[j]);
      d.record_outcome(n, accepted, strat);
      pos += static_cast<size_t>(accepted);
      total_drafted += accepted;
      ++rounds;
      if (pos < all.size()) {
        d.feed_token(all[pos]);
        ++pos;
      }
    }
    const double avg_tok_per_round = rounds > 0 ? static_cast<double>(total_drafted) / rounds : 0.0;
    const double avg_us = rounds > 0 ? total_us / rounds : 0.0;
    std::printf("  JSON P=4 array: %d rounds, %.1f tok/round, %.2f us/draft\n",
                rounds, avg_tok_per_round, avg_us);
    CHECK(rounds >= 10);
    CHECK(avg_tok_per_round >= 18.0);
    CHECK(avg_us < 30.0 * latency_budget_scale());
  }
}

// Graceful degradation: without a codec the table strategy is silent and the numeric JSON text
// yields no draft at all (suffix and cycle correctly find nothing).
void test_no_codec_degradation() {
  std::printf("test_no_codec_degradation\n");
  const std::string prompt =
      "{\"id\": 100, \"v\": 10}\n{\"id\": 101, \"v\": 20}\n{\"id\": 102, \"v\": 30}";

  LookupDrafter d;
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  CHECK(d.draft(31, out, &strat) == 0);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kNone));
}

// Pure prose negative test: no false-positive drafts at any position, and fast per-call
// latency even with a codec attached.
void test_prose_negative() {
  std::printf("test_prose_negative\n");
  const std::string prose =
      "The quick brown fox jumps over the lazy dog while bright morning sunlight warms the "
      "quiet valley below the distant hills, and a gentle wind carries fresh pine scents "
      "across the wide meadow.";

  WordCodec codec;
  for (const char* piece : {"The", " quick", " brown", " fox", " jumps", " over", " the",
                            " lazy", " dog", " while", " bright", " morning", " sunlight",
                            " warms", " quiet", " valley", " below", " distant", " hills",
                            ",", " and", " a", " gentle", " wind", " carries", " fresh",
                            " pine", " scents", " across", " wide", " meadow", "."}) {
    codec.add(piece);
  }
  for (int c = 0; c < 256; ++c) codec.add(std::string(1, static_cast<char>(c)));

  std::vector<int32_t> toks;
  CHECK(codec.encode(prose, toks));
  CHECK(toks.size() > 20);

  LookupDrafter d;
  attach_word_codec(d, codec);
  int32_t out[31];
  uint8_t strat = 0;

  int calls = 0;
  double total_us = 0.0;
  for (size_t i = 0; i < toks.size(); ++i) {
    d.feed_token(toks[i]);
    if (i + 1 < 8) continue;
    const auto t0 = std::chrono::steady_clock::now();
    const int n = d.draft(31, out, &strat);
    const auto t1 = std::chrono::steady_clock::now();
    total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    ++calls;
    if (n != 0) {
      std::printf("  unexpected draft of %d tokens (strategy %d) at position %zu\n", n, strat, i);
    }
    CHECK(n == 0);
  }
  const double avg_us = total_us / calls;
  std::printf("  prose: %d calls, avg %.2f us/draft\n", calls, avg_us);
  CHECK(avg_us < 20.0 * latency_budget_scale());
}

// Adaptive budget controller: k scales 4 -> 16 -> 31 on consecutive full accepts (fast ramp:
// 1 accept at level 0, then 2 per level) and drops back on rejections; per-strategy EMAs
// track the hit rate. Boundary mismatches (>= 70% accepted) don't throttle the budget.
void test_budget_controller() {
  std::printf("test_budget_controller\n");
  const std::string unit = "abcdefghXYZ";
  const std::string prompt = unit + unit + unit;

  LookupDrafter d;
  const std::vector<int32_t> toks = char_tokens(prompt);
  d.feed_prompt(toks.data(), toks.size());

  int32_t out[31];
  uint8_t strat = 0;
  CHECK(d.budget() == 4);
  int n = d.draft(31, out, &strat);
  CHECK(n == 4);

  const float ema0 = d.strategy_ema(strat);
  // Fast ramp: ONE full accept at level 0 jumps 4 -> 16.
  d.record_outcome(n, n, strat);
  CHECK(d.budget() == 16);
  CHECK(d.strategy_ema(strat) > ema0);

  n = d.draft(31, out, &strat);
  CHECK(n == 16);
  d.record_outcome(n, n, strat);
  CHECK(d.budget() == 16);  // one accept at level 1 is not enough
  d.record_outcome(n, n, strat);
  CHECK(d.budget() == 31);  // two accepts: 16 -> 31

  n = d.draft(31, out, &strat);
  CHECK(n == 31);

  // Boundary mismatch (>= 70% accepted): budget holds, no throttle.
  d.record_outcome(31, 30, strat);
  CHECK(d.budget() == 31);

  // Rejections lower the budget again and cool the EMA.
  const float ema_hot = d.strategy_ema(strat);
  d.record_outcome(n, 0, strat);
  d.record_outcome(n, 0, strat);
  CHECK(d.budget() == 16);
  CHECK(d.strategy_ema(strat) < ema_hot);

  // Severe partial mismatches (< 35% accepted) also step the budget down after two rounds.
  d.record_outcome(16, 2, strat);
  d.record_outcome(16, 2, strat);
  CHECK(d.budget() == 4);

  // Clamping and no-op guards.
  d.record_outcome(0, 0, strat);            // ignored
  d.record_outcome(4, 99, strat);           // accepted clamped to proposed
  CHECK(d.budget() <= 31);
}

// Ring wraparound, prompt truncation and reset.
void test_reset_and_wrap() {
  std::printf("test_reset_and_wrap\n");
  LookupDrafter d(64, 256);
  const std::string unit = "abcdefghXYZ";
  std::string big;
  for (int i = 0; i < 30; ++i) big += unit;  // 330 tokens > 64-token ring
  const std::vector<int32_t> toks = char_tokens(big);
  for (int32_t t : toks) d.feed_token(t);
  CHECK(d.context_size() == 64);

  int32_t out[31];
  uint8_t strat = 0;
  ramp_to_max(d);
  CHECK(d.draft(31, out, &strat) > 0);

  // feed_prompt keeps only the last ring_capacity tokens.
  d.feed_prompt(toks.data(), toks.size());
  CHECK(d.context_size() == 64);
  CHECK(d.draft(31, out, &strat) > 0);

  d.reset();
  CHECK(d.context_size() == 0);
  CHECK(d.draft(31, out, &strat) == 0);
  CHECK(d.budget() == 4);
}

// Performance benchmark on a 16K-token context: structured (chaining worst case) and
// prose-like (full pipeline with codec) contexts.
void test_benchmark_16k() {
  std::printf("test_benchmark_16k\n");
  CharCodec char_codec;
  int32_t out[31];
  uint8_t strat = 0;

  // Bench A: repetitive code, char tokens, codec attached, budget ramped to 31.
  {
    const std::string unit =
        "function processRow(row) {\n  const value = row.id * 2 + 1;\n  return value;\n}\n\n";
    std::string text;
    while (text.size() < 16384) text += unit;
    text.resize(16384);
    const std::vector<int32_t> toks = char_tokens(text);

    LookupDrafter d;
    attach_char_codec(d, char_codec);
    const auto t0 = std::chrono::steady_clock::now();
    d.feed_prompt(toks.data(), toks.size());
    const auto t1 = std::chrono::steady_clock::now();
    const double feed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    ramp_to_max(d);

    const int iters = 2000;
    const auto t2 = std::chrono::steady_clock::now();
    int total = 0;
    for (int i = 0; i < iters; ++i) total += d.draft(31, out, &strat);
    const auto t3 = std::chrono::steady_clock::now();
    const double avg_us =
        std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;
    std::printf("  bench A (16K structured): feed_prompt %.2f ms, draft avg %.2f us "
                "(strategy %d, count %d)\n",
                feed_ms, avg_us, strat, total / iters);
    CHECK(feed_ms < 100.0 * latency_budget_scale());
    CHECK(avg_us < 50.0 * latency_budget_scale());
    CHECK(total / iters == 31);
  }

  // Bench B: prose-like random word stream, word codec, no patterns -> full pipeline cost.
  {
    std::mt19937 rng(12345);
    WordCodec codec;
    std::vector<std::string> words;
    for (int i = 0; i < 512; ++i) {
      std::string w;
      const int len = 3 + static_cast<int>(rng() % 4);
      for (int j = 0; j < len; ++j) w += static_cast<char>('a' + rng() % 26);
      words.push_back(w);
      codec.add(w + " ");
    }
    codec.add(", ");
    codec.add(". ");
    for (int c = 0; c < 256; ++c) codec.add(std::string(1, static_cast<char>(c)));

    std::string text;
    while (text.size() < 120000) {  // enough that encode() yields > 16384 tokens (no padding)
      const uint32_t r = rng() % 100;
      if (r < 85) {
        text += words[rng() % words.size()] + " ";
      } else if (r < 95) {
        text += ", ";
      } else {
        text += ". ";
      }
    }
    std::vector<int32_t> toks;
    CHECK(codec.encode(text, toks));
    toks.resize(16384);

    LookupDrafter d;
    attach_word_codec(d, codec);
    d.feed_prompt(toks.data(), toks.size());
    ramp_to_max(d);

    const int iters = 2000;
    const auto t0 = std::chrono::steady_clock::now();
    int total = 0;
    for (int i = 0; i < iters; ++i) total += d.draft(31, out, &strat);
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    std::printf("  bench B (16K prose-like): draft avg %.2f us (strategy %d, avg count %.2f)\n",
                avg_us, strat, static_cast<double>(total) / iters);
    CHECK(avg_us < 50.0 * latency_budget_scale());
  }
}

void test_engine_adapter() {
  std::printf("test_engine_adapter\n");
  static_assert(extensa::kit::LookupDrafterConcept<extensa::models::mistral5::LookupDrafterAdapter>);
  static_assert(extensa::kit::LookupDrafterConcept<extensa::kit::SuffixDrafter>);
  extensa::models::mistral5::LookupDrafterAdapter adapter(4096, 16384);
  auto* iface = &adapter;
  std::vector<int32_t> hist = {10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30};
  std::array<int32_t, 16> out{};
  uint32_t k = iface->draft(hist, 40, out);
  CHECK(k >= 4);
  CHECK(out[0] == 50 && out[1] == 60 && out[2] == 70 && out[3] == 80);
  iface->report(k, k);
  // Advance history as Mistral5Engine::verify() does and verify incremental feed.
  hist.push_back(40);
  hist.push_back(50);
  hist.push_back(60);
  hist.push_back(70);
  hist.push_back(80);
  hist.push_back(10);
  hist.push_back(20);
  hist.push_back(30);
  k = iface->draft(hist, 40, out);
  CHECK(k >= 4);
  CHECK(out[0] == 50 && out[1] == 60);
  // Divergence recovery (new conversation without explicit clear).
  std::vector<int32_t> other = {1, 2, 3, 4, 5, 6, 1, 2, 3};
  k = iface->draft(other, 4, out);
  CHECK(k >= 2);
  CHECK(out[0] == 5 && out[1] == 6);
  iface->clear();
  CHECK(adapter.inner().context_size() == 0);
}

// ---------------------------------------------------- Tekken codec fixture ----

std::string b64_encode(const std::string& in) {
  static const char* const kChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < in.size(); i += 3) {
    uint32_t v = 0;
    for (size_t k = 0; k < 3; ++k) v = (v << 8) | (i + k < in.size() ? static_cast<uint8_t>(in[i + k]) : 0u);
    for (size_t k = 0; k < 4; ++k) out += i + k > in.size() ? '=' : kChars[(v >> (18 - 6 * k)) & 63u];
  }
  return out;
}

std::string json_str(const std::string& s) {
  std::string out = "\"";
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  out += '"';
  return out;
}

// Real Tekken v15 pre-tokenizer pattern (same as tests/test_mistral5_tekken.cpp).
const char* const kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
    R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
    R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Control tokens the tokenizer loader pins to fixed ids.
const std::pair<int, const char*> kTekkenControls[] = {
    {0, "<unk>"}, {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"}, {5, "[AVAILABLE_TOOLS]"},
    {6, "[/AVAILABLE_TOOLS]"}, {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"},
    {10, "[IMG]"}, {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"}, {33, "[CALL_ID]"},
    {34, "[THINK]"}, {35, "[/THINK]"}, {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"}};

// Synthetic tekken.json: the 256 single bytes, every 2- and 3-digit string, plus the given extra
// pieces, over 1000 special slots holding the pinned control tokens.
std::string tekken_fixture_json(const std::vector<std::string>& extra) {
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
  for (int v = 0; v < 100; ++v) {
    char buf[3] = {static_cast<char>('0' + (v / 10)), static_cast<char>('0' + (v % 10)), '\0'};
    vocab.emplace_back(buf);
  }
  for (int v = 0; v < 1000; ++v) {
    char buf[4] = {static_cast<char>('0' + (v / 100)), static_cast<char>('0' + ((v / 10) % 10)),
                   static_cast<char>('0' + (v % 10)), '\0'};
    vocab.emplace_back(buf);
  }
  for (const auto& p : extra) vocab.push_back(p);
  const size_t num_special = 1000;
  std::string out = "{\n\"config\": {\"pattern\": " + json_str(kTekkenPattern) +
                    ", \"default_vocab_size\": " + std::to_string(num_special + vocab.size()) +
                    ", \"default_num_special_tokens\": " + std::to_string(num_special) +
                    ", \"version\": \"v15\"},\n\"vocab\": [";
  for (size_t r = 0; r < vocab.size(); ++r) {
    out += std::string(r ? "," : "") + "{\"rank\": " + std::to_string(r) + ", \"token_bytes\": \"" +
           b64_encode(vocab[r]) + "\"}";
  }
  out += "],\n\"special_tokens\": [";
  for (size_t i = 0; i < sizeof(kTekkenControls) / sizeof(kTekkenControls[0]); ++i) {
    out += std::string(i ? ", " : "") + "{\"rank\": " + std::to_string(kTekkenControls[i].first) +
           ", \"token_str\": " + json_str(kTekkenControls[i].second) + ", \"is_control\": true}";
  }
  out += "]}\n";
  return out;
}

struct TempDir {
  std::filesystem::path path;
  TempDir() {
    std::random_device rd;
    path = std::filesystem::temp_directory_path() /
           ("extensa-lookup-" + std::to_string(rd()) + "-" + std::to_string(rd()));
    std::filesystem::create_directories(path);
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

bool load_fixture_tokenizer(const std::vector<std::string>& extra, TempDir& dir,
                            extensa::tokenizer::TiktokenTokenizer& tok, std::string& err) {
  {
    std::ofstream f(dir.path / "tekken.json", std::ios::binary);
    f << tekken_fixture_json(extra);
  }
  return tok.load(dir.path.string(), err);
}

// Simulates speculative decoding rounds along a real token stream, the way Mistral5Engine
// drives the adapter: draft(history, anchor) -> the target accepts the whole draft plus one
// bonus token -> history grows by [anchor, drafts...] and the bonus becomes the next anchor.
// Every drafted token is checked against the real continuation.
struct SimResult {
  std::vector<int> sizes;
  std::vector<uint8_t> strategies;
};

SimResult simulate_lookup_rounds(LookupDrafterAdapter& adapter, const std::vector<int32_t>& all,
                                 size_t prompt_len, int rounds) {
  SimResult res;
  std::vector<int32_t> history(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(prompt_len));
  size_t pos = prompt_len;
  if (pos >= all.size()) return res;
  int32_t anchor = all[pos++];
  for (int r = 0; r < rounds && pos < all.size(); ++r) {
    std::array<int32_t, 32> out{};
    const uint32_t k = adapter.draft(history, anchor, out);
    res.sizes.push_back(static_cast<int>(k));
    res.strategies.push_back(adapter.last_strategy());
    if (k == 0) {  // no lookup draft: the engine would take a plain single-token step
      history.push_back(anchor);
      anchor = all[pos++];
      continue;
    }
    if (pos + k >= all.size()) break;  // not enough stream left for a full verify round
    for (uint32_t j = 0; j < k; ++j) CHECK(out[j] == all[pos + j]);
    pos += k;
    const int32_t bonus = all[pos++];
    adapter.report(k, k);  // the target accepted the whole draft
    history.push_back(anchor);
    history.insert(history.end(), out.begin(), out.begin() + k);
    anchor = bonus;
  }
  return res;
}

// Attaches the Tekken codec and runs the round simulation on a structured stream, asserting
// that the table strategy fires immediately and ramps to >= 12-token drafts.
void check_structured_stream(const char* name, const std::vector<std::string>& extra_pieces,
                             const std::string& full, const std::string& prompt, int rounds,
                             int min_ramped) {
  std::printf("  stream %s\n", name);
  TempDir dir;
  extensa::tokenizer::TiktokenTokenizer tok;
  std::string err;
  if (!load_fixture_tokenizer(extra_pieces, dir, tok, err)) {
    std::printf("  fixture load failed: %s\n", err.c_str());
    CHECK(false);
    return;
  }
  const std::vector<int32_t> all = tok.encode(full, false);
  const std::vector<int32_t> prompt_toks = tok.encode(prompt, false);
  CHECK(prompt_toks.size() >= 8);
  CHECK(prompt_toks.size() < all.size());
  CHECK(std::equal(prompt_toks.begin(), prompt_toks.end(), all.begin()));

  LookupDrafterAdapter adapter;
  CHECK(attach_tekken_vocab_codec(adapter, tok, err));
  CHECK(adapter.has_vocab_codec());

  const SimResult sim = simulate_lookup_rounds(adapter, all, prompt_toks.size(), rounds);
  CHECK(sim.sizes.size() >= 6);
  int ramped = 0;
  for (size_t i = 0; i < sim.sizes.size(); ++i) {
    CHECK(sim.sizes[i] >= 1);  // fires immediately on structured rows
    CHECK(sim.strategies[i] == static_cast<uint8_t>(LookupStrategy::kTable));
    if (sim.sizes[i] >= 12) ++ramped;
    std::printf("    round %zu: k=%d strategy=%d\n", i, sim.sizes[i], sim.strategies[i]);
  }
  CHECK(ramped >= min_ramped);
  CHECK(sim.sizes.back() >= 12);
}

void test_tekken_json_rows() {
  std::printf("test_tekken_json_rows\n");
  std::string full, prompt;
  for (int i = 0; i < 40; ++i) {
    char row[64];
    std::snprintf(row, sizeof row, "{\"id\": %d, \"v\": %d}\n", 100 + i, 10 * (i + 1));
    full += row;
    if (i < 3) prompt += row;
  }
  // Extra pieces must be real pre-tokenizer pieces of the stream (the loader pattern splits
  // `, "v": ` into `,` / ` "` / `v` / `:` / ` `, so `"v` is NOT a piece and must not be added:
  // a vocab entry that spans piece boundaries would divert the greedy encoder from the real
  // tokenization).
  check_structured_stream("json", {"{\"", "id", "\":", "}\n"}, full, prompt, 10, 4);
}

void test_tekken_csv_rows() {
  std::printf("test_tekken_csv_rows\n");
  std::string full, prompt;
  for (int i = 0; i < 60; ++i) {
    char row[32];
    std::snprintf(row, sizeof row, "row,%d\n", 10 * (i + 1));
    full += row;
    if (i < 3) prompt += row;
  }
  check_structured_stream("csv", {"row"}, full, prompt, 8, 3);
}

void test_tekken_markdown_table() {
  std::printf("test_tekken_markdown_table\n");
  std::string full, prompt;
  for (int i = 0; i < 30; ++i) {
    char row[48];
    std::snprintf(row, sizeof row, "| %d | %d |\n", i + 1, 10 * (i + 1));
    full += row;
    if (i < 3) prompt += row;
  }
  check_structured_stream("markdown", {"|\n"}, full, prompt, 8, 3);
}

// Periodic Tekken-tokenized stream: the cycle strategy must project it with exact tokens.
void test_tekken_cycle_stream() {
  std::printf("test_tekken_cycle_stream\n");
  TempDir dir;
  extensa::tokenizer::TiktokenTokenizer tok;
  std::string err;
  CHECK(load_fixture_tokenizer({"abc"}, dir, tok, err));
  std::string full, prompt;
  for (int i = 0; i < 80; ++i) {
    full += "abc: def\n";
    if (i < 8) prompt += "abc: def\n";
  }
  const std::vector<int32_t> all = tok.encode(full, false);
  const std::vector<int32_t> prompt_toks = tok.encode(prompt, false);
  CHECK(std::equal(prompt_toks.begin(), prompt_toks.end(), all.begin()));

  LookupDrafterAdapter adapter;
  CHECK(attach_tekken_vocab_codec(adapter, tok, err));
  const SimResult sim = simulate_lookup_rounds(adapter, all, prompt_toks.size(), 8);
  bool saw_cycle = false;
  int best = 0;
  for (size_t i = 0; i < sim.sizes.size(); ++i) {
    CHECK(sim.sizes[i] >= 1);
    if (sim.strategies[i] == static_cast<uint8_t>(LookupStrategy::kCycle)) saw_cycle = true;
    best = std::max(best, sim.sizes[i]);
    std::printf("    round %zu: k=%d strategy=%d\n", i, sim.sizes[i], sim.strategies[i]);
  }
  CHECK(saw_cycle);
  CHECK(best >= 12);
}

// Codec attach guards: non-Tekken tokenizers and missing tekken.json are rejected cleanly.
void test_tekken_codec_attach_guard() {
  std::printf("test_tekken_codec_attach_guard\n");
  extensa::tokenizer::TiktokenTokenizer unloaded;  // never loaded: Qwen4 kind, empty vocab
  LookupDrafterAdapter adapter;
  std::string err;
  CHECK(!attach_tekken_vocab_codec(adapter, unloaded, err));
  CHECK(!adapter.has_vocab_codec());
  CHECK(!err.empty());
  TempDir dir;  // no tekken.json inside
  CHECK(!attach_tekken_vocab_codec(adapter, dir.path.string(), err));
  CHECK(!adapter.has_vocab_codec());
}

// Hot-path latency of draft() with the Tekken codec attached on a structured context.
void test_tekken_codec_latency() {
  std::printf("test_tekken_codec_latency\n");
  TempDir dir;
  extensa::tokenizer::TiktokenTokenizer tok;
  std::string err;
  CHECK(load_fixture_tokenizer({"{\"", "id", "\":", "}\n"}, dir, tok, err));
  std::string full;
  for (int i = 0; i < 12; ++i) {
    char row[64];
    std::snprintf(row, sizeof row, "{\"id\": %d, \"v\": %d}\n", 100 + i, 10 * (i + 1));
    full += row;
  }
  const std::vector<int32_t> all = tok.encode(full, false);

  LookupDrafterAdapter adapter;
  CHECK(attach_tekken_vocab_codec(adapter, tok, err));
  LookupDrafter& d = adapter.inner();
  d.feed_prompt(all.data(), all.size());
  ramp_to_max(d);

  int32_t out[31];
  uint8_t strat = 0;
  const int iters = 1000;
  const auto t0 = std::chrono::steady_clock::now();
  int total = 0;
  for (int i = 0; i < iters; ++i) total += d.draft(31, out, &strat);
  const auto t1 = std::chrono::steady_clock::now();
  const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
  std::printf("  tekken json context (%zu tokens): draft avg %.2f us (strategy %d, count %d)\n",
              all.size(), avg_us, strat, total / iters);
  CHECK(strat == static_cast<uint8_t>(LookupStrategy::kTable));
  CHECK(total / iters >= 12);
  CHECK(avg_us < 30.0 * latency_budget_scale());
}

// EOS emission truncation: a verify round that sampled past the stop token must end AT it.
void test_eos_truncation() {
  std::printf("test_eos_truncation\n");
  CHECK(kTekkenStopTokenId == 2);  // Tekken pins </s> at id 2 (EOS and EOT coincide)

  // Multi-token round that verified past EOS: emission ends AT the stop token, inclusive.
  std::vector<int32_t> out = {10, 11, kTekkenStopTokenId, 12, 13};
  CHECK(truncate_emission_at_stop(out, kTekkenStopTokenId) == 3);
  CHECK((out == std::vector<int32_t>{10, 11, kTekkenStopTokenId}));

  // Stop token first: nothing past it survives.
  out = {kTekkenStopTokenId, 5};
  CHECK(truncate_emission_at_stop(out, kTekkenStopTokenId) == 1);
  CHECK(out.size() == 1 && out[0] == kTekkenStopTokenId);

  // No stop token / empty: unchanged.
  out = {1, 3, 5};
  CHECK(truncate_emission_at_stop(out, kTekkenStopTokenId) == 3);
  out.clear();
  CHECK(truncate_emission_at_stop(out, kTekkenStopTokenId) == 0);

  // Repeated stop tokens: ends at the FIRST one.
  out = {7, kTekkenStopTokenId, kTekkenStopTokenId, 9};
  CHECK(truncate_emission_at_stop(out, kTekkenStopTokenId) == 2);

  // Caller-loop simulation (main.cpp / http_server.cpp emit-until-EOS pattern): exactly the
  // pre-stop tokens are emitted and the loop stops.
  out = {20, 21, kTekkenStopTokenId, 22};
  truncate_emission_at_stop(out, kTekkenStopTokenId);
  std::vector<int32_t> emitted;
  bool stopped = false;
  for (int32_t t : out) {
    if (t == kTekkenStopTokenId) {
      stopped = true;
      break;
    }
    emitted.push_back(t);
  }
  CHECK(stopped);
  CHECK((emitted == std::vector<int32_t>{20, 21}));
}

void test_match_score_breaks_stochastic_skip_deadlock() {
  std::printf("test_match_score_breaks_stochastic_skip_deadlock\n");
  // Prompt has a 20-token function signature repeated at the end; LookupDrafter starts at level_=0
  // (budget=4), so copied==4, yet last_match_score() MUST report the true suffix match length (>=10)
  // so SamSkipController::should_skip(..., stochastic=true) passes on round 1 and ramps level_ 0->1->16!
  std::vector<int32_t> hist;
  for (int32_t t = 100; t < 130; ++t) hist.push_back(t);
  hist.push_back(999);
  for (int32_t t = 100; t < 112; ++t) hist.push_back(t);  // 12-token suffix match before anchor=112

  LookupDrafterAdapter adapter;
  std::array<int32_t, 16> draft{};
  const uint32_t copied = adapter.draft(hist, /*anchor=*/112, draft);
  CHECK(copied == 4u);
  const uint32_t match_len = std::max(copied, adapter.last_match_score());
  CHECK(match_len >= 12u);

  extensa::kit::SamSkipController ctrl{};
  CHECK(!ctrl.should_skip(copied, 5u, /*stochastic=*/true, hist.size(), false, true));  // old buggy call deadlocked!
  CHECK(ctrl.should_skip(match_len, 5u, /*stochastic=*/true, hist.size(), false, true));  // fixed!

  // Reporting full accept ramps level_ 0 -> 1 so the very next round drafts 16 tokens (snapped to V=16).
  adapter.report(copied, copied);
  hist.push_back(112);
  for (uint32_t i = 0; i < copied; ++i) hist.push_back(draft[i]);
  const int32_t next_anchor = 117;
  const uint32_t copied2 = adapter.draft(hist, next_anchor, draft);
  CHECK(copied2 >= 12u);
}

int run_lookup_drafter_tests() {
  g_failures = 0;
  test_suffix_code_edit();
  test_suffix_chaining();
  test_cycle();
  test_numeric_json();
  test_numeric_rows();
  test_hex_step();
  test_alpha_step();
  test_two_item_step();
  test_prefix_completion();
  test_periodic_stride_struct_ids();
  test_no_codec_degradation();
  test_prose_negative();
  test_budget_controller();
  test_reset_and_wrap();
  test_benchmark_16k();
  test_engine_adapter();
  test_tekken_json_rows();
  test_tekken_csv_rows();
  test_tekken_markdown_table();
  test_tekken_cycle_stream();
  test_tekken_codec_attach_guard();
  test_tekken_codec_latency();
  test_eos_truncation();
  test_match_score_breaks_stochastic_skip_deadlock();

  if (g_failures == 0) {
    std::printf("Mistral 5 lookup drafter tests passed\n");
    return 0;
  }
  std::fprintf(stderr, "Mistral 5 lookup drafter tests failed: %d checks\n", g_failures);
  return 1;
}

}  // namespace

void test_mistral5_lookup_drafter() {
  if (run_lookup_drafter_tests() != 0) std::abort();
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main() { return run_lookup_drafter_tests(); }
#endif
