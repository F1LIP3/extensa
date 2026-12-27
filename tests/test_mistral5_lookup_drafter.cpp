// CPU-only standalone tests for the Mistral 5 lookup drafter (suffix / cycle / table strategies,
// B <= 32 verify window). Build and run from the repo root:
//   g++ -O2 -std=c++20 -Iinclude src/models/mistral5/lookup_drafter.cpp
//       tests/test_mistral5_lookup_drafter.cpp -o /tmp/test_lookup32 && /tmp/test_lookup32
#include "extensa/models/mistral5/lookup_drafter.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using extensa::models::mistral5::LookupDrafter;
using extensa::models::mistral5::LookupStrategy;

int g_failures = 0;

#define CHECK(cond)                                                       \
  do {                                                                    \
    if (!(cond)) {                                                        \
      std::printf("  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
      ++g_failures;                                                       \
    }                                                                     \
  } while (0)

void check_eq(const std::string& got, const std::string& want, int line) {
  if (got == want) return;
  std::printf("  FAIL line %d\n    got:  %s\n    want: %s\n", line, got.c_str(), want.c_str());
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
  CHECK(avg_us < 20.0);
}

// Adaptive budget controller: k scales 4 -> 8 -> 16 -> 31 on consecutive full accepts and
// drops back on rejections; per-strategy EMAs track the hit rate.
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
  d.record_outcome(n, n, strat);
  d.record_outcome(n, n, strat);
  CHECK(d.budget() == 8);
  CHECK(d.strategy_ema(strat) > ema0);

  n = d.draft(31, out, &strat);
  CHECK(n == 8);
  d.record_outcome(n, n, strat);
  d.record_outcome(n, n, strat);
  CHECK(d.budget() == 16);

  n = d.draft(31, out, &strat);
  CHECK(n == 16);
  d.record_outcome(n, n, strat);
  d.record_outcome(n, n, strat);
  CHECK(d.budget() == 31);

  n = d.draft(31, out, &strat);
  CHECK(n == 31);

  // Rejections lower the budget again and cool the EMA.
  n = d.draft(31, out, &strat);
  const float ema_hot = d.strategy_ema(strat);
  d.record_outcome(n, 0, strat);
  d.record_outcome(n, 0, strat);
  CHECK(d.budget() == 16);
  CHECK(d.strategy_ema(strat) < ema_hot);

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
    CHECK(feed_ms < 100.0);
    CHECK(avg_us < 50.0);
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
    CHECK(avg_us < 50.0);
  }
}

void test_engine_adapter() {
  std::printf("test_engine_adapter\n");
  extensa::models::mistral5::LookupDrafterAdapter adapter(4096, 16384);
  extensa::models::mistral5::TokenLookupDrafter* iface = &adapter;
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
  test_no_codec_degradation();
  test_prose_negative();
  test_budget_controller();
  test_reset_and_wrap();
  test_benchmark_16k();
  test_engine_adapter();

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
