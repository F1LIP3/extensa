// Standalone CPU unit tests for CrossRequestSuffixCache (G-P3-A3):
//   1. Store-specific prompt prior (3.0, 1.5, floor=5) fixing cold-start T>0 starvation
//      while preserving conservative output prior (1.0, 4.0, floor=8).
//   2. Top-4 multi-occurrence per key retention & longest-backward-match selection
//      (with recency tie-breaking, near-duplicate repeat collapsing, and EOS-deadend skipping).
//
// Compile & run (CPU-only):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iinclude tests/test_suffix_cache.cpp -o /tmp/test_suffix_cache && /tmp/test_suffix_cache

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "extensa/models/qwen4_moe/suffix_cache.hpp"

namespace {

using extensa::models::qwen4_moe::CrossRequestSuffixCache;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

bool approx_eq(double a, double b, double tol = 1e-4) {
    return std::fabs(a - b) <= tol;
}

void test_store_specific_prompt_prior() {
    CrossRequestSuffixCache sc;
    sc.set_enabled_override(1);

    // Cold-start 10-token exact prompt match with 7 continuation tokens.
    const std::vector<int32_t> prompt_seq = {
        101, 102, 103, 104, 105, 106, 107, 108, 109, 110,  // 10-token match context
        201, 202, 203, 204, 205, 206, 207                  // 7-token continuation
    };
    sc.record_prompt(prompt_seq);

    int32_t out[16]{};
    const auto p_prompt = sc.propose(prompt_seq.data(), 10u, out, 7u);
    CHECK(p_prompt.count == 7u);
    CHECK(p_prompt.from_prompt);
    CHECK(p_prompt.window_idx == 0);
    CHECK(p_prompt.match_len == 10u);

    // Exact cold prompt prior math: prior_hits=3.0, prior_misses=1.5, match_floor=5
    // matched = 10 - 5 = 5 => p = (3.0 + 5.0) / (3.0 + 1.5 + 5.0) = 8.0 / 9.5 ~= 0.842105
    const double exp_p_prompt = (3.0 + 5.0) / (3.0 + 1.5 + 5.0);
    const double exp_acc_prompt = CrossRequestSuffixCache::expected_accepted_for(exp_p_prompt, 7u);
    CHECK(approx_eq(p_prompt.token_prob, exp_p_prompt, 1e-4));
    CHECK(approx_eq(p_prompt.expected_accepted, exp_acc_prompt, 1e-3));
    // Must clear the T>0 cold-start gate (> max(2.0, ~3.5)) immediately on Turn 1!
    CHECK(p_prompt.expected_accepted > 3.5f);

    // Also verify cold 8-token prompt match clears 3.0 expected accepted tokens (old prior gave 0.25!).
    const auto p_prompt8 = sc.propose(prompt_seq.data() + 2u, 8u, out, 7u);
    const double exp_p_prompt8 = (3.0 + 3.0) / (3.0 + 1.5 + 3.0);  // 6.0 / 7.5 = 0.80
    CHECK(p_prompt8.match_len == 8u && p_prompt8.from_prompt);
    CHECK(approx_eq(p_prompt8.token_prob, exp_p_prompt8, 1e-4));
    CHECK(p_prompt8.expected_accepted > 3.0f);

    // Compare against cold output_store_ with identical 10-token match: must stay conservative (1.0, 4.0, floor=8).
    const std::vector<int32_t> out_seq = {
        301, 302, 303, 304, 305, 306, 307, 308, 309, 310,
        401, 402, 403, 404, 405, 406, 407
    };
    sc.record_output(out_seq);
    const auto p_out = sc.propose(out_seq.data(), 10u, out, 7u);
    CHECK(p_out.count == 7u && !p_out.from_prompt && p_out.match_len == 10u);
    const double exp_p_out = (1.0 + 2.0) / (1.0 + 4.0 + 2.0);  // 3/7 ~= 0.42857
    CHECK(approx_eq(p_out.token_prob, exp_p_out, 1e-4));
    CHECK(p_out.expected_accepted < 1.0f);

    // Verify fast online EMA decay if prompt proposal is completely rejected (lossless adaptation).
    const auto p_rej = sc.propose(prompt_seq.data(), 10u, out, 7u);
    CHECK(p_rej.from_prompt);
    const int32_t wrong_toks[7] = {999, 998, 997, 996, 995, 994, 993};
    sc.observe(wrong_toks, 7u);
    const auto p_after_miss = sc.propose(prompt_seq.data(), 10u, out, 7u);
    CHECK(p_after_miss.token_prob < p_prompt.token_prob);
}

void test_top4_multi_occurrence_longest_backward_match() {
    CrossRequestSuffixCache sc;
    sc.set_enabled_override(1);

    // Shared 8-token suffix key that recurs across 4 distinct files/functions in a prompt.
    const std::vector<int32_t> key8 = {5001, 5002, 5003, 5004, 5005, 5006, 5007, 5008};

    auto make_block = [&](int32_t prefix_base, int32_t cont_base) {
        std::vector<int32_t> v;
        // 12 unique preceding context tokens (distinguishing each occurrence)
        for (int32_t i = 0; i < 12; ++i) v.push_back(prefix_base + i);
        // Shared 8-token window key
        v.insert(v.end(), key8.begin(), key8.end());
        // Unique 6-token continuation
        for (int32_t i = 0; i < 6; ++i) v.push_back(cont_base + i);
        return v;
    };

    // Record 4 distinct occurrences (separated by > 8 tokens each).
    const auto occ0 = make_block(10000, 11000);  // oldest of the 4
    const auto occ1 = make_block(20000, 21000);
    const auto occ2 = make_block(30000, 31000);
    const auto occ3 = make_block(40000, 41000);  // most recent

    sc.record_prompt(occ0);
    sc.record_prompt(occ1);
    sc.record_prompt(occ2);
    sc.record_prompt(occ3);

    // Memory footprint must remain identical (0 extra RAM; still 16384 sets x 4 ways x 16 B per table).
    CHECK(sc.memory_bytes() <= (3u << 20));

    int32_t out[16]{};

    // Query matching occ0's preceding context (oldest occurrence): MUST beat occ3 despite occ3 being newer!
    {
        std::vector<int32_t> q(occ0.begin(), occ0.begin() + 20);  // 12 prefix + 8 key
        const auto p = sc.propose(q.data(), q.size(), out, 6u);
        CHECK(p.count == 6u && p.from_prompt && p.window_idx == 0);
        CHECK(p.match_len == 20u);
        CHECK(out[0] == 11000 && out[5] == 11005);
    }

    // Query matching occ1's partial preceding context (last 4 prefix tokens + 8 key = 12 match):
    {
        std::vector<int32_t> q(occ1.begin() + 8, occ1.begin() + 20);
        const auto p = sc.propose(q.data(), q.size(), out, 6u);
        CHECK(p.count == 6u && p.match_len == 12u);
        CHECK(out[0] == 21000 && out[5] == 21005);
    }

    // Query matching occ2's full context:
    {
        std::vector<int32_t> q(occ2.begin(), occ2.begin() + 20);
        const auto p = sc.propose(q.data(), q.size(), out, 6u);
        CHECK(p.count == 6u && p.match_len == 20u);
        CHECK(out[0] == 31000 && out[5] == 31005);
    }

    // Query with ONLY the bare 8-token key (all 4 tie at match_len == 8): MUST break ties by recency (occ3)!
    {
        const auto p = sc.propose(key8.data(), key8.size(), out, 6u);
        CHECK(p.count == 6u && p.match_len == 8u);
        CHECK(out[0] == 41000 && out[5] == 41005);
    }

    // Adding a 5th distinct occurrence evicts LRU (occ0) while retaining occ1, occ2, occ3, occ4.
    const auto occ4 = make_block(50000, 51000);
    sc.record_prompt(occ4);
    {
        // occ1 must still be retained & matched!
        std::vector<int32_t> q1(occ1.begin(), occ1.begin() + 20);
        const auto p1 = sc.propose(q1.data(), q1.size(), out, 6u);
        CHECK(p1.count == 6u && p1.match_len == 20u && out[0] == 21000);

        // occ4 (newest) must match!
        std::vector<int32_t> q4(occ4.begin(), occ4.begin() + 20);
        const auto p4 = sc.propose(q4.data(), q4.size(), out, 6u);
        CHECK(p4.count == 6u && p4.match_len == 20u && out[0] == 51000);

        // occ0 was evicted: bare key8 still matches (tie -> occ4), NOT match_len=20 from occ0.
        std::vector<int32_t> q0(occ0.begin(), occ0.begin() + 20);
        const auto p0 = sc.propose(q0.data(), q0.size(), out, 6u);
        CHECK(p0.count == 6u && p0.match_len == 8u && out[0] == 51000);
    }
}

void test_near_duplicate_collapse_and_eos_deadend_skip() {
    CrossRequestSuffixCache sc;
    sc.set_enabled_override(1);

    // 1. A repeated 4-token run (e.g. "777, 777, 777, 777" repeating 12 times in a row)
    // should collapse near-adjacent positions (<= 8 apart) instead of wiping out an earlier
    // distinct occurrence with a long backward match.
    std::vector<int32_t> early = {8001, 8002, 8003, 8004, 8005, 8006, 777, 777, 777, 777, 8100, 8101, 8102, 8103};
    sc.record_prompt(early);

    std::vector<int32_t> repeat_run = {9001, 9002, 777, 777, 777, 777, 777, 777, 777, 777, 777, 777, 9100, 9101};
    sc.record_prompt(repeat_run);

    int32_t out[8]{};
    const std::vector<int32_t> q_early = {8001, 8002, 8003, 8004, 8005, 8006, 777, 777, 777, 777};
    const auto pe = sc.propose(q_early.data(), q_early.size(), out, 4u);
    CHECK(pe.count == 4u && pe.match_len == 10u && out[0] == 8100);

    // 2. If the most recent occurrence of a key is immediately followed by EOS, lookup_window
    // must skip that dead-end and fall back to an earlier valid occurrence in the 4-way set!
    constexpr int32_t kEos = 248044;
    const std::vector<int32_t> valid_occ = {6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6101, 6102, 6103};
    const std::vector<int32_t> eos_occ = {6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, kEos, 6999};
    sc.record_prompt(valid_occ);
    sc.record_prompt(eos_occ);

    const auto p_skip = sc.propose(valid_occ.data(), 8u, out, 4u, /*eos_id=*/kEos);
    CHECK(p_skip.count == 3u && out[0] == 6101 && out[2] == 6103);
}

}  // namespace

int main() {
    test_store_specific_prompt_prior();
    test_top4_multi_occurrence_longest_backward_match();
    test_near_duplicate_collapse_and_eos_deadend_skip();
    std::printf("PASS: test_suffix_cache (store-specific prompt prior, top-4 multi-occurrence longest match, "
                "near-duplicate collapse, EOS dead-end skip)\n");
    return 0;
}
