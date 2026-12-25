#pragma once

// Cross-request 4-way set-associative suffix ring cache (ported from qwengine 2.0
// src/text/prompt_lookup.cpp, Apache 2.0) with separate bounded output and
// prompt/tool-observation stores. Bounded fixed host memory (~2.25 MiB per active
// store lazily allocated on first write, 0 bytes GPU VRAM), O(1) 4-way LRU lookup
// over windows 8 and 4 with strict output-recency priority within each window tier,
// thread-safe, and strictly lossless at both T=0 and T>0 (deterministic proposals
// verify against exact target p(d) with 0% TVD drift).
// Toggle via EXTENSA_SUFFIX_CACHE=1/0 (default 1); cap prompt tail indexing via
// EXTENSA_SUFFIX_PROMPT_MAX_TOKENS (default 16384, 0 disables prompt indexing).

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>
#include <vector>

namespace extensa::models::qwen4_moe {

class CrossRequestSuffixCache {
public:
    static constexpr std::array<uint32_t, 2> kWindows{8u, 4u};
    static constexpr size_t kCapacity = 65536u;          // power of 2 (~256 KiB ring per store)
    static constexpr size_t kPromptCapacity = kCapacity; // bounded prompt/tool-observation ring
    static constexpr size_t kDefaultPromptMaxTokens = 16384u;
    static constexpr size_t kMask = kCapacity - 1u;
    static constexpr int32_t kSentinel = -1;
    static constexpr size_t kSets = 16384u;      // 16384 sets x 4 ways x 16 B = 1 MiB / table
    static constexpr size_t kWays = 4u;
    static constexpr uint64_t kMinOccSeparation = 8ull;  // distinct occurrence spacing for top-4 retention
    static constexpr size_t kMatchFloor = 8u;
    static constexpr size_t kMatchLimit = 128u;
    static constexpr double kDecay = 0.9;
    static constexpr double kPriorHits = 1.0;
    static constexpr double kPriorMisses = 4.0;
    // Prompt/tool-observation matches of >=8 tokens on coding edits have high cold-start precision;
    // keep conservative output prior (1.0, 4.0, floor=8) while preventing T>0 prompt starvation.
    static constexpr size_t kPromptMatchFloor = 5u;
    static constexpr double kPromptPriorHits = 3.0;
    static constexpr double kPromptPriorMisses = 1.5;
    static constexpr double kMinProb = 0.01;
    static constexpr double kMaxProb = 0.97;

    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "kCapacity must be a power of 2");
    static_assert((kSets & (kSets - 1u)) == 0u, "kSets must be a power of 2");

    struct Proposal {
        uint32_t count{0u};
        uint32_t match_len{0u};
        int32_t window_idx{-1};
        float token_prob{0.0f};
        float expected_accepted{0.0f};
        bool from_prompt{false};
    };

    static bool env_enabled() {
        const char* env = std::getenv("EXTENSA_SUFFIX_CACHE");
        if (env != nullptr && env[0] != '\0') {
            return std::atoi(env) != 0;
        }
        return true;
    }

    static size_t env_prompt_max_tokens() {
        const char* env = std::getenv("EXTENSA_SUFFIX_PROMPT_MAX_TOKENS");
        if (env == nullptr || env[0] == '\0') {
            return kDefaultPromptMaxTokens;
        }
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll(env, &end, 10);
        if (end == env || errno != 0 || v < 0) {
            return kDefaultPromptMaxTokens;
        }
        while (*end == ' ' || *end == '\t') ++end;
        if (*end != '\0') {
            return kDefaultPromptMaxTokens;
        }
        return std::min<size_t>(static_cast<size_t>(v), kPromptCapacity);
    }

    void cache_env_setting() {
        std::lock_guard<std::mutex> lock(mu_);
        env_mode_ = env_enabled() ? 1 : 0;
        env_prompt_max_tokens_ = static_cast<int64_t>(env_prompt_max_tokens());
    }

    static double expected_accepted_for(double p, size_t count) noexcept {
        double sum = 0.0;
        double run = 1.0;
        for (size_t i = 0u; i < count; ++i) {
            run *= p;
            sum += run;
        }
        return sum;
    }

    void set_enabled_override(int mode) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        enabled_override_ = mode;  // -1 = follow env, 0 = force off, 1 = force on
    }

    void set_prompt_max_tokens_override(int64_t cap) noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        prompt_max_tokens_override_ = cap;  // < 0 = follow env, 0 = disable prompt indexing, > 0 = clamp to kPromptCapacity
    }

    bool is_enabled() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return is_enabled_unlocked();
    }

    size_t prompt_max_tokens() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return prompt_max_tokens_unlocked();
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        output_store_.clear();
        prompt_store_.clear();
        last_proposal_.clear();
        last_window_ = -1;
        last_from_prompt_ = false;
        total_proposals_ = 0ull;
        output_proposals_ = 0ull;
        prompt_proposals_ = 0ull;
        total_accepted_ = 0ull;
        output_accepted_ = 0ull;
        prompt_accepted_ = 0ull;
    }

    // Record a completed/generated sequence into the output ring buffer, separated by a sentinel
    // so continuations never bleed across distinct requests or turns.
    void record_output(const int32_t* tokens, size_t count) {
        if (tokens == nullptr || count < 5u) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (!is_enabled_unlocked()) return;
        output_store_.record(tokens, count);
    }

    void record_output(const std::vector<int32_t>& tokens) {
        record_output(tokens.data(), tokens.size());
    }

    // Record incoming prompt / tool-observation tokens into the separate bounded prompt store,
    // windowed to the trailing `prompt_max_tokens()` tokens (O(min(count, cap)) time, fixed RAM,
    // never evicting or displacing recent generated outputs).
    void record_prompt(const int32_t* tokens, size_t count) {
        record_prompt_impl(tokens, count);
    }

    void record_prompt(const std::vector<int32_t>& tokens) {
        record_prompt_impl(tokens.data(), tokens.size());
    }

    void record_prompt(const uint32_t* tokens, size_t count) {
        record_prompt_impl(tokens, count);
    }

    void record_prompt(const std::vector<uint32_t>& tokens) {
        record_prompt_impl(tokens.data(), tokens.size());
    }

    // Query the longest matching cross-request suffix continuation (windows 8, 4).
    // Within each window tier, recent generated outputs take strict priority over prompt tokens
    // so prompt indexing never drowns out recent output continuations, while an exact window-8
    // prompt/tool-observation match can still beat a short window-4 output coincidence.
    // `context[0..length-1]` must end with the current round's anchor token.
    // Writes up to `max_out` continuation tokens into `out_tokens` (stopping at sentinel or EOS/EOT if provided).
    Proposal propose(const int32_t* context,
                     size_t length,
                     int32_t* out_tokens,
                     uint32_t max_out,
                     int32_t eos_id = -1,
                     int32_t eot_id = -1) {
        std::lock_guard<std::mutex> lock(mu_);
        last_proposal_.clear();
        last_window_ = -1;
        last_from_prompt_ = false;
        Proposal res{};
        if (!is_enabled_unlocked() || context == nullptr || out_tokens == nullptr ||
            max_out == 0u || length < kWindows.back() ||
            (output_store_.empty() && prompt_store_.empty())) {
            return res;
        }

        for (size_t w = 0u; w < kWindows.size(); ++w) {
            if (output_store_.lookup_window(w, context, length, out_tokens, max_out, eos_id, eot_id, res)) {
                res.from_prompt = false;
                last_proposal_.assign(out_tokens, out_tokens + res.count);
                last_window_ = static_cast<int32_t>(w);
                last_from_prompt_ = false;
                ++total_proposals_;
                ++output_proposals_;
                return res;
            }
            if (prompt_store_.lookup_window(w, context, length, out_tokens, max_out, eos_id, eot_id, res)) {
                res.from_prompt = true;
                last_proposal_.assign(out_tokens, out_tokens + res.count);
                last_window_ = static_cast<int32_t>(w);
                last_from_prompt_ = true;
                ++total_proposals_;
                ++prompt_proposals_;
                return res;
            }
        }
        return res;
    }

    // Score the most recent proposal against committed draft tokens (decayed online EMA).
    void observe(const int32_t* committed, uint32_t committed_count) {
        std::lock_guard<std::mutex> lock(mu_);
        if (last_window_ < 0 || last_proposal_.empty()) return;
        const size_t limit = std::min<size_t>(last_proposal_.size(), committed_count);
        size_t hits = 0u;
        while (hits < limit && committed != nullptr && last_proposal_[hits] == committed[hits]) {
            ++hits;
        }
        Store& store = last_from_prompt_ ? prompt_store_ : output_store_;
        Estimate& est = store.estimates[static_cast<size_t>(last_window_)];
        est.hits = kDecay * est.hits + static_cast<double>(hits);
        est.misses = kDecay * est.misses + (hits < limit ? 1.0 : 0.0);
        total_accepted_ += static_cast<uint64_t>(hits);
        if (last_from_prompt_) {
            prompt_accepted_ += static_cast<uint64_t>(hits);
        } else {
            output_accepted_ += static_cast<uint64_t>(hits);
        }
        last_window_ = -1;
        last_from_prompt_ = false;
        last_proposal_.clear();
    }

    uint64_t total_recorded() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return output_store_.total_recorded + prompt_store_.total_recorded;
    }

    uint64_t output_recorded() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return output_store_.total_recorded;
    }

    uint64_t prompt_recorded() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return prompt_store_.total_recorded;
    }

    uint64_t total_proposals() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_proposals_;
    }

    uint64_t output_proposals() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return output_proposals_;
    }

    uint64_t prompt_proposals() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return prompt_proposals_;
    }

    uint64_t total_accepted() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return total_accepted_;
    }

    uint64_t output_accepted() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return output_accepted_;
    }

    uint64_t prompt_accepted() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return prompt_accepted_;
    }

    size_t memory_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return output_store_.memory_bytes() + prompt_store_.memory_bytes();
    }

private:
    struct HistoryTable {
        struct Slot {
            uint64_t key{0ull};
            uint64_t end1{0ull};  // monotonic logical ring index + 1; 0 marks empty
        };
        std::vector<Slot> slots;

        void ensure_allocated() {
            if (slots.empty()) slots.resize(kSets * kWays);
        }

        void insert_prealloc(uint64_t key, uint64_t end) noexcept {
            const size_t base = static_cast<size_t>(key & (kSets - 1u)) * kWays;
            const uint64_t new_end1 = end + 1ull;
            size_t victim = base;
            uint64_t min_end1 = slots[base].end1;
            for (size_t w = 0u; w < kWays; ++w) {
                Slot& s = slots[base + w];
                if (s.end1 != 0ull && s.key == key &&
                    (new_end1 <= s.end1 || (new_end1 - s.end1) <= kMinOccSeparation)) {
                    // Collapse near-duplicate adjacent repeats in-place so repeated tokens
                    // cannot crowd out distinct earlier occurrences in the 4-way set.
                    s.end1 = new_end1;
                    return;
                }
                if (s.end1 < min_end1) {
                    min_end1 = s.end1;
                    victim = base + w;
                }
            }
            // Retain up to kWays (4) distinct occurrences per set via LRU replacement.
            slots[victim] = Slot{key, new_end1};
        }

        size_t find_all(uint64_t key, std::array<uint64_t, kWays>& out_end1) const noexcept {
            if (slots.empty()) return 0u;
            const size_t base = static_cast<size_t>(key & (kSets - 1u)) * kWays;
            size_t n = 0u;
            for (size_t w = 0u; w < kWays; ++w) {
                const Slot& s = slots[base + w];
                if (s.end1 != 0ull && s.key == key) {
                    out_end1[n++] = s.end1;
                }
            }
            return n;
        }

        size_t memory_bytes() const noexcept {
            return slots.capacity() * sizeof(Slot);
        }
    };

    struct Estimate {
        double hits{0.0};
        double misses{0.0};
    };

    template <typename TokenT>
    static int32_t to_token_id(TokenT tok) noexcept {
        if constexpr (std::is_signed_v<TokenT>) {
            return static_cast<int32_t>(tok);
        } else {
            return (tok <= static_cast<TokenT>(INT32_MAX)) ? static_cast<int32_t>(tok) : kSentinel;
        }
    }

    template <typename TokenT>
    static uint64_t window_hash(const TokenT* tokens, uint32_t length) noexcept {
        uint64_t hash = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(length);
        for (uint32_t i = 0u; i < length; ++i) {
            hash ^= static_cast<uint32_t>(tokens[i]);
            hash *= 0xff51afd7ed558ccdull;
            hash ^= hash >> 32;
        }
        return hash;
    }

    static double compute_probability(double hits,
                                      double misses,
                                      size_t match,
                                      double prior_hits = kPriorHits,
                                      double prior_misses = kPriorMisses,
                                      size_t match_floor = kMatchFloor) noexcept {
        const double matched = static_cast<double>(match > match_floor ? (match - match_floor) : 0u);
        const double prob = (hits + prior_hits + matched) /
                            (hits + misses + prior_hits + prior_misses + matched);
        return std::clamp(prob, kMinProb, kMaxProb);
    }

    struct Store {
        double prior_hits{kPriorHits};
        double prior_misses{kPriorMisses};
        size_t match_floor{kMatchFloor};
        std::vector<int32_t> ring;
        uint64_t pos{0ull};
        std::array<HistoryTable, kWindows.size()> tables{};
        std::array<Estimate, kWindows.size()> estimates{};
        uint64_t total_recorded{0ull};

        constexpr Store(double ph = kPriorHits, double pm = kPriorMisses, size_t mf = kMatchFloor) noexcept
            : prior_hits(ph), prior_misses(pm), match_floor(mf) {}

        bool empty() const noexcept {
            return pos == 0ull || ring.empty();
        }

        void clear() {
            ring.clear();
            ring.shrink_to_fit();
            pos = 0ull;
            for (auto& tbl : tables) {
                tbl.slots.clear();
                tbl.slots.shrink_to_fit();
            }
            estimates = {};
            total_recorded = 0ull;
        }

        size_t memory_bytes() const noexcept {
            size_t total = ring.capacity() * sizeof(int32_t);
            for (const auto& tbl : tables) total += tbl.memory_bytes();
            return total;
        }

        template <typename TokenT>
        void record(const TokenT* tokens, size_t count) {
            if (ring.empty()) ring.assign(kCapacity, kSentinel);
            for (auto& tbl : tables) tbl.ensure_allocated();
            if (pos > 0ull && ring[(pos - 1ull) & kMask] != kSentinel) {
                ring[pos & kMask] = kSentinel;
                ++pos;
            }
            size_t run_len = 0u;
            for (size_t i = 0u; i < count; ++i) {
                const int32_t tok = to_token_id(tokens[i]);
                if (tok < 0) {
                    ring[pos & kMask] = kSentinel;
                    ++pos;
                    run_len = 0u;
                    continue;
                }
                ring[pos & kMask] = tok;
                ++run_len;
                ++total_recorded;
                if (i + 1u < count && to_token_id(tokens[i + 1u]) >= 0) {
                    for (size_t w = 0u; w < kWindows.size(); ++w) {
                        const uint32_t len = kWindows[w];
                        if (run_len < len) continue;
                        tables[w].insert_prealloc(window_hash(tokens + i + 1u - len, len), pos);
                    }
                }
                ++pos;
            }
        }

        bool lookup_window(size_t w,
                           const int32_t* context,
                           size_t length,
                           int32_t* out_tokens,
                           uint32_t max_out,
                           int32_t eos_id,
                           int32_t eot_id,
                           Proposal& out_prop) const noexcept {
            if (pos == 0ull || ring.empty()) return false;
            const uint32_t size = kWindows[w];
            if (length < size) return false;
            const uint64_t hist_min = (pos > kCapacity) ? (pos - kCapacity) : 0ull;
            const int32_t* suffix = context + length - size;
            std::array<uint64_t, kWays> cand_end1{};
            const size_t n_cand = tables[w].find_all(window_hash(suffix, size), cand_end1);
            if (n_cand == 0u) return false;

            uint64_t best_end1 = 0ull;
            size_t best_match = 0u;
            for (size_t c = 0u; c < n_cand; ++c) {
                const uint64_t end1 = cand_end1[c];
                const uint64_t end = end1 - 1ull;
                if (end + 1ull < size || (end + 1ull - size) < hist_min) continue;
                if (end + 1ull >= pos) continue;
                const int32_t first_next = ring[(end + 1ull) & kMask];
                if (first_next == kSentinel || first_next < 0) continue;
                if ((eos_id >= 0 && first_next == eos_id) || (eot_id >= 0 && first_next == eot_id)) continue;

                bool exact = true;
                for (uint32_t i = 0u; i < size; ++i) {
                    if (ring[(end + 1ull - size + i) & kMask] != suffix[i]) {
                        exact = false;
                        break;
                    }
                }
                if (!exact) continue;

                size_t match = size;
                while (match < kMatchLimit && end >= match && (end - match) >= hist_min &&
                       length - 1u >= match) {
                    const int32_t ht = ring[(end - match) & kMask];
                    if (ht == kSentinel || ht != context[length - 1u - match]) break;
                    ++match;
                }

                // Prefer longest backward context match; break ties by recency (largest end1).
                if (best_end1 == 0ull || match > best_match || (match == best_match && end1 > best_end1)) {
                    best_end1 = end1;
                    best_match = match;
                }
            }
            if (best_end1 == 0ull) return false;

            const uint64_t end = best_end1 - 1ull;
            uint32_t count = 0u;
            while (count < max_out && end + 1ull + count < pos) {
                const int32_t tok = ring[(end + 1ull + count) & kMask];
                if (tok == kSentinel || tok < 0) break;
                if ((eos_id >= 0 && tok == eos_id) || (eot_id >= 0 && tok == eot_id)) break;
                out_tokens[count++] = tok;
            }
            if (count == 0u) return false;

            const double prob = compute_probability(
                estimates[w].hits, estimates[w].misses, best_match, prior_hits, prior_misses, match_floor);
            out_prop.count = count;
            out_prop.match_len = static_cast<uint32_t>(best_match);
            out_prop.window_idx = static_cast<int32_t>(w);
            out_prop.token_prob = static_cast<float>(prob);
            out_prop.expected_accepted = static_cast<float>(expected_accepted_for(prob, count));
            return true;
        }
    };

    template <typename TokenT>
    void record_prompt_impl(const TokenT* tokens, size_t count) {
        if (tokens == nullptr || count < 5u) return;
        std::lock_guard<std::mutex> lock(mu_);
        if (!is_enabled_unlocked()) return;
        const size_t cap = prompt_max_tokens_unlocked();
        if (cap < 5u) return;
        const size_t start = (count > cap) ? (count - cap) : 0u;
        prompt_store_.record(tokens + start, count - start);
    }

    bool is_enabled_unlocked() const noexcept {
        if (enabled_override_ >= 0) return enabled_override_ != 0;
        return env_mode_ >= 0 ? env_mode_ != 0 : env_enabled();
    }

    size_t prompt_max_tokens_unlocked() const noexcept {
        if (prompt_max_tokens_override_ >= 0) {
            return std::min<size_t>(static_cast<size_t>(prompt_max_tokens_override_), kPromptCapacity);
        }
        if (env_prompt_max_tokens_ >= 0) {
            return std::min<size_t>(static_cast<size_t>(env_prompt_max_tokens_), kPromptCapacity);
        }
        return env_prompt_max_tokens();
    }

    mutable std::mutex mu_;
    int enabled_override_{-1};
    int env_mode_{-1};
    int64_t prompt_max_tokens_override_{-1};
    int64_t env_prompt_max_tokens_{-1};
    Store output_store_{kPriorHits, kPriorMisses, kMatchFloor};
    Store prompt_store_{kPromptPriorHits, kPromptPriorMisses, kPromptMatchFloor};
    std::vector<int32_t> last_proposal_;
    int32_t last_window_{-1};
    bool last_from_prompt_{false};
    uint64_t total_proposals_{0ull};
    uint64_t output_proposals_{0ull};
    uint64_t prompt_proposals_{0ull};
    uint64_t total_accepted_{0ull};
    uint64_t output_accepted_{0ull};
    uint64_t prompt_accepted_{0ull};
};

}  // namespace extensa::models::qwen4_moe
