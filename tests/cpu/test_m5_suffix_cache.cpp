#include "extensa/core/assert.hpp"
#include "extensa/core/disk_prefix_format.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/spec_rej_log.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/kit/spec_lookup.hpp"
#include "extensa/models/mistral5/engine.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct ScopedEnvGuard {
    const char* key;
    std::optional<std::string> prev;

    explicit ScopedEnvGuard(const char* k, const char* val) : key(k) {
        if (const char* cur = std::getenv(k)) prev = std::string(cur);
        if (val != nullptr)
            extensa::compat::set_env(k, val);
        else
            extensa::compat::unset_env(k);
    }

    ~ScopedEnvGuard() {
        if (prev.has_value())
            extensa::compat::set_env(key, prev->c_str());
        else
            extensa::compat::unset_env(key);
    }
};

std::string b64_encode(const std::string& in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; ++k)
            v = (v << 8) | (i + k < in.size() ? static_cast<uint8_t>(in[i + k]) : 0u);
        for (size_t k = 0; k < 4; ++k)
            out += (i + k > in.size()) ? '=' : kTab[(v >> (18 - 6 * k)) & 63u];
    }
    return out;
}

fs::path make_synthetic_tekken_dir(const fs::path& base) {
    const fs::path dir = base / "tekken_model";
    fs::create_directories(dir);
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    for (const char* m : {"int", "void", "return", "const", "auto", "struct", "class", "namespace",
                          "float", "double", "for", "while", "if", "else", "true", "false",
                          "hello", " world", "extensa", "mistral"}) {
        vocab.emplace_back(m);
    }
    const size_t total = vocab.size() + 1000;
    std::ofstream ofs(dir / "tekken.json", std::ios::binary);
    EXTENSA_ASSERT(ofs.is_open());
    ofs << "{\n\"config\": {\"pattern\": \"[^\\\\r\\\\n\\\\p{L}\\\\p{N}]?[\\\\p{Lu}\\\\p{Lt}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]*"
           "[\\\\p{Ll}\\\\p{Lm}\\\\p{Lo}\\\\p{M}]+|\\\\p{N}{1,3}| ?[^\\\\s\\\\p{L}\\\\p{N}]+|\\\\s+\","
           " \"num_vocab_tokens\": 9, \"default_vocab_size\": " << total
        << ", \"default_num_special_tokens\": 1000, \"version\": \"v15\"},\n\"vocab\": [\n";
    for (size_t r = 0; r < vocab.size(); ++r) {
        if (r) ofs << ",";
        ofs << "{\"rank\": " << r << ", \"token_bytes\": \"" << b64_encode(vocab[r])
            << "\", \"token_str\": null}\n";
    }
    ofs << "],\n\"special_tokens\": ["
           "{\"rank\": 0, \"token_str\": \"<unk>\", \"is_control\": true}, "
           "{\"rank\": 1, \"token_str\": \"<s>\", \"is_control\": true}, "
           "{\"rank\": 2, \"token_str\": \"</s>\", \"is_control\": true}, "
           "{\"rank\": 3, \"token_str\": \"[INST]\", \"is_control\": true}, "
           "{\"rank\": 4, \"token_str\": \"[/INST]\", \"is_control\": true}, "
           "{\"rank\": 5, \"token_str\": \"[AVAILABLE_TOOLS]\", \"is_control\": true}, "
           "{\"rank\": 6, \"token_str\": \"[/AVAILABLE_TOOLS]\", \"is_control\": true}, "
           "{\"rank\": 7, \"token_str\": \"[TOOL_RESULTS]\", \"is_control\": true}, "
           "{\"rank\": 8, \"token_str\": \"[/TOOL_RESULTS]\", \"is_control\": true}, "
           "{\"rank\": 9, \"token_str\": \"[TOOL_CALLS]\", \"is_control\": true}, "
           "{\"rank\": 10, \"token_str\": \"[IMG]\", \"is_control\": true}, "
           "{\"rank\": 17, \"token_str\": \"[SYSTEM_PROMPT]\", \"is_control\": true}, "
           "{\"rank\": 18, \"token_str\": \"[/SYSTEM_PROMPT]\", \"is_control\": true}, "
           "{\"rank\": 32, \"token_str\": \"[ARGS]\", \"is_control\": true}, "
           "{\"rank\": 33, \"token_str\": \"[CALL_ID]\", \"is_control\": true}, "
           "{\"rank\": 34, \"token_str\": \"[THINK]\", \"is_control\": true}, "
           "{\"rank\": 35, \"token_str\": \"[/THINK]\", \"is_control\": true}, "
           "{\"rank\": 36, \"token_str\": \"[MODEL_SETTINGS]\", \"is_control\": true}, "
           "{\"rank\": 37, \"token_str\": \"[/MODEL_SETTINGS]\", \"is_control\": true}]\n}\n";
    return dir;
}

// Reference full-vocab sampler identical to Mistral5Engine::sample_row (no rep penalty / grammar).
int32_t ref_sample_full_vocab(const std::vector<float>& logits,
                              const extensa::SamplingParams& p,
                              float min_p,
                              uint64_t seed) {
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    size_t count = order.size();
    if (min_p > 0.0f) {
        const float peak_raw = logits[*std::min_element(order.begin(), order.end(), cmp)];
        const float floor_logit = peak_raw + p.temperature * std::log(min_p) - 1e-3f;
        count = static_cast<size_t>(
            std::partition(order.begin(), order.end(), [&](int32_t id) { return logits[id] >= floor_logit; }) -
            order.begin());
    }
    size_t k = p.top_k > 0 ? std::min<size_t>(count, static_cast<size_t>(p.top_k)) : count;
    std::partial_sort(order.begin(), order.begin() + k, order.begin() + count, cmp);
    const float peak = logits[order[0]];
    std::vector<float> probs(k);
    double sum = 0.0;
    for (size_t j = 0; j < k; ++j) {
        const float v = std::exp((logits[order[j]] - peak) / p.temperature);
        if (min_p > 0.0f && v < min_p && j > 0u) {
            k = j;
            break;
        }
        probs[j] = v;
        sum += v;
    }
    double mass = 0.0;
    size_t keep = 0;
    do {
        mass += probs[keep++];
    } while (keep < k && mass < p.top_p * sum);
    std::mt19937_64 rng(seed);
    double draw = std::generate_canonical<double, 53>(rng) * mass;
    int32_t res = order[0];
    for (size_t j = 0; j < keep; ++j) {
        res = order[j];
        draw -= probs[j];
        if (draw <= 0.0) break;
    }
    return res;
}

void extract_top_k(const std::vector<float>& logits,
                   uint32_t k,
                   std::vector<int32_t>& out_ids,
                   std::vector<float>& out_vals) {
    std::vector<int32_t> order(logits.size());
    std::iota(order.begin(), order.end(), 0);
    auto cmp = [&](int32_t a, int32_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    std::partial_sort(order.begin(), order.begin() + k, order.end(), cmp);
    out_ids.resize(k);
    out_vals.resize(k);
    for (uint32_t i = 0; i < k; ++i) {
        out_ids[i] = order[i];
        out_vals[i] = logits[order[i]];
    }
}

void verify_q6_dp4a_default_false() {
    {
        const ScopedEnvGuard g("EXTENSA_Q6_DP4A", nullptr);
        const auto cfg = extensa::RuntimeConfig::from_env();
        EXTENSA_ASSERT(!cfg.ops.q6_dp4a);
    }
    {
        const ScopedEnvGuard g("EXTENSA_Q6_DP4A", "");
        const auto cfg = extensa::RuntimeConfig::from_env();
        EXTENSA_ASSERT(!cfg.ops.q6_dp4a);
    }
    {
        const ScopedEnvGuard g("EXTENSA_Q6_DP4A", "1");
        const auto cfg = extensa::RuntimeConfig::from_env();
        EXTENSA_ASSERT(cfg.ops.q6_dp4a);
    }
}

void verify_m5_suffix_cache_persist_and_seed() {
    using extensa::models::mistral5::Mistral5Engine;
    using extensa::kit::CrossRequestSuffixCache;

    const fs::path tmp =
        fs::temp_directory_path() / ("extensa-m5-sc-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    const fs::path tok_dir = make_synthetic_tekken_dir(tmp);
    extensa::tokenizer::TiktokenTokenizer tok;
    std::string err;
    EXTENSA_ASSERT_MSG(tok.load(tok_dir.string(), err), err.c_str());
    EXTENSA_ASSERT(tok.kind() == extensa::tokenizer::TokenizerKind::MistralTekken);

    // Seed a mini source repo into Mistral5Engine's suffix cache and persist EXSC0001 to disk.
    const fs::path repo_dir = tmp / "repo";
    fs::create_directories(repo_dir / "src");
    fs::create_directories(repo_dir / ".git");
    {
        std::ofstream f(repo_dir / "src" / "sample.cpp");
        f << "namespace extensa { int compute_fast_path(int x) { return x * 2 + 1; } }\n"
             "struct Runner { void execute() { compute_fast_path(42); } };\n";
    }
    {
        std::ofstream f(repo_dir / ".git" / "HEAD");
        f << "ref: refs/heads/main\n";
    }

    const std::string cache_file = (tmp / "m5_suffix.exsc").string();
    const uint64_t fp = extensa::compute_model_fingerprint("mistral5", tok_dir.string(), "", 1.0f, "", false);

    std::vector<int32_t> seeded_tokens = tok.encode(
        "namespace extensa { int compute_fast_path(int x) { return x * 2 + 1; } }\n", false);
    EXTENSA_ASSERT(seeded_tokens.size() >= 12u);

    {
        Mistral5Engine eng;
        eng.suffix_cache().set_enabled_override(1);
        eng.configure_suffix_cache_persistence(cache_file, fp);
        const int64_t seeded_files = eng.seed_suffix_cache_from_dir(repo_dir.string(), tok);
        EXTENSA_ASSERT(seeded_files == 1);

        // Verify seeded prefix produces an exact suffix-cache hit.
        int32_t out[16]{};
        const auto prop = eng.suffix_cache().propose(
            seeded_tokens.data(), 8u, out, 8u,
            extensa::kit::kTekkenStopTokenId, extensa::kit::kTekkenStopTokenId);
        EXTENSA_ASSERT(prop.count >= 4u);
        for (uint32_t i = 0; i < prop.count; ++i) {
            EXTENSA_ASSERT(out[i] == seeded_tokens[8u + i]);
        }

        // Also record a multi-token response ending with Tekken EOS (2) and ensure stop truncation works.
        const std::vector<int32_t> reply = {1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019,
                                            extensa::kit::kTekkenStopTokenId, 1099};
        eng.suffix_cache().record_output(reply);
        eng.flush_suffix_cache();
        EXTENSA_ASSERT(fs::exists(cache_file));
    }

    // Reload EXSC0001 into a fresh Mistral5Engine instance and verify both seeded & recorded hits survive.
    {
        Mistral5Engine reloaded;
        reloaded.suffix_cache().set_enabled_override(1);
        reloaded.configure_suffix_cache_persistence(cache_file, fp);
        int32_t out[16]{};
        const auto p_seed = reloaded.suffix_cache().propose(
            seeded_tokens.data(), 8u, out, 8u,
            extensa::kit::kTekkenStopTokenId, extensa::kit::kTekkenStopTokenId);
        EXTENSA_ASSERT(p_seed.count >= 4u);
        for (uint32_t i = 0; i < p_seed.count; ++i) {
            EXTENSA_ASSERT(out[i] == seeded_tokens[8u + i]);
        }

        const int32_t q_reply[8] = {1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017};
        const auto p_rep = reloaded.suffix_cache().propose(
            q_reply, 8u, out, 8u,
            extensa::kit::kTekkenStopTokenId, extensa::kit::kTekkenStopTokenId);
        // Must stop before Tekken EOS (id=2), proposing exactly {1018, 1019}.
        EXTENSA_ASSERT(p_rep.count == 2u);
        EXTENSA_ASSERT(out[0] == 1018 && out[1] == 1019);
    }

    // Wrong model fingerprint must reject persisted cache and start cleanly empty.
    {
        Mistral5Engine wrong_fp;
        wrong_fp.suffix_cache().set_enabled_override(1);
        wrong_fp.configure_suffix_cache_persistence(cache_file, fp ^ 0x1ull);
        int32_t out[8]{};
        const auto p_none = wrong_fp.suffix_cache().propose(
            seeded_tokens.data(), 8u, out, 8u,
            extensa::kit::kTekkenStopTokenId, extensa::kit::kTekkenStopTokenId);
        EXTENSA_ASSERT(p_none.count == 0u);
    }

    fs::remove_all(tmp);
}

void verify_topk_sampling_and_tail_certificate() {
    using extensa::models::mistral5::Mistral5Engine;

    constexpr uint32_t kVocab = 512u;
    constexpr uint32_t kTopK = 64u;
    std::mt19937 rng(12345u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Case 1: Sharp distribution where top_k == 0 && min_p > 0 certificate MUST hold.
    {
        std::vector<float> logits(kVocab, -12.0f);
        for (uint32_t i = 0; i < 16u; ++i) logits[i * 7u + 3u] = 4.0f - 0.3f * float(i);
        for (uint32_t i = 0; i < kVocab; ++i) logits[i] += 0.05f * dist(rng);

        std::vector<int32_t> ids;
        std::vector<float> vals;
        extract_top_k(logits, kTopK, ids, vals);

        extensa::SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        const float min_p = 0.005f;

        // Verify certificate holds and matches full-vocab sampler bit-for-bit across 20 seeds.
        for (uint64_t seed = 100; seed < 120; ++seed) {
            int32_t fast_tok = -1;
            const bool ok = Mistral5Engine::sample_topk_candidates(
                ids.data(), vals.data(), kTopK, kVocab, sp, min_p, seed, fast_tok);
            EXTENSA_ASSERT(ok);
            const int32_t ref_tok = ref_sample_full_vocab(logits, sp, min_p, seed);
            EXTENSA_ASSERT(fast_tok == ref_tok);
        }
    }

    // Case 2: Flat-entropy distribution where tail_prob >= min_p -> MUST return false (fallback!).
    {
        std::vector<float> logits(kVocab, 0.0f);
        for (uint32_t i = 0; i < kVocab; ++i) logits[i] = 1.0f - 0.001f * float(i);

        std::vector<int32_t> ids;
        std::vector<float> vals;
        extract_top_k(logits, kTopK, ids, vals);

        extensa::SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        const float min_p = 0.05f;

        int32_t fast_tok = -1;
        const bool ok = Mistral5Engine::sample_topk_candidates(
            ids.data(), vals.data(), kTopK, kVocab, sp, min_p, 42u, fast_tok);
        EXTENSA_ASSERT(!ok);
    }

    // Case 3: Exact boundary exp((logit[63] - logit[0]) / T) == min_p -> strict '<' must fall back.
    {
        std::vector<int32_t> ids(kTopK);
        std::vector<float> vals(kTopK, 0.0f);
        for (uint32_t i = 0; i < kTopK; ++i) ids[i] = int32_t(i);
        extensa::SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        const float min_p = 0.25f;
        vals[0] = 0.0f;
        for (uint32_t i = 1; i < kTopK; ++i) vals[i] = std::log(min_p);  // exact equality at rank 63

        int32_t fast_tok = -1;
        EXTENSA_ASSERT(!Mistral5Engine::sample_topk_candidates(
            ids.data(), vals.data(), kTopK, kVocab, sp, min_p, 7u, fast_tok));

        // Nudging rank 63 slightly below threshold satisfies strict '<' certificate.
        vals[kTopK - 1u] = std::log(min_p) - 1e-4f;
        EXTENSA_ASSERT(Mistral5Engine::sample_topk_candidates(
            ids.data(), vals.data(), kTopK, kVocab, sp, min_p, 7u, fast_tok));
    }

    // Case 4: Bounded top_k=40 (with min_p=0 and min_p=0.005) + tie-breaking exact parity.
    {
        std::vector<float> logits(kVocab);
        for (uint32_t i = 0; i < kVocab; ++i) logits[i] = dist(rng);
        // Inject exact ties among top logits.
        logits[10] = 5.0f;
        logits[20] = 5.0f;
        logits[30] = 4.5f;
        logits[5] = 4.5f;

        std::vector<int32_t> ids;
        std::vector<float> vals;
        extract_top_k(logits, 40u, ids, vals);

        for (float min_p : {0.0f, 0.005f}) {
            extensa::SamplingParams sp{};
            sp.temperature = 0.7f;
            sp.top_p = 0.95f;
            sp.top_k = 40;
            for (uint64_t seed = 200; seed < 220; ++seed) {
                int32_t fast_tok = -1;
                const bool ok = Mistral5Engine::sample_topk_candidates(
                    ids.data(), vals.data(), 40u, kVocab, sp, min_p, seed, fast_tok);
                EXTENSA_ASSERT(ok);
                const int32_t ref_tok = ref_sample_full_vocab(logits, sp, min_p, seed);
                EXTENSA_ASSERT(fast_tok == ref_tok);
            }
        }
    }

    // Case 5: Non-finite candidate must trigger fallback.
    {
        std::vector<int32_t> ids = {0, 1, 2, 3};
        std::vector<float> vals = {1.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f, 0.1f};
        extensa::SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_k = 4;
        int32_t fast_tok = -1;
        EXTENSA_ASSERT(!Mistral5Engine::sample_topk_candidates(
            ids.data(), vals.data(), 4u, kVocab, sp, 0.0f, 1u, fast_tok));
    }
}

void verify_spec_rej_log_m5_semantics() {
    const fs::path tmp =
        fs::temp_directory_path() / ("extensa-m5-speclog-" + std::to_string(extensa::compat::current_pid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const std::string log_path = (tmp / "spec.jsonl").string();

    {
        const ScopedEnvGuard g("EXTENSA_SPEC_LOG_PATH", log_path.c_str());
        extensa::core::SpecRejLog::reset_cache_for_testing();
        EXTENSA_ASSERT(extensa::core::SpecRejLog::enabled());
        extensa::core::SpecRejLog::begin_request();
        // Simulate prompt_len=4, anchor at pos=4 (token 100), MTP round draft_len=3, matched=2 (emits 101,102,103)
        // followed by suffix-cache round at pos=7 (token 103), draft_len=4, matched=4 (emits 104,105,106,107,108).
        extensa::core::SpecRejLog::record_round(4, 100, 2, 3, 0, false);
        extensa::core::SpecRejLog::record_round(7, 103, 4, 4, 1, false);
        const std::vector<int32_t> token_ids = {1, 20, 30, 40, 100, 101, 102, 103, 104, 105, 106, 107, 108};
        extensa::core::SpecRejLog::flush_request("m5-test-1", 4u, 0.7f, token_ids);

        std::ifstream ifs(log_path);
        std::string line;
        EXTENSA_ASSERT(std::getline(ifs, line));
        EXTENSA_ASSERT(line.find("\"req_id\":\"m5-test-1\"") != std::string::npos);
        EXTENSA_ASSERT(line.find("\"rounds\":[[4,2,3,0],[7,4,4,1]]") != std::string::npos);
    }
    extensa::core::SpecRejLog::reset_cache_for_testing();
    fs::remove_all(tmp);
}

}  // namespace

void verify_unfiltered_full_vocab_sampling() {
    using extensa::models::mistral5::Mistral5Engine;

    // 1. Unfiltered (top_p=1.0, top_k=0, min_p=0.0): exact softmax distribution without sorting.
    {
        const std::vector<float> base_logits = {0.0f, 1.0f, 2.0f, -100.0f, std::numeric_limits<float>::quiet_NaN()};
        extensa::SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        std::vector<int32_t> order;
        std::array<int, 5> counts{};
        constexpr int kDraws = 4000;
        for (int i = 0; i < kDraws; ++i) {
            std::vector<float> logits = base_logits;
            int32_t tok = -1;
            std::string err;
            EXTENSA_ASSERT(Mistral5Engine::sample_logits_cpu(logits, order, sp, 0.0f, {}, 1000u + i, tok, err));
            EXTENSA_ASSERT(tok >= 0 && tok < 4);
            counts[size_t(tok)]++;
        }
        const double z = 1.0 + std::exp(1.0) + std::exp(2.0);
        EXTENSA_ASSERT(std::abs(double(counts[0]) / kDraws - 1.0 / z) < 0.03);
        EXTENSA_ASSERT(std::abs(double(counts[1]) / kDraws - std::exp(1.0) / z) < 0.03);
        EXTENSA_ASSERT(std::abs(double(counts[2]) / kDraws - std::exp(2.0) / z) < 0.03);
        EXTENSA_ASSERT(counts[3] == 0 && counts[4] == 0);
    }

    // 2. top_k > 0 with top_p=1.0, min_p=0.0 (nth_element path) restricts strictly to top_k.
    {
        const std::vector<float> base_logits = {0.1f, 5.0f, 0.2f, 4.0f, 0.3f, 3.0f};
        extensa::SamplingParams sp{};
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.top_k = 2;
        std::vector<int32_t> order;
        for (uint64_t seed = 0; seed < 128; ++seed) {
            std::vector<float> logits = base_logits;
            int32_t tok = -1;
            std::string err;
            EXTENSA_ASSERT(Mistral5Engine::sample_logits_cpu(logits, order, sp, 0.0f, {}, seed, tok, err));
            EXTENSA_ASSERT(tok == 1 || tok == 3);
        }
    }

    // 3. Filtered path (top_p < 1 or min_p > 0) remains bit-identical to ref_sample_full_vocab.
    {
        std::mt19937 rng(777);
        std::normal_distribution<float> dist(0.0f, 2.5f);
        std::vector<float> base_logits(256);
        for (float& v : base_logits) v = dist(rng);
        extensa::SamplingParams sp{};
        sp.temperature = 0.7f;
        sp.top_p = 0.95f;
        sp.top_k = 0;
        std::vector<int32_t> order;
        for (float min_p : {0.0f, 0.005f}) {
            for (uint64_t seed = 10; seed < 30; ++seed) {
                std::vector<float> logits = base_logits;
                int32_t tok = -1;
                std::string err;
                EXTENSA_ASSERT(Mistral5Engine::sample_logits_cpu(logits, order, sp, min_p, {}, seed, tok, err));
                EXTENSA_ASSERT(tok == ref_sample_full_vocab(base_logits, sp, min_p, seed));
            }
        }
    }
}

void test_mistral5_suffix_cache() {
    verify_q6_dp4a_default_false();
    verify_m5_suffix_cache_persist_and_seed();
    verify_topk_sampling_and_tail_certificate();
    verify_unfiltered_full_vocab_sampling();
    verify_spec_rej_log_m5_semantics();
    std::printf("[PASS] mistral5_suffix_cache (EXSC0001 persist/seed, top-64 tail cert, unfiltered sample_row, q6_dp4a default, spec_rej_log)\n");
}
