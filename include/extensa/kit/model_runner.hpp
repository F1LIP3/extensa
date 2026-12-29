#pragma once

#include "extensa/core/sampling.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <span>
#include <string>
#include <vector>
#if !defined(_WIN32)
#include <sys/stat.h>
#endif

namespace extensa::kit {

// Compile-time zero-virtual engine concept satisfied by every Extensa model backend (Qwen4Engine, Mistral5Engine, ...).
template <typename E>
concept ModelBackendConcept = requires(E& e,
                                       int32_t tok,
                                       bool compute_logits,
                                       const SamplingParams& sp,
                                       const std::vector<int32_t>& recent,
                                       int32_t& out_tok,
                                       uint32_t remaining,
                                       std::vector<int32_t>& out_toks,
                                       std::vector<float>& out_logits,
                                       std::string& err,
                                       server::JsonGrammarRunner* grammar) {
    { e.max_ctx() } -> std::convertible_to<uint32_t>;
    { e.has_drafter() } -> std::convertible_to<bool>;
    { e.reset(err) } -> std::same_as<bool>;
    { e.forward_token(tok, compute_logits, err) } -> std::same_as<bool>;
    { e.copy_logits_to_host(out_logits, err) } -> std::same_as<bool>;
    { e.sample_next(sp, recent, out_tok, err, grammar) } -> std::same_as<bool>;
    { e.forward_token_and_sample(tok, sp, recent, out_tok, err, grammar) } -> std::same_as<bool>;
    { e.speculative_step(tok, remaining, sp, recent, out_toks, err, grammar) } -> std::same_as<bool>;
};

// Load newline-separated API keys from a file (skips empty lines & # comments, wipes temporary buffers).
inline bool load_api_key_file(const std::string& path,
                              std::vector<std::string>& out_keys,
                              std::string& err) {
    out_keys.clear();
#if !defined(_WIN32)
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && (st.st_mode & 0077) != 0) {
        std::fprintf(stderr,
                     "[extensa] WARNING: api-key file '%s' has permissions %04o (group/other accessible); "
                     "recommend: chmod 600 %s\n",
                     path.c_str(), static_cast<unsigned>(st.st_mode & 0777), path.c_str());
    }
#endif
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open api-key file: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() &&
               (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        std::string key = line.substr(start);
        server::secure_wipe_string(line);
        if (key.empty() || key[0] == '#') {
            server::secure_wipe_string(key);
            continue;
        }
        out_keys.push_back(std::move(key));
    }
    if (out_keys.empty()) {
        err = "api-key file is empty: " + path;
        return false;
    }
    return true;
}

// Parse comma/whitespace-separated integer token IDs from `--prompt-ids-file`.
inline bool load_prompt_ids_file(const std::string& path,
                                 std::vector<int32_t>& out_ids,
                                 std::string& err) {
    out_ids.clear();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        err = "cannot open --prompt-ids-file: " + path;
        return false;
    }
    const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while (pos < txt.size()) {
        while (pos < txt.size() &&
               (txt[pos] == ',' || txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t')) {
            ++pos;
        }
        if (pos >= txt.size()) break;
        size_t end = pos;
        while (end < txt.size() && txt[end] >= '0' && txt[end] <= '9') ++end;
        if (end == pos) {
            err = "malformed token ID in --prompt-ids-file at byte " + std::to_string(pos);
            return false;
        }
        int32_t tid = -1;
        const auto token = std::from_chars(txt.data() + pos, txt.data() + end, tid);
        if (token.ec != std::errc{} || token.ptr != txt.data() + end) {
            err = "invalid/out-of-range token ID in --prompt-ids-file at byte " + std::to_string(pos);
            return false;
        }
        out_ids.push_back(tid);
        pos = end;
    }
    return true;
}

// Result metadata returned by generic dump-logits loop.
struct DumpLogitsResult {
    size_t rows_written{0u};
    size_t row_floats{0u};
    uint64_t prefill_gpu_tokens{0u};
    uint64_t prefill_chunk_tokens{0u};
    uint64_t prefill_pure_gpu{0u};
};

// Generic zero-overhead `dump-logits` driver shared across models.
// `prefill_step_fn(uint32_t count, std::string& err)` executes a cold batched prefill of `ids[0..count)`
// when `prefill_stride > 0`.
template <ModelBackendConcept EngineT, typename PrefillStepFn>
bool run_dump_logits_loop(EngineT& eng,
                          std::span<const int32_t> ids,
                          const std::string& out_path,
                          uint64_t rows_from,
                          uint32_t prefill_stride,
                          bool skip_unwritten_logits,
                          PrefillStepFn&& prefill_step_fn,
                          DumpLogitsResult& out,
                          std::string& err) {
    out = DumpLogitsResult{};
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "cannot open --out " + out_path;
        return false;
    }
    std::vector<float> row;
    const size_t steps = prefill_stride ? (ids.size() - static_cast<size_t>(rows_from)) / prefill_stride : ids.size();
    for (size_t i = 0; i < steps; ++i) {
        if (prefill_stride) {
            const auto count = static_cast<uint32_t>(rows_from + (i + 1u) * prefill_stride);
            constexpr bool kHasPrefillStats = requires(const EngineT& e) {
                e.stats().prefill_gpu_tokens;
                e.stats().chunk_forward_tokens;
            };
            uint64_t gpu0 = 0u, chunk0 = 0u;
            if constexpr (kHasPrefillStats) {
                gpu0 = eng.stats().prefill_gpu_tokens;
                chunk0 = eng.stats().chunk_forward_tokens;
            }
            if (!prefill_step_fn(count, err)) return false;
            if constexpr (kHasPrefillStats) {
                const uint64_t gpu_d = eng.stats().prefill_gpu_tokens - gpu0;
                const uint64_t chunk_d = eng.stats().chunk_forward_tokens - chunk0;
                out.prefill_gpu_tokens += gpu_d;
                out.prefill_chunk_tokens += chunk_d;
                if (gpu_d == count && chunk_d == 0u) ++out.prefill_pure_gpu;
            }
        } else {
            const bool need_logits = !skip_unwritten_logits || (i >= rows_from);
            if (!eng.forward_token(ids[i], need_logits, err)) return false;
            if (i < rows_from) continue;
        }
        if (!eng.copy_logits_to_host(row, err)) return false;
        ofs.write(reinterpret_cast<const char*>(row.data()),
                  static_cast<std::streamsize>(row.size() * sizeof(float)));
        ++out.rows_written;
        out.row_floats = row.size();
    }
    ofs.flush();
    if (!ofs) {
        err = "write error on --out " + out_path;
        return false;
    }
    return true;
}

// Generic zero-overhead token generation loop shared across models (custom emit callback, optional grammar,
// automatic speculative_step vs forward_token_and_sample dispatch).
template <ModelBackendConcept EngineT, typename EmitFn>
bool run_generate_loop(EngineT& eng,
                       uint32_t max_tokens,
                       const SamplingParams& sp,
                       int32_t eos_id,
                       int32_t eot_id,
                       server::JsonGrammarRunner* grammar_runner,
                       EmitFn&& on_token,
                       std::vector<int32_t>& generated,
                       double& out_decode_sec,
                       std::string& err) {
    generated.clear();
    generated.reserve(max_tokens);

    auto emit_tok = [&](int32_t tid) {
        generated.push_back(tid);
        if (grammar_runner != nullptr) (void) grammar_runner->accept_token(tid);
        on_token(tid);
    };

    const auto t0 = std::chrono::steady_clock::now();
    if (max_tokens > 0u) {
        int32_t cur_tok = -1;
        if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner)) {
            out_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return false;
        }
        if (cur_tok != eos_id && cur_tok != eot_id) {
            emit_tok(cur_tok);
            std::vector<int32_t> step_toks;
            step_toks.reserve(8);
            while (generated.size() < max_tokens) {
                if (eng.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!eng.speculative_step(cur_tok, rem, sp, generated, step_toks, err, grammar_runner)) {
                        out_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        return false;
                    }
                    bool hit_eos = false;
                    for (int32_t t : step_toks) {
                        if (t == eos_id || t == eot_id) {
                            hit_eos = true;
                            break;
                        }
                        emit_tok(t);
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (hit_eos) break;
                } else {
                    if (!eng.forward_token_and_sample(cur_tok, sp, generated, cur_tok, err, grammar_runner)) {
                        out_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        return false;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) break;
                    emit_tok(cur_tok);
                }
            }
        }
    }
    out_decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// Convenience overload streaming decoded token pieces directly to stdout.
template <ModelBackendConcept EngineT>
bool run_generate_loop(EngineT& eng,
                       const tokenizer::TiktokenTokenizer& tok,
                       uint32_t max_tokens,
                       const SamplingParams& sp,
                       int32_t eos_id,
                       int32_t eot_id,
                       server::JsonGrammarRunner* grammar_runner,
                       std::vector<int32_t>& generated,
                       double& out_decode_sec,
                       std::string& err) {
    return run_generate_loop(
        eng, max_tokens, sp, eos_id, eot_id, grammar_runner,
        [&](int32_t tid) {
            const std::string piece = tok.decode_token(tid);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
        },
        generated, out_decode_sec, err);
}

// Generic HTTP server launcher with automatic API-key file loading and secure credential wiping on exit.
inline int run_serve_harness(server::ServerHooks& hooks,
                             const tokenizer::TiktokenTokenizer& tok,
                             server::ServerConfig& scfg,
                             const std::string& api_key_file,
                             bool lazy_start,
                             std::string& err) {
    if (!api_key_file.empty() && scfg.api_keys.empty()) {
        if (!load_api_key_file(api_key_file, scfg.api_keys, err)) return 1;
    }
    auto wipe_keys = [&]() {
        server::secure_wipe_string(scfg.api_key);
        for (auto& k : scfg.api_keys) server::secure_wipe_string(k);
        scfg.api_keys.clear();
    };
    if (!lazy_start && hooks.ensure_awake && !hooks.ensure_awake(err)) {
        wipe_keys();
        return 1;
    }
    const int rc = server::run_openai_server(hooks, tok, scfg, err);
    wipe_keys();
    return rc;
}

}  // namespace extensa::kit
