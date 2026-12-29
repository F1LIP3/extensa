// Opt-in speculative rejection-trace logger (EXTENSA_SPEC_LOG_PATH).
// Implementation home: this TU is linked into every binary and keeps the logger
// self-contained (no build-system or runtime_config changes). See
// include/extensa/core/spec_rej_log.hpp for the JSONL schema and tuple semantics.
#include "extensa/core/spec_rej_log.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace extensa::core {

namespace {

// 0 = env not yet read, 1 = disabled (unset/empty), 2 = enabled. Cached so the per-round
// gate is a single acquire load; the env is read at most once per process.
std::atomic<int> g_spec_log_state{0};
std::string g_spec_log_path;
std::mutex g_spec_log_path_mutex;   // guards the one-time env read + path publish
std::mutex g_spec_log_file_mutex;   // serializes JSONL appends across request threads
thread_local std::vector<SpecRejLog::Round> t_spec_log_rounds;

void append_json_string(std::string& out, const std::string& s) {
    out.push_back('"');
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                    out += buf;
                } else {
                    out.push_back(c);
                }
        }
    }
    out.push_back('"');
}

void append_temp(std::string& out, float t) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.6g", static_cast<double>(t));
    out += buf;
    // Keep a decimal point so "temp":0.0 stays a JSON float, never an int.
    if (std::strpbrk(buf, ".eEinN") == nullptr) out += ".0";
}

}  // namespace

bool SpecRejLog::enabled() {
    int s = g_spec_log_state.load(std::memory_order_acquire);
    if (s == 0) {
        std::lock_guard<std::mutex> lk(g_spec_log_path_mutex);
        s = g_spec_log_state.load(std::memory_order_relaxed);
        if (s == 0) {
            const char* v = std::getenv("EXTENSA_SPEC_LOG_PATH");
            if (v != nullptr && v[0] != '\0') {
                g_spec_log_path = v;
                s = 2;
            } else {
                s = 1;
            }
            g_spec_log_state.store(s, std::memory_order_release);
        }
    }
    return s == 2;
}

void SpecRejLog::begin_request() {
    if (!enabled()) return;
    t_spec_log_rounds.clear();
}

void SpecRejLog::record_round(int64_t anchor_pos, int32_t anchor_tok, uint32_t matched,
                              uint32_t draft_len, uint32_t used_suffix, bool ended_on_eos) {
    if (!enabled()) return;
    Round r;
    r.anchor_pos = anchor_pos;
    r.anchor_tok = anchor_tok;
    r.matched = matched;
    r.draft_len = draft_len;
    r.used_suffix = used_suffix;
    r.ended_on_eos = ended_on_eos;
    t_spec_log_rounds.push_back(r);
}

std::string SpecRejLog::serialize_line(const std::string& req_id, uint32_t prompt_len, float temperature,
                                       const std::vector<int32_t>& token_ids, const std::vector<Round>& rounds) {
    std::string out;
    out += "{\"req_id\":";
    append_json_string(out, req_id);
    out += ",\"prompt_len\":";
    out += std::to_string(prompt_len);
    out += ",\"temp\":";
    append_temp(out, temperature);
    out += ",\"token_ids\":[";
    for (size_t i = 0; i < token_ids.size(); ++i) {
        if (i != 0u) out.push_back(',');
        out += std::to_string(token_ids[i]);
    }
    out += "],\"rounds\":[";
    for (size_t i = 0; i < rounds.size(); ++i) {
        if (i != 0u) out.push_back(',');
        const Round& r = rounds[i];
        out.push_back('[');
        out += std::to_string(r.anchor_pos);
        out.push_back(',');
        out += std::to_string(r.matched);
        out.push_back(',');
        out += std::to_string(r.draft_len);
        out.push_back(',');
        out += std::to_string(r.used_suffix);
        out.push_back(']');
    }
    out += "]}";
    return out;
}

void SpecRejLog::flush_request(const std::string& req_id, uint32_t prompt_len, float temperature,
                               const std::vector<int32_t>& token_ids) {
    if (!enabled()) return;
    if (t_spec_log_rounds.empty()) return;
    // Verify the anchor_pos invariant before writing anything: token_ids[anchor_pos] must be the
    // exact anchor token, matched must not exceed draft_len, and every serialized round must satisfy
    // anchor_pos + 1 + matched < token_ids.size() so downstream Draft-OPD never sees a misaligned
    // bonus slot. Trailing terminal/truncated rounds (EOS/EOT or stop-sequence/max-tokens cutoffs
    // where the runner omitted the final token from `generated`) are trimmed cleanly instead of
    // violating the size invariant or dropping valid earlier rounds of the request.
    bool ok = prompt_len <= token_ids.size();
    std::vector<Round> valid_rounds;
    valid_rounds.reserve(t_spec_log_rounds.size());
    const size_t n_rounds = t_spec_log_rounds.size();
    for (size_t i = 0u; i < n_rounds; ++i) {
        const Round& r = t_spec_log_rounds[i];
        if (r.anchor_pos < static_cast<int64_t>(prompt_len) ||
            r.anchor_pos >= static_cast<int64_t>(token_ids.size()) ||
            token_ids[static_cast<size_t>(r.anchor_pos)] != r.anchor_tok || r.matched > r.draft_len) {
            ok = false;
            break;
        }
        const bool has_bonus_in_seq =
            (r.anchor_pos + 1 + static_cast<int64_t>(r.matched) < static_cast<int64_t>(token_ids.size()));
        if (!has_bonus_in_seq) {
            // Only the final round may omit its terminal/truncated bonus token from token_ids.
            if (i + 1u == n_rounds) {
                continue;
            }
            ok = false;
            break;
        }
        valid_rounds.push_back(r);
    }
    if (!ok) {
        std::fprintf(stderr, "[extensa-spec-log] req=%s anchor_pos invariant violated; dropping rejection trace\n",
                     req_id.c_str());
        t_spec_log_rounds.clear();
        return;
    }
    t_spec_log_rounds.clear();
    if (valid_rounds.empty()) return;
    const std::string line = serialize_line(req_id, prompt_len, temperature, token_ids, valid_rounds);
    std::lock_guard<std::mutex> lk(g_spec_log_file_mutex);
    FILE* f = std::fopen(g_spec_log_path.c_str(), "a");
    if (f == nullptr) {
        std::fprintf(stderr, "[extensa-spec-log] cannot open %s: %s\n", g_spec_log_path.c_str(),
                     std::strerror(errno));
        return;
    }
    std::fwrite(line.data(), 1, line.size(), f);
    std::fputc('\n', f);
    std::fclose(f);  // close flushes the line cleanly
}

void SpecRejLog::reset_cache_for_testing() {
    std::lock_guard<std::mutex> lk(g_spec_log_path_mutex);
    g_spec_log_path.clear();
    g_spec_log_state.store(0, std::memory_order_release);
    t_spec_log_rounds.clear();
}

}  // namespace extensa::core
