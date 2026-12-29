#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "extensa/core/json.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

namespace extensa::tokenizer {
namespace {

constexpr const char* kQwen4PatStr =
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

// Tekken's digit rule: groups of three counted from the right end of the run ("1234567" -> 1|234|567).
constexpr std::string_view kDigitGroupPat = "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))";

bool base64_decode(std::string_view in, std::string& out) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        const int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

std::string trim_ws(std::string_view s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return std::string(s.substr(a, b - a));
}

// Strict RFC 3629 UTF-8 prefix scanner (O(N), memory-bandwidth speed on ASCII).
// Returns the byte length of the longest valid UTF-8 prefix of [p, p + n).
// Guarantees PCRE2_NO_UTF_CHECK is 100% UB-free on every slice passed to pcre2_jit_match / pcre2_match.
size_t scan_valid_utf8_prefix(const uint8_t* p, size_t n) {
    size_t i = 0;
    while (i < n) {
        const uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n || (p[i + 1u] & 0xC0u) != 0x80u) break;
            i += 2u;
        } else if (b0 == 0xE0u) {
            if (i + 2u >= n || p[i + 1u] < 0xA0u || p[i + 1u] > 0xBFu || (p[i + 2u] & 0xC0u) != 0x80u) break;
            i += 3u;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2u >= n || (p[i + 1u] & 0xC0u) != 0x80u || (p[i + 2u] & 0xC0u) != 0x80u) break;
            i += 3u;
        } else if (b0 == 0xEDu) {
            // Exclude UTF-16 surrogates U+D800..U+DFFF (second byte > 0x9F)
            if (i + 2u >= n || p[i + 1u] < 0x80u || p[i + 1u] > 0x9Fu || (p[i + 2u] & 0xC0u) != 0x80u) break;
            i += 3u;
        } else if (b0 == 0xF0u) {
            if (i + 3u >= n || p[i + 1u] < 0x90u || p[i + 1u] > 0xBFu ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) break;
            i += 4u;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3u >= n || (p[i + 1u] & 0xC0u) != 0x80u ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) break;
            i += 4u;
        } else if (b0 == 0xF4u) {
            // Cap at U+10FFFF (second byte <= 0x8F)
            if (i + 3u >= n || p[i + 1u] < 0x80u || p[i + 1u] > 0x8Fu ||
                (p[i + 2u] & 0xC0u) != 0x80u || (p[i + 3u] & 0xC0u) != 0x80u) break;
            i += 4u;
        } else {
            break;
        }
    }
    return i;
}

inline size_t valid_utf8_char_len(uint8_t lead, size_t remaining) {
    size_t len = 1u;
    if (lead < 0x80u) len = 1u;
    else if (lead < 0xE0u) len = 2u;
    else if (lead < 0xF0u) len = 3u;
    else len = 4u;
    return std::min(len, remaining);
}

std::string sanitize_tool_ident(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if (c < 0x20u || c == '<' || c == '>' || c == '\r' || c == '\n') {
            continue;
        }
        out.push_back(static_cast<char>(c));
    }
    return out;
}

bool parse_nonneg_token_id(std::string_view sv, int32_t& out) {
    // Trim leading/trailing ASCII whitespace / CR
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    if (a >= b) return false;
    int32_t val = -1;
    const auto res = std::from_chars(sv.data() + a, sv.data() + b, val);
    if (res.ec != std::errc{} || res.ptr != sv.data() + b || val < 0 || val > 10'000'000) {
        return false;
    }
    out = val;
    return true;
}

// Pull scanner over a JSON file in fixed-size chunks. tekken.json is ~33.5 MB with 261k vocab objects,
// which json::parse_file would expand into over a million map nodes.
class JsonFileScanner {
public:
    explicit JsonFileScanner(const std::string& path) : in_(path, std::ios::binary), buf_(1u << 18) {}

    bool is_open() const { return static_cast<bool>(in_) || pos_ < len_; }

    // Next byte without consuming it, or -1 at end of file.
    int peek() {
        if (pos_ == len_ && !refill()) return -1;
        return static_cast<unsigned char>(buf_[pos_]);
    }

    // Skips whitespace, then consumes `c` if it is next.
    bool accept(char c) {
        skip_ws();
        if (peek() != static_cast<unsigned char>(c)) return false;
        ++pos_;
        return true;
    }

    bool at_end() {
        skip_ws();
        return peek() < 0;
    }

    // Reads the body of a string literal, escapes left as written.
    bool raw_string(std::string* out) {
        if (out) out->clear();
        if (!accept('"')) return false;
        while (peek() >= 0) {
            const size_t start = pos_;
            while (pos_ < len_ && buf_[pos_] != '"' && buf_[pos_] != '\\') ++pos_;
            if (out) out->append(buf_.data() + start, pos_ - start);
            if (pos_ == len_) continue;
            if (buf_[pos_++] == '"') return true;
            const int esc = peek();
            if (esc < 0) return false;
            if (out) {
                out->push_back('\\');
                out->push_back(static_cast<char>(esc));
            }
            ++pos_;
        }
        return false;
    }

    bool nonneg_int(int64_t& out) {
        skip_ws();
        int digits = 0;
        out = 0;
        for (int c = peek(); c >= '0' && c <= '9'; c = peek()) {
            if (++digits > 9) return false;
            out = out * 10 + (c - '0');
            ++pos_;
        }
        return digits > 0;
    }

    // Consumes one value of any type. With `out`, also copies its text (at most kMaxCapture bytes).
    bool value(std::string* out) {
        static constexpr size_t kMaxCapture = 8u << 20;
        if (out) out->clear();
        std::string str;
        int depth = 0;
        skip_ws();
        while (true) {
            const int c = peek();
            if (c < 0) return false;
            if (c == '"') {
                if (!raw_string(out ? &str : nullptr)) return false;
                if (out) out->append(1, '"').append(str).append(1, '"');
                if (depth == 0) return true;
            } else {
                if (depth == 0 && (c == ',' || c == '}' || c == ']')) return false;
                ++pos_;
                if (out) out->push_back(static_cast<char>(c));
                if (c == '{' || c == '[') {
                    ++depth;
                } else if (c == '}' || c == ']') {
                    if (--depth == 0) return true;
                } else if (depth == 0) {
                    // Bare literal or number: runs to the next delimiter.
                    const int n = peek();
                    if (n < 0 || n == ',' || n == '}' || n == ']' || n <= ' ') return true;
                }
            }
            if (out && out->size() > kMaxCapture) return false;
        }
    }

private:
    bool refill() {
        in_.read(buf_.data(), static_cast<std::streamsize>(buf_.size()));
        len_ = static_cast<size_t>(in_.gcount());
        pos_ = 0;
        return len_ > 0;
    }

    void skip_ws() {
        for (int c = peek(); c == ' ' || c == '\n' || c == '\r' || c == '\t'; c = peek()) ++pos_;
    }

    std::ifstream in_;
    std::vector<char> buf_;
    size_t pos_{0};
    size_t len_{0};
};

// Reads one {"rank": r, "token_bytes": "<base64>", "token_str": ...} vocab object.
bool scan_vocab_entry(JsonFileScanner& js, std::string& key, std::string& b64, int64_t& rank) {
    rank = -1;
    b64.clear();
    if (!js.accept('{')) return false;
    do {
        if (!js.raw_string(&key) || !js.accept(':')) return false;
        if (key == "rank") {
            if (!js.nonneg_int(rank)) return false;
        } else if (key == "token_bytes") {
            if (!js.raw_string(&b64)) return false;
            // JSON may escape '/' as "\/"; base64 has no other use for a backslash.
            if (b64.find('\\') != std::string::npos) std::erase(b64, '\\');
        } else if (!js.value(nullptr)) {
            return false;
        }
    } while (js.accept(','));
    return js.accept('}') && rank >= 0 && !b64.empty();
}

struct TekkenControl {
    int32_t id;
    std::string_view text;
};

// Control tokens the chat encoder and tool parser rely on; load() rejects a file that moves any of them.
constexpr int32_t kTekUnk = 0, kTekBos = 1, kTekEos = 2, kTekInstOpen = 3, kTekInstClose = 4, kTekToolsOpen = 5,
                  kTekToolsClose = 6, kTekResultsOpen = 7, kTekResultsClose = 8, kTekToolCalls = 9, kTekImg = 10,
                  kTekSystemOpen = 17, kTekSystemClose = 18, kTekArgs = 32, kTekCallId = 33, kTekThinkOpen = 34,
                  kTekThinkClose = 35, kTekSettingsOpen = 36, kTekSettingsClose = 37;
constexpr TekkenControl kTekkenControls[] = {
    {kTekUnk, "<unk>"},
    {kTekBos, "<s>"},
    {kTekEos, "</s>"},
    {kTekInstOpen, "[INST]"},
    {kTekInstClose, "[/INST]"},
    {kTekToolsOpen, "[AVAILABLE_TOOLS]"},
    {kTekToolsClose, "[/AVAILABLE_TOOLS]"},
    {kTekResultsOpen, "[TOOL_RESULTS]"},
    {kTekResultsClose, "[/TOOL_RESULTS]"},
    {kTekToolCalls, "[TOOL_CALLS]"},
    {kTekImg, "[IMG]"},
    {kTekSystemOpen, "[SYSTEM_PROMPT]"},
    {kTekSystemClose, "[/SYSTEM_PROMPT]"},
    {kTekArgs, "[ARGS]"},
    {kTekCallId, "[CALL_ID]"},
    {kTekThinkOpen, "[THINK]"},
    {kTekThinkClose, "[/THINK]"},
    {kTekSettingsOpen, "[MODEL_SETTINGS]"},
    {kTekSettingsClose, "[/MODEL_SETTINGS]"},
};

std::string tekken_tool_arguments(const ToolCall& tc) {
    if (!tc.raw_arguments.empty()) return tc.raw_arguments;
    std::string out = "{";
    for (const auto& [k, v] : tc.args) {
        if (out.size() > 1) out += ", ";
        out += json_quote(k) + ": ";
        out += json::parse(v).ok ? v : json_quote(v);
    }
    out.push_back('}');
    return out;
}

}  // namespace

std::string json_quote(std::string_view s) {
    std::string out = "\"";
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(ch);
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string normalize_reasoning_effort(std::string_view raw) {
    std::string k = trim_ws(raw);
    for (char& c : k) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (k == "off" || k == "none" || k == "disabled") return "off";
    if (k == "minimal" || k == "low" || k == "medium" || k == "high") return k;
    if (k == "xhigh" || k == "max") return "xhigh";
    // Numeric: digits with at most one '.', no sign/exponent/hex, so "inf", "1e0" and "-0" are unknown.
    if (k.empty() || k.size() > 16 || k.find_first_not_of("0123456789.") != std::string::npos ||
        std::count(k.begin(), k.end(), '.') > 1 || k == ".") {
        return {};
    }
    double v = 0.0;
    const auto res = std::from_chars(k.data(), k.data() + k.size(), v);
    if (res.ec != std::errc{} || res.ptr != k.data() + k.size() || !std::isfinite(v) || v < 0.0 || v > 1.0) {
        return {};
    }
    if (v == 0.0) return "off";
    // Always emit fixed decimal form (never scientific notation like "1e-05"),
    // so re-normalizing the canonical string stays accepted and lossless.
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.12f", v);
    std::string out(buf);
    if (out.find('.') != std::string::npos) {
        while (!out.empty() && out.back() == '0') out.pop_back();
        if (!out.empty() && out.back() == '.') out.pop_back();
    }
    return out == "0" ? "off" : out;
}

std::string qwen4_template_effort(std::string_view effort) {
    const std::string k = normalize_reasoning_effort(effort);
    if (k.empty()) return "high";
    if (k == "off" || k == "low" || k == "high" || k == "xhigh") return k;
    if (k == "minimal") return "low";
    if (k == "medium") return "high";
    const double v = std::strtod(k.c_str(), nullptr);  // canonical numeric in (0, 1]
    return v < 0.5 ? "low" : (v < 0.95 ? "high" : "xhigh");
}

std::string mistral5_template_effort(std::string_view effort) {
    const std::string k = normalize_reasoning_effort(effort);
    if (k.empty() || k == "medium" || k == "high") return "high";
    if (k == "off" || k == "minimal" || k == "low") return "low";
    if (k == "xhigh") return "max";
    const double v = std::strtod(k.c_str(), nullptr);  // canonical numeric in (0, 1]
    return v < 0.5 ? "low" : (v < 0.95 ? "high" : "max");
}

TiktokenTokenizer::~TiktokenTokenizer() {
    free_patterns();
}

void TiktokenTokenizer::free_patterns() {
    pcre2_code_free(static_cast<pcre2_code*>(pcre2_code_));
    pcre2_code_free(static_cast<pcre2_code*>(digit_run_code_));
    pcre2_code_ = nullptr;
    digit_run_code_ = nullptr;
    pcre2_jit_ok_ = false;
}

bool TiktokenTokenizer::load(const std::string& model_dir, std::string& err) {
    free_patterns();
    id_to_bytes_.clear();
    bytes_to_id_.clear();
    special_to_id_.clear();
    specials_sorted_.clear();
    kind_ = TokenizerKind::Qwen4Tiktoken;
    chat_format_ = {};
    bos_token_id_ = -1;

    const std::string tekken_path = model_dir + "/tekken.json";
    if (std::filesystem::exists(tekken_path)) {
        std::string pattern;
        return load_tekken(tekken_path, pattern, err) && compile_pattern(pattern.c_str(), err);
    }
    return load_qwen4(model_dir, err) && compile_pattern(kQwen4PatStr, err);
}

bool TiktokenTokenizer::load_tekken(const std::string& path, std::string& pattern, std::string& err) {
    const auto fail = [&](const std::string& why) {
        err = "invalid " + path + ": " + why;
        return false;
    };
    JsonFileScanner js(path);
    if (!js.is_open()) {
        err = "failed to open " + path;
        return false;
    }

    constexpr size_t kMaxVocab = 4'000'000;
    size_t num_special = 0;
    size_t num_base = 0;  // default_vocab_size - default_num_special_tokens; 0 until "config" is read
    bool have_vocab = false;
    std::vector<std::string> base;  // rank -> token bytes
    std::string key, text, b64, bytes;
    std::string specials_text;

    if (!js.accept('{')) return fail("expected a JSON object");
    do {
        if (!js.raw_string(&key) || !js.accept(':')) return fail("malformed JSON");
        if (key == "config") {
            if (!js.value(&text)) return fail("malformed config");
            const auto cfg = json::parse(text);
            const auto* pat = cfg.value.get("pattern");
            const auto* ver = cfg.value.get("version");
            const auto* vocab_size = cfg.value.get("default_vocab_size");
            const auto* specials = cfg.value.get("default_num_special_tokens");
            if (!cfg.ok || !pat || !pat->is_string() || !ver || !ver->is_string() || !vocab_size ||
                !vocab_size->is_int() || !specials || !specials->is_int()) {
                return fail("config needs pattern, version, default_vocab_size and default_num_special_tokens");
            }
            // Other versions frame tools, tool results and settings differently.
            if (ver->as_string() != "v15" && ver->as_string() != "n4-v6") {
                return fail("unsupported tokenizer version " + ver->as_string() + " (expected v15)");
            }
            const int64_t total = vocab_size->as_i64();
            const int64_t reserved = specials->as_i64();
            if (reserved <= kTekSettingsClose || total <= reserved || total > static_cast<int64_t>(kMaxVocab)) {
                return fail("vocabulary sizes out of range");
            }
            pattern = pat->as_string();
            num_special = static_cast<size_t>(reserved);
            num_base = static_cast<size_t>(total - reserved);
        } else if (key == "special_tokens") {
            if (!js.value(&specials_text)) return fail("malformed special_tokens");
        } else if (key == "vocab") {
            have_vocab = true;
            base.reserve(num_base);
            if (!js.accept('[')) return fail("vocab is not an array");
            if (!js.accept(']')) {
                do {
                    if (num_base != 0 && base.size() >= num_base) {
                        if (!js.value(nullptr)) return fail("malformed vocab");
                        continue;
                    }
                    int64_t rank = -1;
                    if (!scan_vocab_entry(js, key, b64, rank) || !base64_decode(b64, bytes)) {
                        return fail("malformed vocab entry " + std::to_string(base.size()));
                    }
                    if (rank != static_cast<int64_t>(base.size()) || base.size() >= kMaxVocab) {
                        return fail("vocab ranks are not consecutive at entry " + std::to_string(base.size()));
                    }
                    // BPE falls back to single bytes, so all 256 must exist.
                    if (rank < 256 && (bytes.size() != 1 || static_cast<uint8_t>(bytes[0]) != rank)) {
                        return fail("the first 256 vocab entries must be the single bytes");
                    }
                    base.push_back(bytes);
                } while (js.accept(','));
                if (!js.accept(']')) return fail("malformed vocab");
            }
        } else if (!js.value(nullptr)) {
            return fail("malformed value for " + key);
        }
    } while (js.accept(','));
    if (!js.accept('}') || !js.at_end()) return fail("malformed JSON");
    if (num_base == 0) return fail("missing config");
    if (!have_vocab || base.size() < num_base || num_base < 256) return fail("vocab is too short");

    // Special tokens take IDs [0, num_special); vocab rank r takes ID r + num_special. The constant offset
    // keeps IDs ordered by rank, so they still serve as BPE merge priorities.
    id_to_bytes_.resize(num_special + num_base);
    const auto specials = json::parse(specials_text);
    if (!specials.ok || !specials.value.is_array()) return fail("missing or malformed special_tokens");
    for (const auto& tok : specials.value.as_array()) {
        const auto* rank = tok.get("rank");
        const auto* str = tok.get("token_str");
        if (!rank || !rank->is_int() || !str || !str->is_string() || str->as_string().empty() ||
            rank->as_i64() < 0 || rank->as_i64() >= static_cast<int64_t>(num_special)) {
            return fail("malformed special token");
        }
        id_to_bytes_[static_cast<size_t>(rank->as_i64())] = str->as_string();
    }
    for (size_t id = 0; id < num_special; ++id) {
        std::string& name = id_to_bytes_[id];
        if (name.empty()) name = "<SPECIAL_" + std::to_string(id) + ">";  // same filler as mistral-common
        if (!special_to_id_.emplace(name, static_cast<int32_t>(id)).second) {
            return fail("duplicate special token " + name);
        }
        specials_sorted_.emplace_back(name, static_cast<int32_t>(id));
    }
    for (const auto& c : kTekkenControls) {
        if (special_id(c.text) != c.id) {
            return fail("expected special token " + std::string(c.text) + " at ID " + std::to_string(c.id));
        }
    }
    std::stable_sort(specials_sorted_.begin(), specials_sorted_.end(),
                     [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    bytes_to_id_.reserve(num_base);
    for (size_t r = 0; r < num_base; ++r) {
        const size_t id = r + num_special;
        if (!bytes_to_id_.emplace(base[r], static_cast<int32_t>(id)).second) {
            return fail("duplicate vocab entry " + std::to_string(r));
        }
        id_to_bytes_[id] = std::move(base[r]);
    }

    kind_ = TokenizerKind::MistralTekken;
    bos_token_id_ = kTekBos;
    eos_token_id_ = kTekEos;
    eot_token_id_ = kTekEos;
    chat_format_.tool_syntax = ToolSyntax::MistralTekken;
    chat_format_.turn_end_id = kTekEos;
    chat_format_.think_open_id = kTekThinkOpen;
    chat_format_.think_close_id = kTekThinkClose;
    chat_format_.tool_open_id = kTekToolCalls;
    chat_format_.tool_args_id = kTekArgs;
    chat_format_.tool_call_id_id = kTekCallId;
    chat_format_.image_id = kTekImg;
    chat_format_.num_leading_specials = static_cast<int32_t>(num_special);
    chat_format_.supports_idle_think_compact = false;
    return true;
}

bool TiktokenTokenizer::load_qwen4(const std::string& model_dir, std::string& err) {
    // 1. Load the Qwen4 tiktoken.model vocabulary.
    const std::string tiktoken_path = model_dir + "/tiktoken.model";
    if (!std::filesystem::exists(tiktoken_path)) {
        err = "no tiktoken model found in " + model_dir + " (expected tekken.json or tiktoken.model)";
        return false;
    }
    eos_token_id_ = 248046;
    eot_token_id_ = 248044;

    std::ifstream tf(tiktoken_path);
    if (!tf) {
        err = "failed to open " + tiktoken_path;
        return false;
    }

    const uint32_t initial_vocab = 248320u;
    id_to_bytes_.resize(initial_vocab);
    bytes_to_id_.reserve(262144);
    uint32_t max_base_id = 0;

    std::string line;
    while (std::getline(tf, line)) {
        if (line.empty()) continue;
        const size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string raw;
        if (!base64_decode(std::string_view(line.data(), sp), raw)) {
            err = "invalid base64 in " + tiktoken_path;
            return false;
        }
        int32_t rank = -1;
        if (!parse_nonneg_token_id(std::string_view(line).substr(sp + 1), rank)) continue;
        if (static_cast<size_t>(rank) >= id_to_bytes_.size()) {
            id_to_bytes_.resize(static_cast<size_t>(rank) + 1);
        }
        id_to_bytes_[rank] = raw;
        bytes_to_id_.emplace(std::move(raw), rank);
        if (static_cast<uint32_t>(rank) > max_base_id) max_base_id = static_cast<uint32_t>(rank);
    }

    // 2. Load special tokens from tokenizer_config.json
    const auto cfg = json::parse_file(model_dir + "/tokenizer_config.json");
    if (!cfg.ok || !cfg.value.is_object()) {
        err = "failed to parse tokenizer_config.json: " + cfg.error;
        return false;
    }
    if (const auto* atd = cfg.value.get("added_tokens_decoder"); atd && atd->is_object()) {
        for (const auto& [id_str, obj] : atd->as_object()) {
            int32_t id = -1;
            if (!parse_nonneg_token_id(id_str, id)) continue;
            const auto* cv = obj.get("content");
            if (!cv || !cv->is_string()) continue;
            const std::string& content = cv->as_string();
            if (static_cast<size_t>(id) >= id_to_bytes_.size()) {
                id_to_bytes_.resize(static_cast<size_t>(id) + 1);
            }
            id_to_bytes_[id] = content;
            special_to_id_.emplace(content, id);
            specials_sorted_.emplace_back(content, id);
        }
    }
    // Fill reserved slots for Qwen4
    for (uint32_t id = max_base_id + 1; id < id_to_bytes_.size(); ++id) {
        if (id_to_bytes_[id].empty()) {
            const std::string name = "<|reserved_token_" + std::to_string(id) + "|>";
            id_to_bytes_[id] = name;
            special_to_id_.emplace(name, static_cast<int32_t>(id));
            specials_sorted_.emplace_back(name, static_cast<int32_t>(id));
        }
    }
    if (const int32_t eos = special_id("<|im_end|>"); eos >= 0) eos_token_id_ = eos;
    if (const int32_t eot = special_id("<|endoftext|>"); eot >= 0) eot_token_id_ = eot;
    std::sort(specials_sorted_.begin(), specials_sorted_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    chat_format_.turn_end_id = special_id("<|im_end|>");
    chat_format_.think_open_id = special_id("<think>");
    chat_format_.think_close_id = special_id("</think>");
    chat_format_.tool_open_id = special_id("<tool_call>");
    chat_format_.tool_close_id = special_id("</tool_call>");
    chat_format_.image_id = special_id("<|image_pad|>");
    return true;
}

bool TiktokenTokenizer::compile_pattern(const char* pat, std::string& err) {
    int errcode = 0;
    PCRE2_SIZE erroff = 0;
    pcre2_code* re = pcre2_compile(
        reinterpret_cast<PCRE2_SPTR>(pat), PCRE2_ZERO_TERMINATED,
        PCRE2_UTF | PCRE2_UCP, &errcode, &erroff, nullptr);
    if (!re) {
        PCRE2_UCHAR buf[256];
        pcre2_get_error_message(errcode, buf, sizeof(buf));
        err = std::string("PCRE2 compile failed: ") + reinterpret_cast<char*>(buf);
        return false;
    }
    pcre2_jit_ok_ = (pcre2_jit_compile(re, PCRE2_JIT_COMPLETE) == 0);
    pcre2_code_ = re;
    if (std::string_view(pat).find(kDigitGroupPat) != std::string_view::npos) {
        digit_run_code_ = pcre2_compile(reinterpret_cast<PCRE2_SPTR>("\\p{N}+"), PCRE2_ZERO_TERMINATED,
                                        PCRE2_UTF | PCRE2_UCP | PCRE2_ANCHORED, &errcode, &erroff, nullptr);
    }
    return true;
}

int32_t TiktokenTokenizer::special_id(std::string_view tok) const {
    auto it = special_to_id_.find(tok);
    return it == special_to_id_.end() ? -1 : it->second;
}

void TiktokenTokenizer::bpe_encode_piece_chunk(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (auto it = bytes_to_id_.find(piece); it != bytes_to_id_.end()) {
        out.push_back(it->second);
        return;
    }

    const int n = static_cast<int>(piece.size());
    if (n == 1) {
        if (auto bit = bytes_to_id_.find(piece); bit != bytes_to_id_.end()) {
            out.push_back(bit->second);
        }
        return;
    }

    // O(N log N) BPE merge using doubly-linked list + versioned min-heap.
    // Ties on equal rank are broken by leftmost start position, preserving exact bit-identical order.
    struct Node {
        uint32_t start;
        uint32_t end;
        int32_t prev;
        int32_t next;
        uint32_t ver;
        uint8_t alive;
    };
    std::vector<Node> nodes(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        nodes[static_cast<size_t>(i)] = Node{
            static_cast<uint32_t>(i),
            static_cast<uint32_t>(i + 1),
            i - 1,
            (i + 1 < n) ? (i + 1) : -1,
            0u,
            1u,
        };
    }

    auto lookup_pair = [&](int a, int b) -> int32_t {
        const auto sub = piece.substr(nodes[static_cast<size_t>(a)].start,
                                      nodes[static_cast<size_t>(b)].end - nodes[static_cast<size_t>(a)].start);
        auto it = bytes_to_id_.find(sub);
        return (it == bytes_to_id_.end()) ? std::numeric_limits<int32_t>::max() : it->second;
    };

    struct MergeCand {
        int32_t rank;
        uint32_t start_pos;
        int32_t left;
        int32_t right;
        uint32_t left_ver;
        uint32_t right_ver;
        bool operator>(const MergeCand& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return start_pos > o.start_pos;
        }
    };

    std::vector<MergeCand> heap_storage;
    heap_storage.reserve(static_cast<size_t>(n) * 2u);
    for (int i = 0; i + 1 < n; ++i) {
        const int32_t r = lookup_pair(i, i + 1);
        if (r != std::numeric_limits<int32_t>::max()) {
            heap_storage.push_back(MergeCand{r, static_cast<uint32_t>(i), i, i + 1, 0u, 0u});
        }
    }

    if (!heap_storage.empty()) {
        std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq(
            std::greater<MergeCand>{}, std::move(heap_storage));

        while (!pq.empty()) {
            const MergeCand c = pq.top();
            pq.pop();
            Node& nl = nodes[static_cast<size_t>(c.left)];
            Node& nr = nodes[static_cast<size_t>(c.right)];
            if (!nl.alive || !nr.alive || nl.next != c.right ||
                nl.ver != c.left_ver || nr.ver != c.right_ver) {
                continue;
            }
            nl.end = nr.end;
            ++nl.ver;
            nr.alive = 0u;
            ++nr.ver;
            const int32_t after = nr.next;
            nl.next = after;
            if (after != -1) {
                nodes[static_cast<size_t>(after)].prev = c.left;
            }
            if (nl.prev != -1) {
                const int32_t r_prev = lookup_pair(nl.prev, c.left);
                if (r_prev != std::numeric_limits<int32_t>::max()) {
                    pq.push(MergeCand{r_prev, nodes[static_cast<size_t>(nl.prev)].start, nl.prev, c.left,
                                      nodes[static_cast<size_t>(nl.prev)].ver, nl.ver});
                }
            }
            if (after != -1) {
                const int32_t r_next = lookup_pair(c.left, after);
                if (r_next != std::numeric_limits<int32_t>::max()) {
                    pq.push(MergeCand{r_next, nl.start, c.left, after, nl.ver,
                                      nodes[static_cast<size_t>(after)].ver});
                }
            }
        }
    }

    for (int32_t i = 0; i != -1; i = nodes[static_cast<size_t>(i)].next) {
        const auto& nd = nodes[static_cast<size_t>(i)];
        const std::string_view tok = piece.substr(nd.start, nd.end - nd.start);
        auto it = bytes_to_id_.find(tok);
        if (it != bytes_to_id_.end()) {
            out.push_back(it->second);
        } else {
            for (size_t k = 0; k < tok.size(); ++k) {
                auto bit = bytes_to_id_.find(tok.substr(k, 1u));
                if (bit != bytes_to_id_.end()) out.push_back(bit->second);
            }
        }
    }
}

void TiktokenTokenizer::bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    constexpr size_t kMaxBpePieceBytes = 4096u;
    if (piece.size() <= kMaxBpePieceBytes) {
        bpe_encode_piece_chunk(piece, out);
        return;
    }
    size_t pos = 0;
    while (pos < piece.size()) {
        size_t end = std::min(piece.size(), pos + kMaxBpePieceBytes);
        if (end < piece.size()) {
            // Back up to a UTF-8 codepoint start (at most 3 continuation bytes).
            size_t back = 0;
            while (back < 3u && end > pos && (static_cast<uint8_t>(piece[end]) & 0xC0u) == 0x80u) {
                --end;
                ++back;
            }
            if (end == pos) end = std::min(piece.size(), pos + kMaxBpePieceBytes);
        }
        bpe_encode_piece_chunk(piece.substr(pos, end - pos), out);
        pos = end;
    }
}

// Encodes the whole digit run at `pos` by kDigitGroupPat's rule and returns its end, or `pos` if there is none.
// The regex rescans to the end of the run for every group: quadratic, and past PCRE2's limits on long runs.
size_t TiktokenTokenizer::encode_digit_run(std::string_view text, size_t pos, std::vector<int32_t>& out) const {
    auto* re = static_cast<pcre2_code*>(digit_run_code_);
    if (re == nullptr) return pos;
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);
    if (md == nullptr) return pos;
    const int rc = pcre2_match(re, reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), pos, PCRE2_NO_UTF_CHECK, md,
                               nullptr);
    const size_t end = rc > 0 ? pcre2_get_ovector_pointer(md)[1] : pos;
    pcre2_match_data_free(md);

    const auto is_lead = [&](size_t i) { return (static_cast<uint8_t>(text[i]) & 0xC0u) != 0x80u; };
    size_t remaining = 0;
    for (size_t i = pos; i < end; ++i) remaining += is_lead(i);
    size_t start = pos;
    for (size_t i = pos; i < end; ++i) {
        if (!is_lead(i)) continue;
        if (i > start && remaining % 3 == 0) {
            bpe_encode_piece(text.substr(start, i - start), out);
            start = i;
        }
        --remaining;
    }
    if (end > start) bpe_encode_piece(text.substr(start, end - start), out);
    return end;
}

void TiktokenTokenizer::encode_ordinary(std::string_view text, std::vector<int32_t>& out) const {
    if (text.empty()) return;
    auto* re = static_cast<pcre2_code*>(pcre2_code_);
    pcre2_match_data* md = pcre2_match_data_create_from_pattern(re, nullptr);
    pcre2_match_context* mctx = pcre2_match_context_create(nullptr);
    if (mctx != nullptr) {
        pcre2_set_match_limit(mctx, 100000u);
        pcre2_set_depth_limit(mctx, 1000u);
    }
    out.reserve(out.size() + text.size() / 4u + 16u);

    // Phase 13A: Validate UTF-8 ONCE per valid span in linear O(N) time and pass PCRE2_NO_UTF_CHECK
    // (+ pcre2_jit_match fast path), eliminating PCRE2's O(N^2) full-subject UTF-8 re-validation on
    // every token match (drops 1M-token prompt encoding from ~12 minutes to < 1 second!).
    const auto* raw = reinterpret_cast<const uint8_t*>(text.data());
    size_t pos = 0;
    const size_t total = text.size();
    while (pos < total) {
        const size_t valid_len = scan_valid_utf8_prefix(raw + pos, total - pos);
        if (valid_len > 0u) {
            const std::string_view slice = text.substr(pos, valid_len);
            const auto* sptr = reinterpret_cast<PCRE2_SPTR>(slice.data());
            const PCRE2_SIZE slen = slice.size();
            PCRE2_SIZE offset = 0;
            const auto long_digit_run_at = [&](size_t i) {
                constexpr size_t kLongRun = 32;
                if (slen - i < kLongRun) return false;
                return std::all_of(slice.begin() + static_cast<std::ptrdiff_t>(i),
                                   slice.begin() + static_cast<std::ptrdiff_t>(i + kLongRun),
                                   [](char c) { return c >= '0' && c <= '9'; });
            };
            while (offset < slen) {
                if (digit_run_code_ != nullptr && long_digit_run_at(offset)) {
                    offset = encode_digit_run(slice, offset, out);
                    continue;
                }
                int rc = pcre2_jit_ok_
                             ? pcre2_jit_match(re, sptr, slen, offset, PCRE2_NO_UTF_CHECK, md, mctx)
                             : pcre2_match(re, sptr, slen, offset, PCRE2_NO_UTF_CHECK, md, mctx);
                if (rc == PCRE2_ERROR_JIT_STACKLIMIT || rc == PCRE2_ERROR_MATCHLIMIT) {
                    // Non-ASCII digit runs only reach the direct path here.
                    if (const size_t end = encode_digit_run(slice, offset, out); end > offset) {
                        offset = end;
                        continue;
                    }
                }
                if (rc == PCRE2_ERROR_JIT_STACKLIMIT) {
                    rc = pcre2_match(re, sptr, slen, offset, PCRE2_NO_UTF_CHECK, md, mctx);
                }
                if (rc == PCRE2_ERROR_MATCHLIMIT || rc == PCRE2_ERROR_DEPTHLIMIT) {
                    // ReDoS protection fallback: consume a bounded chunk on UTF-8 boundary directly via BPE.
                    size_t end = std::min<size_t>(slen, offset + 256u);
                    if (end < slen) {
                        size_t back = 0;
                        while (back < 3u && end > offset &&
                               (static_cast<uint8_t>(slice[end]) & 0xC0u) == 0x80u) {
                            --end;
                            ++back;
                        }
                        if (end == offset) {
                            end = offset + valid_utf8_char_len(static_cast<uint8_t>(slice[offset]), slen - offset);
                        }
                    }
                    bpe_encode_piece(slice.substr(offset, end - offset), out);
                    offset = end;
                    continue;
                }
                if (rc <= 0) {
                    const size_t step = valid_utf8_char_len(static_cast<uint8_t>(slice[offset]), slen - offset);
                    bpe_encode_piece(slice.substr(offset, step), out);
                    offset += step;
                    continue;
                }
                const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
                const PCRE2_SIZE s = ov[0];
                const PCRE2_SIZE e = ov[1];
                if (s > offset) {
                    bpe_encode_piece(slice.substr(offset, s - offset), out);
                }
                if (e > s) {
                    bpe_encode_piece(slice.substr(s, e - s), out);
                    offset = e;
                } else {
                    const size_t step = valid_utf8_char_len(static_cast<uint8_t>(slice[offset]), slen - offset);
                    bpe_encode_piece(slice.substr(offset, step), out);
                    offset += step;
                }
            }
            pos += valid_len;
        }
        if (pos < total) {
            // Invalid UTF-8 byte: encode directly as raw byte without passing invalid UTF-8 to PCRE2_NO_UTF_CHECK.
            bpe_encode_piece(text.substr(pos, 1u), out);
            ++pos;
        }
    }
    if (mctx != nullptr) pcre2_match_context_free(mctx);
    pcre2_match_data_free(md);
}

std::vector<int32_t> TiktokenTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!allow_special) {
        encode_ordinary(text, out);
        return out;
    }
    size_t pos = 0;
    while (pos < text.size()) {
        size_t best_pos = std::string_view::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto& [sp_str, sp_id] : specials_sorted_) {
            const size_t f = text.find(sp_str, pos);
            if (f != std::string_view::npos) {
                if (f < best_pos || (f == best_pos && sp_str.size() > best_len)) {
                    best_pos = f;
                    best_len = sp_str.size();
                    best_id = sp_id;
                }
            }
        }
        if (best_pos == std::string_view::npos) {
            encode_ordinary(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) {
            encode_ordinary(text.substr(pos, best_pos - pos), out);
        }
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
    return out;
}

std::vector<int32_t> TiktokenTokenizer::encode_chat(const std::vector<ChatMessage>& messages,
                                                    const ChatOptions& opts,
                                                    std::vector<uint32_t>* out_turn_boundaries,
                                                    std::vector<uint32_t>* out_priority_boundaries) const {
    if (out_turn_boundaries) out_turn_boundaries->clear();
    if (out_priority_boundaries) out_priority_boundaries->clear();
    if (kind_ == TokenizerKind::MistralTekken) {
        return encode_chat_mistral5(messages, opts, out_turn_boundaries, out_priority_boundaries);
    }
    return encode_chat_qwen4(messages, opts, out_turn_boundaries, out_priority_boundaries);
}

std::vector<int32_t> TiktokenTokenizer::encode_chat_mistral5(const std::vector<ChatMessage>& messages,
                                                             const ChatOptions& opts,
                                                             std::vector<uint32_t>* out_turn_boundaries,
                                                             std::vector<uint32_t>* out_priority_boundaries) const {
    // Control IDs are only ever pushed here, by constant. All message text goes through encode_ordinary,
    // so a literal "[INST]" or "[ARGS]" in it stays ordinary text.
    std::vector<int32_t> ids{kTekBos};

    enum class Role : uint8_t { System, User, Assistant, Tool, Unknown };
    const auto role_of = [](const ChatMessage& m) {
        if (m.role == "user") return Role::User;
        if (m.role == "assistant") return Role::Assistant;
        if (m.role == "tool") return Role::Tool;
        if (m.role == "system" || m.role == "developer") return Role::System;
        return Role::Unknown;
    };
    const auto record_boundary = [&](bool priority) {
        const auto pos = static_cast<uint32_t>(ids.size());
        const auto push = [pos](std::vector<uint32_t>* v) {
            if (v && (v->empty() || v->back() != pos)) v->push_back(pos);
        };
        push(out_turn_boundaries);
        if (priority) push(out_priority_boundaries);
    };

    // Merged content of one turn: text runs split by images or thinking blocks.
    struct Chunk {
        enum class Kind : uint8_t { Text, Image, Think } kind;
        std::string text;
    };
    std::vector<Chunk> chunks;
    // Consecutive same-role messages form one turn, with "\n\n" between texts that touch.
    const auto append_message = [&](const ChatMessage& m, bool with_thinking) {
        bool separate = !chunks.empty() && chunks.back().kind == Chunk::Kind::Text;
        const auto add_text = [&](const std::string& t) {
            if (t.empty()) return;
            if (chunks.empty() || chunks.back().kind != Chunk::Kind::Text) {
                chunks.push_back({Chunk::Kind::Text, t});
            } else {
                if (separate) chunks.back().text += "\n\n";
                chunks.back().text += t;
            }
            separate = false;
        };
        if (with_thinking && !m.reasoning_content.empty()) {
            chunks.push_back({Chunk::Kind::Think, m.reasoning_content});
        }
        if (m.parts.empty()) add_text(m.content);
        for (const auto& p : m.parts) {
            if (p.kind == ContentPart::Kind::Image) chunks.push_back({Chunk::Kind::Image, {}});
            else add_text(p.text);
        }
    };
    const auto push_chunks = [&] {
        for (const auto& c : chunks) {
            if (c.kind == Chunk::Kind::Image) {
                // One placeholder per image; the engine expands it to the image's [IMG] grid.
                ids.push_back(kTekImg);
            } else if (c.kind == Chunk::Kind::Think) {
                ids.push_back(kTekThinkOpen);
                encode_ordinary(c.text, ids);
                ids.push_back(kTekThinkClose);
            } else {
                encode_ordinary(c.text, ids);
            }
        }
        chunks.clear();
    };

    std::vector<const ChatMessage*> msgs;
    msgs.reserve(messages.size() + 1);
    for (const auto& m : messages) {
        if (role_of(m) != Role::Unknown) msgs.push_back(&m);
    }
    ChatMessage empty_user;
    empty_user.role = "user";
    if (msgs.empty()) msgs.push_back(&empty_user);

    const size_t n = msgs.size();
    size_t last_user = 0;
    for (size_t i = 0; i < n; ++i) {
        if (role_of(*msgs[i]) == Role::User) last_user = i;
    }

    bool first_user = true;
    std::unordered_map<std::string, size_t> call_order;  // tool call ID -> position among unanswered calls
    size_t num_calls = 0;
    for (size_t i = 0; i < n;) {
        const Role role = role_of(*msgs[i]);
        size_t end = i + 1;
        while (end < n && role_of(*msgs[end]) == role) ++end;
        bool breakpoint = false;
        for (size_t k = i; k < end; ++k) breakpoint |= msgs[k]->cache_breakpoint;

        if (role == Role::System) {
            for (size_t k = i; k < end; ++k) {
                ids.push_back(kTekSystemOpen);
                append_message(*msgs[k], false);
                push_chunks();
                ids.push_back(kTekSystemClose);
                record_boundary(msgs[k]->cache_breakpoint);
            }
        } else if (role == Role::User) {
            // Tools, then settings, precede the first user turn.
            if (first_user) {
                first_user = false;
                if (!opts.tools.empty()) {
                    std::string tools = "[";
                    for (const auto& t : opts.tools) {
                        if (tools.size() > 1) tools += ", ";
                        tools += t;
                    }
                    tools.push_back(']');
                    ids.push_back(kTekToolsOpen);
                    encode_ordinary(tools, ids);
                    ids.push_back(kTekToolsClose);
                    record_boundary(/*priority=*/false);
                }
                ids.push_back(kTekSettingsOpen);
                encode_ordinary("{\"reasoning_effort\": \"" + mistral5_template_effort(opts.reasoning_effort) + "\"}",
                                ids);
                ids.push_back(kTekSettingsClose);
            }
            ids.push_back(kTekInstOpen);
            for (size_t k = i; k < end; ++k) append_message(*msgs[k], false);
            // A single trailing image after text only is moved to the front.
            if (chunks.size() == 2 && chunks[0].kind == Chunk::Kind::Text && chunks[1].kind == Chunk::Kind::Image) {
                std::swap(chunks[0], chunks[1]);
            }
            push_chunks();
            ids.push_back(kTekInstClose);
            record_boundary(breakpoint);
        } else if (role == Role::Assistant) {
            for (size_t k = i; k < end; ++k) {
                append_message(*msgs[k], opts.preserve_thinking || k >= last_user);
            }
            // Text-only turns drop trailing spaces; turns with thinking are kept verbatim.
            if (chunks.size() == 1 && chunks[0].kind == Chunk::Kind::Text) {
                std::string& t = chunks[0].text;
                t.erase(t.find_last_not_of(' ') + 1);
            }
            push_chunks();
            for (size_t k = i; k < end; ++k) {
                for (const auto& tc : msgs[k]->tool_calls) {
                    // v15 never renders [CALL_ID]: results are matched to calls by order.
                    ids.push_back(kTekToolCalls);
                    encode_ordinary(tc.name, ids);
                    ids.push_back(kTekArgs);
                    encode_ordinary(tekken_tool_arguments(tc), ids);
                    if (tc.has_id) call_order[tc.id] = num_calls;
                    ++num_calls;
                }
            }
            ids.push_back(kTekEos);
            record_boundary(breakpoint);
        } else {
            const auto order_of = [&](const ChatMessage* m) {
                const auto it = m->has_tool_call_id ? call_order.find(m->tool_call_id) : call_order.end();
                return it == call_order.end() ? std::numeric_limits<size_t>::max() : it->second;
            };
            std::stable_sort(msgs.begin() + static_cast<std::ptrdiff_t>(i), msgs.begin() + static_cast<std::ptrdiff_t>(end),
                             [&](const ChatMessage* a, const ChatMessage* b) { return order_of(a) < order_of(b); });
            for (size_t k = i; k < end; ++k) {
                ids.push_back(kTekResultsOpen);
                append_message(*msgs[k], false);
                push_chunks();
                ids.push_back(kTekResultsClose);
                record_boundary(msgs[k]->cache_breakpoint);
            }
            call_order.clear();
            num_calls = 0;
        }
        i = end;
    }
    // No generation prompt: the model itself opens its turn with [THINK], text or [TOOL_CALLS].
    return ids;
}

void TiktokenTokenizer::append_qwen4_assistant_tail(const ChatMessage& m,
                                                    bool include_reasoning,
                                                    std::vector<int32_t>& ids) const {
    const int32_t im_end = special_id("<|im_end|>");
    const int32_t think_c = special_id("</think>");
    const int32_t tool_call_o = special_id("<tool_call>");
    const int32_t tool_call_c = special_id("</tool_call>");

    auto push_ord = [&](std::string_view s) { encode_ordinary(s, ids); };
    auto push_ctrl = [&](int32_t id, std::string_view fallback) {
        if (id >= 0) ids.push_back(id);
        else push_ord(fallback);
    };

    const std::string rc = include_reasoning ? trim_ws(m.reasoning_content) : std::string{};
    const std::string body = trim_ws(m.content);
    push_ord(rc);
    push_ctrl(think_c, "</think>");
    push_ord(body);
    for (const auto& tc : m.tool_calls) {
        push_ctrl(tool_call_o, "<tool_call>");
        push_ord("\n");
        std::string call_body = "<function=" + sanitize_tool_ident(tc.name) + ">\n";
        for (const auto& [k, v] : tc.args) {
            call_body += "<parameter=" + sanitize_tool_ident(k) + ">\n" + v + "\n</parameter>\n";
        }
        call_body += "</function>\n";
        push_ord(call_body);
        push_ctrl(tool_call_c, "</tool_call>");
    }
    push_ctrl(im_end, "<|im_end|>");
    push_ord("\n");
}

std::vector<int32_t> TiktokenTokenizer::encode_qwen4_stripped_assistant_suffix(
    const ChatMessage& assistant_msg) const {
    std::vector<int32_t> ids;
    append_qwen4_assistant_tail(assistant_msg, /*include_reasoning=*/false, ids);
    return ids;
}

std::vector<int32_t> TiktokenTokenizer::encode_chat_qwen4(const std::vector<ChatMessage>& messages,
                                                          const ChatOptions& opts,
                                                          std::vector<uint32_t>* out_turn_boundaries,
                                                          std::vector<uint32_t>* out_priority_boundaries) const {
    std::vector<int32_t> ids;
    const int32_t im_start = special_id("<|im_start|>");
    const int32_t im_end = special_id("<|im_end|>");
    const int32_t think_o = special_id("<think>");
    const int32_t think_c = special_id("</think>");
    const int32_t tool_call_o = special_id("<tool_call>");
    const int32_t tool_call_c = special_id("</tool_call>");
    const int32_t vision_start = special_id("<|vision_start|>");
    const int32_t vision_end = special_id("<|vision_end|>");
    const int32_t image_pad = special_id("<|image_pad|>");

    auto push_ord = [&](std::string_view s) { encode_ordinary(s, ids); };
    auto push_ctrl = [&](int32_t id, std::string_view fallback) {
        if (id >= 0) ids.push_back(id);
        else push_ord(fallback);
    };
    auto record_boundary = [&](bool priority) {
        const uint32_t pos = static_cast<uint32_t>(ids.size());
        if (pos == 0u) return;
        if (out_turn_boundaries && (out_turn_boundaries->empty() || out_turn_boundaries->back() != pos)) {
            out_turn_boundaries->push_back(pos);
        }
        if (priority && out_priority_boundaries &&
            (out_priority_boundaries->empty() || out_priority_boundaries->back() != pos)) {
            out_priority_boundaries->push_back(pos);
        }
    };
    auto push_message_content = [&](const ChatMessage& m) {
        if (m.parts.empty()) {
            push_ord(m.content);
            return;
        }
        for (const auto& p : m.parts) {
            if (p.kind == ContentPart::Kind::Image) {
                push_ctrl(vision_start, "<|vision_start|>");
                push_ctrl(image_pad, "<|image_pad|>");
                push_ctrl(vision_end, "<|vision_end|>");
            } else {
                push_ord(p.text);
            }
        }
    };

    push_ctrl(im_start, "<|im_start|>");
    const std::string qwen_effort = qwen4_template_effort(opts.reasoning_effort);
    push_ord("system\nReasoning effort is set to " + qwen_effort + ".");
    if (!opts.tools.empty()) {
        push_ord("\n\n");
        push_ord(
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n");
        for (const auto& t : opts.tools) {
            push_ord(t);
            push_ord("\n");
        }
        push_ord("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        push_ctrl(tool_call_o, "<tool_call>");
        push_ord("\n");
        push_ord(
            "<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n");
        push_ctrl(tool_call_c, "</tool_call>");
    }
    push_ctrl(im_end, "<|im_end|>");
    push_ord("\n");
    if (!opts.tools.empty()) {
        record_boundary(/*priority=*/false);
    }

    std::vector<size_t> order;
    order.reserve(messages.size());
    {
        std::unordered_map<std::string, size_t> id_pos;
        size_t i = 0;
        const size_t n = messages.size();
        while (i < n) {
            const std::string& r = messages[i].role;
            if (r == "assistant") {
                id_pos.clear();
                for (size_t pos = 0; pos < messages[i].tool_calls.size(); ++pos) {
                    const auto& tc = messages[i].tool_calls[pos];
                    if (tc.has_id) id_pos.emplace(tc.id, pos + 1);
                }
                order.push_back(i++);
                continue;
            }
            if (r != "tool") {
                order.push_back(i++);
                continue;
            }
            const size_t run_start = i;
            bool unresolved = false;
            std::vector<std::pair<size_t, size_t>> run;
            while (i < n && messages[i].role == "tool") {
                if (!messages[i].has_tool_call_id) {
                    unresolved = true;
                } else {
                    auto it = id_pos.find(messages[i].tool_call_id);
                    if (it == id_pos.end()) {
                        unresolved = true;
                    } else {
                        run.emplace_back(it->second, i);
                    }
                }
                ++i;
            }
            if (unresolved) {
                for (size_t k = run_start; k < i; ++k) order.push_back(k);
            } else {
                std::stable_sort(run.begin(), run.end(),
                                 [](const auto& a, const auto& b) { return a.first < b.first; });
                for (const auto& [_, idx] : run) order.push_back(idx);
            }
        }
    }

    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (int i = 0; i < static_cast<int>(order.size()); ++i) {
            if (messages[order[i]].role == "user") last_user = i;
        }
    }

    for (int i = 0; i < static_cast<int>(order.size()); ++i) {
        const auto& m = messages[order[i]];
        const std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            push_ctrl(im_start, "<|im_start|>");
            push_ord(role);
            push_ord("\n");
            push_message_content(m);
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_boundary(m.cache_breakpoint);
        } else if (role == "assistant") {
            const bool include_reasoning = (opts.preserve_thinking || i >= last_user);
            push_ctrl(im_start, "<|im_start|>");
            push_ord("assistant\n");
            push_ctrl(think_o, "<think>");
            append_qwen4_assistant_tail(m, include_reasoning, ids);
            record_boundary(m.cache_breakpoint);
        } else if (role == "tool") {
            push_ctrl(im_start, "<|im_start|>");
            push_ord("tool\n");
            push_message_content(m);
            push_ord("\n");
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_boundary(m.cache_breakpoint);
        }
    }

    if (opts.add_generation_prompt) {
        push_ctrl(im_start, "<|im_start|>");
        push_ord("assistant\n");
        push_ctrl(think_o, "<think>");
        if (qwen_effort == "off") {
            push_ctrl(think_c, "</think>");
        }
    }
    return ids;
}

std::string TiktokenTokenizer::decode_token(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_bytes_.size()) return "";
    return id_to_bytes_[static_cast<size_t>(id)];
}

std::string TiktokenTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

}  // namespace extensa::tokenizer
