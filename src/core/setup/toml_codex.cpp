// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Preserves existing user settings, writes atomically (temp + rename, 0600 on POSIX),
// and redacts non-default API keys in dry-run previews.

#include "setup_internal.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <sstream>

namespace extensa::setup::detail {

bool parse_toml_string_value(std::string_view raw, std::string& out) {
    raw = trim_ascii_ws(raw);
    if (raw.size() < 2) return false;
    if (raw.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < raw.size()) {
            if (esc) {
                esc = false;
            } else if (raw[i] == '\\') {
                esc = true;
            } else if (raw[i] == '"') {
                // Require complete scalar consumption (nothing left after the closing quote).
                if (!trim_ascii_ws(raw.substr(i + 1)).empty()) return false;
                // Convert TOML 8-hex `\U0000XXXX` escapes into JSON `\uXXXX` before passing to json::parse.
                std::string norm;
                norm.reserve(i + 1);
                for (size_t k = 0; k <= i; ++k) {
                    if (k + 9 <= i && raw[k] == '\\' && raw[k + 1] == 'U' &&
                        raw[k + 2] == '0' && raw[k + 3] == '0' && raw[k + 4] == '0' && raw[k + 5] == '0') {
                        norm += "\\u";
                        norm.append(raw.substr(k + 6, 4));
                        k += 9;
                    } else {
                        norm.push_back(raw[k]);
                    }
                }
                const auto pr = json::parse(norm);
                if (pr.ok && pr.value.is_string()) {
                    out = pr.value.as_string();
                    return true;
                }
                return false;
            }
            ++i;
        }
        return false;
    }
    if (raw.front() == '\'') {
        const size_t close = raw.find('\'', 1);
        if (close == std::string_view::npos) return false;
        if (!trim_ascii_ws(raw.substr(close + 1)).empty()) return false;
        out.assign(raw.substr(1, close - 1));
        return true;
    }
    return false;
}

namespace {

std::string_view strip_toml_comment(std::string_view line);
bool parse_toml_dotted_keys(std::string_view s, std::vector<std::string>& out);

// Returns index of the first unquoted `=` before any `#` comment on a TOML line, or `npos`.
size_t find_toml_assignment_eq(std::string_view line) {
    bool in_d = false;
    bool in_s = false;
    bool esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_d) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_d = false;
        } else if (in_s) {
            if (c == '\'') in_s = false;
        } else if (c == '"') {
            in_d = true;
        } else if (c == '\'') {
            in_s = true;
        } else if (c == '#') {
            return std::string_view::npos;
        } else if (c == '=') {
            return i;
        }
    }
    return std::string_view::npos;
}

// Updates TOML multiline string (`"""` / `'''`) and array bracket depth state across a raw line
// (or RHS slice). Respects quoted strings, comments, and TOML 1.0 4/5-quote multiline closings.
void update_toml_multiline_state(std::string_view s,
                                 bool& in_triple_double,
                                 bool& in_triple_single,
                                 int& bracket_depth) {
    bool in_d = false;
    bool in_s = false;
    bool esc = false;
    for (size_t i = 0; i < s.size(); ++i) {
        if (in_triple_double) {
            if (s[i] == '\\') {
                ++i;
                continue;
            }
            if (i + 2 < s.size() && s[i] == '"' && s[i + 1] == '"' && s[i + 2] == '"') {
                size_t run = 3;
                while (run < 5 && i + run < s.size() && s[i + run] == '"') ++run;
                in_triple_double = false;
                i += run - 1;
            }
            continue;
        }
        if (in_triple_single) {
            if (i + 2 < s.size() && s[i] == '\'' && s[i + 1] == '\'' && s[i + 2] == '\'') {
                size_t run = 3;
                while (run < 5 && i + run < s.size() && s[i + run] == '\'') ++run;
                in_triple_single = false;
                i += run - 1;
            }
            continue;
        }
        const char c = s[i];
        if (in_d) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_d = false;
        } else if (in_s) {
            if (c == '\'') in_s = false;
        } else {
            if (c == '#') break;
            if (i + 2 < s.size() && c == '"' && s[i + 1] == '"' && s[i + 2] == '"') {
                in_triple_double = true;
                i += 2;
            } else if (i + 2 < s.size() && c == '\'' && s[i + 1] == '\'' && s[i + 2] == '\'') {
                in_triple_single = true;
                i += 2;
            } else if (c == '"') {
                in_d = true;
            } else if (c == '\'') {
                in_s = true;
            } else if (c == '[') {
                ++bracket_depth;
            } else if (c == ']' && bracket_depth > 0) {
                --bracket_depth;
            }
        }
    }
}

bool parse_toml_header_segments(std::string_view code,
                                std::vector<std::string>& segs,
                                bool* out_is_array_table = nullptr) {
    if (out_is_array_table) *out_is_array_table = false;
    if (code.size() < 2 || code.front() != '[' || code.back() != ']') return false;
    std::string_view inner;
    if (code.size() >= 4 && code[1] == '[' && code[code.size() - 2] == ']') {
        if (out_is_array_table) *out_is_array_table = true;
        inner = trim_ascii_ws(code.substr(2, code.size() - 4));
    } else {
        inner = trim_ascii_ws(code.substr(1, code.size() - 2));
    }
    return !inner.empty() && parse_toml_dotted_keys(inner, segs);
}

// Extracts normalized `scheme://authority` origin from a URL (lowercased, without path/query/fragment).
// Returns empty string when URL has no scheme://authority.
std::string url_origin(std::string_view url) {
    url = trim_ascii_ws(url);
    const size_t sep = url.find("://");
    if (sep == std::string_view::npos || sep == 0) return {};
    size_t auth_end = url.find_first_of("/?#", sep + 3);
    if (auth_end == std::string_view::npos) auth_end = url.size();
    if (auth_end <= sep + 3) return {};
    std::string out(url.substr(0, auth_end));
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string build_codex_block(const SetupOptions& opts,
                              bool redact_secret,
                              const std::vector<std::string>& extra_subtables = {}) {
    const std::string begin_mark = "# >>> extensa-setup (" + opts.provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + opts.provider_id + ") <<<";
    const bool is_default_key =
        opts.api_key.empty() || opts.api_key == "local-extensa" || opts.api_key == "extensa";
    const std::string key_hint =
        is_default_key ? opts.api_key : (redact_secret ? "<REDACTED>" : "\"<your-api-key>\"");
    std::ostringstream ss;
    ss << begin_mark << "\n"
       << "[model_providers." << opts.provider_id << "]\n"
       << "name = " << json_escape("Extensa (local)") << "\n"
       << "base_url = " << json_escape(ensure_v1_url(opts.base_url)) << "\n"
       << "wire_api = \"responses\"\n"
       << "env_key = \"EXTENSA_API_KEY\"\n";
    if (!extra_subtables.empty()) {
        ss << "\n";
        if (!redact_secret) {
            for (const auto& l : extra_subtables) {
                ss << l << "\n";
            }
        } else {
            // Dry-run preview: emit ONLY validated `[model_providers.<id>.*]` headers and
            // redact all body lines (keys, nested arrays, multiline strings, comments) to `# <REDACTED>`.
            bool in_td = false;
            bool in_ts = false;
            int bdepth = 0;
            bool emitted_body_placeholder = false;
            for (const auto& l : extra_subtables) {
                const std::string_view trimmed = trim_ascii_ws(l);
                if (!in_td && !in_ts && bdepth == 0) {
                    const std::string_view code = strip_toml_comment(l);
                    std::vector<std::string> segs;
                    if (parse_toml_header_segments(code, segs) &&
                        segs.size() > 2 && segs[0] == "model_providers" && segs[1] == opts.provider_id) {
                        if (emitted_body_placeholder) ss << "\n";
                        ss << code << "\n";
                        emitted_body_placeholder = false;
                        continue;
                    }
                }
                if (!trimmed.empty() && !emitted_body_placeholder) {
                    ss << "# <REDACTED>\n";
                    emitted_body_placeholder = true;
                }
                if (in_td || in_ts || bdepth > 0) {
                    update_toml_multiline_state(l, in_td, in_ts, bdepth);
                } else {
                    const size_t eq = find_toml_assignment_eq(l);
                    if (eq != std::string_view::npos) {
                        update_toml_multiline_state(std::string_view(l).substr(eq + 1), in_td, in_ts, bdepth);
                    }
                }
            }
        }
    }
    ss << "# Example usage (does not change Codex's default model/provider): "
       << "EXTENSA_API_KEY=" << key_hint
       << " codex -c model_provider=" << opts.provider_id << " -m " << opts.model_id << "\n"
       << end_mark << "\n";
    return ss.str();
}

bool parse_toml_dotted_keys(std::string_view s, std::vector<std::string>& out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= s.size()) return false;
        std::string seg;
        if (s[i] == '"' || s[i] == '\'') {
            const char q = s[i];
            size_t j = i + 1;
            bool esc = false;
            while (j < s.size()) {
                if (q == '"' && esc) {
                    esc = false;
                } else if (q == '"' && s[j] == '\\') {
                    esc = true;
                } else if (s[j] == q) {
                    break;
                }
                ++j;
            }
            if (j >= s.size()) return false;
            if (!parse_toml_string_value(s.substr(i, j - i + 1), seg)) return false;
            i = j + 1;
        } else {
            const size_t start = i;
            while (i < s.size() && s[i] != '.' && s[i] != ' ' && s[i] != '\t') ++i;
            if (i == start) return false;
            seg.assign(s.substr(start, i - start));
        }
        out.push_back(std::move(seg));
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        if (i >= s.size()) break;
        if (s[i] != '.') return false;
        ++i;
        if (i >= s.size()) return false;
    }
    return !out.empty();
}

// Strips trailing TOML `# ...` comment outside quoted strings.
std::string_view strip_toml_comment(std::string_view line) {
    bool in_double = false;
    bool in_single = false;
    bool esc = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (in_double) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_double = false;
            }
        } else if (in_single) {
            if (c == '\'') in_single = false;
        } else {
            if (c == '"') {
                in_double = true;
            } else if (c == '\'') {
                in_single = true;
            } else if (c == '#') {
                return trim_ascii_ws(line.substr(0, i));
            }
        }
    }
    return trim_ascii_ws(line);
}

enum class TomlProviderConflict : uint8_t {
    None = 0,
    DuplicateProvider,
    InlineModelProviders,
};

void update_toml_bracket_depth(std::string_view code, int& depth) {
    bool in_d = false, in_s = false, esc = false;
    for (char c : code) {
        if (in_d) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_d = false;
        } else if (in_s) {
            if (c == '\'') in_s = false;
        } else if (c == '"') {
            in_d = true;
        } else if (c == '\'') {
            in_s = true;
        } else if (c == '[') {
            ++depth;
        } else if (c == ']' && depth > 0) {
            --depth;
        }
    }
}

// Checks whether TOML content already declares [model_providers.<provider_id>] (table, subtable,
// dotted key) OR a root-level inline `model_providers = { ... }` (which TOML forbids extending
// with any `[model_providers.<name>]` table). Prevents emitting invalid TOML.
TomlProviderConflict check_toml_model_provider_conflict(const std::string& content,
                                                        const std::string& provider_id) {
    std::vector<std::string> current_table;
    bool in_triple_double = false;
    bool in_triple_single = false;
    int bracket_depth = 0;

    std::vector<std::string> lines = split_lines(content);
    if (!lines.empty() && lines[0].size() >= 3 &&
        static_cast<unsigned char>(lines[0][0]) == 0xefu &&
        static_cast<unsigned char>(lines[0][1]) == 0xbbu &&
        static_cast<unsigned char>(lines[0][2]) == 0xbfu) {
        lines[0].erase(0, 3);
    }

    for (const std::string& raw_line : lines) {
        std::string_view line = trim_ascii_ws(raw_line);
        if (in_triple_double) {
            if (line.find("\"\"\"") != std::string_view::npos) in_triple_double = false;
            continue;
        }
        if (in_triple_single) {
            if (line.find("'''") != std::string_view::npos) in_triple_single = false;
            continue;
        }
        if (line.empty() || line.front() == '#') continue;

        const std::string_view code = strip_toml_comment(line);
        if (code.empty()) continue;

        if (bracket_depth > 0) {
            update_toml_bracket_depth(code, bracket_depth);
            continue;
        }

        if (code.front() == '[') {
            std::string_view inner;
            if (code.size() >= 4 && code[1] == '[' && code[code.size() - 1] == ']' && code[code.size() - 2] == ']') {
                inner = trim_ascii_ws(code.substr(2, code.size() - 4));
            } else if (code.size() >= 2 && code.back() == ']') {
                inner = trim_ascii_ws(code.substr(1, code.size() - 2));
            } else {
                continue;
            }
            std::vector<std::string> segs;
            if (parse_toml_dotted_keys(inner, segs)) {
                current_table = segs;
                if (segs.size() >= 2 && segs[0] == "model_providers" && segs[1] == provider_id) {
                    return TomlProviderConflict::DuplicateProvider;
                }
            }
            continue;
        }

        // Find '=' outside quotes to inspect key assignments.
        bool in_d = false, in_s = false, esc = false;
        size_t eq_pos = std::string_view::npos;
        for (size_t i = 0; i < code.size(); ++i) {
            const char c = code[i];
            if (in_d) {
                if (esc) esc = false;
                else if (c == '\\') esc = true;
                else if (c == '"') in_d = false;
            } else if (in_s) {
                if (c == '\'') in_s = false;
            } else if (c == '"') {
                in_d = true;
            } else if (c == '\'') {
                in_s = true;
            } else if (c == '=') {
                eq_pos = i;
                break;
            }
        }
        if (eq_pos != std::string_view::npos) {
            std::vector<std::string> ksegs;
            if (parse_toml_dotted_keys(trim_ascii_ws(code.substr(0, eq_pos)), ksegs)) {
                std::vector<std::string> full = current_table;
                full.insert(full.end(), ksegs.begin(), ksegs.end());
                if (full.size() >= 2 && full[0] == "model_providers" && full[1] == provider_id) {
                    return TomlProviderConflict::DuplicateProvider;
                }
                const std::string_view rhs = trim_ascii_ws(code.substr(eq_pos + 1));
                // P1-2: in TOML, a root-level inline `model_providers = { ... }` (or any non-table
                // assignment to `model_providers`) cannot be extended by `[model_providers.<name>]`.
                if (full.size() == 1 && full[0] == "model_providers") {
                    return TomlProviderConflict::InlineModelProviders;
                }
                if (rhs.rfind("\"\"\"", 0) == 0 && rhs.find("\"\"\"", 3) == std::string_view::npos) {
                    in_triple_double = true;
                } else if (rhs.rfind("'''", 0) == 0 && rhs.find("'''", 3) == std::string_view::npos) {
                    in_triple_single = true;
                } else {
                    update_toml_bracket_depth(rhs, bracket_depth);
                }
            }
        }
    }
    return TomlProviderConflict::None;
}

struct CodexBlockFields {
    bool has_provider_table{false};
    std::string base_url;
    std::string wire_api;
    std::string env_key;
};

CodexBlockFields extract_codex_block_fields(const std::vector<std::string>& lines,
                                            size_t begin_idx,
                                            size_t end_idx,
                                            const std::string& provider_id) {
    CodexBlockFields out;
    bool in_target_table = false;
    bool in_td = false;
    bool in_ts = false;
    int bdepth = 0;
    for (size_t i = begin_idx + 1; i < end_idx; ++i) {
        if (in_td || in_ts || bdepth > 0) {
            update_toml_multiline_state(lines[i], in_td, in_ts, bdepth);
            continue;
        }
        const std::string_view code = strip_toml_comment(lines[i]);
        if (code.empty()) continue;
        if (code.front() == '[') {
            std::vector<std::string> segs;
            bool is_array_table = false;
            if (parse_toml_header_segments(code, segs, &is_array_table) && !is_array_table) {
                in_target_table = (segs.size() == 2 && segs[0] == "model_providers" && segs[1] == provider_id);
                if (in_target_table) out.has_provider_table = true;
            } else {
                in_target_table = false;
            }
            continue;
        }
        const size_t eq = find_toml_assignment_eq(lines[i]);
        if (eq == std::string_view::npos) continue;
        const std::string_view rhs_raw = std::string_view(lines[i]).substr(eq + 1);
        update_toml_multiline_state(rhs_raw, in_td, in_ts, bdepth);
        if (!in_target_table || in_td || in_ts || bdepth > 0) continue;
        const std::string_view k = trim_ascii_ws(std::string_view(lines[i]).substr(0, eq));
        std::string val;
        if (!parse_toml_string_value(strip_toml_comment(rhs_raw), val)) continue;
        if (k == "base_url" || k == "\"base_url\"" || k == "'base_url'") out.base_url = std::move(val);
        else if (k == "wire_api" || k == "\"wire_api\"" || k == "'wire_api'") out.wire_api = std::move(val);
        else if (k == "env_key" || k == "\"env_key\"" || k == "'env_key'") out.env_key = std::move(val);
    }
    return out;
}

bool parse_codex_block(const std::string& existing,
                       const std::string& provider_id,
                       std::string& stripped,
                       std::vector<std::string>& own_subtables,
                       CodexBlockFields& fields,
                       bool& found,
                       std::string& err) {
    const std::string begin_mark = "# >>> extensa-setup (" + provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + provider_id + ") <<<";
    found = false;
    fields = {};
    own_subtables.clear();
    stripped = existing;

    const std::vector<std::string> lines = split_lines(existing);
    constexpr size_t kNpos = static_cast<size_t>(-1);
    size_t begin_idx = kNpos;
    size_t end_idx = kNpos;
    size_t begin_count = 0;
    size_t end_count = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view t = trim_ascii_ws(lines[i]);
        if (t == begin_mark) {
            if (begin_idx == kNpos) begin_idx = i;
            ++begin_count;
        } else if (t == end_mark) {
            if (end_idx == kNpos && begin_idx != kNpos) end_idx = i;
            ++end_count;
        }
    }
    if (begin_count == 0 && end_count == 0) return true;
    if (begin_count != 1 || end_count != 1 || end_idx == kNpos || end_idx <= begin_idx) {
        err = "malformed or duplicate Extensa marker block for provider '" + provider_id +
              "' (repair or remove the marker block manually)";
        return false;
    }

    found = true;
    fields = extract_codex_block_fields(lines, begin_idx, end_idx, provider_id);

    // P1-1: preserve foreign tables (e.g. `[mcp_servers.*]` or `[projects.*]`) that Codex
    // inserted before our EOF end marker, while tracking provider subtables
    // (`[model_providers.<id>.*]`) separately so --apply keeps them under the new parent
    // table and --uninstall drops them cleanly without leaving an orphan subtable.
    enum class InsideSec : uint8_t { Pre, OwnParent, OwnSubtable, Foreign };
    std::vector<std::string> foreign_inside;
    InsideSec sec = InsideSec::Pre;
    size_t own_parent_count = 0;
    bool in_triple_double = false;
    bool in_triple_single = false;
    int bracket_depth = 0;
    for (size_t i = begin_idx + 1; i < end_idx; ++i) {
        const std::string_view trimmed = trim_ascii_ws(lines[i]);
        if (in_triple_double || in_triple_single || bracket_depth > 0) {
            if (sec == InsideSec::OwnSubtable) own_subtables.push_back(lines[i]);
            else if (sec == InsideSec::Foreign || sec == InsideSec::Pre) foreign_inside.push_back(lines[i]);
            update_toml_multiline_state(lines[i], in_triple_double, in_triple_single, bracket_depth);
            continue;
        }
        const std::string_view code = strip_toml_comment(lines[i]);
        if (!code.empty() && code.front() == '[') {
            std::vector<std::string> segs;
            bool is_array_table = false;
            if (parse_toml_header_segments(code, segs, &is_array_table) &&
                segs.size() >= 2 && segs[0] == "model_providers" && segs[1] == provider_id) {
                if (segs.size() == 2) {
                    if (is_array_table) {
                        err = "unsupported array-of-tables [[model_providers." + provider_id +
                              "]] inside Extensa marker block (repair or remove it manually)";
                        return false;
                    }
                    if (++own_parent_count > 1) {
                        err = "duplicate [model_providers." + provider_id +
                              "] inside Extensa marker block (repair or remove it manually)";
                        return false;
                    }
                    sec = InsideSec::OwnParent;
                } else {
                    sec = InsideSec::OwnSubtable;
                    if (!own_subtables.empty() && !trim_ascii_ws(own_subtables.back()).empty()) {
                        own_subtables.push_back("");
                    }
                    own_subtables.push_back(lines[i]);
                }
                continue;
            }
            sec = InsideSec::Foreign;
            foreign_inside.push_back(lines[i]);
            continue;
        }
        if (trimmed.rfind("# Example usage", 0) == 0 || trimmed.rfind("# Default model:", 0) == 0) {
            continue;
        }
        if (sec == InsideSec::OwnParent) {
            const size_t eq = find_toml_assignment_eq(lines[i]);
            if (eq != std::string_view::npos) {
                update_toml_multiline_state(std::string_view(lines[i]).substr(eq + 1),
                                            in_triple_double, in_triple_single, bracket_depth);
            }
            continue;
        }
        if (sec == InsideSec::OwnSubtable) {
            own_subtables.push_back(lines[i]);
            const size_t eq = find_toml_assignment_eq(lines[i]);
            if (eq != std::string_view::npos) {
                update_toml_multiline_state(std::string_view(lines[i]).substr(eq + 1),
                                            in_triple_double, in_triple_single, bracket_depth);
            }
            continue;
        }
        if (!trimmed.empty() || !foreign_inside.empty()) {
            foreign_inside.push_back(lines[i]);
            const size_t eq = find_toml_assignment_eq(lines[i]);
            if (eq != std::string_view::npos) {
                update_toml_multiline_state(std::string_view(lines[i]).substr(eq + 1),
                                            in_triple_double, in_triple_single, bracket_depth);
            }
        }
    }
    if (in_triple_double || in_triple_single || bracket_depth > 0) {
        err = "unclosed multiline string or array inside Extensa marker block for provider '" + provider_id +
              "' (repair the TOML block manually)";
        return false;
    }
    while (!foreign_inside.empty() && trim_ascii_ws(foreign_inside.back()).empty()) {
        foreign_inside.pop_back();
    }
    while (!own_subtables.empty() && trim_ascii_ws(own_subtables.back()).empty()) {
        own_subtables.pop_back();
    }

    std::vector<std::string> kept;
    kept.reserve(lines.size());
    size_t cut_start = begin_idx;
    if (foreign_inside.empty() && cut_start > 0 && trim_ascii_ws(lines[cut_start - 1]).empty()) {
        --cut_start;
    }
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i == cut_start && !foreign_inside.empty()) {
            kept.insert(kept.end(), foreign_inside.begin(), foreign_inside.end());
        }
        if (i >= cut_start && i <= end_idx) continue;
        kept.push_back(lines[i]);
    }
    stripped.clear();
    for (const auto& l : kept) {
        stripped += l;
        stripped.push_back('\n');
    }
    return true;
}

}  // namespace

SetupResult run_codex_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string existing;
    bool existed = false;
    if (!read_file_text(target, existing, existed, res.error)) return res;

    std::string stripped;
    std::vector<std::string> own_subtables;
    CodexBlockFields fields;
    bool found = false;
    std::string block_err;
    if (!parse_codex_block(existing, opts.provider_id, stripped, own_subtables, fields, found, block_err)) {
        res.error = block_err + " in " + res.target_path;
        return res;
    }

    const std::string oai_url = ensure_v1_url(opts.base_url);
    const std::string block_real = build_codex_block(opts, /*redact_secret=*/false, own_subtables);
    const std::string block_prev = build_codex_block(opts, /*redact_secret=*/true, own_subtables);

    if (opts.mode == Mode::Check) {
        res.configured = found && fields.has_provider_table && fields.base_url == oai_url &&
                         fields.wire_api == "responses" && fields.env_key == "EXTENSA_API_KEY";
        res.ok = res.configured;
        res.message = res.configured
            ? ("codex is configured for Extensa at " + oai_url)
            : ("codex is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        if (!found) {
            res.ok = true;
            res.message = "No Extensa block found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!opts.force && !fields.base_url.empty() && fields.base_url != oai_url) {
            res.error = "provider '" + opts.provider_id + "' points to '" + fields.base_url +
                        "' instead of '" + oai_url + "' in " + res.target_path + " (pass --force to remove)";
            return res;
        }
        if (!write_file_atomic(target, stripped, res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa provider block from " + res.target_path;
        return res;
    }

    res.preview = block_prev;
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    // B4a + P1-2: refuse unmanaged [model_providers.<provider>] or root-level inline `model_providers = { ... }`.
    const TomlProviderConflict conflict = check_toml_model_provider_conflict(stripped, opts.provider_id);
    if (conflict == TomlProviderConflict::InlineModelProviders) {
        res.error = "existing inline 'model_providers = { ... }' table in " + res.target_path +
                    " cannot be extended by [model_providers." + opts.provider_id +
                    "] in TOML (convert it to [model_providers.<name>] tables first)";
        return res;
    }
    if (conflict == TomlProviderConflict::DuplicateProvider) {
        res.error = "existing unmanaged [model_providers." + opts.provider_id + "] found in " + res.target_path +
                    " (remove it manually or use --provider <name> to avoid invalid duplicate TOML)";
        return res;
    }
    // B4b: refuse to overwrite a managed block pointing to a different URL unless --force is given.
    if (found && !opts.force && !fields.base_url.empty() && fields.base_url != oai_url) {
        res.error = "provider '" + opts.provider_id + "' already points to '" + fields.base_url +
                    "' in " + res.target_path + " (pass --force to overwrite or use --provider <name>)";
        return res;
    }
    // P1: refuse automatic transfer of saved provider subtables (e.g. `http_headers` with credentials)
    // whenever the saved `base_url` is missing/unparseable or changes origin (even under `--force`).
    if (found && !own_subtables.empty()) {
        const std::string saved_orig = url_origin(fields.base_url);
        const std::string target_orig = url_origin(oai_url);
        if (saved_orig.empty() || target_orig.empty() || saved_orig != target_orig) {
            res.error = "refusing to carry saved [model_providers." + opts.provider_id +
                        ".*] subtables across missing, unparseable, or changed origin ('" +
                        (fields.base_url.empty() ? std::string("<unknown>") : fields.base_url) + "' -> '" +
                        oai_url + "') in " + res.target_path +
                        " (remove the subtable or run --uninstall first)";
            return res;
        }
    }

    std::string next_content = stripped;
    if (!next_content.empty() && next_content.back() != '\n') next_content.push_back('\n');
    if (!next_content.empty()) next_content.push_back('\n');
    next_content += block_real;

    if (!write_file_atomic(target, next_content, res.error)) return res;
    res.ok = true;
    res.configured = true;
    const bool is_default_key =
        opts.api_key.empty() || opts.api_key == "local-extensa" || opts.api_key == "extensa";
    const std::string run_key = is_default_key ? opts.api_key : "\"<your-api-key>\"";
    res.message = "Configured codex provider '" + opts.provider_id + "' in " + res.target_path +
                  " (default model/provider left unchanged).\n"
                  "Run: EXTENSA_API_KEY=" + run_key +
                  " codex -c model_provider=" + opts.provider_id + " -m " + opts.model_id;
    if (!is_default_key) {
        res.message += "\n(Set EXTENSA_API_KEY in your shell to your configured API key; Codex reads it from the environment.)";
    }
    return res;
}

}  // namespace extensa::setup::detail
