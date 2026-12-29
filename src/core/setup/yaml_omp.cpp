// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Preserves existing user settings, writes atomically (temp + rename, 0600 on POSIX),
// and redacts non-default API keys in dry-run previews.

#include "setup_internal.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <sstream>

namespace extensa::setup::detail {

namespace {

std::string format_yaml_key(std::string_view key) {
    std::string lower(key);
    for (char& c : lower) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    const bool is_keyword =
        lower == "true" || lower == "false" || lower == "yes" || lower == "no" ||
        lower == "on" || lower == "off" || lower == "null" || lower == "~";
    bool all_digits_or_sign = !key.empty();
    for (size_t i = 0; i < key.size(); ++i) {
        const char c = key[i];
        const bool ok = (c >= '0' && c <= '9') || (i == 0 && (c == '-' || c == '+')) || c == '_';
        if (!ok) {
            all_digits_or_sign = false;
            break;
        }
    }
    if (is_keyword || all_digits_or_sign) {
        return json_escape(key);
    }
    return std::string(key);
}

std::string build_omp_yaml_block(const SetupOptions& opts, bool redact_secret, size_t base_indent) {
    const std::string ind(base_indent, ' ');
    const std::string i1 = ind + "  ";
    const std::string i2 = ind + "    ";
    const std::string i3 = ind + "      ";
    const std::string i4 = ind + "        ";
    const std::string i5 = ind + "          ";
    const std::string key_val = redact_secret ? redact_key_for_preview(opts.api_key) : opts.api_key;
    std::ostringstream ss;
    ss << ind << "# >>> extensa-setup (" << opts.provider_id << ") >>>\n"
       << ind << format_yaml_key(opts.provider_id) << ":\n"
       << i1 << "baseUrl: " << json_escape(ensure_v1_url(opts.base_url)) << "\n"
       << i1 << "api: \"openai-completions\"\n"
       << i1 << "apiKey: " << json_escape(key_val) << "\n"
       << i1 << "models:\n"
       << i2 << "- id: " << json_escape(opts.model_id) << "\n"
       << i3 << "name: " << json_escape("Extensa (" + opts.model_id + ")") << "\n"
       << i3 << "reasoning: true\n"
       << i3 << "thinkingLevelMap:\n"
       << i4 << "off: \"none\"\n"
       << i4 << "minimal: null\n"
       << i4 << "low: \"low\"\n"
       << i4 << "medium: null\n"
       << i4 << "high: \"high\"\n"
       << i4 << "xhigh: \"xhigh\"\n"
       << i4 << "max: null\n"
       << i3 << "input: [\"text\", \"image\"]\n"
       << i3 << "contextWindow: " << opts.context_window << "\n"
       << i3 << "maxTokens: " << opts.max_tokens << "\n"
       << i3 << "cost:\n"
       << i4 << "input: 0\n"
       << i4 << "output: 0\n"
       << i4 << "cacheRead: 0\n"
       << i4 << "cacheWrite: 0\n"
       << i3 << "samplingParams:\n"
       << i4 << "temperature: 1\n"
       << i4 << "top_p: 0.95\n"
       << i4 << "top_k: 20\n"
       << i3 << "samplingParamsByThinkingLevel:\n"
       << i4 << "off:\n"
       << i5 << "temperature: 0.7\n"
       << i5 << "top_p: 0.95\n"
       << i5 << "top_k: 20\n"
       << i3 << "compat:\n"
       << i4 << "supportsStore: false\n"
       << i4 << "supportsDeveloperRole: true\n"
       << i4 << "supportsReasoningEffort: true\n"
       << i4 << "maxTokensField: \"max_tokens\"\n"
       << i4 << "thinkingFormat: \"openai\"\n"
       << ind << "# <<< extensa-setup (" << opts.provider_id << ") <<<\n";
    return ss.str();
}

size_t count_leading_spaces(std::string_view line) {
    size_t n = 0;
    while (n < line.size() && line[n] == ' ') ++n;
    return n;
}

bool parse_yaml_mapping_line(std::string_view trimmed, std::string& key_out, std::string_view& rest_out) {
    if (trimmed.empty() || trimmed.front() == '#' || trimmed.front() == '-') return false;
    size_t colon = std::string_view::npos;
    if (trimmed.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < trimmed.size()) {
            if (esc) esc = false;
            else if (trimmed[i] == '\\') esc = true;
            else if (trimmed[i] == '"') break;
            ++i;
        }
        if (i >= trimmed.size()) return false;
        std::string k;
        if (!parse_toml_string_value(trimmed.substr(0, i + 1), k)) return false;
        size_t j = i + 1;
        while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
        if (j >= trimmed.size() || trimmed[j] != ':') return false;
        if (j + 1 < trimmed.size() && trimmed[j + 1] != ' ' && trimmed[j + 1] != '\t') return false;
        key_out = std::move(k);
        rest_out = trim_ascii_ws(trimmed.substr(j + 1));
        return true;
    }
    if (trimmed.front() == '\'') {
        size_t i = 1;
        std::string k;
        while (i < trimmed.size()) {
            if (trimmed[i] == '\'') {
                if (i + 1 < trimmed.size() && trimmed[i + 1] == '\'') {
                    k.push_back('\'');
                    i += 2;
                    continue;
                }
                break;
            }
            k.push_back(trimmed[i]);
            ++i;
        }
        if (i >= trimmed.size()) return false;
        size_t j = i + 1;
        while (j < trimmed.size() && (trimmed[j] == ' ' || trimmed[j] == '\t')) ++j;
        if (j >= trimmed.size() || trimmed[j] != ':') return false;
        if (j + 1 < trimmed.size() && trimmed[j + 1] != ' ' && trimmed[j + 1] != '\t') return false;
        key_out = std::move(k);
        rest_out = trim_ascii_ws(trimmed.substr(j + 1));
        return true;
    }
    for (size_t i = 0; i < trimmed.size(); ++i) {
        if (trimmed[i] == ':' && (i + 1 == trimmed.size() || trimmed[i + 1] == ' ' || trimmed[i + 1] == '\t')) {
            colon = i;
            break;
        }
    }
    if (colon == std::string_view::npos || colon == 0) return false;
    key_out.assign(trim_ascii_ws(trimmed.substr(0, colon)));
    rest_out = trim_ascii_ws(trimmed.substr(colon + 1));
    return !key_out.empty();
}

std::string parse_yaml_scalar(std::string_view raw) {
    raw = trim_ascii_ws(raw);
    if (raw.empty()) return {};
    if (raw.front() == '"') {
        // Strip optional trailing YAML comment (` #...`) after closing quote, rejecting trailing garbage.
        size_t close = std::string_view::npos;
        bool esc = false;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (esc) esc = false;
            else if (raw[i] == '\\') esc = true;
            else if (raw[i] == '"') {
                close = i;
                break;
            }
        }
        if (close == std::string_view::npos) return {};
        const std::string_view tail = raw.substr(close + 1);
        const std::string_view ttail = trim_ascii_ws(tail);
        if (!ttail.empty() && !(ttail.front() == '#' && !tail.empty() && (tail.front() == ' ' || tail.front() == '\t'))) {
            return {};
        }
        std::string val;
        if (parse_toml_string_value(raw.substr(0, close + 1), val)) return val;
        return {};
    }
    if (raw.front() == '\'') {
        std::string val;
        for (size_t i = 1; i < raw.size(); ++i) {
            if (raw[i] == '\'') {
                if (i + 1 < raw.size() && raw[i + 1] == '\'') {
                    val.push_back('\'');
                    ++i;
                    continue;
                }
                const std::string_view tail = raw.substr(i + 1);
                const std::string_view ttail = trim_ascii_ws(tail);
                if (!ttail.empty() &&
                    !(ttail.front() == '#' && !tail.empty() && (tail.front() == ' ' || tail.front() == '\t'))) {
                    return {};
                }
                return val;
            }
            val.push_back(raw[i]);
        }
        return {};
    }
    // Unquoted scalar: strip trailing ` #...` / `\t#...` comment.
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '#' && (i == 0 || raw[i - 1] == ' ' || raw[i - 1] == '\t')) {
            raw = trim_ascii_ws(raw.substr(0, i));
            break;
        }
    }
    return std::string(raw);
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& l : lines) {
        out += l;
        out.push_back('\n');
    }
    return out;
}


// B4c: Oh My Pi (omp 19.5+) reads ~/.omp/agent/models.yml. Manage a marked provider block under
// `providers:` while preserving existing providers, comments, and conflict/duplicate protections.
}  // namespace

SetupResult run_omp_yaml_setup(const SetupOptions& opts, const fs::path& target) {
    SetupResult res;
    res.target_path = target.string();
    std::string raw;
    bool existed = false;
    if (!read_file_text(target, raw, existed, res.error)) return res;

    if (raw.size() >= 3 &&
        static_cast<unsigned char>(raw[0]) == 0xefu &&
        static_cast<unsigned char>(raw[1]) == 0xbbu &&
        static_cast<unsigned char>(raw[2]) == 0xbfu) {
        raw.erase(0, 3);
    }

    const std::string_view trimmed_all = trim_ascii_ws(raw);
    if (existed && !trimmed_all.empty() && trimmed_all.front() == '{') {
        // JSON is valid YAML 1.2; preserve JSON structure if the user wrote models.yml as JSON.
        const auto pr = json::parse(raw);
        if (pr.ok && pr.value.is_object()) {
            return run_json_agent_setup(opts, target);
        }
        res.error = "unsupported root flow mapping in " + res.target_path +
                    " (convert it to standard JSON or block YAML)";
        return res;
    }

    std::vector<std::string> lines = split_lines(raw);
    // Reject root flow mapping even when preceded by comments or `---`.
    for (const auto& l : lines) {
        const std::string_view t = trim_ascii_ws(l);
        if (t.empty() || t.front() == '#') continue;
        if (t == "---" || (t.rfind("---", 0) == 0 && (t[3] == ' ' || t[3] == '\t' || t[3] == '#'))) continue;
        if (t.front() == '{' || t.front() == '[') {
            res.error = "unsupported root flow YAML document in " + res.target_path +
                        " (convert it to standard JSON or block YAML)";
            return res;
        }
        break;
    }
    const std::string begin_mark = "# >>> extensa-setup (" + opts.provider_id + ") >>>";
    const std::string end_mark = "# <<< extensa-setup (" + opts.provider_id + ") <<<";

    // P2-1: enforce unique whole-line markers (matching Codex) so orphaned or duplicate markers
    // cannot delete user providers sitting between them.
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
    if ((begin_count > 0 || end_count > 0) &&
        (begin_count != 1 || end_count != 1 || end_idx == kNpos || end_idx <= begin_idx)) {
        res.error = "malformed or duplicate Extensa marker block for provider '" + opts.provider_id +
                    "' in " + res.target_path + " (repair or remove the marker block manually)";
        return res;
    }
    const bool has_block = (begin_count == 1 && end_count == 1);

    // Locate top-level `providers:` mapping and any trailing YAML document-end marker (`...`).
    size_t providers_line = kNpos;
    size_t doc_end_line = kNpos;
    bool providers_inline_empty = false;
    bool providers_inline_unsupported = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string_view t = trim_ascii_ws(lines[i]);
        if (t.empty() || t.front() == '#') continue;
        if (count_leading_spaces(lines[i]) != 0 || lines[i][0] == '\t') continue;
        if (t == "..." || (t.rfind("...", 0) == 0 && (t[3] == ' ' || t[3] == '\t' || t[3] == '#'))) {
            doc_end_line = i;
            break;
        }
        std::string key;
        std::string_view rest;
        if (providers_line == kNpos && parse_yaml_mapping_line(t, key, rest) && key == "providers") {
            providers_line = i;
            const std::string scalar = parse_yaml_scalar(rest);
            if (scalar.empty()) {
                providers_inline_empty = false;
            } else if (scalar == "{}" || scalar == "null" || scalar == "~") {
                providers_inline_empty = true;
            } else {
                providers_inline_unsupported = true;
            }
        }
    }

    size_t providers_end = (doc_end_line != kNpos) ? doc_end_line : lines.size();
    size_t providers_insert_at = providers_end;
    size_t provider_indent = 2;
    bool unmanaged_provider_found = false;
    std::string managed_url;
    std::string managed_api_key;
    std::string last_provider_url;
    std::string last_provider_api;
    bool last_provider_has_model = false;
    bool provider_seen = false;

    if (providers_line != kNpos) {
        const size_t scan_limit = (doc_end_line != kNpos) ? doc_end_line : lines.size();
        providers_end = scan_limit;
        for (size_t i = providers_line + 1; i < scan_limit; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') continue;
            if (count_leading_spaces(lines[i]) == 0 && lines[i][0] != '\t') {
                providers_end = i;
                break;
            }
        }
    }
    // P1: require any existing Extensa marker block to lie strictly inside the top-level `providers:`
    // mapping so marker erasure can never shift `providers_line` or emit duplicate roots.
    if (has_block && (providers_line == kNpos || begin_idx <= providers_line || end_idx >= providers_end)) {
        res.error = "Extensa marker block for provider '" + opts.provider_id + "' in " + res.target_path +
                    " is outside the top-level 'providers:' mapping (repair or remove the markers manually)";
        return res;
    }

    if (providers_line != kNpos) {
        // Insert before any trailing blank lines or top-level comments preceding the next top-level key.
        providers_insert_at = providers_end;
        while (providers_insert_at > providers_line + 1) {
            const std::string_view prev = trim_ascii_ws(lines[providers_insert_at - 1]);
            if (prev.empty() || (prev.front() == '#' && count_leading_spaces(lines[providers_insert_at - 1]) == 0)) {
                --providers_insert_at;
            } else {
                break;
            }
        }

        // Determine provider indentation inside `providers:`.
        size_t min_ind = kNpos;
        for (size_t i = providers_line + 1; i < providers_end; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') continue;
            const size_t ind = count_leading_spaces(lines[i]);
            if (ind > 0 && ind < min_ind) min_ind = ind;
        }
        if (min_ind != kNpos) provider_indent = min_ind;

        // Scan provider entries under `providers:`.
        std::string cur_provider;
        bool cur_in_block = false;
        size_t cur_field_indent = kNpos;
        bool in_models_list = false;
        for (size_t i = providers_line + 1; i < providers_end; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') continue;
            const size_t ind = count_leading_spaces(lines[i]);
            const bool in_blk = has_block && i >= begin_idx && i <= end_idx;
            std::string key;
            std::string_view rest;
            if (ind == provider_indent && parse_yaml_mapping_line(t, key, rest)) {
                cur_provider = key;
                cur_in_block = in_blk;
                cur_field_indent = kNpos;
                in_models_list = false;
                if (cur_provider == opts.provider_id) {
                    provider_seen = true;
                    last_provider_url.clear();
                    last_provider_api.clear();
                    last_provider_has_model = false;
                    if (!in_blk) unmanaged_provider_found = true;
                }
            } else if (ind > provider_indent && cur_provider == opts.provider_id) {
                if (cur_field_indent == kNpos) cur_field_indent = ind;
                if (ind == cur_field_indent && parse_yaml_mapping_line(t, key, rest)) {
                    in_models_list = (key == "models");
                    if (key == "baseUrl") {
                        const std::string u = parse_yaml_scalar(rest);
                        last_provider_url = u;
                        if (cur_in_block) managed_url = u;
                    } else if (key == "api") {
                        last_provider_api = parse_yaml_scalar(rest);
                    } else if (key == "apiKey") {
                        if (cur_in_block) managed_api_key = parse_yaml_scalar(rest);
                    }
                } else if (in_models_list && ind >= cur_field_indent) {
                    std::string_view item = t;
                    if (item.size() >= 2 && item[0] == '-' && (item[1] == ' ' || item[1] == '\t')) {
                        item = trim_ascii_ws(item.substr(1));
                    }
                    // Handle block `- id: foo` and inline flow `- { id: foo, ... }`.
                    if (!item.empty() && item.front() == '{' && item.back() == '}') {
                        const std::string_view inner = trim_ascii_ws(item.substr(1, item.size() - 2));
                        size_t p = 0;
                        while (p < inner.size()) {
                            size_t comma = inner.find(',', p);
                            const std::string_view pair = trim_ascii_ws(
                                comma == std::string_view::npos ? inner.substr(p) : inner.substr(p, comma - p));
                            if (parse_yaml_mapping_line(pair, key, rest) && key == "id" &&
                                parse_yaml_scalar(rest) == opts.model_id) {
                                last_provider_has_model = true;
                            }
                            if (comma == std::string_view::npos) break;
                            p = comma + 1;
                        }
                    } else if (parse_yaml_mapping_line(item, key, rest) && key == "id") {
                        if (parse_yaml_scalar(rest) == opts.model_id) {
                            last_provider_has_model = true;
                        }
                    }
                }
            }
        }
    }

    // P2-1: extract any foreign provider entries accidentally placed inside Extensa's markers.
    auto extract_foreign_inside_omp_block = [&]() -> std::vector<std::string> {
        std::vector<std::string> foreign;
        if (!has_block) return foreign;
        bool in_own_provider = false;
        for (size_t i = begin_idx + 1; i < end_idx; ++i) {
            const std::string_view t = trim_ascii_ws(lines[i]);
            if (t.empty() || t.front() == '#') {
                if (!in_own_provider && !foreign.empty()) foreign.push_back(lines[i]);
                continue;
            }
            const size_t ind = count_leading_spaces(lines[i]);
            std::string key;
            std::string_view rest;
            if (ind == provider_indent && parse_yaml_mapping_line(t, key, rest)) {
                in_own_provider = (key == opts.provider_id);
                if (!in_own_provider) foreign.push_back(lines[i]);
            } else if (!in_own_provider) {
                foreign.push_back(lines[i]);
            }
        }
        while (!foreign.empty() && trim_ascii_ws(foreign.back()).empty()) foreign.pop_back();
        return foreign;
    };

    const std::string oai_url = ensure_v1_url(opts.base_url);

    if (opts.mode == Mode::Check) {
        res.configured = provider_seen && last_provider_url == oai_url &&
                         last_provider_api == "openai-completions" && last_provider_has_model;
        res.ok = res.configured;
        res.message = res.configured
            ? ("omp is configured for Extensa in " + res.target_path)
            : ("omp is not configured for Extensa in " + res.target_path);
        return res;
    }

    if (opts.mode == Mode::Uninstall) {
        if (!has_block) {
            res.ok = true;
            res.message = "No Extensa block found in " + res.target_path + " (nothing to remove).";
            return res;
        }
        if (!opts.force && !managed_url.empty() && managed_url != oai_url) {
            res.error = "provider '" + opts.provider_id + "' points to '" + managed_url +
                        "' instead of '" + oai_url + "' in " + res.target_path + " (pass --force to remove)";
            return res;
        }
        const std::vector<std::string> foreign = extract_foreign_inside_omp_block();
        lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx),
                    lines.begin() + static_cast<std::ptrdiff_t>(end_idx + 1));
        if (!foreign.empty()) {
            lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx), foreign.begin(), foreign.end());
        }
        // If `providers:` now has no entries under it, keep valid YAML (`providers: {}`).
        if (providers_line != kNpos && providers_line < lines.size()) {
            bool any_child = false;
            for (size_t i = providers_line + 1; i < lines.size(); ++i) {
                const std::string_view t = trim_ascii_ws(lines[i]);
                if (t.empty() || t.front() == '#') continue;
                if (count_leading_spaces(lines[i]) == 0 && lines[i][0] != '\t') break;
                any_child = true;
                break;
            }
            if (!any_child) {
                lines[providers_line] = "providers: {}";
            }
        }
        if (!write_file_atomic(target, join_lines(lines), res.error)) return res;
        res.ok = true;
        res.message = "Removed Extensa entry from " + res.target_path;
        return res;
    }

    res.preview = "providers:\n" + build_omp_yaml_block(opts, /*redact_secret=*/true, provider_indent);
    if (opts.mode == Mode::DryRun) {
        res.ok = true;
        res.message = "Dry run — would update " + res.target_path + " (pass --apply to write).";
        return res;
    }

    if (providers_inline_unsupported) {
        res.error = "unsupported inline 'providers:' syntax in " + res.target_path +
                    " (convert it to a block mapping or edit manually)";
        return res;
    }
    if (unmanaged_provider_found) {
        res.error = "existing unmanaged provider '" + opts.provider_id + "' found in " + res.target_path +
                    " (remove it manually or use --provider <name>)";
        return res;
    }
    if (has_block && !opts.force && !managed_url.empty() && managed_url != oai_url) {
        res.error = "provider '" + opts.provider_id + "' already points to '" + managed_url +
                    "' in " + res.target_path + " (pass --force to overwrite or use --provider <name>)";
        return res;
    }
    if (has_block && !opts.force && !managed_api_key.empty() && managed_api_key != opts.api_key) {
        res.error = "provider '" + opts.provider_id + "' already sets apiKey in " + res.target_path +
                    " (pass --api-key matching it, or --force to overwrite)";
        return res;
    }

    const std::vector<std::string> block_lines =
        split_lines(build_omp_yaml_block(opts, /*redact_secret=*/false, provider_indent));
    if (has_block) {
        const std::vector<std::string> foreign = extract_foreign_inside_omp_block();
        lines.erase(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx),
                    lines.begin() + static_cast<std::ptrdiff_t>(end_idx + 1));
        std::vector<std::string> replacement = foreign;
        replacement.insert(replacement.end(), block_lines.begin(), block_lines.end());
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(begin_idx), replacement.begin(), replacement.end());
    } else if (providers_line != kNpos) {
        if (providers_inline_empty) {
            lines[providers_line] = "providers:";
        }
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(providers_insert_at),
                     block_lines.begin(), block_lines.end());
    } else {
        const size_t insert_pos = (doc_end_line != kNpos) ? doc_end_line : lines.size();
        std::vector<std::string> section;
        if (insert_pos > 0 && !trim_ascii_ws(lines[insert_pos - 1]).empty()) {
            section.push_back("");
        }
        section.push_back("providers:");
        section.insert(section.end(), block_lines.begin(), block_lines.end());
        lines.insert(lines.begin() + static_cast<std::ptrdiff_t>(insert_pos), section.begin(), section.end());
    }

    if (!write_file_atomic(target, join_lines(lines), res.error)) return res;
    res.ok = true;
    res.configured = true;
    res.message = "Configured omp in " + res.target_path;
    return res;
}

}  // namespace extensa::setup::detail
