#include "extensa/server/tool_json_canon.hpp"

#include "extensa/core/json.hpp"
#include "extensa/server/mistral_protocol.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <utility>

namespace extensa::server {

namespace {

std::string_view trim_sv(std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1);
    }
    return sv;
}

std::string trim_trailing_spaces_copy(std::string_view sv) {
    while (!sv.empty() && sv.back() == ' ') sv.remove_suffix(1);
    return std::string(sv);
}

std::string trim_ws_copy(std::string_view sv) {
    return std::string(trim_sv(sv));
}

bool is_empty_json_args(std::string_view sv) {
    sv = trim_sv(sv);
    return sv.empty() || sv == "{}" || sv == "null";
}

void append_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    out += "\\u00";
                    out.push_back(kHex[(c >> 4) & 0xFu]);
                    out.push_back(kHex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void serialize_canonical_value(const json::Value& v, std::string& out) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        char buf[32];
        const auto res = std::to_chars(buf, buf + sizeof(buf), v.as_i64());
        out.append(buf, res.ptr);
    } else if (v.is_double()) {
        double d = v.as_f64();
        if (d == 0.0) d = 0.0;  // normalize -0.0
        // Represent exact integer-valued finite doubles cleanly to match int serialization.
        if (std::isfinite(d) && std::trunc(d) == d &&
            d >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
            d < static_cast<double>(std::numeric_limits<int64_t>::max())) {
            const int64_t iv = static_cast<int64_t>(d);
            if (static_cast<double>(iv) == d) {
                char buf[32];
                const auto res = std::to_chars(buf, buf + sizeof(buf), iv);
                out.append(buf, res.ptr);
                return;
            }
        }
        char buf[64];
        const auto res = std::to_chars(buf, buf + sizeof(buf), d);
        out.append(buf, res.ptr);
    } else if (v.is_string()) {
        append_json_string(out, v.as_string());
    } else if (v.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto& elem : v.as_array()) {
            if (!first) out.push_back(',');
            first = false;
            serialize_canonical_value(elem, out);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        // json::Object is std::map<std::string, Value>, so keys are deterministically sorted!
        out.push_back('{');
        bool first = true;
        for (const auto& [k, val] : v.as_object()) {
            if (!first) out.push_back(',');
            first = false;
            append_json_string(out, k);
            out.push_back(':');
            serialize_canonical_value(val, out);
        }
        out.push_back('}');
    }
}

bool json_values_semantically_equal(const json::Value& a, const json::Value& b) {
    if (a.is_null() && b.is_null()) return true;
    if (a.is_bool() && b.is_bool()) return a.as_bool() == b.as_bool();
    if (a.is_string() && b.is_string()) return a.as_string() == b.as_string();
    if (a.is_int() && b.is_int()) return a.as_i64() == b.as_i64();
    if (a.is_number() && b.is_number()) {
        const double da = a.as_f64();
        const double db = b.as_f64();
        return std::isfinite(da) && std::isfinite(db) && da == db;
    }
    if (a.is_array() && b.is_array()) {
        const auto& aa = a.as_array();
        const auto& ba = b.as_array();
        if (aa.size() != ba.size()) return false;
        for (size_t i = 0; i < aa.size(); ++i) {
            if (!json_values_semantically_equal(aa[i], ba[i])) return false;
        }
        return true;
    }
    if (a.is_object() && b.is_object()) {
        const auto& oa = a.as_object();
        const auto& ob = b.as_object();
        if (oa.size() != ob.size()) return false;
        auto ita = oa.begin();
        auto itb = ob.begin();
        while (ita != oa.end()) {
            if (ita->first != itb->first) return false;
            if (!json_values_semantically_equal(ita->second, itb->second)) return false;
            ++ita;
            ++itb;
        }
        return true;
    }
    return false;
}

// Match TiktokenTokenizer's tekken_tool_arguments() formatting (", " and ": ") verbatim
// when `raw_arguments` is empty so Tekken tail encoding stays token-for-token identical.
std::string tool_call_args_json_view(const tokenizer::ToolCall& tc) {
    if (!tc.raw_arguments.empty()) return tc.raw_arguments;
    std::string out = "{";
    for (const auto& [k, v] : tc.args) {
        if (out.size() > 1u) out += ", ";
        out += tokenizer::json_quote(k) + ": ";
        out += json::parse(v).ok ? v : tokenizer::json_quote(v);
    }
    out.push_back('}');
    return out;
}

std::string normalize_role(std::string_view role) {
    if (role == "developer") return "system";
    return std::string(role);
}

bool messages_semantically_equal(const tokenizer::ChatMessage& incoming,
                                 const tokenizer::ChatMessage& cached) {
    const std::string r_in = normalize_role(incoming.role);
    const std::string r_ca = normalize_role(cached.role);
    if (r_in != r_ca) return false;
    if (!incoming.parts.empty() || !cached.parts.empty()) return false;  // multimodal handled via ImageSpanKey

    if (r_in == "assistant") {
        if (trim_trailing_spaces_copy(incoming.content) != trim_trailing_spaces_copy(cached.content)) {
            return false;
        }
        // Allow clients to strip past reasoning/thinking blocks while catching genuine edits
        // AND client-injected reasoning_content when cached reasoning was empty.
        const std::string rc_in = trim_ws_copy(incoming.reasoning_content);
        const std::string rc_ca = trim_ws_copy(cached.reasoning_content);
        if (!rc_in.empty() && rc_in != rc_ca) {
            return false;
        }
        if (incoming.tool_calls.size() != cached.tool_calls.size()) return false;
        for (size_t i = 0; i < incoming.tool_calls.size(); ++i) {
            if (incoming.tool_calls[i].name != cached.tool_calls[i].name) return false;
            if (!semantic_json_args_equal(tool_call_args_json_view(incoming.tool_calls[i]),
                                          tool_call_args_json_view(cached.tool_calls[i]))) {
                return false;
            }
        }
        return true;
    }

    return incoming.content == cached.content;
}

bool assistant_matches_emitted(const tokenizer::ChatMessage& incoming_asst,
                               const ConversationTurnSnapshot& snap) {
    if (normalize_role(incoming_asst.role) != "assistant") return false;
    if (!incoming_asst.parts.empty()) return false;
    if (trim_trailing_spaces_copy(incoming_asst.content) != trim_trailing_spaces_copy(snap.emitted_content)) {
        return false;
    }
    const std::string rc_in = trim_ws_copy(incoming_asst.reasoning_content);
    const std::string rc_em = trim_ws_copy(snap.emitted_reasoning);
    if (snap.compacted_stripped_reasoning && !rc_in.empty()) return false;
    if (!rc_in.empty() && rc_in != rc_em) {
        return false;
    }
    if (incoming_asst.tool_calls.size() != snap.emitted_tool_calls.size()) return false;
    for (size_t i = 0; i < incoming_asst.tool_calls.size(); ++i) {
        if (incoming_asst.tool_calls[i].name != snap.emitted_tool_calls[i].name) return false;
        if (!semantic_json_args_equal(tool_call_args_json_view(incoming_asst.tool_calls[i]),
                                      snap.emitted_tool_calls[i].arguments_json)) {
            return false;
        }
    }
    return true;
}

bool tools_semantically_equal(const std::vector<std::string>& incoming_tools,
                              const std::vector<std::string>& cached_canon_tools) {
    if (incoming_tools.size() != cached_canon_tools.size()) return false;
    for (size_t i = 0; i < incoming_tools.size(); ++i) {
        if (!semantic_json_args_equal(incoming_tools[i], cached_canon_tools[i])) return false;
    }
    return true;
}

bool has_any_multimodal_part(const std::vector<tokenizer::ChatMessage>& msgs) {
    for (const auto& m : msgs) {
        if (!m.parts.empty()) return true;
    }
    return false;
}

bool has_user_message(const std::vector<tokenizer::ChatMessage>& msgs) {
    for (const auto& m : msgs) {
        if (m.role == "user") return true;
    }
    return false;
}

std::string sanitize_qwen_ident(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '<' || c == '>' || c == '\n' || c == '\r') out.push_back('_');
        else out.push_back(c);
    }
    return out;
}

void append_tekken_assistant_body(const tokenizer::TiktokenTokenizer& tok,
                                  const tokenizer::ChatMessage& m,
                                  bool include_thinking,
                                  std::vector<int32_t>& ids) {
    const auto& fmt = tok.chat_format();
    auto push_ord = [&](std::string_view s) {
        auto enc = tok.encode(s, /*allow_special=*/false);
        ids.insert(ids.end(), enc.begin(), enc.end());
    };
    const bool has_think = include_thinking && !m.reasoning_content.empty() &&
                           fmt.think_open_id >= 0 && fmt.think_close_id >= 0;
    if (has_think) {
        ids.push_back(fmt.think_open_id);
        push_ord(m.reasoning_content);
        ids.push_back(fmt.think_close_id);
    }
    if (!m.content.empty()) {
        // Text-only turns drop trailing spaces; turns with thinking keep content verbatim (matches encode_chat_mistral5).
        if (!has_think) {
            push_ord(trim_trailing_spaces_copy(m.content));
        } else {
            push_ord(m.content);
        }
    }
    for (const auto& tc : m.tool_calls) {
        if (fmt.tool_open_id >= 0) ids.push_back(fmt.tool_open_id);
        push_ord(tc.name);
        if (fmt.tool_args_id >= 0) ids.push_back(fmt.tool_args_id);
        std::string args_str;
        if (!tc.raw_arguments.empty()) {
            args_str = tc.raw_arguments;
        } else {
            args_str = tool_call_args_json_view(tc);
        }
        push_ord(args_str);
    }
    if (fmt.turn_end_id >= 0) ids.push_back(fmt.turn_end_id);
}

uint32_t infer_sys_prefix_hint(const ConversationTurnSnapshot& snap,
                               const tokenizer::TiktokenTokenizer& tok) {
    if (snap.sys_prefix_hint > 0u && snap.sys_prefix_hint < snap.prompt_tokens.size()) {
        return snap.sys_prefix_hint;
    }
    size_t leading_sys = 0u;
    while (leading_sys < snap.messages.size() && normalize_role(snap.messages[leading_sys].role) == "system") {
        ++leading_sys;
    }
    const bool has_tools = snap.tools_enabled && !snap.tools_canonical.empty();
    if ((leading_sys == 0u && !has_tools) || leading_sys >= snap.messages.size()) {
        return 0u;
    }
    const auto& fmt = tok.chat_format();
    if (fmt.tool_syntax == tokenizer::ToolSyntax::MistralTekken) {
        const int32_t inst_o = tok.special_id("[INST]");
        const int32_t sys_c = tok.special_id("[/SYSTEM_PROMPT]");
        const int32_t tools_c = tok.special_id("[/AVAILABLE_TOOLS]");
        uint32_t last_sys_end = 0u;
        size_t sys_seen = 0u;
        for (size_t i = 0; i < snap.prompt_tokens.size(); ++i) {
            const int32_t id = snap.prompt_tokens[i];
            if (id == inst_o) break;
            if (has_tools && id == tools_c) {
                return static_cast<uint32_t>(i + 1u);
            }
            if (id == sys_c && sys_seen < leading_sys) {
                ++sys_seen;
                last_sys_end = static_cast<uint32_t>(i + 1u);
            }
        }
        return has_tools ? 0u : last_sys_end;
    }
    const int32_t im_end = tok.special_id("<|im_end|>");
    if (im_end < 0) return 0u;
    const auto nl = tok.encode("\n", /*allow_special=*/false);
    const size_t target_blocks = 1u + leading_sys;
    size_t seen = 0u;
    for (size_t i = 0; i < snap.prompt_tokens.size(); ++i) {
        if (snap.prompt_tokens[i] == im_end) {
            ++seen;
            if (seen == target_blocks) {
                size_t pos = i + 1u;
                if (pos + nl.size() <= snap.prompt_tokens.size() &&
                    std::equal(nl.begin(), nl.end(), snap.prompt_tokens.begin() + static_cast<ptrdiff_t>(pos))) {
                    pos += nl.size();
                }
                return pos < snap.prompt_tokens.size() ? static_cast<uint32_t>(pos) : 0u;
            }
        }
    }
    return 0u;
}

void merge_continuation_hints(const ConversationTurnSnapshot& snap,
                              const tokenizer::TiktokenTokenizer& tok,
                              uint32_t prompt_len,
                              const std::vector<uint32_t>& tail_priority_bounds,
                              uint32_t& out_sys_prefix_hint,
                              std::vector<uint32_t>& out_extra_ckpt_hints,
                              std::vector<uint32_t>& out_priority_ckpt_hints) {
    out_sys_prefix_hint = infer_sys_prefix_hint(snap, tok);
    if (out_sys_prefix_hint >= prompt_len) out_sys_prefix_hint = 0u;

    out_priority_ckpt_hints.clear();
    out_extra_ckpt_hints.clear();
    auto push_unique = [](std::vector<uint32_t>& vec, uint32_t pos) {
        if (std::find(vec.begin(), vec.end(), pos) == vec.end()) vec.push_back(pos);
    };

    for (uint32_t b : snap.priority_ckpt_hints) {
        if (b > 0u && b < snap.pre_gen_pos && b < prompt_len) {
            push_unique(out_priority_ckpt_hints, b);
        }
    }
    for (uint32_t b : tail_priority_bounds) {
        if (b > 0u && b < prompt_len) {
            push_unique(out_priority_ckpt_hints, b);
        }
    }
    std::sort(out_priority_ckpt_hints.begin(), out_priority_ckpt_hints.end());

    if (snap.pre_gen_pos > 0u && snap.pre_gen_pos < prompt_len && snap.pre_gen_pos != out_sys_prefix_hint) {
        push_unique(out_extra_ckpt_hints, snap.pre_gen_pos);
    }
    for (uint32_t b : out_priority_ckpt_hints) {
        if (b != out_sys_prefix_hint) {
            push_unique(out_extra_ckpt_hints, b);
        }
    }
    std::sort(out_extra_ckpt_hints.begin(), out_extra_ckpt_hints.end());
}

// Encode tail messages [tail_start .. incoming.size()) matching TiktokenTokenizer::encode_chat() verbatim.
bool encode_tail_messages(const tokenizer::TiktokenTokenizer& tok,
                          const std::vector<tokenizer::ChatMessage>& incoming,
                          size_t tail_start,
                          const tokenizer::ChatOptions& opts,
                          bool rewind_mid_qwen_assistant,
                          std::vector<int32_t>& out_ids,
                          std::vector<uint32_t>* out_priority_bounds) {
    const auto& fmt = tok.chat_format();
    auto push_ord = [&](std::string_view s) {
        auto enc = tok.encode(s, /*allow_special=*/false);
        out_ids.insert(out_ids.end(), enc.begin(), enc.end());
    };
    auto push_ctrl = [&](int32_t id, std::string_view fallback) {
        if (id >= 0) out_ids.push_back(id);
        else push_ord(fallback);
    };
    auto record_priority = [&](bool priority) {
        if (!priority || out_priority_bounds == nullptr) return;
        const uint32_t pos = static_cast<uint32_t>(out_ids.size());
        if (pos > 0u && (out_priority_bounds->empty() || out_priority_bounds->back() != pos)) {
            out_priority_bounds->push_back(pos);
        }
    };

    if (fmt.tool_syntax == tokenizer::ToolSyntax::MistralTekken) {
        const int32_t inst_o = tok.special_id("[INST]");
        const int32_t inst_c = tok.special_id("[/INST]");
        const int32_t res_o = tok.special_id("[TOOL_RESULTS]");
        const int32_t res_c = tok.special_id("[/TOOL_RESULTS]");
        const int32_t sys_o = tok.special_id("[SYSTEM_PROMPT]");
        const int32_t sys_c = tok.special_id("[/SYSTEM_PROMPT]");
        if (inst_o < 0 || inst_c < 0 || res_o < 0 || res_c < 0 || fmt.turn_end_id < 0) return false;

        // Seed call_order from preceding assistant turn if present (for tool-result ordering parity).
        std::unordered_map<std::string, size_t> call_order;
        size_t num_calls = 0;
        if (tail_start > 0u && incoming[tail_start - 1u].role == "assistant") {
            for (const auto& tc : incoming[tail_start - 1u].tool_calls) {
                if (tc.has_id) call_order[tc.id] = num_calls;
                ++num_calls;
            }
        }

        size_t last_user = 0;
        for (size_t i = 0; i < incoming.size(); ++i) {
            if (incoming[i].role == "user") last_user = i;
        }

        for (size_t i = tail_start; i < incoming.size();) {
            const std::string role = normalize_role(incoming[i].role);
            size_t end = i + 1u;
            while (end < incoming.size() && normalize_role(incoming[end].role) == role) ++end;
            bool breakpoint = false;
            for (size_t k = i; k < end; ++k) breakpoint |= incoming[k].cache_breakpoint;

            if (role == "system") {
                if (sys_o < 0 || sys_c < 0) return false;
                for (size_t k = i; k < end; ++k) {
                    out_ids.push_back(sys_o);
                    push_ord(incoming[k].content);
                    out_ids.push_back(sys_c);
                    record_priority(incoming[k].cache_breakpoint);
                }
            } else if (role == "user") {
                out_ids.push_back(inst_o);
                std::string merged;
                for (size_t k = i; k < end; ++k) {
                    if (!incoming[k].content.empty()) {
                        if (!merged.empty()) merged += "\n\n";
                        merged += incoming[k].content;
                    }
                }
                push_ord(merged);
                out_ids.push_back(inst_c);
                record_priority(breakpoint);
            } else if (role == "assistant") {
                // Consecutive assistant messages in a rewritten tail: merge cleanly.
                if (end == i + 1u) {
                    const bool with_think = opts.preserve_thinking || i >= last_user;
                    append_tekken_assistant_body(tok, incoming[i], with_think, out_ids);
                    for (const auto& tc : incoming[i].tool_calls) {
                        if (tc.has_id) call_order[tc.id] = num_calls;
                        ++num_calls;
                    }
                    record_priority(breakpoint);
                } else {
                    // Defer complex merged multi-assistant blocks to full encode_chat.
                    return false;
                }
            } else if (role == "tool") {
                std::vector<const tokenizer::ChatMessage*> run;
                run.reserve(end - i);
                for (size_t k = i; k < end; ++k) run.push_back(&incoming[k]);
                const auto order_of = [&](const tokenizer::ChatMessage* m) {
                    const auto it = m->has_tool_call_id ? call_order.find(m->tool_call_id) : call_order.end();
                    return it == call_order.end() ? std::numeric_limits<size_t>::max() : it->second;
                };
                std::stable_sort(run.begin(), run.end(),
                                 [&](const tokenizer::ChatMessage* a, const tokenizer::ChatMessage* b) {
                                     return order_of(a) < order_of(b);
                                 });
                for (const auto* tm : run) {
                    out_ids.push_back(res_o);
                    push_ord(tm->content);
                    out_ids.push_back(res_c);
                    record_priority(tm->cache_breakpoint);
                }
                call_order.clear();
                num_calls = 0;
            } else {
                return false;
            }
            i = end;
        }
        return true;
    }

    // Qwen4 XML framing.
    const int32_t im_start = tok.special_id("<|im_start|>");
    const int32_t im_end = tok.special_id("<|im_end|>");
    const int32_t think_o = tok.special_id("<think>");
    const int32_t think_c = tok.special_id("</think>");
    const int32_t tool_call_o = tok.special_id("<tool_call>");
    const int32_t tool_call_c = tok.special_id("</tool_call>");
    if (im_start < 0 || im_end < 0) return false;

    const std::string qwen_effort = tokenizer::qwen4_template_effort(opts.reasoning_effort);

    // Build tool-result reorder map from preceding assistant if present.
    std::unordered_map<std::string, size_t> id_pos;
    if (tail_start > 0u && incoming[tail_start - 1u].role == "assistant") {
        for (size_t pos = 0; pos < incoming[tail_start - 1u].tool_calls.size(); ++pos) {
            const auto& tc = incoming[tail_start - 1u].tool_calls[pos];
            if (tc.has_id) id_pos.emplace(tc.id, pos + 1u);
        }
    }

    std::vector<size_t> order;
    for (size_t i = tail_start; i < incoming.size();) {
        if (incoming[i].role == "assistant") {
            id_pos.clear();
            for (size_t pos = 0; pos < incoming[i].tool_calls.size(); ++pos) {
                const auto& tc = incoming[i].tool_calls[pos];
                if (tc.has_id) id_pos.emplace(tc.id, pos + 1u);
            }
            order.push_back(i++);
            continue;
        }
        if (incoming[i].role != "tool") {
            order.push_back(i++);
            continue;
        }
        const size_t run_start = i;
        bool unresolved = false;
        std::vector<std::pair<size_t, size_t>> run;
        while (i < incoming.size() && incoming[i].role == "tool") {
            if (!incoming[i].has_tool_call_id) {
                unresolved = true;
            } else {
                const auto it = id_pos.find(incoming[i].tool_call_id);
                if (it == id_pos.end()) unresolved = true;
                else run.emplace_back(it->second, i);
            }
            ++i;
        }
        if (unresolved) {
            for (size_t k = run_start; k < i; ++k) order.push_back(k);
        } else {
            std::stable_sort(run.begin(), run.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& [_, idx] : run) order.push_back(idx);
        }
    }

    // Match encode_chat_qwen4: when no user message is present, last_user = -1 so all assistants include reasoning.
    int64_t last_user = -1;
    for (size_t i = 0; i < incoming.size(); ++i) {
        if (incoming[i].role == "user") {
            last_user = static_cast<int64_t>(i);
        }
    }

    for (size_t oi = 0; oi < order.size(); ++oi) {
        const size_t idx = order[oi];
        const auto& m = incoming[idx];
        const std::string role = normalize_role(m.role);
        if (role == "system" || role == "user") {
            push_ctrl(im_start, "<|im_start|>");
            push_ord(role);
            push_ord("\n");
            push_ord(m.content);
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_priority(m.cache_breakpoint);
        } else if (role == "assistant") {
            const bool include_reasoning = (opts.preserve_thinking || static_cast<int64_t>(idx) >= last_user);
            const bool already_opened = (oi == 0u && rewind_mid_qwen_assistant);
            const std::string rc = include_reasoning ? trim_ws_copy(m.reasoning_content) : std::string{};
            if (already_opened && qwen_effort == "off") {
                // Prompt prefix already closed `</think>`; cannot emit non-empty reasoning without dropping it.
                if (!rc.empty()) return false;
            } else {
                if (!already_opened) {
                    push_ctrl(im_start, "<|im_start|>");
                    push_ord("assistant\n");
                    push_ctrl(think_o, "<think>");
                }
                push_ord(rc);
                push_ctrl(think_c, "</think>");
            }
            push_ord(trim_ws_copy(m.content));
            for (const auto& tc : m.tool_calls) {
                push_ctrl(tool_call_o, "<tool_call>");
                push_ord("\n");
                std::string call_body = "<function=" + sanitize_qwen_ident(tc.name) + ">\n";
                for (const auto& [k, v] : tc.args) {
                    call_body += "<parameter=" + sanitize_qwen_ident(k) + ">\n" + v + "\n</parameter>\n";
                }
                call_body += "</function>\n";
                push_ord(call_body);
                push_ctrl(tool_call_c, "</tool_call>");
            }
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_priority(m.cache_breakpoint);
        } else if (role == "tool") {
            push_ctrl(im_start, "<|im_start|>");
            push_ord("tool\n");
            push_ord(m.content);
            push_ord("\n");
            push_ctrl(im_end, "<|im_end|>");
            push_ord("\n");
            record_priority(m.cache_breakpoint);
        } else {
            return false;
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
    return true;
}

}  // namespace

bool canonicalize_tool_json(std::string_view raw, std::string& out) {
    out.clear();
    if (is_empty_json_args(raw)) {
        out = "{}";
        return true;
    }
    const auto parsed = json::parse(raw);
    if (!parsed.ok) return false;
    if (parsed.value.is_null()) {
        out = "{}";
        return true;
    }
    serialize_canonical_value(parsed.value, out);
    return true;
}

bool semantic_json_args_equal(std::string_view a, std::string_view b) {
    const std::string_view ta = trim_sv(a);
    const std::string_view tb = trim_sv(b);
    if (ta == tb) return true;
    if (is_empty_json_args(ta) && is_empty_json_args(tb)) return true;

    const auto pa = json::parse(ta);
    const auto pb = json::parse(tb);
    if (!pa.ok || !pb.ok) return ta == tb;
    if ((pa.value.is_null() && pb.value.is_object() && pb.value.as_object().empty()) ||
        (pb.value.is_null() && pa.value.is_object() && pa.value.as_object().empty())) {
        return true;
    }
    return json_values_semantically_equal(pa.value, pb.value);
}

std::vector<int32_t> encode_tekken_stripped_assistant_suffix(const tokenizer::TiktokenTokenizer& tok,
                                                             const tokenizer::ChatMessage& assistant_msg) {
    std::vector<int32_t> ids;
    append_tekken_assistant_body(tok, assistant_msg, /*include_thinking=*/false, ids);
    return ids;
}

const char* continuation_kind_name(ContinuationKind kind) noexcept {
    switch (kind) {
        case ContinuationKind::None: return "none";
        case ContinuationKind::MsgContinue: return "msg-continue";
        case ContinuationKind::TurnRewind: return "turn-rewind";
    }
    return "none";
}

void TurnContinuationTracker::clear() {
    snapshots_.clear();
    last_kind_ = ContinuationKind::None;
}

void TurnContinuationTracker::record_turn(ConversationTurnSnapshot snap) {
    // Canonicalize tool strings for order/whitespace-invariant comparison on subsequent turns.
    for (auto& t : snap.tools_canonical) {
        std::string canon;
        if (canonicalize_tool_json(t, canon)) t = std::move(canon);
    }
    snap.effort = tokenizer::normalize_reasoning_effort(snap.effort);
    if (snap.effort.empty()) snap.effort = "high";
    if (snapshots_.size() >= kMaxSnapshots) {
        snapshots_.pop_front();
    }
    snapshots_.push_back(std::move(snap));
}

void TurnContinuationTracker::on_idle_compacted(const std::vector<int32_t>& base_tokens,
                                                const std::vector<int32_t>& suffix_tokens) {
    if (snapshots_.empty() || base_tokens.empty() || suffix_tokens.empty()) return;
    auto& snap = snapshots_.back();
    if (snap.prompt_tokens != base_tokens) return;
    snap.generated_tokens = suffix_tokens;
    snap.post_gen_pos = static_cast<uint32_t>(base_tokens.size() + suffix_tokens.size());
    snap.emitted_reasoning.clear();
    snap.generated_includes_turn_end = true;
    snap.compacted_stripped_reasoning = true;
}

ContinuationMatch TurnContinuationTracker::preview_match(const std::vector<tokenizer::ChatMessage>& incoming_msgs,
                                                         const tokenizer::ChatOptions& incoming_opts,
                                                         bool tools_enabled,
                                                         const tokenizer::TiktokenTokenizer& tok) const {
    ContinuationMatch out{};
    if (snapshots_.empty() || incoming_msgs.empty() || !incoming_opts.add_generation_prompt) return out;
    if (has_any_multimodal_part(incoming_msgs)) return out;

    const auto& fmt = tok.chat_format();
    const bool tekken = (fmt.tool_syntax == tokenizer::ToolSyntax::MistralTekken);
    std::string norm_effort = tokenizer::normalize_reasoning_effort(incoming_opts.reasoning_effort);
    if (norm_effort.empty()) norm_effort = "high";

    auto options_compatible = [&](const ConversationTurnSnapshot& snap) -> bool {
        if (snap.tools_enabled != tools_enabled) return false;
        if (snap.effort != norm_effort) return false;
        if (snap.prompt_tokens.empty()) return false;
        if (!tools_semantically_equal(incoming_opts.tools, snap.tools_canonical)) return false;
        return true;
    };

    // Pass 1: Tier 1 `msg-continue` against the latest completed EOS turn (100% live prefix hit!).
    {
        const size_t idx = snapshots_.size() - 1u;
        const auto& snap = snapshots_[idx];
        const size_t m = snap.messages.size();
        if (snap.hit_eos && options_compatible(snap) && incoming_msgs.size() > m + 1u &&
            (!tekken || has_user_message(snap.messages)) &&
            normalize_role(incoming_msgs[m].role) == "assistant" &&
            normalize_role(incoming_msgs[m + 1u].role) != "assistant") {
            bool prefix_ok = true;
            for (size_t i = 0; i < m; ++i) {
                if (!messages_semantically_equal(incoming_msgs[i], snap.messages[i])) {
                    prefix_ok = false;
                    break;
                }
            }
            if (prefix_ok && assistant_matches_emitted(incoming_msgs[m], snap)) {
                std::vector<int32_t> ids;
                ids.reserve(snap.prompt_tokens.size() + snap.generated_tokens.size() + 64u);
                ids.insert(ids.end(), snap.prompt_tokens.begin(), snap.prompt_tokens.end());
                ids.insert(ids.end(), snap.generated_tokens.begin(), snap.generated_tokens.end());
                if (!snap.generated_includes_turn_end) {
                    if (tekken) {
                        if (fmt.turn_end_id >= 0) ids.push_back(fmt.turn_end_id);
                    } else {
                        const int32_t im_end = tok.special_id("<|im_end|>");
                        if (im_end >= 0) ids.push_back(im_end);
                        auto nl = tok.encode("\n", /*allow_special=*/false);
                        ids.insert(ids.end(), nl.begin(), nl.end());
                    }
                }
                std::vector<uint32_t> tail_priority_bounds;
                if (incoming_msgs[m].cache_breakpoint && !ids.empty()) {
                    tail_priority_bounds.push_back(static_cast<uint32_t>(ids.size()));
                }
                if (encode_tail_messages(tok, incoming_msgs, m + 1u, incoming_opts,
                                         /*rewind_mid_qwen_assistant=*/false, ids, &tail_priority_bounds)) {
                    out.kind = ContinuationKind::MsgContinue;
                    out.matched_prefix_tokens =
                        static_cast<uint32_t>(snap.prompt_tokens.size() + snap.generated_tokens.size());
                    out.rewind_pos = out.matched_prefix_tokens;
                    out.snapshot_index = idx;
                    out.prompt_ids = std::move(ids);
                    merge_continuation_hints(snap, tok, static_cast<uint32_t>(out.prompt_ids.size()),
                                             tail_priority_bounds, out.sys_prefix_hint,
                                             out.extra_ckpt_hints, out.priority_ckpt_hints);
                    return out;
                }
            }
        }
    }

    // Pass 2: Tier 1.25 rolling 8-turn `radix-turn-rewind` (find deepest matching pre_gen_pos anchor).
    size_t best_idx = snapshots_.size();
    uint32_t best_pos = 0u;
    const std::string qwen_effort = tokenizer::qwen4_template_effort(incoming_opts.reasoning_effort);
    int64_t incoming_last_user = -1;
    for (size_t i = 0; i < incoming_msgs.size(); ++i) {
        if (incoming_msgs[i].role == "user") incoming_last_user = static_cast<int64_t>(i);
    }
    for (size_t rev = 0; rev < snapshots_.size(); ++rev) {
        const size_t idx = snapshots_.size() - 1u - rev;
        const auto& snap = snapshots_[idx];
        const size_t m = snap.messages.size();
        if (m == 0u || m >= incoming_msgs.size()) continue;
        if (!options_compatible(snap)) continue;
        if (tekken) {
            if (!has_user_message(snap.messages)) continue;
            // Tekken merges consecutive same-role messages, so never split inside a same-role run.
            if (normalize_role(incoming_msgs[m].role) == normalize_role(snap.messages.back().role)) continue;
        } else {
            // On Qwen4, snap.prompt_tokens already ends with `<|im_start|>assistant\n<think>` (or `</think>` if off),
            // so rewinding only applies cleanly when incoming_msgs[m] is an assistant turn (e.g. rewritten tool call!).
            if (normalize_role(incoming_msgs[m].role) != "assistant") continue;
            if (qwen_effort == "off") {
                const bool inc_rc = (incoming_opts.preserve_thinking || static_cast<int64_t>(m) >= incoming_last_user);
                if (inc_rc && !trim_ws_copy(incoming_msgs[m].reasoning_content).empty()) continue;
            }
        }
        bool prefix_ok = true;
        for (size_t i = 0; i < m; ++i) {
            if (!messages_semantically_equal(incoming_msgs[i], snap.messages[i])) {
                prefix_ok = false;
                break;
            }
        }
        if (prefix_ok && snap.pre_gen_pos > best_pos) {
            best_pos = snap.pre_gen_pos;
            best_idx = idx;
        }
    }

    if (best_idx < snapshots_.size()) {
        const auto& snap = snapshots_[best_idx];
        const size_t m = snap.messages.size();
        const bool is_rewritten_asst = (normalize_role(incoming_msgs[m].role) == "assistant");
        std::vector<int32_t> ids = snap.prompt_tokens;
        std::vector<uint32_t> tail_priority_bounds;
        if (encode_tail_messages(tok, incoming_msgs, m, incoming_opts,
                                 /*rewind_mid_qwen_assistant=*/(!tekken && is_rewritten_asst),
                                 ids, &tail_priority_bounds)) {
            out.kind = ContinuationKind::TurnRewind;
            out.matched_prefix_tokens = snap.pre_gen_pos;
            out.rewind_pos = snap.pre_gen_pos;
            out.snapshot_index = best_idx;
            out.prompt_ids = std::move(ids);
            merge_continuation_hints(snap, tok, static_cast<uint32_t>(out.prompt_ids.size()),
                                     tail_priority_bounds, out.sys_prefix_hint,
                                     out.extra_ckpt_hints, out.priority_ckpt_hints);
            return out;
        }
    }

    return out;
}

ContinuationMatch TurnContinuationTracker::match_and_build(const std::vector<tokenizer::ChatMessage>& incoming_msgs,
                                                           const tokenizer::ChatOptions& incoming_opts,
                                                           bool tools_enabled,
                                                           const tokenizer::TiktokenTokenizer& tok) {
    ContinuationMatch m = preview_match(incoming_msgs, incoming_opts, tools_enabled, tok);
    last_kind_ = m.kind;
    if (m.kind == ContinuationKind::MsgContinue) ++msg_continue_hits_;
    else if (m.kind == ContinuationKind::TurnRewind) ++turn_rewind_hits_;
    return m;
}

}  // namespace extensa::server
