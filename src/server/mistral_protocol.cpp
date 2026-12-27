#include "extensa/server/mistral_protocol.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace extensa::server {
namespace {

constexpr std::string_view kReplacementChar = "\xEF\xBF\xBD";

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

std::string_view trim(std::string_view s) {
    while (!s.empty() && is_ws(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_ws(s.back())) s.remove_suffix(1);
    return s;
}

// Length of an unfinished UTF-8 character at the end of `s` (0 when it ends on a boundary).
size_t incomplete_utf8_tail(std::string_view s) {
    for (size_t back = 1; back <= 3 && back <= s.size(); ++back) {
        const auto c = static_cast<uint8_t>(s[s.size() - back]);
        if ((c & 0xC0u) == 0x80u) continue;
        const size_t need = c >= 0xF0u && c <= 0xF4u ? 4 : c >= 0xE0u && c < 0xF0u ? 3 : c >= 0xC2u && c < 0xE0u ? 2 : 1;
        return need > back ? back : 0;
    }
    return 0;
}

// Index just past the string literal starting at s[i] == '"', or npos.
size_t string_end(std::string_view s, size_t i) {
    for (++i; i < s.size(); ++i) {
        if (s[i] == '\\') ++i;
        else if (s[i] == '"') return i + 1;
    }
    return std::string_view::npos;
}

// Members of canonical JSON object text, as (decoded key, value text).
bool object_members(std::string_view obj, std::vector<std::pair<std::string, std::string_view>>& out) {
    out.clear();
    if (obj.size() < 2 || obj.front() != '{') return false;
    size_t i = 1;
    while (i < obj.size() && obj[i] == '"') {
        const size_t key_end = string_end(obj, i);
        if (key_end == std::string_view::npos) return false;
        const auto key = json::parse(obj.substr(i, key_end - i));
        if (!key.ok || !key.value.is_string()) return false;
        const size_t start = key_end + 2;  // ": "
        size_t j = start;
        for (int depth = 0; j < obj.size();) {
            const char c = obj[j];
            if (c == '"') {
                j = string_end(obj, j);
                if (j == std::string_view::npos) return false;
                continue;
            }
            if (depth == 0 && (c == ',' || c == '}')) break;
            if (c == '{' || c == '[') ++depth;
            if (c == '}' || c == ']') --depth;
            ++j;
        }
        if (j >= obj.size()) return false;
        out.emplace_back(key.value.as_string(), obj.substr(start, j - start));
        if (obj[j] == '}') return true;
        i = j + 2;  // ", "
    }
    return i < obj.size() && obj[i] == '}';
}

}  // namespace

bool mistral_canonical_json(std::string_view raw, std::string& out) {
    out.clear();
    if (!json::parse(raw).ok) return false;
    out.reserve(raw.size() + raw.size() / 8);
    for (size_t i = 0; i < raw.size();) {
        const char c = raw[i];
        if (c == '"') {
            const size_t end = string_end(raw, i);
            if (end == std::string_view::npos) return false;
            const std::string_view lit = raw.substr(i, end - i);
            if (lit.find('\\') == std::string_view::npos) {
                out += lit;
            } else {
                const auto s = json::parse(lit);
                if (!s.ok || !s.value.is_string()) return false;
                out += tokenizer::json_quote(s.value.as_string());
            }
            i = end;
            continue;
        }
        if (!is_ws(c)) {
            out.push_back(c);
            if (c == ',' || c == ':') out.push_back(' ');
        }
        ++i;
    }
    return true;
}

bool mistral_tool_json(std::string_view raw_openai_tool, std::string& out) {
    out.clear();
    std::string canonical;
    std::vector<std::pair<std::string, std::string_view>> members;
    if (!mistral_canonical_json(raw_openai_tool, canonical) || !object_members(canonical, members)) return false;

    std::string_view function;
    for (const auto& [k, v] : members) {
        if (k == "type" && v != "\"function\"") return false;
        if (k == "function") function = v;
    }
    std::vector<std::pair<std::string, std::string_view>> fields;
    if (!object_members(function, fields)) return false;

    std::string_view name;
    std::string_view description = "\"\"";
    std::string_view parameters = "{}";
    for (const auto& [k, v] : fields) {
        if (k == "name") name = v;
        if (k == "description" && v != "null") description = v;
        if (k == "parameters" && v != "null") parameters = v;
    }
    if (name.size() <= 2 || name.front() != '"' || description.front() != '"' || parameters.front() != '{') return false;

    out.append("{\"type\": \"function\", \"function\": {\"name\": ").append(name);
    out.append(", \"description\": ").append(description);
    out.append(", \"parameters\": ").append(parameters).append("}}");
    return true;
}

// ---------------------------------------------------------------------------------------------------------
// MistralToolCallParser

MistralToolCallParser::MistralToolCallParser(const tokenizer::ChatFormatSpec& format) : fmt_(format) {
    EXTENSA_ASSERT(format.tool_syntax == tokenizer::ToolSyntax::MistralTekken);
}

void MistralToolCallParser::on_token(int32_t id, std::string_view piece, std::vector<MistralStreamEvent>& out) {
    if (id < fmt_.num_leading_specials) on_control(id, out);
    else on_text(piece, out);
}

void MistralToolCallParser::on_control(int32_t id, std::vector<MistralStreamEvent>& out) {
    flush_partial_char(out);
    if (id == fmt_.tool_open_id) {
        end_tool(out);
        name_.clear();
        call_id_.clear();
        state_ = State::ToolName;
    } else if (id == fmt_.think_open_id) {
        end_tool(out);
        state_ = State::Reasoning;
    } else if (id == fmt_.think_close_id || id == fmt_.turn_end_id) {
        end_tool(out);
        state_ = State::Content;
    } else if (id == fmt_.tool_call_id_id && state_ == State::ToolName) {
        state_ = State::ToolCallId;
    } else if (id == fmt_.tool_args_id && (state_ == State::ToolName || state_ == State::ToolCallId)) {
        MistralToolCall call;
        call.name = trim(name_);
        call.call_id = trim(call_id_);
        if (call.name.empty()) {
            all_valid_ = false;
            state_ = State::Content;
            return;
        }
        MistralStreamEvent ev;
        ev.kind = MistralStreamEvent::Kind::ToolStart;
        ev.index = calls_.size();
        ev.name = call.name;
        ev.call_id = call.call_id;
        out.push_back(std::move(ev));
        calls_.push_back(std::move(call));
        brace_depth_ = 0;
        in_string_ = escaped_ = not_object_ = false;
        state_ = State::ToolArgs;
    } else if (state_ == State::ToolName || state_ == State::ToolCallId || state_ == State::ToolArgs) {
        // Any other control token inside a call is malformed output.
        end_tool(out);
        state_ = State::Content;
    }
}

void MistralToolCallParser::on_text(std::string_view bytes, std::vector<MistralStreamEvent>& out) {
    std::string joined;
    if (!partial_char_.empty()) {
        joined = std::move(partial_char_);
        partial_char_.clear();
        joined += bytes;
        bytes = joined;
    }
    const size_t tail = incomplete_utf8_tail(bytes);
    partial_char_.assign(bytes.substr(bytes.size() - tail));
    consume(bytes.substr(0, bytes.size() - tail), out);
}

void MistralToolCallParser::finish(std::vector<MistralStreamEvent>& out) {
    flush_partial_char(out);
    end_tool(out);
    state_ = State::Content;
}

void MistralToolCallParser::flush_partial_char(std::vector<MistralStreamEvent>& out) {
    if (partial_char_.empty()) return;
    partial_char_.clear();
    consume(kReplacementChar, out);
}

void MistralToolCallParser::consume(std::string_view text, std::vector<MistralStreamEvent>& out) {
    if (text.empty()) return;
    switch (state_) {
        case State::ToolName: name_ += text; return;
        case State::ToolCallId: call_id_ += text; return;
        case State::ToolArgs: consume_args(text, out); return;
        case State::AfterTool:
            while (!text.empty() && is_ws(text.front())) text.remove_prefix(1);
            if (text.empty()) return;
            state_ = State::Content;
            break;
        case State::Content:
        case State::Reasoning: break;
    }
    MistralStreamEvent ev;
    ev.kind = state_ == State::Reasoning ? MistralStreamEvent::Kind::ReasoningDelta
                                         : MistralStreamEvent::Kind::ContentDelta;
    ev.text = text;
    out.push_back(std::move(ev));
}

void MistralToolCallParser::consume_args(std::string_view text, std::vector<MistralStreamEvent>& out) {
    std::string& args = calls_.back().arguments_json;
    if (args.empty()) {
        while (!text.empty() && is_ws(text.front())) text.remove_prefix(1);
        if (text.empty()) return;
        not_object_ = text.front() != '{';
    }
    size_t used = text.size();
    bool closed = false;
    if (!not_object_) {
        for (size_t i = 0; i < text.size(); ++i) {
            const char c = text[i];
            if (in_string_) {
                if (escaped_) escaped_ = false;
                else if (c == '\\') escaped_ = true;
                else if (c == '"') in_string_ = false;
            } else if (c == '"') {
                in_string_ = true;
            } else if (c == '{') {
                ++brace_depth_;
            } else if (c == '}' && --brace_depth_ == 0) {
                used = i + 1;
                closed = true;
                break;
            }
        }
    }
    args += text.substr(0, used);
    MistralStreamEvent ev;
    ev.kind = MistralStreamEvent::Kind::ArgsDelta;
    ev.index = calls_.size() - 1;
    ev.text = text.substr(0, used);
    out.push_back(std::move(ev));
    if (closed) {
        end_tool(out);
        consume(text.substr(used), out);
    }
}

void MistralToolCallParser::end_tool(std::vector<MistralStreamEvent>& out) {
    if (state_ == State::ToolName || state_ == State::ToolCallId) {
        all_valid_ = false;  // no [ARGS]: nothing was announced, so there is nothing to close
        return;
    }
    if (state_ != State::ToolArgs) return;
    MistralToolCall& call = calls_.back();
    const auto parsed = json::parse(call.arguments_json);
    call.valid = parsed.ok && parsed.value.is_object();
    all_valid_ = all_valid_ && call.valid;
    MistralStreamEvent ev;
    ev.kind = MistralStreamEvent::Kind::ToolEnd;
    ev.index = calls_.size() - 1;
    ev.valid = call.valid;
    out.push_back(std::move(ev));
    state_ = State::AfterTool;
}

std::vector<MistralStreamEvent> parse_mistral_turn(const tokenizer::TiktokenTokenizer& tok,
                                                   const std::vector<int32_t>& ids,
                                                   MistralToolCallParser& parser) {
    std::vector<MistralStreamEvent> out;
    for (const int32_t id : ids) parser.on_token(id, tok.decode_token(id), out);
    parser.finish(out);
    return out;
}

// ---------------------------------------------------------------------------------------------------------
// MistralToolChoicePrefix

MistralToolChoicePrefix::MistralToolChoicePrefix(ToolChoiceSpec spec,
                                                 const tokenizer::TiktokenTokenizer& tok,
                                                 bool allow_thinking)
    : spec_(std::move(spec)), tok_(&tok), fmt_(tok.chat_format()), allow_thinking_(allow_thinking) {
    EXTENSA_ASSERT(fmt_.tool_syntax == tokenizer::ToolSyntax::MistralTekken);
    if (spec_.mode == ToolChoiceMode::Named) names_.push_back(spec_.forced_name);
    if (spec_.mode == ToolChoiceMode::Required) names_ = spec_.allowed_names;
    std::erase(names_, std::string{});
    if (!names_.empty()) state_.phase = Phase::Start;
}

bool MistralToolChoicePrefix::is_token_allowed(const State& st, int32_t id) const {
    if (id < 0 || static_cast<uint32_t>(id) >= tok_->vocab_size()) return false;
    switch (st.phase) {
        case Phase::Start: return id == fmt_.tool_open_id || (allow_thinking_ && id == fmt_.think_open_id);
        case Phase::Thinking: return id != fmt_.turn_end_id && id != fmt_.tool_open_id;
        case Phase::Open: return id == fmt_.tool_open_id;
        case Phase::Name: {
            if (id == fmt_.tool_args_id) return std::find(names_.begin(), names_.end(), st.name) != names_.end();
            if (id < fmt_.num_leading_specials) return false;
            const std::string piece = tok_->decode_token(id);
            return !piece.empty() && std::any_of(names_.begin(), names_.end(), [&](const std::string& n) {
                return n.starts_with(st.name) && std::string_view(n).substr(st.name.size()).starts_with(piece);
            });
        }
        case Phase::Free: break;
    }
    return id != fmt_.tool_open_id ||
           !(spec_.mode == ToolChoiceMode::None || (spec_.disable_parallel && st.saw_tool));
}

bool MistralToolChoicePrefix::advance(State& st, int32_t id) const {
    if (!is_token_allowed(st, id)) return false;
    if (id == fmt_.tool_open_id) st.saw_tool = true;
    switch (st.phase) {
        case Phase::Start:
        case Phase::Open: st.phase = id == fmt_.tool_open_id ? Phase::Name : Phase::Thinking; break;
        case Phase::Thinking:
            if (id == fmt_.think_close_id) st.phase = Phase::Open;
            break;
        case Phase::Name:
            if (id == fmt_.tool_args_id) {
                st.phase = Phase::Free;
                st.name.clear();
            } else {
                st.name += tok_->decode_token(id);
            }
            break;
        case Phase::Free: break;
    }
    return true;
}

std::vector<int32_t> MistralToolChoicePrefix::forced_tokens(const State& st, uint32_t max_k) const {
    std::vector<int32_t> out;
    const bool open_next = st.phase == Phase::Open || (st.phase == Phase::Start && !allow_thinking_);
    if (!open_next && st.phase != Phase::Name) return out;
    if (open_next) out.push_back(fmt_.tool_open_id);

    const std::string* only = nullptr;
    size_t matches = 0;
    for (const auto& n : names_) {
        if (!n.starts_with(st.name) || (only != nullptr && *only == n)) continue;
        only = &n;
        ++matches;
    }
    if (matches == 1) {
        const auto rest = tok_->encode(std::string_view(*only).substr(st.name.size()), /*allow_special=*/false);
        out.insert(out.end(), rest.begin(), rest.end());
        out.push_back(fmt_.tool_args_id);
    }
    if (out.size() > max_k) out.resize(max_k);
    return out;
}

int32_t MistralToolChoicePrefix::select_best_allowed(const State& st, const float* logits, uint32_t vocab_size) const {
    if (logits == nullptr) return -1;
    int32_t best = -1;
    float best_v = -std::numeric_limits<float>::infinity();
    const uint32_t limit = std::min(vocab_size, tok_->vocab_size());
    for (uint32_t i = 0; i < limit; ++i) {
        if ((best < 0 || logits[i] > best_v) && is_token_allowed(st, static_cast<int32_t>(i))) {
            best = static_cast<int32_t>(i);
            best_v = logits[i];
        }
    }
    return best;
}

}  // namespace extensa::server
