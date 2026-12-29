#pragma once
// Mistral 5 (Tekken v15) tool and reasoning protocol. Output grammar of an assistant turn:
//   ([THINK] text [/THINK])? text ([TOOL_CALLS] name ([CALL_ID] id)? [ARGS] {json})* </s>
// Prompts are rendered by TiktokenTokenizer::encode_chat().
#include "extensa/server/tool_choice.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::server {

// Rewrites JSON text as Python's json.dumps(..., ensure_ascii=False) spaces and escapes it, keeping key
// order and number spelling. Returns false on malformed input.
bool mistral_canonical_json(std::string_view raw, std::string& out);

// One OpenAI tool object ({"type": "function", "function": {...}}) in the exact form Tekken v15 trains on:
// only name, description and parameters, in that order, with defaults filled in. Use for ChatOptions::tools.
// Returns false when the tool is malformed or has no name.
bool mistral_tool_json(std::string_view raw_openai_tool, std::string& out);

struct MistralToolCall {
    std::string name;
    std::string call_id;         // empty unless the model emitted [CALL_ID]
    std::string arguments_json;  // exactly as generated, without surrounding whitespace
    bool valid{false};           // arguments are one complete JSON object
};

struct MistralStreamEvent {
    enum class Kind : uint8_t {
        ReasoningDelta,  // text
        ContentDelta,    // text
        ToolStart,       // index, name, call_id
        ArgsDelta,       // index, text
        ToolEnd,         // index, valid
    };
    Kind kind{Kind::ContentDelta};
    size_t index{0};
    std::string text;
    std::string name;
    std::string call_id;
    bool valid{false};
};

// Incremental parser for one generated assistant turn. Only control token IDs change its structure, so a
// literal "[TOOL_CALLS]" inside text or arguments is plain data. Text may be split at any byte; every
// emitted delta holds whole UTF-8 characters.
class MistralToolCallParser {
public:
    explicit MistralToolCallParser(const tokenizer::ChatFormatSpec& format);

    // `piece` is decode_token(id). It is ignored when `id` is a special token.
    void on_token(int32_t id, std::string_view piece, std::vector<MistralStreamEvent>& out);
    void on_control(int32_t id, std::vector<MistralStreamEvent>& out);
    void on_text(std::string_view bytes, std::vector<MistralStreamEvent>& out);

    // End of generation. A call cut off mid-arguments ends with valid = false.
    void finish(std::vector<MistralStreamEvent>& out);

    // Calls in order, including invalid ones; a call without [ARGS] is dropped and clears all_valid().
    const std::vector<MistralToolCall>& calls() const { return calls_; }
    bool all_valid() const { return all_valid_; }
    bool in_reasoning() const { return state_ == State::Reasoning; }
    // True right after a call's JSON object closes; with parallel calls disabled, generation can stop here.
    bool after_tool_call() const { return state_ == State::AfterTool; }

private:
    enum class State : uint8_t {
        Content = 0,
        Reasoning,
        ToolName,
        ToolCallId,
        ToolArgs,
        AfterTool,
    };

    void consume(std::string_view text, std::vector<MistralStreamEvent>& out);
    void consume_args(std::string_view text, std::vector<MistralStreamEvent>& out);
    void flush_partial_char(std::vector<MistralStreamEvent>& out);
    void end_tool(std::vector<MistralStreamEvent>& out);

    tokenizer::ChatFormatSpec fmt_;
    State state_{State::Content};
    bool all_valid_{true};
    std::string partial_char_;  // incomplete UTF-8 tail held back from the last chunk

    std::string name_;
    std::string call_id_;
    uint32_t brace_depth_{0};
    bool in_string_{false};
    bool escaped_{false};
    bool not_object_{false};  // arguments do not start with '{'
    std::vector<MistralToolCall> calls_;
};

// Parses a complete generated turn.
std::vector<MistralStreamEvent> parse_mistral_turn(const tokenizer::TiktokenTokenizer& tok,
                                                   const std::vector<int32_t>& ids,
                                                   MistralToolCallParser& parser);

// Token-level constraint for tool_choice: forces `[TOOL_CALLS]name[ARGS]`, then leaves decoding free.
// The model opens its own [THINK] block, so with `allow_thinking` one block may come first.
// Counterpart of ToolChoiceRunner, which forces Qwen4's XML prefix.
class MistralToolChoicePrefix {
public:
    enum class Phase : uint8_t {
        Start = 0,  // next is [THINK] (if allowed) or [TOOL_CALLS]
        Thinking,   // free until [/THINK]
        Open,       // next is [TOOL_CALLS]
        Name,       // spelling one of the allowed names, then [ARGS]
        Free,
    };
    struct State {
        Phase phase{Phase::Free};
        bool saw_tool{false};
        std::string name;  // bytes of the name so far
    };

    // `tok` must outlive this object and hold a Tekken vocabulary.
    MistralToolChoicePrefix(ToolChoiceSpec spec, const tokenizer::TiktokenTokenizer& tok, bool allow_thinking = true);

    const State& state() const { return state_; }
    bool is_constraining(const State& st) const { return st.phase != Phase::Free; }
    bool is_constraining() const { return is_constraining(state_); }

    bool is_token_allowed(const State& st, int32_t id) const;
    // Applies `id`; returns false and leaves `st` unchanged when it is not allowed.
    bool advance(State& st, int32_t id) const;
    bool accept(int32_t id) { return advance(state_, id); }

    // Up to `max_k` tokens that must come next, for use as free draft tokens.
    std::vector<int32_t> forced_tokens(const State& st, uint32_t max_k) const;
    std::vector<int32_t> forced_tokens(uint32_t max_k) const { return forced_tokens(state_, max_k); }

    // Highest-scoring allowed token, or -1.
    int32_t select_best_allowed(const State& st, const float* logits, uint32_t vocab_size) const;

private:
    ToolChoiceSpec spec_;
    const tokenizer::TiktokenTokenizer* tok_;
    tokenizer::ChatFormatSpec fmt_;
    bool allow_thinking_;
    std::vector<std::string> names_;
    State state_{};
};

}  // namespace extensa::server
