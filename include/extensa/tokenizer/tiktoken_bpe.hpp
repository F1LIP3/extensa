#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tokenizer {

enum class TokenizerKind : uint8_t {
    Qwen4Tiktoken = 0,  // tiktoken.model + tokenizer_config.json
    MistralTekken = 1,  // tekken.json v15 (n4-v6)
};

enum class ToolSyntax : uint8_t {
    QwenXml = 0,        // <tool_call>\n<function=name>\n<parameter=k>...</tool_call>
    MistralTekken = 1,  // [TOOL_CALLS]name[ARGS]{json}, no closing token
};

// Control-token IDs of the loaded chat format, resolved once in load(). Absent tokens are -1.
// Plain data: decode loops compare integers and never look up strings.
struct ChatFormatSpec {
    ToolSyntax tool_syntax{ToolSyntax::QwenXml};
    int32_t turn_end_id{-1};      // <|im_end|> or </s>
    int32_t think_open_id{-1};
    int32_t think_close_id{-1};
    int32_t tool_open_id{-1};     // <tool_call> or [TOOL_CALLS]
    int32_t tool_close_id{-1};    // </tool_call>; -1 for Tekken
    int32_t tool_args_id{-1};     // [ARGS]; Tekken only
    int32_t tool_call_id_id{-1};  // [CALL_ID]; Tekken only
    int32_t image_id{-1};         // <|image_pad|> or [IMG]
    // Every ID below this is special (Tekken: 1000). 0 when specials are not a leading ID range (Qwen4).
    int32_t num_leading_specials{0};
    // Qwen4's template re-renders past turns without thinking; Tekken must keep them verbatim.
    bool supports_idle_think_compact{true};
};

struct ToolCall {
    std::string name;
    // (key, value text) in call order; strings are unquoted, other values are JSON text.
    std::vector<std::pair<std::string, std::string>> args;
    std::string id{};       // optional call ID for matching tool responses
    bool has_id{false};
    // Tekken only: the `arguments` JSON object text, rendered verbatim (key order and spacing kept).
    // When empty, the object is rebuilt from `args`, which cannot tell the string "1" from the number 1.
    std::string raw_arguments{};
};

struct ContentPart {
    enum class Kind : uint8_t { Text = 0, Image = 1 };
    Kind kind{Kind::Text};
    std::string text;
};

struct ChatMessage {
    std::string role;               // "system", "developer", "user", "assistant", "tool"
    std::string content;
    std::string reasoning_content;  // optional assistant thinking
    std::vector<ToolCall> tool_calls{};  // assistant turns only
    std::string tool_call_id{};     // tool turns only: matches assistant tool_calls[].id
    bool has_tool_call_id{false};
    std::vector<ContentPart> parts{};    // optional ordered multimodal parts (overrides `content` when non-empty)
    bool cache_breakpoint{false};   // optional Anthropic cache_control breakpoint hint
};

// The one reasoning-effort table shared by the CLI and both HTTP protocols. Returns the canonical level
// ("off", "minimal", "low", "medium", "high", "xhigh"; case-insensitive, surrounding whitespace ignored,
// aliases none|disabled -> off and max -> xhigh) or a numeric effort in [0, 1] (printed with %.6g;
// 0 -> "off"). Returns "" for an unknown value so callers can reject or fall back.
// Model-specific collapsing happens only where a chat template is emitted (see the helper below).
std::string normalize_reasoning_effort(std::string_view raw);

// Qwen4's template knows four levels: off, low (minimal, numeric < 0.5), high (medium, numeric < 0.95)
// and xhigh. Unknown values render as "high", the ChatOptions default.
std::string qwen4_template_effort(std::string_view effort);

// Tekken v15 [MODEL_SETTINGS] accepts only low, high and max: off and minimal render as low
// (true "off" thinking suppression is enforced at token 0 in generation_runner), medium as high,
// xhigh as max; numeric < 0.5 is low, < 0.95 high, else max. Unknown values render as "high".
std::string mistral5_template_effort(std::string_view effort);

// JSON string literal for `s`, escaped as Python's json.dumps(s, ensure_ascii=False) does.
std::string json_quote(std::string_view s);

struct ChatOptions {
    // Any spelling normalize_reasoning_effort accepts; the template collapses it to the model's levels.
    std::string reasoning_effort{"high"};
    bool add_generation_prompt{true};
    bool preserve_thinking{true};
    // One JSON object per tool, as {"type": "function", "function": {...}} with Python json.dumps spacing.
    // For Tekken, build each with server::mistral_tool_json(), which also fixes the key set and order.
    std::vector<std::string> tools;
};

// Native C++20 tiktoken BPE tokenizer with PCRE2-JIT Unicode pre-tokenization.
// Auto-detects a Mistral (`tekken.json`) or Qwen4 (`tiktoken.model`) checkpoint and renders its exact
// anti-injection chat protocol.
class TiktokenTokenizer {
public:
    TiktokenTokenizer() = default;
    ~TiktokenTokenizer();

    TiktokenTokenizer(const TiktokenTokenizer&) = delete;
    TiktokenTokenizer& operator=(const TiktokenTokenizer&) = delete;

    bool load(const std::string& model_dir, std::string& err);

    // Encode raw text. When allow_special=false (user/assistant data), special token
    // substrings are tokenized as ordinary bytes (anti-injection!).
    std::vector<int32_t> encode(std::string_view text, bool allow_special = false) const;

    // Exact chat framing of the loaded checkpoint (Qwen4 or Mistral 5).
    // If `out_turn_boundaries` is non-null, appends token offsets after system/tools and each turn in a single O(T) pass.
    // If `out_priority_boundaries` is non-null, appends token offsets for explicit cache_control breakpoints.
    std::vector<int32_t> encode_chat(const std::vector<ChatMessage>& messages,
                                     const ChatOptions& opts = {},
                                     std::vector<uint32_t>* out_turn_boundaries = nullptr,
                                     std::vector<uint32_t>* out_priority_boundaries = nullptr) const;

    // Qwen4-only: encode the post-<think> stripped assistant tail matching encode_chat() Turn-2 format:
    // `</think>` + trimmed content + serialized tool_calls + `<|im_end|>\n`.
    // Concatenating Turn-1's generation prompt (ending in `<|im_start|>assistant\n<think>`) with this
    // suffix is token-for-token identical to Turn-2's assistant message when reasoning is omitted.
    std::vector<int32_t> encode_qwen4_stripped_assistant_suffix(const ChatMessage& assistant_msg) const;

    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_bytes_.size()); }
    int32_t special_id(std::string_view tok) const;
    TokenizerKind kind() const { return kind_; }
    const ChatFormatSpec& chat_format() const { return chat_format_; }
    int32_t bos_token_id() const { return bos_token_id_; }  // -1 for Qwen4, which has none
    int32_t eos_token_id() const { return eos_token_id_; }
    int32_t eot_token_id() const { return eot_token_id_; }

private:
    struct TransparentStrHash {
        using is_transparent = void;
        size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
        size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
    };
    struct TransparentStrEq {
        using is_transparent = void;
        bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
    };

    bool load_qwen4(const std::string& model_dir, std::string& err);
    bool load_tekken(const std::string& path, std::string& pattern, std::string& err);
    bool compile_pattern(const char* pattern, std::string& err);
    void free_patterns();
    void bpe_encode_piece_chunk(std::string_view piece, std::vector<int32_t>& out) const;
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    size_t encode_digit_run(std::string_view text, size_t pos, std::vector<int32_t>& out) const;
    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;
    void append_qwen4_assistant_tail(const ChatMessage& m,
                                     bool include_reasoning,
                                     std::vector<int32_t>& ids) const;
    std::vector<int32_t> encode_chat_qwen4(const std::vector<ChatMessage>& messages,
                                           const ChatOptions& opts,
                                           std::vector<uint32_t>* out_turn_boundaries,
                                           std::vector<uint32_t>* out_priority_boundaries) const;

    // Mistral 5 (Tekken v15) framing, token-identical to mistral-common's InstructTokenizerV15.
    std::vector<int32_t> encode_chat_mistral5(const std::vector<ChatMessage>& messages,
                                              const ChatOptions& opts,
                                              std::vector<uint32_t>* out_turn_boundaries,
                                              std::vector<uint32_t>* out_priority_boundaries) const;

    TokenizerKind kind_{TokenizerKind::Qwen4Tiktoken};
    ChatFormatSpec chat_format_{};
    int32_t bos_token_id_{-1};
    int32_t eos_token_id_{248046};
    int32_t eot_token_id_{248044};
    std::vector<std::string> id_to_bytes_;
    std::unordered_map<std::string, int32_t, TransparentStrHash, TransparentStrEq> bytes_to_id_;
    std::unordered_map<std::string, int32_t, TransparentStrHash, TransparentStrEq> special_to_id_;
    std::vector<std::pair<std::string, int32_t>> specials_sorted_;  // longest-first
    void* pcre2_code_{nullptr};  // pcre2_code* (kept opaque in header)
    bool pcre2_jit_ok_{false};
    void* digit_run_code_{nullptr};  // Tekken only: `\p{N}+`, see encode_digit_run()
};

// Source-compatible alias for Qwen4 callers.
using Qwen4Tokenizer = TiktokenTokenizer;

}  // namespace extensa::tokenizer
