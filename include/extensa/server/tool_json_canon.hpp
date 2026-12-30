#pragma once

// Semantic JSON tool-argument canonicalization & multi-protocol (OpenAI / Anthropic / Gemini)
// turn-continuation (`msg-continue`) + rolling 8-turn `radix-turn-rewind` tracker.

#include "extensa/server/tool_calling.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::server {

// Canonicalize JSON text with recursively sorted object keys and compact RFC 8259 separators.
// Empty, whitespace-only, or "null" inputs normalize to "{}".
// Returns false on malformed non-empty JSON.
bool canonicalize_tool_json(std::string_view raw, std::string& out);

// Structural JSON equality for tool-call arguments & tool schemas:
// - Key-order and whitespace invariant across nested objects.
// - Treats "", whitespace-only, "null", and "{}" as semantically equal empty argument objects.
// - Treats mathematically equal int/double numbers (e.g. 1 and 1.0) as equal.
// - Falls back to trimmed string equality when either input is not valid JSON.
bool semantic_json_args_equal(std::string_view a, std::string_view b);

// Render a Tekken v15 stripped assistant turn suffix (no [THINK] block):
//   trimmed_content + ([TOOL_CALLS] name [ARGS] args)* + </s>
// Concatenating Turn-k's Tekken prompt with this suffix matches Turn-(k+1)'s stripped history verbatim.
std::vector<int32_t> encode_tekken_stripped_assistant_suffix(const tokenizer::TiktokenTokenizer& tok,
                                                             const tokenizer::ChatMessage& assistant_msg);

enum class ContinuationKind : uint8_t {
    None = 0,
    MsgContinue,
    TurnRewind,
};

const char* continuation_kind_name(ContinuationKind kind) noexcept;

struct ConversationTurnSnapshot {
    std::string protocol;  // "openai", "responses", "anthropic", "gemini"
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<std::string> tools_canonical;
    std::string effort;  // normalized reasoning_effort
    bool tools_enabled{false};
    bool preserve_thinking{true};
    uint32_t pre_gen_pos{0};
    uint32_t post_gen_pos{0};
    uint32_t sys_prefix_hint{0};
    std::vector<uint32_t> priority_ckpt_hints;  // Anthropic cache_control breakpoints within [0..pre_gen_pos)
    std::vector<int32_t> prompt_tokens;     // exact tokens [0..pre_gen_pos)
    std::vector<int32_t> generated_tokens;  // non-EOS generated tokens
    std::string emitted_content;
    std::string emitted_reasoning;
    std::vector<ParsedToolCall> emitted_tool_calls;
    bool hit_eos{false};  // strictly required for MsgContinue (never continue cancelled/truncated turns!)
    bool generated_includes_turn_end{false};  // true after idle <think>-strip compaction (suffix includes EOT/EOS)
    bool compacted_stripped_reasoning{false};
};

struct ContinuationMatch {
    ContinuationKind kind{ContinuationKind::None};
    uint32_t matched_prefix_tokens{0};
    uint32_t rewind_pos{0};
    size_t snapshot_index{0};
    uint32_t sys_prefix_hint{0};
    std::vector<int32_t> prompt_ids;
    std::vector<uint32_t> extra_ckpt_hints;
    std::vector<uint32_t> priority_ckpt_hints;
};

// Protocol-agnostic rolling 8-turn continuation & rewind tracker shared across OpenAI, Anthropic & Gemini.
class TurnContinuationTracker {
public:
    static constexpr size_t kMaxSnapshots = 8u;

    void clear();
    size_t size() const { return snapshots_.size(); }
    bool empty() const { return snapshots_.empty(); }

    uint64_t msg_continue_hits() const { return msg_continue_hits_; }
    uint64_t turn_rewind_hits() const { return turn_rewind_hits_; }
    ContinuationKind last_kind() const { return last_kind_; }

    // Record a completed generation turn into the rolling 8-turn ring.
    void record_turn(ConversationTurnSnapshot snap);

    // Synchronize the latest matching snapshot after idle <think>/[THINK] compaction replaces the
    // live engine prefix with `base_tokens + suffix_tokens` (where `suffix_tokens` already ends with EOT/EOS).
    void on_idle_compacted(const std::vector<int32_t>& base_tokens,
                           const std::vector<int32_t>& suffix_tokens);

    // Attempt `msg-continue` (100% live prefix hit despite stripped thinking or reordered tool JSON args)
    // or rolling 8-turn `radix-turn-rewind` (surviving harness tool rewrites / edits of the last 1..8 turns).
    // Returns ContinuationMatch with kind == None if no safe continuation/rewind applies.
    ContinuationMatch match_and_build(const std::vector<tokenizer::ChatMessage>& incoming_msgs,
                                      const tokenizer::ChatOptions& incoming_opts,
                                      bool tools_enabled,
                                      const tokenizer::TiktokenTokenizer& tok);

    // Non-mutating lookup variant for diagnostics / unit tests.
    ContinuationMatch preview_match(const std::vector<tokenizer::ChatMessage>& incoming_msgs,
                                    const tokenizer::ChatOptions& incoming_opts,
                                    bool tools_enabled,
                                    const tokenizer::TiktokenTokenizer& tok) const;

private:
    std::deque<ConversationTurnSnapshot> snapshots_;
    uint64_t msg_continue_hits_{0};
    uint64_t turn_rewind_hits_{0};
    ContinuationKind last_kind_{ContinuationKind::None};
};

}  // namespace extensa::server
