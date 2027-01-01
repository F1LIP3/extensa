// Internal shared types and cross-TU declarations for the Extensa HTTP/1.1 + SSE server.
#pragma once

#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace extensa::server {

// Fused non-speculative decode step: forward `token` + sample the next token in one engine call (Qwen4:
// forward_token_and_sample, which keeps greedy lm_head argmax inside the B=1 CUDA graph). ServeEngine has no
// slot for it, so main.cpp registers it per bound engine ctx; run_generation() falls back to
// forward_token() + sample_next() for any other engine.
using DecodeStepFn = bool (*)(void* ctx, int32_t token, const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens, int32_t& out_token, std::string& err,
                              const JsonGrammarRunner* grammar, ToolChoiceRunner* tool_choice);
void set_decode_step_hook(const void* ctx, DecodeStepFn fn);

// Bounded queue capacities shared by the IO accept loop and GPU work queue (http_server.cpp) and
// exposed via /metrics capabilities so the dashboard can render capacity-aware saturation.
inline constexpr size_t kMaxQueuedConnections = 64;
inline constexpr size_t kMaxQueuedBodyBytes = 128ull << 20;  // Aggregate queued body cap (prevents 64x32 MiB DoS)

namespace detail {

// Server lifecycle state and monotonic request counter (owned by http_server.cpp).
std::atomic<bool>& server_stop_flag();
uint64_t next_request_seq();
uint64_t total_requests_count();
void note_wake_failure(const std::string& err);
uint64_t wake_failures_count();
std::string last_wake_error();

// UTF-8, JSON, and string utilities (http_server_parse.cpp).
std::string sanitize_utf8_for_json(std::string_view s);
std::string json_escape(std::string_view s);
std::string drain_valid_utf8(std::string& buf);
std::string trim_ws(std::string_view sv);
bool has_configured_auth(const ServerConfig& cfg);

// A cold streaming request may have committed HTTP 200 before request validation.
struct InferenceSocket {
    socket_t fd;
    bool sse_open{false};
    bool responses{false};
    operator socket_t() const { return fd; }
};

// HTTP/1.1 & SSE wire framing (http_server_parse.cpp).
bool send_str(socket_t fd, std::string_view s);
void send_json_response(socket_t fd, int status, const char* status_text, const std::string& body,
                        std::string_view cors_origin = {});
void send_html_response(socket_t fd, int status, const char* status_text, std::string_view body,
                        std::string_view cors_origin = {});
void send_error_response(socket_t fd,
                         bool anthropic_format,
                         int status,
                         const char* status_text,
                         std::string_view err_type,
                         std::string_view msg,
                         std::string_view cors_origin);
void send_error_response(InferenceSocket client,
                         bool anthropic,
                         int status,
                         const char* status_text,
                         std::string_view type,
                         std::string_view msg,
                         std::string_view cors_origin);
std::string sse_response_headers(std::string_view cors_origin);
bool send_chunked_frame(socket_t fd, std::string_view payload);
bool send_chunked_eof(socket_t fd);
bool send_sse_chunk(socket_t fd, const std::string& json_payload);
bool send_sse_done(socket_t fd);

bool parse_data_uri_base64_raw(std::string_view uri,
                               std::string& out_mime,
                               std::vector<uint8_t>& out_bytes,
                               std::string& err);

// Generation core, SSE keepalive, and metrics snapshot (http_server_sse.cpp).
struct GenerationParams {
    std::string req_id;
    std::vector<tokenizer::ChatMessage> messages;
    std::vector<RawImagePayload> images;
    tokenizer::ChatOptions chat_opts;
    ToolParamSchemas tool_schemas;
    bool tools_enabled{false};
    bool is_anthropic_messages{false};
    uint32_t max_tokens{4096};
    SamplingParams sampling;
    std::vector<std::string> stop_sequences;
    std::unique_ptr<JsonGrammarRunner> grammar_runner;
    std::unique_ptr<ToolChoiceRunner> tool_choice_runner;
};

struct GenerationCallbacks {
    // Streaming only: commits the 200 + text/event-stream headers once the prompt is valid, before prefill.
    // After it returns true every failure must be reported in-band as a terminal SSE event.
    std::function<bool()> on_stream_open;
    uint32_t keepalive_ms{0};  // keepalive comment period during prefill after on_stream_open; 0 = off
    std::function<bool(uint32_t prompt_tokens, uint32_t cached_tokens)> on_prefill_done;
    std::function<bool(bool is_reasoning, std::string_view text)> on_text_delta;
    std::function<bool(const ToolStreamEvent& ev)> on_tool_event;
};

struct PendingThinkCompact {
    std::vector<int32_t> base_tokens;
    std::string raw_content;
    std::vector<ParsedToolCall> raw_tool_calls;
    uint32_t think_tokens{0};
};

struct GenerationResult : GenerationStatus {
    uint32_t prompt_tokens{0};
    uint32_t cached_tokens{0};
    uint32_t completion_tokens{0};
    uint32_t reasoning_tokens{0};
    double prefill_sec{0.0};
    double decode_sec{0.0};
    uint64_t spec_rounds{0};
    uint64_t spec_accepted{0};
    std::string full_reasoning;
    std::string full_content;
    std::vector<ParsedToolCall> tool_calls;
    std::string matched_stop_sequence;
    bool has_matched_stop{false};
    bool prompt_invalid{false};
    std::string err;
    std::optional<PendingThinkCompact> pending_compact;
};

struct MetricsSnapshot {
    int status{200};
    const char* reason{"OK"};
    std::string body;
    std::string models;
};

// Only the GPU owner formats snapshots or touches engine state. Readers hold a
// reference through send, so slow clients cannot block the next publication.
struct Metrics {
    const ServerHooks& hooks;
    const ServerConfig& cfg;
    std::atomic<std::shared_ptr<const MetricsSnapshot>> snapshot{};
    std::atomic<size_t> io_queue_depth{0};
    std::atomic<size_t> gpu_queue_depth{0};
    double hit_ratio{-1};
    ServeEngineStats stats{};
    uint64_t previous_evictions{0};
    std::chrono::steady_clock::time_point next_update{};

    void publish(bool sleep_failed = false);
};

// Sends SSE comment keepalives while prefill or cold load blocks the GPU owner thread, so clients and
// proxies with idle timeouts do not drop a long stream. The worker is the only socket writer until
// finish() joins it; its mutex also serializes the owner's disconnect probes (the Windows probe toggles
// FIONBIO), so two threads never touch the fd at once. A failed keepalive send reports the client as gone.
class SseKeepalive {
public:
    SseKeepalive(socket_t fd, uint32_t interval_ms);
    SseKeepalive(const SseKeepalive&) = delete;
    SseKeepalive& operator=(const SseKeepalive&) = delete;
    ~SseKeepalive();

    bool finish();
    bool client_gone();

private:
    void run();

    socket_t fd_;
    std::chrono::milliseconds interval_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_{false};
    bool send_failed_{false};
    std::thread worker_;
};

uint64_t next_random_seed();
bool validate_request_images(std::vector<RawImagePayload>& images,
                             const ServeEngine& engine,
                             std::string& err);
bool parse_and_validate_openai_sampling(const json::Value& root,
                                        const ServerConfig& cfg,
                                        bool use_max_output_tokens_key,
                                        uint32_t& out_max_tokens,
                                        SamplingParams& out_sampling,
                                        std::string& err);
void run_generation(socket_t fd,
                    GenerationParams& params,
                    ServeEngine& engine,
                    const tokenizer::TiktokenTokenizer& tok,
                    const GenerationCallbacks& cb,
                    GenerationResult& res,
                    Metrics& metrics);

// Protocol route handlers (http_server_routes.cpp).
void handle_chat_completions(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact);
void handle_anthropic_count_tokens(socket_t fd,
                                   const std::string& body,
                                   const tokenizer::TiktokenTokenizer& tok,
                                   const ServerConfig& cfg);
void handle_anthropic_messages(InferenceSocket fd,
                               const std::string& body,
                               ServeEngine& engine,
                               const tokenizer::TiktokenTokenizer& tok,
                               const ServerConfig& cfg,
                               bool& out_engine_dirty,
                               Metrics& metrics,
                               std::optional<PendingThinkCompact>& out_pending_compact);
void handle_openai_responses(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact);

}  // namespace detail
}  // namespace extensa::server
