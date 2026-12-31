#pragma once

// Internal OpenAI HTTP handlers (/v1/models, /v1/chat/completions, /v1/responses).

#include "generation_runner.hpp"

#include <optional>
#include <string>

namespace extensa::server {

std::string format_openai_models_json(const ServerConfig& cfg, const std::string& capabilities);

void handle_openai_models(socket_t fd, const Metrics& metrics, const ServerConfig& cfg);

void handle_openai_tokenize(socket_t fd,
                            const std::string& body,
                            const tokenizer::TiktokenTokenizer& tok,
                            const ServerConfig& cfg);

void handle_chat_completions(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact,
                             TurnContinuationTracker* tracker = nullptr);

void handle_openai_responses(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact,
                             TurnContinuationTracker* tracker = nullptr);

}  // namespace extensa::server
