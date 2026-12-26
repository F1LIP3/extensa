// HTTP API endpoint handlers:
// - POST /v1/chat/completions (OpenAI Chat Completions)
// - POST /v1/messages/count_tokens (Anthropic token counter)
// - POST /v1/messages (Anthropic Messages)
// - POST /v1/responses (OpenAI Responses)

#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "http_server_internal.hpp"
#include "extensa/server/anthropic_protocol.hpp"

#include <ctime>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace extensa::server::detail {

void handle_chat_completions(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body", cfg.cors_origin);
        return;
    }
    const auto& root = parsed.value;
    const auto* msgs_val = root.get("messages");
    if (!msgs_val || !msgs_val->is_array() || msgs_val->as_array().empty()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "messages array is required", cfg.cors_origin);
        return;
    }

    auto json_id_to_string = [](const json::Value* v, std::string& out) -> bool {
        if (!v || v->is_null()) return false;
        if (v->is_string()) {
            out = v->as_string();
            return true;
        }
        if (v->is_int()) {
            out = std::to_string(v->as_i64());
            return true;
        }
        if (v->is_double()) {
            out = std::to_string(v->as_f64());
            return true;
        }
        return false;
    };

    GenerationParams gen;
    for (const auto& m : msgs_val->as_array()) {
        if (!m.is_object()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "each messages entry must be an object",
                                cfg.cors_origin);
            return;
        }
        tokenizer::ChatMessage cm;
        cm.role = m.get("role") ? m.get("role")->as_string_or("user") : "user";
        if (cm.role == "developer") cm.role = "system";
        if (const auto* c = m.get("content")) {
            if (c->is_string()) {
                cm.content = c->as_string();
            } else if (c->is_array()) {
                std::string img_err;
                if (!parse_openai_content_array_raw(*c, cm, gen.images, img_err)) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", img_err, cfg.cors_origin);
                    return;
                }
            }
        }
        if (const auto* rc = m.get("reasoning_content"); rc && rc->is_string()) {
            cm.reasoning_content = rc->as_string();
        } else if (const auto* r = m.get("reasoning"); r && r->is_string()) {
            cm.reasoning_content = r->as_string();
        }
        if (const auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->as_array()) {
                const auto* fn = tc.is_object() ? tc.get("function") : nullptr;
                const auto* name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                const auto* args = (fn && fn->is_object()) ? fn->get("arguments") : nullptr;
                const bool args_present = args && !args->is_null();
                tokenizer::ToolCall call;
                if (!name || !name->is_string() || (args_present && !args->is_string()) ||
                    !tool_call_prompt_args(args_present ? args->as_string() : std::string_view{}, call.args)) {
                    send_error_response(
                        fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                        "invalid tool_calls entry: function.name and a JSON-object string function.arguments are required",
                        cfg.cors_origin);
                    return;
                }
                call.name = name->as_string();
                call.has_id = json_id_to_string(tc.get("id"), call.id);
                cm.tool_calls.push_back(std::move(call));
            }
        }
        if (cm.role == "tool") {
            if (const auto* tcid = m.get("tool_call_id")) {
                cm.has_tool_call_id = json_id_to_string(tcid, cm.tool_call_id);
            } else if (const auto* legacy_id = m.get("id")) {
                cm.has_tool_call_id = json_id_to_string(legacy_id, cm.tool_call_id);
            }
        }
        gen.messages.push_back(std::move(cm));
    }

    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }

    const bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
    {
        std::string samp_err;
        if (!parse_and_validate_openai_sampling(root, cfg, /*use_max_output_tokens_key=*/false,
                                                gen.max_tokens, gen.sampling, samp_err)) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", samp_err, cfg.cors_origin);
            return;
        }
    }

    bool include_stream_usage = true;
    if (const auto* so = root.get("stream_options"); so && so->is_object()) {
        if (const auto* iu = so->get("include_usage")) {
            include_stream_usage = iu->as_bool(true);
        }
    }

    if (const auto* st = root.get("stop")) {
        if (st->is_string() && !st->as_string().empty()) {
            gen.stop_sequences.push_back(st->as_string());
        } else if (st->is_array()) {
            for (const auto& s : st->as_array()) {
                if (s.is_string() && !s.as_string().empty()) gen.stop_sequences.push_back(s.as_string());
            }
        }
    }

    gen.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(cfg.default_effort);
    if (gen.chat_opts.reasoning_effort.empty()) gen.chat_opts.reasoning_effort = "low";
    if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        if (auto e = tokenizer::normalize_reasoning_effort(re->as_string()); !e.empty()) {
            gen.chat_opts.reasoning_effort = std::move(e);
        }
    }
    if (const auto* ctk = root.get("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->get("enable_thinking"); et && !et->as_bool(true)) {
            gen.chat_opts.reasoning_effort = "off";
        }
    }

    // Parse OpenAI `tools`, `tool_choice` ("none"|"auto"|"required"|{"type":"function","function":{"name":...}}),
    // and `parallel_tool_calls`.
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tools must be an array", cfg.cors_origin);
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            bool ok = raw_top_level_array(body, "tools", raw) && raw.size() == tl->as_array().size();
            for (size_t i = 0; ok && i < raw.size(); ++i) {
                const auto& t = tl->as_array()[i];
                const auto* ty = t.is_object() ? t.get("type") : nullptr;
                const auto* fn = t.is_object() ? t.get("function") : nullptr;
                const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
                ok = ty && ty->is_string() && ty->as_string() == "function" &&
                     fn && fn->is_object() && fn_name && fn_name->is_string() && !fn_name->as_string().empty();
                if (ok) {
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
            if (!ok) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "each tools entry must be {\"type\":\"function\",\"function\":{\"name\":...}}",
                                    cfg.cors_origin);
                return;
            }
            parsed_tool_schemas = extract_tool_param_schemas(*tl);
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") {
                tc_spec.mode = ToolChoiceMode::Auto;
            } else if (cs == "none") {
                tc_spec.mode = ToolChoiceMode::None;
            } else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                        "invalid_request_error", "tool_choice \"required\" requires non-empty tools",
                                        cfg.cors_origin);
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error",
                                    "invalid tool_choice (expected \"none\", \"auto\", \"required\", or function object)",
                                    cfg.cors_origin);
                return;
            }
        } else if (choice->is_object()) {
            const auto* ty = choice->get("type");
            const auto* fn = choice->get("function");
            const auto* fn_name = (fn && fn->is_object()) ? fn->get("name") : nullptr;
            if (!ty || !ty->is_string() || ty->as_string() != "function" ||
                !fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}",
                    cfg.cors_origin);
                return;
            }
            if (declared_tool_names.empty() || declared_tool_set.find(fn_name->as_string()) == declared_tool_set.end()) {
                send_error_response(
                    fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                    "tool_choice function \"" + fn_name->as_string() + "\" is not present in tools",
                    cfg.cors_origin);
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = fn_name->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "tool_choice must be a string or object",
                                cfg.cors_origin);
            return;
        }
    }

    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && !ptc->is_null()) {
        if (!ptc->is_bool()) {
            send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                "invalid_request_error", "parallel_tool_calls must be a boolean",
                                cfg.cors_origin);
            return;
        }
        tc_spec.disable_parallel = !ptc->as_bool();
    }

    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }

    const bool forcing_tool =
        gen.tools_enabled && (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named);
    if (gen.tools_enabled && (forcing_tool || tc_spec.disable_parallel)) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    // Parse OpenAI `response_format` (`json_object` or `json_schema`) for grammar-guided speculation.
    // Note: when `tool_choice` forces a tool call, tool_choice takes precedence so constraints never conflict.
    if (const auto* rf = root.get("response_format"); rf && rf->is_object()) {
        const std::string rf_type = rf->get("type") ? rf->get("type")->as_string_or("text") : "text";
        if (rf_type == "json_object") {
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type == "json_schema") {
            const json::Value* schema_val = nullptr;
            if (const auto* js = rf->get("json_schema"); js && js->is_object()) {
                schema_val = js->get("schema");
                if (!schema_val) schema_val = js;
            } else {
                schema_val = rf->get("schema");
            }
            if (!schema_val || !schema_val->is_object()) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "response_format.json_schema.schema object is required",
                                    cfg.cors_origin);
                return;
            }
            JsonSchemaGrammar gram;
            std::string gerr;
            if (!JsonSchemaGrammar::from_json_schema(*schema_val, gram, gerr)) {
                send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                                    "invalid_request_error", "invalid json_schema: " + gerr, cfg.cors_origin);
                return;
            }
            if (!forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    std::move(gram), &tok,
                    tok.eos_token_id(), tok.eot_token_id());
            }
        } else if (rf_type != "text") {
            send_error_response(
                fd, /*anthropic_format=*/false, 400, "Bad Request", "invalid_request_error",
                "unsupported response_format.type (expected text, json_object, or json_schema)",
                cfg.cors_origin);
            return;
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = next_request_seq();
    gen.req_id = "chatcmpl-extensa-" + std::to_string(created) + "-" + std::to_string(seq_no);
    const std::string req_id = gen.req_id;
    const uint64_t seed_used = gen.sampling.seed;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    GenerationCallbacks cb;
    bool stream_committed = false;
    if (stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string role_chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, role_chunk);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const char* field = is_reasoning ? "reasoning_content" : "content";
            const std::string chunk =
                "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                "\",\"choices\":[{\"index\":0,\"delta\":{\"" + std::string(field) + "\":\"" +
                json_escape(text) + "\"},\"finish_reason\":null}]}";
            return send_sse_chunk(fd, chunk);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"id\":\"" + make_call_id(ev.index) +
                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(ev.name) +
                    "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const std::string chunk =
                    "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                    std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
                    "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" +
                    std::to_string(ev.index) + ",\"function\":{\"arguments\":\"" +
                    json_escape(ev.json_delta) + "\"}}]},\"finish_reason\":null}]}";
                return send_sse_chunk(fd, chunk);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                            "server_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        if (stream) {
            const std::string err_chunk =
                "{\"error\":{\"message\":\"" + json_escape(res.err.empty() ? "generation error" : res.err) +
                "\",\"type\":\"server_error\"}}";
            if (send_sse_chunk(fd, err_chunk)) send_sse_done(fd);
        } else {
            send_error_response(fd, /*anthropic_format=*/false, 500, "Internal Server Error",
                                "server_error", res.err.empty() ? "generation error" : res.err, cfg.cors_origin);
        }
        return;
    }

    std::string finish_reason = "length";
    switch (res.stop_reason) {
        case StopReasonKind::Eos:
        case StopReasonKind::StopSequence: finish_reason = "stop"; break;
        case StopReasonKind::ToolCalls: finish_reason = "tool_calls"; break;
        case StopReasonKind::MaxTokens: finish_reason = "length"; break;
        case StopReasonKind::Error: finish_reason = "error"; break;
        case StopReasonKind::Cancelled: return;
    }

    const std::string usage_json =
        "{\"prompt_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"completion_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"completion_tokens_details\":{\"reasoning_tokens\":" + std::to_string(res.reasoning_tokens) + "}" +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) +
        ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) + "}}";
    const std::string sys_fp = "seed-" + std::to_string(seed_used);

    if (stream) {
        std::string final_chunk =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + finish_reason + "\"}]";
        if (include_stream_usage) {
            final_chunk += ",\"usage\":" + usage_json;
        }
        final_chunk += "}";
        send_sse_chunk(fd, final_chunk);
        send_sse_done(fd);
    } else {
        std::string msg_json =
            "{\"role\":\"assistant\",\"content\":" +
            ((res.tool_calls.empty() || !res.full_content.empty()) ? "\"" + json_escape(res.full_content) + "\""
                                                                   : std::string("null"));
        if (!res.tool_calls.empty()) {
            msg_json += ",\"tool_calls\":[";
            for (size_t i = 0; i < res.tool_calls.size(); ++i) {
                if (i > 0) msg_json += ",";
                msg_json += "{\"id\":\"" + make_call_id(i) +
                            "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                            json_escape(res.tool_calls[i].name) + "\",\"arguments\":\"" +
                            json_escape(res.tool_calls[i].arguments_json) + "\"}}";
            }
            msg_json += "]";
        }
        if (!res.full_reasoning.empty()) {
            msg_json += ",\"reasoning_content\":\"" + json_escape(res.full_reasoning) + "\"";
        }
        msg_json += "}";

        const std::string resp =
            "{\"id\":\"" + req_id + "\",\"object\":\"chat.completion\",\"created\":" +
            std::to_string(created) + ",\"model\":\"" + json_escape(cfg.model_id) +
            "\",\"system_fingerprint\":\"" + sys_fp +
            "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
            ",\"finish_reason\":\"" + finish_reason +
            "\"}],\"usage\":" + usage_json + "}";
        send_json_response(fd, 200, "OK", resp, cfg.cors_origin);
    }
}

void handle_anthropic_count_tokens(socket_t fd,
                                   const std::string& body,
                                   const tokenizer::TiktokenTokenizer& tok,
                                   const ServerConfig& cfg) {
    AnthropicDefaults defaults;
    defaults.model_id = cfg.model_id;
    defaults.reasoning_effort = cfg.default_effort;
    defaults.temperature = cfg.default_temperature;
    defaults.top_p = cfg.default_top_p;
    defaults.top_k = cfg.default_top_k;

    AnthropicRequest areq;
    std::string err_type;
    std::string err_msg;
    if (!parse_anthropic_messages_request(body, defaults, areq, err_type, err_msg, /*require_max_tokens=*/false)) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            err_type.empty() ? "invalid_request_error" : err_type, err_msg, cfg.cors_origin);
        return;
    }
    const auto prompt_ids = tok.encode_chat(areq.messages, areq.chat_opts);
    send_json_response(fd, 200, "OK",
                       "{\"input_tokens\":" + std::to_string(prompt_ids.size()) + "}",
                       cfg.cors_origin);
}

void handle_anthropic_messages(InferenceSocket fd,
                               const std::string& body,
                               ServeEngine& engine,
                               const tokenizer::TiktokenTokenizer& tok,
                               const ServerConfig& cfg,
                               bool& out_engine_dirty,
                               Metrics& metrics,
                               std::optional<PendingThinkCompact>& out_pending_compact) {
    AnthropicDefaults defaults;
    defaults.model_id = cfg.model_id;
    defaults.reasoning_effort = cfg.default_effort;
    defaults.temperature = cfg.default_temperature;
    defaults.top_p = cfg.default_top_p;
    defaults.top_k = cfg.default_top_k;

    AnthropicRequest areq;
    std::string err_type;
    std::string err_msg;
    if (!parse_anthropic_messages_request(body, defaults, areq, err_type, err_msg)) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            err_type.empty() ? "invalid_request_error" : err_type, err_msg, cfg.cors_origin);
        return;
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = next_request_seq();
    const std::string msg_id = "msg_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);

    GenerationParams gen;
    gen.req_id = msg_id;
    gen.is_anthropic_messages = true;
    gen.messages = std::move(areq.messages);
    gen.images.reserve(areq.images.size());
    for (auto& ib : areq.images) {
        RawImagePayload rip;
        rip.media_type = std::move(ib.media_type);
        rip.bytes = std::move(ib.bytes);
        gen.images.push_back(std::move(rip));
    }
    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                                "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }
    gen.chat_opts = std::move(areq.chat_opts);
    gen.tool_schemas = std::move(areq.tool_schemas);
    gen.tools_enabled = !gen.chat_opts.tools.empty();
    gen.max_tokens = areq.max_tokens;
    gen.sampling.seed = next_random_seed();
    gen.sampling.temperature = areq.temperature;
    gen.sampling.top_p = areq.top_p;
    gen.sampling.top_k = areq.top_k;
    gen.stop_sequences = std::move(areq.stop_sequences);

    ToolChoiceSpec tc_spec;
    tc_spec.disable_parallel = areq.tool_choice.disable_parallel_tool_use;
    switch (areq.tool_choice.type) {
        case AnthropicToolChoiceType::Auto:
            tc_spec.mode = ToolChoiceMode::Auto;
            break;
        case AnthropicToolChoiceType::None:
            tc_spec.mode = ToolChoiceMode::None;
            break;
        case AnthropicToolChoiceType::Any:
            tc_spec.mode = ToolChoiceMode::Required;
            tc_spec.allowed_names = areq.tool_names;
            break;
        case AnthropicToolChoiceType::Tool:
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = areq.tool_choice.name;
            tc_spec.allowed_names = {areq.tool_choice.name};
            break;
    }
    const bool need_tc_runner =
        gen.tools_enabled &&
        (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named || tc_spec.disable_parallel);
    if (need_tc_runner) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    auto make_tool_use_id = [&](size_t idx) {
        return "toolu_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };

    AnthropicSseFormatter sse;
    GenerationCallbacks cb;
    bool stream_committed = false;
    if (areq.stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t prompt_tokens, uint32_t cached_tokens) -> bool {
            AnthropicUsage init_usage;
            init_usage.input_tokens = (prompt_tokens >= cached_tokens) ? (prompt_tokens - cached_tokens) : 0u;
            init_usage.output_tokens = 0;
            init_usage.cache_read_input_tokens = cached_tokens;
            init_usage.cache_creation_input_tokens = 0;
            return send_chunked_frame(fd, sse.message_start(msg_id, areq.model, init_usage));
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            const std::string frame = is_reasoning ? sse.thinking_delta(text) : sse.text_delta(text);
            return frame.empty() ? true : send_chunked_frame(fd, frame);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                return send_chunked_frame(fd, sse.tool_use_start(make_tool_use_id(ev.index), ev.name));
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                return send_chunked_frame(fd, sse.tool_use_delta(ev.json_delta));
            }
            if (ev.kind == ToolStreamEvent::Kind::ToolEnd) {
                const std::string frame = sse.close_current_block();
                return frame.empty() ? true : send_chunked_frame(fd, frame);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, /*anthropic_format=*/true, 400, "Bad Request",
                            "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, /*anthropic_format=*/true, 500, "Internal Server Error",
                            "api_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        const std::string emsg = res.err.empty() ? "generation error" : res.err;
        if (areq.stream) {
            std::string frame = sse.close_current_block();
            frame += "event: error\ndata: " + format_anthropic_error("api_error", emsg) + "\n\n";
            if (send_chunked_frame(fd, frame)) {
                send_chunked_eof(fd);
            }
        } else {
            send_error_response(fd, /*anthropic_format=*/true, 500, "Internal Server Error",
                                "api_error", emsg, cfg.cors_origin);
        }
        return;
    }

    std::string stop_reason = "end_turn";
    switch (res.stop_reason) {
        case StopReasonKind::ToolCalls: stop_reason = "tool_use"; break;
        case StopReasonKind::StopSequence: stop_reason = "stop_sequence"; break;
        case StopReasonKind::MaxTokens: stop_reason = "max_tokens"; break;
        case StopReasonKind::Eos:
        case StopReasonKind::Error:
            stop_reason = "end_turn";
            break;
        case StopReasonKind::Cancelled: return;
    }

    AnthropicUsage final_usage;
    final_usage.input_tokens =
        (res.prompt_tokens >= res.cached_tokens) ? (res.prompt_tokens - res.cached_tokens) : 0u;
    final_usage.output_tokens = res.completion_tokens;
    final_usage.cache_read_input_tokens = res.cached_tokens;
    final_usage.cache_creation_input_tokens = 0;

    if (areq.stream) {
        const std::string tail =
            sse.finish(stop_reason, final_usage, res.matched_stop_sequence, res.has_matched_stop);
        if (send_chunked_frame(fd, tail)) {
            send_chunked_eof(fd);
        }
    } else {
        AnthropicResponseData resp;
        resp.id = msg_id;
        resp.model = areq.model;
        resp.thinking = std::move(res.full_reasoning);
        resp.text = std::move(res.full_content);
        resp.tool_uses.reserve(res.tool_calls.size());
        for (size_t i = 0; i < res.tool_calls.size(); ++i) {
            AnthropicToolUseBlock blk;
            blk.id = make_tool_use_id(i);
            blk.name = res.tool_calls[i].name;
            blk.input_json = res.tool_calls[i].arguments_json;
            resp.tool_uses.push_back(std::move(blk));
        }
        resp.stop_reason = std::move(stop_reason);
        resp.stop_sequence = res.matched_stop_sequence;
        resp.has_stop_sequence = res.has_matched_stop;
        resp.usage = final_usage;
        send_json_response(fd, 200, "OK", format_anthropic_response(resp), cfg.cors_origin);
    }
}

void handle_openai_responses(InferenceSocket fd,
                             const std::string& body,
                             ServeEngine& engine,
                             const tokenizer::TiktokenTokenizer& tok,
                             const ServerConfig& cfg,
                             bool& out_engine_dirty,
                             Metrics& metrics,
                             std::optional<PendingThinkCompact>& out_pending_compact) {
    const auto parsed = json::parse(body);
    if (!parsed.ok || !parsed.value.is_object()) {
        send_error_response(fd, /*anthropic_format=*/false, 400, "Bad Request",
                            "invalid_request_error", "invalid JSON body", cfg.cors_origin);
        return;
    }
    const auto& root = parsed.value;

    std::string model = cfg.model_id;
    if (const auto* mv = root.get("model"); mv && mv->is_string() && !mv->as_string().empty()) {
        model = mv->as_string();
    }

    GenerationParams gen;
    if (const auto* inst = root.get("instructions"); inst && !inst->is_null()) {
        if (!inst->is_string()) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "instructions must be a string", cfg.cors_origin);
            return;
        }
        if (!inst->as_string().empty()) {
            tokenizer::ChatMessage sm;
            sm.role = "system";
            sm.content = inst->as_string();
            gen.messages.push_back(std::move(sm));
        }
    }

    const auto* inp = root.get("input");
    if (!inp || inp->is_null()) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input is required", cfg.cors_origin);
        return;
    }
    if (inp->is_string()) {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = inp->as_string();
        gen.messages.push_back(std::move(um));
    } else if (inp->is_array()) {
        for (const auto& item : inp->as_array()) {
            if (item.is_string()) {
                tokenizer::ChatMessage um;
                um.role = "user";
                um.content = item.as_string();
                gen.messages.push_back(std::move(um));
                continue;
            }
            if (!item.is_object()) continue;
            const std::string itype = item.get("type") ? item.get("type")->as_string_or("message") : "message";
            if (itype == "function_call") {
                const auto* nv = item.get("name");
                const auto* av = item.get("arguments");
                if (!nv || !nv->is_string() || nv->as_string().empty()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "function_call input requires non-empty name", cfg.cors_origin);
                    return;
                }
                tokenizer::ToolCall tc;
                tc.name = nv->as_string();
                if (const auto* cid = item.get("call_id"); cid && cid->is_string()) {
                    tc.id = cid->as_string();
                    tc.has_id = !tc.id.empty();
                } else if (const auto* idv = item.get("id"); idv && idv->is_string()) {
                    tc.id = idv->as_string();
                    tc.has_id = !tc.id.empty();
                }
                const std::string args_str = (av && av->is_string()) ? av->as_string() : std::string{"{}"};
                if (!tool_call_prompt_args(args_str, tc.args)) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "function_call.arguments must be a JSON object string", cfg.cors_origin);
                    return;
                }
                if (!gen.messages.empty() && gen.messages.back().role == "assistant") {
                    gen.messages.back().tool_calls.push_back(std::move(tc));
                } else {
                    tokenizer::ChatMessage am;
                    am.role = "assistant";
                    am.tool_calls.push_back(std::move(tc));
                    gen.messages.push_back(std::move(am));
                }
            } else if (itype == "function_call_output") {
                tokenizer::ChatMessage tm;
                tm.role = "tool";
                if (const auto* cid = item.get("call_id"); cid && cid->is_string()) {
                    tm.tool_call_id = cid->as_string();
                    tm.has_tool_call_id = !tm.tool_call_id.empty();
                }
                if (const auto* ov = item.get("output"); ov && ov->is_string()) {
                    tm.content = ov->as_string();
                } else if (ov && ov->is_array()) {
                    for (const auto& part : ov->as_array()) {
                        const auto* pt = part.is_object() ? part.get("type") : nullptr;
                        const std::string ptype = pt ? pt->as_string_or("") : "";
                        const auto* txt = part.is_object() ? part.get("text") : nullptr;
                        if ((ptype != "input_text" && ptype != "output_text" && ptype != "text") ||
                            !txt || !txt->is_string()) {
                            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                "function_call_output.output array supports only text parts",
                                                cfg.cors_origin);
                            return;
                        }
                        tm.content += txt->as_string();
                    }
                }
                gen.messages.push_back(std::move(tm));
            } else if (itype == "reasoning") {
                // Accepted for multi-turn compatibility.
            } else {
                // Default: message item
                tokenizer::ChatMessage cm;
                cm.role = item.get("role") ? item.get("role")->as_string_or("user") : "user";
                if (cm.role == "developer") cm.role = "system";
                if (const auto* cv = item.get("content")) {
                    if (cv->is_string()) {
                        cm.content = cv->as_string();
                    } else if (cv->is_array()) {
                        std::vector<tokenizer::ContentPart> parts;
                        bool has_img = false;
                        for (const auto& part : cv->as_array()) {
                            if (!part.is_object()) continue;
                            const std::string pt = part.get("type") ? part.get("type")->as_string_or("") : "";
                            if (pt == "input_image" || pt == "image_url") {
                                const auto* iu = part.get("image_url");
                                std::string url;
                                if (iu && iu->is_string()) url = iu->as_string();
                                else if (iu && iu->is_object() && iu->get("url") && iu->get("url")->is_string()) {
                                    url = iu->get("url")->as_string();
                                } else {
                                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                        "input_image requires image_url", cfg.cors_origin);
                                    return;
                                }
                                RawImagePayload payload;
                                std::string uerr;
                                if (!parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, uerr)) {
                                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                                        uerr, cfg.cors_origin);
                                    return;
                                }
                                gen.images.push_back(std::move(payload));
                                parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
                                has_img = true;
                            } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
                                cm.content += txt->as_string();
                                parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
                            }
                        }
                        if (has_img) cm.parts = std::move(parts);
                    }
                }
                gen.messages.push_back(std::move(cm));
            }
        }
    } else {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input must be a string or array", cfg.cors_origin);
        return;
    }
    if (gen.messages.empty()) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                            "input produced no messages", cfg.cors_origin);
        return;
    }

    if (!gen.images.empty()) {
        std::string img_err;
        if (!validate_request_images(gen.images, engine, img_err)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", img_err, cfg.cors_origin);
            return;
        }
    }

    const bool stream = root.get("stream") ? root.get("stream")->as_bool(false) : false;
    {
        std::string samp_err;
        if (!parse_and_validate_openai_sampling(root, cfg, /*use_max_output_tokens_key=*/true,
                                                gen.max_tokens, gen.sampling, samp_err)) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", samp_err, cfg.cors_origin);
            return;
        }
    }

    gen.chat_opts.reasoning_effort = tokenizer::normalize_reasoning_effort(cfg.default_effort);
    if (gen.chat_opts.reasoning_effort.empty()) gen.chat_opts.reasoning_effort = "low";
    if (const auto* rs = root.get("reasoning"); rs && rs->is_object()) {
        if (const auto* ef = rs->get("effort"); ef && ef->is_string()) {
            if (auto e = tokenizer::normalize_reasoning_effort(ef->as_string()); !e.empty()) {
                gen.chat_opts.reasoning_effort = std::move(e);
            }
        }
    } else if (const auto* re = root.get("reasoning_effort"); re && re->is_string()) {
        if (auto e = tokenizer::normalize_reasoning_effort(re->as_string()); !e.empty()) {
            gen.chat_opts.reasoning_effort = std::move(e);
        }
    }

    // Parse OpenAI Responses API `tools` (supports both flat {type:"function", name, description, parameters}
    // and nested {type:"function", function:{name, description, parameters}}).
    std::vector<std::string> parsed_tools_py;
    std::vector<std::string> declared_tool_names;
    std::unordered_set<std::string> declared_tool_set;
    ToolParamSchemas parsed_tool_schemas;

    if (const auto* tl = root.get("tools"); tl && !tl->is_null()) {
        if (!tl->is_array()) {
            send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                "tools must be an array", cfg.cors_origin);
            return;
        }
        if (!tl->as_array().empty()) {
            std::vector<std::string> raw;
            if (!raw_top_level_array(body, "tools", raw) || raw.size() != tl->as_array().size()) {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "failed to parse raw tools array", cfg.cors_origin);
                return;
            }
            for (size_t i = 0; i < tl->as_array().size(); ++i) {
                const auto& t = tl->as_array()[i];
                if (!t.is_object()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "each tools entry must be an object", cfg.cors_origin);
                    return;
                }
                const auto* ty = t.get("type");
                if (!ty || !ty->is_string() || ty->as_string() != "function") {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "only function tools are supported", cfg.cors_origin);
                    return;
                }
                if (const auto* fn = t.get("function"); fn && fn->is_object()) {
                    const auto* fn_name = fn->get("name");
                    if (!fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                            "function tool requires non-empty name", cfg.cors_origin);
                        return;
                    }
                    parsed_tools_py.push_back(py_json(raw[i]));
                    if (const auto* ps = fn->get("parameters"); ps && ps->is_object()) {
                        auto ft = extract_param_schema_types(*ps);
                        if (!ft.empty()) parsed_tool_schemas[fn_name->as_string()] = std::move(ft);
                    }
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                } else {
                    const auto* fn_name = t.get("name");
                    if (!fn_name || !fn_name->is_string() || fn_name->as_string().empty()) {
                        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                            "function tool requires non-empty name", cfg.cors_origin);
                        return;
                    }
                    std::string desc = (t.get("description") && t.get("description")->is_string())
                                           ? t.get("description")->as_string()
                                           : std::string{};
                    std::string raw_params = "{}";
                    std::vector<std::pair<std::string, std::string>> members;
                    if (raw_object_members(raw[i], members)) {
                        for (auto& [mk, mv] : members) {
                            if (mk == "parameters") raw_params = mv;
                        }
                    }
                    const std::string wrapper =
                        "{\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(fn_name->as_string()) +
                        "\",\"description\":\"" + json_escape(desc) +
                        "\",\"parameters\":" + raw_params + "}}";
                    parsed_tools_py.push_back(py_json(wrapper));
                    if (const auto* ps = t.get("parameters"); ps && ps->is_object()) {
                        auto ft = extract_param_schema_types(*ps);
                        if (!ft.empty()) parsed_tool_schemas[fn_name->as_string()] = std::move(ft);
                    }
                    if (declared_tool_set.insert(fn_name->as_string()).second) {
                        declared_tool_names.push_back(fn_name->as_string());
                    }
                }
            }
        }
    }

    ToolChoiceSpec tc_spec;
    if (const auto* choice = root.get("tool_choice"); choice && !choice->is_null()) {
        if (choice->is_string()) {
            const std::string& cs = choice->as_string();
            if (cs == "auto") tc_spec.mode = ToolChoiceMode::Auto;
            else if (cs == "none") tc_spec.mode = ToolChoiceMode::None;
            else if (cs == "required") {
                if (declared_tool_names.empty()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "tool_choice \"required\" requires non-empty tools", cfg.cors_origin);
                    return;
                }
                tc_spec.mode = ToolChoiceMode::Required;
                tc_spec.allowed_names = declared_tool_names;
            } else {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "invalid tool_choice", cfg.cors_origin);
                return;
            }
        } else if (choice->is_object()) {
            const auto* nv = choice->get("name");
            if (!nv && choice->get("function") && choice->get("function")->is_object()) {
                nv = choice->get("function")->get("name");
            }
            if (!nv || !nv->is_string() || nv->as_string().empty() ||
                declared_tool_set.find(nv->as_string()) == declared_tool_set.end()) {
                send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                    "tool_choice function name not found in tools", cfg.cors_origin);
                return;
            }
            tc_spec.mode = ToolChoiceMode::Named;
            tc_spec.forced_name = nv->as_string();
            tc_spec.allowed_names = {tc_spec.forced_name};
        }
    }
    if (const auto* ptc = root.get("parallel_tool_calls"); ptc && ptc->is_bool()) {
        tc_spec.disable_parallel = !ptc->as_bool();
    }
    if (tc_spec.mode != ToolChoiceMode::None && !parsed_tools_py.empty()) {
        gen.chat_opts.tools = std::move(parsed_tools_py);
        gen.tool_schemas = std::move(parsed_tool_schemas);
        gen.tools_enabled = true;
    }
    const bool forcing_tool =
        gen.tools_enabled && (tc_spec.mode == ToolChoiceMode::Required || tc_spec.mode == ToolChoiceMode::Named);
    if (gen.tools_enabled && (forcing_tool || tc_spec.disable_parallel)) {
        gen.tool_choice_runner = std::make_unique<ToolChoiceRunner>(
            std::move(tc_spec), &tok, tok.special_id("<tool_call>"), tok.special_id("</tool_call>"));
    }

    // Optional structured output: text.format.{type:"json_object"|"json_schema"}
    if (const auto* tx = root.get("text"); tx && tx->is_object()) {
        if (const auto* fmt = tx->get("format"); fmt && fmt->is_object()) {
            const std::string ft = fmt->get("type") ? fmt->get("type")->as_string_or("text") : "text";
            if (ft == "json_object" && !forcing_tool) {
                gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                    JsonSchemaGrammar::make_json_object(), &tok, tok.eos_token_id(), tok.eot_token_id());
            } else if (ft == "json_schema") {
                const auto* sv = fmt->get("schema");
                if (!sv || !sv->is_object()) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "text.format.schema object is required", cfg.cors_origin);
                    return;
                }
                JsonSchemaGrammar gram;
                std::string gerr;
                if (!JsonSchemaGrammar::from_json_schema(*sv, gram, gerr)) {
                    send_error_response(fd, false, 400, "Bad Request", "invalid_request_error",
                                        "invalid json_schema: " + gerr, cfg.cors_origin);
                    return;
                }
                if (!forcing_tool) {
                    gen.grammar_runner = std::make_unique<JsonGrammarRunner>(
                        std::move(gram), &tok, tok.eos_token_id(), tok.eot_token_id());
                }
            }
        }
    }

    const int64_t created = static_cast<int64_t>(std::time(nullptr));
    const uint64_t seq_no = next_request_seq();
    const std::string resp_id = "resp_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);
    const std::string msg_item_id = "msg_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no);
    gen.req_id = resp_id;

    auto make_call_id = [&](size_t idx) {
        return "call_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };
    auto make_fc_item_id = [&](size_t idx) {
        return "fc_" + std::to_string(created) + "_" + std::to_string(seq_no) + "_" + std::to_string(idx);
    };
    auto send_resp_sse = [&](std::string_view ev_name, const std::string& data_json) -> bool {
        std::string frame;
        frame.reserve(ev_name.size() + data_json.size() + 20);
        frame += "event: ";
        frame.append(ev_name.data(), ev_name.size());
        frame += "\ndata: ";
        frame += data_json;
        frame += "\n\n";
        return send_chunked_frame(fd, frame);
    };

    bool msg_item_opened = false;
    size_t next_output_index = 0;
    size_t msg_output_index = 0;
    std::vector<size_t> tool_output_indices;
    std::vector<std::string> tool_names_seen;
    std::vector<std::string> tool_args_accum;

    GenerationCallbacks cb;
    bool stream_committed = false;
    if (stream) {
        cb.on_stream_open = [&]() -> bool {
            stream_committed = true;
            return fd.sse_open || send_str(fd, sse_response_headers(cfg.cors_origin));
        };
        cb.keepalive_ms = cfg.sse_keepalive_ms;
        cb.on_prefill_done = [&](uint32_t, uint32_t) -> bool {
            const std::string created_ev =
                "{\"type\":\"response.created\",\"response\":{\"id\":\"" + resp_id +
                "\",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
                ",\"status\":\"in_progress\",\"model\":\"" + json_escape(model) + "\",\"output\":[]}}";
            return send_resp_sse("response.created", created_ev);
        };
        cb.on_text_delta = [&](bool is_reasoning, std::string_view text) -> bool {
            if (is_reasoning) {
                const std::string ev =
                    "{\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"" + json_escape(text) + "\"}";
                return send_resp_sse("response.reasoning_summary_text.delta", ev);
            }
            if (!msg_item_opened) {
                msg_item_opened = true;
                msg_output_index = next_output_index++;
                const std::string added =
                    "{\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(msg_output_index) +
                    ",\"item\":{\"id\":\"" + msg_item_id +
                    "\",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}}";
                if (!send_resp_sse("response.output_item.added", added)) return false;
                const std::string part =
                    "{\"type\":\"response.content_part.added\",\"item_id\":\"" + msg_item_id +
                    "\",\"output_index\":" + std::to_string(msg_output_index) +
                    ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}}";
                if (!send_resp_sse("response.content_part.added", part)) return false;
            }
            const std::string ev =
                "{\"type\":\"response.output_text.delta\",\"item_id\":\"" + msg_item_id +
                "\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"content_index\":0,\"delta\":\"" + json_escape(text) + "\"}";
            return send_resp_sse("response.output_text.delta", ev);
        };
        cb.on_tool_event = [&](const ToolStreamEvent& ev) -> bool {
            if (ev.kind == ToolStreamEvent::Kind::ToolStart) {
                const size_t oi = next_output_index++;
                if (tool_output_indices.size() <= ev.index) {
                    tool_output_indices.resize(ev.index + 1u, 0);
                    tool_names_seen.resize(ev.index + 1u);
                    tool_args_accum.resize(ev.index + 1u);
                }
                tool_output_indices[ev.index] = oi;
                tool_names_seen[ev.index] = ev.name;
                tool_args_accum[ev.index].clear();
                const std::string added =
                    "{\"type\":\"response.output_item.added\",\"output_index\":" + std::to_string(oi) +
                    ",\"item\":{\"id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":\"" +
                    make_call_id(ev.index) + "\",\"name\":\"" + json_escape(ev.name) + "\",\"arguments\":\"\"}}";
                return send_resp_sse("response.output_item.added", added);
            }
            if (ev.kind == ToolStreamEvent::Kind::ArgsDelta && !ev.json_delta.empty()) {
                const size_t oi = (ev.index < tool_output_indices.size()) ? tool_output_indices[ev.index] : 0u;
                if (ev.index < tool_args_accum.size()) tool_args_accum[ev.index] += ev.json_delta;
                const std::string delta_ev =
                    "{\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"output_index\":" + std::to_string(oi) +
                    ",\"delta\":\"" + json_escape(ev.json_delta) + "\"}";
                return send_resp_sse("response.function_call_arguments.delta", delta_ev);
            }
            if (ev.kind == ToolStreamEvent::Kind::ToolEnd) {
                const size_t oi = (ev.index < tool_output_indices.size()) ? tool_output_indices[ev.index] : 0u;
                const std::string args = (ev.index < tool_args_accum.size()) ? tool_args_accum[ev.index] : std::string{"{}"};
                const std::string nm = (ev.index < tool_names_seen.size()) ? tool_names_seen[ev.index] : std::string{};
                const std::string done_args =
                    "{\"type\":\"response.function_call_arguments.done\",\"item_id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"output_index\":" + std::to_string(oi) +
                    ",\"arguments\":\"" + json_escape(args) + "\"}";
                if (!send_resp_sse("response.function_call_arguments.done", done_args)) return false;
                const std::string done_item =
                    "{\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(oi) +
                    ",\"item\":{\"id\":\"" + make_fc_item_id(ev.index) +
                    "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                    make_call_id(ev.index) + "\",\"name\":\"" + json_escape(nm) +
                    "\",\"arguments\":\"" + json_escape(args) + "\"}}";
                return send_resp_sse("response.output_item.done", done_item);
            }
            return true;
        };
    }

    GenerationResult res;
    run_generation(fd, gen, engine, tok, cb, res, metrics);
    if (is_result_dirty(res)) out_engine_dirty = true;
    else if (res.pending_compact) out_pending_compact = std::move(res.pending_compact);

    if (res.prompt_invalid) {
        send_error_response(fd, false, 400, "Bad Request", "invalid_request_error", res.err, cfg.cors_origin);
        return;
    }
    if (res.prefill_failed && !stream_committed) {
        send_error_response(fd, false, 500, "Internal Server Error", "server_error", res.err, cfg.cors_origin);
        return;
    }
    if (!res.client_alive) return;

    if (res.stop_reason == StopReasonKind::Error) {
        const std::string emsg = res.err.empty() ? "generation error" : res.err;
        if (stream) {
            const std::string fail_ev =
                "{\"type\":\"response.failed\",\"response\":{\"id\":\"" + resp_id +
                "\",\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"server_error\",\"message\":\"" +
                json_escape(emsg) + "\"}}}";
            if (send_resp_sse("response.failed", fail_ev)) {
                send_chunked_eof(fd);
            }
        } else {
            send_error_response(fd, false, 500, "Internal Server Error", "server_error", emsg, cfg.cors_origin);
        }
        return;
    }

    const std::string status_str = (res.stop_reason == StopReasonKind::MaxTokens) ? "incomplete" : "completed";
    std::string output_arr = "[";
    bool first_item = true;
    auto push_out_comma = [&]() {
        if (!first_item) output_arr.push_back(',');
        first_item = false;
    };
    if (!res.full_reasoning.empty()) {
        push_out_comma();
        output_arr += "{\"id\":\"rs_extensa_" + std::to_string(created) + "_" + std::to_string(seq_no) +
                      "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\"" +
                      json_escape(res.full_reasoning) + "\"}]}";
    }
    if (!res.full_content.empty() || res.tool_calls.empty()) {
        push_out_comma();
        output_arr += "{\"id\":\"" + msg_item_id +
                      "\",\"type\":\"message\",\"status\":\"" + status_str +
                      "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                      json_escape(res.full_content) + "\",\"annotations\":[]}]}";
    }
    for (size_t i = 0; i < res.tool_calls.size(); ++i) {
        push_out_comma();
        output_arr += "{\"id\":\"" + make_fc_item_id(i) +
                      "\",\"type\":\"function_call\",\"status\":\"completed\",\"call_id\":\"" +
                      make_call_id(i) + "\",\"name\":\"" + json_escape(res.tool_calls[i].name) +
                      "\",\"arguments\":\"" + json_escape(res.tool_calls[i].arguments_json) + "\"}";
    }
    output_arr.push_back(']');

    const std::string usage_json =
        "{\"input_tokens\":" + std::to_string(res.prompt_tokens) +
        ",\"input_tokens_details\":{\"cached_tokens\":" + std::to_string(res.cached_tokens) +
        "},\"output_tokens\":" + std::to_string(res.completion_tokens) +
        ",\"total_tokens\":" + std::to_string(res.prompt_tokens + res.completion_tokens) + "}";

    const std::string resp_obj =
        "{\"id\":\"" + resp_id + "\",\"object\":\"response\",\"created_at\":" + std::to_string(created) +
        ",\"status\":\"" + status_str + "\",\"model\":\"" + json_escape(model) +
        "\",\"output\":" + output_arr + ",\"output_text\":\"" + json_escape(res.full_content) +
        "\",\"usage\":" + usage_json + "}";

    if (stream) {
        if (msg_item_opened) {
            const std::string text_done =
                "{\"type\":\"response.output_text.done\",\"item_id\":\"" + msg_item_id +
                "\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"content_index\":0,\"text\":\"" + json_escape(res.full_content) + "\"}";
            (void) send_resp_sse("response.output_text.done", text_done);
            const std::string item_done =
                "{\"type\":\"response.output_item.done\",\"output_index\":" + std::to_string(msg_output_index) +
                ",\"item\":{\"id\":\"" + msg_item_id + "\",\"type\":\"message\",\"status\":\"" + status_str +
                "\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"" +
                json_escape(res.full_content) + "\",\"annotations\":[]}]}}";
            (void) send_resp_sse("response.output_item.done", item_done);
        }
        const std::string completed_ev =
            "{\"type\":\"response.completed\",\"response\":" + resp_obj + "}";
        if (send_resp_sse("response.completed", completed_ev)) {
            send_chunked_eof(fd);
        }
    } else {
        send_json_response(fd, 200, "OK", resp_obj, cfg.cors_origin);
    }
}

}  // namespace extensa::server::detail
