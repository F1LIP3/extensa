// Shared streaming generation loop, SSE keepalive worker, prefix-hint extraction,
// image/sampling validation, and metrics snapshot formatting.

#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "http_server_internal.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/version.hpp"
#include "dashboard_html.hpp"
#include "hw_info.hpp"
#include "perf_stats.hpp"

#include <algorithm>
#include <chrono>
#include <deque>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace extensa::server {

namespace {

std::mutex g_decode_step_mu;
const void* g_decode_step_ctx = nullptr;
DecodeStepFn g_decode_step_fn = nullptr;

DecodeStepFn decode_step_hook_for(const void* ctx) {
    std::lock_guard<std::mutex> lk(g_decode_step_mu);
    return (ctx != nullptr && ctx == g_decode_step_ctx) ? g_decode_step_fn : nullptr;
}

// Single-pass O(T) prefix hint extraction directly from encode_chat turn boundaries
// (eliminates O(T^2) repeated full-history re-tokenization and supports Anthropic cache_control breakpoints).
void compute_prefix_hints_from_boundaries(const std::vector<tokenizer::ChatMessage>& msgs,
                                          bool tools_enabled,
                                          uint32_t prompt_len,
                                          const std::vector<uint32_t>& turn_boundaries,
                                          const std::vector<uint32_t>& priority_boundaries,
                                          uint32_t& sys_prefix_hint,
                                          std::vector<uint32_t>& extra_ckpt_hints) {
    sys_prefix_hint = 0;
    extra_ckpt_hints.clear();
    if (prompt_len == 0 || turn_boundaries.empty()) return;

    size_t leading_sys = 0;
    while (leading_sys < msgs.size() && (msgs[leading_sys].role == "system" || msgs[leading_sys].role == "developer")) {
        ++leading_sys;
    }

    // In Qwen4, turn_boundaries has an optional entry at index 0 for the tools block
    // followed by one boundary per message in order.
    const size_t tools_offset = tools_enabled ? 1u : 0u;
    if ((leading_sys > 0 || tools_enabled) && leading_sys < msgs.size()) {
        const size_t sys_bidx = tools_offset + leading_sys - 1u;
        if (sys_bidx < turn_boundaries.size() && turn_boundaries[sys_bidx] < prompt_len) {
            sys_prefix_hint = turn_boundaries[sys_bidx];
        }
    }

    std::unordered_set<uint32_t> seen;
    if (sys_prefix_hint > 0) seen.insert(sys_prefix_hint);

    // Explicit Anthropic cache_control breakpoints first
    for (uint32_t b : priority_boundaries) {
        if (b >= 64u && b < prompt_len && seen.insert(b).second) {
            extra_ckpt_hints.push_back(b);
        }
    }

    // Assistant turn boundaries for multi-turn conversation branching.
    // Emitting EVERY historical assistant boundary forces prefill_cached() to split a cold multi-turn
    // prompt into 5-20 separate forward_batch() calls, re-streaming 13 GB of PCIe MoE experts PER TURN!
    // Instead, emit ONLY the single highest-value pre-last-message boundary (immediately preceding the
    // final user/tool turn) so editing/regenerating the last turn hits the cache immediately while a
    // cold multi-turn conversation executes in <= 2 contiguous prefill passes!
    if (msgs.size() > leading_sys + 1u) {
        // Pre-last-message boundary: end of message (msgs.size() - 2) right before the final message.
        const size_t pre_last_bidx = tools_offset + (msgs.size() - 2u);
        if (pre_last_bidx < turn_boundaries.size()) {
            const uint32_t pos = turn_boundaries[pre_last_bidx];
            if (pos > sys_prefix_hint + 64u && pos < prompt_len && seen.insert(pos).second) {
                extra_ckpt_hints.push_back(pos);
            }
        }
    }
    std::sort(extra_ckpt_hints.begin(), extra_ckpt_hints.end());
}

bool idle_think_compact_enabled() {
    if (const char* env = std::getenv("EXTENSA_IDLE_THINK_COMPACT"); env && env[0] != '\0') {
        return std::atoi(env) != 0;
    }
    return true;
}

const char* stop_reason_log_label(StopReasonKind k) {
    switch (k) {
        case StopReasonKind::Eos: return "stop";
        case StopReasonKind::MaxTokens: return "length";
        case StopReasonKind::StopSequence: return "stop_sequence";
        case StopReasonKind::ToolCalls: return "tool_calls";
        case StopReasonKind::Cancelled: return "cancelled";
        case StopReasonKind::Error: return "error";
    }
    return "unknown";
}

std::string capability_fields(const ServeEngineStats& stats) {
    const auto number = [](std::optional<uint32_t> value) {
        return value ? std::to_string(*value) : std::string("null");
    };
    const auto cap = number(stats.kv_vram_cap_pages);
    return R"(,"kv_vram_cap_pages":)" + cap +
           R"(,"capabilities":{"version":1,"kv_vram_cap_pages":)" + cap +
           R"(,"kv_page_tokens":)" + number(stats.kv_page_tokens) +
           R"(,"io_cap":)" + std::to_string(kMaxQueuedConnections) +
           R"(,"gpu_cap":)" + std::to_string(kMaxQueuedConnections) + "}";
}

std::string format_double_fixed(double v, int prec) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.*f", prec, std::isfinite(v) ? v : 0.0);
    return std::string(b);
}

// Queue depth, perf aggregate, hardware snapshot, and recent-request ledger, appended to every
// /metrics payload so the dashboard tabs share one poll. Additive keys per docs/STABILITY.md.
std::string metrics_extra_json(size_t io_depth, size_t gpu_depth) {
    PerfAgg pa;
    std::deque<ReqRecord> ledger;
    perf::snapshot(pa, ledger);
    const HwSnapshot hw = hw_snapshot();
    std::string out;
    out.reserve(1024);
    out += ",\"queue\":{\"io\":";
    out += std::to_string(io_depth);
    out += ",\"gpu\":";
    out += std::to_string(gpu_depth);
    out += "},\"prefill\":{\"completed\":";
    out += std::to_string(pa.completed);
    out += ",\"cancelled\":";
    out += std::to_string(pa.cancelled);
    out += ",\"errored\":";
    out += std::to_string(pa.errored);
    out += ",\"rejected\":";
    out += std::to_string(pa.rejected);
    out += ",\"pf_sec_ewma\":";
    out += format_double_fixed(pa.pf_sec_ewma, 3);
    out += ",\"pf_sec_max\":";
    out += format_double_fixed(pa.pf_sec_max, 3);
    out += ",\"pf_sec_max_t\":";
    out += format_double_fixed(pa.pf_sec_max_t, 0);
    out += ",\"pf_tps_ewma\":";
    out += format_double_fixed(pa.pf_tps_ewma, 1);
    out += ",\"pf_tps_max\":";
    out += format_double_fixed(pa.pf_tps_max, 1);
    out += ",\"pf_tps_max_t\":";
    out += format_double_fixed(pa.pf_tps_max_t, 0);
    out += ",\"ttft_ewma\":";
    out += format_double_fixed(pa.ttft_sec_ewma, 3);
    out += ",\"ttft_max\":";
    out += format_double_fixed(pa.ttft_sec_max, 3);
    out += ",\"ttft_max_t\":";
    out += format_double_fixed(pa.ttft_sec_max_t, 0);
    out += ",\"dec_sec_ewma\":";
    out += format_double_fixed(pa.dec_sec_ewma, 3);
    out += ",\"dec_sec_max\":";
    out += format_double_fixed(pa.dec_sec_max, 3);
    out += ",\"dec_sec_max_t\":";
    out += format_double_fixed(pa.dec_sec_max_t, 0);
    out += ",\"dec_tps_ewma\":";
    out += format_double_fixed(pa.dec_tps_ewma, 1);
    out += ",\"dec_tps_max\":";
    out += format_double_fixed(pa.dec_tps_max, 1);
    out += ",\"dec_tps_max_t\":";
    out += format_double_fixed(pa.dec_tps_max_t, 0);
    out += "},\"hw\":";
    if (hw.ok) {
        out += "{\"name\":\"";
        out += detail::json_escape(hw.gpu_name);
        out += "\",\"temp_c\":";
        out += hw.temp_valid ? format_double_fixed(hw.temp_c, 1) : std::string("null");
        out += ",\"power_w\":";
        out += format_double_fixed(hw.power_w, 1);
        out += ",\"power_limit_w\":";
        out += format_double_fixed(hw.power_limit_w, 1);
        out += ",\"fan_pct\":";
        out += hw.fan_valid ? std::to_string(hw.fan_pct) : std::string("null");
        out += ",\"util_gpu\":";
        out += std::to_string(hw.util_gpu);
        out += ",\"util_mem\":";
        out += std::to_string(hw.util_mem);
        out += ",\"vram_total\":";
        out += std::to_string(hw.vram_total);
        out += ",\"vram_used\":";
        out += std::to_string(hw.vram_used);
        out += ",\"vram_free\":";
        out += std::to_string(hw.vram_free);
        out += ",\"throttle\":\"";
        out += detail::json_escape(hw.throttle);
        out += "\",\"pstate\":";
        out += hw.pstate >= 0 ? std::to_string(hw.pstate) : std::string("null");
        out += ",\"age_s\":";
        out += format_double_fixed(hw.age_s, 1);
        out += "}";
    } else {
        out += "null";
    }
    out += ",\"req_ledger\":[";
    bool first = true;
    for (const auto& r : ledger) {
        if (!first) out += ",";
        first = false;
        out += "{\"id\":\"";
        out += detail::json_escape(r.id);
        out += "\",\"t\":";
        out += format_double_fixed(r.started_epoch, 1);
        out += ",\"p\":";
        out += std::to_string(r.prompt_tokens);
        out += ",\"c\":";
        out += std::to_string(r.cached_tokens);
        out += ",\"g\":";
        out += std::to_string(r.completion_tokens);
        out += ",\"pf\":";
        out += format_double_fixed(r.prefill_sec, 3);
        out += ",\"dc\":";
        out += format_double_fixed(r.decode_sec, 3);
        out += ",\"tt\":";
        out += format_double_fixed(r.ttft_sec, 3);
        out += ",\"pft\":";
        out += format_double_fixed(r.pf_tps, 1);
        out += ",\"dct\":";
        out += format_double_fixed(r.dec_tps, 1);
        out += ",\"f\":\"";
        out += detail::json_escape(r.finish);
        out += "\",\"o\":\"";
        out += r.outcome;
        out += "\"";
        if (!r.err.empty()) {
            out += ",\"e\":\"";
            out += detail::json_escape(r.err);
            out += "\"";
        }
        out += "}";
    }
    out += "]";
    out += ",\"wake\":{\"failures\":";
    out += std::to_string(detail::wake_failures_count());
    out += ",\"last_error\":\"";
    out += detail::json_escape(detail::last_wake_error());
    out += "\"}";
    return out;
}

std::string format_metrics_json(const ServeEngine* eng, const ServerConfig& cfg, double hit_ratio,
                                const ServeEngineStats& st, bool sleep_failed, const std::string& capabilities,
                                size_t io_depth, size_t gpu_depth) {
    const std::string esc_model = detail::json_escape(cfg.model_id);
    const unsigned long long reqs_total =
        static_cast<unsigned long long>(detail::total_requests_count());
    if (sleep_failed) {
        std::string out;
        out.reserve(160 + esc_model.size());
        out += "{\"status\":\"error\",\"error\":\"cuda teardown failed\",\"sleeping\":false,\"model\":\"";
        out += esc_model;
        out += "\",\"max_ctx\":";
        out += std::to_string(cfg.max_ctx);
        out += ",\"requests_total\":";
        out += std::to_string(reqs_total);
        out += capabilities + metrics_extra_json(io_depth, gpu_depth) + "}";
        return out;
    }
    if (!eng) {
        std::string out;
        out.reserve(128 + esc_model.size());
        out += "{\"status\":\"sleeping\",\"model\":\"";
        out += esc_model;
        out += "\",\"max_ctx\":";
        out += std::to_string(cfg.max_ctx);
        out += ",\"requests_total\":";
        out += std::to_string(reqs_total);
        out += capabilities + metrics_extra_json(io_depth, gpu_depth) + "}";
        return out;
    }
    const auto rc = st.radix;
    const uint64_t exp_tot = st.expert_cache_hits + st.expert_cache_misses;
    const double exp_hr = exp_tot > 0 ? (100.0 * static_cast<double>(st.expert_cache_hits) / exp_tot) : 0.0;
    const uint64_t dec_tot = st.decode_expert_hits + st.decode_expert_misses;
    const double dec_hr = dec_tot > 0 ? (100.0 * static_cast<double>(st.decode_expert_hits) / dec_tot) : 0.0;
    const double avg_al = st.spec_rounds > 0 ? (1.0 + static_cast<double>(st.spec_accepted) / st.spec_rounds) : 0.0;
    const double uniq_mib = static_cast<double>(rc.unique_ram_bytes) / (1024.0 * 1024.0);
    const double logi_mib = static_cast<double>(rc.logical_ram_bytes) / (1024.0 * 1024.0);
    const double saved_mib = std::max(0.0, logi_mib - uniq_mib);
    const double disk_mib = static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0);
    const double disk_budget_mib = static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0);

    std::string out;
    out.reserve(1024 + esc_model.size());
    out += "{\"status\":\"awake\",\"model\":\"";
    out += esc_model;
    out += "\",\"cuda_healthy\":";
    out += eng->is_cuda_healthy() ? "true" : "false";
    if (!eng->is_cuda_healthy()) {
        out += ",\"cuda_error\":\"";
        out += detail::json_escape(eng->cuda_error_message());
        out += "\"";
    }
    out += ",\"max_ctx\":";
    out += std::to_string(cfg.max_ctx);
    out += ",\"host_pin_ratio\":";
    out += eng->host_pin_ratio < 0 ? "null" : std::to_string(eng->host_pin_ratio);
    out += capabilities;
    out += ",\"kv_spill_pages\":" + std::to_string(st.kv_spill_pages);
    out += ",\"prefix_cache_hit_ratio\":";
    out += hit_ratio < 0 ? "null" : std::to_string(hit_ratio);
    out += ",\"current_pos\":";
    out += std::to_string(eng->current_pos());
    out += ",\"active_expert_slots\":";
    out += std::to_string(eng->active_expert_slots());
    out += ",\"requests_total\":";
    out += std::to_string(reqs_total);
    out += ",\"tokens_processed\":";
    out += std::to_string(st.tokens_processed);
    out += ",\"expert_cache\":{\"hits\":";
    out += std::to_string(st.expert_cache_hits);
    out += ",\"misses\":";
    out += std::to_string(st.expert_cache_misses);
    out += ",\"hit_rate_pct\":";
    out += format_double_fixed(exp_hr, 2);
    out += ",\"decode_hits\":";
    out += std::to_string(st.decode_expert_hits);
    out += ",\"decode_misses\":";
    out += std::to_string(st.decode_expert_misses);
    out += ",\"decode_hit_rate_pct\":";
    out += format_double_fixed(dec_hr, 2);
    out += "},\"speculative\":{\"enabled\":";
    out += eng->has_drafter() ? "true" : "false";
    out += ",\"rounds\":";
    out += std::to_string(st.spec_rounds);
    out += ",\"drafted\":";
    out += std::to_string(st.spec_drafted);
    out += ",\"accepted\":";
    out += std::to_string(st.spec_accepted);
    out += ",\"avg_tokens_per_round\":";
    out += format_double_fixed(avg_al, 3);
    out += ",\"branch_b_wins\":";
    out += std::to_string(st.spec_branch_b_wins);
    out += ",\"grammar_forced_tokens\":";
    out += std::to_string(st.grammar_forced_tokens);
    out += "},\"radix_prefix_cache\":{\"nodes\":";
    out += std::to_string(rc.radix_nodes);
    out += ",\"checkpoints\":";
    out += std::to_string(rc.checkpoints);
    out += ",\"unique_kv_pages\":";
    out += std::to_string(rc.unique_kv_pages);
    out += ",\"logical_kv_pages\":";
    out += std::to_string(rc.logical_kv_pages);
    out += ",\"unique_ram_mib\":";
    out += format_double_fixed(uniq_mib, 2);
    out += ",\"logical_ram_mib\":";
    out += format_double_fixed(logi_mib, 2);
    out += ",\"dedup_saved_mib\":";
    out += format_double_fixed(saved_mib, 2);
    out += ",\"hits\":";
    out += std::to_string(rc.hits);
    out += ",\"misses\":";
    out += std::to_string(rc.misses);
    out += ",\"tokens_saved\":";
    out += std::to_string(rc.cached_tokens_total);
    out += ",\"evictions\":";
    out += std::to_string(rc.evictions);
    out += ",\"disk_enabled\":";
    out += rc.disk_enabled ? "true" : "false";
    out += ",\"disk_checkpoints\":";
    out += std::to_string(rc.disk_checkpoints);
    out += ",\"disk_mib\":";
    out += format_double_fixed(disk_mib, 2);
    out += ",\"disk_budget_mib\":";
    out += format_double_fixed(disk_budget_mib, 2);
    out += ",\"disk_saves\":";
    out += std::to_string(rc.disk_saves);
    out += ",\"disk_hits\":";
    out += std::to_string(rc.disk_hits);
    out += ",\"disk_evictions\":";
    out += std::to_string(rc.disk_evictions);
    out += ",\"disk_corrupt_deleted\":";
    out += std::to_string(rc.disk_corrupt_deleted);
    out += ",\"disk_skipped_low_space\":";
    out += std::to_string(rc.disk_skipped_low_space);
    out += "}" + metrics_extra_json(io_depth, gpu_depth) + "}";
    return out;
}

constexpr uint64_t kMaxRequestDecodedImageBytes = 64ull * 1024ull * 1024ull;  // 64 MiB RGB budget per request

}  // namespace

void set_decode_step_hook(const void* ctx, DecodeStepFn fn) {
    std::lock_guard<std::mutex> lk(g_decode_step_mu);
    g_decode_step_ctx = (fn != nullptr) ? ctx : nullptr;
    g_decode_step_fn = (ctx != nullptr) ? fn : nullptr;
}

namespace detail {

uint64_t next_random_seed() {
    static thread_local std::mt19937_64 seed_rng{std::random_device{}()};
    return seed_rng() ^ (total_requests_count() * 0x9E3779B97F4A7C15ull);
}

void Metrics::publish(bool sleep_failed) {
    // A subsequent wake can choose a different cap. Never reuse stale stats.
    const bool available = !sleep_failed && (!hooks.is_awake || hooks.is_awake());
    const ServeEngine* eng = available && hooks.peek_engine ? hooks.peek_engine() : nullptr;
    if (eng && !eng->valid()) eng = nullptr;
    stats = eng ? eng->stats() : ServeEngineStats{};
    const auto capabilities = capability_fields(eng && eng->is_cuda_healthy() ? stats : ServeEngineStats{});
    auto next = std::make_shared<MetricsSnapshot>(MetricsSnapshot{
        sleep_failed ? 503 : 200,
        sleep_failed ? "Service Unavailable" : "OK",
        format_metrics_json(eng, cfg, hit_ratio, stats, sleep_failed, capabilities,
                            io_queue_depth.load(std::memory_order_relaxed),
                            gpu_queue_depth.load(std::memory_order_relaxed)),
        R"({"object":"list","data":[{"id":")" + json_escape(cfg.model_id) +
            R"(","object":"model","owned_by":"extensa","max_model_len":)" +
            std::to_string(cfg.max_ctx) + capabilities + "}]}",
    });
    snapshot.store(std::move(next), std::memory_order_release);
    next_update = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
}

SseKeepalive::SseKeepalive(socket_t fd, uint32_t interval_ms) : fd_(fd), interval_(interval_ms) {
    if (!interval_ms) return;
    try {
        worker_ = std::thread([this] { run(); });
    } catch (...) {
        // HTTP 200 is committed. Prefill can continue without heartbeats.
        std::fprintf(stderr, "[extensa-srv] could not start SSE keepalive worker\n");
    }
}

SseKeepalive::~SseKeepalive() {
    finish();
}

bool SseKeepalive::finish() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
    return !send_failed_;
}

bool SseKeepalive::client_gone() {
    std::unique_lock<std::mutex> lk(mu_, std::try_to_lock);
    return lk.owns_lock() && (send_failed_ || is_client_disconnected(fd_));
}

void SseKeepalive::run() {
    std::unique_lock<std::mutex> lk(mu_);
    while (!cv_.wait_for(lk, interval_, [this] { return stop_; })) {
        if (server_stop_flag().load(std::memory_order_acquire)) return;
        if (!send_chunked_frame(fd_, ": keepalive\n\n")) {
            send_failed_ = true;
            return;
        }
    }
}

bool validate_request_images(std::vector<RawImagePayload>& images,
                             const ServeEngine& engine,
                             std::string& err) {
    if (images.empty()) return true;
    if (!engine.supports_vision()) {
        err = "active model backend does not support image inputs";
        return false;
    }
    uint64_t total_rgb_bytes = 0;
    for (auto& img : images) {
        std::string img_err;
        if (!engine.validate_image(img, img_err)) {
            err = "failed to decode image (" + img.media_type + "): " + img_err;
            return false;
        }
        const uint64_t rgb_bytes =
            !img.decoded_rgb.empty()
                ? static_cast<uint64_t>(img.decoded_rgb.size())
                : (static_cast<uint64_t>(img.decoded_width) * img.decoded_height * 3ull);
        if (rgb_bytes > kMaxRequestDecodedImageBytes ||
            total_rgb_bytes > kMaxRequestDecodedImageBytes - rgb_bytes) {
            err = "total decoded image memory exceeds 64 MiB per-request limit";
            return false;
        }
        total_rgb_bytes += rgb_bytes;
    }
    return true;
}

bool parse_and_validate_openai_sampling(const json::Value& root,
                                        const ServerConfig& cfg,
                                        bool use_max_output_tokens_key,
                                        uint32_t& out_max_tokens,
                                        SamplingParams& out_sampling,
                                        std::string& err) {
    out_max_tokens = cfg.default_max_tokens;
    const json::Value* mt = nullptr;
    if (use_max_output_tokens_key) {
        mt = root.get("max_output_tokens");
        if (!mt || mt->is_null()) mt = root.get("max_tokens");
    } else {
        mt = root.get("max_completion_tokens");
        if (!mt || mt->is_null()) mt = root.get("max_tokens");
    }
    if (mt && !mt->is_null()) {
        if (!mt->is_int()) {
            err = "max_tokens must be a positive integer";
            return false;
        }
        const int64_t v = mt->as_i64(-1);
        if (v <= 0) {
            err = "max_tokens must be a positive integer";
            return false;
        }
        out_max_tokens = static_cast<uint32_t>(
            std::min<int64_t>(v, static_cast<int64_t>(std::numeric_limits<uint32_t>::max())));
    }

    out_sampling.seed = next_random_seed();
    out_sampling.temperature = cfg.default_temperature;
    out_sampling.top_p = cfg.default_top_p;
    out_sampling.top_k = cfg.default_top_k;
    out_sampling.repetition_penalty = 1.0f;

    if (const auto* t = root.get("temperature"); t && !t->is_null()) {
        if (!t->is_number()) { err = "temperature must be a number"; return false; }
        const double tv = t->as_f64(-1.0);
        if (!std::isfinite(tv) || tv < 0.0) {
            err = "temperature must be a finite number >= 0";
            return false;
        }
        out_sampling.temperature = static_cast<float>(tv);
    }
    if (const auto* tp = root.get("top_p"); tp && !tp->is_null()) {
        if (!tp->is_number()) { err = "top_p must be a number"; return false; }
        const double tpv = tp->as_f64(-1.0);
        if (!std::isfinite(tpv) || tpv <= 0.0 || tpv > 1.0) {
            err = "top_p must be a finite number in (0, 1]";
            return false;
        }
        out_sampling.top_p = static_cast<float>(tpv);
    }
    if (const auto* tk = root.get("top_k"); tk && !tk->is_null()) {
        if (!tk->is_number()) { err = "top_k must be a number"; return false; }
        const int64_t tkv = tk->as_i64(-1);
        if (tkv < 0 || tkv > std::numeric_limits<int32_t>::max()) {
            err = "top_k must be a non-negative integer";
            return false;
        }
        out_sampling.top_k = static_cast<int32_t>(tkv);
    }
    if (const auto* rp = root.get("repetition_penalty"); rp && !rp->is_null()) {
        if (!rp->is_number()) { err = "repetition_penalty must be a number"; return false; }
        const double rpv = rp->as_f64(-1.0);
        if (!std::isfinite(rpv) || rpv <= 0.0) {
            err = "repetition_penalty must be a finite number > 0";
            return false;
        }
        out_sampling.repetition_penalty = static_cast<float>(rpv);
    }
    if (const auto* sd = root.get("seed"); sd && !sd->is_null()) {
        if (!sd->is_number()) { err = "seed must be an integer"; return false; }
        out_sampling.seed = static_cast<uint64_t>(sd->as_i64(0));
    }
    return true;
}

// Shared prefill + speculative/token decode + cancellation + stop-filter + incremental tool-call core.
void run_generation(socket_t fd,
                    GenerationParams& params,
                    ServeEngine& engine,
                    const tokenizer::TiktokenTokenizer& tok,
                    const GenerationCallbacks& cb,
                    GenerationResult& res,
                    Metrics& metrics) {
    res = GenerationResult{};
    const auto t_enter = std::chrono::steady_clock::now();
    const double started_epoch =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::optional<std::chrono::steady_clock::time_point> t_first_tok;
    // Records every exit (including cancellation, shutdown and error) into the dashboard ledger.
    struct PerfExitGuard {
        const std::string& req_id;
        double started_epoch;
        std::chrono::steady_clock::time_point t_enter;
        const std::optional<std::chrono::steady_clock::time_point>& t_first_tok;
        const GenerationResult& res;
        ~PerfExitGuard() {
            ReqRecord rec;
            rec.id = req_id;
            rec.started_epoch = started_epoch;
            rec.prompt_tokens = res.prompt_tokens;
            rec.cached_tokens = res.cached_tokens;
            rec.completion_tokens = res.completion_tokens;
            rec.prefill_sec = res.prefill_sec;
            rec.decode_sec = res.decode_sec;
            rec.ttft_sec = t_first_tok ? std::chrono::duration<double>(*t_first_tok - t_enter).count() : -1.0;
            const uint32_t new_pf = (res.prompt_tokens >= res.cached_tokens) ? res.prompt_tokens - res.cached_tokens : 0u;
            rec.pf_tps = res.prefill_sec > 0 ? double(new_pf) / std::max(res.prefill_sec, 1e-6) : 0.0;
            rec.dec_tps = res.decode_sec > 0 ? res.completion_tokens / res.decode_sec : 0.0;
            rec.finish = stop_reason_log_label(res.stop_reason);
            rec.outcome = (!res.client_alive || res.stop_reason == StopReasonKind::Cancelled || res.prefill_cancelled)
                              ? 'c'
                              : (res.stop_reason == StopReasonKind::Error || res.prefill_failed) ? 'e'
                                                                                                 : 'o';
            if (rec.outcome == 'e' && !res.err.empty()) {
                rec.err = res.err.substr(0, 160);
            }
            perf::record_request(rec);
        }
    } perf_guard{params.req_id, started_epoch, t_enter, t_first_tok, res};

    std::vector<uint32_t> turn_bounds;
    std::vector<uint32_t> priority_bounds;
    const auto prompt_ids = tok.encode_chat(params.messages, params.chat_opts, &turn_bounds, &priority_bounds);
    if (prompt_ids.empty() || prompt_ids.size() >= engine.max_ctx()) {
        res.prompt_invalid = true;
        res.err = "prompt empty or exceeds context length";
        return;
    }

    uint32_t sys_prefix_hint = 0;
    std::vector<uint32_t> extra_ckpt_hints;
    compute_prefix_hints_from_boundaries(params.messages, params.tools_enabled,
                                         static_cast<uint32_t>(prompt_ids.size()),
                                         turn_bounds, priority_bounds,
                                         sys_prefix_hint, extra_ckpt_hints);

    std::optional<SseKeepalive> keepalive;
    if (cb.on_stream_open) {
        if (!cb.on_stream_open()) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            return;
        }
        if (cb.keepalive_ms) {
            compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 5000);
            keepalive.emplace(fd, cb.keepalive_ms);
        }
    }

    struct SocketCancelCtx {
        socket_t fd;
        SseKeepalive* keepalive;
        bool disconnected{false};
    };
    SocketCancelCtx cancel_ctx{fd, keepalive ? &*keepalive : nullptr};
    CancelCheck cancel_check{
        [](void* p) -> bool {
            if (server_stop_flag().load(std::memory_order_acquire)) return true;
            auto* c = static_cast<SocketCancelCtx*>(p);
            if (!c->disconnected)
                c->disconnected = c->keepalive ? c->keepalive->client_gone() : is_client_disconnected(c->fd);
            return c->disconnected;
        },
        &cancel_ctx,
    };

    // Let each protocol terminate a live stream with its normal error frame.
    auto shutting_down = [&]() {
        if (cancel_ctx.disconnected || !server_stop_flag().load(std::memory_order_acquire)) return false;
        res.stop_reason = StopReasonKind::Error;
        res.err = "server shutting down";
        return true;
    };

    // Batched + Radix Tree prefix-cached prefill with mid-prefill disconnect cancellation.
    const auto t_pf0 = std::chrono::steady_clock::now();
    std::vector<int32_t> expanded_ids;
    bool pf_ok = false;
    if (!params.images.empty()) {
        pf_ok = engine.prefill_multimodal_raw(prompt_ids, params.images, expanded_ids, res.cached_tokens, res.err,
                                              sys_prefix_hint, cancel_check, &res.prefill_cancelled);
        res.prompt_tokens = static_cast<uint32_t>(expanded_ids.empty() ? prompt_ids.size() : expanded_ids.size());
    } else {
        res.prompt_tokens = static_cast<uint32_t>(prompt_ids.size());
        pf_ok = engine.prefill_cached(prompt_ids, res.cached_tokens, res.err,
                                      sys_prefix_hint, extra_ckpt_hints,
                                      cancel_check, &res.prefill_cancelled);
    }
    // A partial heartbeat can fail after the final poll, even on prefill error.
    if (keepalive) {
        if (!keepalive->finish()) cancel_ctx.disconnected = true;
        compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 30000);
    }
    res.client_alive = !cancel_ctx.disconnected;
    const uint32_t max_tokens = (res.prompt_tokens < engine.max_ctx())
                                    ? std::min<uint32_t>(params.max_tokens, engine.max_ctx() - res.prompt_tokens)
                                    : 0u;
    res.prefill_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    metrics.hit_ratio = pf_ok && res.prompt_tokens ? double(res.cached_tokens) / res.prompt_tokens : -1;
    metrics.publish();
    const auto& st = metrics.stats;
    const auto evictions = st.radix.evictions - std::min(st.radix.evictions, metrics.previous_evictions);
    metrics.previous_evictions = st.radix.evictions;
    if (pf_ok && res.prompt_tokens > 8192 && 2ull * res.cached_tokens < res.prompt_tokens) {
        const auto& ids = expanded_ids.empty() ? prompt_ids : expanded_ids;
        uint64_t hash = 14695981039346656037ull;
        for (size_t i = 0; i < std::min<size_t>(sys_prefix_hint, ids.size()); ++i)
            hash = (hash ^ static_cast<uint32_t>(ids[i])) * 1099511628211ull;
        std::fprintf(stderr, "[extensa-srv] prefix_divergence req=%s prompt=%u cached=%u live_idx=%d radix_idx=%d "
                     "head_hash=%016llx reasoning_effort=%s tools=%zu ram_evictions_delta=%llu host_mem_available_mib=%llu\n",
                     params.req_id.c_str(), res.prompt_tokens, res.cached_tokens, st.live_lcp, st.radix_lcp,
                     static_cast<unsigned long long>(hash), params.chat_opts.reasoning_effort.c_str(),
                     params.chat_opts.tools.size(), static_cast<unsigned long long>(evictions),
                     static_cast<unsigned long long>(query_host_mem_info().available_bytes >> 20));
    }
    if (!pf_ok) {
        if (res.prefill_cancelled && shutting_down()) return;
        if (res.prefill_cancelled) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            std::fprintf(stderr, "[extensa-srv] req=%s prompt=%u/%uc cancelled during prefill (%.2fs)\n",
                         params.req_id.c_str(), res.prompt_tokens, res.cached_tokens, res.prefill_sec);
        } else if (!params.images.empty() && res.prompt_tokens >= engine.max_ctx()) {
            // Engine rejected multimodal expansion before mutating KV state; return 400 (or stream error) cleanly.
            if (res.err.empty()) res.err = "prompt exceeds context length after image expansion";
            if (cb.on_stream_open) {
                res.stop_reason = StopReasonKind::Error;
            } else {
                res.prompt_invalid = true;
            }
        } else {
            res.prefill_failed = true;
            res.stop_reason = StopReasonKind::Error;
        }
        return;
    }

    if (res.prompt_tokens >= engine.max_ctx()) {
        res.err = "prompt exceeds context length after image expansion";
        if (cb.on_stream_open) {
            res.stop_reason = StopReasonKind::Error;
        } else {
            res.prompt_invalid = true;
        }
        return;
    }

    if (cancel_check.is_cancelled()) {
        if (shutting_down()) return;
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
        std::fprintf(stderr, "[extensa-srv] req=%s prompt=%u/%uc cancelled after prefill\n",
                     params.req_id.c_str(), res.prompt_tokens, res.cached_tokens);
        return;
    }

    if (cb.on_prefill_done && !cb.on_prefill_done(res.prompt_tokens, res.cached_tokens)) {
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
        return;
    }

    const int32_t eos_id = tok.eos_token_id();
    const int32_t eot_id = tok.eot_token_id();
    const int32_t think_start_id = tok.special_id("<think>");
    const int32_t think_end_id = tok.special_id("</think>");
    bool in_think = (params.chat_opts.reasoning_effort != "off" && think_start_id >= 0);
    bool saw_think_end = false;
    uint32_t think_span_tokens = 0;

    // Keep <think>...</think> unconstrained; activate grammar / tool_choice on first token after </think>.
    if (params.grammar_runner) {
        params.grammar_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }
    if (params.tool_choice_runner) {
        params.tool_choice_runner->set_activate_after((in_think && think_end_id >= 0) ? think_end_id : -1);
    }

    const int32_t tool_call_open_id =
        params.tools_enabled ? tok.special_id("<tool_call>") : -1;
    const int32_t tool_call_close_id =
        params.tools_enabled ? tok.special_id("</tool_call>") : -1;
    StreamingToolCallParser tool_parser(params.tools_enabled ? &params.tool_schemas : nullptr);
    StopSequenceFilter stop_filter(std::move(params.stop_sequences));
    std::vector<ToolStreamEvent> tool_events;
    bool in_tool = false;
    bool saw_any_tool_open = false;
    bool stopped_by_disable_parallel = false;
    std::string utf8_pending;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    res.stop_reason = StopReasonKind::MaxTokens;

    static const bool spec_round_timing_on = [] {
        const char* e = std::getenv("EXTENSA_SPEC_ROUND_TIMING");
        return (e != nullptr && e[0] != '\0' && std::atoi(e) != 0);
    }();
    const auto t_dec0 = std::chrono::steady_clock::now();
    const ServeEngineStats stats_before = engine.stats();
    const uint64_t spec_rounds_before = stats_before.spec_rounds;
    const uint64_t spec_acc_before = stats_before.spec_accepted;

    auto dispatch_tool_events = [&]() -> bool {
        for (const auto& ev : tool_events) {
            if (cb.on_tool_event && !cb.on_tool_event(ev)) {
                res.client_alive = false;
                res.stop_reason = StopReasonKind::Cancelled;
                tool_events.clear();
                return false;
            }
            if (!t_first_tok) t_first_tok = std::chrono::steady_clock::now();
        }
        tool_events.clear();
        return true;
    };

    auto emit_delta_text = [&](bool is_reasoning, std::string_view text) -> bool {
        if (text.empty()) return true;
        if (is_reasoning) res.full_reasoning.append(text.data(), text.size());
        else res.full_content.append(text.data(), text.size());
        if (cb.on_text_delta && !cb.on_text_delta(is_reasoning, text)) {
            res.client_alive = false;
            res.stop_reason = StopReasonKind::Cancelled;
            return false;
        }
        if (!t_first_tok) t_first_tok = std::chrono::steady_clock::now();
        return true;
    };

    auto emit_generated_tok = [&](int32_t next_tok) -> bool {
        generated.push_back(next_tok);
        if (params.grammar_runner) {
            (void) params.grammar_runner->accept_token(next_tok);
        }
        if (params.tool_choice_runner) {
            (void) params.tool_choice_runner->accept_token(next_tok);
        }
        if (!in_tool && think_end_id >= 0 && next_tok == think_end_id) {
            if (in_think && !saw_think_end) {
                saw_think_end = true;
                think_span_tokens = static_cast<uint32_t>(generated.size() - 1u);
            }
            if (!utf8_pending.empty()) {
                if (!emit_delta_text(/*is_reasoning=*/true, utf8_pending)) return false;
                utf8_pending.clear();
            }
            in_think = false;
            return true;
        }
        if (!in_tool && think_start_id >= 0 && next_tok == think_start_id) {
            in_think = true;
            return true;
        }
        if (!in_think && tool_call_open_id >= 0 && next_tok == tool_call_open_id) {
            if (!in_tool) {
                if (!utf8_pending.empty()) {
                    std::string safe_out;
                    const bool matched_stop = stop_filter.push(utf8_pending, safe_out);
                    utf8_pending.clear();
                    if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) return false;
                    if (matched_stop) {
                        res.stop_reason = StopReasonKind::StopSequence;
                        res.matched_stop_sequence = stop_filter.matched_stop();
                        res.has_matched_stop = true;
                        return false;
                    }
                }
                std::string held;
                stop_filter.flush(held);
                if (!held.empty() && !emit_delta_text(/*is_reasoning=*/false, held)) return false;
                in_tool = true;
                saw_any_tool_open = true;
            }
            tool_parser.on_tool_open(tool_events);
            return dispatch_tool_events();
        }
        if (in_tool && tool_call_close_id >= 0 && next_tok == tool_call_close_id) {
            if (!utf8_pending.empty()) {
                tool_parser.on_text(utf8_pending, tool_events);
                utf8_pending.clear();
            }
            tool_parser.on_tool_close(tool_events);
            in_tool = false;
            if (!dispatch_tool_events()) return false;
            if (params.tool_choice_runner && params.tool_choice_runner->should_stop_after_tool()) {
                stopped_by_disable_parallel = true;
                res.stop_reason = StopReasonKind::ToolCalls;
                return false;
            }
            return true;
        }

        const auto piece = tok.decode_token(next_tok);
        if (in_think && !in_tool && !piece.empty() && tok.special_id(piece) != next_tok) ++res.reasoning_tokens;
        utf8_pending += piece;
        const std::string ready = drain_valid_utf8(utf8_pending);
        if (!ready.empty()) {
            if (in_think) {
                return emit_delta_text(/*is_reasoning=*/true, ready);
            }
            if (in_tool) {
                tool_parser.on_text(ready, tool_events);
                return dispatch_tool_events();
            }
            std::string safe_out;
            const bool matched_stop = stop_filter.push(ready, safe_out);
            if (!safe_out.empty() && !emit_delta_text(/*is_reasoning=*/false, safe_out)) {
                return false;
            }
            if (matched_stop) {
                res.stop_reason = StopReasonKind::StopSequence;
                res.matched_stop_sequence = stop_filter.matched_stop();
                res.has_matched_stop = true;
                return false;
            }
        }
        return true;
    };

    if (max_tokens > 0 && !cancel_check.is_cancelled()) {
        int32_t cur_tok = -1;
        if (!engine.sample_next(params.sampling, generated, cur_tok, res.err,
                                params.grammar_runner.get(), params.tool_choice_runner.get())) {
            res.stop_reason = StopReasonKind::Error;
        } else if (cur_tok == eos_id || cur_tok == eot_id) {
            res.stop_reason = StopReasonKind::Eos;
        } else if (emit_generated_tok(cur_tok)) {
            std::vector<int32_t> step_toks;
            const DecodeStepFn decode_step = decode_step_hook_for(engine.ctx);
            while (generated.size() < max_tokens && res.client_alive) {
                if (std::chrono::steady_clock::now() >= metrics.next_update) metrics.publish();
                if (cancel_check.is_cancelled()) {
                    if (shutting_down()) return;
                    // Only the poll after a fully emitted step qualifies. A failed send exits the loop.
                    res.cancel_decode(engine, !step_toks.empty() && params.images.empty() && !server_stop_flag().load(),
                                      prompt_ids, generated, res.err);
                    break;
                }
                if (engine.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!engine.speculative_step(cur_tok, rem, params.sampling, generated, step_toks, res.err,
                                                 params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    bool stop_now = false;
                    for (int32_t t : step_toks) {
                        if (t == eos_id || t == eot_id) {
                            res.stop_reason = StopReasonKind::Eos;
                            stop_now = true;
                            break;
                        }
                        if (!emit_generated_tok(t)) {
                            stop_now = true;
                            break;
                        }
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (stop_now) break;
                } else if (decode_step != nullptr) {
                    if (!decode_step(engine.ctx, cur_tok, params.sampling, generated, cur_tok, res.err,
                                     params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) {
                        res.stop_reason = StopReasonKind::Eos;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                } else {
                    if (!engine.forward_token(cur_tok, /*compute_logits=*/true, res.err)) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (!engine.sample_next(params.sampling, generated, cur_tok, res.err,
                                            params.grammar_runner.get(), params.tool_choice_runner.get())) {
                        res.stop_reason = StopReasonKind::Error;
                        break;
                    }
                    if (cur_tok == eos_id || cur_tok == eot_id) {
                        res.stop_reason = StopReasonKind::Eos;
                        break;
                    }
                    if (!emit_generated_tok(cur_tok)) break;
                }
            }
        }
    } else if (max_tokens > 0) {
        if (shutting_down()) return;
        res.client_alive = false;
        res.stop_reason = StopReasonKind::Cancelled;
    }

    // Flush any held-back stop-filter suffix when generation ended without hitting a stop sequence or error.
    if (res.client_alive && !in_tool && !res.has_matched_stop && res.stop_reason != StopReasonKind::Error) {
        if (!utf8_pending.empty()) {
            const std::string sanitized_tail = sanitize_utf8_for_json(utf8_pending);
            if (in_think) {
                emit_delta_text(/*is_reasoning=*/true, sanitized_tail);
            } else {
                std::string safe_out;
                const bool matched_stop = stop_filter.push(sanitized_tail, safe_out);
                if (!safe_out.empty()) emit_delta_text(/*is_reasoning=*/false, safe_out);
                if (matched_stop) {
                    res.stop_reason = StopReasonKind::StopSequence;
                    res.matched_stop_sequence = stop_filter.matched_stop();
                    res.has_matched_stop = true;
                }
            }
            utf8_pending.clear();
        }
        if (res.client_alive && !res.has_matched_stop) {
            std::string tail;
            stop_filter.flush(tail);
            if (!tail.empty()) {
                emit_delta_text(/*is_reasoning=*/false, tail);
            }
        }
    }

    if (in_tool || saw_any_tool_open) {
        if (in_tool && !utf8_pending.empty()) {
            tool_parser.on_text(sanitize_utf8_for_json(utf8_pending), tool_events);
            utf8_pending.clear();
            if (res.client_alive) dispatch_tool_events();
            else tool_events.clear();
        }
        tool_parser.finish(tool_events);
        if (res.client_alive) dispatch_tool_events();
        else tool_events.clear();

        if (tool_parser.emitted_any_tool()) {
            res.tool_calls = tool_parser.completed_calls();
            if (res.stop_reason == StopReasonKind::Eos || stopped_by_disable_parallel ||
                (res.stop_reason == StopReasonKind::MaxTokens && tool_parser.all_valid())) {
                res.stop_reason = StopReasonKind::ToolCalls;
            }
        } else if (res.client_alive && res.stop_reason != StopReasonKind::Error) {
            // Malformed before any tool started: fall back cleanly to plain content.
            emit_delta_text(/*is_reasoning=*/false, tool_parser.raw_text());
        }
    }

    res.completion_tokens = static_cast<uint32_t>(generated.size());
    res.decode_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const ServeEngineStats stats_after = engine.stats();
    res.spec_rounds = stats_after.spec_rounds - spec_rounds_before;
    res.spec_accepted = stats_after.spec_accepted - spec_acc_before;
    if (spec_round_timing_on && res.spec_rounds > 0u) {
        const double nr = static_cast<double>(res.spec_rounds);
        const uint64_t sam_r = stats_after.spec_sam_rounds - stats_before.spec_sam_rounds;
        const double avg_v = static_cast<double>(stats_after.spec_v_sum - stats_before.spec_v_sum) / nr;
        const double avg_al = 1.0 + static_cast<double>(res.spec_accepted) / nr;
        const double draft_ms = (stats_after.prof_dflash_draft_ms - stats_before.prof_dflash_draft_ms) / nr;
        const double verify_ms = (stats_after.wall_target_fwd_ms - stats_before.wall_target_fwd_ms) / nr;
        const double accept_ms = (stats_after.wall_accept_ms - stats_before.wall_accept_ms) / nr;
        const double roll_ms = (stats_after.prof_dflash_rollback_ms - stats_before.prof_dflash_rollback_ms) / nr;
        const double commit_ms = (stats_after.prof_dflash_commit_ms - stats_before.prof_dflash_commit_ms) / nr;
        const double total_ms = (res.decode_sec * 1000.0) / nr;
        const double host_gap_ms = std::max(0.0, total_ms - draft_ms - verify_ms - accept_ms - roll_ms - commit_ms);
        std::fprintf(stderr,
                     "[spec-timing] req=%s rounds=%llu sam=%llu avg_V=%.2f avg_AL=%.2f | "
                     "total=%.3f ms/r (draft=%.3f verify=%.3f accept=%.3f rollback=%.3f commit=%.3f host_gap=%.3f)\n",
                     params.req_id.c_str(), static_cast<unsigned long long>(res.spec_rounds),
                     static_cast<unsigned long long>(sam_r), avg_v, avg_al, total_ms,
                     draft_ms, verify_ms, accept_ms, roll_ms, commit_ms, host_gap_ms);
    }

    // Prepare idle <think>-strip prefix compaction candidate when Qwen4 generated a non-empty
    // <think>...</think> block followed by visible output (and client history doesn't preserve thinking).
    const bool clean_finish =
        res.client_alive && !is_result_dirty(res) &&
        (res.stop_reason == StopReasonKind::Eos || res.stop_reason == StopReasonKind::ToolCalls ||
         res.stop_reason == StopReasonKind::MaxTokens || res.stop_reason == StopReasonKind::StopSequence);
    const bool anthropic_tool_loop = params.is_anthropic_messages && !res.tool_calls.empty();
    if (idle_think_compact_enabled() && engine.supports_idle_compact() &&
        params.images.empty() && params.chat_opts.add_generation_prompt &&
        tokenizer::qwen4_template_effort(params.chat_opts.reasoning_effort) != "off" &&
        clean_finish && saw_think_end && !in_think && think_span_tokens > 0u &&
        !anthropic_tool_loop &&
        think_start_id >= 0 && !prompt_ids.empty() && prompt_ids.back() == think_start_id &&
        (!trim_ws(res.full_content).empty() || !res.tool_calls.empty())) {
        bool client_preserves_thinking = false;
        if (params.chat_opts.preserve_thinking) {
            for (const auto& m : params.messages) {
                if (m.role == "assistant" && !trim_ws(m.reasoning_content).empty()) {
                    client_preserves_thinking = true;
                    break;
                }
            }
        }
        if (!client_preserves_thinking) {
            // Defer tool-arg parsing and suffix BPE encoding until after the HTTP response socket closes.
            PendingThinkCompact job;
            job.base_tokens = prompt_ids;
            job.raw_content = res.full_content;
            job.raw_tool_calls = res.tool_calls;
            job.think_tokens = think_span_tokens;
            res.pending_compact = std::move(job);
        }
    }

    const uint32_t new_pf_tokens =
        (res.prompt_tokens >= res.cached_tokens) ? (res.prompt_tokens - res.cached_tokens) : 0u;
    std::fprintf(stderr,
                 "[extensa-srv] req=%s prompt=%u/%uc (%.1f tok/s) gen=%u (%.2f tok/s%s) finish=%s\n",
                 params.req_id.c_str(), res.prompt_tokens, res.cached_tokens,
                 new_pf_tokens / std::max(res.prefill_sec, 1e-6),
                 res.completion_tokens, res.completion_tokens / std::max(res.decode_sec, 1e-6),
                 res.spec_rounds > 0
                     ? (", dflash2=" +
                        std::to_string(1.0 + static_cast<double>(res.spec_accepted) / res.spec_rounds).substr(0, 4) +
                        "/r")
                           .c_str()
                     : "",
                 stop_reason_log_label(res.stop_reason));
}

}  // namespace detail
}  // namespace extensa::server
