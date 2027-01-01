// OpenAI + Anthropic-compatible HTTP/1.1 + SSE server lifecycle:
// TCP listener, non-blocking accept thread, bounded reader pool, GPU owner loop,
// preemptible idle <think>-strip compaction, idle sleep/teardown, and clean shutdown.
//
// Wire/header parsing lives in http_server_parse.cpp; streaming generation & metrics in
// http_server_sse.cpp; API route handlers in http_server_routes.cpp.

#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/version.hpp"
#include "dashboard_html.hpp"
#include "http_server_internal.hpp"
#include "perf_stats.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace extensa::server {

namespace {

std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_req_seq{0};
std::atomic<uint64_t> g_wake_failures{0};
std::mutex g_wake_err_mu;
std::string g_last_wake_error;

void on_stop_signal() {
    g_stop.store(true, std::memory_order_relaxed);
}

// Zero-dependency systemd Type=notify helper (writes e.g. "READY=1" to $NOTIFY_SOCKET).
void sd_notify_state(const char* state) {
#ifndef _WIN32
    if (!state || state[0] == '\0') return;
    const char* sock_path = std::getenv("NOTIFY_SOCKET");
    if (!sock_path || sock_path[0] == '\0') return;
    const size_t path_len = std::strlen(sock_path);
    struct sockaddr_un addr{};
    if (path_len == 0 || path_len >= sizeof(addr.sun_path)) return;
    if (sock_path[0] != '/' && sock_path[0] != '@') return;
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path, sock_path, path_len);
    socklen_t addr_len = static_cast<socklen_t>(offsetof(struct sockaddr_un, sun_path) + path_len);
    if (sock_path[0] == '@') {
        addr.sun_path[0] = '\0';
    } else {
        addr.sun_path[path_len] = '\0';
        addr_len += 1;
    }
    const int fd = ::socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return;
    (void) ::sendto(fd, state, std::strlen(state), MSG_NOSIGNAL,
                    reinterpret_cast<const struct sockaddr*>(&addr), addr_len);
    ::close(fd);
#else
    (void) state;
#endif
}

template <typename T>
class BoundedQueue {
public:
    enum class PushStatus { Ok, Full, Closed };
    enum class PopStatus { Ok, Timeout, Closed };

    explicit BoundedQueue(size_t cap, size_t max_bytes = 0) : cap_(cap), max_bytes_(max_bytes) {}

    PushStatus push(T item, size_t item_bytes = 0) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (closed_) return PushStatus::Closed;
            if (q_.size() >= cap_) return PushStatus::Full;
            if (max_bytes_ > 0 && !q_.empty() && (queued_bytes_ > max_bytes_ || item_bytes > max_bytes_ - queued_bytes_)) {
                return PushStatus::Full;
            }
            q_.push_back(Entry{std::move(item), item_bytes});
            queued_bytes_ += item_bytes;
            approx_size_.store(q_.size(), std::memory_order_release);
        }
        cv_.notify_one();
        return PushStatus::Ok;
    }

    PopStatus pop_wait(T& out, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        const bool woke = cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                       [&]() { return !q_.empty() || closed_; });
        if (!q_.empty()) {
            out = std::move(q_.front().item);
            queued_bytes_ -= q_.front().bytes;
            q_.pop_front();
            approx_size_.store(q_.size(), std::memory_order_release);
            return PopStatus::Ok;
        }
        if (closed_) return PopStatus::Closed;
        return woke ? PopStatus::Closed : PopStatus::Timeout;
    }

    bool empty_approx() const {
        return approx_size_.load(std::memory_order_acquire) == 0u;
    }

    size_t size_approx() const {
        return approx_size_.load(std::memory_order_acquire);
    }

    void close() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
        }
        cv_.notify_all();
    }

    template <typename Fn>
    void drain(Fn&& fn) {
        std::lock_guard<std::mutex> lk(mu_);
        while (!q_.empty()) {
            fn(q_.front().item);
            q_.pop_front();
        }
        queued_bytes_ = 0;
        approx_size_.store(0u, std::memory_order_release);
    }

private:
    struct Entry {
        T item;
        size_t bytes{0};
    };
    size_t cap_;
    size_t max_bytes_{0};
    size_t queued_bytes_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Entry> q_;
    std::atomic<size_t> approx_size_{0};
    bool closed_{false};
};

struct ParsedWorkItem {
    socket_t fd{kInvalidSocket};
    HttpRequest req;
};

}  // namespace

namespace detail {

std::atomic<bool>& server_stop_flag() {
    return g_stop;
}

uint64_t next_request_seq() {
    return g_req_seq.fetch_add(1, std::memory_order_relaxed) + 1;
}

uint64_t total_requests_count() {
    return g_req_seq.load(std::memory_order_relaxed);
}

void note_wake_failure(const std::string& err) {
    g_wake_failures.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(g_wake_err_mu);
    g_last_wake_error = err;
}

uint64_t wake_failures_count() {
    return g_wake_failures.load(std::memory_order_relaxed);
}

std::string last_wake_error() {
    std::lock_guard<std::mutex> lk(g_wake_err_mu);
    return g_last_wake_error;
}

}  // namespace detail

void request_server_stop() {
    g_stop.store(true, std::memory_order_release);
}

int run_openai_server(const ServerHooks& hooks,
                      const tokenizer::TiktokenTokenizer& tokenizer,
                      const ServerConfig& cfg,
                      std::string& err) {
    if (!compat::ensure_sockets_initialized()) {
        err = "socket subsystem initialization failed";
        return 1;
    }

    g_stop.store(false);
    compat::install_stop_signal_handlers(on_stop_signal);

    const socket_t sfd = static_cast<socket_t>(::socket(AF_INET, SOCK_STREAM, 0));
    if (sfd == kInvalidSocket) {
        err = "socket() failed: " + compat::socket_error_string(compat::socket_last_error());
        return 1;
    }
    compat::set_reuse_addr(sfd);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        compat::close_socket(sfd);
        err = "invalid bind host: " + cfg.host;
        return 1;
    }
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
        const int serr = compat::socket_last_error();
        compat::close_socket(sfd);
        err = "bind(" + cfg.host + ":" + std::to_string(cfg.port) + ") failed: " + compat::socket_error_string(serr);
        return 1;
    }
    if (::listen(sfd, 64) < 0) {
        const int serr = compat::socket_last_error();
        compat::close_socket(sfd);
        err = "listen() failed: " + compat::socket_error_string(serr);
        return 1;
    }

    uint16_t bound_port = cfg.port;
    {
        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        if (::getsockname(sfd, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
            bound_port = ntohs(bound.sin_port);
        }
    }

    constexpr size_t kReaderThreads = 4u;
    BoundedQueue<socket_t> io_queue(kMaxQueuedConnections);
    BoundedQueue<ParsedWorkItem> gpu_queue(kMaxQueuedConnections, kMaxQueuedBodyBytes);
    detail::Metrics metrics{hooks, cfg};
    auto publish_metrics = [&](bool sleep_failed = false) {
        metrics.io_queue_depth.store(io_queue.size_approx(), std::memory_order_relaxed);
        metrics.gpu_queue_depth.store(gpu_queue.size_approx(), std::memory_order_relaxed);
        metrics.publish(sleep_failed);
    };
    publish_metrics();
    std::atomic<bool> sleeping_flag{hooks.is_awake ? !hooks.is_awake() : false};
    std::atomic<bool> sleep_failed_flag{false};

    // Dedicated non-blocking accept thread: NEVER calls recv/MSG_PEEK or reads HTTP headers/bodies.
    // Handles EMFILE/ENFILE with backoff and rejects overload (>64 queued) immediately with 503.
    std::thread accept_thread([&]() {
        while (!g_stop.load(std::memory_order_acquire)) {
            const int prc = compat::socket_poll_read(sfd, 250);
            if (prc == 0) continue;
            if (prc < 0) {
                if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
                break;
            }
            sockaddr_in cli{};
            socklen_t clilen = sizeof(cli);
            const socket_t cfd = static_cast<socket_t>(::accept(sfd, reinterpret_cast<sockaddr*>(&cli), &clilen));
            if (cfd == kInvalidSocket) {
                const int serr = compat::socket_last_error();
                if (compat::socket_err_is_eintr(serr)) continue;
                if (g_stop.load(std::memory_order_acquire)) break;
#ifndef _WIN32
                if (serr == EMFILE || serr == ENFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
#else
                if (serr == WSAEMFILE) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(50));
                    continue;
                }
#endif
                continue;
            }
            compat::set_tcp_nodelay(cfd);
            const auto pst = io_queue.push(cfd);
            if (pst == BoundedQueue<socket_t>::PushStatus::Full) {
                perf::record_reject();
                compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 200);
                detail::send_error_response(cfd, /*anthropic_format=*/false, 503, "Service Unavailable",
                                            "overloaded_error", "server connection queue full", cfg.cors_origin);
                compat::close_socket(cfd);
                continue;
            }
            if (pst == BoundedQueue<socket_t>::PushStatus::Closed) {
                compat::close_socket(cfd);
                break;
            }
        }
        io_queue.close();
    });

    // Bounded HTTP I/O reader pool: parses headers/bodies with strict deadlines & pre-body auth,
    // answers non-GPU endpoints immediately, and enqueues GPU work into bounded gpu_queue.
    std::vector<std::thread> reader_threads;
    reader_threads.reserve(kReaderThreads);
    for (size_t ri = 0; ri < kReaderThreads; ++ri) {
        reader_threads.emplace_back([&]() {
            while (!g_stop.load(std::memory_order_acquire)) {
                socket_t cfd = kInvalidSocket;
                const auto pop_st = io_queue.pop_wait(cfd, 250);
                if (pop_st == BoundedQueue<socket_t>::PopStatus::Timeout) continue;
                if (pop_st == BoundedQueue<socket_t>::PopStatus::Closed) break;

                compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 5000);
                HttpRequest req;
                std::string read_err;
                const HttpReadStatus rst = read_http_request(
                    cfd, req, /*idle_timeout_ms=*/10000, kMaxHttpBodyBytes, &read_err,
                    &cfg, /*total_header_timeout_ms=*/10000, /*total_body_timeout_ms=*/60000);
                const bool is_anthropic_path =
                    (req.path == "/v1/messages" || req.path == "/v1/messages/count_tokens");

                if (rst == HttpReadStatus::Forbidden) {
                    detail::send_error_response(cfd, is_anthropic_path, 403, "Forbidden",
                                                "permission_error", "invalid loopback Host", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::Unauthorized) {
                    detail::send_error_response(cfd, is_anthropic_path, 401, "Unauthorized",
                                                "authentication_error", "invalid or missing API key", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::PayloadTooLarge) {
                    detail::send_error_response(cfd, is_anthropic_path, 413, "Payload Too Large",
                                                is_anthropic_path ? "request_too_large" : "invalid_request_error",
                                                read_err.empty() ? "request body exceeds maximum allowed size" : read_err,
                                                cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::RequestTimeout) {
                    detail::send_error_response(cfd, is_anthropic_path, 408, "Request Timeout",
                                                "timeout_error",
                                                read_err.empty() ? "request timed out" : read_err,
                                                cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst == HttpReadStatus::BadRequest) {
                    detail::send_error_response(cfd, is_anthropic_path, 400, "Bad Request",
                                                "invalid_request_error",
                                                read_err.empty() ? "malformed HTTP request" : read_err,
                                                cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (rst != HttpReadStatus::Ok) {
                    compat::close_socket(cfd);
                    continue;
                }

                // Fast-path non-GPU endpoints directly in reader thread (never blocked by long prefills!)
                if (req.method == "OPTIONS") {
                    detail::send_json_response(cfd, 200, "OK", "{}", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
                    const bool sleeping = sleeping_flag.load(std::memory_order_acquire);
                    const bool sleep_failed = sleep_failed_flag.load(std::memory_order_acquire);
                    if (sleep_failed) {
                        detail::send_json_response(
                            cfd, 503, "Service Unavailable",
                            std::string("{\"status\":\"error\",\"error\":\"cuda teardown failed\",\"sleeping\":false,\"model\":\"") +
                                detail::json_escape(cfg.model_id) +
                                "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}",
                            cfg.cors_origin);
                    } else {
                        detail::send_json_response(cfd, 200, "OK",
                                                   std::string("{\"status\":\"ok\",\"sleeping\":") +
                                                       (sleeping ? "true" : "false") +
                                                       ",\"model\":\"" + detail::json_escape(cfg.model_id) +
                                                       "\",\"max_ctx\":" + std::to_string(cfg.max_ctx) + "}",
                                                   cfg.cors_origin);
                    }
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "GET" && req.path == "/v1/models") {
                    const auto snapshot = metrics.snapshot.load(std::memory_order_acquire);
                    detail::send_json_response(cfd, 200, "OK", snapshot->models, cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
                    detail::handle_anthropic_count_tokens(cfd, req.body, tokenizer, cfg);
                    compat::close_socket(cfd);
                    continue;
                }

                if (req.method == "GET" && req.path == "/metrics") {
                    const auto snapshot = metrics.snapshot.load(std::memory_order_acquire);
                    detail::send_json_response(cfd, snapshot->status, snapshot->reason, snapshot->body, cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                if (req.method == "GET" && req.path == "/dashboard" && cfg.dashboard) {
                    static const std::string dashboard_html = [] {
                        std::string s(kDashboardHtml);
                        const size_t p = s.find("@@VER@@");
                        if (p != std::string::npos) s.replace(p, 7, std::string("v") + extensa::kExtensaVersion);
                        return s;
                    }();
                    detail::send_html_response(cfd, 200, "OK", dashboard_html, cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }
                const bool is_gpu_route =
                    (req.method == "POST" && (req.path == "/v1/chat/completions" ||
                                              req.path == "/v1/messages" ||
                                              req.path == "/v1/responses"));
                if (!is_gpu_route) {
                    detail::send_error_response(cfd, is_anthropic_path, 404, "Not Found",
                                                "not_found_error", "not found", cfg.cors_origin);
                    compat::close_socket(cfd);
                    continue;
                }

                // Reject malformed JSON before queueing or waking a --lazy-start sleeping engine.
                {
                    const auto parsed_body = json::parse(req.body);
                    if (!parsed_body.ok || !parsed_body.value.is_object()) {
                        detail::send_error_response(cfd, is_anthropic_path, 400, "Bad Request",
                                                    "invalid_request_error", "invalid JSON body", cfg.cors_origin);
                        compat::close_socket(cfd);
                        continue;
                    }
                }

                const size_t body_bytes = req.body.size();
                const auto gp = gpu_queue.push(ParsedWorkItem{cfd, std::move(req)}, body_bytes);
                if (gp == BoundedQueue<ParsedWorkItem>::PushStatus::Full) {
                    perf::record_reject();
                    detail::send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                                "overloaded_error", "server request queue full", cfg.cors_origin);
                    compat::close_socket(cfd);
                } else if (gp == BoundedQueue<ParsedWorkItem>::PushStatus::Closed) {
                    compat::close_socket(cfd);
                }
            }
        });
    }

    if (hooks.on_listening) {
        hooks.on_listening(bound_port);
    }

    std::fprintf(stderr,
                 "[extensa-srv] listening on http://%s:%u (model=%s, max_ctx=%u, idle_sleep=%us, auth=%s, cors=%s)\n",
                 cfg.host.c_str(), bound_port, cfg.model_id.c_str(), cfg.max_ctx, cfg.idle_sleep_sec,
                 detail::has_configured_auth(cfg) ? "bearer+x-api-key" : "off",
                 cfg.cors_origin.empty() ? "off" : cfg.cors_origin.c_str());
    sd_notify_state("READY=1");

    using Clock = std::chrono::steady_clock;
    auto last_activity = Clock::now();
    auto last_sleep_attempt = Clock::time_point::min();
    bool engine_dirty = false;
    std::optional<detail::PendingThinkCompact> pending_compact;
    // Both sleep_now and the caller after return flush the live prefix. Reset
    // invalid history first, leaving completed radix checkpoints available.
    auto prepare_teardown = [&]() {
        pending_compact.reset();
        if (!engine_dirty || (hooks.is_awake && !hooks.is_awake())) return true;
        auto* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
        if (!eng) return true;
        std::string reset_err;
        if (!eng->reset_fn || !eng->reset(reset_err)) {
            std::fprintf(stderr, "[extensa-srv] dirty engine reset before teardown failed: %s\n",
                         reset_err.c_str());
            return false;
        }
        engine_dirty = false;
        return true;
    };

    while (!g_stop.load(std::memory_order_acquire)) {
        // Run pending idle <think>-strip compaction immediately after the prior response socket
        // closes, as long as no new GPU request is queued. Preempts cleanly on incoming traffic.
        if (pending_compact.has_value()) {
            auto job = std::move(*pending_compact);
            pending_compact.reset();
            if (!engine_dirty && gpu_queue.empty_approx() && !g_stop.load(std::memory_order_acquire)) {
                ServeEngine* eng = hooks.peek_engine ? hooks.peek_engine() : nullptr;
                if (eng && eng->valid() && eng->is_cuda_healthy() && eng->supports_idle_compact()) {
                    tokenizer::ChatMessage assistant_msg;
                    assistant_msg.role = "assistant";
                    assistant_msg.content = std::move(job.raw_content);
                    bool tools_ok = true;
                    assistant_msg.tool_calls.reserve(job.raw_tool_calls.size());
                    for (const auto& tc : job.raw_tool_calls) {
                        tokenizer::ToolCall call;
                        call.name = tc.name;
                        if (!tool_call_prompt_args(tc.arguments_json, call.args)) {
                            tools_ok = false;
                            break;
                        }
                        assistant_msg.tool_calls.push_back(std::move(call));
                    }
                    std::vector<int32_t> suffix_ids;
                    if (tools_ok) {
                        suffix_ids = tokenizer.encode_qwen4_stripped_assistant_suffix(assistant_msg);
                    }
                    if (!suffix_ids.empty() &&
                        job.base_tokens.size() < eng->max_ctx() &&
                        suffix_ids.size() < eng->max_ctx() - job.base_tokens.size() &&
                        gpu_queue.empty_approx() && !g_stop.load(std::memory_order_acquire)) {
                        CancelCheck compact_cancel{
                            [](void* p) -> bool {
                                if (g_stop.load(std::memory_order_acquire)) return true;
                                const auto* q = static_cast<const BoundedQueue<ParsedWorkItem>*>(p);
                                return !q->empty_approx();
                            },
                            &gpu_queue,
                        };
                        const auto tc0 = Clock::now();
                        bool compact_dirty = false;
                        std::string cerr;
                        const CompactPrefixStatus cst =
                            eng->compact_prefix(job.base_tokens, suffix_ids, compact_cancel, compact_dirty, cerr);
                        if (compact_dirty) engine_dirty = true;
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                        if (cst == CompactPrefixStatus::Compacted) {
                            publish_metrics();
                            std::fprintf(stderr,
                                         "[extensa-srv] idle-compact: base=%zu +suffix=%zu (dropped %u think tok) in %.1f ms\n",
                                         job.base_tokens.size(), suffix_ids.size(), job.think_tokens, ms);
                        } else if (cst == CompactPrefixStatus::Preempted) {
                            std::fprintf(stderr,
                                         "[extensa-srv] idle-compact: preempted by incoming request after %.1f ms\n", ms);
                        } else if (cst == CompactPrefixStatus::Error) {
                            std::fprintf(stderr, "[extensa-srv] idle-compact warning: %s\n", cerr.c_str());
                        }
                    }
                }
            }
        }

        ParsedWorkItem item;
        const auto pop_st = gpu_queue.pop_wait(item, 500);
        if (pop_st == BoundedQueue<ParsedWorkItem>::PopStatus::Timeout) {
            if (hooks.idle_maintenance) hooks.idle_maintenance();
            const bool retry_failed = sleep_failed_flag.load(std::memory_order_acquire);
            // Without idle sleep (e.g. --lazy-start alone) a failed wake's unconfirmed teardown is
            // still retried, every kTeardownRetrySec, so partial GPU state is not held indefinitely.
            constexpr uint32_t kTeardownRetrySec = 30;
            const bool awake_now = hooks.is_awake && hooks.is_awake();
            const bool idle_sleep_on = cfg.idle_sleep_sec > 0;
            const uint32_t retry_sec = idle_sleep_on ? cfg.idle_sleep_sec : kTeardownRetrySec;
            if (hooks.is_awake && hooks.sleep_now &&
                (idle_sleep_on ? (awake_now || retry_failed) : (retry_failed && !awake_now))) {
                const auto now = Clock::now();
                const auto idle_s = std::chrono::duration_cast<std::chrono::seconds>(now - last_activity).count();
                const bool retry_due =
                    !retry_failed ||
                    last_sleep_attempt == Clock::time_point::min() ||
                    std::chrono::duration_cast<std::chrono::seconds>(now - last_sleep_attempt).count() >=
                        static_cast<int64_t>(retry_sec);
                if ((!idle_sleep_on || idle_s >= static_cast<int64_t>(cfg.idle_sleep_sec)) && retry_due) {
                    if (prepare_teardown() && hooks.sleep_now()) {
                        metrics.hit_ratio = -1;
                        metrics.stats = {};
                        metrics.previous_evictions = 0;
                        publish_metrics(/*sleep_failed=*/false);
                        engine_dirty = false;
                        sleep_failed_flag.store(false, std::memory_order_release);
                        sleeping_flag.store(true, std::memory_order_release);
                        last_sleep_attempt = Clock::time_point::min();
                    } else {
                        metrics.hit_ratio = -1;
                        metrics.stats = {};
                        metrics.previous_evictions = 0;
                        publish_metrics(/*sleep_failed=*/true);
                        engine_dirty = true;
                        sleep_failed_flag.store(true, std::memory_order_release);
                        sleeping_flag.store(false, std::memory_order_release);
                        last_sleep_attempt = now;
                        std::fprintf(stderr,
                                     "[extensa-srv] idle-sleep teardown failed; engine remains dirty and not sleeping\n");
                    }
                }
            }
            continue;
        }
        if (pop_st == BoundedQueue<ParsedWorkItem>::PopStatus::Closed) break;

        const HttpRequest& req = item.req;
        detail::InferenceSocket cfd{item.fd, false, req.path == "/v1/responses"};
        const bool is_anthropic_path = (req.path == "/v1/messages");

        if (is_client_disconnected(cfd)) {
            compat::close_socket(cfd);
            continue;
        }

        compat::set_socket_timeout_ms(cfd, SO_SNDTIMEO, 30000);

        if (req.method == "POST" &&
            (req.path == "/v1/chat/completions" || req.path == "/v1/messages" || req.path == "/v1/responses")) {
            last_activity = Clock::now();
            // Authentication and routing have completed on the parser thread.
            std::optional<detail::SseKeepalive> wake_keepalive;
            if (hooks.is_awake && !hooks.is_awake()) {
                const auto parsed = json::parse(req.body);
                const auto* stream = parsed.ok && parsed.value.is_object() ? parsed.value.get("stream") : nullptr;
                if (stream && stream->as_bool(false)) {
                    if (!detail::send_str(cfd, detail::sse_response_headers(cfg.cors_origin))) {
                        compat::close_socket(cfd);
                        continue;
                    }
                    cfd.sse_open = true;
                    if (cfg.sse_keepalive_ms) wake_keepalive.emplace(cfd.fd, cfg.sse_keepalive_ms);
                }
            }
            std::string wake_err;
            ServeEngine* eng = hooks.ensure_awake ? hooks.ensure_awake(wake_err) : nullptr;
            const bool connected = !wake_keepalive || wake_keepalive->finish();
            const bool awake = hooks.is_awake ? hooks.is_awake() : (eng != nullptr);
            bool teardown_failed = sleep_failed_flag.load(std::memory_order_acquire);
            if (!eng) {
                // is_awake() is false both after a clean failed load and with
                // teardown pending. The idempotent sleep hook confirms or retries reset.
                teardown_failed = awake || !hooks.sleep_now || !hooks.sleep_now();
                engine_dirty = teardown_failed;
                last_sleep_attempt = Clock::now();
            } else if (eng->is_cuda_healthy()) {
                teardown_failed = false;
                last_sleep_attempt = Clock::time_point::min();
            }
            // A cold load can take longer than --idle-sleep; restart the idle interval once awake.
            if (eng) last_activity = Clock::now();
            publish_metrics(teardown_failed);
            sleep_failed_flag.store(teardown_failed, std::memory_order_release);
            sleeping_flag.store(!awake && !teardown_failed, std::memory_order_release);
            if (!connected) {
                compat::close_socket(cfd);
                continue;
            }
            if (!eng) {
                detail::note_wake_failure(wake_err.empty() ? "engine unavailable" : wake_err);
                detail::send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                            is_anthropic_path ? "overloaded_error" : "server_error",
                                            wake_err.empty() ? "engine unavailable" : wake_err, cfg.cors_origin);
            } else if (!eng->is_cuda_healthy()) {
                detail::send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                            is_anthropic_path ? "overloaded_error" : "server_error",
                                            "GPU device entered fatal CUDA error state; service unavailable",
                                            cfg.cors_origin);
            } else {
                bool ready = true;
                if (engine_dirty) {
                    std::string rerr;
                    if (!eng->reset(rerr)) {
                        ready = false;
                        detail::send_error_response(cfd, is_anthropic_path, 503, "Service Unavailable",
                                                    is_anthropic_path ? "overloaded_error" : "server_error",
                                                    "engine state recovery reset failed: " + rerr, cfg.cors_origin);
                    } else {
                        engine_dirty = false;
                    }
                }
                if (ready && !is_client_disconnected(cfd)) {
                    pending_compact.reset();
                    if (req.path == "/v1/messages") {
                        detail::handle_anthropic_messages(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics, pending_compact);
                    } else if (req.path == "/v1/responses") {
                        detail::handle_openai_responses(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics, pending_compact);
                    } else {
                        detail::handle_chat_completions(cfd, req.body, *eng, tokenizer, cfg, engine_dirty, metrics, pending_compact);
                    }
                    publish_metrics();
                    last_activity = Clock::now();
                }
            }
        }
        compat::close_socket(cfd);
    }

    sd_notify_state("STOPPING=1");
    const bool teardown_ready = prepare_teardown();
    g_stop.store(true, std::memory_order_release);
    compat::close_socket(sfd);
    io_queue.close();
    gpu_queue.close();
    if (accept_thread.joinable()) accept_thread.join();
    for (auto& th : reader_threads) {
        if (th.joinable()) th.join();
    }
    io_queue.drain([](socket_t& fd) { compat::close_socket(fd); });
    gpu_queue.drain([](ParsedWorkItem& it) { compat::close_socket(it.fd); });
    if (!teardown_ready) {
        err = "failed to reset dirty engine before shutdown";
        return 1;
    }
    std::fprintf(stderr, "[extensa-srv] stopped cleanly.\n");
    return 0;
}

}  // namespace extensa::server
