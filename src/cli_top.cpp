#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/cli_top.hpp"
#include "extensa/core/json.hpp"
#include "extensa/version.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

namespace extensa {

namespace {

std::atomic<bool> g_top_stop{false};

void on_top_signal() {
    g_top_stop.store(true, std::memory_order_relaxed);
}

bool parse_u32_str(std::string_view s, uint32_t& out, uint32_t min_v, uint32_t max_v) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size() || v < min_v || v > max_v) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_http_url(std::string_view url, std::string& host, uint16_t& port, std::string& err) {
    std::string_view rest = url;
    if (rest.starts_with("http://")) {
        rest.remove_prefix(7);
    } else if (rest.starts_with("https://")) {
        err = "extensa top supports plain http:// endpoints only";
        return false;
    }
    const size_t slash = rest.find('/');
    if (slash != std::string_view::npos) rest = rest.substr(0, slash);
    if (rest.empty()) {
        err = "invalid --url: empty host";
        return false;
    }
    const size_t colon = rest.rfind(':');
    if (colon != std::string_view::npos) {
        host.assign(rest.substr(0, colon));
        uint32_t p32 = 0;
        if (!parse_u32_str(rest.substr(colon + 1), p32, 1u, 65535u)) {
            err = "invalid port in --url";
            return false;
        }
        port = static_cast<uint16_t>(p32);
    } else {
        host.assign(rest);
        port = 8087u;
    }
    if (host == "localhost") host = "127.0.0.1";
    return true;
}

std::string read_api_key_line(const std::string& path, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) {
        err = "failed to open --api-key-file: " + path;
        return {};
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t pos = 0;
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        if (pos < line.size() && line[pos] != '#') {
            return line.substr(pos);
        }
    }
    err = "no API key found in " + path;
    return {};
}

std::string format_http_error(int status, std::string_view body) {
    std::string msg = "HTTP " + std::to_string(status);
    if (status == 401) msg += " Unauthorized";
    else if (status == 403) msg += " Forbidden";
    else if (status == 404) msg += " Not Found";
    else if (status == 500) msg += " Internal Server Error";
    else if (status == 503) msg += " Service Unavailable";
    const auto parsed = json::parse(body);
    if (parsed.ok && parsed.value.is_object()) {
        if (const auto* err_v = parsed.value.get("error")) {
            if (err_v->is_object()) {
                if (const auto* em = err_v->get("message"); em && em->is_string() && !em->as_string().empty()) {
                    msg += ": " + sanitize_terminal_text(em->as_string(), 160u);
                }
            } else if (err_v->is_string() && !err_v->as_string().empty()) {
                msg += ": " + sanitize_terminal_text(err_v->as_string(), 160u);
            }
        }
    }
    return msg;
}

void sleep_interruptible_ms(uint32_t total_ms, const std::atomic<bool>& stop_flag) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(total_ms);
    constexpr auto kChunk = std::chrono::milliseconds(50);
    while (!stop_flag.load(std::memory_order_acquire)) {
        const auto now = Clock::now();
        if (now >= deadline) break;
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        std::this_thread::sleep_for(remaining < kChunk ? remaining : kChunk);
    }
}

std::string make_bar(double frac, size_t width) {
    const double clamped = std::clamp(std::isfinite(frac) ? frac : 0.0, 0.0, 1.0);
    const size_t filled = static_cast<size_t>(std::lround(clamped * static_cast<double>(width)));
    std::string bar;
    bar.reserve(width + 2u);
    bar.push_back('[');
    for (size_t i = 0; i < width; ++i) {
        bar.push_back(i < filled ? '#' : '.');
    }
    bar.push_back(']');
    return bar;
}

bool http_get_metrics(const std::string& host, uint16_t port, const std::string& api_key,
                      int& out_status, std::string& out_body, std::string& err) {
    out_status = 0;
    out_body.clear();
#ifdef _WIN32
    using sock_t = SOCKET;
    constexpr sock_t kBad = INVALID_SOCKET;
#else
    using sock_t = int;
    constexpr sock_t kBad = -1;
#endif
    const sock_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kBad) {
        err = "socket() failed";
        return false;
    }
    compat::set_socket_timeout_ms(fd, SO_RCVTIMEO, 2000);
    compat::set_socket_timeout_ms(fd, SO_SNDTIMEO, 2000);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    const std::string resolved = (host == "localhost") ? "127.0.0.1" : host;
    if (::inet_pton(AF_INET, resolved.c_str(), &addr.sin_addr) != 1) {
        compat::close_socket(fd);
        err = "invalid IPv4 host: " + host;
        return false;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        compat::close_socket(fd);
        err = "failed to connect to http://" + resolved + ":" + std::to_string(port) + "/metrics";
        return false;
    }

    std::string req = "GET /metrics HTTP/1.1\r\nHost: " + resolved + ":" + std::to_string(port) +
                      "\r\nConnection: close\r\n";
    if (!api_key.empty()) {
        req += "Authorization: Bearer " + api_key + "\r\n";
    }
    req += "\r\n";

    size_t sent = 0;
    while (sent < req.size()) {
        const auto n = ::send(fd, req.data() + sent, static_cast<int>(req.size() - sent), 0);
        if (n <= 0) {
            compat::close_socket(fd);
            err = "failed to send HTTP request";
            return false;
        }
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    for (;;) {
        const auto n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (raw.size() > (2u << 20)) break;
    }
    compat::close_socket(fd);

    const size_t sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) {
        err = "malformed HTTP response from server";
        return false;
    }
    const std::string_view hdr(raw.data(), sep);
    const size_t sp1 = hdr.find(' ');
    if (sp1 != std::string_view::npos && sp1 + 4u <= hdr.size()) {
        uint32_t code = 0;
        if (parse_u32_str(hdr.substr(sp1 + 1u, 3u), code, 100u, 599u)) {
            out_status = static_cast<int>(code);
        }
    }
    out_body.assign(raw.substr(sep + 4u));
    if (out_status <= 0) {
        err = "malformed HTTP status line from server";
        return false;
    }
    return true;
}

}  // namespace

std::string sanitize_terminal_text(std::string_view s, size_t max_len) {
    std::string out;
    out.reserve(max_len > 0u ? std::min(s.size(), max_len) : s.size());
    auto is_cont = [](unsigned char b) { return b >= 0x80u && b <= 0xBFu; };
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            // Strip ASCII C0 controls (< 0x20) and DEL (0x7F).
            ++i;
            if (c < 0x20u || c == 0x7Fu) continue;
            if (max_len > 0u && out.size() + 1u > max_len) break;
            out.push_back(static_cast<char>(c));
            continue;
        }
        // Strip raw single-byte 0x80..0x9F (8-bit C1 controls), orphan continuations (0xA0..0xBF),
        // overlong leads (0xC0..0xC1), and out-of-range UTF-8 leads (0xF5..0xFF).
        if (c < 0xC2u || c > 0xF4u) {
            ++i;
            continue;
        }
        // Validate multi-byte UTF-8 strictly per RFC 3629 so valid UTF-8 is preserved without ever
        // splitting a codepoint at max_len, while stripping UTF-8 C1 controls (U+0080..U+009F).
        size_t seq_len = 0u;
        if (c <= 0xDFu) {
            if (i + 1u < s.size()) {
                const unsigned char c1 = static_cast<unsigned char>(s[i + 1u]);
                if (is_cont(c1)) {
                    if (c == 0xC2u && c1 <= 0x9Fu) {
                        i += 2u;
                        continue;
                    }
                    seq_len = 2u;
                }
            }
        } else if (c <= 0xEFu) {
            if (i + 2u < s.size()) {
                const unsigned char c1 = static_cast<unsigned char>(s[i + 1u]);
                const unsigned char c2 = static_cast<unsigned char>(s[i + 2u]);
                const bool valid_c1 = (c == 0xE0u)   ? (c1 >= 0xA0u && c1 <= 0xBFu)
                                      : (c == 0xEDu) ? (c1 >= 0x80u && c1 <= 0x9Fu)
                                                     : is_cont(c1);
                if (valid_c1 && is_cont(c2)) seq_len = 3u;
            }
        } else {
            if (i + 3u < s.size()) {
                const unsigned char c1 = static_cast<unsigned char>(s[i + 1u]);
                const unsigned char c2 = static_cast<unsigned char>(s[i + 2u]);
                const unsigned char c3 = static_cast<unsigned char>(s[i + 3u]);
                const bool valid_c1 = (c == 0xF0u)   ? (c1 >= 0x90u && c1 <= 0xBFu)
                                      : (c == 0xF4u) ? (c1 >= 0x80u && c1 <= 0x8Fu)
                                                     : is_cont(c1);
                if (valid_c1 && is_cont(c2) && is_cont(c3)) seq_len = 4u;
            }
        }
        if (seq_len == 0u) {
            ++i;
            continue;
        }
        if (max_len > 0u && out.size() + seq_len > max_len) break;
        out.append(s.data() + i, seq_len);
        i += seq_len;
    }
    return out;
}

bool parse_top_args(int argc, const char* const* argv, TopOptions& out, std::string& err) {
    out = TopOptions{};
    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "--url" && i + 1 < argc) {
            if (!parse_http_url(argv[++i], out.host, out.port, err)) return false;
        } else if (a == "--host" && i + 1 < argc) {
            out.host = argv[++i];
            if (out.host == "localhost") out.host = "127.0.0.1";
        } else if (a == "--port" && i + 1 < argc) {
            uint32_t p32 = 0;
            if (!parse_u32_str(argv[++i], p32, 1u, 65535u)) {
                err = "invalid --port (expected 1..65535)";
                return false;
            }
            out.port = static_cast<uint16_t>(p32);
        } else if (a == "--api-key-file" && i + 1 < argc) {
            out.api_key_file = argv[++i];
        } else if (a == "--interval-ms" && i + 1 < argc) {
            if (!parse_u32_str(argv[++i], out.interval_ms, 50u, 60000u)) {
                err = "invalid --interval-ms (expected 50..60000)";
                return false;
            }
        } else if (a == "--once") {
            out.once = true;
        } else {
            err = "unknown flag for top: " + std::string(a);
            return false;
        }
    }
    return true;
}

std::string render_top_frame(std::string_view metrics_json,
                             const std::string& endpoint,
                             bool use_ansi) {
    const auto parsed = json::parse(metrics_json);
    std::ostringstream oss;
    if (use_ansi) oss << "\033[H\033[2J";

    const char* bold = use_ansi ? "\033[1m" : "";
    const char* dim = use_ansi ? "\033[2m" : "";
    const char* reset = use_ansi ? "\033[0m" : "";

    oss << bold << "EXTENSA TOP" << reset << " v" << kExtensaVersion
        << "  " << dim << sanitize_terminal_text(endpoint) << reset << "\n";
    oss << std::string(78, '-') << "\n";

    if (!parsed.ok || !parsed.value.is_object()) {
        oss << "Waiting for valid /metrics JSON (" << sanitize_terminal_text(parsed.error) << ")\n";
        return oss.str();
    }
    const auto& root = parsed.value;
    auto str_field = [](const json::Value* obj, const char* k, const char* def = "-") -> std::string {
        if (!obj || !obj->is_object()) return def;
        const auto* v = obj->get(k);
        return (v && v->is_string()) ? sanitize_terminal_text(v->as_string()) : std::string(def);
    };
    auto f64_field = [](const json::Value* obj, const char* k, double def = 0.0) -> double {
        if (!obj || !obj->is_object()) return def;
        const auto* v = obj->get(k);
        return (v && v->is_number()) ? v->as_f64(def) : def;
    };
    auto u64_field = [](const json::Value* obj, const char* k, uint64_t def = 0ull) -> uint64_t {
        if (!obj || !obj->is_object()) return def;
        const auto* v = obj->get(k);
        return (v && v->is_number() && v->as_f64(-1.0) >= 0.0) ? static_cast<uint64_t>(v->as_f64(0.0)) : def;
    };

    char line[256];
    const std::string status = str_field(&root, "status", "unknown");
    const std::string model = str_field(&root, "model", "-");
    std::snprintf(line, sizeof(line),
                  "State: %-9s Model: %-22s Ctx: %llu/%llu  Reqs: %llu\n",
                  status.c_str(), model.c_str(),
                  static_cast<unsigned long long>(u64_field(&root, "current_pos")),
                  static_cast<unsigned long long>(u64_field(&root, "max_ctx")),
                  static_cast<unsigned long long>(u64_field(&root, "requests_total")));
    oss << line;

    const auto* gpu = root.get("gpu");
    const auto* gr = root.get("guardrails");
    if (gpu && gpu->is_object()) {
        const double vtot = f64_field(gpu, "vram_phys_total_mib");
        const double vused = f64_field(gpu, "vram_phys_used_mib");
        const double vfree = f64_field(gpu, "vram_phys_free_mib");
        const double frac = (vtot > 0.0) ? (vused / vtot) : 0.0;
        std::snprintf(line, sizeof(line),
                      "VRAM : %s %5.0f/%5.0f MiB (free %4.0f) | %2lluC %5.1fW PCIe Gen%llux%llu\n",
                      make_bar(frac, 20).c_str(), vused, vtot, vfree,
                      static_cast<unsigned long long>(u64_field(gpu, "temp_c")),
                      f64_field(gpu, "power_w"),
                      static_cast<unsigned long long>(u64_field(gpu, "pcie_gen")),
                      static_cast<unsigned long long>(u64_field(gpu, "pcie_width")));
        oss << line;
    }
    if (gr && gr->is_object()) {
        const double rtot = f64_field(gr, "ram_total_mib");
        const double ravail = f64_field(gr, "ram_avail_mib");
        const double rused = std::max(0.0, rtot - ravail);
        const double rfrac = (rtot > 0.0) ? (rused / rtot) : 0.0;
        std::snprintf(line, sizeof(line),
                      "RAM  : %s %5.1f/%5.1f GiB (avail %4.1f) | Guard: v=%s r=%s c=%s (%.2f)\n",
                      make_bar(rfrac, 20).c_str(), rused / 1024.0, rtot / 1024.0, ravail / 1024.0,
                      str_field(gr, "vram_state", "-").c_str(),
                      str_field(gr, "ram_state", "-").c_str(),
                      str_field(gr, "cpu_state", "-").c_str(),
                      f64_field(gr, "cpu_loadavg_1m"));
        oss << line;
    }

    const auto* ec = root.get("expert_cache");
    const auto* sp = root.get("speculative");
    const auto* rc = root.get("radix_prefix_cache");
    const auto* vis = root.get("vision");
    if (ec && ec->is_object()) {
        std::snprintf(line, sizeof(line),
                      "MoE  : slots=%llu  decode_hit=%.1f%% (%llu/%llu)  spec_al=%.2f (%llu rds)\n",
                      static_cast<unsigned long long>(u64_field(&root, "active_expert_slots")),
                      f64_field(ec, "decode_hit_rate_pct"),
                      static_cast<unsigned long long>(u64_field(ec, "decode_hits")),
                      static_cast<unsigned long long>(u64_field(ec, "decode_hits") + u64_field(ec, "decode_misses")),
                      f64_field(sp, "avg_tokens_per_round"),
                      static_cast<unsigned long long>(u64_field(sp, "rounds")));
        oss << line;
    }
    if (rc && rc->is_object()) {
        const double pchr = f64_field(&root, "prefix_cache_hit_ratio", -1.0);
        std::snprintf(line, sizeof(line),
                      "Radix: hit=%s  ram=%.1f MiB (saved %.1f)  disk=%.1f/%.0f MiB  ckpts=%llu\n",
                      pchr >= 0.0 ? (std::to_string(static_cast<int>(std::lround(pchr * 100.0))) + "%").c_str() : "n/a",
                      f64_field(rc, "unique_ram_mib"), f64_field(rc, "dedup_saved_mib"),
                      f64_field(rc, "disk_mib"), f64_field(rc, "disk_budget_mib"),
                      static_cast<unsigned long long>(u64_field(rc, "checkpoints")));
        oss << line;
    }
    if (vis && vis->is_object()) {
        std::snprintf(line, sizeof(line),
                      "Vis  : mode=%s last=%s encoded=%llu hits=%llu last_ms=%.1f lru=%llu (%.1f MiB)\n",
                      str_field(vis, "device_mode", "auto").c_str(),
                      str_field(vis, "last_device", "none").c_str(),
                      static_cast<unsigned long long>(u64_field(vis, "images_encoded")),
                      static_cast<unsigned long long>(u64_field(vis, "cache_hits")),
                      f64_field(vis, "last_encode_ms"),
                      static_cast<unsigned long long>(u64_field(vis, "lru_entries")),
                      static_cast<double>(u64_field(vis, "lru_bytes")) / (1024.0 * 1024.0));
        oss << line;
    }

    oss << std::string(78, '-') << "\n";
    oss << "Recent Requests (proto | prompt/cached | mode         | gen | TTFT ms | tok/s)\n";
    if (const auto* recent = root.get("recent_requests"); recent && recent->is_array() && !recent->as_array().empty()) {
        const auto& arr = recent->as_array();
        const size_t start = arr.size() > 8u ? (arr.size() - 8u) : 0u;
        for (size_t i = arr.size(); i > start; --i) {
            const auto& r = arr[i - 1u];
            std::snprintf(line, sizeof(line),
                          "  %-8s %6llu/%-6llu  %-12s %5llu  %7.1f   %6.1f\n",
                          str_field(&r, "protocol", "-").c_str(),
                          static_cast<unsigned long long>(u64_field(&r, "prompt_toks")),
                          static_cast<unsigned long long>(u64_field(&r, "cached_toks")),
                          str_field(&r, "cache_mode", "-").c_str(),
                          static_cast<unsigned long long>(u64_field(&r, "gen_toks")),
                          f64_field(&r, "ttft_ms"),
                          f64_field(&r, "decode_tps"));
            oss << line;
        }
    } else {
        oss << "  (no requests recorded yet)\n";
    }
    return oss.str();
}

int run_top_cli(int argc, const char* const* argv) {
    TopOptions opts;
    std::string err;
    if (!parse_top_args(argc, argv, opts, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::string api_key;
    if (!opts.api_key_file.empty()) {
        api_key = read_api_key_line(opts.api_key_file, err);
        if (!err.empty()) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 2;
        }
    }
    if (!compat::ensure_sockets_initialized()) {
        std::fprintf(stderr, "socket initialization failed\n");
        return 1;
    }
    g_top_stop.store(false);
    compat::install_stop_signal_handlers(on_top_signal);

    const std::string endpoint = "http://" + opts.host + ":" + std::to_string(opts.port) + "/metrics";
    const std::string safe_endpoint = sanitize_terminal_text(endpoint);
    for (;;) {
        int status = 0;
        std::string body;
        std::string req_err;
        bool ok = http_get_metrics(opts.host, opts.port, api_key, status, body, req_err);
        if (ok && status != 200) {
            req_err = format_http_error(status, body);
            ok = false;
        }
        if (ok) {
            const std::string frame = render_top_frame(body, safe_endpoint, /*use_ansi=*/!opts.once);
            std::fwrite(frame.data(), 1, frame.size(), stdout);
            std::fflush(stdout);
        } else {
            const std::string safe_err = sanitize_terminal_text(req_err);
            if (opts.once) {
                std::fprintf(stderr, "%s\n", safe_err.c_str());
                return 1;
            }
            std::printf("\033[H\033[2JEXTENSA TOP — %s (%s)\n", safe_endpoint.c_str(), safe_err.c_str());
            std::fflush(stdout);
        }
        if (opts.once || g_top_stop.load(std::memory_order_acquire)) break;
        sleep_interruptible_ms(opts.interval_ms, g_top_stop);
        if (g_top_stop.load(std::memory_order_acquire)) break;
    }
    return 0;
}

}  // namespace extensa
