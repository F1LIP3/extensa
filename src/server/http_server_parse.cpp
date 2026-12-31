// HTTP/1.1 header and chunked-body parser, socket I/O with deadlines, constant-time auth,
// CORS/SSE wire framing, UTF-8/JSON escaping, and base64 multimodal content parsing.

#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "http_server_internal.hpp"
#include "extensa/server/anthropic_protocol.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
static_assert(sizeof(extensa::server::socket_t) == sizeof(SOCKET), "socket_t must match Winsock2 SOCKET");
#else
#include <strings.h>
#endif

namespace extensa::server {

namespace {

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        if (ch >= 'A' && ch <= 'Z') out.push_back(static_cast<char>(ch - 'A' + 'a'));
        else out.push_back(ch);
    }
    return out;
}

bool iequals_ascii(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        char ca = a[i];
        char cb = b[i];
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
        if (ca != cb) return false;
    }
    return true;
}

// Length-hiding constant-time comparison (never early-returns on length mismatch).
bool constant_time_eq(std::string_view a, std::string_view b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile uint32_t diff = static_cast<uint32_t>(a.size() ^ b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff = diff | static_cast<uint32_t>(ca ^ cb);
    }
    return diff == 0u;
}

std::string sanitize_header_value(std::string_view v) {
    std::string out;
    out.reserve(v.size());
    for (char c : v) {
        if (c == '\r' || c == '\n' || c == '\0') continue;
        out.push_back(c);
    }
    return out;
}

std::string build_security_and_cors_headers(std::string_view cors_origin) {
    std::string out = "X-Content-Type-Options: nosniff\r\n";
    if (!cors_origin.empty()) {
        const std::string safe_origin = sanitize_header_value(cors_origin);
        if (!safe_origin.empty()) {
            out += "Access-Control-Allow-Origin: " + safe_origin + "\r\n";
            if (safe_origin != "*") {
                out += "Vary: Origin\r\n";
            }
            out += "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version, anthropic-beta\r\n"
                   "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        }
    }
    return out;
}

bool send_all(socket_t fd, const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    while (len > 0) {
        const compat::ssize_t n = compat::socket_send(fd, p, len);
        if (n < 0) {
            if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            return false;
        }
        if (n == 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

bool parse_decimal_size(std::string_view sv, size_t& out) {
    const std::string trimmed = detail::trim_ws(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        if (c < '0' || c > '9') return false;
        const size_t d = static_cast<size_t>(c - '0');
        if (val > (std::numeric_limits<size_t>::max() - d) / 10u) return false;
        val = val * 10u + d;
    }
    out = val;
    return true;
}

bool allowed_loopback_host(std::string_view value) {
    const auto colon = value.find(':');
    const auto name = value.substr(0, colon);
    if (name != "127.0.0.1" && to_lower_ascii(name) != "localhost") return false;
    if (colon == std::string_view::npos) return true;
    const auto digits = value.substr(colon + 1);
    size_t port = 0;
    return digits.find_first_not_of("0123456789") == std::string_view::npos &&
           parse_decimal_size(digits, port) && port > 0 && port <= 65535;
}

bool parse_hex_size(std::string_view sv, size_t& out) {
    const std::string trimmed = detail::trim_ws(sv);
    if (trimmed.empty()) return false;
    size_t val = 0;
    for (char c : trimmed) {
        size_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<size_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<size_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') d = static_cast<size_t>(10 + (c - 'A'));
        else return false;
        if (val > (std::numeric_limits<size_t>::max() - d) / 16u) return false;
        val = (val << 4u) | d;
    }
    out = val;
    return true;
}

struct ChunkedDecoder {
    enum class State : uint8_t { SizeLine, Data, DataCrlf, Trailers, Done };
    State state{State::SizeLine};
    size_t current_chunk_rem{0};
    size_t trailer_bytes{0};
    size_t max_bytes{kMaxHttpBodyBytes};

    HttpReadStatus feed(std::string_view in, size_t& consumed, std::string& out_body, std::string* err) {
        consumed = 0;
        while (state != State::Done) {
            if (state == State::SizeLine) {
                const std::string_view rem = in.substr(consumed);
                const size_t crlf = rem.find("\r\n");
                if (crlf == std::string_view::npos) {
                    if (rem.size() > 4096u) {
                        if (err) *err = "chunk size line too long";
                        return HttpReadStatus::BadRequest;
                    }
                    return HttpReadStatus::Incomplete;
                }
                const std::string_view line = rem.substr(0, crlf);
                const size_t semi = line.find(';');
                const std::string_view size_part = (semi == std::string_view::npos) ? line : line.substr(0, semi);
                size_t chunk_size = 0;
                if (!parse_hex_size(size_part, chunk_size)) {
                    if (err) *err = "invalid chunk size";
                    return HttpReadStatus::BadRequest;
                }
                consumed += crlf + 2u;
                if (chunk_size == 0) {
                    trailer_bytes = 0;
                    state = State::Trailers;
                } else {
                    if (chunk_size > max_bytes || out_body.size() > max_bytes - chunk_size) {
                        if (err) *err = "request body exceeds maximum allowed size";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                    current_chunk_rem = chunk_size;
                    state = State::Data;
                }
            } else if (state == State::Data) {
                const size_t avail = in.size() - consumed;
                if (avail == 0) return HttpReadStatus::Incomplete;
                const size_t take = std::min(avail, current_chunk_rem);
                out_body.append(in.data() + consumed, take);
                consumed += take;
                current_chunk_rem -= take;
                if (current_chunk_rem == 0) {
                    state = State::DataCrlf;
                }
            } else if (state == State::DataCrlf) {
                const size_t avail = in.size() - consumed;
                if (avail < 2u) {
                    if (avail == 1u && in[consumed] != '\r') {
                        if (err) *err = "missing CRLF after chunk payload";
                        return HttpReadStatus::BadRequest;
                    }
                    return HttpReadStatus::Incomplete;
                }
                if (in[consumed] != '\r' || in[consumed + 1u] != '\n') {
                    if (err) *err = "missing CRLF after chunk payload";
                    return HttpReadStatus::BadRequest;
                }
                consumed += 2u;
                state = State::SizeLine;
            } else if (state == State::Trailers) {
                const std::string_view rem = in.substr(consumed);
                const size_t crlf = rem.find("\r\n");
                if (crlf == std::string_view::npos) {
                    if (trailer_bytes + rem.size() > kMaxHttpHeaderBytes) {
                        if (err) *err = "chunked trailers too large";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                    return HttpReadStatus::Incomplete;
                }
                consumed += crlf + 2u;
                if (crlf == 0) {
                    state = State::Done;
                } else {
                    trailer_bytes += crlf + 2u;
                    if (trailer_bytes > kMaxHttpHeaderBytes) {
                        if (err) *err = "chunked trailers too large";
                        return HttpReadStatus::PayloadTooLarge;
                    }
                }
            }
        }
        return HttpReadStatus::Ok;
    }
};

compat::ssize_t recv_with_timeout(socket_t fd,
                                  char* buf,
                                  size_t cap,
                                  int idle_timeout_ms,
                                  std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max(),
                                  bool* out_timed_out = nullptr) {
    using Clock = std::chrono::steady_clock;
    if (out_timed_out) *out_timed_out = false;
    const auto start = Clock::now();
    while (!detail::server_stop_flag().load(std::memory_order_acquire)) {
        const auto now = Clock::now();
        int wait_ms = 250;
        if (idle_timeout_ms > 0) {
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start).count();
            if (elapsed_ms >= idle_timeout_ms) {
                if (out_timed_out) *out_timed_out = true;
                errno = ETIMEDOUT;
                return -1;
            }
            const int rem = static_cast<int>(idle_timeout_ms - elapsed_ms);
            wait_ms = std::min(wait_ms, std::max(1, rem));
        }
        if (deadline != Clock::time_point::max()) {
            if (now >= deadline) {
                if (out_timed_out) *out_timed_out = true;
                errno = ETIMEDOUT;
                return -1;
            }
            const auto rem_d = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            wait_ms = std::min(wait_ms, std::max(1, static_cast<int>(std::min<int64_t>(rem_d, 60000))));
        }
        const int prc = compat::socket_poll_read(fd, wait_ms);
        if (prc == 0) continue;
        if (prc < 0) {
            if (compat::socket_err_is_eintr(compat::socket_last_error())) continue;
            return -1;
        }
        const compat::ssize_t n = compat::socket_recv(fd, buf, cap, 0);
        if (n < 0) {
            const int serr = compat::socket_last_error();
            if (compat::socket_err_is_eintr(serr)) continue;
            if (compat::socket_err_is_wouldblock(serr)) continue;
            return -1;
        }
        return n;
    }
    errno = EINTR;
    return -1;
}

bool is_valid_http_header_name(std::string_view name) {
    if (name.empty()) return false;
    for (unsigned char c : name) {
        // RFC 9110 token characters (strictly rejects space, tab, CR, LF, CTLs, separators)
        if (c <= 0x20u || c >= 0x7Fu || c == '(' || c == ')' || c == '<' || c == '>' ||
            c == '@' || c == ',' || c == ';' || c == ':' || c == '\\' || c == '"' ||
            c == '/' || c == '[' || c == ']' || c == '?' || c == '=' || c == '{' || c == '}') {
            return false;
        }
    }
    return true;
}

bool is_public_unauthenticated_endpoint(const HttpRequest& req) {
    if (req.method == "OPTIONS") return true;
    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) return true;
    return false;
}

}  // namespace

namespace detail {

std::string sanitize_utf8_for_json(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t len = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            len = 2; cp = b0 & 0x1Fu; min_cp = 0x80u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            len = 3; cp = b0 & 0x0Fu; min_cp = 0x800u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            len = 4; cp = b0 & 0x07u; min_cp = 0x10000u;
        }
        bool ok = (len >= 2u && i + len <= n);
        if (ok) {
            for (size_t k = 1; k < len; ++k) {
                const unsigned char cb = static_cast<unsigned char>(s[i + k]);
                if ((cb & 0xC0u) != 0x80u) { ok = false; break; }
                cp = (cp << 6) | (cb & 0x3Fu);
            }
            if (ok && (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu))) {
                ok = false;
            }
        }
        if (ok) {
            out.append(s.data() + i, len);
            i += len;
        } else {
            out.append("\xEF\xBF\xBD", 3);  // U+FFFD
            ++i;
        }
    }
    return out;
}

std::string json_escape(std::string_view s) {
    const std::string clean = sanitize_utf8_for_json(s);
    std::string out;
    out.reserve(clean.size() + 8);
    for (unsigned char c : clean) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

// Extract the longest complete valid UTF-8 prefix of `buf`, replacing any invalid UTF-8 bytes
// with U+FFFD and leaving only genuinely incomplete valid multi-byte prefixes in `buf`.
std::string drain_valid_utf8(std::string& buf) {
    std::string out;
    out.reserve(buf.size());
    size_t i = 0;
    const size_t n = buf.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(buf[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t cp = 0;
        uint32_t min_cp = 0;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2; cp = b0 & 0x1Fu; min_cp = 0x80u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3; cp = b0 & 0x0Fu; min_cp = 0x800u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4; cp = b0 & 0x07u; min_cp = 0x10000u;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        // Check available continuation bytes so far to distinguish truncated-valid vs malformed.
        const size_t avail = std::min(need, n - i);
        bool prefix_valid = true;
        for (size_t k = 1; k < avail; ++k) {
            const unsigned char cb = static_cast<unsigned char>(buf[i + k]);
            if ((cb & 0xC0u) != 0x80u) { prefix_valid = false; break; }
            if (k == 1) {
                if (b0 == 0xE0u && cb < 0xA0u) { prefix_valid = false; break; }
                if (b0 == 0xEDu && cb > 0x9Fu) { prefix_valid = false; break; }
                if (b0 == 0xF0u && cb < 0x90u) { prefix_valid = false; break; }
                if (b0 == 0xF4u && cb > 0x8Fu) { prefix_valid = false; break; }
            }
            cp = (cp << 6) | (cb & 0x3Fu);
        }
        if (!prefix_valid) {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        if (avail < need) {
            break;  // genuinely incomplete valid UTF-8 codepoint at end of buffer
        }
        if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            out.append("\xEF\xBF\xBD", 3);
            ++i;
            continue;
        }
        out.append(buf.data() + i, need);
        i += need;
    }
    buf.erase(0, i);
    return out;
}

std::string trim_ws(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return std::string(sv.substr(a, b - a));
}

bool has_configured_auth(const ServerConfig& cfg) {
    if (!cfg.api_key.empty()) return true;
    for (const auto& k : cfg.api_keys) {
        if (!k.empty()) return true;
    }
    return false;
}

bool send_str(socket_t fd, std::string_view s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_response(socket_t fd, int status, const char* status_text, const std::string& body,
                        std::string_view cors_origin) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text +
                      "\r\nContent-Type: application/json\r\n" +
                      build_security_and_cors_headers(cors_origin) +
                      "Connection: close\r\n"
                      "Content-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, body);
}

void send_html_response(socket_t fd, int status, const char* status_text, std::string_view body,
                        std::string_view cors_origin) {
    std::string hdr = "HTTP/1.1 " + std::to_string(status) + " " + status_text +
                      "\r\nContent-Type: text/html; charset=utf-8\r\n" +
                      build_security_and_cors_headers(cors_origin) +
                      "Connection: close\r\n"
                      "Content-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n";
    send_str(fd, hdr);
    send_str(fd, body);
}

void send_error_response(socket_t fd,
                         bool anthropic_format,
                         int status,
                         const char* status_text,
                         std::string_view err_type,
                         std::string_view msg,
                         std::string_view cors_origin) {
    if (anthropic_format) {
        send_json_response(fd, status, status_text, format_anthropic_error(err_type, msg), cors_origin);
    } else {
        const std::string body =
            "{\"error\":{\"message\":\"" + json_escape(msg) +
            "\",\"type\":\"" + json_escape(err_type) + "\"}}";
        send_json_response(fd, status, status_text, body, cors_origin);
    }
}

std::string sse_response_headers(std::string_view cors_origin) {
    return "HTTP/1.1 200 OK\r\n"
           "Content-Type: text/event-stream\r\n"
           "Cache-Control: no-cache\r\n" +
           build_security_and_cors_headers(cors_origin) +
           "Transfer-Encoding: chunked\r\n"
           "Connection: close\r\n\r\n";
}

bool send_chunked_frame(socket_t fd, std::string_view payload) {
    if (payload.empty()) return true;
    char hex_len[32];
    std::snprintf(hex_len, sizeof(hex_len), "%zx\r\n", payload.size());
    if (!send_str(fd, hex_len)) return false;
    if (!send_str(fd, payload)) return false;
    return send_str(fd, "\r\n");
}

bool send_chunked_eof(socket_t fd) {
    return send_str(fd, "0\r\n\r\n");
}

bool send_sse_chunk(socket_t fd, const std::string& json_payload) {
    std::string line = "data: " + json_payload + "\n\n";
    return send_chunked_frame(fd, line);
}

bool send_sse_done(socket_t fd) {
    if (!send_chunked_frame(fd, "data: [DONE]\n\n")) return false;
    return send_chunked_eof(fd);
}

void send_error_response(InferenceSocket client, bool anthropic, int status, const char* status_text,
                         std::string_view type, std::string_view msg, std::string_view cors_origin) {
    if (!client.sse_open) {
        send_error_response(client.fd, anthropic, status, status_text, type, msg, cors_origin);
        return;
    }
    if (anthropic) {
        send_chunked_frame(client, "event: error\ndata: " + format_anthropic_error(type, msg) + "\n\n");
    } else if (client.responses) {
        send_chunked_frame(client, "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":"
                                   "{\"object\":\"response\",\"status\":\"failed\",\"error\":{\"code\":\"" +
                                   json_escape(type) + "\",\"message\":\"" + json_escape(msg) + "\"}}}\n\n");
    } else {
        send_sse_chunk(client, "{\"error\":{\"message\":\"" + json_escape(msg) +
                               "\",\"type\":\"" + json_escape(type) + "\"}}");
        send_sse_done(client);
        return;
    }
    send_chunked_eof(client);
}

bool parse_data_uri_base64_raw(std::string_view uri,
                               std::string& out_mime,
                               std::vector<uint8_t>& out_bytes,
                               std::string& err) {
    if (uri.size() < 5 || uri.substr(0, 5) != "data:") {
        err = "image_url must be a base64 data URI (data:image/...;base64,...)";
        return false;
    }
    const size_t comma = uri.find(',');
    if (comma == std::string_view::npos) {
        err = "malformed data URI: missing ',' separator";
        return false;
    }
    const std::string_view meta = uri.substr(5, comma - 5);
    const size_t b64_pos = meta.find(";base64");
    if (b64_pos == std::string_view::npos) {
        err = "data URI must specify ;base64 encoding";
        return false;
    }
    out_mime.assign(meta.substr(0, b64_pos));
    const std::string_view b64 = uri.substr(comma + 1);

    static const auto kTab = []() {
        std::array<int8_t, 256> t;
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[static_cast<size_t>(c)] = static_cast<int8_t>(c - '0' + 52);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;
        t[static_cast<size_t>('_')] = 63;
        return t;
    }();
    out_bytes.clear();
    out_bytes.reserve((b64.size() * 3u) / 4u);
    uint32_t acc = 0;
    int bits = 0;
    bool saw_pad = false;
    for (unsigned char ch : b64) {
        if (ch == ' ' || ch == '\r' || ch == '\n' || ch == '\t') continue;
        if (ch == '=') {
            saw_pad = true;
            continue;
        }
        if (saw_pad) {
            err = "data URI contains non-padding characters after '='";
            return false;
        }
        const int8_t val = kTab[ch];
        if (val < 0) {
            err = "data URI contains invalid base64 character";
            return false;
        }
        acc = (acc << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out_bytes.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    if (out_bytes.empty()) {
        err = "data URI decoded to 0 bytes";
        return false;
    }
    return true;
}

}  // namespace detail

bool parse_http_headers(std::string_view raw_headers, HttpRequest& req, std::string* err) {
    req = HttpRequest{};
    if (raw_headers.empty()) {
        if (err) *err = "empty HTTP request";
        return false;
    }

    const size_t line_end = raw_headers.find("\r\n");
    const std::string_view req_line =
        (line_end == std::string_view::npos) ? raw_headers : raw_headers.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos || sp1 == 0) {
        if (err) *err = "malformed HTTP request line";
        return false;
    }
    const size_t sp2 = req_line.find(' ', sp1 + 1u);
    if (sp2 == std::string_view::npos || sp2 <= sp1 + 1u) {
        if (err) *err = "malformed HTTP request line";
        return false;
    }
    const std::string_view version = req_line.substr(sp2 + 1u);
    if (version.size() < 5u || version.substr(0, 5u) != "HTTP/" || version.find(' ') != std::string_view::npos) {
        if (err) *err = "invalid HTTP version";
        return false;
    }

    req.method = std::string(req_line.substr(0, sp1));
    req.path = std::string(req_line.substr(sp1 + 1u, sp2 - sp1 - 1u));
    if (const size_t q = req.path.find('?'); q != std::string::npos) {
        req.path.resize(q);
    }
    req.http_version = std::string(version);

    bool has_host = false;
    bool has_transfer_encoding = false;
    size_t pos = (line_end == std::string_view::npos) ? raw_headers.size() : line_end + 2u;
    while (pos < raw_headers.size()) {
        size_t next = raw_headers.find("\r\n", pos);
        if (next == std::string_view::npos) next = raw_headers.size();
        const std::string_view line = raw_headers.substr(pos, next - pos);
        pos = (next == raw_headers.size()) ? raw_headers.size() : next + 2u;
        if (line.empty()) break;

        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            if (err) *err = "malformed HTTP header line";
            return false;
        }
        const std::string_view raw_key = line.substr(0, colon);
        if (!is_valid_http_header_name(raw_key)) {
            if (err) *err = "invalid HTTP header name (whitespace or illegal character before ':')";
            return false;
        }
        const std::string key = to_lower_ascii(raw_key);
        const std::string val = detail::trim_ws(line.substr(colon + 1u));

        if (key == "host") {
            req.loopback_host_allowed = !has_host && allowed_loopback_host(val);
            has_host = true;
        } else if (key == "content-length") {
            size_t cl = 0;
            if (!parse_decimal_size(val, cl)) {
                if (err) *err = "invalid Content-Length header";
                return false;
            }
            if (req.has_content_length && req.content_length != cl) {
                if (err) *err = "conflicting Content-Length headers";
                return false;
            }
            req.has_content_length = true;
            req.content_length = cl;
        } else if (key == "transfer-encoding") {
            if (has_transfer_encoding) {
                if (err) *err = "duplicate Transfer-Encoding header not allowed";
                return false;
            }
            has_transfer_encoding = true;
            // Strictly accept only single coding `chunked` (reject unknown/non-final TE codings).
            const std::string te_tok = to_lower_ascii(val);
            if (te_tok != "chunked") {
                if (err) *err = "unsupported or non-final Transfer-Encoding (only 'chunked' is supported)";
                return false;
            }
            req.chunked = true;
        } else if (key == "expect") {
            if (iequals_ascii(val, "100-continue")) {
                req.expect_continue = true;
            }
        } else if (key == "authorization") {
            req.authorization = val;
        } else if (key == "x-api-key") {
            req.x_api_key = val;
        } else if (key == "anthropic-version") {
            req.anthropic_version = val;
        } else if (key == "anthropic-beta") {
            req.anthropic_beta = val;
        } else if (key == "content-type") {
            req.content_type = val;
        }
    }

    // RFC 9112 §6.3: reject requests carrying both Content-Length and Transfer-Encoding (smuggling).
    if (req.has_content_length && has_transfer_encoding) {
        if (err) *err = "conflicting Content-Length and Transfer-Encoding headers";
        return false;
    }

    return true;
}

HttpReadStatus decode_chunked_body(std::string_view raw,
                                   std::string& out_body,
                                   size_t max_bytes,
                                   size_t* bytes_consumed,
                                   std::string* err) {
    out_body.clear();
    ChunkedDecoder dec;
    dec.max_bytes = max_bytes;
    size_t consumed = 0;
    const HttpReadStatus st = dec.feed(raw, consumed, out_body, err);
    if (bytes_consumed) *bytes_consumed = consumed;
    return st;
}

HttpReadStatus read_http_request(socket_t fd,
                                 HttpRequest& req,
                                 int idle_timeout_ms,
                                 size_t max_body_bytes,
                                 std::string* err,
                                 const ServerConfig* auth_cfg,
                                 int total_header_timeout_ms,
                                 int total_body_timeout_ms) {
    using Clock = std::chrono::steady_clock;
    req = HttpRequest{};
    std::string raw;
    raw.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;

    const auto hdr_deadline = (total_header_timeout_ms > 0)
                                  ? (Clock::now() + std::chrono::milliseconds(total_header_timeout_ms))
                                  : Clock::time_point::max();

    while (hdr_end == std::string::npos) {
        bool timed_out = false;
        const compat::ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), idle_timeout_ms, hdr_deadline, &timed_out);
        if (n <= 0) {
            if (timed_out) {
                if (err) *err = "timed out reading HTTP headers";
                return HttpReadStatus::RequestTimeout;
            }
            if (err) *err = "connection closed reading headers";
            return HttpReadStatus::IoError;
        }
        raw.append(tmp, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHttpHeaderBytes) {
            if (err) *err = "HTTP headers too large";
            return HttpReadStatus::PayloadTooLarge;
        }
    }
    if (hdr_end > kMaxHttpHeaderBytes) {
        if (err) *err = "HTTP headers too large";
        return HttpReadStatus::PayloadTooLarge;
    }

    if (!parse_http_headers(std::string_view(raw.data(), hdr_end), req, err)) {
        return HttpReadStatus::BadRequest;
    }

    // The listener accepts only validated IPv4 literals. Protect all unauthenticated
    // loopback routes from DNS rebinding, including public health checks.
    if (auth_cfg && !req.loopback_host_allowed && auth_cfg->host.starts_with("127.") &&
        !detail::has_configured_auth(*auth_cfg)) {
        return HttpReadStatus::Forbidden;
    }

    // Enforce authentication right after headers — BEFORE sending 100 Continue or reserving body RAM!
    if (auth_cfg != nullptr && !is_public_unauthenticated_endpoint(req) && !is_http_authorized(req, *auth_cfg)) {
        if (err) *err = "invalid or missing API key";
        return HttpReadStatus::Unauthorized;
    }

    if (!req.chunked && req.has_content_length && req.content_length > max_body_bytes) {
        if (err) *err = "request body exceeds maximum allowed size";
        return HttpReadStatus::PayloadTooLarge;
    }

    std::string leftover = raw.substr(hdr_end + 4u);

    if (req.expect_continue) {
        const bool need_more_body =
            req.chunked || (req.has_content_length && leftover.size() < req.content_length);
        if (need_more_body) {
            if (!detail::send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) {
                if (err) *err = "failed sending 100 Continue";
                return HttpReadStatus::IoError;
            }
        }
    }

    const auto body_deadline = (total_body_timeout_ms > 0)
                                   ? (Clock::now() + std::chrono::milliseconds(total_body_timeout_ms))
                                   : Clock::time_point::max();

    if (req.chunked) {
        ChunkedDecoder dec;
        dec.max_bytes = max_body_bytes;
        req.body.clear();
        std::string buf = std::move(leftover);
        while (true) {
            size_t consumed = 0;
            const HttpReadStatus st = dec.feed(buf, consumed, req.body, err);
            if (consumed > 0) buf.erase(0, consumed);
            if (st != HttpReadStatus::Incomplete) return st;
            bool timed_out = false;
            const compat::ssize_t n = recv_with_timeout(fd, tmp, sizeof(tmp), idle_timeout_ms, body_deadline, &timed_out);
            if (n <= 0) {
                if (timed_out) {
                    if (err) *err = "timed out reading chunked request body";
                    return HttpReadStatus::RequestTimeout;
                }
                if (err) *err = "connection closed reading chunked body";
                return HttpReadStatus::IoError;
            }
            buf.append(tmp, static_cast<size_t>(n));
        }
    }

    if (req.has_content_length && req.content_length > 0) {
        req.body = std::move(leftover);
        // Cap initial reserve to 64 KiB so a slow/untrusted Content-Length header cannot immediately commit 32 MiB.
        req.body.reserve(std::min<size_t>(req.content_length, 65536u));
        while (req.body.size() < req.content_length) {
            const size_t need = req.content_length - req.body.size();
            bool timed_out = false;
            const compat::ssize_t n =
                recv_with_timeout(fd, tmp, std::min(sizeof(tmp), need), idle_timeout_ms, body_deadline, &timed_out);
            if (n <= 0) {
                if (timed_out) {
                    if (err) *err = "timed out reading request body";
                    return HttpReadStatus::RequestTimeout;
                }
                if (err) *err = "connection closed reading request body";
                return HttpReadStatus::IoError;
            }
            req.body.append(tmp, static_cast<size_t>(n));
        }
        if (req.body.size() > req.content_length) {
            req.body.resize(req.content_length);
        }
    } else {
        req.body.clear();
    }
    return HttpReadStatus::Ok;
}

void secure_wipe_string(std::string& s) {
    if (!s.empty()) {
#ifdef _WIN32
        ::SecureZeroMemory(s.data(), s.size());
#elif defined(__GLIBC__) || defined(__linux__) || defined(__FreeBSD__) || defined(__OpenBSD__)
        ::explicit_bzero(s.data(), s.size());
#else
        volatile char* p = const_cast<volatile char*>(s.data());
        for (size_t i = 0; i < s.size(); ++i) p[i] = 0;
#endif
    }
    s.clear();
}

bool is_http_authorized(const HttpRequest& req, const ServerConfig& cfg) {
    if (!detail::has_configured_auth(cfg)) return true;

    std::string_view bearer_tok;
    bool has_bearer = false;
    if (req.authorization.size() > 7u &&
        iequals_ascii(std::string_view(req.authorization).substr(0, 7u), "Bearer ")) {
        bearer_tok = std::string_view(req.authorization).substr(7u);
        has_bearer = true;
    }

    bool matched = false;
    auto check_key = [&](std::string_view key) {
        if (key.empty()) return;
        if (has_bearer && constant_time_eq(bearer_tok, key)) matched = true;
        if (!req.x_api_key.empty() && constant_time_eq(req.x_api_key, key)) matched = true;
    };
    check_key(cfg.api_key);
    for (const auto& k : cfg.api_keys) {
        check_key(k);
    }
    return matched;
}

bool is_client_disconnected(socket_t fd) {
    return compat::socket_is_disconnected(fd);
}

bool parse_openai_content_array_raw(const json::Value& content_arr,
                                    tokenizer::ChatMessage& out_msg,
                                    std::vector<RawImagePayload>& out_images,
                                    std::string& err) {
    if (!content_arr.is_array()) {
        err = "message content must be an array";
        return false;
    }
    std::vector<tokenizer::ContentPart> parts;
    bool has_image = false;
    for (const auto& part : content_arr.as_array()) {
        if (!part.is_object()) continue;
        const auto* tv = part.get("type");
        const std::string ptype = (tv && tv->is_string()) ? tv->as_string() : std::string{};
        if (ptype == "image_url") {
            const auto* iu = part.get("image_url");
            std::string url;
            if (iu && iu->is_object()) {
                const auto* uv = iu->get("url");
                if (!uv || !uv->is_string()) {
                    err = "image_url.url must be a string";
                    return false;
                }
                url = uv->as_string();
            } else if (iu && iu->is_string()) {
                url = iu->as_string();
            } else {
                err = "image_url part requires image_url.url";
                return false;
            }
            RawImagePayload payload;
            if (!detail::parse_data_uri_base64_raw(url, payload.media_type, payload.bytes, err)) {
                return false;
            }
            out_images.push_back(std::move(payload));
            parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            has_image = true;
        } else if (const auto* txt = part.get("text"); txt && txt->is_string()) {
            out_msg.content += txt->as_string();
            parts.push_back({tokenizer::ContentPart::Kind::Text, txt->as_string()});
        }
    }
    if (has_image) {
        out_msg.parts = std::move(parts);
    }
    return true;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
bool parse_openai_content_array(const json::Value& content_arr,
                                tokenizer::ChatMessage& out_msg,
                                std::vector<models::qwen4_moe::RgbImage>& out_images,
                                std::string& err) {
    std::vector<RawImagePayload> raw_images;
    if (!parse_openai_content_array_raw(content_arr, out_msg, raw_images, err)) {
        return false;
    }
    out_images.reserve(out_images.size() + raw_images.size());
    for (const auto& payload : raw_images) {
        models::qwen4_moe::RgbImage img;
        if (!models::qwen4_moe::decode_image_bytes(payload.bytes.data(), payload.bytes.size(), img, err)) {
            err = "failed to decode image_url (" + payload.media_type + "): " + err;
            return false;
        }
        out_images.push_back(std::move(img));
    }
    return true;
}
#endif

}  // namespace extensa::server
