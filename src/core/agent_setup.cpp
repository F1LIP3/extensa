// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Shared primitives (atomic 0600 I/O, JSON serializer/equality, URL/string helpers),
// public API (`run_agent_setup`), and CLI entry (`run_setup_cli`).
// Per-format harness implementations live in agent_setup_{codex,omp,json}.cpp.

#include "agent_setup_internal.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::setup {

namespace fs = std::filesystem;

namespace {

int current_pid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

void dump_json_impl(const json::Value& v, int indent, std::string& out) {
    if (v.is_null()) {
        out += "null";
    } else if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
    } else if (v.is_int()) {
        out += std::to_string(v.as_i64());
    } else if (v.is_double()) {
        char buf[64];
        const double d = v.as_f64();
        if (!std::isfinite(d)) {
            out += "null";
        } else {
            std::snprintf(buf, sizeof(buf), "%.15g", d);
            out += buf;
        }
    } else if (v.is_string()) {
        out += detail::json_escape(v.as_string());
    } else if (v.is_array()) {
        const auto& arr = v.as_array();
        if (arr.empty()) {
            out += "[]";
            return;
        }
        out += "[\n";
        for (size_t i = 0; i < arr.size(); ++i) {
            out.append(static_cast<size_t>(indent + 2), ' ');
            dump_json_impl(arr[i], indent + 2, out);
            if (i + 1 < arr.size()) out.push_back(',');
            out.push_back('\n');
        }
        out.append(static_cast<size_t>(indent), ' ');
        out.push_back(']');
    } else if (v.is_object()) {
        const auto& obj = v.as_object();
        if (obj.empty()) {
            out += "{}";
            return;
        }
        out += "{\n";
        size_t idx = 0;
        for (const auto& [k, val] : obj) {
            out.append(static_cast<size_t>(indent + 2), ' ');
            out += detail::json_escape(k);
            out += ": ";
            dump_json_impl(val, indent + 2, out);
            if (++idx < obj.size()) out.push_back(',');
            out.push_back('\n');
        }
        out.append(static_cast<size_t>(indent), ' ');
        out.push_back('}');
    }
}

bool has_control_chars(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c == 0x7fu) return true;
    }
    return false;
}

// Unique sibling temp name: pid + per-process counter + clock bits, created exclusively (O_EXCL /
// CREATE_NEW) so a stale or concurrent temp is never truncated and a planted symlink is never followed.
fs::path unique_temp_sibling(const fs::path& p, unsigned attempt) {
    static std::atomic<unsigned> counter{0};
    const auto ticks = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return fs::path(p.string() + ".extensa-tmp." + std::to_string(current_pid()) + "." +
                    std::to_string(counter.fetch_add(1u) + 1u) + "." + std::to_string((ticks ^ (ticks >> 20)) & 0xffffffull) +
                    "." + std::to_string(attempt));
}

#ifndef _WIN32
// Directory fsync is best-effort on filesystems that cannot sync a directory; real I/O errors are not.
bool fsync_unsupported(int e) {
    return e == EINVAL || e == ENOTSUP || e == EOPNOTSUPP || e == EBADF || e == EROFS;
}
#endif

bool valid_identifier(std::string_view s) {
    if (s.empty() || s.size() > 64) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

void print_setup_usage() {
    std::fprintf(stderr,
        "Usage:\n"
        "  extensa setup --list\n"
        "  extensa setup <agent> [options]\n\n"
        "Agents: pi, omp, claude-code, codex, opencode\n\n"
        "Options:\n"
        "  --dry-run            Preview changes without writing (default; mutually exclusive with other mode flags)\n"
        "  --apply              Write config atomically (0600 on POSIX; refuses to overwrite conflicting entries unless --force)\n"
        "  --check              Verify Extensa wiring (exits 0 if configured, 1 otherwise)\n"
        "  --uninstall          Remove only the matching Extensa entry\n"
        "  --force              Allow overwriting or removing conflicting existing entries\n"
        "  --url <URL>          Extensa server URL (default: http://127.0.0.1:8087)\n"
        "  --model <ID>         Model ID advertised by extensa serve (default: qwen4-35b-a3b)\n"
        "  --provider <NAME>    Provider key for pi/omp/codex/opencode (default: extensa)\n"
        "  --api-key <KEY>      API key/token value (default: local-extensa)\n"
        "  --ctx <N>            Advertised context window (default: 16384)\n"
        "  --config-path <PATH> Override target config file path\n");
}

bool has_json_extension(const fs::path& p) {
    std::string ext = p.extension().string();
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return ext == ".json";
}

bool parse_positive_u32(std::string_view s, uint32_t& out) {
    if (s.empty()) return false;
    uint64_t v = 0;
    const auto rc = std::from_chars(s.data(), s.data() + s.size(), v);
    if (rc.ec != std::errc{} || rc.ptr != s.data() + s.size() || v == 0 || v > UINT32_MAX) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

}  // namespace

namespace detail {

std::string trim_trailing_slash(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

std::string ensure_v1_url(std::string url) {
    url = trim_trailing_slash(std::move(url));
    if (url.size() >= 3 && url.compare(url.size() - 3, 3, "/v1") == 0) {
        return url;
    }
    return url + "/v1";
}

std::string strip_v1_url(std::string url) {
    url = trim_trailing_slash(std::move(url));
    if (url.size() >= 3 && url.compare(url.size() - 3, 3, "/v1") == 0) {
        url.resize(url.size() - 3);
    }
    return url;
}

// Extracts normalized `scheme://authority` origin from a URL (lowercased, without path/query/fragment).
// Returns empty string when URL has no scheme://authority.
std::string url_origin(std::string_view url) {
    url = trim_ascii_ws(url);
    const size_t sep = url.find("://");
    if (sep == std::string_view::npos || sep == 0) return {};
    size_t auth_end = url.find_first_of("/?#", sep + 3);
    if (auth_end == std::string_view::npos) auth_end = url.size();
    if (auth_end <= sep + 3) return {};
    std::string out(url.substr(0, auth_end));
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

std::string_view trim_ascii_ws(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return s.substr(b, e - b);
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    if (text.empty()) return lines;
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t nl = text.find('\n', pos);
        std::string line = (nl == std::string::npos) ? text.substr(pos) : text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (nl == std::string::npos) {
            if (!line.empty()) lines.push_back(std::move(line));
            break;
        }
        lines.push_back(std::move(line));
        pos = nl + 1;
        if (pos == text.size()) break;
    }
    return lines;
}

std::string join_lines(const std::vector<std::string>& lines) {
    std::string out;
    for (const auto& l : lines) {
        out += l;
        out.push_back('\n');
    }
    return out;
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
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
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

std::string dump_json(const json::Value& v) {
    std::string out;
    dump_json_impl(v, 0, out);
    out.push_back('\n');
    return out;
}

json::Value make_str(std::string s) {
    json::Value v;
    v.data = std::move(s);
    return v;
}

json::Value make_bool(bool b) {
    json::Value v;
    v.data = b;
    return v;
}

json::Value make_i64(int64_t n) {
    json::Value v;
    v.data = n;
    return v;
}

json::Value make_double(double d) {
    json::Value v;
    v.data = d;
    return v;
}

json::Value make_null() {
    return json::Value{};
}

json::Value make_arr(json::Array a) {
    json::Value v;
    v.data = std::move(a);
    return v;
}

json::Value make_obj(json::Object o) {
    json::Value v;
    v.data = std::move(o);
    return v;
}

json::Object& ensure_object_field(json::Object& parent, const std::string& key) {
    auto it = parent.find(key);
    if (it == parent.end() || !it->second.is_object()) {
        parent[key] = make_obj({});
    }
    return std::get<json::Object>(parent[key].data);
}

bool json_values_equal(const json::Value& a, const json::Value& b) {
    if (a.is_null() && b.is_null()) return true;
    if (a.is_bool() && b.is_bool()) return a.as_bool() == b.as_bool();
    if (a.is_int() && b.is_int()) return a.as_i64() == b.as_i64();
    if ((a.is_int() || a.is_double()) && (b.is_int() || b.is_double())) {
        const double da = a.is_int() ? static_cast<double>(a.as_i64()) : a.as_f64();
        const double db = b.is_int() ? static_cast<double>(b.as_i64()) : b.as_f64();
        return da == db;
    }
    if (a.is_string() && b.is_string()) return a.as_string() == b.as_string();
    if (a.is_array() && b.is_array()) {
        const auto& aa = a.as_array();
        const auto& ba = b.as_array();
        if (aa.size() != ba.size()) return false;
        for (size_t i = 0; i < aa.size(); ++i) {
            if (!json_values_equal(aa[i], ba[i])) return false;
        }
        return true;
    }
    if (a.is_object() && b.is_object()) {
        const auto& ao = a.as_object();
        const auto& bo = b.as_object();
        if (ao.size() != bo.size()) return false;
        for (const auto& [k, v] : ao) {
            const auto it = bo.find(k);
            if (it == bo.end() || !json_values_equal(v, it->second)) return false;
        }
        return true;
    }
    return false;
}

std::string redact_key_for_preview(const std::string& key) {
    if (key.empty() || key == "local-extensa" || key == "extensa") return key;
    return "<REDACTED>";
}

bool parse_toml_string_value(std::string_view raw, std::string& out) {
    raw = trim_ascii_ws(raw);
    if (raw.size() < 2) return false;
    if (raw.front() == '"') {
        size_t i = 1;
        bool esc = false;
        while (i < raw.size()) {
            if (esc) {
                esc = false;
            } else if (raw[i] == '\\') {
                esc = true;
            } else if (raw[i] == '"') {
                // Require complete scalar consumption (nothing left after the closing quote).
                if (!trim_ascii_ws(raw.substr(i + 1)).empty()) return false;
                // Convert TOML 8-hex `\U0000XXXX` escapes into JSON `\uXXXX` before passing to json::parse.
                std::string norm;
                norm.reserve(i + 1);
                for (size_t k = 0; k <= i; ++k) {
                    if (k + 9 <= i && raw[k] == '\\' && raw[k + 1] == 'U' &&
                        raw[k + 2] == '0' && raw[k + 3] == '0' && raw[k + 4] == '0' && raw[k + 5] == '0') {
                        norm += "\\u";
                        norm.append(raw.substr(k + 6, 4));
                        k += 9;
                    } else {
                        norm.push_back(raw[k]);
                    }
                }
                const auto pr = json::parse(norm);
                if (pr.ok && pr.value.is_string()) {
                    out = pr.value.as_string();
                    return true;
                }
                return false;
            }
            ++i;
        }
        return false;
    }
    if (raw.front() == '\'') {
        const size_t close = raw.find('\'', 1);
        if (close == std::string_view::npos) return false;
        if (!trim_ascii_ws(raw.substr(close + 1)).empty()) return false;
        out.assign(raw.substr(1, close - 1));
        return true;
    }
    return false;
}

bool read_file_text(const fs::path& p, std::string& out, bool& existed, std::string& err) {
    std::error_code ec;
    existed = fs::exists(p, ec);
    if (ec) {
        err = "failed to stat " + p.string() + ": " + ec.message();
        return false;
    }
    if (!existed) {
        out.clear();
        return true;
    }
    std::ifstream in(p, std::ios::binary);
    if (!in) {
        err = "failed to open " + p.string() + " for reading";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

// Atomically replaces p with content (0600 on POSIX). Any failure before the rename leaves p untouched
// and removes the temp. A symlinked p (dotfile managers) is resolved first so the link survives and the
// real file is replaced. A failed post-rename directory sync is reported as a warning, not an error: the
// new content is already in place, only its crash durability is uncertain.
bool write_file_atomic(const fs::path& p_in, const std::string& content, std::string& err) {
    std::error_code ec;
    fs::path p = p_in;
    if (fs::is_symlink(fs::symlink_status(p_in, ec))) {
        p = fs::canonical(p_in, ec);
        if (ec) {
            err = "cannot resolve symlinked config " + p_in.string() + ": " + ec.message() +
                  " (fix or remove the dangling link)";
            return false;
        }
    }
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
        if (ec) {
            err = "failed to create directory " + p.parent_path().string() + ": " + ec.message();
            return false;
        }
    }
    fs::path tmp;
    const auto cleanup = [&tmp]() {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
    };
#ifdef _WIN32
    {
        HANDLE h = INVALID_HANDLE_VALUE;
        DWORD code = 0;
        for (unsigned attempt = 0; attempt < 16u && h == INVALID_HANDLE_VALUE; ++attempt) {
            tmp = unique_temp_sibling(p, attempt);
            h = ::CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            code = (h == INVALID_HANDLE_VALUE) ? ::GetLastError() : 0;
            if (code != 0 && code != ERROR_FILE_EXISTS) break;
        }
        if (h == INVALID_HANDLE_VALUE) {
            err = "failed to create temp file " + tmp.string() + " (error " + std::to_string(code) + ")";
            return false;  // not ours to remove: CREATE_NEW failed
        }
        const char* what = nullptr;
        size_t written = 0;
        while (what == nullptr && written < content.size()) {
            const DWORD chunk = static_cast<DWORD>(std::min<size_t>(content.size() - written, size_t{1} << 30));
            DWORD n = 0;
            if (!::WriteFile(h, content.data() + written, chunk, &n, nullptr) || n == 0) {
                code = ::GetLastError();
                what = "write";
            }
            written += n;
        }
        // FlushFileBuffers is the Windows fsync: the data must be on disk before the rename exposes it.
        if (what == nullptr && !::FlushFileBuffers(h)) {
            code = ::GetLastError();
            what = "flush";
        }
        if (!::CloseHandle(h) && what == nullptr) {
            code = ::GetLastError();
            what = "close";
        }
        if (what != nullptr) {
            cleanup();
            err = std::string("failed to ") + what + " temp file " + tmp.string() + " (error " + std::to_string(code) + ")";
            return false;
        }
    }
#else
    {
        int fd = -1;
        for (unsigned attempt = 0; attempt < 16u && fd < 0; ++attempt) {
            tmp = unique_temp_sibling(p, attempt);
            fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, static_cast<mode_t>(0600));
            if (fd < 0 && errno != EEXIST) break;
        }
        if (fd < 0) {
            err = "failed to create temp file " + tmp.string() + ": " + std::strerror(errno);
            return false;  // not ours to remove: O_EXCL failed or nothing was created
        }
        const auto fail_fd = [&](const char* what, int saved) {
            ::close(fd);
            cleanup();
            err = std::string("failed to ") + what + " temp file " + tmp.string() + ": " + std::strerror(saved);
            return false;
        };
        // umask may have narrowed 0600; set it exactly before writing any secret material.
        if (::fchmod(fd, static_cast<mode_t>(0600)) != 0) return fail_fd("chmod 0600", errno);
        size_t written = 0;
        while (written < content.size()) {
            const ssize_t n = ::write(fd, content.data() + written, content.size() - written);
            if (n < 0) {
                if (errno == EINTR) continue;
                return fail_fd("write", errno);
            }
            written += static_cast<size_t>(n);
        }
        // Durability: flush the temp file's data before the rename makes it visible, so a crash
        // cannot leave the agent config replaced by an empty or truncated file.
        int fsync_rc = 0;
        do {
            fsync_rc = ::fsync(fd);
        } while (fsync_rc != 0 && errno == EINTR);
        if (fsync_rc != 0) return fail_fd("fsync", errno);
        if (::close(fd) != 0) {
            const int saved = errno;
            cleanup();
            err = "failed to close temp file " + tmp.string() + ": " + std::strerror(saved);
            return false;
        }
    }
#endif
    fs::rename(tmp, p, ec);
    if (ec) {
        cleanup();
        err = "failed to replace " + p.string() + ": " + ec.message();
        return false;
    }
#ifndef _WIN32
    // Persist the rename itself by syncing the parent directory. Filesystems that cannot sync or open
    // a directory are skipped silently; a real error (EIO, ENOSPC, ...) is a durability warning.
    {
        const fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path(".");
        const int dfd = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        int derr = 0;
        if (dfd < 0) {
            if (errno != EACCES && !fsync_unsupported(errno)) derr = errno;
        } else {
            int drc = 0;
            do {
                drc = ::fsync(dfd);
            } while (drc != 0 && errno == EINTR);
            if (drc != 0 && !fsync_unsupported(errno)) derr = errno;
            if (::close(dfd) != 0 && derr == 0 && errno != EINTR) derr = errno;
        }
        if (derr != 0) {
            std::fprintf(stderr,
                         "[extensa] WARNING: wrote %s, but syncing its directory failed (%s); the change may not "
                         "survive a crash\n",
                         p.string().c_str(), std::strerror(derr));
        }
    }
#endif
    return true;
}

}  // namespace detail

std::vector<AgentSpec> list_agents() {
    return {
        {"pi",          "Pi Coding Agent",  "OpenAI Chat Completions", ".pi/agent/models.json"},
        {"omp",         "Oh My Pi (omp)",   "OpenAI Chat Completions", ".omp/agent/models.yml"},
        {"claude-code", "Claude Code",      "Anthropic Messages",      ".claude/settings.json"},
        {"codex",       "Codex CLI",        "OpenAI Responses",        ".codex/config.toml"},
        {"opencode",    "OpenCode",         "OpenAI-Compatible",       ".config/opencode/opencode.json"},
    };
}

bool find_agent(std::string_view id, AgentSpec& out) {
    for (const auto& a : list_agents()) {
        if (a.id == id) {
            out = a;
            return true;
        }
    }
    return false;
}

std::string resolve_default_config_path(const AgentSpec& spec, std::string& err) {
    const char* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home || !home[0]) home = std::getenv("USERPROFILE");
#endif
    if (!home || !home[0]) {
        err = "HOME environment variable is not set (use --config-path to specify target file)";
        return {};
    }
    return (fs::path(home) / spec.default_rel_path).string();
}

SetupResult run_agent_setup(const SetupOptions& opts) {
    SetupResult res;
    AgentSpec spec;
    if (!find_agent(opts.agent, spec)) {
        res.usage_error = true;
        res.error = "unknown agent '" + opts.agent + "' (use `extensa setup --list`)";
        return res;
    }
    if (!valid_identifier(opts.provider_id)) {
        res.usage_error = true;
        res.error = "invalid --provider name '" + opts.provider_id + "' (allowed: [A-Za-z0-9_-])";
        return res;
    }
    if (opts.base_url.empty() || has_control_chars(opts.base_url)) {
        res.usage_error = true;
        res.error = "--url must be non-empty and must not contain control characters";
        return res;
    }
    if (opts.model_id.empty() || has_control_chars(opts.model_id)) {
        res.usage_error = true;
        res.error = "--model must be non-empty and must not contain control characters";
        return res;
    }
    if (has_control_chars(opts.api_key)) {
        res.usage_error = true;
        res.error = "--api-key must not contain control characters";
        return res;
    }
    if (has_control_chars(opts.config_path_override)) {
        res.usage_error = true;
        res.error = "--config-path must not contain control characters";
        return res;
    }

    std::string target_str = opts.config_path_override;
    if (target_str.empty()) {
        target_str = resolve_default_config_path(spec, res.error);
        if (target_str.empty()) return res;
        if (opts.agent == "omp") {
            // omp 19.5+ reads models.yml and only migrates legacy models.json when models.yml is absent.
            const fs::path yml_path(target_str);
            const fs::path legacy_json = yml_path.parent_path() / "models.json";
            std::error_code ec1, ec2;
            const auto yml_st = fs::symlink_status(yml_path, ec1);
            const bool yml_present = !ec1 && fs::exists(yml_st);
            const auto json_st = fs::symlink_status(legacy_json, ec2);
            const bool json_present = !ec2 && fs::exists(json_st);
            if (!yml_present && json_present) {
                return detail::run_json_agent_setup(opts, legacy_json);
            }
            return detail::run_omp_yaml_setup(opts, yml_path);
        }
    }

    const fs::path target(target_str);
    if (opts.agent == "codex") {
        return detail::run_codex_setup(opts, target);
    }
    if (opts.agent == "omp" && !has_json_extension(target)) {
        return detail::run_omp_yaml_setup(opts, target);
    }
    return detail::run_json_agent_setup(opts, target);
}

int run_setup_cli(int argc, char** argv) {
    if (argc < 3) {
        print_setup_usage();
        return 2;
    }

    for (int i = 2; i < argc; ++i) {
        const std::string_view a(argv[i]);
        if (a == "-h" || a == "--help") {
            print_setup_usage();
            return 0;
        }
    }

    auto needs_value = [](std::string_view a) {
        return a == "--url" || a == "--model" || a == "--provider" ||
               a == "--api-key" || a == "--ctx" || a == "--config-path";
    };

    SetupOptions opts;
    bool saw_list = false;
    bool mode_set = false;
    std::string mode_flag;
    bool saw_value_opt = false;

    auto set_mode = [&](Mode m, const std::string& flag) -> bool {
        if (mode_set && opts.mode != m) {
            std::fprintf(stderr,
                         "extensa setup: conflicting mode flags '%s' and '%s' (choose only one of "
                         "--dry-run, --apply, --check, --uninstall)\n",
                         mode_flag.c_str(), flag.c_str());
            return false;
        }
        opts.mode = m;
        mode_set = true;
        mode_flag = flag;
        return true;
    };

    auto is_known_flag = [](std::string_view a) {
        return a == "-h" || a == "--help" || a == "--list" || a == "--dry-run" || a == "--apply" ||
               a == "--check" || a == "--uninstall" || a == "--force" || a == "--url" || a == "--model" ||
               a == "--provider" || a == "--api-key" || a == "--ctx" || a == "--config-path";
    };

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (needs_value(arg) &&
            (i + 1 >= argc || (arg != "--api-key" && is_known_flag(argv[i + 1])))) {
            std::fprintf(stderr, "extensa setup: missing value for '%s'\n", arg.c_str());
            print_setup_usage();
            return 2;
        }
        if (arg == "--list") {
            saw_list = true;
        } else if (arg == "--dry-run") {
            if (!set_mode(Mode::DryRun, arg)) return 2;
        } else if (arg == "--apply") {
            if (!set_mode(Mode::Apply, arg)) return 2;
        } else if (arg == "--check") {
            if (!set_mode(Mode::Check, arg)) return 2;
        } else if (arg == "--uninstall") {
            if (!set_mode(Mode::Uninstall, arg)) return 2;
        } else if (arg == "--force") {
            opts.force = true;
        } else if (arg == "--url") {
            opts.base_url = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--model") {
            opts.model_id = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--provider") {
            opts.provider_id = argv[++i];
            saw_value_opt = true;
        } else if (arg == "--api-key") {
            opts.api_key = argv[++i];
            opts.api_key_explicit = true;
            saw_value_opt = true;
        } else if (arg == "--ctx") {
            const char* raw = argv[++i];
            uint32_t v = 0;
            if (!parse_positive_u32(raw, v)) {
                std::fprintf(stderr, "extensa setup: invalid --ctx '%s' (expected positive integer)\n", raw);
                return 2;
            }
            opts.context_window = v;
            saw_value_opt = true;
        } else if (arg == "--config-path") {
            opts.config_path_override = argv[++i];
            if (opts.config_path_override.empty()) {
                std::fprintf(stderr, "extensa setup: --config-path must not be empty\n");
                return 2;
            }
            saw_value_opt = true;
        } else if (!arg.empty() && arg[0] != '-' && opts.agent.empty()) {
            opts.agent = arg;
        } else {
            std::fprintf(stderr, "extensa setup: unknown option '%s'\n", arg.c_str());
            print_setup_usage();
            return 2;
        }
    }

    if (saw_list) {
        if (mode_set || !opts.agent.empty() || opts.force || saw_value_opt) {
            std::fprintf(stderr, "extensa setup: --list cannot be combined with agent or mode options\n");
            return 2;
        }
        std::printf("%-13s %-18s %-25s %s\n", "AGENT", "CLIENT", "PROTOCOL", "DEFAULT CONFIG");
        for (const auto& a : list_agents()) {
            std::printf("%-13s %-18s %-25s ~/%s\n",
                        a.id.c_str(), a.display_name.c_str(),
                        a.protocol.c_str(), a.default_rel_path.c_str());
        }
        std::puts("Preview changes with: extensa setup <agent> --dry-run");
        return 0;
    }

    if (opts.agent.empty()) {
        std::fprintf(stderr, "extensa setup: missing <agent> name (try `extensa setup --list`)\n");
        return 2;
    }

    const SetupResult res = run_agent_setup(opts);
    if (!res.error.empty()) {
        std::fprintf(stderr, "extensa setup error: %s\n", res.error.c_str());
        return res.usage_error ? 2 : 1;
    }
    if (!res.message.empty()) {
        std::printf("%s\n", res.message.c_str());
    }
    if (!res.preview.empty() && opts.mode == Mode::DryRun) {
        std::printf("\n%s", res.preview.c_str());
    }
    return res.ok ? 0 : 1;
}

}  // namespace extensa::setup
