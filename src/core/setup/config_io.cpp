// Module: Zero-dependency coding-agent setup helper (`extensa setup`).
// Preserves existing user settings, writes atomically (temp + rename, 0600 on POSIX),
// and redacts non-default API keys in dry-run previews.

#include "extensa/core/detail/setup_internal.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

#ifndef _WIN32
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa::setup::detail {

namespace {

std::string trim_trailing_slash(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}

}  // namespace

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

// Unique sibling temp name: pid + per-process counter + clock bits, created exclusively (O_EXCL /
// CREATE_NEW) so a stale or concurrent temp is never truncated and a planted symlink is never followed.
namespace {

fs::path unique_temp_sibling(const fs::path& p, unsigned attempt) {
    static std::atomic<unsigned> counter{0};
    const auto ticks = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return fs::path(p.string() + ".extensa-tmp." + std::to_string(compat::current_pid()) + "." +
                    std::to_string(counter.fetch_add(1u) + 1u) + "." + std::to_string((ticks ^ (ticks >> 20)) & 0xffffffull) +
                    "." + std::to_string(attempt));
}

#ifndef _WIN32
// Directory fsync is best-effort on filesystems that cannot sync a directory; real I/O errors are not.
bool fsync_unsupported(int e) {
    return e == EINVAL || e == ENOTSUP || e == EOPNOTSUPP || e == EBADF || e == EROFS;
}
#endif

// Atomically replaces p with content (0600 on POSIX). Any failure before the rename leaves p untouched
// and removes the temp. A symlinked p (dotfile managers) is resolved first so the link survives and the
// real file is replaced. A failed post-rename directory sync is reported as a warning, not an error: the
// new content is already in place, only its crash durability is uncertain.
}  // namespace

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

std::string redact_key_for_preview(const std::string& key) {
    if (key.empty() || key == "local-extensa" || key == "extensa") return key;
    return "<REDACTED>";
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

}  // namespace extensa::setup::detail
