#include "extensa/core/os_compat.hpp"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>

#ifndef _WIN32
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace extensa::os_compat {

namespace {

bool parse_strict_unsigned_digits(std::string_view sv, uint64_t& out) {
    if (sv.empty()) return false;
    uint64_t val = 0u;
    for (const char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10u) return false;
        val = val * 10u + digit;
    }
    out = val;
    return true;
}

}  // namespace

#ifndef _WIN32

std::string errno_str() { return std::strerror(errno); }

bool pread_full(int fd, void* dst, uint64_t n, uint64_t off, bool* out_eof) {
    if (out_eof) *out_eof = false;
    auto* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, out + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
            if (out_eof) *out_eof = true;
            errno = EIO;
            return false;
        }
        if (r < 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

bool pwrite_full(int fd, const void* src, uint64_t n, uint64_t off) {
    const auto* in = static_cast<const uint8_t*>(src);
    uint64_t done = 0;
    while (done < n) {
        const ssize_t r = ::pwrite(fd, in + done, n - done, static_cast<off_t>(off + done));
        if (r < 0 && errno == EINTR) continue;
        if (r == 0) {
            errno = EIO;
            return false;
        }
        if (r < 0) return false;
        done += static_cast<uint64_t>(r);
    }
    return true;
}

void touch_file_mtime(const std::string& path) {
    struct timespec ts[2];
    ts[0].tv_sec = 0;
    ts[0].tv_nsec = UTIME_OMIT;
    ts[1].tv_sec = 0;
    ts[1].tv_nsec = UTIME_NOW;
    (void) ::utimensat(AT_FDCWD, path.c_str(), ts, 0);
}

FileStatResult stat_regular_file(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    struct stat st{};
    if (::stat(path.c_str(), &st) != 0) {
        if (errno == ENOENT || errno == ENOTDIR) return FileStatResult::Missing;
        return FileStatResult::TransientError;
    }
    if (!S_ISREG(st.st_mode)) return FileStatResult::NotRegular;
    out_size = static_cast<uint64_t>(st.st_size);
    out_mtime_ns = static_cast<int64_t>(st.st_mtim.tv_sec) * 1000000000ll + static_cast<int64_t>(st.st_mtim.tv_nsec);
    return FileStatResult::Ok;
}

bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes) {
    struct statvfs vfs{};
    if (::statvfs(dir.c_str(), &vfs) != 0) return false;
    out_avail_bytes = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
    return true;
}

void fsync_directory(const std::string& dir) {
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }
}

#else  // _WIN32

void touch_file_mtime(const std::string& path) {
    std::error_code ec;
    std::filesystem::last_write_time(path, std::filesystem::file_time_type::clock::now(), ec);
}

FileStatResult stat_regular_file(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    std::error_code ec;
    const auto st = std::filesystem::status(path, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory) {
            return FileStatResult::Missing;
        }
        return FileStatResult::TransientError;
    }
    if (st.type() == std::filesystem::file_type::not_found) return FileStatResult::Missing;
    if (!std::filesystem::is_regular_file(st)) return FileStatResult::NotRegular;
    out_size = std::filesystem::file_size(path, ec);
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return FileStatResult::Missing;
        return FileStatResult::TransientError;
    }
    out_mtime_ns = static_cast<int64_t>(std::filesystem::last_write_time(path, ec).time_since_epoch().count());
    if (ec) {
        if (ec == std::errc::no_such_file_or_directory) return FileStatResult::Missing;
        return FileStatResult::TransientError;
    }
    return FileStatResult::Ok;
}

bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes) {
    std::error_code ec;
    const auto sp = std::filesystem::space(dir, ec);
    if (ec) return false;
    out_avail_bytes = static_cast<uint64_t>(sp.available);
    return true;
}

void fsync_directory(const std::string&) {}

#endif  // _WIN32

std::string strip_trailing_path_separators(std::string path) {
#ifdef _WIN32
    auto is_sep = [](char ch) { return ch == '/' || ch == '\\'; };
    auto is_drive_letter = [](char ch) {
        return (ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z');
    };
    while (path.size() > 1u && is_sep(path.back())) {
        if (path.size() == 3u && is_drive_letter(path[0]) && path[1] == ':') break;
        if (path.size() == 2u && path[0] == '\\' && path[1] == '\\') break;
        if (path.size() == 7u && path[0] == '\\' && path[1] == '\\' &&
            (path[2] == '?' || path[2] == '.') && path[3] == '\\' &&
            is_drive_letter(path[4]) && path[5] == ':') {
            break;
        }
        path.pop_back();
    }
#else
    while (path.size() > 1u && path.back() == '/') {
        path.pop_back();
    }
#endif
    return path;
}

bool parse_recognized_tmp_filename(std::string_view name,
                                   std::span<const std::string_view> recognized_base_suffixes,
                                   int64_t* out_pid) {
    if (recognized_base_suffixes.empty()) return false;
    constexpr std::string_view kTmpMarker = ".tmp.";
    const size_t pos = name.find(kTmpMarker);
    if (pos == std::string_view::npos || pos == 0u) return false;

    const std::string_view base = name.substr(0u, pos);
    bool base_ok = false;
    for (const std::string_view suffix : recognized_base_suffixes) {
        if (!suffix.empty() && base.size() > suffix.size() &&
            base.compare(base.size() - suffix.size(), suffix.size(), suffix) == 0) {
            base_ok = true;
            break;
        }
    }
    if (!base_ok) return false;

    const std::string_view rest = name.substr(pos + kTmpMarker.size());
    const size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0u || dot + 1u >= rest.size()) return false;

    const std::string_view pid_sv = rest.substr(0u, dot);
    const std::string_view seq_sv = rest.substr(dot + 1u);

    uint64_t pid_u64 = 0u;
    uint64_t seq_u64 = 0u;
    if (!parse_strict_unsigned_digits(pid_sv, pid_u64) ||
        !parse_strict_unsigned_digits(seq_sv, seq_u64)) {
        return false;
    }
    if (pid_u64 > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
    if (out_pid) *out_pid = static_cast<int64_t>(pid_u64);
    return true;
}

void remove_stale_tmp_files_in_dir(const std::string& dir,
                                   std::span<const std::string_view> recognized_base_suffixes) {
    if (dir.empty() || recognized_base_suffixes.empty()) return;
    namespace fs = std::filesystem;
    const std::string clean_dir = strip_trailing_path_separators(dir);
    std::error_code ec;
    const auto dir_st = fs::symlink_status(clean_dir, ec);
    if (ec || fs::is_symlink(dir_st) || !fs::is_directory(dir_st)) return;
    for (const auto& ent : fs::directory_iterator(clean_dir, ec)) {
        if (ec) break;
        std::error_code st_ec;
        const auto est = ent.symlink_status(st_ec);
        if (st_ec || fs::is_symlink(est) || !fs::is_regular_file(est)) continue;
        const std::string name = ent.path().filename().string();
#ifndef _WIN32
        int64_t pid = 0;
        if (!parse_recognized_tmp_filename(name, recognized_base_suffixes, &pid)) continue;
        if (pid > static_cast<int64_t>(std::numeric_limits<pid_t>::max())) continue;
        if (pid <= 0 || (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
#else
        if (!parse_recognized_tmp_filename(name, recognized_base_suffixes, nullptr)) continue;
        std::error_code rec;
        fs::remove(ent.path(), rec);
#endif
    }
}

bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    return stat_regular_file(path, out_size, out_mtime_ns) == FileStatResult::Ok;
}

}  // namespace extensa::os_compat
