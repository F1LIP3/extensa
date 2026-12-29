#include "extensa/core/os_compat.hpp"

#include <cerrno>
#include <cstdlib>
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

void remove_stale_tmp_files_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        const size_t pos = name.find(".tmp.");
        if (pos == std::string::npos) continue;
        const size_t pid_start = pos + 5;
        size_t pid_end = pid_start;
        while (pid_end < name.size() && name[pid_end] >= '0' && name[pid_end] <= '9') ++pid_end;
        if (pid_end == pid_start) continue;
        const std::string pid_str = name.substr(pid_start, pid_end - pid_start);
        errno = 0;
        const long pid = std::strtol(pid_str.c_str(), nullptr, 10);
        if (errno == ERANGE || pid > static_cast<long>(std::numeric_limits<pid_t>::max())) continue;
        if (pid <= 0 || (::kill(static_cast<pid_t>(pid), 0) != 0 && errno == ESRCH)) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
    }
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

void remove_stale_tmp_files_in_dir(const std::string& dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        if (!ent.is_regular_file(ec)) continue;
        const std::string name = ent.path().filename().string();
        if (name.find(".tmp.") != std::string::npos) {
            std::error_code rec;
            fs::remove(ent.path(), rec);
        }
    }
}

void fsync_directory(const std::string&) {}

#endif  // _WIN32

bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns) {
    return stat_regular_file(path, out_size, out_mtime_ns) == FileStatResult::Ok;
}

}  // namespace extensa::os_compat
