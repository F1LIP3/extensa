#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace extensa::os_compat {

#ifndef _WIN32
std::string errno_str();
bool pread_full(int fd, void* dst, uint64_t n, uint64_t off, bool* out_eof = nullptr);
bool pwrite_full(int fd, const void* src, uint64_t n, uint64_t off);
#endif

enum class FileStatResult : uint8_t {
    Ok = 0,
    Missing,
    NotRegular,
    TransientError,
};

void touch_file_mtime(const std::string& path);
FileStatResult stat_regular_file(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns);
bool get_file_stat(const std::string& path, uint64_t& out_size, int64_t& out_mtime_ns);
bool default_query_free_space(const std::string& dir, uint64_t& out_avail_bytes);

// Strip trailing native path separators while preserving filesystem roots.
// On POSIX, strips only trailing '/' (preserving bare "/" and literal trailing '\' characters).
// On Windows, strips trailing '/' and '\' (preserving roots "/", "\", drive roots like "C:\",
// bare UNC prefix "\\", and extended drive roots like "\\?\C:\").
std::string strip_trailing_path_separators(std::string path);

// Match `<base>.tmp.<pid>.<seq>` where `<base>` does not contain ".tmp.", ends with one of
// `recognized_base_suffixes` (with at least one leading character before the suffix), and
// `<pid>` and `<seq>` are strictly non-empty unsigned decimal integers with no trailing text.
bool parse_recognized_tmp_filename(std::string_view name,
                                   std::span<const std::string_view> recognized_base_suffixes,
                                   int64_t* out_pid = nullptr);

// Remove regular non-symlink stale temp files matching `parse_recognized_tmp_filename` inside a
// non-symlink directory `dir`. On POSIX, also requires the embedded PID to be dead.
void remove_stale_tmp_files_in_dir(const std::string& dir,
                                   std::span<const std::string_view> recognized_base_suffixes);

void fsync_directory(const std::string& dir);

}  // namespace extensa::os_compat
