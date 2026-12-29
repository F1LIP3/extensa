#pragma once

#include <cstdint>
#include <string>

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
void remove_stale_tmp_files_in_dir(const std::string& dir);
void fsync_directory(const std::string& dir);

}  // namespace extensa::os_compat
