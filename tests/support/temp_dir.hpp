#pragma once

#include "extensa/core/win_compat.hpp"

#include <atomic>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

namespace extensa::tests {

class TempDir {
public:
    explicit TempDir(std::string_view prefix) {
        namespace fs = std::filesystem;
        static std::atomic<uint64_t> next_id{0};
        const auto root = fs::absolute(fs::temp_directory_path());
        const auto stem = std::string(prefix) + "-" + std::to_string(compat::current_pid()) + "-";
        for (;;) {
            path_ = root / (stem + std::to_string(next_id.fetch_add(1, std::memory_order_relaxed)));
            std::error_code ec;
            if (fs::create_directory(path_, ec)) break;
            if (ec && ec != std::errc::file_exists) {
                throw fs::filesystem_error("create test directory", path_, ec);
            }
        }
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

}  // namespace extensa::tests
