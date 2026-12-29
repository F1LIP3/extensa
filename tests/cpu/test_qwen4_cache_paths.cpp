#include "../support/temp_dir.hpp"
#include "extensa/core/detail/cache_paths.hpp"
#include "extensa/core/assert.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

void test_warm_cache_paths() {
    namespace fs = std::filesystem;
    using extensa::warm_cache_path;
    using enum extensa::WarmAccess;
    const extensa::tests::TempDir temp("extensa-warm");
    const auto& tmp = temp.path();
    const auto model = tmp / "a" / "same model";
    const auto other = tmp / "b" / "same model";
    fs::create_directories(model);
    fs::create_directories(other);
    const auto xdg = (tmp / "xdg").string();
    const auto home = (tmp / "home").string();
    const auto resolve = [&](const fs::path& dir, extensa::WarmAccess access, const char* cache,
                             const char* profile = "") {
        return fs::path(warm_cache_path(dir.string(), profile, access, {cache, home.c_str(), nullptr}));
    };
    const auto target = resolve(model, Read, xdg.c_str());
    EXTENSA_ASSERT(target.parent_path() == tmp / "xdg/extensa/warm-cache");
    EXTENSA_ASSERT(target.filename().string().starts_with("same-model-") && target.extension() == ".bin");
    EXTENSA_ASSERT(!fs::exists(target.parent_path()));
    EXTENSA_ASSERT(resolve(model / ".", Read, xdg.c_str()) == target);
    EXTENSA_ASSERT(resolve(other, Read, xdg.c_str()) != target);
    const auto fallback = tmp / "home/.cache/extensa/warm-cache" / target.filename();
    EXTENSA_ASSERT(resolve(model, Read, nullptr) == fallback);
    EXTENSA_ASSERT(resolve(model, Read, "relative") == fallback);
    const auto local = warm_cache_path(model.string(), "", Read, {nullptr, home.c_str(), xdg.c_str()});
    EXTENSA_ASSERT(fs::path(local) == target);
    const auto legacy = model / ".extensa-warm-cache.bin";
    std::ofstream(legacy) << "legacy";
    EXTENSA_ASSERT(resolve(model, Read, xdg.c_str()) == legacy);
    EXTENSA_ASSERT(resolve(model, Write, xdg.c_str()) == target);
    EXTENSA_ASSERT(fs::is_directory(target.parent_path()));
    std::ofstream(target) << "new";
    EXTENSA_ASSERT(resolve(model, Read, xdg.c_str()) == target && fs::exists(legacy));
    for (auto access : {Read, Write}) {
        EXTENSA_ASSERT(resolve(model, access, xdg.c_str(), "custom.bin") == "custom.bin");
    }
    std::puts("Warm cache path tests passed");
}
