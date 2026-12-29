#pragma once

#include "extensa/core/assert.hpp"

#include <cstdlib>
#include <optional>
#include <string>

namespace extensa::tests {

// Process-wide. Keep changes scoped to tests that control concurrent env readers.
class ScopedEnv {
public:
    explicit ScopedEnv(const char* name) : name_(name) {
        if (const char* value = std::getenv(name)) previous_ = value;
    }

    ScopedEnv(const char* name, const char* value) : ScopedEnv(name) { set(value); }
    ~ScopedEnv() { set(previous_ ? previous_->c_str() : nullptr); }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

    void set(const char* value) const {
#ifdef _WIN32
        // The Windows CRT represents an empty value by removing the variable.
        EXTENSA_ASSERT(::_putenv_s(name_.c_str(), value ? value : "") == 0);
#else
        EXTENSA_ASSERT((value ? ::setenv(name_.c_str(), value, 1) : ::unsetenv(name_.c_str())) == 0);
#endif
    }

private:
    std::string name_;
    std::optional<std::string> previous_;
};

}  // namespace extensa::tests
