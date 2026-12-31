#pragma once

#include <chrono>
#include <cstdio>
#include <exception>
#include <span>
#include <string_view>

namespace extensa::tests {

// Cpu tests make no CUDA calls and run under --cpu-only. Bench tests are host-only timing loops that
// run in full runs but stay out of --cpu-only (and so out of sanitizer runs). Gpu tests need a device.
enum class TestDomain { Cpu, Bench, Gpu };

struct TestCase {
    const char* name;
    TestDomain domain;
    bool (*run)();
    bool opt_in = false;
};

template<auto Function>
constexpr TestCase test_case(const char* name, TestDomain domain, bool opt_in = false) {
    return {name, domain, [] {
        if constexpr (requires { static_cast<bool>(Function()); }) {
            return static_cast<bool>(Function());
        } else {
            Function();
            return true;
        }
    }, opt_in};
}

inline int run_tests(int argc, char** argv, std::span<const TestCase> cases,
                     void (*prepare_gpu)(), std::string_view compact_test) {
    bool cpu_only = false;
    bool list = false;
    bool real_compact = false;
    std::string_view filter;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--cpu-only") {
            cpu_only = true;
        } else if (arg == "--list") {
            list = true;
        } else if (arg == "--real-compact") {
            real_compact = true;
        } else if (arg == "--filter") {
            if (i + 1 == argc || std::string_view(argv[i + 1]).starts_with("--") ||
                argv[i + 1][0] == '\0') {
                std::fputs("--filter requires a nonempty substring\n", stderr);
                return 2;
            }
            filter = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown test flag: %s\n", argv[i]);
            return 2;
        }
    }

    bool gpu_prepared = false;
    size_t total = 0;
    size_t passed = 0;
    for (const TestCase& test : cases) {
        const bool gpu = test.domain == TestDomain::Gpu;
        const std::string_view name(test.name);
        if ((cpu_only && test.domain != TestDomain::Cpu) || name.find(filter) == std::string_view::npos ||
            (real_compact && name != compact_test) ||
            (test.opt_in && !list && !real_compact && filter.empty())) {
            continue;
        }

        ++total;
        const char* tag = gpu ? "gpu" : test.domain == TestDomain::Bench ? "bench" : "cpu";
        if (list) {
            std::printf("[%s] %s\n", tag, test.name);
            continue;
        }
        if (gpu && !gpu_prepared) {
            prepare_gpu();
            gpu_prepared = true;
        }

        std::printf("[RUN] [%s] %s\n", tag, test.name);
        std::fflush(stdout);
        const auto start = std::chrono::steady_clock::now();
        bool ok = false;
        try {
            ok = test.run();
        } catch (const std::exception& e) {
            std::fflush(stdout);
            std::fprintf(stderr, "[ERROR] %s threw std::exception: %s\n", test.name, e.what());
            std::fflush(stderr);
            ok = false;
        } catch (...) {
            std::fflush(stdout);
            std::fprintf(stderr, "[ERROR] %s threw unknown exception\n", test.name);
            std::fflush(stderr);
            ok = false;
        }
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start);
        std::printf("[%s] %s (%.3f ms)\n", ok ? "PASS" : "FAIL", test.name, elapsed.count());
        std::fflush(stdout);
        if (ok) ++passed;
    }

    if (total == 0) {
        std::fputs("No tests matched the selection\n", stderr);
        return 1;
    }
    if (list) return 0;

    std::printf("%zu/%zu tests passed\n", passed, total);
    if (passed != total) return 1;
    std::puts(cpu_only ? "ALL EXTENSA CPU-ONLY UNIT TESTS PASSED!"
                       : "ALL EXTENSA UNIT TESTS PASSED!");
    return 0;
}

}  // namespace extensa::tests
