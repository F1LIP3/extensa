#pragma once

// Zero-dependency ANSI terminal monitor (`extensa top`) polling `GET /metrics`.
// Strictly CUDA-free and portable across Linux and Windows.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace extensa {

struct TopOptions {
    std::string host{"127.0.0.1"};
    uint16_t port{8087};
    std::string api_key_file;
    uint32_t interval_ms{500};
    bool once{false};
};

// Strip terminal control bytes (C0, DEL, raw 0x80..0x9F, UTF-8 C1) and invalid UTF-8 while preserving
// valid multi-byte UTF-8 without splitting a sequence at `max_len` (0 = unlimited).
std::string sanitize_terminal_text(std::string_view s, size_t max_len = 0u);

// Parse `extensa top [...]` arguments without performing network I/O.
bool parse_top_args(int argc, const char* const* argv, TopOptions& out, std::string& err);

// Render a single metrics JSON payload into an ANSI terminal dashboard frame (pure, unit-testable).
std::string render_top_frame(std::string_view metrics_json,
                             const std::string& endpoint,
                             bool use_ansi = true);

// Execute `extensa top` CLI entrypoint (returns 0 on clean exit, 2 on usage error, 1 on connection failure).
int run_top_cli(int argc, const char* const* argv);

}  // namespace extensa
