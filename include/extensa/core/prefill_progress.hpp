#pragma once

#include <cstdint>

namespace extensa {

// In-flight prefill telemetry (Tier 1).
//
// Written by Qwen4Engine::forward_batch's chunk loop and Qwen4Engine::prefill_cached on the
// GPU-owner thread; read by the server Metrics::publish on that same thread. Plain fields, no
// atomics: a single thread writes and publishes, and /metrics readers only ever observe the
// immutable MetricsSnapshot built from these values.
struct PrefillProgress {
    bool active{false};            // a prefill is currently forwarding tokens
    uint32_t tokens_total{0};      // new (non-cached) tokens this prefill will forward
    uint32_t tokens_done{0};       // tokens forwarded so far (cumulative across forward_batch passes)
    uint32_t chunks_done{0};       // megabatch/chunk iterations completed
    uint64_t start_ms{0};          // steady_clock epoch-ms when the prefill began
    uint64_t last_ms{0};           // steady_clock epoch-ms of the previous chunk sample (windowed rate)
    double inst_tps{0.0};          // windowed instantaneous tokens/s over the last chunk interval
    char req_id[64]{0};            // originating request id (NUL-terminated, truncated to 63 chars)
    void (*tick)(void*){nullptr};  // publish trigger invoked after each chunk (CancelCheck-style fn ptr)
    void* tick_ctx{nullptr};       // opaque context handed to tick
};

}  // namespace extensa