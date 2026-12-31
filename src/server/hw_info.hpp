#pragma once

// GPU hardware telemetry via dynamically loaded NVML (no build-time dependency).
// Degrades to ok=false when NVML is unavailable (no NVIDIA driver / non-Linux-CUDA box).

#include <cstdint>
#include <string>

namespace extensa::server {

struct HwSnapshot {
    bool ok{false};
    std::string gpu_name;
    double temp_c{0}, power_w{0}, power_limit_w{0};
    uint32_t fan_pct{0}, util_gpu{0}, util_mem{0};
    uint64_t vram_total{0}, vram_used{0}, vram_free{0};
};

// Throttled (>=1.5 s) best-effort refresh; thread-safe; returns a copy of the last good
// snapshot (by value: the global is refreshed in place, so references must not outlive the call).
HwSnapshot hw_snapshot();

}  // namespace extensa::server