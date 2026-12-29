// Module: Shared internal header for split Qwen4Engine prefill/decode translation units.
// Siblings: engine_prefill.cpp, engine_prefill_cache.cpp, engine_decode.cpp, engine_decode_spec.cpp.
// Shared helpers: read_prefill_cpu_share_env() inline env helper.
// Targets: host orchestration (Linux/Windows).

#pragma once

#include "extensa/core/runtime_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdint>

namespace extensa::models::qwen4_moe {

inline uint32_t device_join_spin_us() {
    static const uint32_t spin_us = extensa::env::read_pcore_spin_us_env();
    return spin_us;
}

inline float read_prefill_cpu_share_env() {
    return extensa::env::parse_env_f32("EXTENSA_PREFILL_CPU_SHARE", -1.0f, 0.0f, 1.0f, /*clamp=*/true);
}

bool has_large_prefill_l2();

}  // namespace extensa::models::qwen4_moe
