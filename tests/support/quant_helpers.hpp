#pragma once

#include "extensa/ops/detail/fp16_scalar.hpp"

#include <bit>
#include <cmath>
#include <cstdint>

namespace extensa::tests {

inline uint16_t f32_to_bf16_trunc(float value) {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16);
}

inline uint16_t f32_to_bf16_rn(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if (bits & 0x007fffffu) bits |= 0x00400000u;
        return static_cast<uint16_t>(bits >> 16);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_to_f32(uint16_t value) {
    return std::bit_cast<float>(static_cast<uint32_t>(value) << 16);
}

using ops::detail::f32_to_f16_scalar_rn;

inline float f16_to_f32(uint16_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;
    const uint32_t exponent = (value >> 10) & 0x1fu;
    const uint32_t mantissa = value & 0x03ffu;
    if (exponent == 0) {
        const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
        return sign ? -magnitude : magnitude;
    }
    const uint32_t rebased = exponent == 31 ? 255u : exponent + 112u;
    return std::bit_cast<float>(sign | (rebased << 23) | (mantissa << 13));
}

inline uint32_t lcg_next(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

inline uint32_t mix_u32(uint32_t value) {
    value = (value ^ (value >> 16)) * 0x7feb352du;
    value = (value ^ (value >> 15)) * 0x846ca68bu;
    return value ^ (value >> 16);
}

class Xorshift64 {
public:
    explicit Xorshift64(uint64_t seed) : state_(seed) {}

    uint32_t next_u32() {
        state_ ^= state_ >> 12;
        state_ ^= state_ << 25;
        state_ ^= state_ >> 27;
        return static_cast<uint32_t>((state_ * 2685821657736338717ull) >> 32);
    }

    float uniform(float low, float high) {
        const float fraction = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return low + (high - low) * fraction;
    }

private:
    uint64_t state_;
};

}  // namespace extensa::tests
