#pragma once

#include "extensa/core/memory.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>

// Synthetic NVFP4 expert slots (raw UE4M3 scales) shared by the prefill and graph tests.
namespace extensa::tests::fixture {

inline float ue4m3_to_f32_host(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float val = (e == 0u) ? (static_cast<float>(m) * (1.0f / 512.0f))
                          : (std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7));
    return s ? -val : val;
}

inline float e2m1_to_f32_host(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

struct PrefillExpertLayout {
    uint32_t H{2048u};
    uint32_t I{512u};
    uint64_t gate_data_off{0};
    uint64_t gate_scale_off{0};
    uint64_t up_data_off{0};
    uint64_t up_scale_off{0};
    uint64_t down_data_off{0};
    uint64_t down_scale_off{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};

    static PrefillExpertLayout make(uint32_t hidden, uint32_t inter) {
        PrefillExpertLayout l{};
        l.H = hidden;
        l.I = inter;
        const uint64_t gu_d = static_cast<uint64_t>(inter) * (hidden >> 1);
        const uint64_t gu_s = static_cast<uint64_t>(inter) * (hidden >> 4);
        const uint64_t dn_d = static_cast<uint64_t>(hidden) * (inter >> 1);
        const uint64_t dn_s = static_cast<uint64_t>(hidden) * (inter >> 4);
        uint64_t off = 0;
        l.gate_data_off = off; off = extensa::align_up(off + gu_d, 256);
        l.gate_scale_off = off; off = extensa::align_up(off + gu_s, 256);
        l.up_data_off = off; off = extensa::align_up(off + gu_d, 256);
        l.up_scale_off = off; off = extensa::align_up(off + gu_s, 256);
        l.down_data_off = off; off = extensa::align_up(off + dn_d, 256);
        l.down_scale_off = off; off = extensa::align_up(off + dn_s, 256);
        l.meta_off = off;
        l.slot_bytes = extensa::align_up(off + 256ull, 256);
        return l;
    }
};

inline void fill_synth_nvfp4_slot(uint8_t* slot, const PrefillExpertLayout& L, std::mt19937& rng) {
    std::memset(slot, 0, static_cast<size_t>(L.slot_bytes));
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sc_d(0x30, 0x48);
    const uint64_t gu_d = static_cast<uint64_t>(L.I) * (L.H >> 1);
    const uint64_t gu_s = static_cast<uint64_t>(L.I) * (L.H >> 4);
    const uint64_t dn_d = static_cast<uint64_t>(L.H) * (L.I >> 1);
    const uint64_t dn_s = static_cast<uint64_t>(L.H) * (L.I >> 4);
    for (uint64_t i = 0; i < gu_d; ++i) {
        slot[L.gate_data_off + i] = static_cast<uint8_t>(byte_d(rng));
        slot[L.up_data_off + i] = static_cast<uint8_t>(byte_d(rng));
    }
    for (uint64_t i = 0; i < gu_s; ++i) {
        slot[L.gate_scale_off + i] = static_cast<uint8_t>(sc_d(rng));
        slot[L.up_scale_off + i] = static_cast<uint8_t>(sc_d(rng));
    }
    for (uint64_t i = 0; i < dn_d; ++i) {
        slot[L.down_data_off + i] = static_cast<uint8_t>(byte_d(rng));
    }
    for (uint64_t i = 0; i < dn_s; ++i) {
        slot[L.down_scale_off + i] = static_cast<uint8_t>(sc_d(rng));
    }
    float meta[6] = {1.0f, 0.008f, 1.0f, 0.008f, 1.0f, 0.008f};
    std::memcpy(slot + L.meta_off, meta, sizeof(meta));
}

}  // namespace extensa::tests::fixture
