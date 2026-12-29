#pragma once

#include "extensa/ops/cpu_nvfp4.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <random>

namespace extensa::tests::nvfp4_scale {

struct SynthSlotLayout {
    uint32_t H{0};
    uint32_t I{0};
    uint64_t g_data_off{0}, g_scale_off{0}, g_scale_u8_bytes{0};
    uint64_t u_data_off{0}, u_scale_off{0}, u_scale_u8_bytes{0};
    uint64_t d_data_off{0}, d_scale_off{0}, d_scale_u8_bytes{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};
    bool sc6{false};
};

inline SynthSlotLayout make_synth_layout(uint32_t H, uint32_t I, bool sc6) {
    SynthSlotLayout l{};
    l.H = H;
    l.I = I;
    l.sc6 = sc6;
    const uint64_t gu_data = static_cast<uint64_t>(I) * (H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(H) * (I >> 1);
    l.g_scale_u8_bytes = static_cast<uint64_t>(I) * (H >> 4);
    l.u_scale_u8_bytes = l.g_scale_u8_bytes;
    l.d_scale_u8_bytes = static_cast<uint64_t>(H) * (I >> 4);
    const uint64_t gu_sc = sc6 ? ((l.g_scale_u8_bytes * 3ull) >> 2) : l.g_scale_u8_bytes;
    const uint64_t dn_sc = sc6 ? ((l.d_scale_u8_bytes * 3ull) >> 2) : l.d_scale_u8_bytes;
    uint64_t off = 0;
    l.g_data_off = off; off = align_up(off + gu_data, 256);
    l.g_scale_off = off; off = align_up(off + gu_sc, 256);
    l.u_data_off = off; off = align_up(off + gu_data, 256);
    l.u_scale_off = off; off = align_up(off + gu_sc, 256);
    l.d_data_off = off; off = align_up(off + dn_data, 256);
    l.d_scale_off = off; off = align_up(off + dn_sc, 256);
    l.meta_off = off; off = align_up(off + 256ull, 256);
    l.slot_bytes = off;
    return l;
}

// Fill a legacy 8-bit slot with deterministic pseudo-random weights and scales in [min_sc, max_sc].
inline void fill_synth_legacy_slot(uint8_t* slot,
                                   const SynthSlotLayout& u8l,
                                   uint32_t seed,
                                   uint8_t min_sc = 0x20u,
                                   uint8_t max_sc = 0x5Fu,
                                   bool inject_outlier = false) {
    std::mt19937 rng(seed);
    std::memset(slot, 0, static_cast<size_t>(u8l.slot_bytes));
    auto fill_bytes = [&](uint64_t off, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) slot[off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    };
    auto fill_scales = [&](uint64_t off, uint64_t n) {
        const uint32_t span = static_cast<uint32_t>(max_sc - min_sc) + 1u;
        for (uint64_t i = 0; i < n; ++i) {
            slot[off + i] = static_cast<uint8_t>(min_sc + (rng() % span));
        }
    };
    const uint64_t gu_data = static_cast<uint64_t>(u8l.I) * (u8l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(u8l.H) * (u8l.I >> 1);
    fill_bytes(u8l.g_data_off, gu_data);
    fill_bytes(u8l.u_data_off, gu_data);
    fill_bytes(u8l.d_data_off, dn_data);
    fill_scales(u8l.g_scale_off, u8l.g_scale_u8_bytes);
    fill_scales(u8l.u_scale_off, u8l.u_scale_u8_bytes);
    fill_scales(u8l.d_scale_off, u8l.d_scale_u8_bytes);
    if (inject_outlier) {
        slot[u8l.g_scale_off] = 0x05u;          // subnormal + huge span (> 63)
        slot[u8l.g_scale_off + 7u] = 0x6Cu;     // span = 0x67 = 103 > 63
        slot[u8l.d_scale_off + 3u] = 0x02u;
        slot[u8l.d_scale_off + 19u] = 0x60u;
    }
    auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(slot + u8l.meta_off);
    meta->gate_input_scale = 1.0f;
    meta->gate_weight_scale2 = 0.015f;
    meta->up_input_scale = 1.0f;
    meta->up_weight_scale2 = 0.013f;
    meta->down_input_scale = 1.0f;
    meta->down_weight_scale2 = 0.017f;
    ops::stamp_expert_scale_flags(slot,
                                  u8l.g_scale_off, u8l.g_scale_u8_bytes,
                                  u8l.u_scale_off, u8l.u_scale_u8_bytes,
                                  u8l.d_scale_off, u8l.d_scale_u8_bytes,
                                  u8l.meta_off);
}

// Convert a legacy 8-bit slot into an SC6 slot (or cpu-only outlier with side table).
inline bool convert_legacy_to_packed_slot(const uint8_t* src_u8,
                                       const SynthSlotLayout& u8l,
                                       uint8_t* dst_sc6,
                                       const SynthSlotLayout& sc6l,
                                       std::unique_ptr<uint8_t[]>& out_outlier_buf) {
    std::memset(dst_sc6, 0, static_cast<size_t>(sc6l.slot_bytes));
    const uint64_t gu_data = static_cast<uint64_t>(u8l.I) * (u8l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(u8l.H) * (u8l.I >> 1);
    std::memcpy(dst_sc6 + sc6l.g_data_off, src_u8 + u8l.g_data_off, static_cast<size_t>(gu_data));
    std::memcpy(dst_sc6 + sc6l.u_data_off, src_u8 + u8l.u_data_off, static_cast<size_t>(gu_data));
    std::memcpy(dst_sc6 + sc6l.d_data_off, src_u8 + u8l.d_data_off, static_cast<size_t>(dn_data));
    std::memcpy(dst_sc6 + sc6l.meta_off, src_u8 + u8l.meta_off, 24u);

    const bool packed = ops::pack_expert_slot_sc6(
        dst_sc6,
        src_u8 + u8l.g_scale_off, u8l.g_scale_u8_bytes, sc6l.g_scale_off,
        src_u8 + u8l.u_scale_off, u8l.u_scale_u8_bytes, sc6l.u_scale_off,
        src_u8 + u8l.d_scale_off, u8l.d_scale_u8_bytes, sc6l.d_scale_off,
        sc6l.meta_off);
    if (!packed) {
        const uint64_t tot = u8l.g_scale_u8_bytes + u8l.u_scale_u8_bytes + u8l.d_scale_u8_bytes;
        out_outlier_buf = std::make_unique<uint8_t[]>(static_cast<size_t>(tot));
        std::memcpy(out_outlier_buf.get(), src_u8 + u8l.g_scale_off, static_cast<size_t>(u8l.g_scale_u8_bytes));
        std::memcpy(out_outlier_buf.get() + u8l.g_scale_u8_bytes, src_u8 + u8l.u_scale_off, static_cast<size_t>(u8l.u_scale_u8_bytes));
        std::memcpy(out_outlier_buf.get() + u8l.g_scale_u8_bytes + u8l.u_scale_u8_bytes, src_u8 + u8l.d_scale_off, static_cast<size_t>(u8l.d_scale_u8_bytes));
        ops::stamp_expert_sc6_outlier(dst_sc6, sc6l.meta_off, out_outlier_buf.get(),
                                      u8l.g_scale_u8_bytes, u8l.u_scale_u8_bytes, u8l.d_scale_u8_bytes);
    }
    return packed;
}

}  // namespace extensa::tests::nvfp4_scale
