#pragma once

#include <cstdint>

namespace extensa::ops::detail {

struct HcReadGridPlan {
    uint32_t split_k{4u};
    uint32_t down_q6_ctas{64u};
    uint32_t down_grid{64u};
    bool down_uses_b1_warp{false};
    bool down_half_tile{false};
    uint32_t up_grid{64u};
    uint32_t up_dims_per_cta{16u};
    bool up_uses_b1_mix{false};
    bool up_half_tile{false};
    uint32_t partial_bytes{0u};
};

inline constexpr HcReadGridPlan plan_hc_read_q6_fp8_grid(bool large_blackwell,
                                                         uint32_t batch,
                                                         bool packed_q6_fp8,
                                                         bool has_inject,
                                                         bool use_pdl_v2,
                                                         bool batch_retile = true) {
    HcReadGridPlan p{};
    const bool split8 = large_blackwell && packed_q6_fp8;
    // batch_retile=false keeps B=2..8 on the pre-retile split8 shape (128 full-tile CTAs for hc.down and hc.up).
    const bool half_tile_batch = split8 && (batch == 1u || batch_retile);
    p.split_k = split8 ? 8u : 4u;
    if (split8 && batch == 1u) {
        p.down_q6_ctas = 512u;
        p.down_uses_b1_warp = true;
        p.down_half_tile = false;
    } else if (half_tile_batch) {
        p.down_q6_ctas = 256u;
        p.down_uses_b1_warp = false;
        p.down_half_tile = true;
    } else if (split8) {
        p.down_q6_ctas = 128u;
        p.down_uses_b1_warp = false;
        p.down_half_tile = false;
    } else {
        p.down_q6_ctas = 64u;
        p.down_uses_b1_warp = false;
        p.down_half_tile = false;
    }
    p.down_grid = p.down_q6_ctas + (has_inject ? 4u : 0u);
    if (batch == 1u && large_blackwell && use_pdl_v2) {
        p.up_grid = 512u;
        p.up_dims_per_cta = 4u;
        p.up_uses_b1_mix = true;
        p.up_half_tile = false;
    } else if (half_tile_batch) {
        p.up_grid = 256u;
        p.up_dims_per_cta = 8u;
        p.up_uses_b1_mix = false;
        p.up_half_tile = true;
    } else if (large_blackwell) {
        p.up_grid = 128u;
        p.up_dims_per_cta = 16u;
        p.up_uses_b1_mix = false;
        p.up_half_tile = false;
    } else {
        p.up_grid = 64u;
        p.up_dims_per_cta = 16u;
        p.up_uses_b1_mix = false;
        p.up_half_tile = false;
    }
    const uint32_t elem_bytes = (p.split_k == 8u) ? 2u : 4u;
    p.partial_bytes = p.split_k * batch * 256u * elem_bytes;
    return p;
}

struct SharedMxFp8GridPlan {
    bool use_wide{false};
    uint32_t gu_blocks{0u};
    uint32_t gu_grid{0u};
    uint32_t gu_block_threads{256u};
    uint32_t dn_blocks{0u};
    uint32_t dn_block_threads{128u};
    uint32_t extra_scratch_bytes{0u};
};

inline constexpr SharedMxFp8GridPlan plan_shared_mxfp8_grid(bool large_blackwell,
                                                            uint32_t batch,
                                                            uint32_t inter_size,
                                                            uint32_t hidden_size,
                                                            bool batch_retile = true) {
    SharedMxFp8GridPlan p{};
    p.use_wide = large_blackwell && (batch == 1u || (batch_retile && batch <= 8u));
    if (p.use_wide) {
        p.gu_blocks = inter_size;
        p.gu_block_threads = 128u;
        p.dn_blocks = (hidden_size + 3u) / 4u;
    } else {
        p.gu_blocks = (inter_size + 15u) / 16u;
        p.gu_block_threads = 256u;
        p.dn_blocks = (hidden_size + 15u) / 16u;
    }
    p.gu_grid = p.gu_blocks + 1u;
    p.dn_block_threads = 128u;
    p.extra_scratch_bytes = 0u;
    return p;
}

}  // namespace extensa::ops::detail
