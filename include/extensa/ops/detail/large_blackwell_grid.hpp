#pragma once

#include <cstdint>

namespace extensa::ops::detail {

struct HcReadGridPlan {
    uint32_t split_k{4u};
    uint32_t down_q6_ctas{64u};
    uint32_t down_inject_ctas{0u};
    uint32_t down_grid{64u};
    bool down_uses_b1_warp{false};
    bool down_half_tile{false};
    bool down_inject_split_b{false};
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
    // batch_retile=false keeps B=2..8 on full-tile SplitK=8 (128 Q6 CTAs + 4*B split-batch inject CTAs
    // for 2..8 <= 160 CTAs in a single wave on 170 SMs; 128 up CTAs with coalesced epilogue).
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
    p.down_inject_split_b = has_inject && split8 && !batch_retile && batch >= 2u && batch <= 8u;
    p.down_inject_ctas = has_inject ? (p.down_inject_split_b ? (4u * batch) : 4u) : 0u;
    p.down_grid = p.down_q6_ctas + p.down_inject_ctas;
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
    bool use_tc_splitk2{false};
    bool dn_preload_all{false};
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
    // Large Blackwell B=2..8 default (!batch_retile): full-tile m16n8k16 Tensor-Core SplitK=2 with separate
    // gate/up CTAs (4 * (inter_size/16) + 1 = 129 CTAs on 170 SMs vs 33 CTAs in the legacy TC kernel!).
    // Partials [4, B, inter_size] FP32 fit in-place inside out_dev [B, hidden_size] when hidden_size >= 4 * inter_size
    // (exact match for Qwen4 2048 == 4 * 512: zero extra VRAM, zero FP16 truncation!).
    const bool splitk2_shape_ok = (inter_size >= 16u) && ((inter_size & 15u) == 0u) &&
                                  (hidden_size >= 4u * inter_size) && ((hidden_size & 63u) == 0u);
    p.use_tc_splitk2 = large_blackwell && !p.use_wide && batch >= 2u && batch <= 8u && splitk2_shape_ok;
    if (p.use_wide) {
        p.gu_blocks = inter_size;
        p.gu_block_threads = 128u;
        p.dn_blocks = (hidden_size + 3u) / 4u;
    } else if (p.use_tc_splitk2) {
        p.gu_blocks = 4u * (inter_size / 16u);
        p.gu_block_threads = 128u;
        p.dn_blocks = (hidden_size + 15u) / 16u;
        p.dn_preload_all = (inter_size == 512u);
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

struct AttnOutSplitK4GridPlan {
    bool use_splitk4{false};
    bool use_b1_vec{false};
    uint32_t split_k{1u};
    uint32_t row_tiles{0u};
    uint32_t grid{0u};
    uint32_t partial_bytes{0u};
};

// Large-Blackwell B=1..8 attention/GDN output projection ([2048, 4096] Q6_32) SplitK=4 plan:
// 128 full 16-row tiles x 4 K-splits = 512 CTAs (3.01 CTAs/SM on 170 SMs; B=1 uses the 4-rows/warp
// HFMA2 vector kernel with 0 retirement atomics; B=2..8 uses full-tile m16n8k16 TC). Unscaled FP32
// partials [4, B, 2048] (32 KB at B=1, <= 256 KB at B=8) live inside the idle d_b_hc_gate_ (512 KB)
// buffer and are reduced directly inside gr_post_residual_rmsnorm_splitk4 with zero extra launches/VRAM.
inline constexpr AttnOutSplitK4GridPlan plan_attn_out_q6_splitk4_grid(bool large_blackwell,
                                                                      uint32_t batch,
                                                                      uint32_t rows,
                                                                      uint32_t cols,
                                                                      bool packed_q6) {
    AttnOutSplitK4GridPlan p{};
    p.use_splitk4 = large_blackwell && packed_q6 && batch >= 1u && batch <= 8u &&
                    rows == 2048u && cols == 4096u;
    if (p.use_splitk4) {
        p.use_b1_vec = (batch == 1u);
        p.split_k = 4u;
        p.row_tiles = rows / 16u;
        p.grid = p.row_tiles * p.split_k;
        p.partial_bytes = p.split_k * batch * rows * 4u;
    }
    return p;
}

}  // namespace extensa::ops::detail
