#pragma once

#include <cstddef>
#include <cstdint>

#ifndef EXTENSA_QSA_HD
#ifdef __CUDACC__
#define EXTENSA_QSA_HD __host__ __device__
#else
#define EXTENSA_QSA_HD
#endif
#endif

namespace extensa::models::qwen4_moe::kernels {

// QSA KV cache + Indexer Layout (1,024 tokens per page across all 10 QSA layers):
//   Mode 0 (legacy INT8 + FP32 idx, default for standalone unit tests when q4_kv=false, idx_fp8=false):
//     K_i8:       1024 * 2 * 256       =   524,288 B  (off 0)
//     K_scales:   1024 * 2 * 4 * 2     =    16,384 B  (off 524,288)
//     V_i8:       1024 * 2 * 256       =   524,288 B  (off 540,672)
//     V_scales:   1024 * 2 * 4 * 2     =    16,384 B  (off 1,064,960)
//     idx_pooled: 256 * 128 * 4        =   131,072 B  (off 1,081,344)
//     Per-layer stride: 1,212,416 B; 10 QSA layers = 12,124,160 B (11.56 MiB <= 7 expert slots).
//   Mode 1 (INT8 KV + group-4 FP8-E4M3 + FP16 scale K_idx, engine default --kv-mode int8):
//     K_i8/K_sc/V_i8/V_sc identical; idx_fp8 = 256 * (128 + 2) = 33,280 B (off 1,081,344)
//     Per-layer stride: 1,114,624 B; 10 QSA layers = 11,146,240 B (10.63 MiB <= 7 expert slots).
//   Mode 2 (Sign-Magnitude Group-32 INT4 KV + FP8-E4M3 K_idx, --kv-mode int4):
//     K_i4:       1024 * 2 * 128       =   262,144 B  (off 0)
//     K_scales:   1024 * 2 * 8 * 2     =    32,768 B  (off 262,144)
//     V_i4:       1024 * 2 * 128       =   262,144 B  (off 294,912)
//     V_scales:   1024 * 2 * 8 * 2     =    32,768 B  (off 557,056)
//     idx_fp8:    256 * (128 + 2)      =    33,280 B  (off 589,824)
//     Per-layer stride: 623,104 B; 10 QSA layers = 6,231,040 B (5.94 MiB <= 4 expert slots!).
// When kv.pages == nullptr, QSA kernels fall back to legacy flat buffers (used by standalone unit tests).
struct QsaKvView {
    static constexpr uint32_t kPageShift = 10u;
    static constexpr uint32_t kPageTokens = 1u << kPageShift;       // 1,024 tokens / page
    static constexpr uint32_t kPageMask = kPageTokens - 1u;         // 1,023
    static constexpr uint32_t kPageIdxShift = kPageShift - 2u;      // 8 (256 pooled-k blocks / page)
    static constexpr uint32_t kPageIdxMask = (1u << kPageIdxShift) - 1u;
    // Legacy INT8 + FP32 pooled-k page layout
    static constexpr uint64_t kKDataOff = 0ull;
    static constexpr uint64_t kKScaleOff = 524288ull;
    static constexpr uint64_t kVDataOff = 540672ull;
    static constexpr uint64_t kVScaleOff = 1064960ull;
    static constexpr uint64_t kIdxPoolOff = 1081344ull;
    static constexpr uint64_t kLayerStride = 1212416ull;
    static constexpr uint64_t kPageBytes = 10ull * kLayerStride;    // 12,124,160 B
    static constexpr uint32_t kSlotsPerPage = 7u;                   // 7 * 1,769,728 = 12,388,096 B
    // Legacy Stage 6B FP32 VRAM pooled-k page layout (1.25 MiB/page; 4 pages <= 3 expert slots)
    static constexpr uint64_t kIdxLayerStride = 131072ull;          // 256 * 128 * 4 B
    static constexpr uint64_t kIdxPageBytes = 10ull * kIdxLayerStride;  // 1,310,720 B
    static constexpr uint32_t kIdxPagesPerChunk = 4u;
    static constexpr uint32_t kIdxSlotsPerChunk = 3u;
    // Compressed group-4 FP8-E4M3 + FP16 scale pooled-k layout (~0.32 MiB/1K page; 5 pages <= 1 expert slot!)
    static constexpr uint64_t kIdxFp8DataBytes = 32768ull;          // 256 * 128 B
    static constexpr uint64_t kIdxFp8ScaleOff = 32768ull;           // 256 * 2 B (FP16)
    static constexpr uint64_t kIdxFp8LayerStride = 33280ull;        // 32,768 + 512 B (256B aligned)
    static constexpr uint64_t kIdxFp8PageBytes = 10ull * kIdxFp8LayerStride;  // 332,800 B (~0.32 MiB)
    static constexpr uint32_t kIdxFp8PagesPerChunk = 5u;            // 5 * 332,800 = 1,664,000 B <= 1 expert slot!
    static constexpr uint32_t kIdxFp8SlotsPerChunk = 1u;
    // INT8 KV + compressed FP8 pooled-k layout (10.63 MiB/1K page <= 7 expert slots)
    static constexpr uint64_t kI8Fp8LayerStride = 1114624ull;       // 1,081,344 + 33,280 B (256B aligned)
    static constexpr uint64_t kI8Fp8PageBytes = 10ull * kI8Fp8LayerStride;    // 11,146,240 B
    // Sign-Magnitude Group-32 INT4 KV + compressed FP8 pooled-k layout (5.94 MiB/1K page <= 4 expert slots!)
    static constexpr uint64_t kQ4KDataOff = 0ull;
    static constexpr uint64_t kQ4KScaleOff = 262144ull;             // 1024 * 2 * 128 B
    static constexpr uint64_t kQ4VDataOff = 294912ull;              // + 1024 * 2 * 8 * 2 B
    static constexpr uint64_t kQ4VScaleOff = 557056ull;             // + 1024 * 2 * 128 B
    static constexpr uint64_t kQ4IdxPoolOff = 589824ull;            // + 1024 * 2 * 8 * 2 B
    static constexpr uint64_t kQ4LayerStride = 623104ull;           // 589,824 + 33,280 B (256B aligned)
    static constexpr uint64_t kQ4PageBytes = 10ull * kQ4LayerStride;// 6,231,040 B (5.94 MiB <= 4 expert slots!)
    static constexpr uint32_t kQ4SlotsPerPage = 4u;                 // 4 * 1,769,728 = 7,078,912 B
    // Tuning constants for 26 SMs (RTX 5060)
    static constexpr uint32_t kIdxSplits = 26u;
    static constexpr uint32_t kSparseSplits = 16u;
    static constexpr uint32_t kSplitStrideFloats = 258u;            // (m, l, o[256]) per (step, qh, split)

    EXTENSA_QSA_HD inline constexpr uint64_t layer_stride() const {
        return q4_kv ? kQ4LayerStride : (idx_fp8 ? kI8Fp8LayerStride : kLayerStride);
    }
    EXTENSA_QSA_HD inline constexpr uint64_t page_bytes() const {
        return q4_kv ? kQ4PageBytes : (idx_fp8 ? kI8Fp8PageBytes : kPageBytes);
    }
    EXTENSA_QSA_HD inline constexpr uint32_t slots_per_page() const {
        return q4_kv ? kQ4SlotsPerPage : kSlotsPerPage;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_pool_off() const {
        return q4_kv ? kQ4IdxPoolOff : kIdxPoolOff;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_layer_stride() const {
        return idx_fp8 ? kIdxFp8LayerStride : kIdxLayerStride;
    }
    EXTENSA_QSA_HD inline constexpr uint64_t idx_page_bytes() const {
        return idx_fp8 ? kIdxFp8PageBytes : kIdxPageBytes;
    }
    EXTENSA_QSA_HD inline constexpr uint32_t idx_pages_per_chunk() const {
        return idx_fp8 ? kIdxFp8PagesPerChunk : kIdxPagesPerChunk;
    }
    EXTENSA_QSA_HD inline constexpr uint32_t idx_slots_per_chunk() const {
        return idx_fp8 ? kIdxFp8SlotsPerChunk : kIdxSlotsPerChunk;
    }

    uint8_t* const* pages{nullptr};
    uint32_t layer_idx{0};
    uint8_t* const* idx_pages{nullptr};  // Non-null entry -> compact VRAM pooled-k page for spilled host KV page!
    bool q4_kv{false};                   // True -> Sign-Magnitude Group-32 INT4 KV (4 expert slots/1K page)
    bool idx_fp8{false};                 // True -> Group-4 FP8-E4M3 + FP16 scale K_idx (~0.32 MiB/1K page)
};
#undef EXTENSA_QSA_HD

struct alignas(16) VerifyAcceptResult {
    uint32_t matched_drafts{0};
    uint32_t accepted{1};
    int32_t bonus_tok{-1};
    uint32_t stopped_on_eos{0};

    // Track C1/C2: On-GPU tree verify winning path (zero 2nd D2H / zero 2nd sync!)
    uint32_t win_branch{0};        // 0 = primary/linear branch, 1 = non-linear tree/Branch-B path
    uint32_t win_leaf{0};          // winning node index in [0..n_nodes-1]
    uint64_t win_path_packed{0};   // byte k = physical row of depth k (0 if strictly linear [0..accepted-1])
    int32_t win_tokens[8]{};       // accepted draft tokens along winning path [0..matched_drafts-1]

    // Track B1: Dual-stratum 7-warp counterfactual overlap telemetry for both p=0 and p>=1
    float pos0_entropy{0.0f};
    float pos1_entropy{0.0f};
    uint32_t has_ov_grid{0};
    uint32_t has_ov_grid_p1{0};
    float ov_grid[7]{};            // beta in {0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15} at p=0
    float ov_grid_p1[7]{};         // beta in {0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15} at p>=1

    // Track C2: Stochastic ReAnchor rejected-row top-8 target distribution p_rej
    int32_t rej_tok{-1};
    uint32_t rej_count{0};
    int32_t rej_top_ids[8]{};
    float rej_top_probs[8]{};
};
static_assert(sizeof(VerifyAcceptResult) <= 256u, "VerifyAcceptResult must fit in 256-byte pinned slot");

}  // namespace extensa::models::qwen4_moe::kernels
