#pragma once

// Module: Standalone 2-bit (Q2_32) screened lm_head — packer, top-K screening GEMV, exact rescore.
// Siblings: gemv_q6_lmhead.cu (Q6_32 bit-plane screened head), fp8_pack.cu (Q6_32/NVFP4 packers).
// Entry points: m5_q2_lmhead_{enabled,set_override}, pack_bf16_to_q2_32, gemv_q2_lmhead_screen_topk,
//   gemv_q2_lmhead_rescore_{bf16,mxfp8,fp8_row,q6}, gemv_q2_lmhead_finalize_topk,
//   gemv_q2_lmhead_screened_topk (full pipeline).
// Targets: sm_89 & sm_120a (no arch-specific intrinsics; half2 FMA path only).
//
// Why: Mistral 5 Nano lm_head is [262144, 3072]. Q6_32 stores it at 800 B / 1024 w = 630.2 MiB and even the
// 3-bit p0 bit-plane screen still reads 315 MiB per token. Q2_32 stores a screening copy at
// 9 B / 32 w = 0.28125 B/w = 217.0 MiB (codes 201.3 MB + FP8 group scales 25.2 MB + row scales 1.0 MB),
// so the screening pass reads ~226 MB (~0.13 ms on RTX 5090 @ 1,792 GB/s) and only the top-K candidate
// rows are rescored against the exact weights.

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Packer scale policy (see the recall Monte Carlo in the design report before choosing):
//   NoClipAmax:    symmetric levels, group scale = ceil_fp8(group_amax / 3). Never clips; worst-case
//                  per-weight error <= group_amax/3 — but one outlier weight poisons its 31 group
//                  peers. 9 B/32w.
//   MseSearch:     symmetric levels, per-group MSE search over 8 FP8 scale candidates around
//                  group_amax/3 (clipping priced into the MSE). 9 B/32w.
//   AsymZeroPoint: asymmetric levels {min + k*delta}, min = FP8 floor of group min, delta = FP8 ceil
//                  of (group_max - min)/3. Never clips either extreme; the only geometry that stayed
//                  at 0 top-128 misses under 20x outlier-dimension weights in the recall MC.
//                  10 B/32w. RECOMMENDED DEFAULT for real checkpoints until the real lm_head weight
//                  distribution is measured (gate: run the MC mirror on the actual tensor).
enum class Q2PackMode : int {
    NoClipAmax = 0,
    MseSearch = 1,
    AsymZeroPoint = 2,
};

// Q2_32 screening matrix: 2-bit codes with per-32 FP8-E4M3 group scales and a per-row FP32 scale.
// Two level geometries (selected at pack time by Q2PackMode):
//   Symmetric (NoClipAmax / MseSearch), 9 B / 32 w:
//     value ≈ (2*code - 3) * fp8_e4m3(group_scales[r, c/32]) * row_scales[r]
//     row_scales[r] = row_amax / (3*256); group scale ceil-rounded so 3*s >= group_amax (never clips).
//   Asymmetric zero-point (AsymZeroPoint), 10 B / 32 w — robust to outlier weights:
//     value ≈ (fp8_e4m3(group_mins[r, c/32]) + code * fp8_e4m3(group_scales[r, c/32])) * row_scales[r]
//     row_scales[r] = row_amax / (1.5*256); group_mins = FP8 floor of the group min (toward -inf),
//     group_scales = FP8 ceil of (group_max - group_min)/3, so level_0 <= group_min and
//     level_3 >= group_max (never clips) while interior levels adapt to the group's actual range.
//     A full-scale recall Monte Carlo ([262144, 3072], 48-500 trials/cell) shows the symmetric
//     geometry misses the true argmax at top-128 up to ~4% on clean Gaussian weights and 30-90%
//     under 20x outlier-dimension weights, while the asymmetric geometry stays at 0 misses —
//     see the design report before choosing a mode for a real checkpoint.
// codes layout (both geometries): [rows, cols/4] uint8, row-major. Byte j of 32-weight group g
// packs the codes of weights 4j..4j+3, code of weight 4j+i at bits [2i, 2i+1] (low bits = even weight).
struct Q2LmheadMatrix {
    uint8_t* codes{nullptr};        // [rows, cols / 4] packed 2-bit codes
    uint8_t* group_scales{nullptr}; // [rows, cols / 32] FP8-E4M3: symmetric group scale, or asym delta
    uint8_t* group_mins{nullptr};   // [rows, cols / 32] FP8-E4M3 asym zero-point (nullptr = symmetric)
    float* row_scales{nullptr};     // [rows] F32 (divisor depends on mode, see above)
    uint32_t rows{0};
    uint32_t cols{0};

    uint64_t code_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 2); }
    uint64_t group_scale_bytes() const { return static_cast<uint64_t>(rows) * (cols >> 5); }
    uint64_t group_min_bytes() const { return group_mins ? static_cast<uint64_t>(rows) * (cols >> 5) : 0ull; }
    uint64_t row_scale_bytes() const { return static_cast<uint64_t>(rows) * sizeof(float); }
    uint64_t total_bytes() const {
        return code_bytes() + group_scale_bytes() + group_min_bytes() + row_scale_bytes();
    }
};

// Opt-in runtime toggle for Mistral 5 Q2_32 screened lm_head (EXTENSA_M5_Q2_LMHEAD=0|1, default OFF).
// Override API (mode < 0 resets to env, 0 forces off, > 0 forces on) mirrors lmhead_screen_topk_set_override.
bool m5_q2_lmhead_enabled();
void m5_q2_lmhead_set_override(int mode);

// Total device bytes needed for a Q2LmheadMatrix of [rows, cols] (cols % 32 == 0).
uint64_t q2_lmhead_total_bytes(uint32_t rows, uint32_t cols, Q2PackMode mode = Q2PackMode::AsymZeroPoint);

// Quantize a [rows, cols] BF16 matrix on device into Q2_32. Requires cols % 32 == 0.
// dst.{codes,group_scales,row_scales} must be pre-allocated (see q2_lmhead_total_bytes);
// dst.group_mins must be pre-allocated too when mode == AsymZeroPoint (and left nullptr otherwise).
bool pack_bf16_to_q2_32(const void* src_bf16_dev,
                        Q2LmheadMatrix& dst,
                        Q2PackMode mode,
                        void* stream,
                        std::string& err);

// Scratch for the full screened-topk pipeline (screen + select + rescore + finalize):
//   [0]                x half2 copy      [batch, cols/2] uint32
//   [off_x]            screened scores   [batch, rows]   float32
//   [off_scores]       candidate ids     [batch, max_cand] int32
//   [off_ids]          candidate counts  [batch]         uint32
//   [off_counts]       exact logits      [batch, max_cand] float32
// All sub-buffers are 256-byte aligned. max_cand must be <= 1024 (finalize top-K sort width).
uint64_t q2_lmhead_pipeline_scratch_bytes(uint32_t cols, uint32_t rows, uint32_t batch, uint32_t max_cand);

// Stage 1+2: screening GEMV + candidate selection.
// Computes approximate logits y2[b, r] = Q2_32(W)[r] @ x[b] for all rows (reading the 9 B/32w screening
// copy once, shared across the whole batch), then selects per batch row the candidate set
//   { r : y2[b, r] >= theta }  with  top_k <= |set| <= max_cand
// (theta found by histogram refinement over the scores; deterministic count, nondeterministic order).
// x_dev: [batch, cols] FP32. out_ids_dev: [batch, max_cand] int32. out_counts_dev: [batch] uint32.
// Requires 1 <= batch <= 8, 1 <= top_k <= max_cand <= 1024, cols % 32 == 0.
bool gemv_q2_lmhead_screen_topk(const Q2LmheadMatrix& w,
                                const float* x_dev,
                                uint32_t batch,
                                uint32_t top_k,
                                uint32_t max_cand,
                                void* scratch_dev,
                                int32_t* out_ids_dev,
                                uint32_t* out_counts_dev,
                                void* stream,
                                std::string& err);

// Stage 3: exact rescore of the candidate rows against exact weights.
// out_logits_dev: [batch, max_cand] FP32 (slot c holds the exact logit of candidate ids[b, c]).
// All require cols % 32 == 0 and candidate ids in [0, total_rows).
bool gemv_q2_lmhead_rescore_bf16(const uint16_t* w_bf16_dev, // [total_rows, cols] BF16
                                 uint32_t total_rows,
                                 uint32_t cols,
                                 const int32_t* cand_ids_dev,
                                 const uint32_t* cand_counts_dev,
                                 const float* x_dev,
                                 uint32_t batch,
                                 uint32_t max_cand,
                                 float* out_logits_dev,
                                 void* stream,
                                 std::string& err);

// MXFP8 exact weights: FP8-E4M3 data [total_rows, cols] + UE8M0 scales [total_rows, cols/32].
bool gemv_q2_lmhead_rescore_mxfp8(const uint8_t* w_data_dev,
                                  const uint8_t* w_scales_dev,
                                  uint32_t total_rows,
                                  uint32_t cols,
                                  const int32_t* cand_ids_dev,
                                  const uint32_t* cand_counts_dev,
                                  const float* x_dev,
                                  uint32_t batch,
                                  uint32_t max_cand,
                                  float* out_logits_dev,
                                  void* stream,
                                  std::string& err);

// FP8-E4M3 rowwise exact weights: data [total_rows, cols] + per-row FP32 scales [total_rows].
bool gemv_q2_lmhead_rescore_fp8_row(const uint8_t* w_data_dev,
                                    const float* w_row_scales_dev,
                                    uint32_t total_rows,
                                    uint32_t cols,
                                    const int32_t* cand_ids_dev,
                                    const uint32_t* cand_counts_dev,
                                    const float* x_dev,
                                    uint32_t batch,
                                    uint32_t max_cand,
                                    float* out_logits_dev,
                                    void* stream,
                                    std::string& err);

// Q6_32 exact weights: routes each batch row through the existing bit-exact
// gemv_q6_gather_batch (gemv_q6.cu) — no Q6 layout is reimplemented here.
bool gemv_q2_lmhead_rescore_q6(const Q6Matrix& w,
                               const int32_t* cand_ids_dev,
                               const uint32_t* cand_counts_dev,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t max_cand,
                               float* out_logits_dev,
                               void* stream,
                               std::string& err);

// Stage 4: exact top-K over the rescored candidate logits (top_k = 1 -> exact argmax, top_k = 16 -> MTP
// draft shortlist). Ties break toward the lower row id (same uint64 order key as the Q6 lm_head kernels).
// out_ids_dev / out_vals_dev: [batch, top_k]. Requires top_k <= 64, max_cand <= 1024.
bool gemv_q2_lmhead_finalize_topk(const float* logits_dev,
                                  const int32_t* cand_ids_dev,
                                  const uint32_t* cand_counts_dev,
                                  uint32_t batch,
                                  uint32_t max_cand,
                                  uint32_t top_k,
                                  int32_t* out_ids_dev,
                                  float* out_vals_dev,
                                  void* stream,
                                  std::string& err);

// Exact-weight format for the full pipeline below.
enum class Q2ExactFormat : int {
    Bf16 = 0,   // exact_w = [total_rows, cols] BF16
    MxFp8 = 1, // exact_w = FP8-E4M3 data, exact_aux = UE8M0 scales [total_rows, cols/32]
    Fp8Row = 2, // exact_w = FP8-E4M3 data, exact_aux = per-row FP32 scales [total_rows]
    Q6_32 = 3,  // exact_w = Q6Matrix (passed via exact_q6), exact_aux ignored
};

// Full pipeline with explicit screening floor `screen_k` (top_k <= screen_k <= max_cand <= 1024):
//   1. screen  : Q2_32 copy -> approximate logits for all rows (≈253 MB asym / 226 MB sym for 262K x 3072)
//   2. select  : [screen_k, max_cand] candidate rows per batch element
//   3. rescore : exact logits for the candidates only (<= max_cand rows)
//   4. finalize: exact argmax (top_k = 1) or exact top-K (MTP draft shortlist)
// scratch_dev must be >= q2_lmhead_pipeline_scratch_bytes(cols, rows, batch, max_cand).
// For Q6_32, exact_q6 must be the Q6Matrix; exact_w/exact_aux are then ignored.
bool gemv_q2_lmhead_screened_topk(const Q2LmheadMatrix& q2,
                                  Q2ExactFormat format,
                                  const void* exact_w,
                                  const void* exact_aux,
                                  const Q6Matrix* exact_q6,
                                  uint32_t total_rows,
                                  uint32_t cols,
                                  const float* x_dev,
                                  uint32_t batch,
                                  uint32_t top_k,
                                  uint32_t screen_k,
                                  uint32_t max_cand,
                                  void* scratch_dev,
                                  int32_t* out_ids_dev,
                                  float* out_vals_dev,
                                  void* stream,
                                  std::string& err);

// Convenience overload: sets screen_k = max(top_k, max_cand / 2) so top_k = 1 still rescores a real shortlist.
bool gemv_q2_lmhead_screened_topk(const Q2LmheadMatrix& q2,
                                  Q2ExactFormat format,
                                  const void* exact_w,
                                  const void* exact_aux,
                                  const Q6Matrix* exact_q6,
                                  uint32_t total_rows,
                                  uint32_t cols,
                                  const float* x_dev,
                                  uint32_t batch,
                                  uint32_t top_k,
                                  uint32_t max_cand,
                                  void* scratch_dev,
                                  int32_t* out_ids_dev,
                                  float* out_vals_dev,
                                  void* stream,
                                  std::string& err);

}  // namespace extensa::ops
