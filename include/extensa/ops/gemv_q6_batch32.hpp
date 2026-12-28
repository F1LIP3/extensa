#pragma once

// Module: Single-pass B=2..32 Tensor-Core verify GEMM for Q6_32 and BF16 dense projections.
// Implementation: src/ops/gemv_q6_batch32.cu
// Targets: sm_80+ native MMA (mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32);
//   portable fallback to gemv_q6_batch_exact / gemv_bf16_batch_exact on < sm_80.
//
// Why: Multi-token lookup/speculative verification at B=9..32 previously ran as ceil(B/8)
// sequential 8-token tiles, reading all dense Q6/BF16 weights up to 4x per verify round.
// These kernels read every Q6Block1024 weight block and every BF16 weight element EXACTLY ONCE
// across all B <= 32 tokens, staging X in bank-conflict-free double-buffered SMEM (<= 8 KiB)
// and applying Q6's per-32 FP8-E4M3 group scale in exact FP32 outside MMA.

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Single-pass FP16 Tensor-Core batched Q6_32 GEMV for verify windows (2 <= batch <= 32,
// chunked cleanly in <= 32-token slices for batch > 32; batch == 1 routes to gemv_q6).
//   y[b * w.rows + r] = (q6(w)[r, :] * gs[r, c/32] * r_scales[r]) @ x[b, :]
//
// Properties:
//   - Reads every Q6Block1024Pod weight block ONCE across all B <= 32 tokens (4x less DRAM traffic at B=32).
//   - Unpacks Q6 integers [-32..+31] exactly into FP16 registers (10-bit mantissa -> 0 weight error).
//   - Applies per-32 group scale `gs` in exact FP32 outside MMA (zero FP16 scale underflow/overflow).
//   - Handles w.bf16_ref transparently via gemv_bf16_verify_tc_b32, w.is_nvfp4() / bitplane / <sm_80
//     cleanly via gemv_q6_batch_exact.
// Requires w.cols % 1024 == 0 (when using Q6 blocks).
bool gemv_q6_verify_tc_b32(const Q6Matrix& w,
                           const float* x_dev,
                           float* y_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err);

// Single-pass BF16 Tensor-Core batched BF16 GEMV for verify windows (2 <= batch <= 32,
// chunked cleanly in <= 32-token slices for batch > 32; batch == 1 routes to gemv_bf16).
//   y[b * rows + r] = W_bf16[r, :] @ x[b, :]
//
// Properties:
//   - Reads every BF16 weight element ONCE across all B <= 32 tokens (4x less DRAM traffic at B=32).
//   - Uses native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 on sm_80+ (zero weight conversion).
//   - Portable fallback to gemv_bf16_batch_exact on < sm_80 or when cols % 16 != 0.
// Requires cols % 8 == 0.
bool gemv_bf16_verify_tc_b32(const uint16_t* w_bf16_dev,
                             const float* x_dev,
                             float* y_dev,
                             uint32_t batch,
                             uint32_t rows,
                             uint32_t cols,
                             void* stream,
                             std::string& err);

}  // namespace extensa::ops
