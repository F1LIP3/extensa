#pragma once

#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Runtime toggle for Mistral 5 Blackwell sm_120a full-rate mxf4nvf4 (4,096 FLOP/clk/SM) prefill GEMMs.
// Controlled by EXTENSA_M5_PREFILL_FP4=auto|0|1 (plus diagnostic values: moe|dense).
// Strictly prefill-only (bulk prefill pass); never enabled on B=1..32 decode/verify.
enum class M5PrefillFp4Mode : uint8_t {
    Auto = 0,
    Off = 1,
    All = 2,
    MoeOnly = 3,
    DenseOnly = 4,
};

// Parse EXTENSA_M5_PREFILL_FP4 dynamically (supports runtime toggling in paired A/B tests).
M5PrefillFp4Mode m5_prefill_fp4_mode();

// Returns true iff the active GPU is sm_120+ and this binary contains sm_120a mxf4nvf4 device code
// for scale_vec::2X MXFP4 grouped MoE prefill kernels.
bool mxfp4_prefill_w4a4_supported();

// Returns true iff the active GPU is sm_120+ and this binary contains sm_120a mxf4nvf4 device code
// for scale_vec::4X NVFP4 dense prefill kernels.
bool nvfp4_prefill_w4a4_supported();

// Effective enable flags combining EXTENSA_M5_PREFILL_FP4 with hardware/binary capability.
bool m5_prefill_fp4_moe_enabled();
bool m5_prefill_fp4_dense_enabled();

// Total scratch bytes required by mxfp4_experts_batch_grouped_w4a4 (256-byte aligned sub-buffers:
// x_fp4 + x_sc + inter_fp4 + inter_sc + exact GPU tile table + tile counter).
uint64_t mxfp4_prefill_w4a4_scratch_bytes(uint32_t batch,
                                          uint32_t total_pairs,
                                          uint32_t num_unique,
                                          uint32_t latent_dim,
                                          uint32_t expert_hidden_dim);

// Quantize [n_rows, cols] FP32 activations into block-32 OCP MXFP4 (E2M1 + UE8M0, e <= 253)
// using 2-candidate exact L2 MSE UE8M0 scale selection (e_ceil vs e_ceil - 1).
// Requires cols % 32 == 0.
bool mxfp4_quantize_act_f32_to_mxfp4(const float* src_f32_dev,
                                     uint8_t* dst_fp4_dev,
                                     uint8_t* dst_ue8m0_dev,
                                     uint32_t n_rows,
                                     uint32_t cols,
                                     void* stream,
                                     std::string& err);

// Full-rate sm_120a scale_vec::2X MXFP4 W4A4 grouped MoE prefill (W1 + fused Clamped ReLU^2 +
// block-32 MXFP4 quantize epilogue, followed by W2 grouped GEMM + weighted accumulate).
// Multi-wave semantics match mxfp4_experts_batch_grouped:
//   - zero_out == true zeroes out_dev (or det_acc_dev when det_acc_dev != nullptr) before accumulation.
//   - x_mxfp4_ready == true reuses x_fp4/x_sc cached at the front of scratch_dev from wave 0.
//   - det_acc_dev != nullptr accumulates into 64-bit signed fixed-point (scale 2^26) matching
//     mxfp4_det_acc_finalize_f32().
// Requires mxfp4_prefill_w4a4_supported() and latent_dim / expert_hidden_dim multiples of 128.
bool mxfp4_experts_batch_grouped_w4a4(const uint8_t* const* unique_slots_dev,
                                      const uint32_t* unique_off_dev,
                                      const uint32_t* unique_cnt_dev,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok_dev,
                                      const float* pair_w_dev,
                                      const float* x_dev,
                                      void* scratch_dev,
                                      float* out_dev,
                                      uint32_t batch,
                                      uint32_t total_pairs,
                                      const MxFp4ExpertLayout& layout,
                                      float clamp_scale,
                                      void* stream,
                                      std::string& err,
                                      bool zero_out = true,
                                      const uint32_t* num_unique_dev = nullptr,
                                      bool x_mxfp4_ready = false,
                                      uint64_t* det_acc_dev = nullptr);

// Scratch bytes needed to hold quantized NVFP4 activations (x_data + x_gscales, 256-byte aligned)
// for a [batch, cols] dense prefill projection.
uint64_t nvfp4_prefill_act_scratch_bytes(uint32_t batch, uint32_t cols);

// Quantize [batch, cols] FP32 activations into NVFP4 (E2M1 + group-16 UE4M3 + per-row F32 scale)
// using Four-over-Six 2-candidate exact L2 MSE scale selection.
// When apply_rht128 == true, fuses deterministic RHT-128 input rotation in-register (single read
// of x_f32_dev for cols <= 4096).
// Requires cols % 128 == 0 (when apply_rht128) or cols % 16 == 0.
bool nvfp4_quantize_act_f32_prefill(const float* x_f32_dev,
                                    uint8_t* dst_data_dev,
                                    uint8_t* dst_gscales_dev,
                                    float* dst_rscales_dev,
                                    uint32_t batch,
                                    uint32_t cols,
                                    bool apply_rht128,
                                    void* stream,
                                    std::string& err);

// Full-rate sm_120a scale_vec::4X NVFP4 dense prefill GEMM (+ TMA UTMALDG.2D with automatic
// cp.async.cg 16B fallback) using pre-quantized NVFP4 activations:
//   Y[tok, row] = w.row_scales[row] * x_rscales[tok] * (W_q[row, :] . X_q[tok, :])
// Requires nvfp4_prefill_w4a4_supported(), !w.colmajor, w.cols % 128 == 0, w.rows % 16 == 0.
bool nvfp4_prefill_dense_gemm_prequant(const Nvfp4Matrix& w,
                                       const uint8_t* x_data_dev,
                                       const uint8_t* x_gscales_dev,
                                       const float* x_rscales_dev,
                                       float* y_f32_dev,
                                       uint32_t batch,
                                       void* stream,
                                       std::string& err,
                                       bool force_cpasync = false);

// Convenience wrapper: quantizes x_f32_dev (with optional fused RHT-128) into act_scratch_dev
// (sized via nvfp4_prefill_act_scratch_bytes) + x_rscales_scratch_dev ([batch] floats) and runs
// nvfp4_prefill_dense_gemm_prequant.
bool nvfp4_prefill_dense_gemm(const Nvfp4Matrix& w,
                              const float* x_f32_dev,
                              bool apply_rht128,
                              uint8_t* act_scratch_dev,
                              float* x_rscales_scratch_dev,
                              float* y_f32_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              bool force_cpasync = false);

}  // namespace extensa::ops
