#pragma once

// Module: Single-weight-read wide-window (batch 9..32) NVFP4 routed MoE & device route planner.
// Implementation: src/ops/gemv_moe_nvfp4_wide.cu
// Siblings: gemv_moe_nvfp4_decode.cu (batch 1..8 stream8, untouched), gemv_moe_nvfp4_prefill.cu.
// Targets: sm_80+ native FP16-TC MMA (Blackwell sm_120a native E2M1 unpack + PDL v2),
//   portable fallback to nvfp4_experts_batch_grouped on < sm_80 and unaligned shapes.

#include "extensa/ops/gemv_fp8_bf16.hpp"
#include "extensa/ops/gemv_q6.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Single-pass B=2..32 Q6_32 verify GEMV consuming pre-converted FP16 activations `x_f16_dev`
// directly from L2 (halves activation traffic and eliminates per-CTA FP32->FP16 conversion).
// Falls back to gemv_q6_verify_tc_b32 when x_f16_dev == nullptr or on non-Q6 / < sm_80.
bool gemv_q6_verify_tc_b32_f16in(const Q6Matrix& w,
                                 const float* x_dev,
                                 const uint16_t* x_f16_dev,
                                 float* y_dev,
                                 uint32_t batch,
                                 void* stream,
                                 std::string& err);

// Fused 2-matrix Q6_32 wide verify GEMV sharing one input vector (e.g. GDN in_qkv + in_z).
// Single kernel launch, zero Split-K / cudaMemsetAsync, reads each weight once across B<=32.
bool gemv_q6_pair_wide(const Q6Matrix& w0,
                       const Q6Matrix& w1,
                       const float* x_dev,
                       const uint16_t* x_f16_dev,
                       float* y0_dev,
                       float* y1_dev,
                       uint32_t batch,
                       void* stream,
                       std::string& err);

// Fused 4-matrix Q6_32 wide verify GEMV sharing one input vector (QSA q + k + v + idx_qk).
// Single kernel launch, zero Split-K / cudaMemsetAsync on narrow k/v/idx_qk projections.
bool gemv_q6_qsa4_wide(const Q6Matrix& w0,
                       const Q6Matrix& w1,
                       const Q6Matrix& w2,
                       const Q6Matrix& w3,
                       const float* x_dev,
                       const uint16_t* x_f16_dev,
                       float* y0_dev,
                       float* y1_dev,
                       float* y2_dev,
                       float* y3_dev,
                       uint32_t batch,
                       void* stream,
                       std::string& err);

// Single-pass B=2..32 persistent Q6_32 lm_head + exact greedy argmax (both standard Q6Block1024Pod
// and repacked bitplane Q6ScreenBlock1024Pod + Q6Lo2Block1024Pod). Reads the entire vocab matrix
// ONCE across all batch <= 32 tokens (vs 4x passes in batch-8 screened argmax).
// Requires scratch_dev >= 680 * batch * sizeof(uint64_t) (~174 KiB at batch=32).
bool gemv_q6_lmhead_argmax_b32(const Q6Matrix& w,
                               const float* x_dev,
                               const uint16_t* x_f16_dev,
                               uint32_t batch,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               void* stream,
                               std::string& err);

// Zero-memset Split-K Q6 hc.down (rows=256, cols=8192, 8 blocks) writing 8 unscaled partial planes
// into `partials_dev` (size 8 * batch * 256 floats), consumed directly by hc_up_silu_mix_wide(..., split_k=8).
bool hc_down_splitk_wide(const Q6Matrix& down,
                         const float* xn_dev,
                         float* partials_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err);

// Fused zero-memset single-launch BF16 pair GEMV for wide verify (1 <= batch <= 32, e.g. GDN in_a + in_b).
// Launches 2*rows CTAs (1 CTA/row, 256 threads cooperating on K), zero cudaMemsetAsync / atomicAdd, PDL-safe.
bool gemv_bf16_pair_wide(const uint16_t* w_a_bf16_dev,
                         const uint16_t* w_b_bf16_dev,
                         const float* x_dev,
                         float* y_a_dev,
                         float* y_b_dev,
                         uint32_t batch,
                         uint32_t rows,
                         uint32_t cols,
                         void* stream,
                         std::string& err);

// Single-weight-read fused wide HC-up + SiLU(lo/4) + sigmoid(gate)*xn + 4-stream mean (+ optional FP16 mirror)
// for batch <= 32 (Qwen4 HC shape: rows=8192 [4x2048], cols=256).
// Supports both Q6_256 (reclaim default) and FP8 hc.up weights in ONE launch (eliminates 32x serial
// gemv_fp8 launches on Q6_256 hc.up). When split_k == 8 and down_row_scales != nullptr, reduces the 8
// Split-K partial planes produced by hc_down_splitk_wide inline with zero cudaMemsetAsync / atomicAdd.
bool hc_up_silu_mix_wide(const Fp8Matrix& up,
                         const float* lo_raw_dev,
                         const float* xn_dev,
                         float* mixed_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err,
                         uint16_t* mixed_f16_out = nullptr,
                         uint32_t split_k = 1u,
                         const float* down_row_scales = nullptr);

// Device-side top-8 router + unique-expert hit planner for wide verify windows (1 <= batch <= 32).
// Bit-exact with moe_router_top8_and_plan_batch (top-8-before-softmax, lower-id tie-breaking).
// 100% CUDA-graph capturable (zero host syncs, max 32*8 = 256 pairs).
bool moe_router_top8_and_plan_wide(const float* logits_dev,
                                   int32_t* ids_dev,
                                   float* weights_dev,
                                   const int32_t* layer_expert_to_slot_dev,
                                   const uint8_t* cache_base,
                                   uint64_t slot_bytes,
                                   uint32_t batch,
                                   const uint8_t** out_unique_slots_dev,
                                   uint32_t* out_unique_off_dev,
                                   uint32_t* out_unique_cnt_dev,
                                   uint32_t* out_pair_tok_dev,
                                   float* out_pair_w_dev,
                                   uint32_t* out_num_unique_hits_dev,
                                   void* stream,
                                   std::string& err);

// Single-weight-read wide-window (batch 9..32, also valid for 1..32) grouped NVFP4 routed MoE:
// Reads each unique expert's gate, up, and down weights ONCE across all active tokens (up to 32)
// hitting that expert, eliminating 2x-4x weight re-reads on hot experts during V=16/32 verify.
// Supports both standard FP8 scales and packed SC6 6-bit scales, optional softcaps, and
// device-side num_unique_dev (CUDA-graph capturable).
// Delegates cleanly to nvfp4_experts_batch_grouped on < sm_80 or unaligned dimensions.
bool nvfp4_experts_batch_grouped_wide(const uint8_t* const* unique_slots_dev,
                                      const uint32_t* unique_off_dev,
                                      const uint32_t* unique_cnt_dev,
                                      uint32_t num_unique,
                                      const uint32_t* pair_tok_dev,
                                      const float* pair_w_dev,
                                      const float* x_dev,
                                      float* inter_dev,
                                      float* out_dev,
                                      uint32_t batch,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint64_t gate_data_off,
                                      uint64_t gate_scale_off,
                                      uint64_t up_data_off,
                                      uint64_t up_scale_off,
                                      uint64_t down_data_off,
                                      uint64_t down_scale_off,
                                      uint64_t meta_off,
                                      void* stream,
                                      std::string& err,
                                      bool zero_out = true,
                                      uint16_t* x_f16_dev = nullptr,
                                      bool x_f16_ready = false,
                                      const uint32_t* num_unique_dev = nullptr,
                                      float gate_softcap = 0.0f,
                                      float up_softcap = 0.0f);

}  // namespace extensa::ops
