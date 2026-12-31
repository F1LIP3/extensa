#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::ops {

// NVFP4 (Four-over-Six, group=16) single-token & batched Blackwell TC GEMV:
//   y[b, rows] = (e2m1(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_nvfp4(const Nvfp4Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_nvfp4_batch(const Nvfp4Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

// Bit-exact FP32-accumulated NVFP4 GEMV across B=1 and B=2..32+ (0-ULP identical per token regardless of B).
// Uses L1-allocating L2::evict_first streaming weight loads and cooperative SMEM activation staging.
// When w.colmajor == true, dispatches coalesced col-major ReLU^2 sparse-W2 for B <= 4 and 0-ULP-matched
// dense col-major for B = 5..32. Requires cols % 16 == 0. Portable across sm_61..sm_120a.
bool gemv_nvfp4_batch_exact(const Nvfp4Matrix& w,
                            const float* x_dev,
                            float* y_dev,
                            uint32_t batch,
                            void* stream,
                            std::string& err);

// In-place coalesced col-major repack for unrotated NVFP4-4/6 dense/shared W2 (zero extra VRAM, 0.000 KLD):
// Repacks data [rows, cols/2] -> [cols, rows/2] and group_scales [rows, cols/16] -> [cols/16, rows].
// Requires rows % 2 == 0 and cols % 16 == 0. Idempotent.
bool nvfp4_repack_colmajor_inplace(Nvfp4Matrix& w, void* stream, std::string& err);
bool nvfp4_is_colmajor(const Nvfp4Matrix& w);

// Standalone warp-local RHT-128 activation rotation: y[b] = (1/sqrt(128)) * H_128 * diag(s) * x[b].
// Zero SMEM, zero barriers, PDL-launched; requires cols % 128 == 0.
bool rht128_rotate_f32(const float* x_dev,
                       float* y_dev,
                       uint32_t batch,
                       uint32_t cols,
                       void* stream,
                       std::string& err);

// Fused NVFP4 (4/6) Gate + Up + SwiGLU for 1 <= batch (DFlash2 MLP: eliminates 10 launches + 3.84 MB traffic/round):
//   out[b, r] = silu(W_gate[r] @ x[b]) * (W_up[r] @ x[b])
bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err);

bool moe_stream8_enabled();

// Fused top-K NVFP4 routed experts (ModelOpt raw safetensors packed slot layout):
//   inter_dev[k, r] = silu(gate_k[r] @ x) * (up_k[r] @ x)    for k=0..topk-1, r=0..inter_dim-1
//   out_dev[r]      = sum_{k=0..topk-1} weights_dev[k] * (down_k[r] @ inter_dev[k])
// slot_ptrs_dev points to an array of `topk` device pointers, each pointing to a packed
// Qwen4A3BShape::kExpertSlotBytes slot in VRAM (either cache hit or staging slab).
bool nvfp4_experts_topk(const uint8_t* const* slot_ptrs_dev,
                        const float* weights_dev,
                        const float* x_dev,
                        float* inter_dev,
                        float* out_dev,
                        uint32_t topk,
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
                        float gate_softcap = 0.0f,
                        float up_softcap = 0.0f);

// Fused Blackwell NVFP4 Shared Expert (Gate+Up+SwiGLU + shared_expert_gate + x->FP16 + Down,
// optionally fusing `* sigmoid(gate_scalar[b])` into the Down store epilogue when apply_sigmoid_gate == true).
// Handles 1 <= batch <= 16 in 2 kernel launches total (eliminates standalone f32->f16 conversion launch!).
// Requires gate_w.cols % 64 == 0, gate_w.rows % 64 == 0, down_w.rows == gate_w.cols, down_w.cols == gate_w.rows.
bool shared_expert_fused_nvfp4_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const Nvfp4Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool apply_sigmoid_gate = false,
                                     bool x_f16_ready = false);

// Returns true when Blackwell sm_100+/sm_120a native W4A4 FP4 Tensor Core prefill MoE is available & enabled
// (default enabled on sm_120+, toggleable via EXTENSA_PREFILL_FP4_TC=1/0).
bool prefill_fp4_tc_enabled();

// Grouped batched NVFP4 routed experts (prefill Direct-FP16 fallback & DFlash2 verification):
// Reads each unique hit expert's weights ONCE across routed tokens!
// When x_f16_dev != nullptr, uses zero-barrier direct-FP16 TC kernels (~275+ GB/s, 87% GDDR7 roof!).
// If x_f16_ready is true, skips converting x_dev -> x_f16_dev (reusing shared_expert_fused's x_f16!).
// With fixed_acc_dev ([batch * hidden * 2] floats, zeroed by the caller) the batched FP16 tensor-core kernels
// accumulate there exactly and in any CTA order, so repeat runs match bit for bit; moe_fixed_acc_add_f32 adds it
// to out_dev after the last wave. Other paths (batch < 64, sm_61, fallbacks) and nonfinite or >= 2^15
// contributions still use float atomics on out_dev, which keeps zero_out semantics unchanged.
bool nvfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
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
                                 float up_softcap = 0.0f,
                                 float* fixed_acc_dev = nullptr);

// out[i] += the exact fixed-point sum held in acc[2i], acc[2i + 1], for n (even) routed-MoE outputs.
bool moe_fixed_acc_add_f32(const float* acc_dev, float* out_dev, size_t n, void* stream, std::string& err);

}  // namespace extensa::ops
