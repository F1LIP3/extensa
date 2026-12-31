#pragma once

#include "extensa/ops/gemv_moe_mxfp4.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// Runtime decode/verify MoE kernel selector (controlled via EXTENSA_M5_DECODE_MOE_MODE):
//   - F16Tc:  Unified FP16-TC W4A16 (mma.sync.aligned.m16n8k16.f32.f16.f16.f32, 2xFP16 paired
//             hi + lo*1024 activations preserving ~21-bit precision, exact E2M1->FP16 unpack,
//             exact FP32 UE8M0 scale outside MMA, fused inter_f16 pair, zero-atomic router-order
//             partial reduce). Default on sm_80+.
//   - SimtV2: Pure FP32 SIMT W4A16 fallback (hoisted E2M1->FP32 unpack outside token loop, tiled SMEM
//             activations, 0% dead warp lanes on W1/W2, zero-atomic router-order partial reduce).
//             Default on < sm_80 (sm_61/sm_75).
//   - Legacy: Delegates to existing PortableW4A16 per-row kernels in gemv_moe_mxfp4.cu.
enum class MxFp4DecodeMoeMode : int {
    F16Tc = 0,
    SimtV2 = 1,
    Legacy = 2,
};

// Query active decode MoE mode (reads EXTENSA_M5_DECODE_MOE_MODE=f16tc|simt_v2|legacy; default=f16tc on sm_80+).
MxFp4DecodeMoeMode mxfp4_decode_moe_mode();
const char* mxfp4_decode_moe_mode_name(MxFp4DecodeMoeMode mode);

// Scratch bytes required for mxfp4_experts_decode_tc / mxfp4_experts_grouped_decode_tc across all modes
// (sized to accommodate F16Tc, SimtV2, and Legacy with 256-byte sub-buffer alignment).
uint64_t mxfp4_decode_tc_scratch_bytes(uint32_t batch,
                                       uint32_t total_pairs,
                                       uint32_t latent_dim,
                                       uint32_t expert_hidden_dim);

// Lazy warm-VRAM col-major W2 repack (ey_c2): exact in-place footprint (0 extra VRAM, 0.000 KLD):
//   w2_data  [H][D/2]  (packed E2M1, low nibble = row 2*t, high nibble = row 2*t+1)
//   w2_scale [H/32][D] (exact UE8M0 group scales per (group g = h/32, row r))
// scratch_dev must hold >= (w2_data_bytes + w2_scale_bytes) per slot turned concurrently (min 1 slot).
uint64_t mxfp4_turn_down_slot_scratch_bytes(const MxFp4ExpertLayout& layout);
bool mxfp4_turn_down_colmajor_inplace(uint8_t* const* slot_ptrs_dev,
                                      uint32_t num_slots,
                                      const MxFp4ExpertLayout& layout,
                                      void* scratch_dev,
                                      uint64_t scratch_bytes,
                                      void* stream,
                                      std::string& err);
bool mxfp4_unturn_down_rowmajor_inplace(uint8_t* const* slot_ptrs_dev,
                                        uint32_t num_slots,
                                        const MxFp4ExpertLayout& layout,
                                        void* scratch_dev,
                                        uint64_t scratch_bytes,
                                        void* stream,
                                        std::string& err);

// Single-token (B=1) unified FP16-TC W4A16 / Path B2 SIMT-v2 / Legacy MXFP4 routed experts:
//   inter[k, r] = ClampedReLU2(W1_k[r, :] @ x[:], clamp_scale)
//   out[r]      = sum_{k=0..topk-1} weights[k] * (W2_k[r, :] @ inter[k, :])
// Zero-atomic deterministic router-order summation; bit-identical to mxfp4_experts_grouped_decode_tc
// for B=1..32. Pass mode_override < 0 to use mxfp4_decode_moe_mode().
// Optional slot_colmajor_dev[k] != 0 (or all_slots_colmajor == true) dispatches turned warm VRAM slots
// to coalesced col-major ReLU^2 sparse-W2 (ey_c2, 0.000 KLD, 0-ULP bit-exact across B=1..32).
bool mxfp4_experts_decode_tc(const uint8_t* const* slot_ptrs_dev,
                             const float* weights_dev,
                             const float* x_dev,
                             void* scratch_dev,
                             float* out_dev,
                             uint32_t topk,
                             const MxFp4ExpertLayout& layout,
                             float clamp_scale,
                             void* stream,
                             std::string& err,
                             bool zero_out = true,
                             int mode_override = -1,
                             const uint8_t* slot_colmajor_dev = nullptr,
                             bool all_slots_colmajor = false);

// Grouped batched (B=1..32+) unified FP16-TC W4A16 / Path B2 SIMT-v2 / Legacy MXFP4 routed experts:
//   - Consumes unique-expert plan (unique_slots_dev, unique_off_dev, unique_cnt_dev, pair_tok_dev)
//     plus router-order inverse map pair_pos_dev[tok * topk + k] -> grouped pair index p,
//     and original-order topk_weights_dev[tok * topk + k].
//   - Supports B=1, B=2..8 (MTP/DFlash2), and B=9..32 (tiled TwoN=16 lookup windows).
//   - Zero atomicAdd in W2: writes partial_f32[p, :] and reduces in exact router order k=0..topk-1,
//     guaranteeing B=2..32 verify outputs are bit-identical to B=1 decode.
//   - Pass mode_override < 0 to use mxfp4_decode_moe_mode().
//   - Optional slot_colmajor_dev[u] != 0 (or all_slots_colmajor == true) dispatches turned warm VRAM slots
//     to coalesced col-major sparse-W2 (ey_c2) for B <= 2 and 0-ULP-matched dense col-major for B = 3..32
//     (turned slots NEVER dispatch to row-major TC).
bool mxfp4_experts_grouped_decode_tc(const uint8_t* const* unique_slots_dev,
                                     const uint32_t* unique_off_dev,
                                     const uint32_t* unique_cnt_dev,
                                     uint32_t max_unique,
                                     const uint32_t* pair_tok_dev,
                                     const uint32_t* pair_pos_dev,
                                     const float* topk_weights_dev,
                                     const float* x_dev,
                                     void* scratch_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     uint32_t topk,
                                     const MxFp4ExpertLayout& layout,
                                     float clamp_scale,
                                     void* stream,
                                     std::string& err,
                                     bool zero_out = true,
                                     const uint32_t* num_unique_dev = nullptr,
                                     int mode_override = -1,
                                     const uint8_t* slot_colmajor_dev = nullptr,
                                     bool all_slots_colmajor = false);

}  // namespace extensa::ops
