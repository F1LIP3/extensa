#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Packed OCP MXFP4 non-gated 2-matrix expert slot layout (w1, w2; NO w3, NO weight_scale_2, NO SC6).
// All weights are row-major packed E2M1 (low nibble = even k, high nibble = odd k) with
// 1 UE8M0 scale byte per 32 weights along K (scale = 2^(e - 127), e <= 254; 0xFF = NaN):
//   w1_data:  U8 [expert_hidden_dim, latent_dim / 2]
//   w1_scale: U8 [expert_hidden_dim, latent_dim / 32]
//   w2_data:  U8 [latent_dim, expert_hidden_dim / 2]
//   w2_scale: U8 [latent_dim, expert_hidden_dim / 32]
// Nano  (L=768,  I=4096): 1,572,864 +  98,304 + 1,572,864 +  98,304 =  3,342,336 B ( 816 * 4 KiB).
// Flash (L=1536, I=7168): 5,505,024 + 344,064 + 5,505,024 + 344,064 = 11,698,176 B (2856 * 4 KiB).
struct MxFp4ExpertLayout {
    uint32_t latent_dim{0};
    uint32_t expert_hidden_dim{0};
    uint64_t w1_data_off{0};
    uint64_t w1_scale_off{0};
    uint64_t w2_data_off{0};
    uint64_t w2_scale_off{0};
    uint64_t slot_bytes{0};

    static constexpr MxFp4ExpertLayout packed(uint32_t latent_dim, uint32_t expert_hidden_dim) noexcept {
        MxFp4ExpertLayout l{};
        l.latent_dim = latent_dim;
        l.expert_hidden_dim = expert_hidden_dim;
        const uint64_t w1_d = static_cast<uint64_t>(expert_hidden_dim) * (latent_dim >> 1);
        const uint64_t w1_s = static_cast<uint64_t>(expert_hidden_dim) * (latent_dim >> 5);
        const uint64_t w2_d = static_cast<uint64_t>(latent_dim) * (expert_hidden_dim >> 1);
        const uint64_t w2_s = static_cast<uint64_t>(latent_dim) * (expert_hidden_dim >> 5);
        l.w1_data_off = 0ull;
        l.w1_scale_off = w1_d;
        l.w2_data_off = w1_d + w1_s;
        l.w2_scale_off = w1_d + w1_s + w2_d;
        l.slot_bytes = w1_d + w1_s + w2_d + w2_s;
        return l;
    }
};

static_assert(MxFp4ExpertLayout::packed(768u, 4096u).slot_bytes == 3342336ull,
              "Mistral 5 Nano MXFP4 expert slot must be exactly 3,342,336 B");
static_assert(MxFp4ExpertLayout::packed(1536u, 7168u).slot_bytes == 11698176ull,
              "Mistral 5 Flash MXFP4 expert slot must be exactly 11,698,176 B");

enum class MxFp4Path : int {
    Auto = 0,          // sm_120a+ with 128-aligned dims -> BlackwellW4A8; otherwise PortableW4A16
    PortableW4A16 = 1, // On-the-fly register E2M1 + UE8M0 dequant, FP32 acc (sm_61..sm_120a, 0 KLD drift)
    BlackwellW4A8 = 2, // Native sm_120a kind::mxf8f6f4 W4A8 (e2m1 x e4m3, real block-32 ue8m0 scales)
};

// Returns true if the current GPU supports native sm_120a kind::mxf8f6f4 W4A8 MMA
// and this binary was compiled with sm_120a device code.
bool mxfp4_w4a8_supported();

// Returns true when the V2 fused W4A8 grouped prefill MoE kernels (n16/n64/n128 with fused
// Clamped ReLU^2 + block-32 MXFP8 epilogue and zero inter_f32 intermediate) are enabled.
// Defaults to true on sm_120a; set EXTENSA_M5_PREFILL_MOE_V2=0 to roll back to V1.
bool mxfp4_prefill_moe_v2_enabled();

// Quantize [n_rows, cols] FP32 activations into block-32 OCP MXFP8 (E4M3 data + UE8M0 scales, e <= 254).
// Requires cols % 32 == 0.
bool mxfp4_quantize_act_f32_to_mxfp8(const float* src_f32_dev,
                                     uint8_t* dst_fp8_dev,
                                     uint8_t* dst_ue8m0_dev,
                                     uint32_t n_rows,
                                     uint32_t cols,
                                     void* stream,
                                     std::string& err);

// Scratch byte requirements for single-token decode and grouped batched execution.
// For Auto (default), sized to cover both PortableW4A16 and BlackwellW4A8 paths with 256-byte alignment.
// Passing MxFp4Path::BlackwellW4A8 when V2 is active returns the compact MXFP8-only size (eliminates inter_f32).
uint64_t mxfp4_decode_scratch_bytes(uint32_t topk, uint32_t latent_dim, uint32_t expert_hidden_dim);
uint64_t mxfp4_grouped_scratch_bytes(uint32_t batch,
                                     uint32_t total_pairs,
                                     uint32_t latent_dim,
                                     uint32_t expert_hidden_dim,
                                     MxFp4Path path = MxFp4Path::Auto);

// Compact intermediate-only scratch bytes for mxfp4_experts_batch_grouped_mxfp8 (when x is pre-quantized
// externally and passed directly as x_fp8_dev + x_ue8m0_dev).
uint64_t mxfp4_grouped_inter_scratch_bytes(uint32_t total_pairs, uint32_t expert_hidden_dim);

// Single-token (B=1) non-gated MXFP4 routed experts with Clamped ReLU^2:
//   inter[k, r] = ClampedReLU2(W1_k[r, :] @ x[:], clamp_scale)     k in [0..topk), r in [0..expert_hidden_dim)
//   out[r]      = sum_{k=0..topk-1} weights[k] * (W2_k[r, :] @ inter[k, :])   r in [0..latent_dim)
// (Adds into out_dev when zero_out == false.)
// Requires latent_dim % 32 == 0 and expert_hidden_dim % 32 == 0.
bool mxfp4_experts_topk_decode(const uint8_t* const* slot_ptrs_dev,
                               const float* weights_dev,
                               const float* x_dev,
                               void* scratch_dev,
                               float* out_dev,
                               uint32_t topk,
                               const MxFp4ExpertLayout& layout,
                               float clamp_scale,
                               void* stream,
                               std::string& err,
                               MxFp4Path path = MxFp4Path::Auto,
                               bool zero_out = true);

// Grouped batched MXFP4 routed experts for B >= 1 (prefill & multi-token decode):
//   For each unique expert u in [0..num_unique) with count unique_cnt[u] at offset unique_off[u]:
//     For i in [0..unique_cnt[u]), p = unique_off[u] + i, tok = pair_tok[p], w = pair_w[p]:
//       h[p, :] = ClampedReLU2(W1_u @ x[tok, :], clamp_scale)
//       out[tok, :] += w * (W2_u @ h[p, :])
// When x_mxfp8_ready == true (multi-wave bulk prefill, wave j > 0), reuses the MXFP8 x cached at the
// front of scratch_dev from wave 0 (invariant to per-wave total_pairs) and skips re-quantizing x_dev.
// Requires latent_dim % 32 == 0 and expert_hidden_dim % 32 == 0.
bool mxfp4_experts_batch_grouped(const uint8_t* const* unique_slots_dev,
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
                                 MxFp4Path path = MxFp4Path::Auto,
                                 bool zero_out = true,
                                 const uint32_t* num_unique_dev = nullptr,
                                 bool x_mxfp8_ready = false,
                                 uint64_t* det_acc_dev = nullptr);

// Add exact 64-bit fixed-point routed-MoE accumulator (scale 2^-26) into out_dev[0..n).
bool mxfp4_det_acc_finalize_f32(const uint64_t* det_acc_dev,
                                float* out_dev,
                                size_t n,
                                void* stream,
                                std::string& err);

// Pre-quantized MXFP8 entry point for grouped batched W4A8 MXFP4 routed experts:
// takes x_fp8_dev [batch, latent_dim] + x_ue8m0_dev [batch, latent_dim / 32] produced once per MoE layer
// by mxfp4_quantize_act_f32_to_mxfp8(), and uses inter_scratch_dev sized via mxfp4_grouped_inter_scratch_bytes().
// Requires mxfp4_w4a8_supported() and latent_dim / expert_hidden_dim multiples of 128.
bool mxfp4_experts_batch_grouped_mxfp8(const uint8_t* const* unique_slots_dev,
                                       const uint32_t* unique_off_dev,
                                       const uint32_t* unique_cnt_dev,
                                       uint32_t num_unique,
                                       const uint32_t* pair_tok_dev,
                                       const float* pair_w_dev,
                                       const uint8_t* x_fp8_dev,
                                       const uint8_t* x_ue8m0_dev,
                                       void* inter_scratch_dev,
                                       float* out_dev,
                                       uint32_t batch,
                                       uint32_t total_pairs,
                                       const MxFp4ExpertLayout& layout,
                                       float clamp_scale,
                                       void* stream,
                                       std::string& err,
                                       bool zero_out = true,
                                       const uint32_t* num_unique_dev = nullptr,
                                       uint64_t* det_acc_dev = nullptr);

}  // namespace extensa::ops
