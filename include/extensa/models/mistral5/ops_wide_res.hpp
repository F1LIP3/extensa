#pragma once

#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {

inline constexpr uint32_t kDefaultWideResStreams = 3u;
inline constexpr float kDefaultWideResMaxForget = 0.1f;
inline constexpr float kDefaultWideResEps = 1e-5f;

// Optional dynamic per-32 MXFP8 activation quantization output target.
// If fp8_out == nullptr, quantization is skipped.
// When swizzle_scales is true, UE8M0 scales are written in NVIDIA F8_128x4 swizzled layout
// (padded to 128-row tiles and 4-group = 128-element K tiles); otherwise row-major [batch, dim/32].
struct WideResFp8QuantOut {
    uint8_t* fp8_out = nullptr;      // [batch, dim] FP8 E4M3
    uint8_t* scales_out = nullptr;   // [batch, dim/32] linear or F8_128x4 swizzled UE8M0
    bool swizzle_scales = false;
    uint32_t row_offset = 0;         // optional starting row index for F8_128x4 swizzle
};

// Required UE8M0 scale buffer size in bytes for NVIDIA F8_128x4 swizzled layout.
inline constexpr uint64_t mxfp8_swizzled_scale_bytes(uint64_t num_rows, uint32_t dim) {
    const uint64_t rows_pad = (num_rows + 127ull) & ~127ull;
    const uint64_t kg_pad = ((static_cast<uint64_t>(dim) / 32ull) + 3ull) & ~3ull;
    return rows_pad * kg_pad;
}

// Initialize 3-stream wide residual state H [batch, num_streams, dim] (BF16) by replicating
// BF16 token embeddings emb [batch, dim]: H[b, s, d] = emb[b, d] for s in 0..num_streams-1.
bool wide_res_init(const uint16_t* emb_bf16_dev,
                   uint16_t* H_bf16_dev,
                   uint32_t dim,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   uint32_t num_streams = kDefaultWideResStreams);

// Wide-residual Read + RMSNorm (RAW streams FIRST, THEN RMSNorm — NOT Qwen4's norm-first HC!):
//   x_read[b, d] = sum_{s=0..R-1} sigmoid(read_logits[s]) * fp32(H[b, s, d])
//   y[b, d]      = x_read[b, d] * rsqrt(mean(x_read[b]^2) + eps) * gamma[d]
// Any subset of (out_bf16_dev, out_f32_dev, fp8_out) may be non-null.
bool wide_res_read_rmsnorm(const uint16_t* H_bf16_dev,
                           const float* read_logits_dev,
                           const float* gamma_f32_dev,
                           uint16_t* out_bf16_dev,
                           float* out_f32_dev,
                           uint32_t dim,
                           uint32_t batch,
                           float eps,
                           void* stream,
                           std::string& err,
                           uint32_t num_streams = kDefaultWideResStreams,
                           WideResFp8QuantOut fp8_out = {},
                           int8_t* out_q8_dev = nullptr,
                           float* out_q8_sc_dev = nullptr,
                           int32_t* out_q8_sum_dev = nullptr);

// Overload accepting BF16 RMSNorm weight gamma [dim].
bool wide_res_read_rmsnorm_bf16_gamma(const uint16_t* H_bf16_dev,
                                      const float* read_logits_dev,
                                      const uint16_t* gamma_bf16_dev,
                                      uint16_t* out_bf16_dev,
                                      float* out_f32_dev,
                                      uint32_t dim,
                                      uint32_t batch,
                                      float eps,
                                      void* stream,
                                      std::string& err,
                                      uint32_t num_streams = kDefaultWideResStreams,
                                      WideResFp8QuantOut fp8_out = {},
                                      int8_t* out_q8_dev = nullptr,
                                      float* out_q8_sc_dev = nullptr,
                                      int32_t* out_q8_sum_dev = nullptr);

// Wide-residual Write in strict FP32 before rounding once to BF16:
//   rho_s = 1.0f - max_forget * sigmoid(-retention_logits[s])
//   w_s   = 2.0f * sigmoid(write_logits[s])
//   delta = delta_a + (delta_b ? delta_b : 0)
//   H'[b, s, d] = bf16(rho_s * fp32(H[b, s, d]) + w_s * delta[b, d])
// Optional H_f32_out_dev writes pre-BF16-round FP32 H' when non-null.
bool wide_res_write(uint16_t* H_bf16_dev,
                    const void* delta_a_dev,
                    const void* delta_b_dev,
                    bool delta_is_bf16,
                    const float* write_logits_dev,
                    const float* retention_logits_dev,
                    uint32_t dim,
                    uint32_t batch,
                    float max_forget,
                    void* stream,
                    std::string& err,
                    uint32_t num_streams = kDefaultWideResStreams,
                    float* H_f32_out_dev = nullptr);

// Fused Write + Dual-Read + Dual-RMSNorm (+ optional per-32 MXFP8 quant) in ONE pass over H:
//   1. If delta_a != nullptr: updates H in-place in strict FP32 and rounds to BF16:
//        H'[b, s, d] = bf16(rho_s * fp32(H[b, s, d]) + w_s * (delta_a + delta_b))
//      (If delta_a == nullptr, reads existing H unmodified — e.g. block 0 entry.)
//   2. Computes Read 1 (next mixer: attention_connection.reader + attention_norm) from post-BF16 H'.
//   3. If read2_logits != nullptr: computes Read 2 (shortcut_moe_reader + shortcut_moe_pre_norm)
//      from the SAME post-BF16 H' in the same pass.
// Bit-identical to unfused wide_res_write + wide_res_read_rmsnorm(1) + wide_res_read_rmsnorm(2).
struct WideWriteDualReadParams {
    uint16_t* H_bf16 = nullptr;                  // [batch, num_streams, dim] in/out BF16

    // Optional write inputs (write skipped when delta_a == nullptr):
    const void* delta_a = nullptr;               // [batch, dim] BF16 or FP32
    const void* delta_b = nullptr;               // optional second delta [batch, dim]
    bool delta_is_bf16 = true;
    const float* write_logits = nullptr;         // [num_streams] FP32
    const float* retention_logits = nullptr;     // [num_streams] FP32
    float max_forget = kDefaultWideResMaxForget;

    // Read 1 (required: next mixer reader + RMSNorm):
    const float* read1_logits = nullptr;         // [num_streams] FP32
    const void* gamma1 = nullptr;                // [dim] FP32 (or BF16 if gamma_is_bf16)
    float eps1 = kDefaultWideResEps;
    uint16_t* out1_bf16 = nullptr;               // optional [batch, dim] BF16
    float* out1_f32 = nullptr;                   // optional [batch, dim] FP32
    WideResFp8QuantOut out1_fp8 = {};            // optional per-32 MXFP8 quant
    int8_t* out1_q8 = nullptr;                   // optional [batch, dim] per-32 symmetric INT8 (Q8_1)
    float* out1_q8_sc = nullptr;                 // optional [batch, dim/32] FP32 Q8_1 scale (required if out1_q8 != nullptr)
    int32_t* out1_q8_sum = nullptr;              // optional [batch, dim/32] exact 32*sum(q) for zero-overhead Q6 bias fold
    float* out1_rht128_f32 = nullptr;            // optional [batch, dim] RHT-128 rotated FP32 Read 1 (requires dim % 128 == 0)

    // Read 2 (optional: shortcut_moe_reader + shortcut_moe_pre_norm; skipped if read2_logits == nullptr):
    const float* read2_logits = nullptr;         // [num_streams] FP32
    const void* gamma2 = nullptr;                // [dim] FP32 (or BF16 if gamma_is_bf16)
    float eps2 = kDefaultWideResEps;
    uint16_t* out2_bf16 = nullptr;               // optional [batch, dim] BF16
    float* out2_f32 = nullptr;                   // optional [batch, dim] FP32
    WideResFp8QuantOut out2_fp8 = {};            // optional per-32 MXFP8 quant
    int8_t* out2_q8 = nullptr;                   // optional [batch, dim] per-32 symmetric INT8 (Q8_1)
    float* out2_q8_sc = nullptr;                 // optional [batch, dim/32] FP32 Q8_1 scale (required if out2_q8 != nullptr)
    int32_t* out2_q8_sum = nullptr;              // optional [batch, dim/32] exact 32*sum(q) for zero-overhead Q6 bias fold
    float* out2_rht128_f32 = nullptr;            // optional [batch, dim] RHT-128 rotated FP32 Read 2 (requires dim % 128 == 0)

    bool gamma_is_bf16 = false;
    uint32_t dim = 3072u;
    uint32_t batch = 1u;
    uint32_t num_streams = kDefaultWideResStreams;
};

bool wide_write_dual_read_rmsnorm(const WideWriteDualReadParams& p,
                                  void* stream,
                                  std::string& err);

}  // namespace extensa::models::mistral5::kernels
