#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {

// Runtime-parameterized Gated DeltaProduct (GDP) dimensions.
// Nano default: H_qk=24, H_v=24, d_k=128, d_v=64, n_h=3, conv_k=4, decay unclamped.
// Flash config: H_qk=40, H_v=40, d_k=128, d_v=64, n_h=3, conv_k=4, decay_lower_bound=-20.0.
// State layout: S[h_v, d_v, d_k] (64x128 FP32, NEVER padded to 128!).
// Weight/input layout for K, V, beta, and K/V conv weights: update-major [n_h, H, d].
struct GdpParams {
    uint32_t h_qk = 24u;
    uint32_t h_v = 24u;
    uint32_t d_k = 128u;
    uint32_t d_v = 64u;
    uint32_t n_h = 3u;
    uint32_t conv_k = 4u;
    float l2_eps = 1e-6f;
    float norm_eps = 1e-5f;
    bool has_decay_lower_bound = false;
    float decay_lower_bound = -20.0f;

    constexpr uint32_t q_dim() const noexcept { return h_qk * d_k; }
    constexpr uint32_t k_dim() const noexcept { return n_h * h_qk * d_k; }
    constexpr uint32_t v_dim() const noexcept { return n_h * h_v * d_v; }
    constexpr uint32_t z_dim() const noexcept { return h_v * d_v; }
    constexpr uint32_t qkv_channels() const noexcept { return q_dim() + k_dim() + v_dim(); }
    constexpr uint64_t state_floats() const noexcept {
        return static_cast<uint64_t>(h_v) * static_cast<uint64_t>(d_v) * static_cast<uint64_t>(d_k);
    }
    constexpr uint64_t conv_state_floats() const noexcept {
        return static_cast<uint64_t>(qkv_channels()) * static_cast<uint64_t>(conv_k - 1u);
    }

    static constexpr GdpParams nano() noexcept { return GdpParams{}; }

    static constexpr GdpParams flash() noexcept {
        GdpParams p{};
        p.h_qk = 40u;
        p.h_v = 40u;
        p.has_decay_lower_bound = true;
        p.decay_lower_bound = -20.0f;
        return p;
    }
};

// Host helper to permute load-time checkpoint weights from head-major [H, n_h, elem_dim]
// to update-major [n_h, H, elem_dim] (used for wk, wv, w_beta, k_conv1d, v_conv1d).
template <typename T>
inline void gdp_permute_head_to_update_major_host(const T* src_head_major,
                                                  T* dst_update_major,
                                                  uint32_t num_heads,
                                                  uint32_t n_h,
                                                  size_t row_elems) {
    for (uint32_t h = 0u; h < num_heads; ++h) {
        for (uint32_t j = 0u; j < n_h; ++j) {
            const T* s = src_head_major + (static_cast<size_t>(h) * n_h + j) * row_elems;
            T* d = dst_update_major + (static_cast<size_t>(j) * num_heads + h) * row_elems;
            for (size_t i = 0u; i < row_elems; ++i) {
                d[i] = s[i];
            }
        }
    }
}

// Single-kernel fused Rank-3 WY GDP decode / multi-token verify window (FP32 I/O).
// Fuses:
//   1. Width-4 bias-free causal conv1d + SiLU on q, k, v (updating raw pre-conv [channels, 3] state)
//   2. FP32 L2-norm (eps=1e-6) with 1/sqrt(d_k) query scaling
//   3. Strict FP32 gates: g = -exp(A_log) * softplus(a + dt_bias) (optional lower_bound),
//      alpha = exp(g), beta = sigmoid(b) (NOT 2*sigmoid!)
//   4. Single-pass Rank-3 WY recurrence (4x4 Gram matrix on [k0, k1, k2, q]; reads S once, writes S once)
//   5. Mamba-2 Gated Group RMSNorm (norm_before_gate=False, group_size=64, eps=1e-5) with strided z
//   6. PDL state/weight prefetch before pdl_wait() on sm_90+ / sm_120a.
//
// Pointer contracts:
//   - state_dev:       [h_v, 64, 128] FP32 (updated in place iff write_state == true)
//   - conv_state_dev:  [qkv_channels, 3] FP32 raw pre-conv history (updated iff write_state == true)
//   - conv_w_dev:      [qkv_channels, 4] FP32 update-major [q_w, k_w(3,H,128), v_w(3,H,64)]
//   - qkv_in_dev:      [batch_tokens, qkv_row_stride] FP32 (raw pre-conv q, k(3,H,128), v(3,H,64))
//   - a_in_dev:        [batch_tokens, a_row_stride] FP32 decay pre-activations
//   - b_in_dev:        [batch_tokens, b_row_stride] FP32 beta pre-activations (update-major [3, H])
//   - A_log_dev:       [h_v] FP32
//   - dt_bias_dev:     [h_v] FP32
//   - z_in_dev:        [batch_tokens, z_row_stride] FP32 (arbitrary stride; if nullptr, emits raw o)
//   - o_norm_w_dev:    [h_v * 64] FP32 (required when z_in_dev != nullptr)
//   - out_dev:         [batch_tokens, out_row_stride] FP32 (may be nullptr for state-only advance)
bool gdp_decode_fused(float* state_dev,
                      float* conv_state_dev,
                      const float* conv_w_dev,
                      const float* qkv_in_dev,
                      const float* a_in_dev,
                      const float* b_in_dev,
                      const float* A_log_dev,
                      const float* dt_bias_dev,
                      const float* z_in_dev,
                      const float* o_norm_w_dev,
                      float* out_dev,
                      const GdpParams& params,
                      uint32_t batch_tokens,
                      uint32_t qkv_row_stride,
                      uint32_t a_row_stride,
                      uint32_t b_row_stride,
                      uint32_t z_row_stride,
                      uint32_t out_row_stride,
                      bool write_state,
                      void* stream,
                      std::string& err);

// BF16 I/O variant of single-kernel fused Rank-3 WY GDP decode / verify window.
// qkv_in_bf16_dev, a_in_bf16_dev, b_in_bf16_dev, z_in_bf16_dev, out_bf16_dev are BF16 (uint16_t);
// state, conv_state, conv_w, A_log, dt_bias, o_norm_w, and all internal arithmetic remain strictly FP32.
bool gdp_decode_fused_bf16(float* state_dev,
                           float* conv_state_dev,
                           const float* conv_w_dev,
                           const uint16_t* qkv_in_bf16_dev,
                           const uint16_t* a_in_bf16_dev,
                           const uint16_t* b_in_bf16_dev,
                           const float* A_log_dev,
                           const float* dt_bias_dev,
                           const uint16_t* z_in_bf16_dev,
                           const float* o_norm_w_dev,
                           uint16_t* out_bf16_dev,
                           const GdpParams& params,
                           uint32_t batch_tokens,
                           uint32_t qkv_row_stride,
                           uint32_t a_row_stride,
                           uint32_t b_row_stride,
                           uint32_t z_row_stride,
                           uint32_t out_row_stride,
                           bool write_state,
                           void* stream,
                           std::string& err);

// 2D-parallel out-of-place width-4 causal conv1d + SiLU for prefill (handles any batch_tokens >= 1).
// Updates conv_state_dev [qkv_channels, 3] with the final 3 raw pre-conv tokens when write_state == true.
bool gdp_conv_silu_prefill(float* conv_state_dev,
                           const float* qkv_in_dev,
                           const float* conv_w_dev,
                           float* qkv_out_dev,
                           const GdpParams& params,
                           uint32_t batch_tokens,
                           uint32_t qkv_in_stride,
                           uint32_t qkv_out_stride,
                           bool write_state,
                           void* stream,
                           std::string& err);

bool gdp_conv_silu_prefill_bf16(float* conv_state_dev,
                                const uint16_t* qkv_in_bf16_dev,
                                const float* conv_w_dev,
                                float* qkv_out_dev,
                                const GdpParams& params,
                                uint32_t batch_tokens,
                                uint32_t qkv_in_stride,
                                uint32_t qkv_out_stride,
                                bool write_state,
                                void* stream,
                                std::string& err);

// Standalone Mamba-2 Gated Group RMSNorm (norm_before_gate = False, group_size = 64, eps = 1e-5):
//   y[t, h, d] = RMSNorm_64(o[t, h, :] * SiLU(z[t, h, :]))[d] * o_norm_w[h * 64 + d]
// Supports arbitrary z_row_stride (zero .contiguous() copy from fused wqkv_gate!).
bool gdp_mamba2_gated_rmsnorm(const float* o_in_dev,
                              const float* z_in_dev,
                              const float* o_norm_w_dev,
                              float* out_dev,
                              const GdpParams& params,
                              uint32_t batch_tokens,
                              uint32_t o_row_stride,
                              uint32_t z_row_stride,
                              uint32_t out_row_stride,
                              void* stream,
                              std::string& err);

bool gdp_mamba2_gated_rmsnorm_bf16(const float* o_in_dev,
                                   const uint16_t* z_in_bf16_dev,
                                   const float* o_norm_w_dev,
                                   uint16_t* out_bf16_dev,
                                   const GdpParams& params,
                                   uint32_t batch_tokens,
                                   uint32_t o_row_stride,
                                   uint32_t z_row_stride,
                                   uint32_t out_row_stride,
                                   void* stream,
                                   std::string& err);

// Returns true when the sm_80+ FP16 Tensor Core chunkwise WY prefill v2 path is active
// (default on for sm_80+; disabled by EXTENSA_M5_GDP_SCAN_V2=0 or on <sm_80 devices).
bool gdp_wy_prefill_v2_enabled();

// Scratch size in bytes for 2-pass chunkwise block-WY prefill over 3*T sub-steps.
// Chunk size = 16 real tokens = 48 sub-steps. Sequences longer than max_chunks_per_stripe * 16
// are automatically striped in gdp_wy_prefill() with bounded scratch footprint.
// Automatically sizes for v2 compact FP16 records (6,784 B/chunk) when gdp_wy_prefill_v2_enabled(),
// or legacy FP32 records (12,928 B/chunk) otherwise.
uint64_t gdp_wy_prefill_scratch_bytes(uint32_t batch_tokens,
                                      const GdpParams& params,
                                      uint32_t max_chunks_per_stripe = 64u);

// Explicit v2 scratch size (6,784 B per (head, chunk) record, 256B-aligned).
uint64_t gdp_wy_prefill_scratch_bytes_v2(uint32_t batch_tokens,
                                         const GdpParams& params,
                                         uint32_t max_chunks_per_stripe = 64u);

// Pass 1 of 2-pass chunkwise block-WY prefill (embarrassingly parallel across chunks and heads).
// Dispatches to gdp_wy_prefill_prep_v2 (FP16-TC K@K^T + Q@K^T, pure FP32 3-block 16x16 Schur
// inversion, pow2-scaled FP16 M/P) when gdp_wy_prefill_v2_enabled(), else legacy FP32 SIMT prep.
// Expects post-conv-SiLU qkv_conv_dev [batch_tokens, qkv_stride].
bool gdp_wy_prefill_prep(const float* qkv_conv_dev,
                         const float* a_in_dev,
                         const float* b_in_dev,
                         const float* A_log_dev,
                         const float* dt_bias_dev,
                         void* scratch_dev,
                         const GdpParams& params,
                         uint32_t batch_tokens,
                         uint32_t qkv_stride,
                         uint32_t a_row_stride,
                         uint32_t b_row_stride,
                         void* stream,
                         std::string& err);

// Explicit v2 Pass 1 launcher (requires sm_80+ device and scratch sized by gdp_wy_prefill_scratch_bytes_v2).
bool gdp_wy_prefill_prep_v2(const float* qkv_conv_dev,
                            const float* a_in_dev,
                            const float* b_in_dev,
                            const float* A_log_dev,
                            const float* dt_bias_dev,
                            void* scratch_dev,
                            const GdpParams& params,
                            uint32_t batch_tokens,
                            uint32_t qkv_stride,
                            uint32_t a_row_stride,
                            uint32_t b_row_stride,
                            void* stream,
                            std::string& err);

// Pass 2 of 2-pass chunkwise block-WY prefill.
// Dispatches to gdp_wy_prefill_scan_v2 (Grid(4, h_v) = 96 CTAs on Nano, DV=16, 4 warps, ~23.6 KiB SMEM,
// FP16-TC m16n8k16 with register-resident FP32 state S[4][4]) when gdp_wy_prefill_v2_enabled(),
// else legacy 2-CTA-per-head FP32 SIMT scan.
// Scans chunk records sequentially per head, reading state once and writing state once,
// emitting raw recurrence outputs raw_out_dev [batch_tokens, raw_out_stride] (if non-null).
bool gdp_wy_prefill_scan(float* state_dev,
                         const float* qkv_conv_dev,
                         const void* scratch_dev,
                         float* raw_out_dev,
                         const GdpParams& params,
                         uint32_t batch_tokens,
                         uint32_t qkv_stride,
                         uint32_t raw_out_stride,
                         bool write_state,
                         void* stream,
                         std::string& err);

// Explicit v2 Pass 2 launcher (requires sm_80+ device and scratch populated by gdp_wy_prefill_prep_v2).
bool gdp_wy_prefill_scan_v2(float* state_dev,
                            const float* qkv_conv_dev,
                            const void* scratch_dev,
                            float* raw_out_dev,
                            const GdpParams& params,
                            uint32_t batch_tokens,
                            uint32_t qkv_stride,
                            uint32_t raw_out_stride,
                            bool write_state,
                            void* stream,
                            std::string& err);

// Full 2-pass chunkwise block-WY prefill (post-conv qkv_conv_dev -> state + output).
// Automatically stripes when batch_tokens > max_chunks_per_stripe * 16.
// If z_in_dev != nullptr && o_norm_w_dev != nullptr, applies Mamba-2 Gated Group RMSNorm
// (requires raw_out_scratch_dev [batch_tokens * h_v * 64] if out_dev aliases z_in_dev).
bool gdp_wy_prefill(float* state_dev,
                    const float* qkv_conv_dev,
                    const float* a_in_dev,
                    const float* b_in_dev,
                    const float* A_log_dev,
                    const float* dt_bias_dev,
                    const float* z_in_dev,
                    const float* o_norm_w_dev,
                    float* out_dev,
                    void* scratch_dev,
                    const GdpParams& params,
                    uint32_t batch_tokens,
                    uint32_t qkv_stride,
                    uint32_t a_row_stride,
                    uint32_t b_row_stride,
                    uint32_t z_row_stride,
                    uint32_t out_row_stride,
                    bool write_state,
                    void* stream,
                    std::string& err,
                    uint32_t max_chunks_per_stripe = 64u,
                    float* raw_out_scratch_dev = nullptr);

// Wave 4 MTP Verify / Rollback & Zero-Snapshot Replay Hooks:
// Replays `accepted` raw pre-conv tokens (selected by optional `path_packed`: 4 bits per step
// when non-zero, else contiguous 0..accepted-1) through conv1d+SiLU+L2+gates+Rank-3 WY recurrence
// to commit both state_dev and conv_state_dev in place without storing T-fold state snapshots.
bool gdp_conv_replay_commit(float* state_dev,
                            float* conv_state_dev,
                            const float* conv_w_dev,
                            const float* verify_qkv_raw_dev,
                            const float* verify_a_dev,
                            const float* verify_b_dev,
                            const float* A_log_dev,
                            const float* dt_bias_dev,
                            const GdpParams& params,
                            uint32_t accepted_tokens,
                            uint32_t qkv_row_stride,
                            uint32_t a_row_stride,
                            uint32_t b_row_stride,
                            uint64_t path_packed,
                            void* stream,
                            std::string& err);

// Multi-layer single-launch zero-snapshot replay commit across all `num_gdp_layers` GDP layers.
// Layer g resides at:
//   state_base_dev + g * state_layer_stride_floats
//   conv_state_base_dev + g * conv_state_layer_stride_floats
//   verify_qkv_raw_dev + g * max_window * qkv_row_stride
//   verify_a_dev + g * max_window * a_row_stride
//   verify_b_dev + g * max_window * b_row_stride
//   conv_w_ptrs_dev[g], A_log_ptrs_dev[g], dt_bias_ptrs_dev[g]
bool gdp_conv_replay_commit_all_layers(float* state_base_dev,
                                       uint64_t state_layer_stride_floats,
                                       float* conv_state_base_dev,
                                       uint64_t conv_state_layer_stride_floats,
                                       const float* const* conv_w_ptrs_dev,
                                       const float* verify_qkv_raw_dev,
                                       const float* verify_a_dev,
                                       const float* verify_b_dev,
                                       const float* const* A_log_ptrs_dev,
                                       const float* const* dt_bias_ptrs_dev,
                                       const GdpParams& params,
                                       uint32_t num_gdp_layers,
                                       uint32_t max_window,
                                       uint32_t accepted_tokens,
                                       uint32_t qkv_row_stride,
                                       uint32_t a_row_stride,
                                       uint32_t b_row_stride,
                                       uint64_t path_packed,
                                       void* stream,
                                       std::string& err);

// Async state + conv_state snapshot save/restore helpers (for fallback or checkpoint rollback).
bool gdp_state_snapshot_save(const float* state_dev,
                             const float* conv_state_dev,
                             float* state_snap_dev,
                             float* conv_state_snap_dev,
                             const GdpParams& params,
                             void* stream,
                             std::string& err);

bool gdp_state_snapshot_restore(float* state_dev,
                                float* conv_state_dev,
                                const float* state_snap_dev,
                                const float* conv_state_snap_dev,
                                const GdpParams& params,
                                void* stream,
                                std::string& err);

}  // namespace extensa::models::mistral5::kernels
