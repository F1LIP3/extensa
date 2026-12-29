#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::ops {

// Q6_32 (6-bit uniform signed [-31..+31], group=32 FP8 scales, per-row F32 scale) Blackwell TC GEMV:
//   y[b, rows] = (q6(W) * fp8(group_scales) * row_scales) @ x[b, cols]
// Requires cols % 64 == 0.
bool gemv_q6(const Q6Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_q6_batch(const Q6Matrix& w,
                   const float* x_dev,
                   float* y_dev,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const uint16_t* x_f16_dev = nullptr);

// Bit-exact FP32 batched Q6_32 GEMV for verify windows (batch >= 1; B=1 routes untouched to gemv_q6):
// Reads Q6 weights once per <=8-row tile (and L2-interleaved single launch for B=9..32+),
// preserving bit-identical FP32 dot4 parenthesization and warp reduction to gemv_q6_warp_kernel.
// When EXTENSA_Q6_DP4A=1, both gemv_q6 and gemv_q6_batch_exact use the bit-matched q8_1 __dp4a path.
bool gemv_q6_batch_exact(const Q6Matrix& w,
                         const float* x_dev,
                         float* y_dev,
                         uint32_t batch,
                         void* stream,
                         std::string& err);

// Opt-in q8_1 INT8-activation __dp4a Q6_32 dense GEMV (EXTENSA_Q6_DP4A=0|1, default 0):
// Uses per-32 symmetric INT8 + FP32 scale activations with 4x __dp4a per 16 Q6 weights
// in gemv_q6 (B=1) and gemv_q6_batch_exact (B=2..32+).
bool q6_dp4a_enabled();
void q6_dp4a_set_override(int mode);
int q6_dp4a_get_override();

// Shared pre-quantized per-32 symmetric INT8 activation view (Q8_1):
//   q[b * cols + i]        : signed int8 in [-127, 127], linear order (16-byte aligned)
//   sc[b * (cols/32) + g]  : FP32 scale = amax(x[b, g*32..g*32+31]) / 127.0f
//   sum[b * (cols/32) + g] : optional int32 exact (32 * sum_{i=0..31} q[i]) for zero-overhead
//                            Q6 (u6 - 32) bias folding in gemv_q6_dp4a_prequant.
// For dim=3072, B=1: 3072 B (q) + 384 B (sc) [+ 384 B (sum)] = 3,456 B [3,840 B] (100% L2-resident).
struct Q8_1Vec {
    int8_t* q = nullptr;
    float* sc = nullptr;
    int32_t* sum = nullptr;
};

inline constexpr uint64_t q8_1_vec_q_bytes(uint32_t batch, uint32_t cols) {
    return (static_cast<uint64_t>(batch) * cols + 255ull) & ~255ull;
}

inline constexpr uint64_t q8_1_vec_sc_bytes(uint32_t batch, uint32_t cols) {
    return (static_cast<uint64_t>(batch) * (cols >> 5) * sizeof(float) + 255ull) & ~255ull;
}

inline constexpr uint64_t q8_1_vec_total_bytes(uint32_t batch, uint32_t cols, bool with_sum = true) {
    return q8_1_vec_q_bytes(batch, cols) + (with_sum ? 2ull : 1ull) * q8_1_vec_sc_bytes(batch, cols);
}

// Slice a single 256-byte-aligned device buffer (sized >= q8_1_vec_total_bytes) into a Q8_1Vec view.
inline Q8_1Vec q8_1_vec_from_buf(void* buf, uint32_t batch, uint32_t cols, bool with_sum = true) {
    auto* base = static_cast<uint8_t*>(buf);
    const uint64_t qb = q8_1_vec_q_bytes(batch, cols);
    const uint64_t sb = q8_1_vec_sc_bytes(batch, cols);
    Q8_1Vec v{};
    v.q = reinterpret_cast<int8_t*>(base);
    v.sc = reinterpret_cast<float*>(base + qb);
    v.sum = with_sum ? reinterpret_cast<int32_t*>(base + qb + sb) : nullptr;
    return v;
}

// Vectorized per-32 symmetric FP32 -> Q8_1 activation quantizer (float4, 8 threads/group,
// 0 SMEM, PDL-launched). Requires cols % 32 == 0.
// Optional out_sum_dev stores exact (32 * sum_{i=0..31} q[i]) per 32-element group.
bool quantize_f32_to_q8_1(const float* x_dev,
                          int8_t* out_q8_dev,
                          float* out_sc_dev,
                          uint32_t batch,
                          uint32_t cols,
                          void* stream,
                          std::string& err,
                          int32_t* out_sum_dev = nullptr);

inline bool quantize_f32_to_q8_1(const float* x_dev,
                                 const Q8_1Vec& out,
                                 uint32_t batch,
                                 uint32_t cols,
                                 void* stream,
                                 std::string& err) {
    return quantize_f32_to_q8_1(x_dev, out.q, out.sc, batch, cols, stream, err, out.sum);
}

// Zero-SMEM-quant pre-quantized Q8_1 __dp4a Q6_32 GEMV for B=1, B=2..8, and B>=9:
// Reads Q6 weights once across up to 8 batch tokens, streams linear Q8_1 directly from L2
// (0 SMEM, 0 __syncthreads(), PDL-v2 blk=0 weight preload), and folds exact (u6 - 32) bias
// (zero extra sum ops when x_sum_dev is provided; bit-identical inline __dp4a fallback if null).
// Requires packed Q6Block1024 weights (cols % 1024 == 0) and 16-byte aligned x_q8_dev.
bool gemv_q6_dp4a_prequant(const Q6Matrix& w,
                           const int8_t* x_q8_dev,
                           const float* x_sc_dev,
                           float* y_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err,
                           const int32_t* x_sum_dev = nullptr);

inline bool gemv_q6_dp4a_prequant(const Q6Matrix& w,
                                  const Q8_1Vec& x,
                                  float* y_dev,
                                  uint32_t batch,
                                  void* stream,
                                  std::string& err) {
    return gemv_q6_dp4a_prequant(w, x.q, x.sc, y_dev, batch, stream, err, x.sum);
}

// Optional pre-allocation and teardown hooks for the per-stream reusable Q8_1 scratch used
// by gemv_q6 / gemv_q6_batch_exact when EXTENSA_Q6_DP4A=1 (call ensure_q6_dp4a_scratch outside
// CUDA stream capture so captured graphs use the zero-SMEM prequant path; reset with
// free_device_mem=false after cudaDeviceReset).
bool ensure_q6_dp4a_scratch(void* stream, uint32_t max_batch, uint32_t max_cols, std::string& err);
void release_q6_dp4a_scratch(void* stream);
void reset_q6_dp4a_scratch_state(bool free_device_mem = false);

// Fused multi-projection GDN input decode GEMV (1 launch instead of 3 -> -60 launches/round!):
//   y_qkv = w_qkv @ x,  y_z = w_z @ x,  y_a = w_in_a_bf16 @ x,  y_b = w_in_b_bf16 @ x
// Optional pre-converted FP16 `x_f16_dev` skips FP32->FP16 conversion in all Q6 CTAs.
bool gemv_q6_gdn_inputs_fused(const Q6Matrix& w_qkv,
                              const Q6Matrix& w_z,
                              const uint16_t* w_in_a_bf16,
                              const uint16_t* w_in_b_bf16,
                              uint32_t ab_rows,
                              const float* x_dev,
                              float* y_qkv_dev,
                              float* y_z_dev,
                              float* y_a_dev,
                              float* y_b_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev = nullptr);

// Fused multi-projection QSA input decode GEMV (1 launch instead of 4 -> -30 launches/round!):
//   y_q = w_q @ x,  y_k = w_k @ x,  y_v = w_v @ x,  y_idx = w_idx @ x
// Optional pre-converted FP16 `x_f16_dev` skips FP32->FP16 conversion in all 616 CTAs.
bool gemv_q6_qsa_inputs_fused(const Q6Matrix& w_q,
                              const Q6Matrix& w_k,
                              const Q6Matrix& w_v,
                              const Q6Matrix& w_idx,
                              const float* x_dev,
                              float* y_q_dev,
                              float* y_k_dev,
                              float* y_v_dev,
                              float* y_idx_dev,
                              uint32_t batch,
                              void* stream,
                              std::string& err,
                              const uint16_t* x_f16_dev = nullptr);

// CUDA-Graph-safe indirect-row batched Q6_32 GEMV for dynamic draft-head supplements:
//   y[b * max_rows + r] = W_q6[row_ids_dev[r], :] @ x[b, :]  for r < min(max_rows, *n_rows_dev).
bool gemv_q6_gather_batch(const Q6Matrix& w,
                          const int32_t* row_ids_dev,
                          const uint32_t* n_rows_dev,
                          uint32_t max_rows,
                          const float* x_dev,
                          float* y_dev,
                          uint32_t batch,
                          void* stream,
                          std::string& err);

// Zero-loop 16-rows/CTA fused Q6_32 lm_head + exact argmax (1 <= batch <= 8, 16x less DRAM traffic than FP32 logits!).
// `scratch_dev` needs >= ceil(rows / 16) * batch * 8 bytes (~970 KB for 248K vocab, batch=8).
bool gemv_q6_lmhead_argmax_batch(const Q6Matrix& w,
                                 const float* x_dev,
                                 uint32_t batch,
                                 void* scratch_dev,
                                 int32_t* out_ids_dev,
                                 void* stream,
                                 std::string& err);

// Persistent fused Q6_32 lm_head + exact top-K (1 <= batch <= 8, 1 <= top_k <= 64).
// Full-grid workspace: 104 CTAs, or on large Blackwell 336 for K <= 32 and batch*K <= 256,
// 240 otherwise. Small vocabularies launch at most ceil(rows / 16) CTAs.
uint64_t gemv_q6_lmhead_topk_scratch_bytes(uint32_t cols, uint32_t batch, uint32_t top_k);
bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err);

// Zero-extra-VRAM split-plane Q6_32 bit-plane layout for Phase 9A bit-exact screened lm_head:
// Repacks Q6Matrix.blocks IN-PLACE from Q6Block1024Pod (800 B/blk) into two contiguous planes (same 800 B/blk!):
//   Plane 0 (68% of bytes): rows * (cols/1024) * 544 B = {hi4[64] (bits 5..2), gs[32]}
//   Plane 1 (32% of bytes): rows * (cols/1024) * 256 B = {lo2_pair[32] (bits 1..0)}
// Idempotent; no-op on sm_61 or bf16_ref. All gemv_q6* functions transparently dispatch bit-plane matrices.
bool q6_repack_bitplane_inplace(const Q6Matrix& w, void* stream, std::string& err);
bool q6_is_bitplane(const Q6Matrix& w);
bool q6_is_bitplane_hi4(const Q6Matrix& w);
void q6_unregister_bitplane(const void* blocks_ptr);
void q6_clear_bitplane_registry(bool free_device_mem = true);

// Phase 9A bit-exact screened lm_head (always enabled for greedy T==0 on non-sm_61 bitplane matrices).
bool screened_lmhead_enabled();

// Runtime overrides for Blackwell sm_120a dense/MoE/lm_head optimizations (used by internal parity tests):
bool q6_fuse_inputs_enabled();
void q6_fuse_inputs_set_override(int mode);

// Bit-plane p0-screened lm_head top-K (default OFF; EXTENSA_LMHEAD_SCREEN_TOPK=1 opts in).
bool lmhead_screen_topk_enabled();
void lmhead_screen_topk_set_override(int mode);

// Scratch bytes required for bit-exact screened Q6_32 lm_head argmax/top-K (chunked at min(max_batch, 8)).
uint64_t gemv_q6_lmhead_screen_scratch_bytes(uint32_t rows,
                                             uint32_t cols,
                                             uint32_t max_batch,
                                             uint32_t max_top_k = 64u);

// Bit-exact screened Q6_32 lm_head argmax (any batch >= 1, chunked in <=8 slices):
// Pass 1 reads ONLY Plane 0 (hi4 + gs = 68% of bytes) to compute provable intervals [c - m, c + m];
// Pass 2 runs exact 4-warp Split-K FP16 TC dot products ONLY on surviving rows (ub >= thr).
// Produces 100% bit-exact argmax vs full gemv_q6_lmhead_argmax_batch!
bool gemv_q6_lmhead_screened_argmax_batch(const Q6Matrix& w,
                                          const float* x_dev,
                                          uint32_t batch,
                                          void* scratch_dev,
                                          int32_t* out_ids_dev,
                                          void* stream,
                                          std::string& err,
                                          uint32_t* out_survivors_dev = nullptr,
                                          bool fused_chain = false);

// Bit-exact p0-screened Q6_32 lm_head top-K (any batch >= 1, chunked in <=8 slices, 1 <= top_k <= 64):
// Pass 1 reads ONLY Plane 0 (hi4 + gs = 68% of bytes, skipping 100% of Plane 1) to compute provable
// intervals [c - m, c + m] and top-K centre seeds; Stage 2 evaluates exact scores of those K seeds to
// establish a provable lower bound on the K-th exact logit; Pass 2 rescores ONLY surviving rows
// (ub >= thr) using exact 4-warp Split-K FP16 TC dot products.
// `scratch_dev` needs >= gemv_q6_lmhead_screen_scratch_bytes(w.rows, w.cols, min(batch, 8u), top_k).
// Produces 100% bit-exact top-K IDs & logits vs unscreened gemv_q6_lmhead_topk_batch!
bool gemv_q6_lmhead_screened_topk_batch(const Q6Matrix& w,
                                        const float* x_dev,
                                        uint32_t batch,
                                        uint32_t top_k,
                                        void* scratch_dev,
                                        int32_t* out_ids_dev,
                                        float* out_vals_dev,
                                        void* stream,
                                        std::string& err,
                                        uint32_t* out_survivors_dev = nullptr);

// Fused 4-way Split-K Q6_32 down + 2-tile 64-block FP8 up Hyper-Connection Read (batch <= 8):
//   1. hc_down_splitk_q6_tc_kernel: 4-way Split-K Q6_32 down[256, 8192] + fused block_inject (64+4=68 blocks, 2.6 waves on 26 SMs!).
//   2. hc_up_silu_mix_4sk_fp8_tc_kernel: 64 blocks (2 tiles of 16 hidden dims/block) -> 4x less partial reduction + expf overhead!
bool hc_read_fused_q6_fp8_batch(const Q6Matrix& down,
                                const Fp8Matrix& up,
                                const float* xn_dev,
                                float* partial_dev,
                                float* mixed_dev,
                                uint32_t batch,
                                void* stream,
                                std::string& err,
                                const uint16_t* block_inject_bf16 = nullptr,
                                float* inject_out_dev = nullptr,
                                uint16_t* mixed_f16_dev = nullptr);

// Wave 5B F1 (w5a-q6-fusions): Q6 hc.down Split-K GEMV fused with the residual + per-stream
// RMSNorm prologue (gr_post_residual_rmsnorm) and the block_inject gate over the NEW residual.
// ResMode 1 = PostAttn (block_out_dev), ResMode 2 = MoeCombine (routed_dev + sigmoid(moe_gate_dev) *
// shared_dev, has_cpu_mask == 0 guaranteed by the caller). R_in_dev is read-only and R_out_dev is
// write-only and must NOT alias R_in (designated writer CTAs publish R_new while other CTAs still
// stream R_in); engine wiring uses a ping-pong R scratch allocated once at init. Partial R overlap
// (aliasing R_in with any input the kernel streams) is UNSUPPORTED. batch 1..8, Q6 down[256,8192]
// + FP8 up[8192,256], not sm_61.
bool hc_read_fused_q6_fp8_batch_with_residual(const Q6Matrix& down,
                                              const Fp8Matrix& up,
                                              const float* R_in_dev,
                                              float* R_out_dev,
                                              const float* block_out_dev,
                                              const float* inject_in_dev,
                                              const float* gamma_dev,
                                              float eps,
                                              float* xn_dev,
                                              float* partial_dev,
                                              float* mixed_dev,
                                              uint32_t batch,
                                              void* stream,
                                              std::string& err,
                                              const uint16_t* block_inject_bf16 = nullptr,
                                              float* inject_out_dev = nullptr,
                                              uint16_t* mixed_f16_dev = nullptr,
                                              int res_mode = 1,
                                              const float* routed_dev = nullptr,
                                              const float* shared_dev = nullptr,
                                              const float* moe_gate_dev = nullptr);

// Wave 5B F3 (w5a-q6-fusions): forward-fused GDN output RMSNorm * sigmoid(z) + gdn_out Q6 GEMV
// for B == 1 (1 launch instead of gdn_out_norm_gate_v2 + gemv_q6). attn_dev and z_dev must not
// alias (the kernel preloads z[blk=0] before pdl_wait()); attn/z/gamma/y must be 16 B aligned and
// head_dim == 128 (cols % 1024 == 0); otherwise fall back to the legacy pair.
bool gemv_q6_gdn_out_norm_gate_b1(const Q6Matrix& w,
                                  const float* attn_dev,
                                  const float* z_dev,
                                  const float* gamma_dev,
                                  float* y_dev,
                                  float eps,
                                  void* stream,
                                  std::string& err);

// Wave 5B F6-PLE1 (w5a-q6-fusions): fused ple_dequant_fp8 (in-SMEM 2 KB raw FP8 dequant) +
// ple_key_proj [8192,2048] + ple_val_proj [2048,2048] Q6 GEMVs in ONE heterogeneous PDL-v2
// launch (3 -> 1). cols must be 2048 and rows % 4 == 0 for both projections.
bool gemv_q6_ple_key_val_fused(const Q6Matrix& key_w,
                               const Q6Matrix& val_w,
                               const uint8_t* ple_fp8_dev,
                               float weight_scale,
                               float* key_out_dev,
                               float* val_out_dev,
                               void* stream,
                               std::string& err);

}  // namespace extensa::ops
