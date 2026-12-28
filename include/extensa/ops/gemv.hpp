#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstdint>
#include <string>

namespace extensa::ops {

// y[rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[cols]
// Requires cols % 16 == 0.
bool gemv_fp8(const Fp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);

// Batched weight-reuse FP8 GEMV for 1 <= batch <= 8:
//   y[b, rows] = (W_fp8[rows, cols] * row_scales[rows]) @ x[b, cols]
// Reads W_fp8 ONCE across all `batch` vectors (no BF16 dequant buffer, ~4x faster than cuBLAS at B<=8).
bool gemv_fp8_batch(const Fp8Matrix& w,
                    const float* x_dev,
                    float* y_dev,
                    uint32_t batch,
                    void* stream,
                    std::string& err);

// Block-32 OCP MXFP8 GEMV (FP8-E4M3 weights + UE8M0 scale per 32 contiguous K elements, FP32 activations):
//   y[b, rows] = (W_mxfp8[rows, cols] * ue8m0(scales[rows, cols/32])) @ x[b, cols]
// Requires cols % 32 == 0. Supports dense_bf16 fallback (w.bf16_ref != nullptr).
bool gemv_mxfp8(const MxFp8Matrix& w, const float* x_dev, float* y_dev, void* stream, std::string& err);
bool gemv_mxfp8_batch(const MxFp8Matrix& w,
                      const float* x_dev,
                      float* y_dev,
                      uint32_t batch,
                      void* stream,
                      std::string& err);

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

// Fused NVFP4 (4/6) Gate + Up + SwiGLU for 1 <= batch (DFlash2 MLP: eliminates 10 launches + 3.84 MB traffic/round):
//   out[b, r] = silu(W_gate[r] @ x[b]) * (W_up[r] @ x[b])
bool gemv_nvfp4_gate_up_swiglu_batch(const Nvfp4Matrix& gate_w,
                                     const Nvfp4Matrix& up_w,
                                     const float* x_dev,
                                     float* out_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err);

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

// Large-Blackwell B=2..8 SplitK=4 full-tile (16 rows/CTA) Q6_32 GEMV for [2048, 4096] attention/GDN out_proj:
// 128 row-tiles x 4 K-splits = 512 CTAs (3.01 CTAs/SM on 170 SMs), 100% pre-wait weight preload with evict_first,
// emits UNSCALED FP32 partials [4, batch, rows] into partial_out_dev (reduced in-place by gr_post_residual_rmsnorm_splitk4).
bool gemv_q6_splitk4_batch(const Q6Matrix& w,
                           const float* x_dev,
                           float* partial_out_dev,
                           uint32_t batch,
                           void* stream,
                           std::string& err);

// Track E5.2 (large Blackwell B=2..8): fuses per-head GDN RMSNorm * sigmoid(z) directly into the
// 512-CTA SplitK=4 Q6_32 gdn_out GEMV, eliminating 30 gdn_out_norm_gate_f16 launches + 3.9 MB DRAM.
bool gemv_q6_splitk4_gdn_norm_gate_batch(const Q6Matrix& w,
                                         const float* attn_dev,
                                         const float* z_dev,
                                         const float* gamma_dev,
                                         float* partial_out_dev,
                                         uint32_t batch,
                                         float eps,
                                         void* stream,
                                         std::string& err);

// Track E5 (EXTENSA_BW120_E5_T8): zero-KLD sm_120a T=8 non-MoE verify upgrades.
// Default ON on large Blackwell (>= 128 SMs, non-sm_61), strictly OFF on 8 GB RTX 5060 / sm_86 / sm_89.
// Scoped to a single engine call. Hybrid engines may share the same CUDA device.
class E5VerifyScope {
    bool previous_;
public:
    explicit E5VerifyScope(bool all_vram_verify, int test_override = -1);
    ~E5VerifyScope();
    E5VerifyScope(const E5VerifyScope&) = delete;
    E5VerifyScope& operator=(const E5VerifyScope&) = delete;
};
bool bw120_e5_t8_dispatch_active(bool large_blackwell, int cc, bool all_vram_verify, int env_val, int override_val);
bool bw120_e5_t8_enabled();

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
// Full-grid workspace: 104 CTAs on small/8 GB GPUs (<= 448 KiB <= 1 MiB), or 340 CTAs on large Blackwell
// (exact 2 waves on 170-SM RTX 5090; <= 1.36 MiB). Small vocabularies launch at most ceil(rows / 16) CTAs.
constexpr uint32_t lmhead_topk_ctas_for_tier(bool large_blackwell, uint32_t /*batch*/, uint32_t /*top_k*/) {
    return large_blackwell ? 340u : 104u;
}
constexpr uint64_t lmhead_topk_scratch_bytes_for_tier(bool large_blackwell,
                                                      uint32_t cols,
                                                      uint32_t batch,
                                                      uint32_t top_k) {
    const uint64_t x_bytes = (static_cast<uint64_t>(batch) * cols * sizeof(uint16_t) + 255ull) & ~255ull;
    return x_bytes +
           sizeof(uint64_t) * lmhead_topk_ctas_for_tier(large_blackwell, batch, top_k) * batch * top_k;
}
uint64_t gemv_q6_lmhead_topk_scratch_bytes(uint32_t cols, uint32_t batch, uint32_t top_k);
uint64_t gemv_q6_lmhead_screened_topk_scratch_bytes(uint32_t rows, uint32_t cols, uint32_t batch, uint32_t top_k);
bool gemv_q6_lmhead_topk_batch(const Q6Matrix& w,
                               const float* x_dev,
                               uint32_t batch,
                               uint32_t top_k,
                               void* scratch_dev,
                               int32_t* out_ids_dev,
                               float* out_vals_dev,
                               void* stream,
                               std::string& err,
                               void* screen_scratch_dev = nullptr,
                               uint64_t screen_scratch_bytes = 0ull);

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

// Prime the per-device grid hint at model load. Unprimed devices use the small grids.
void cache_decode_grid_hint();
bool large_blackwell_decode();
// Test-only override for exercising large-Blackwell codepaths on smaller Blackwell GPUs (-1 = auto hardware detect).
void set_large_blackwell_override_for_test(int mode);
int get_large_blackwell_override_for_test();
// EXTENSA_LB_BATCH_RETILE (default off): large-Blackwell B=2..8 HalfTile hc and wide shared-MXFP8 grids.
bool lb_batch_retile_enabled();
// EXTENSA_SMALL_BW_ROUTER_PDL (default on, read once): on small Blackwell / hybrid GPUs (< 128 SMs) with PDL v2,
// gemv_bf16_batch launches the B=2..8 cols==2048 BF16 router through a PDL kernel that issues the row's weights
// before pdl_wait(). Bit-exact with gemv_bf16_batch_block_kernel. Never alters large Blackwell.
// Override: -1 = env/default, 0 = off, 1 = on (tests and A/B).
bool small_bw_router_pdl_enabled();
void small_bw_router_pdl_set_override(int mode);
int small_bw_router_pdl_get_override();
inline bool small_bw_router_pdl_active(bool pdl_v2, bool large_blackwell) {
    return pdl_v2 && !large_blackwell && small_bw_router_pdl_enabled();
}
// Rows per CTA of the PDL router kernel (pure; unit-tested): 2 for batch >= 5, else 1.
inline constexpr int small_bw_router_rows_per_cta(uint32_t batch) { return batch >= 5u ? 2 : 1; }

// EXTENSA_SMALL_BW_HC_OPT (default on, read once): on small Blackwell / hybrid GPUs (< 128 SMs) with PDL v2,
// hc_read_fused_q6_fp8_batch uses wave-balanced 128-CTA SplitK=8 Q6 hc.down (100% pre-wait preload, evict_first,
// split-batch uint4 block_inject, 4-warp coalesced FP16 partial stores) + 128-CTA OneTile FP8 hc.up (64 regs vs 90,
// evict_first, 4-warp coalesced mixed/mixed_f16 stores). Same 32 KB partial scratch (0 extra VRAM).
// Never alters large Blackwell (>= 128 SMs). Override: -1 = env/default, 0 = off, 1 = on.
bool small_bw_hc_opt_enabled();
void small_bw_hc_opt_set_override(int mode);
int small_bw_hc_opt_get_override();
inline bool small_bw_hc_opt_active(bool pdl_v2, bool large_blackwell, bool packed_q6_fp8) {
    return pdl_v2 && !large_blackwell && packed_q6_fp8 && small_bw_hc_opt_enabled();
}

// EXTENSA_SMALL_BW_SHARED_MXFP8 (default on, read once): on small Blackwell / hybrid GPUs (< 128 SMs) with PDL v2,
// shared_expert_fused_mxfp8_batch (1 <= B <= 8, hidden >= 4*inter) uses 129-CTA SplitK=2 full-tile m16n8k16 TC
// gate+up (25/26 SMs in wave 5 vs 7/26 SMs in the 33-CTA kernel; in-place partials in idle out_dev -> 0 extra VRAM)
// + 16-CTA L2 SwiGLU + 128-CTA full-preload PDL shared_down (all 4 K-blocks preloaded before pdl_wait, evict_first).
// Never alters large Blackwell (>= 128 SMs). Override: -1 = env/default, 0 = off, 1 = on.
bool small_bw_shared_mxfp8_enabled();
void small_bw_shared_mxfp8_set_override(int mode);
int small_bw_shared_mxfp8_get_override();
inline bool small_bw_shared_mxfp8_active(bool pdl_v2,
                                         bool large_blackwell,
                                         uint32_t batch,
                                         uint32_t inter_size,
                                         uint32_t hidden_size) {
    return pdl_v2 && !large_blackwell && small_bw_shared_mxfp8_enabled() &&
           batch >= 1u && batch <= 8u &&
           hidden_size >= 4u * inter_size &&
           (hidden_size & 63u) == 0u && (inter_size & 15u) == 0u;
}
bool moe_stream8_enabled();
bool fused_moe_epilogue_enabled();
void set_fused_moe_epilogue_override(int mode);
int get_fused_moe_epilogue_override();

// Pure-host eligibility gate for the fused NVFP4 MoE down + shared + 4-stream residual epilogue.
// Strictly OFF on 8 GB hybrid GPUs / RTX 5060 (!all_vram or !large_blackwell) and sm_61.
struct FusedMoeEpilogueInputs {
    bool all_vram{false};
    bool large_blackwell{false};
    bool is_sm61{false};
    bool stream8_enabled{false};
    bool epilogue_enabled{false};
    bool retire_ctr_ready{false};
    uint32_t batch{0};
    uint32_t hidden_size{0};
    uint32_t inter_size{0};
    uint32_t hc{0};
};
bool fused_moe_epilogue_eligible(const FusedMoeEpilogueInputs& in);

// Pure-CPU dispatch predicates shared between runtime launchers and CPU-only unit tests.
// q6_b1_vec: default ON on large Blackwell (>= 128 SMs, non-sm_61), strictly OFF on small/8 GB GPUs.
// env_val: -1 (unset) or non-zero -> ON; 0 -> OFF. override_val: -1 -> auto/env, 0 -> OFF, >0 -> ON.
constexpr bool q6_b1_vec_dispatch_active(bool large_blackwell, bool sm61, int env_val, int override_val) {
    if (sm61 || !large_blackwell) return false;
    if (override_val >= 0) return override_val != 0;
    return env_val != 0;
}
// moe_l2_hints (legacy stream8): default OFF when unset, opt-in via EXTENSA_MOE_L2_HINTS=1 on large Blackwell
// with CUDA >= 13.4. Inside moe_t8_pipe (see moe_t8_pipe_l2_hints_active below), unset defaults ON on CUDA >= 13.4
// and EXTENSA_MOE_L2_HINTS=0 forces OFF in both paths.
constexpr bool moe_l2_hints_dispatch_active(bool large_blackwell,
                                            bool compiled_support,
                                            int env_val,
                                            int override_val) {
    if (!large_blackwell || !compiled_support) return false;
    if (override_val >= 0) return override_val != 0;
    return env_val > 0;
}
// moe_t8_pipe: large-Blackwell (>= 128 SMs, non-sm_61) software-pipelined T=1..8 NVFP4 MoE decode/verify kernels.
// Default ON on large Blackwell when unset (env_val < 0 or != 0), strictly OFF on small/8 GB GPUs (unless test
// override_val >= 0) and always OFF on sm_61.
constexpr bool moe_t8_pipe_dispatch_active(bool large_blackwell, bool sm61, int env_val, int override_val) {
    if (sm61) return false;
    if (override_val >= 0) return override_val != 0;
    if (!large_blackwell) return false;
    return env_val != 0;
}
// moe_t8_pipe_l2_hints: L2::evict_first policy inside moe_t8_pipe (caller already gated on moe_t8_pipe_enabled()).
// Default ON when compiled_support (CUDA >= 13.4) and env_raw < 0 (unset); =0 forces OFF.
constexpr bool moe_t8_pipe_l2_hints_active(bool compiled_support, int env_raw, int override_val) {
    if (!compiled_support) return false;
    if (override_val >= 0) return override_val != 0;
    return (env_raw >= 0) ? (env_raw != 0) : true;
}
// bw120_e4_kernels: large-Blackwell (>= 128 SMs, non-sm_61) Track E4 kernel upgrades:
//   - early pdl_trigger() on DFlash2 NVFP4 kernels + 256-CTA 8-row/CTA df2_nvfp4_gemv_f16in (L.o / L.down)
//   - pre-gate_up ev_moe_join_ wait restoring all 40 direct gate_up_bw -> down_bw PDL edges
//   - 256-CTA 1-row/CTA BF16 router GEMV (B=5..8) + bitmask-inverted B<=8 router top8+plan.
// Default ON on large Blackwell when unset, strictly OFF on small/8 GB GPUs (unless override_val >= 0) and sm_61.
constexpr bool bw120_e4_kernels_active(bool large_blackwell, bool sm61, int env_val, int override_val) {
    if (sm61) return false;
    if (override_val >= 0) return override_val != 0;
    if (!large_blackwell) return false;
    return env_val != 0;
}
// b1_moe_vec: dedicated B=1 warp-vector NVFP4 gate_up (1024 CTAs, 0 SMEM) + 512-CTA down/fused-epilogue.
// Opt-in (EXTENSA_B1_MOE_VEC=1) on large Blackwell (>= 128 SMs, non-sm_61), strictly OFF on small/8 GB GPUs.
// Default OFF: on the RTX 5090 it made plain B=1 decode ~13% slower than stream8 (paired runs, 2026-12-25).
constexpr bool b1_moe_vec_dispatch_active(bool large_blackwell, bool sm61, int env_val, int override_val) {
    if (sm61 || !large_blackwell) return false;
    if (override_val >= 0) return override_val != 0;
    return env_val > 0;
}
// b1_fusions: large-Blackwell B=1 single-token decode fusions (256-CTA 4-warp BF16 router+plan,
// fused gdn_out/qsa_o post-residual+RMSNorm, 512-CTA 0-SMEM GDN recurrence, 680-CTA vector screened
// lm_head, QSA prep+idx_append, Embed+L0/PLE-1/2). Strictly OFF on small/8 GB GPUs and B>1.
// Opt-in (EXTENSA_B1_FUSIONS=1): default OFF because on the RTX 5090 they made plain B=1 decode
// ~16% slower than the unfused path (paired runs, 2026-12-25).
constexpr bool b1_fusions_dispatch_active(bool large_blackwell, bool sm61, int env_val, int override_val) {
    if (sm61 || !large_blackwell) return false;
    if (override_val >= 0) return override_val != 0;
    return env_val > 0;
}

bool q6_b1_vec_enabled();
void q6_b1_vec_set_override(int mode);
int q6_b1_vec_get_override();

bool b1_moe_vec_enabled();
void set_b1_moe_vec_override(int mode);
int get_b1_moe_vec_override();

bool b1_fusions_enabled();
void set_b1_fusions_override(int mode);
int get_b1_fusions_override();

bool b1_gdn_recurrent_enabled();
bool b1_lmhead_vec_enabled();

bool moe_l2_hints_compiled_support();
bool moe_l2_hints_enabled();
void set_moe_l2_hints_override(int mode);
int moe_l2_hints_get_override();

bool moe_t8_pipe_enabled();
void set_moe_t8_pipe_override(int mode);
int get_moe_t8_pipe_override();

bool bw120_e4_kernels_enabled();
void bw120_e4_kernels_set_override(int mode);
int bw120_e4_kernels_get_override();

inline uint32_t lmhead_screen_ctas() {
    return large_blackwell_decode() ? 340u : 104u;
}

// Each finalizer warp merges two 16-lane lists. All eight lists need equal trip counts.
inline uint32_t draft_lmhead_ctas() {
    constexpr uint32_t small = 104u, large = 336u;
    static_assert(small % 8u == 0u && large % 8u == 0u);
    return large_blackwell_decode() ? large : small;
}

inline uint64_t draft_lmhead_scratch_floats(uint32_t batch) {
    // 16 uint64 keys plus the FP32 maximum and sum per row and CTA.
    return static_cast<uint64_t>(batch) * draft_lmhead_ctas() * 34u;
}

// Runtime overrides for Blackwell sm_120a dense/MoE/lm_head optimizations (used by internal parity tests):
bool q6_fuse_inputs_enabled();
void q6_fuse_inputs_set_override(int mode);

bool pdl_v2_enabled();
void pdl_v2_set_override(int mode);
// Wave 5B review 9d: current runtime override (-1 = auto/env); tests save/restore with this.
int pdl_v2_get_override();

// Wave 5B: SINGLE shared EXTENSA_PDL_EARLY_TRIGGER helper (defined once in src/ops/gemv_q6.cu,
// cached on first use; unset or empty = default on, "0" = off). Every PDL-v2 early-trigger site
// (MoE gate_up P6, hc_up P1, P2/P3/P4 hc_ple/dflash2) must call this helper -- never re-parse the
// env locally and never call getenv in the token loop. pdl_early_trigger_set_override() is a
// test-only runtime override (-1 = auto/env).
bool pdl_early_trigger_enabled();
void pdl_early_trigger_set_override(int mode);

// Two-stage register-pipelined persistent T>0 lm_head top-K (default ON; EXTENSA_LMHEAD_TOPK_PIPE=0 disables).
bool lmhead_topk_pipe_enabled();
void lmhead_topk_pipe_set_override(int mode);

// Scratch bytes required for bit-exact screened Q6_32 lm_head argmax (chunked at min(max_batch, 8)).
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

// Convert `n` contiguous FP32 values to IEEE FP16 on device.
bool convert_f32_to_f16(const float* src_dev,
                        uint16_t* dst_dev,
                        uint32_t n,
                        void* stream,
                        std::string& err);

// Fused Split-K Hyper-Connection Read (2 kernels total instead of 5: eliminates gr_down_silu, gr_pre_gated_mix,
// and fixes hc.down's 16-block SM under-utilization -> 128 blocks!):
//   1. hc_down_splitk_fp8_batch: computes 8-way Split-K partial of down[256, 8192] @ xn[B, 8192] into `partial_dev` (size >= 8*B*256 floats).
//   2. hc_up_silu_mix_fp8_batch: reduces partial -> silu(x/4) -> up[8192, 256] -> mixed[B, 2048] = 0.25 * sum_c xn[B,c] * sigmoid(gate[B,c]).
// Requires 1 <= batch <= 8, down.rows == 256, down.cols == 8192, up.rows == 8192, up.cols == 256.
bool hc_read_fused_fp8_batch(const Fp8Matrix& down,
                             const Fp8Matrix& up,
                             const float* xn_dev,
                             float* partial_dev,
                             float* mixed_dev,
                             uint32_t batch,
                             void* stream,
                             std::string& err,
                             const uint16_t* block_inject_bf16 = nullptr,
                             float* inject_out_dev = nullptr);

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

// Large-Blackwell B=1 fused GDN output RMSNorm * sigmoid(z) + gdn_out Q6 GEMV +
// 4-stream HC post-residual write + next-layer per-stream RMSNorm in ONE 512-CTA launch (3 -> 1).
// Eliminates gdn_out_norm_gate_v2 + d_b_block_out_ round-trip + 4-CTA gr_post_residual_rmsnorm.
// tile_ss_scratch_dev needs rows floats (reuses free d_b_block_out_); retire_ctr_dev must be 0
// on entry and self-resets to 0 on exit (CUDA-graph-replay safe).
bool gemv_q6_gdn_out_norm_gate_res_b1(const Q6Matrix& w,
                                      const float* attn_dev,
                                      const float* z_dev,
                                      const float* gdn_gamma_dev,
                                      float* R_dev,
                                      const float* inject_dev,
                                      const float* next_gamma_dev,
                                      float* xn_out_dev,
                                      float* tile_ss_scratch_dev,
                                      uint32_t* retire_ctr_dev,
                                      float eps,
                                      void* stream,
                                      std::string& err);

// Large-Blackwell B=1 fused QSA o_proj Q6 GEMV + 4-stream HC post-residual write +
// next-layer per-stream RMSNorm in ONE 512-CTA launch (2 -> 1).
// Eliminates d_b_block_out_ round-trip + 4-CTA gr_post_residual_rmsnorm.
bool gemv_q6_post_residual_rmsnorm_b1(const Q6Matrix& w,
                                      const float* x_dev,
                                      float* R_dev,
                                      const float* inject_dev,
                                      const float* next_gamma_dev,
                                      float* xn_out_dev,
                                      float* tile_ss_scratch_dev,
                                      uint32_t* retire_ctr_dev,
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
// y[rows] = W_bf16[rows, cols] @ x[cols]
// Requires cols % 8 == 0.
bool gemv_bf16(const uint16_t* w_bf16_dev,
               const float* x_dev,
               float* y_dev,
               uint32_t rows,
               uint32_t cols,
               void* stream,
               std::string& err);

// Batched weight-reuse BF16 GEMV for 1 <= batch <= 8:
//   y[b, rows] = W_bf16[rows, cols] @ x[b, cols]
bool gemv_bf16_batch(const uint16_t* w_bf16_dev,
                     const float* x_dev,
                     float* y_dev,
                     uint32_t batch,
                     uint32_t rows,
                     uint32_t cols,
                     void* stream,
                     std::string& err);

// Non-atomic paired BF16 GEMV for dual small-row matrices (e.g. gdn_in_a + gdn_in_b [32, 2048] -> 64 CTAs):
//   y_a[b, rows] = w_a[rows, cols] @ x[b, cols]
//   y_b[b, rows] = w_b[rows, cols] @ x[b, cols]
// Eliminates cudaMemsetAsync + split-K atomics and halves launch overhead.
bool gemv_bf16_pair_batch(const uint16_t* w_a_bf16_dev,
                          const uint16_t* w_b_bf16_dev,
                          const float* x_dev,
                          float* y_a_dev,
                          float* y_b_dev,
                          uint32_t batch,
                          uint32_t rows,
                          uint32_t cols,
                          void* stream,
                          std::string& err);

// Wave 5B F2 (w5a-router-moe-pdl): fused BF16 router GEMV + top-8 softmax + device route plan
// (replaces gemv_bf16_batch + moe_router_top8_and_plan_batch for the BF16 lw.router_gate path).
// BF16 fused router is supported ONLY for 1 <= batch <= 8; the Q6 router (router_gate_q6) and
// wider batches stay on the legacy gemv path. Writes ids/weights in the standard separate layout
// (pack_weights_after_ids == false semantics -- callers needing the packed ids||weights layout
// keep the legacy kernel). done_cnt_dev is a persistent 4-byte zero-initialized device counter
// that the last CTA self-resets to 0 (100% CUDA-graph-replay safe, zero per-replay memset).
bool moe_router_bf16_top8_plan_batch(const uint16_t* router_gate_bf16_dev,
                                     const float* x_dev,
                                     float* logits_out_dev,
                                     int32_t* ids_dev,
                                     float* weights_dev,
                                     const int32_t* layer_expert_to_slot_dev,
                                     const uint8_t* cache_base,
                                     uint64_t slot_bytes,
                                     uint32_t batch,
                                     uint32_t* done_cnt_dev,
                                     const uint8_t** out_unique_slots_dev,
                                     uint32_t* out_unique_off_dev,
                                     uint32_t* out_unique_cnt_dev,
                                     uint32_t* out_pair_tok_dev,
                                     float* out_pair_w_dev,
                                     uint32_t* out_num_unique_hits_dev,
                                     void* stream,
                                     std::string& err);

// Dedicated large-Blackwell B=1 fused BF16 router GEMV + top-8 + device route plan:
// 256 CTAs x 128 threads (all 4 warps active on K=2048 -> 2x uint4/thread + streaming loads),
// 1-warp ballot route planner (0 SMEM atomics, self-resetting done_cnt, CUDA-graph-replay safe).
bool moe_router_bf16_top8_plan_b1(const uint16_t* router_gate_bf16_dev,
                                  const float* x_dev,
                                  float* logits_out_dev,
                                  int32_t* ids_dev,
                                  float* weights_dev,
                                  const int32_t* layer_expert_to_slot_dev,
                                  const uint8_t* cache_base,
                                  uint64_t slot_bytes,
                                  uint32_t* done_cnt_dev,
                                  const uint8_t** out_unique_slots_dev,
                                  uint32_t* out_unique_off_dev,
                                  uint32_t* out_unique_cnt_dev,
                                  uint32_t* out_pair_tok_dev,
                                  float* out_pair_w_dev,
                                  uint32_t* out_num_unique_hits_dev,
                                  void* stream,
                                  std::string& err);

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

// Fused Shared Expert for 1 <= batch <= 8: replaces 5 separate kernels (shared_gate, shared_up, swiglu,
// shared_down, shared_expert_gate) with 1 x->FP16 pre-convert (reusable by MoE!) + 2 zero-barrier TC kernels!
// Writes x_f16_dev [batch, hidden_size] (FP16), out_dev [batch, hidden_size], gate_scalar_dev [batch].
bool shared_expert_fused_fp8_batch(const Fp8Matrix& gate_w,
                                   const Fp8Matrix& up_w,
                                   const Fp8Matrix& down_w,
                                   const uint16_t* expert_gate_bf16,
                                   const float* x_dev,
                                   uint16_t* x_f16_dev,
                                   uint16_t* inter_f16_dev,
                                   float* out_dev,
                                   float* gate_scalar_dev,
                                   uint32_t batch,
                                   void* stream,
                                   std::string& err);

// Fused Block-32 MXFP8 Shared Expert for 1 <= batch <= 16:
//   W8A16 FP16 Tensor Core (mma.sync.aligned.m16n8k16) with per-32-K FP32 UE8M0 scaling
//   (zero activation quantization error, zero FP16 scale underflow, full sm_120a/121a/89/86 parity).
//   Supports dense_bf16 fallback when bf16_ref != nullptr.
// Writes x_f16_dev [batch, hidden_size] (FP16, reusable by MoE!), out_dev [batch, hidden_size], gate_scalar_dev [batch].
// inter_f16_dev needs >= batch * gate_w.rows * sizeof(uint16_t) bytes.
bool shared_expert_fused_mxfp8_batch(const MxFp8Matrix& gate_w,
                                     const MxFp8Matrix& up_w,
                                     const MxFp8Matrix& down_w,
                                     const uint16_t* expert_gate_bf16,
                                     const float* x_dev,
                                     uint16_t* x_f16_dev,
                                     uint16_t* inter_f16_dev,
                                     float* out_dev,
                                     float* gate_scalar_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     bool x_f16_ready = false);

// Phase 14A: Fused Blackwell NVFP4 Shared Expert (Gate+Up+SwiGLU + shared_expert_gate + x->FP16 + Down,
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

// Phase 14A: Fused Blackwell NVFP4 Hyper-Connection Read (4-way Split-K NVFP4 hc.down + block_inject,
// 2-tile 64-block NVFP4 hc.up + silu(x/4) + pre_gated_mix). Supports 1 <= batch <= 8, [256, 8192] & [8192, 256].
bool hc_read_fused_nvfp4_batch(const Nvfp4Matrix& down,
                               const Nvfp4Matrix& up,
                               const float* xn_dev,
                               float* partial_dev,
                               float* mixed_dev,
                               uint32_t batch,
                               void* stream,
                               std::string& err,
                               const uint16_t* block_inject_bf16 = nullptr,
                               float* inject_out_dev = nullptr);

// Returns true when Blackwell sm_100+/sm_120a native W4A4 FP4 Tensor Core prefill MoE is available & enabled
// (default enabled on sm_100+, toggleable via EXTENSA_PREFILL_FP4_TC=1/0).
bool prefill_fp4_tc_enabled();

// Minimum token multiplicity per expert routed to native W4A4 FP4 TC (wide-tile N=64/N=128 kernels).
uint32_t prefill_fp4_tc_min_cnt();

// Scratch bytes required for quantized NVFP4 activations of shape [n_rows, cols] (data + UE4M3 scales + FP32 row scales).
inline uint64_t nvfp4_act_scratch_bytes(uint32_t n_rows, uint32_t cols) {
    const uint64_t data_b = (static_cast<uint64_t>(n_rows) * (cols >> 1) + 255ull) & ~255ull;
    const uint64_t sc_b = (static_cast<uint64_t>(n_rows) * (cols >> 4) + 255ull) & ~255ull;
    const uint64_t rsc_b = (static_cast<uint64_t>(n_rows) * sizeof(float) + 255ull) & ~255ull;
    return data_b + sc_b + rsc_b;
}

// Grouped batched NVFP4 routed experts for B <= 32 tokens (prefill & DFlash2 verification):
// Reads each unique hit expert's weights ONCE across up to 8 routed tokens!
// When x_f16_dev != nullptr, uses zero-barrier direct-FP16 TC kernels (~275+ GB/s, 87% GDDR7 roof!).
// If x_f16_ready is true, skips converting x_dev -> x_f16_dev (reusing shared_expert_fused's x_f16!).
// When x_fp4_scratch_dev & inter_fp4_scratch_dev are supplied on Blackwell sm_120a with batch >= 1024
// (or force_fp4_tc = true), high-multiplicity experts (cnt >= 32) run on native mma.m16n8k64 NVFP4 Tensor Cores!
// With fixed_acc_dev ([batch * hidden * 2] floats, zeroed by the caller) the batched FP16/FP4 tensor-core kernels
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
                                 uint8_t* x_fp4_scratch_dev = nullptr,
                                 bool x_fp4_ready = false,
                                 uint8_t* inter_fp4_scratch_dev = nullptr,
                                 uint32_t wave_total_pairs = 0u,
                                 bool wave_has_small_cnt = true,
                                 bool force_fp4_tc = false,
                                 float* fixed_acc_dev = nullptr);

// out[i] += the exact fixed-point sum held in acc[2i], acc[2i + 1], for n (even) routed-MoE outputs.
bool moe_fixed_acc_add_f32(const float* acc_dev, float* out_dev, size_t n, void* stream, std::string& err);

// Epilogue descriptor for nvfp4_experts_batch_grouped_fused_epilogue:
// Fuses routed_sum + sigmoid(shared_gate) * shared_out + 4-stream HC post-residual write into R_dev,
// and (when next_gamma_dev != nullptr && xn_out_dev != nullptr) next-layer per-stream RMSNorm into xn_out_dev
// via a deterministic per-tile sum-of-squares scratch + self-resetting retirement counter (CUDA-graph safe).
// When pre_down_wait_event is non-null (e.g. ev_moe_join_ for forked shared_expert), stream waits on it
// right between gate_up_stream8 and down_stream8_fused so shared_expert still overlaps router + gate_up.
struct MoeDownFusedEpilogue {
    float* R_dev{nullptr};
    const float* shared_out_dev{nullptr};
    const float* shared_gate_dev{nullptr};
    const float* inject_dev{nullptr};
    const float* next_gamma_dev{nullptr};
    float* xn_out_dev{nullptr};
    float* tile_ss_scratch_dev{nullptr};
    uint32_t* retire_ctr_dev{nullptr};
    uint32_t hc{4u};
    float eps{1e-6f};
    void* pre_down_wait_event{nullptr};
    bool* pre_down_event_waited{nullptr};
};

// All-VRAM stream8 grouped NVFP4 routed experts with fused shared-expert + 4-stream HC residual write
// (+ optional next-layer per-stream RMSNorm) epilogue. Supports batch in [1..8], hc == 4, hidden/inter % 128 == 0.
bool nvfp4_experts_batch_grouped_fused_epilogue(const uint8_t* const* unique_slots_dev,
                                                const uint32_t* unique_off_dev,
                                                const uint32_t* unique_cnt_dev,
                                                uint32_t num_unique,
                                                const uint32_t* pair_tok_dev,
                                                const float* pair_w_dev,
                                                const float* x_dev,
                                                float* inter_dev,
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
                                                const MoeDownFusedEpilogue& epi,
                                                void* stream,
                                                std::string& err,
                                                uint16_t* x_f16_dev = nullptr,
                                                bool x_f16_ready = false,
                                                const uint32_t* num_unique_dev = nullptr,
                                                float gate_softcap = 0.0f,
                                                float up_softcap = 0.0f);

// sm_61 Pascal dp4a grouped NVFP4 routed experts: same contract as nvfp4_experts_batch_grouped
// using int8-unpacked E2M1 __dp4a kernels (separate entry so the FP16/FP4 TC path stays untouched).
// x_q8_scratch: batch*hidden q8 bytes; x_sc_scratch: batch*(hidden/32) scale floats;
// inter_q8: pairs*inter q8 bytes; inter_sc: pairs*(inter/16) scale floats.
bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    uint8_t* x_q8_scratch,
                                    float* x_sc_scratch,
                                    uint8_t* inter_q8,
                                    float* inter_sc,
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
                                    bool x_q8_ready = false,
                                    const uint32_t* num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f);

// Device-side exactness check of the dual-PRMT E2M1->int8 LUT: writes 32 int32 (16 codes x 2 words,
// each word = 4 bytes of the repeated code) so unit tests can assert every code maps to 2x magnitude.
bool fp4_i8_lut_sm61_check(int32_t* host_out32, void* stream, std::string& err);

// sm_61 INT8 scratch slab lifecycle: ensure_sm61_q8_scratch pre-allocates outside CUDA stream
// capture (call once at startup); reset_sm61_q8_scratch_state(false) must be called only after
// cudaDeviceReset succeeds (--idle-sleep) so bookkeeping stays intact if teardown fails and no
// CUDA call runs against a destroyed context after success.
bool ensure_sm61_q8_scratch(std::string& err);
void release_sm61_q8_scratch();
void reset_sm61_q8_scratch_state(bool free_device_mem = false);

// Dequantize a row slice [row_start, row_start + num_rows) of a Q6Matrix (standard, bitplane-repacked,
// or bf16_ref) to BF16 [num_rows, w.cols] on device.
bool dequant_q6_rows_to_bf16(const Q6Matrix& w,
                             uint32_t row_start,
                             uint32_t num_rows,
                             uint16_t* dst_bf16_dev,
                             void* stream,
                             std::string& err);

}  // namespace extensa::ops
