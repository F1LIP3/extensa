#pragma once

#include "extensa/models/mistral5/ops_wide_res.hpp"

#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {

inline constexpr uint32_t kDsaHeadDim = 256u;
inline constexpr uint32_t kDsaIdxHeadDim = 128u;
inline constexpr uint32_t kDsaDefaultTopK = 2048u;
inline constexpr uint32_t kDsaScoreRowsDefault = 256u;
inline constexpr uint32_t kDsaScoreRowsLongCtx = 64u;
inline constexpr uint64_t kDsaScoreRowsLongCtxThreshold = 32768ull;
inline constexpr float kDsaIdxNormEps = 1e-6f;
inline constexpr float kDsaIdxAmaxFloor = 1e-10f;
inline constexpr float kDsaKvAmaxFloor = 0.0f;
inline constexpr float kDsaDefaultSoftmaxScale = 0.0625f;  // 1 / sqrt(256)

// Recommended indexer score batch rows to keep scores_ L2-resident (<= 32 MiB at 128K).
inline constexpr uint32_t dsa_recommended_score_rows(uint64_t max_ctx) {
    return (max_ctx > kDsaScoreRowsLongCtxThreshold) ? kDsaScoreRowsLongCtx : kDsaScoreRowsDefault;
}

// Exact 132-byte Indexer K row: [K_e4m3(128) | f32_pow2_scale].
struct alignas(4) DsaIdxKRow {
    uint8_t k_fp8[kDsaIdxHeadDim];
    float scale;
};
static_assert(sizeof(DsaIdxKRow) == 132u, "DsaIdxKRow must be exact 132 B/tok");

// Exact 528-byte fp8_ds_mla KV row: [K0(128)|K1(128)|V0(128)|V1(128)|4*f32_pow2].
struct alignas(16) DsaFp8KvRow {
    uint8_t k0[128];
    uint8_t k1[128];
    uint8_t v0[128];
    uint8_t v1[128];
    float s_k0;
    float s_k1;
    float s_v0;
    float s_v1;
};
static_assert(sizeof(DsaFp8KvRow) == 528u, "DsaFp8KvRow must be exact 528 B/tok");

// Aligned split sub-page FP8 KV payload (exact 512 B codes + separate 16 B scales = 528 B/tok).
// Inside each layer slice of `page_tokens` rows:
//   [0 .. page_tokens * 512)                     : DsaFp8KvCodes[page_tokens] (128B/512B aligned!)
//   [page_tokens * 512 .. page_tokens * 528)     : DsaFp8KvScales[page_tokens] (16B aligned, L2-compact!)
// Cuts random PCIe UVA gather overfetch on host-mapped KV pages by ~15% with 0.000 KLD change.
struct alignas(16) DsaFp8KvCodes {
    uint8_t k0[128];
    uint8_t k1[128];
    uint8_t v0[128];
    uint8_t v1[128];
};
static_assert(sizeof(DsaFp8KvCodes) == 512u, "DsaFp8KvCodes must be exact 512 B/tok");

struct alignas(16) DsaFp8KvScales {
    float s_k0;
    float s_k1;
    float s_v0;
    float s_v1;
};
static_assert(sizeof(DsaFp8KvScales) == 16u, "DsaFp8KvScales must be exact 16 B/tok");

// Exact 1,024-byte BF16 KV row (required for mtp.dsa.fp8_kv_cache = false and prefill gather workspace).
struct alignas(16) DsaBf16KvRow {
    uint16_t k[kDsaHeadDim];
    uint16_t v[kDsaHeadDim];
};
static_assert(sizeof(DsaBf16KvRow) == 1024u, "DsaBf16KvRow must be exact 1024 B/tok");

enum class DsaKvFormat : uint8_t {
    Fp8_528 = 0,        // 528 B/tok interleaved fp8_ds_mla (DsaFp8KvRow)
    Bf16_1024 = 1,      // 1024 B/tok BF16 (MTP or prefill gather workspace)
    Fp8_528_Split = 2,  // 512 B codes + 16 B scales split sub-page (DsaFp8KvCodes + DsaFp8KvScales)
};

// Contiguous or paged view over 132 B/tok Indexer K cache with 64-bit offsets (supports 1M context).
struct DsaIdxKvView {
    uint8_t* contiguous = nullptr;        // if pages == nullptr: [max_seq * 132 B]
    uint8_t* const* pages = nullptr;      // if non-null: page table [num_pages]
    uint64_t layer_stride_bytes = 0;      // byte stride between layers inside each page
    uint32_t layer_idx = 0;
    uint32_t page_shift = 6;              // log2(page_tokens), e.g. 6 -> 64 tokens/page
    uint32_t page_mask = 63;              // (1u << page_shift) - 1
};

// Contiguous or paged view over main DSA KV cache (528 B FP8, 512+16 split FP8, or 1024 B BF16) with 64-bit offsets.
struct DsaKvView {
    uint8_t* contiguous = nullptr;        // if pages == nullptr: [max_seq * row_bytes]
    uint8_t* const* pages = nullptr;      // if non-null: page table [num_pages]
    uint64_t layer_stride_bytes = 0;      // byte stride between layers inside each page
    uint32_t layer_idx = 0;
    uint32_t page_shift = 6;
    uint32_t page_mask = 63;
    DsaKvFormat format = DsaKvFormat::Fp8_528;
    // For Fp8_528_Split contiguous views: byte offset from `contiguous` to the DsaFp8KvScales[] array
    // (= max_seq * 512). Ignored for paged views, where scales start at `(1ull << page_shift) * 512ull`.
    uint64_t split_scale_offset_bytes = 0;
    // Set true when any referenced KV page lives in cudaHostAllocMapped host RAM (disables PCIe-stalling cp.async).
    bool has_host_pages = false;
};

// Standard LayerNorm with weight AND bias (mean-subtracted, NOT RMSNorm!) for indexer q_input_norm(x).
// Supports BF16 or FP32 input and optional fused per-32 MXFP8 activation quantization (for MXFP8 wq_b).
bool dsa_layernorm(const void* x_dev,
                   bool x_is_bf16,
                   const float* gamma_f32_dev,
                   const float* beta_f32_dev,
                   uint16_t* out_bf16_dev,
                   float* out_f32_dev,
                   uint32_t dim,
                   uint32_t batch,
                   float eps,
                   void* stream,
                   std::string& err,
                   WideResFp8QuantOut fp8_out = {});

// Exact FP32-accumulated indexer weights_proj: w_raw[b, h] = dot(W_weights[h], x[b]) in FP32.
// Eliminates BF16 batch-size drift on the narrow [H_idx, dim] projection (H_idx = 4 Nano / 8 Flash).
bool dsa_indexer_weights_proj_f32(const void* x_dev,
                                  bool x_is_bf16,
                                  const uint16_t* w_bf16_dev,
                                  float* w_raw_f32_dev,
                                  uint32_t dim,
                                  uint32_t h_idx,
                                  uint32_t batch,
                                  void* stream,
                                  std::string& err);

// Append raw indexer keys k_raw [batch, 128] (BF16 or FP32) at positions [base_pos .. base_pos + batch - 1]:
//   1. LayerNorm with bias (k_norm_weight, k_norm_bias, eps = 1e-6)
//   2. Upward power-of-two FP8 E4M3 quantization (block 128, amax_floor = 1e-10)
//   3. Store exact 132 B/tok DsaIdxKRow into idx_kv.
// ALWAYS called even when seq_len <= topk so historical keys are ready once context exceeds topk!
bool dsa_indexer_append_k(const void* k_raw_dev,
                          bool k_is_bf16,
                          const float* k_norm_weight_f32_dev,
                          const float* k_norm_bias_f32_dev,
                          DsaIdxKvView idx_kv,
                          uint64_t base_pos,
                          uint32_t batch,
                          float eps,
                          void* stream,
                          std::string& err,
                          const int32_t* base_pos_dev = nullptr);

// Prepare indexer queries q_raw [batch, H_idx, 128] (BF16 or FP32) and FP32 w_raw [batch, H_idx]:
//   1. Upward power-of-two FP8 E4M3 quantization per head (block 128, amax_floor = 1e-10) -> q_fp8_dev
//   2. Fold Q scale into head weights: w_tilde[b, h] = w_raw[b, h] * s(q[b, h]) * rsqrt(128 * H_idx)
bool dsa_indexer_prep_q(const void* q_raw_dev,
                        bool q_is_bf16,
                        const float* w_raw_f32_dev,
                        uint8_t* q_fp8_dev,
                        float* w_tilde_f32_dev,
                        uint32_t h_idx,
                        uint32_t batch,
                        void* stream,
                        std::string& err);

// Direct H_idx=4 (Nano) / 8 (Flash) FP8 Lightning Indexer scoring (NO 32-head padding!):
//   I_{t, s} = s(k_idx_s) * sum_{h=0..H_idx-1} w_tilde_{t,h} * ReLU(dot(q_fp8_{t,h}, k_fp8_s))
// Skips any token t where seq_len = base_pos + t + 1 <= topk.
// Writes scores_f32_dev [batch, scores_stride] (scores_stride >= base_pos + batch, 64-bit indexed).
bool dsa_indexer_score_fp8(const uint8_t* q_fp8_dev,
                           const float* w_tilde_f32_dev,
                           DsaIdxKvView idx_kv,
                           float* scores_f32_dev,
                           uint64_t scores_stride,
                           uint64_t base_pos,
                           uint32_t batch,
                           uint32_t h_idx,
                           uint32_t topk,
                           void* stream,
                           std::string& err);

// Deterministic (score, ~idx) tie-breaking top-K causal selector + logical-position ascending sort.
// For each token t where seq_len = base_pos + t + 1 > topk:
//   Selects exact top-K indices from [0, seq_len) (higher score wins; lower index breaks ties)
//   and writes them in strictly ascending logical-position order into out_indices_dev [t * topk ..].
// Skips any token t where seq_len <= topk.
bool dsa_indexer_topk_select(const float* scores_f32_dev,
                             uint64_t scores_stride,
                             int32_t* out_indices_dev,
                             uint64_t base_pos,
                             uint32_t batch,
                             uint32_t topk,
                             void* stream,
                             std::string& err);

// Same selection for one row of seq_len scores, spread over many CTAs. Worth it for long contexts.
// Uses 2-launch bit-exact GVR Top-K when EXTENSA_M5_DSA_TC_PREFILL is enabled (default=1 on sm_120a).
uint64_t dsa_select_tiled_workspace_bytes(uint64_t max_seq);
bool dsa_indexer_topk_select_tiled(const float* scores_f32_dev,
                                   int32_t* out_indices_dev,
                                   uint64_t seq_len,
                                   uint32_t topk,
                                   void* ws_dev,
                                   void* stream,
                                   std::string& err);

// Explicit 2-launch bit-exact GVR Top-K workspace size for up to `max_rows` concurrent rows.
uint64_t dsa_gvr_workspace_bytes(uint32_t max_rows);

// Optional init-time pre-allocator for the 64-row per-device GVR scratch buffer (~1.0 MiB).
// Call ONCE during engine init (before any concurrent routing/MoE kernels run) if callers rely on
// dsa_indexer_topk_select / dsa_indexer_topk_gvr with ws_dev == nullptr. Hot paths NEVER call cudaMalloc.
bool dsa_gvr_init_scratch(std::string& err);

// Explicit 2-launch bit-exact GVR Top-K causal selector + logical-position ascending sort.
// Pass a pre-allocated ws_dev (>= dsa_gvr_workspace_bytes(min(batch, 64))) from the engine workspace
// arena, or pass nullptr after calling dsa_gvr_init_scratch() at init. If ws_dev == nullptr and no
// init-time scratch was pre-allocated, cleanly falls back to single-CTA radix with zero cudaMalloc.
bool dsa_indexer_topk_gvr(const float* scores_f32_dev,
                          uint64_t scores_stride,
                          int32_t* out_indices_dev,
                          uint64_t base_pos,
                          uint32_t batch,
                          uint32_t topk,
                          void* ws_dev,
                          void* stream,
                          std::string& err);

// Append main DSA K, V [batch, 256] (BF16 or FP32) at positions [base_pos .. base_pos + batch - 1]
// into either 528 B/tok fp8_ds_mla (amax_floor = 0.0) or 1024 B/tok BF16 KV cache.
bool dsa_kv_append(const void* k_in_dev,
                   const void* v_in_dev,
                   bool kv_in_is_bf16,
                   DsaKvView kv,
                   uint64_t base_pos,
                   uint32_t batch,
                   void* stream,
                   std::string& err,
                   const int32_t* base_pos_dev = nullptr);

// Dequantize [0 .. num_rows - 1] rows of 528 B FP8 KV cache into a contiguous 1024 B BF16 workspace
// (used by prefill BF16 gather crossover when batch * 256 > max_seq).
bool dsa_kv_dequant_fp8_to_bf16(DsaKvView fp8_kv,
                                DsaBf16KvRow* bf16_ws_dev,
                                uint64_t num_rows,
                                void* stream,
                                std::string& err);

// Incremental dequantize of [start_row .. start_row + num_rows - 1] rows of 528 B FP8 KV into bf16_ws_dev.
bool dsa_kv_dequant_fp8_to_bf16_range(DsaKvView fp8_kv,
                                      DsaBf16KvRow* bf16_ws_dev,
                                      uint64_t start_row,
                                      uint64_t num_rows,
                                      void* stream,
                                      std::string& err);

// Bit-exact 0-ULP gather of [start_row .. start_row + num_rows - 1] rows from any FP8 KV view
// (contiguous or paged, interleaved Fp8_528 or split Fp8_528_Split, VRAM or host-mapped) into
// a contiguous VRAM Fp8_528_Split view (`dst_split_view`, has_host_pages == false).
// Enforces overflow-safe start_row + num_rows validation against explicit dst_cap_rows and src_cap_rows.
bool dsa_kv_gather_fp8_to_split_range(DsaKvView src_fp8_kv,
                                      DsaKvView dst_split_view,
                                      uint64_t start_row,
                                      uint64_t num_rows,
                                      uint64_t dst_cap_rows,
                                      uint64_t src_cap_rows,
                                      void* stream,
                                      std::string& err);

// Required split-K workspace bytes for dsa_mqa_decode with given (batch, h_q, num_splits).
inline constexpr uint64_t dsa_decode_splitk_workspace_bytes(uint32_t batch,
                                                            uint32_t h_q,
                                                            uint32_t num_splits) {
    if (num_splits <= 1u) return 0ull;
    const uint64_t n = static_cast<uint64_t>(batch) * num_splits * h_q;
    const uint64_t o_bytes = ((n * kDsaHeadDim * sizeof(float)) + 255ull) & ~255ull;
    const uint64_t ml_bytes = ((n * sizeof(float)) + 255ull) & ~255ull;
    return o_bytes + 2ull * ml_bytes;
}

// Sparse/Dense MQA Decode (supports both 528 B FP8 KV with factored pow2 scales AND 1024 B BF16 KV,
// plus optional low-batch split-K over topk=2048 or dense seq_len <= topk).
//   - Q: [batch, h_q, 256] (BF16 if q_is_bf16 else FP32)
//   - selected_indices: optional [batch, topk] int32 (used for token t iff seq_len > topk; dense causal if <= topk or nullptr)
//   - out: [batch, h_q, 256] (BF16 if out_is_bf16 else FP32)
//   - splitk_ws_dev: optional workspace of size >= dsa_decode_splitk_workspace_bytes(batch, h_q, num_splits)
//   - num_splits: 0 = auto (uses split-K if splitk_ws_dev != nullptr and batch <= 8), 1 = single-pass, >1 = forced splits.
bool dsa_mqa_decode(const void* q_dev,
                    bool q_is_bf16,
                    DsaKvView kv,
                    const int32_t* selected_indices_dev,
                    void* out_dev,
                    bool out_is_bf16,
                    uint64_t base_pos,
                    uint32_t batch,
                    uint32_t h_q,
                    uint32_t topk,
                    float softmax_scale,
                    void* splitk_ws_dev,
                    uint32_t num_splits,
                    void* stream,
                    std::string& err,
                    const int32_t* base_pos_dev = nullptr);

// Sparse/Dense MQA Prefill — Direct-FP8 sparse gather path (factors 4 pow2 scales out of 128-wide dots).
// Also supports BF16 KV if kv.format == Bf16_1024.
bool dsa_mqa_prefill_fp8_direct(const void* q_dev,
                                bool q_is_bf16,
                                DsaKvView kv,
                                const int32_t* selected_indices_dev,
                                void* out_dev,
                                bool out_is_bf16,
                                uint64_t base_pos,
                                uint32_t batch,
                                uint32_t h_q,
                                uint32_t topk,
                                float softmax_scale,
                                void* stream,
                                std::string& err);

// Sparse/Dense MQA Prefill — BF16 Tensor Core path (sm_80+ mma.m16n8k16.bf16; clean FP32 fallback on sm_61/75).
// Operates directly on a BF16 KV view (either native MTP BF16 KV or a dequantized FP8->BF16 gather workspace).
bool dsa_mqa_prefill_bf16(const void* q_dev,
                          bool q_is_bf16,
                          DsaKvView bf16_kv,
                          const int32_t* selected_indices_dev,
                          void* out_dev,
                          bool out_is_bf16,
                          uint64_t base_pos,
                          uint32_t batch,
                          uint32_t h_q,
                          uint32_t topk,
                          float softmax_scale,
                          void* stream,
                          std::string& err);

// Sparse/Dense MQA Prefill — Direct FP8-KV Tensor-Core path (sm_80+: reads 528 B/tok FP8 KV directly
// via cp.async.cg + lossless FP8->FP16 unpack + ldmatrix.trans FP16-TC MMA, avoiding BF16 workspace spill).
bool dsa_mqa_prefill_fp8_tc(const void* q_dev,
                            bool q_is_bf16,
                            DsaKvView fp8_kv,
                            const int32_t* selected_indices_dev,
                            void* out_dev,
                            bool out_is_bf16,
                            uint64_t base_pos,
                            uint32_t batch,
                            uint32_t h_q,
                            uint32_t topk,
                            float softmax_scale,
                            void* stream,
                            std::string& err);

// Unified prefill dispatcher: uses direct FP8-KV Tensor-Core path when EXTENSA_M5_DSA_TC_PREFILL is enabled
// (default=1 on sm_120a), else falls back to BF16 gather crossover or direct-FP8 sparse gather.
bool dsa_mqa_prefill(const void* q_dev,
                     bool q_is_bf16,
                     DsaKvView kv,
                     const int32_t* selected_indices_dev,
                     void* out_dev,
                     bool out_is_bf16,
                     uint64_t base_pos,
                     uint32_t batch,
                     uint32_t h_q,
                     uint32_t topk,
                     float softmax_scale,
                     DsaBf16KvRow* bf16_ws_dev,
                     void* stream,
                     std::string& err);

}  // namespace extensa::models::mistral5::kernels
