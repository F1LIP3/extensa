#include "engine_prefill_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"

#include "engine_internal.hpp"

namespace extensa::models::qwen4_moe {

namespace kernels::qsa_internal {
decltype(qsa_prefill_i8_tc_window) qsa_prefill_i8_tc_compact_window;
}

namespace {

// HC prefill tile width on >= 64 MiB L2 GPUs (1024-tok working set ~41 MiB stays L2-resident;
// 2048-tok spilled 64 MiB L2 by +36-49 ms on pp32K).
constexpr uint32_t kHcBigTile = 1024u;

}  // namespace

namespace {

// INT8-KV prefill attention: dedicated 2Q/CTA tensor-core kernel on sm_80+ (16+ token windows), otherwise the
// generic decode split-KV path (sm_61/sm_75, INT4 KV, tiny tails).
bool qsa_prefill_attn_i8_window(const float* q_dev, const int8_t* k_cache_i8_dev, const uint16_t* k_scales_f16_dev,
                                const int8_t* v_cache_i8_dev, const uint16_t* v_scales_f16_dev,
                                const float* q_full_dev, float* out_dev, int32_t base_pos, uint32_t batch,
                                uint32_t h_q, uint32_t h_kv, uint32_t head_dim, void* stream, std::string& err,
                                const int32_t* selected_cells_batch, int32_t budget, kernels::QsaKvView kv,
                                float* split_scratch_dev, uint32_t branch_split, uint32_t split_scratch_floats) {
    if (branch_split == 0u && batch >= 16u && kernels::qsa_prefill_i8_tc_window_supported(h_q, h_kv, head_dim, kv)) {
        return kernels::qsa_prefill_i8_tc_window(q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev,
                                                 v_scales_f16_dev, q_full_dev, out_dev, base_pos, batch, h_q, h_kv,
                                                 head_dim, stream, err, selected_cells_batch, budget, kv);
    }
    return kernels::qsa_gqa_decode_i8_gated_window(q_dev, k_cache_i8_dev, k_scales_f16_dev, v_cache_i8_dev,
                                                   v_scales_f16_dev, q_full_dev, out_dev, base_pos, batch, h_q, h_kv,
                                                   head_dim, stream, err, selected_cells_batch, budget, kv,
                                                   split_scratch_dev, branch_split, split_scratch_floats);
}

// C++20 zero-overhead hook for Phase 13A NVMe cold-KV staging: compiles cleanly standalone on feat/p13b
// and binds directly to Qwen4Engine::has_nvme_spilled_kv() / stage_nvme_kv_pages() when merged with feat/p13a.
template <typename EngineT>
inline bool maybe_stage_nvme_kv_pages(EngineT* self,
                                      uint32_t qsa_layer,
                                      const int32_t* d_cells,
                                      uint32_t count,
                                      bool compact_blocks,
                                      uint32_t max_token_pos,
                                      std::string& err) {
    if constexpr (requires(EngineT& e) {
                      { e.has_nvme_spilled_kv() } -> std::convertible_to<bool>;
                      { e.stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err) } -> std::convertible_to<bool>;
                  }) {
        if (self->has_nvme_spilled_kv()) {
            return self->stage_nvme_kv_pages(qsa_layer, d_cells, count, compact_blocks, max_token_pos, err);
        }
    }
    return true;
}

}  // namespace

void Qwen4Engine::PrefillChunk::configure_dense() {
    const bool dense_bf16_ref = (engine.shared_.w->layers[0].shared_gate.bf16_ref != nullptr);
    use_fp8_tc = !pf_f32 && !dense_bf16_ref && engine.dev_.blas.fp8_tc_supported() && ops::prefill_fp8_tc_enabled();
    use_l2_discard = !pf_f32 && ops::prefill_l2_discard_enabled();

    large_tiles = use_fp8_tc && batch > 256u && has_large_prefill_l2();
    use_qmma = use_fp8_tc && (engine.dev_.blas.cc() >= 120);
}

bool Qwen4Engine::PrefillChunk::run_hc_tiled(const HyperConnWeights& hc, bool has_inject,
                                           bool post_res_from_block_out, uint16_t* mixed_bf16_out,
                                           uint8_t* mixed_fp8_out, float* mixed_scales_out,
                                           bool write_mixed_f32) {
    if (pf_f32) {
        float* w_down = ws.d_w_f32_primary;                                                      // 8 MiB
        float* w_up = ws.d_w_f32_primary + static_cast<size_t>(S::kHcLowRank) * S::kHcStreamDim; // 8 MiB
        if (!engine.dev_.blas.dequant_q6_to_f32(hc.down, w_down, engine.dev_.stream, err)) return false;
        if (!engine.dev_.blas.dequant_fp8_to_f32(hc.up, w_up, engine.dev_.stream, err)) return false;
        if (has_inject) {
            if (!engine.dev_.blas.convert_bf16_to_f32(hc.block_inject, ws.d_w_small_f32, S::kHcCount * S::kHcStreamDim, engine.dev_.stream, err))
                return false;
        }
        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            float* R_tile = ws.d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
            if (post_res_from_block_out) {
                if (!kernels::gr_post_residual_rmsnorm(R_tile,
                                                       ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                       ws.d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                                       hc.hc_norm, ws.d_t_xn, S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err, tc))
                    return false;
            } else {
                if (!kernels::rmsnorm_per_stream(R_tile, hc.hc_norm, ws.d_t_xn, S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err, tc))
                    return false;
            }
            if (!engine.dev_.blas.gemm_f32_raw(w_down, ws.d_t_xn, ws.d_t_hc_lo, tc, S::kHcLowRank, S::kHcStreamDim, engine.dev_.stream, err))
                return false;
            if (has_inject) {
                if (!engine.dev_.blas.gemm_f32_raw(ws.d_w_small_f32, ws.d_t_xn, ws.d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                        tc, S::kHcCount, S::kHcStreamDim, engine.dev_.stream, err))
                    return false;
            }
            if (!kernels::gr_down_silu(ws.d_t_hc_lo, tc * S::kHcLowRank, S::kHcCount, engine.dev_.stream, err)) return false;
            if (!engine.dev_.blas.gemm_f32_raw(w_up, ws.d_t_hc_lo, ws.d_t_hc_gate, tc, S::kHcStreamDim, S::kHcLowRank, engine.dev_.stream, err))
                return false;
            if (!kernels::gr_pre_gated_mix(ws.d_t_xn, ws.d_t_hc_gate,
                                           ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                           S::kHiddenSize, S::kHcCount, engine.dev_.stream, err, tc))
                return false;
        }
        return true;
    }
    auto* d_t_hc_gate_bf16 = reinterpret_cast<uint16_t*>(ws.d_t_hc_gate);
    if (use_fp8_tc) {
        // Phase 7C: L2-resident fused FP8-E4M3 Tensor Core HC prefill:
        // - Dequant hc.down Q6 -> 2 MiB FP8 ONCE; reuse hc.up.data directly (ZERO weight dequant!)
        // - Single fused gr_rmsnorm_fp8_inject emits L2-compact xn_bf16 (4 MiB) + x_fp8 (2 MiB) + block_inject
        //   in ONE read of R (working set ~14 MiB << 32 MiB L2; cuts ~100 GB DRAM traffic + 2 launches/tile!)
        auto* w_base = reinterpret_cast<uint8_t*>(ws.d_w_bf16_primary);
        uint8_t* w_down_fp8 = w_base;                                         // 2 MiB (256 x 8192)
        uint8_t* d_hc_x_fp8 = w_base + (2ull << 20);                          // 2 MiB (256 x 8192)
        auto* d_hc_x_sc = reinterpret_cast<float*>(w_base + (4ull << 20));    // 1 KiB
        uint8_t* d_hc_lo_fp8 = w_base + (4ull << 20) + 4096ull;               // 64 KiB (256 x 256)
        auto* d_hc_lo_sc = reinterpret_cast<float*>(w_base + (4ull << 20) + 69632ull);  // 1 KiB
        auto* d_t_xn_bf16 = reinterpret_cast<uint16_t*>(ws.d_t_xn);              // 4 MiB (256 x 8192 BF16)
        float* d_hc_lo_f32 = ws.d_t_hc_lo;
        uint16_t* d_hc_gate_bf16 = d_t_hc_gate_bf16;
        // The up projection can overwrite x once down has consumed it. Keep xn in extra
        // and the small live operands in the idle 256-row FP32 normalization buffer.
        if (large_tiles) {
            constexpr size_t n_lo = kHcBigTile * S::kHcLowRank;
            constexpr size_t w_bytes = S::kHcLowRank * S::kHcStreamDim;
            static_assert(kHcBigTile * S::kHcStreamDim * sizeof(uint16_t) <= (32ull << 20));
            static_assert(w_bytes + n_lo * (sizeof(float) + 1u) + 2u * kHcBigTile * sizeof(float)
                          <= PrefillMegaBatchPlan::kDenseTile * S::kHcStreamDim * sizeof(float));
            w_down_fp8 = reinterpret_cast<uint8_t*>(ws.d_t_xn);
            d_hc_lo_f32 = reinterpret_cast<float*>(w_down_fp8 + w_bytes);
            d_hc_lo_fp8 = reinterpret_cast<uint8_t*>(d_hc_lo_f32 + n_lo);
            d_hc_lo_sc = reinterpret_cast<float*>(d_hc_lo_fp8 + n_lo);
            d_hc_x_sc = d_hc_lo_sc + kHcBigTile;
            d_hc_x_fp8 = w_base;
            d_hc_gate_bf16 = ws.d_w_bf16_primary;
            d_t_xn_bf16 = ws.d_w_bf16_extra;
        }
        if (!engine.dev_.blas.dequant_q6_to_fp8(hc.down, w_down_fp8, engine.dev_.stream, err)) return false;

        const uint32_t T_hc = large_tiles ? kHcBigTile : std::min<uint32_t>(ws.T, 256u);
        for (uint32_t off = 0; off < batch; off += T_hc) {
            const uint32_t tc = std::min<uint32_t>(T_hc, batch - off);
            float* R_tile = ws.d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
            float* inj_tile = ws.d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount;
            if (!kernels::gr_rmsnorm_fp8_inject(
                    R_tile,
                    post_res_from_block_out ? (ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                    post_res_from_block_out ? inj_tile : nullptr,
                    hc.hc_norm, d_t_xn_bf16, d_hc_x_fp8, d_hc_x_sc,
                    has_inject ? hc.block_inject : nullptr,
                    has_inject ? inj_tile : nullptr,
                    S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err, tc,
                    /*streaming_r=*/true))
                return false;
            if (!engine.dev_.blas.gemm_fp8_raw(w_down_fp8, hc.down.row_scales, d_hc_x_fp8, d_hc_x_sc, d_hc_lo_f32,
                                    tc, S::kHcLowRank, S::kHcStreamDim, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                return false;
            if (!engine.dev_.blas.silu_scale_quantize_f32_to_fp8(d_hc_lo_f32, d_hc_lo_fp8, d_hc_lo_sc,
                                                      tc, S::kHcLowRank, 1.0f / static_cast<float>(S::kHcCount), engine.dev_.stream, err))
                return false;
            if (!dense_fp8(hc.up.data, hc.up.row_scales, d_hc_lo_fp8, d_hc_lo_sc, d_hc_gate_bf16,
                           tc, S::kHcStreamDim, S::kHcLowRank, 1.0f, engine.dev_.stream, err))
                return false;
            if ((mixed_fp8_out != nullptr || !write_mixed_f32)) {
                if (!kernels::gr_pre_gated_mix_bf16_xn_gate_quant(
                        d_t_xn_bf16, d_hc_gate_bf16,
                        write_mixed_f32 ? (ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                        mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                        mixed_fp8_out ? (mixed_fp8_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr,
                        mixed_scales_out ? (mixed_scales_out + off) : nullptr,
                        S::kHiddenSize, S::kHcCount, engine.dev_.stream, err, tc))
                    return false;
            } else {
                if (!kernels::gr_pre_gated_mix_bf16_xn_gate(
                        d_t_xn_bf16, d_hc_gate_bf16,
                        ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                        S::kHiddenSize, S::kHcCount, engine.dev_.stream, err, tc,
                        mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr))
                    return false;
            }
        }
        return true;
    }

    // Phase 2 BF16 HC fallback path (sm_86 / EXTENSA_PREFILL_FP8_TC=0 / EXTENSA_DENSE_BF16=1)
    uint16_t* w_down = ws.d_w_bf16_primary;
    uint16_t* w_up = ws.d_w_bf16_primary + static_cast<size_t>(S::kHcLowRank) * S::kHcStreamDim;
    if (!engine.dev_.blas.dequant_q6_to_bf16(hc.down, w_down, engine.dev_.stream, err)) return false;
    if (!engine.dev_.blas.dequant_fp8_to_bf16(hc.up, w_up, engine.dev_.stream, err)) return false;

    const uint32_t T_hc = std::min<uint32_t>(ws.T, 128u);
    for (uint32_t off = 0; off < batch; off += T_hc) {
        const uint32_t tc = std::min<uint32_t>(T_hc, batch - off);
        float* R_tile = ws.d_m_R + static_cast<size_t>(off) * S::kHcStreamDim;
        if (post_res_from_block_out) {
            if (!kernels::gr_post_residual_rmsnorm(R_tile,
                                                   ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                                   ws.d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                                   hc.hc_norm, ws.d_t_xn, S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err, tc,
                                                   ws.d_t_x_bf16))
                return false;
        } else {
            if (!kernels::rmsnorm_per_stream(R_tile, hc.hc_norm, ws.d_t_xn, S::kHiddenSize, S::kHcCount, eps, engine.dev_.stream, err, tc,
                                             ws.d_t_x_bf16))
                return false;
        }
        if (!engine.dev_.blas.gemm_bf16_raw(w_down, ws.d_t_x_bf16, ws.d_t_hc_lo, tc, S::kHcLowRank, S::kHcStreamDim, engine.dev_.stream, err)) return false;
        if (has_inject) {
            if (!engine.dev_.blas.gemm_bf16_raw(hc.block_inject, ws.d_t_x_bf16, ws.d_m_hc_inject + static_cast<size_t>(off) * S::kHcCount,
                                     tc, S::kHcCount, S::kHcStreamDim, engine.dev_.stream, err))
                return false;
        }
        if (!kernels::gr_down_silu_to_bf16(ws.d_t_hc_lo, ws.d_t_x_bf16, tc * S::kHcLowRank, S::kHcCount, engine.dev_.stream, err))
            return false;
        if (!engine.dev_.blas.gemm_bf16_raw_to_bf16(w_up, ws.d_t_x_bf16, d_t_hc_gate_bf16, tc, S::kHcStreamDim, S::kHcLowRank, engine.dev_.stream, err))
            return false;
        if (!kernels::gr_pre_gated_mix_bf16_gate(
                ws.d_t_xn, d_t_hc_gate_bf16,
                ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                S::kHiddenSize, S::kHcCount, engine.dev_.stream, err, tc,
                mixed_bf16_out ? (mixed_bf16_out + static_cast<size_t>(off) * S::kHiddenSize) : nullptr))
            return false;
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::run_attention(uint32_t l, const LayerWeights& lw) {
    // Attn HC Read (fuses previous layer's MLP HC Write on 38 layers l=1..38 + Phase 14C fused FP8/BF16 output!)
    const auto thc0 = pf_t0();
    const bool attn_fp8_prequant = use_fp8_tc;
    const size_t attn_fp8_bytes = (static_cast<size_t>(batch) * S::kHiddenSize + 255ull) & ~255ull;
    uint8_t* d_m_attn_fp8 = attn_fp8_prequant ? reinterpret_cast<uint8_t*>(ws.d_m_shared_out) : nullptr;
    auto* d_m_attn_sc = attn_fp8_prequant ? reinterpret_cast<float*>(d_m_attn_fp8 + attn_fp8_bytes) : nullptr;
    const bool need_attn_f32 =
        !attn_fp8_prequant || (engine.shared_.drafter && l > 0u && ws.keep_taps > 0u && engine.shared_.drafter->tap_slot(l - 1u) >= 0);
    uint16_t* attn_mixed_bf16 =
        ((!pf_f32 && !use_fp8_tc) || (attn_fp8_prequant && !lw.is_qsa)) ? ws.d_m_mixed_bf16 : nullptr;
    if (!run_hc_tiled(lw.attn_hc, /*has_inject=*/true, /*post_res_from_block_out=*/pending_mlp_post_res,
                      attn_mixed_bf16, d_m_attn_fp8, d_m_attn_sc, need_attn_f32))
        return fail();
    pending_mlp_post_res = false;
    pf_add(thc0, pf_hc_ms);

    // DFlash2 learned HC mixed-input taps (only last sliding_window tokens!)
    if (engine.shared_.drafter && l > 0 && ws.keep_taps > 0) {
        const int slot = engine.shared_.drafter->tap_slot(l - 1u);
        if (slot >= 0) {
            if (!engine.shared_.drafter->record_tap_mixed_to(ws.d_m_mixed + static_cast<size_t>(tap_start) * S::kHiddenSize,
                                               ws.d_m_taps, ws.keep_taps, static_cast<uint32_t>(slot), engine.dev_.stream, err))
                return fail();
        }
    }

    if (lw.is_qsa) return run_qsa(lw, attn_fp8_prequant, d_m_attn_fp8, d_m_attn_sc);
    return run_gdn(lw, attn_fp8_prequant, d_m_attn_fp8, d_m_attn_sc);
}

bool Qwen4Engine::PrefillChunk::run_gdn(const LayerWeights& lw, bool attn_fp8_prequant,
                                       uint8_t* d_m_attn_fp8, float* d_m_attn_sc) {
    const auto tg0 = pf_t0();
    // Alias Chunk-64 WY GDN prefill scratch onto idle 16 MiB d_m_moe_inter (needs <= 9.0 MiB for T<=256; 0 extra VRAM!).
    EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(ws.T, S::kGdnValHeads) <=
                   static_cast<uint64_t>(kMaxWavePairs) * S::kMoeInter * sizeof(uint16_t));
    if (pf_f32) {
        float* w_qkv_f32 = ws.d_w_f32_primary;                                                     // 64 MiB
        float* w_z_f32 = ws.d_w_f32_extra;                                                         // 32 MiB
        float* w_out_f32 = ws.d_w_f32_extra + static_cast<size_t>(S::kGdnValDim) * S::kHiddenSize; // 32 MiB
        float* w_in_a_f32 = ws.d_w_small_f32;
        float* w_in_b_f32 = ws.d_w_small_f32 + static_cast<size_t>(S::kGdnValHeads) * S::kHiddenSize;
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.gdn_qkv, w_qkv_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.gdn_z, w_z_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.gdn_out, w_out_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.convert_bf16_to_f32(lw.gdn_in_a, w_in_a_f32, S::kGdnValHeads * S::kHiddenSize, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.convert_bf16_to_f32(lw.gdn_in_b, w_in_b_f32, S::kGdnValHeads * S::kHiddenSize, engine.dev_.stream, err)) return fail();
        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            const float* mx_f32 = ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
            if (!engine.dev_.blas.gemm_f32_raw(w_qkv_f32, mx_f32, ws.d_t_tmp8192, tc, S::kGdnQkvDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_z_f32, mx_f32, ws.d_t_tmp4096, tc, S::kGdnValDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_in_a_f32, mx_f32, ws.d_t_small_a, tc, S::kGdnValHeads, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_in_b_f32, mx_f32, ws.d_t_small_b, tc, S::kGdnValHeads, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!kernels::gdn_conv_silu_prefill_par(engine.seq_.d_gdn_conv_hist[gdn_idx], ws.d_t_tmp8192, lw.gdn_conv1d, ws.d_t_xn,
                                                    tc, S::kGdnQkvDim, engine.dev_.stream, err))
                return fail();
            if (!kernels::gdn_preprocess_window(ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                ws.d_t_small_a, ws.d_t_small_b, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, engine.dev_.stream, err))
                return fail();
            if (engine.shared_.gdn_state_fp16) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                       ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b, ws.d_t_tmp4096,
                                                       tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                       engine.dev_.stream, err, ws.d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                       /*raw_out_scratch_dev=*/ws.d_t_tmp8192))
                    return fail();
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                   ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b, ws.d_t_tmp4096,
                                                   tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                   engine.dev_.stream, err, ws.d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true))
                    return fail();
            }
            if (!engine.dev_.blas.gemm_f32_raw(w_out_f32, ws.d_t_tmp4096, ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                    tc, S::kHiddenSize, S::kGdnValDim, engine.dev_.stream, err))
                return fail();
        }
    } else if (use_fp8_tc) {
        // All 3 FP8 weights fit in 32 MiB d_w_bf16_primary, freeing ALL 32 MiB d_w_bf16_extra for 512-token super-tiles!
        auto* wp = reinterpret_cast<uint8_t*>(ws.d_w_bf16_primary);
        uint8_t* w_qkv = wp;                                                              // 16 MiB (8192 x 2048)
        uint8_t* w_z = wp + (16ull << 20);                                                //  8 MiB (4096 x 2048)
        uint8_t* w_out = wp + (24ull << 20);                                              //  8 MiB (2048 x 4096)
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.gdn_qkv, w_qkv, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.gdn_z, w_z, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.gdn_out, w_out, engine.dev_.stream, err)) return fail();

        auto* ex = reinterpret_cast<uint8_t*>(ws.d_w_bf16_extra);
        // Phase 8B: 1024-token FP16 super-tile cuts GDN FP8 weight reloads 2x (17 -> 9 waves @ 8.4K)
        // AND halves post-conv QKV + raw_out DRAM traffic at ZERO extra VRAM!
        //   d_w_bf16_extra (32 MiB):
        //     0.00..2.00 MiB: d_mx_fp8       (1024 x 2048 FP8)
        //     2.00..2.26 MiB: d_mx_sc, d_in_a, d_in_b
        //     2.50..6.50 MiB: d_out_in_fp8   (1024 x 4096 FP8)
        //     6.50..6.51 MiB: d_out_in_sc
        //     6.75..14.75MiB: d_z_super_bf16 (1024 x 4096 BF16)
        //    15.00..19.00MiB: d_mx_bf16      (1024 x 2048 BF16; dead after gdn_in_a/b)
        //    15.00..31.00MiB: d_qkv_conv_f16 (1024 x 8192 FP16; aliases dead d_mx_bf16!)
        //   d_m_moe_inter (16 MiB, idle during GDN):
        //     Phase 1: 0..16 MiB = d_qkv_super_bf16 (1024 x 8192 BF16; dead after conv!)
        //     Phase 2: 0..5 MiB  = d_wy_scratch (V3 needs 4.75 MiB @ 1024)
        //              5..13 MiB = d_gdn_raw_f16 (1024 x 4096 FP16)
        // The FP32 mix is dead after the drafter tap: FP8 and BF16 inputs
        // live in shared_out and mixed_16. Reuse 32 MiB for QKV, then
        // [0,16) for WY and [16,32) for raw output. Keep Z in moe_inter
        // and use all of extra for conv, then reuse it for out quantization.
        constexpr uint64_t kWideQkv = 2048ull * S::kGdnQkvDim * sizeof(uint16_t);
        constexpr uint64_t kWideVal = 2048ull * S::kGdnValDim * sizeof(uint16_t);
        const bool wide_gdn = large_tiles && attn_fp8_prequant &&
            ws.mixed_bytes >= kWideQkv &&
            ws.weight_extra_bytes >= kWideQkv &&
            ws.moe_inter_bytes >= kWideVal &&
            kernels::gdn_wy_prefill_scratch_bytes(2048u, S::kGdnValHeads) <= kWideQkv - kWideVal;
        const uint32_t kGdnSuper = wide_gdn ? 2048u : 1024u;
        uint8_t* d_mx_fp8 = ex;                                                            //  2.00 MiB
        auto* d_mx_sc = reinterpret_cast<float*>(ex + (2ull << 20));                       //  4 KiB
        auto* d_in_a = reinterpret_cast<float*>(ex + (2ull << 20) + 4096ull);              // 128 KiB
        auto* d_in_b = reinterpret_cast<float*>(ex + (2ull << 20) + 135168ull);            // 128 KiB
        uint8_t* d_out_in_fp8 = ex + (2560ull << 10);                                      //  4.00 MiB @ 2.50M
        auto* d_out_in_sc = reinterpret_cast<float*>(ex + (6656ull << 10));                //  4 KiB    @ 6.50M
        auto* d_z_super_bf16 = reinterpret_cast<uint16_t*>(ex + (6912ull << 10));          //  8.00 MiB @ 6.75M
        auto* d_mx_bf16 = reinterpret_cast<uint16_t*>(ex + (15ull << 20));                 //  4.00 MiB @ 15.0M
        auto* d_qkv_conv_f16 = reinterpret_cast<uint16_t*>(ex + (15ull << 20));            // 16.00 MiB @ 15.0M
        auto* d_moe_u8 = reinterpret_cast<uint8_t*>(ws.d_m_moe_inter);
        auto* d_qkv_super_bf16 = reinterpret_cast<uint16_t*>(d_moe_u8);                    // 16.00 MiB
        uint8_t* d_wy_scratch_super = d_moe_u8;                                            //  5.00 MiB (<= 4.75M)
        auto* d_gdn_raw_f16 = reinterpret_cast<uint16_t*>(d_moe_u8 + (5ull << 20));        //  8.00 MiB @ 5.0M
        if (wide_gdn) {
            EXTENSA_ASSERT(ws.T * S::kIdxProjOut >= kGdnSuper * S::kGdnValHeads &&
                           ws.T * S::kQsaKvDim >= kGdnSuper * S::kGdnValHeads);
            d_in_a = ws.d_t_tmp512;
            d_in_b = ws.d_t_tmp512_b;
            d_z_super_bf16 = reinterpret_cast<uint16_t*>(d_moe_u8);
            d_qkv_super_bf16 = reinterpret_cast<uint16_t*>(ws.d_m_mixed);
            d_qkv_conv_f16 = ws.d_w_bf16_extra;
            d_wy_scratch_super = reinterpret_cast<uint8_t*>(ws.d_m_mixed);
            d_gdn_raw_f16 = reinterpret_cast<uint16_t*>(d_wy_scratch_super + kWideQkv - kWideVal);
            d_out_in_fp8 = ex;
            d_out_in_sc = reinterpret_cast<float*>(ex + kWideVal / 2);
        }
        EXTENSA_ASSERT(kernels::gdn_wy_prefill_scratch_bytes(kGdnSuper, S::kGdnValHeads) <=
                       (wide_gdn ? kWideQkv - kWideVal : (5ull << 20)));
        EXTENSA_ASSERT(static_cast<uint64_t>(kGdnSuper) * S::kGdnQkvDim * sizeof(uint16_t) <=
                       (wide_gdn ? ws.mixed_bytes : ws.moe_inter_bytes));

        for (uint32_t off = 0u; off < batch; off += kGdnSuper) {
            const uint32_t sc = std::min<uint32_t>(kGdnSuper, batch - off);
            const uint8_t* cur_mx_fp8 = d_mx_fp8;
            const float* cur_mx_sc = d_mx_sc;
            const uint16_t* cur_mx_bf16 = d_mx_bf16;
            if (attn_fp8_prequant) {
                cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                cur_mx_sc = d_m_attn_sc + off;
                cur_mx_bf16 = ws.d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
            } else {
                if (!engine.dev_.blas.quantize_f32_to_fp8_and_bf16(ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                        d_mx_fp8, d_mx_sc, d_mx_bf16, sc, S::kHiddenSize, engine.dev_.stream, err))
                    return fail();
            }
            if (!dense_fp8(w_qkv, lw.gdn_qkv.row_scales, cur_mx_fp8, cur_mx_sc, d_qkv_super_bf16,
                           sc, S::kGdnQkvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                return fail();
            if (!dense_fp8(w_z, lw.gdn_z.row_scales, cur_mx_fp8, cur_mx_sc, d_z_super_bf16,
                           sc, S::kGdnValDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(lw.gdn_in_a, cur_mx_bf16, d_in_a, sc, S::kGdnValHeads, S::kHiddenSize, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(lw.gdn_in_b, cur_mx_bf16, d_in_b, sc, S::kGdnValHeads, S::kHiddenSize, engine.dev_.stream, err))
                return fail();

            if (sc >= 16u) {
                if (!kernels::gdn_conv_silu_prefill_par_bf16in_f16out(engine.seq_.d_gdn_conv_hist[gdn_idx], d_qkv_super_bf16,
                                                                      lw.gdn_conv1d, d_qkv_conv_f16, sc, S::kGdnQkvDim,
                                                                      engine.dev_.stream, err))
                    return fail();
                if (!kernels::gdn_wy_prefill_f16io(engine.seq_.d_gdn_state[gdn_idx], engine.shared_.gdn_state_fp16,
                                                   d_qkv_conv_f16, d_in_a, d_in_b,
                                                   lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                   d_wy_scratch_super, d_gdn_raw_f16,
                                                   sc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads,
                                                   eps, engine.dev_.stream, err, /*write_state=*/true))
                    return fail();
                if (!kernels::gdn_out_norm_gate_f16in_bf16z_to_fp8(d_gdn_raw_f16, d_z_super_bf16, lw.gdn_norm,
                                                                   d_out_in_fp8, d_out_in_sc,
                                                                   S::kGdnValHeads, S::kGdnHeadDim, eps, engine.dev_.stream, err, sc))
                    return fail();
            } else {
                if (!kernels::gdn_conv_silu_prefill_par_bf16in(engine.seq_.d_gdn_conv_hist[gdn_idx], d_qkv_super_bf16,
                                                               lw.gdn_conv1d, ws.d_t_xn, sc, S::kGdnQkvDim, engine.dev_.stream, err))
                    return fail();
                if (!kernels::gdn_preprocess_window(ws.d_t_xn, d_in_a, d_in_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                    d_in_a, d_in_b, sc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, engine.dev_.stream, err))
                    return fail();
                if (engine.shared_.gdn_state_fp16) {
                    if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                           ws.d_t_xn, d_in_a, d_in_b, ws.d_t_tmp8192,
                                                           sc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                           engine.dev_.stream, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, eps, /*write_state=*/true))
                        return fail();
                } else {
                    if (!kernels::gdn_recurrent_window(static_cast<float*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                       ws.d_t_xn, d_in_a, d_in_b, ws.d_t_tmp8192,
                                                       sc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                       engine.dev_.stream, err, /*z_dev=*/nullptr, /*gamma_dev=*/nullptr, eps, /*write_state=*/true))
                        return fail();
                }
                if (!kernels::gdn_out_norm_gate_bf16z_to_fp8(ws.d_t_tmp8192, d_z_super_bf16, lw.gdn_norm,
                                                             d_out_in_fp8, d_out_in_sc,
                                                             S::kGdnValHeads, S::kGdnHeadDim, eps, engine.dev_.stream, err, sc))
                    return fail();
            }
            if (!dense_fp8(w_out, lw.gdn_out.row_scales, d_out_in_fp8, d_out_in_sc,
                           ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                           sc, S::kHiddenSize, S::kGdnValDim, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                return fail();
        }
    } else {
        uint16_t* w_qkv = ws.d_w_bf16_primary;                                            // 32 MiB (8192 x 2048)
        uint16_t* w_z = ws.d_w_bf16_extra;                                                 // 16 MiB (4096 x 2048)
        uint16_t* w_out = ws.d_w_bf16_extra + static_cast<size_t>(S::kGdnValDim) * S::kHiddenSize;  // 16 MiB (2048 x 4096)
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.gdn_qkv, w_qkv, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.gdn_z, w_z, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.gdn_out, w_out, engine.dev_.stream, err)) return fail();

        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            const uint16_t* mx_bf16 = ws.d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
            if (!engine.dev_.blas.gemm_bf16_raw(w_qkv, mx_bf16, ws.d_t_tmp8192, tc, S::kGdnQkvDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_z, mx_bf16, ws.d_t_tmp4096, tc, S::kGdnValDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(lw.gdn_in_a, mx_bf16, ws.d_t_small_a, tc, S::kGdnValHeads, S::kHiddenSize, engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(lw.gdn_in_b, mx_bf16, ws.d_t_small_b, tc, S::kGdnValHeads, S::kHiddenSize, engine.dev_.stream, err))
                return fail();
            if (!kernels::gdn_conv_silu_prefill_par(engine.seq_.d_gdn_conv_hist[gdn_idx], ws.d_t_tmp8192, lw.gdn_conv1d, ws.d_t_xn,
                                                    tc, S::kGdnQkvDim, engine.dev_.stream, err))
                return fail();
            if (tc >= 16u) {
                if (engine.shared_.gdn_state_fp16) {
                    if (!kernels::gdn_wy_prefill_f16(static_cast<uint16_t*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                     ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b,
                                                     lw.gdn_dt_bias, lw.gdn_a_negexp, ws.d_t_tmp4096,
                                                     ws.d_m_moe_inter, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                     S::kGdnKeyHeads, S::kGdnValHeads, engine.dev_.stream, err,
                                                     ws.d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                     /*raw_out_scratch_dev=*/ws.d_t_tmp8192))
                        return fail();
                } else {
                    if (!kernels::gdn_wy_prefill(static_cast<float*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                 ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b,
                                                 lw.gdn_dt_bias, lw.gdn_a_negexp, ws.d_t_tmp4096,
                                                 ws.d_m_moe_inter, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                 S::kGdnKeyHeads, S::kGdnValHeads, engine.dev_.stream, err,
                                                 ws.d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                 /*raw_out_scratch_dev=*/ws.d_t_tmp8192))
                        return fail();
                }
            } else {
                if (!kernels::gdn_preprocess_window(ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                                    ws.d_t_small_a, ws.d_t_small_b, tc, S::kGdnQkvDim, S::kGdnKeyDim,
                                                    S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim, eps, engine.dev_.stream, err))
                    return fail();
                if (engine.shared_.gdn_state_fp16) {
                    if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                           ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b, ws.d_t_tmp4096,
                                                           tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                           engine.dev_.stream, err, ws.d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true,
                                                           /*raw_out_scratch_dev=*/ws.d_t_tmp8192))
                        return fail();
                } else {
                    if (!kernels::gdn_recurrent_window(static_cast<float*>(engine.seq_.d_gdn_state[gdn_idx]),
                                                       ws.d_t_xn, ws.d_t_small_a, ws.d_t_small_b, ws.d_t_tmp4096,
                                                       tc, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads,
                                                       engine.dev_.stream, err, ws.d_t_tmp4096, lw.gdn_norm, eps, /*write_state=*/true))
                        return fail();
                }
            }
            if (!engine.dev_.blas.convert_f32_to_bf16(ws.d_t_tmp4096, ws.d_t_x_bf16, tc * S::kGdnValDim, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_out, ws.d_t_x_bf16, ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                     tc, S::kHiddenSize, S::kGdnValDim, engine.dev_.stream, err))
                return fail();
        }
    }
    pf_add(tg0, pf_gdn_ms);
    ++gdn_idx;
    return true;
}

bool Qwen4Engine::PrefillChunk::run_qsa(const LayerWeights& lw, bool attn_fp8_prequant,
                                       uint8_t* d_m_attn_fp8, float* d_m_attn_sc) {
    const auto tq0 = pf_t0();
    if (pf_f32) {
        float* w_q_f32 = ws.d_w_f32_primary;                                                                 // 64 MiB
        float* w_o_f32 = ws.d_w_f32_extra;                                                                   // 32 MiB
        float* w_k_f32 = w_o_f32 + static_cast<size_t>(S::kHiddenSize) * (S::kQsaQHeads * S::kQsaHeadDim); // 4 MiB
        float* w_v_f32 = w_k_f32 + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                    // 4 MiB
        float* w_idx_f32 = w_v_f32 + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                  // 5 MiB (total 45 MiB <= 64 MiB!)
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.qsa_q, w_q_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.qsa_o, w_o_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.qsa_k, w_k_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.qsa_v, w_v_f32, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_f32(lw.idx_qk, w_idx_f32, engine.dev_.stream, err)) return fail();

        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            const int32_t cur_base = base_pos + static_cast<int32_t>(off);
            const float* mx_f32 = ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize;
            if (!engine.dev_.blas.gemm_f32_raw(w_q_f32, mx_f32, ws.d_t_tmp8192, tc, lw.qsa_q.rows, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_k_f32, mx_f32, ws.d_t_tmp512_c, tc, S::kQsaKvDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_v_f32, mx_f32, ws.d_t_tmp512_b, tc, S::kQsaKvDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_f32_raw(w_idx_f32, mx_f32, ws.d_t_tmp512, tc, S::kIdxProjOut, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            const auto kv = engine.kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8_window(ws.d_t_tmp8192, ws.d_t_tmp512_c, ws.d_t_tmp512_b,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, ws.d_t_hc_gate,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, engine.shared_.w->config.rope_theta,
                                                      engine.dev_.stream, err, kv, 0u, engine.seq_.rope_delta, d_mrope_pos3d_all))
                return fail();
            if (!kernels::qsa_indexer_append_k_window(ws.d_t_tmp512, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, engine.seq_.d_idx_tail[qsa_idx], nullptr,
                                                      cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, engine.shared_.w->config.rope_theta, nullptr, 0, 0, engine.dev_.stream, err, kv,
                                                      0u, nullptr, engine.seq_.rope_delta, d_mrope_pos3d_all))
                return fail();
            const uint32_t pf_split_floats = ws.T * S::kHcStreamDim;
            if (cur_base + static_cast<int32_t>(tc) <= budget) {
                if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, nullptr, 0u, false,
                                               static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                    return fail();
                if (!qsa_prefill_attn_i8_window(ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                             ws.d_t_tmp8192, ws.d_t_tmp4096,
                                                             cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, engine.dev_.stream, err, nullptr, 0, kv,
                                                             ws.d_t_xn, 0u, pf_split_floats))
                    return fail();
            } else {
                const uint32_t isub_cap = std::max<uint32_t>(1u, ws.idx_score_rows);
                for (uint32_t isub = 0u; isub < tc; isub += isub_cap) {
                    const uint32_t ic = std::min<uint32_t>(isub_cap, tc - isub);
                    if (!kernels::qsa_indexer_select_window(
                            ws.d_t_tmp512 + static_cast<size_t>(isub) * S::kIdxProjOut, S::kIdxProjOut,
                            lw.idx_q_ln, nullptr, ws.d_t_idx_scores, ws.sparse_scores_stride,
                            ws.d_t_idx_cells + static_cast<size_t>(isub) * static_cast<uint32_t>(budget),
                            cur_base + static_cast<int32_t>(isub), ic, budget,
                            S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                            eps, engine.shared_.w->config.rope_theta, engine.dev_.stream, err, kv,
                            0u, engine.seq_.rope_delta, d_mrope_pos3d_all,
                            /*scores_full_batch=*/true, /*compact_blocks=*/false, ws.d_t_xn))
                        return fail();
                }
                if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, ws.d_t_idx_cells, tc * static_cast<uint32_t>(budget),
                                               false, static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                    return fail();
                if (!qsa_prefill_attn_i8_window(ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                             ws.d_t_tmp8192, ws.d_t_tmp4096,
                                                             cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, engine.dev_.stream, err,
                                                             ws.d_t_idx_cells, budget, kv,
                                                             ws.d_t_xn, 0u, pf_split_floats))
                    return fail();
            }
            if (!engine.dev_.blas.gemm_f32_raw(w_o_f32, ws.d_t_tmp4096, ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                    tc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, engine.dev_.stream, err))
                return fail();
        }
    } else if (use_fp8_tc) {
        EXTENSA_ASSERT(lw.qsa_q.rows <= S::kHcStreamDim);
        // All 5 QSA FP8 weights (27.25 MiB) fit in 32 MiB d_w_bf16_primary, freeing d_w_bf16_extra for 512-token super-tiles!
        auto* wp = reinterpret_cast<uint8_t*>(ws.d_w_bf16_primary);
        uint8_t* w_q = wp;                                                                // 16 MiB (8192 x 2048)
        uint8_t* w_o = wp + (16ull << 20);                                                //  8 MiB (2048 x 4096)
        uint8_t* w_k = wp + (24ull << 20);                                                //  1 MiB ( 512 x 2048)
        uint8_t* w_v = wp + (25ull << 20);                                                //  1 MiB ( 512 x 2048)
        uint8_t* w_idx = wp + (26ull << 20);                                              // 1.25 MiB (640 x 2048)
        const auto ts_deq = pf_t0();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.qsa_q, w_q, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.qsa_o, w_o, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.qsa_k, w_k, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.qsa_v, w_v, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_fp8(lw.idx_qk, w_idx, engine.dev_.stream, err)) return fail();
        qsa_sub_add(ts_deq, qsa_sub_deq_ms);

        auto* ex = reinterpret_cast<uint8_t*>(ws.d_w_bf16_extra);
        const auto kv = engine.kv_view(qsa_idx);
        // Q includes the output gate (8192 columns). Move it into the dead
        // FP32 mix and leave the compact indexer's entire 11 MiB slice intact.
        const uint64_t wide_q_bytes = 1024ull * S::kQsaQProjOut *
            (kv.q4_kv ? sizeof(uint16_t) : sizeof(float));
        const bool wide_qsa = large_tiles && attn_fp8_prequant &&
            ws.mixed_bytes >= wide_q_bytes &&
            ws.weight_extra_bytes >= (32ull << 20) &&
            ws.moe_inter_bytes >= (4ull << 20) + 1024 * sizeof(float) &&
            ws.T * 4u >= 1024u;
        const uint32_t kQsaSuper = wide_qsa ? 1024u : 512u;
        if (kv.q4_kv) {
            // Phase 8A: L2-compact BF16 Q/gate + pre-quantized FP8 Q + BF16 attn out + 512-tok batched 16x64 indexer!
            // Total active layout: 21.00 MiB <= 32 MiB, leaving 11.00 MiB for 512-tok indexer scores (0 extra n_borrow!).
            uint8_t* d_mx_fp8 = ex;                                                       //  1.00 MiB (512 x 2048)
            auto* d_mx_sc = reinterpret_cast<float*>(ex + (1ull << 20));                  //  2 KiB
            auto* d_q_super_bf16 = reinterpret_cast<uint16_t*>(ex + (1ull << 20) + (256ull << 10));  // 8.00 MiB
            auto* d_k_super = reinterpret_cast<float*>(ex + (9ull << 20) + (256ull << 10));          // 1.00 MiB
            auto* d_v_super = reinterpret_cast<float*>(ex + (10ull << 20) + (256ull << 10));         // 1.00 MiB
            auto* d_idx_super = reinterpret_cast<float*>(ex + (11ull << 20) + (256ull << 10));       // 1.25 MiB
            uint8_t* d_q_fp8_super = ex + (12ull << 20) + (512ull << 10);                            // 2.00 MiB
            auto* d_q_sc_super = reinterpret_cast<float*>(ex + (14ull << 20) + (512ull << 10));      // 32 KiB
            auto* d_o_bf16_super = reinterpret_cast<uint16_t*>(ex + (14ull << 20) + (768ull << 10)); // 4.00 MiB
            uint8_t* d_o_in_fp8 = ex + (18ull << 20) + (768ull << 10);                               // 2.00 MiB
            auto* d_o_in_sc = reinterpret_cast<float*>(ex + (20ull << 20) + (768ull << 10));         // 2 KiB
            auto* d_idx_scores_extra = reinterpret_cast<float*>(ex + (21ull << 20));                 // 11.00 MiB
            constexpr uint64_t kIdxScoresExtraBytes = 11ull << 20;
            if (wide_qsa) {
                d_q_super_bf16 = reinterpret_cast<uint16_t*>(ws.d_m_mixed);
                d_k_super = reinterpret_cast<float*>(ex);                       // 0..2 MiB
                d_v_super = reinterpret_cast<float*>(ex + (2ull << 20));       // 2..4
                d_idx_super = reinterpret_cast<float*>(ex + (4ull << 20));     // 4..6.5
                d_q_fp8_super = ex + (7ull << 20);                             // 7..11
                d_q_sc_super = reinterpret_cast<float*>(ex + (11ull << 20));   // 11..11.0625
                d_o_bf16_super = reinterpret_cast<uint16_t*>(ex + (12ull << 20)); // 12..20
                d_o_in_fp8 = reinterpret_cast<uint8_t*>(ws.d_m_moe_inter);
                d_o_in_sc = reinterpret_cast<float*>(d_o_in_fp8 + (4ull << 20));
            }

            for (uint32_t off = 0u; off < batch; off += kQsaSuper) {
                const uint32_t sc = std::min<uint32_t>(kQsaSuper, batch - off);
                const int32_t cur_base = base_pos + static_cast<int32_t>(off);

                const auto ts_proj = pf_t0();
                const uint8_t* cur_mx_fp8 = d_mx_fp8;
                const float* cur_mx_sc = d_mx_sc;
                if (attn_fp8_prequant) {
                    cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                    cur_mx_sc = d_m_attn_sc + off;
                } else {
                    if (!engine.dev_.blas.quantize_f32_to_fp8_rowwise(ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                           d_mx_fp8, d_mx_sc, sc, S::kHiddenSize, engine.dev_.stream, err))
                        return fail();
                }
                if (!dense_fp8(w_q, lw.qsa_q.row_scales, cur_mx_fp8, cur_mx_sc, d_q_super_bf16,
                               sc, lw.qsa_q.rows, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha,
                               engine.dev_.stream, err))
                    return fail();
                if (!engine.dev_.blas.gemm_fp8_raw(w_k, lw.qsa_k.row_scales, cur_mx_fp8, cur_mx_sc, d_k_super,
                                        sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                if (!engine.dev_.blas.gemm_fp8_raw(w_v, lw.qsa_v.row_scales, cur_mx_fp8, cur_mx_sc, d_v_super,
                                        sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                if (!engine.dev_.blas.gemm_fp8_raw(w_idx, lw.idx_qk.row_scales, cur_mx_fp8, cur_mx_sc, d_idx_super,
                                        sc, S::kIdxProjOut, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                qsa_sub_add(ts_proj, qsa_sub_proj_ms);

                const auto ts_kv = pf_t0();
                if (!kernels::qsa_prep_qkv_rope_bf16q_fp8_window(
                        d_q_super_bf16, d_k_super, d_v_super, lw.qsa_q_norm, lw.qsa_k_norm,
                        d_q_fp8_super, d_q_sc_super, nullptr, nullptr, nullptr, nullptr,
                        cur_base, sc, S::kQsaQHeads, S::kQsaKvHeads,
                        S::kQsaHeadDim, S::kQsaRopeDim, eps, engine.shared_.w->config.rope_theta,
                        engine.dev_.stream, err, kv, engine.seq_.rope_delta, d_mrope_pos3d_all))
                    return fail();
                if (!kernels::qsa_indexer_append_k_window(
                        d_idx_super, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                        lw.idx_k_ln, engine.seq_.d_idx_tail[qsa_idx], nullptr,
                        cur_base, sc, S::kIdxHeadDim, S::kQsaRopeDim,
                        eps, engine.shared_.w->config.rope_theta, nullptr, 0, 0, engine.dev_.stream, err, kv,
                        0u, nullptr, engine.seq_.rope_delta, d_mrope_pos3d_all))
                    return fail();
                qsa_sub_add(ts_kv, qsa_sub_kv_ms);

                if (cur_base + static_cast<int32_t>(sc) <= budget) {
                    const auto ts_att = pf_t0();
                    if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, nullptr, 0u, false,
                                                   static_cast<uint32_t>(cur_base + static_cast<int32_t>(sc) - 1), err))
                        return fail();
                    if (!kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                            d_q_fp8_super, d_q_sc_super, nullptr, nullptr, nullptr, nullptr,
                            d_q_super_bf16, d_o_bf16_super, cur_base, sc,
                            S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim,
                            engine.dev_.stream, err, nullptr, 0, kv, true))
                        return fail();
                    qsa_sub_add(ts_att, qsa_sub_attn_dense_ms);
                } else {
                    EXTENSA_ASSERT(ws.need_sparse_qsa && ws.d_t_idx_cells != nullptr && ws.sparse_scores_stride > 0u);
                    const uint32_t blk_stride = static_cast<uint32_t>(budget) >> 2;
                    EXTENSA_ASSERT(static_cast<uint64_t>(sc) * blk_stride <=
                                   static_cast<uint64_t>(ws.T) * static_cast<uint32_t>(budget));
                    const uint32_t extra_rows =
                        static_cast<uint32_t>(kIdxScoresExtraBytes / (static_cast<uint64_t>(ws.sparse_scores_stride) * sizeof(float)));
                    const uint32_t aligned_rows = extra_rows & (extra_rows >= 32u ? ~31u : ~15u);
                    const bool use_extra = extra_rows >= sc || aligned_rows >= ws.idx_score_rows;
                    float* idx_scores_buf = use_extra ? d_idx_scores_extra : ws.d_t_idx_scores;
                    const uint32_t idx_chunk_cap = std::max<uint32_t>(
                        1u, (extra_rows >= sc) ? sc : (use_extra ? aligned_rows : ws.idx_score_rows));
                    for (uint32_t isub = 0u; isub < sc; isub += idx_chunk_cap) {
                        const uint32_t ic = std::min<uint32_t>(idx_chunk_cap, sc - isub);
                        const int32_t ibase = cur_base + static_cast<int32_t>(isub);
                        const auto ts_is = pf_t0();
                        if (!kernels::qsa_indexer_score_fp8_prefill(
                                d_idx_super + static_cast<size_t>(isub) * S::kIdxProjOut, S::kIdxProjOut,
                                lw.idx_q_ln, idx_scores_buf, ws.sparse_scores_stride, ibase, ic, budget,
                                S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                eps, engine.shared_.w->config.rope_theta, engine.dev_.stream, err, kv, engine.seq_.rope_delta, d_mrope_pos3d_all))
                            return fail();
                        qsa_sub_add(ts_is, qsa_sub_idx_score_ms);

                        const auto ts_it = pf_t0();
                        if (!kernels::qsa_indexer_topk_prefill(
                                idx_scores_buf, ws.sparse_scores_stride,
                                ws.d_t_idx_cells + static_cast<size_t>(isub) * blk_stride,
                                ibase, ic, budget, /*compact_blocks=*/true, engine.dev_.stream, err, ws.d_t_xn))
                            return fail();
                        qsa_sub_add(ts_it, qsa_sub_idx_topk_ms);
                    }

                    const auto ts_att = pf_t0();
                    if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, ws.d_t_idx_cells, sc * blk_stride,
                                                   /*compact_blocks=*/true,
                                                   static_cast<uint32_t>(cur_base + static_cast<int32_t>(sc) - 1), err))
                        return fail();
                    if (!kernels::qsa_prefill_i4_tc_fp8q_bf16_window(
                            d_q_fp8_super, d_q_sc_super, nullptr, nullptr, nullptr, nullptr,
                            d_q_super_bf16, d_o_bf16_super, cur_base, sc,
                            S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim,
                            engine.dev_.stream, err, ws.d_t_idx_cells, budget, kv, /*compact_blocks=*/true))
                        return fail();
                    qsa_sub_add(ts_att, qsa_sub_attn_sparse_ms);
                }

                const auto ts_out = pf_t0();
                if (!engine.dev_.blas.quantize_bf16_to_fp8_rowwise(d_o_bf16_super, d_o_in_fp8, d_o_in_sc,
                                                        sc, S::kQsaQHeads * S::kQsaHeadDim, engine.dev_.stream, err))
                    return fail();
                if (!dense_fp8(w_o, lw.qsa_o.row_scales, d_o_in_fp8, d_o_in_sc,
                               ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                               sc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, ops::BlasContext::kQ6Fp8Alpha,
                               engine.dev_.stream, err))
                    return fail();
                qsa_sub_add(ts_out, qsa_sub_out_ms);
            }
        } else {
            uint8_t* d_mx_fp8 = ex;                                                           //  1 MiB (512 x 2048)
            auto* d_mx_sc = reinterpret_cast<float*>(ex + (1ull << 20));                      //  2 KiB
            auto* d_q_super = reinterpret_cast<float*>(ex + (2ull << 20));                    // 16 MiB (512 x 8192)
            auto* d_k_super = reinterpret_cast<float*>(ex + (18ull << 20));                   //  1 MiB (512 x 512)
            auto* d_v_super = reinterpret_cast<float*>(ex + (19ull << 20));                   //  1 MiB (512 x 512)
            auto* d_idx_super = reinterpret_cast<float*>(ex + (20ull << 20));                 // 1.25 MiB (512 x 640)
            uint8_t* d_o_in_fp8 = ex + (22ull << 20);                                         //  2 MiB (512 x 4096)
            auto* d_o_in_sc = reinterpret_cast<float*>(ex + (24ull << 20));                   //  2 KiB -> 24.01 MiB <= 32 MiB

            if (wide_qsa) {
                d_q_super = ws.d_m_mixed;
                d_k_super = reinterpret_cast<float*>(ex);
                d_v_super = reinterpret_cast<float*>(ex + (2ull << 20));
                d_idx_super = reinterpret_cast<float*>(ex + (4ull << 20));
                d_o_in_fp8 = ex + (7ull << 20);
                d_o_in_sc = reinterpret_cast<float*>(ex + (11ull << 20));
            }
            const uint32_t pf_split_floats = ws.T * S::kHcStreamDim;
            for (uint32_t off = 0u; off < batch; off += kQsaSuper) {
                const uint32_t sc = std::min<uint32_t>(kQsaSuper, batch - off);
                const auto ts_proj = pf_t0();
                const uint8_t* cur_mx_fp8 = d_mx_fp8;
                const float* cur_mx_sc = d_mx_sc;
                if (attn_fp8_prequant) {
                    cur_mx_fp8 = d_m_attn_fp8 + static_cast<size_t>(off) * S::kHiddenSize;
                    cur_mx_sc = d_m_attn_sc + off;
                } else {
                    if (!engine.dev_.blas.quantize_f32_to_fp8_rowwise(ws.d_m_mixed + static_cast<size_t>(off) * S::kHiddenSize,
                                                           d_mx_fp8, d_mx_sc, sc, S::kHiddenSize, engine.dev_.stream, err))
                        return fail();
                }
                if (!dense_fp8(w_q, lw.qsa_q.row_scales, cur_mx_fp8, cur_mx_sc, d_q_super,
                               sc, lw.qsa_q.rows, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                if (!engine.dev_.blas.gemm_fp8_raw(w_k, lw.qsa_k.row_scales, cur_mx_fp8, cur_mx_sc, d_k_super,
                                        sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                if (!engine.dev_.blas.gemm_fp8_raw(w_v, lw.qsa_v.row_scales, cur_mx_fp8, cur_mx_sc, d_v_super,
                                        sc, S::kQsaKvDim, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                if (!engine.dev_.blas.gemm_fp8_raw(w_idx, lw.idx_qk.row_scales, cur_mx_fp8, cur_mx_sc, d_idx_super,
                                        sc, S::kIdxProjOut, S::kHiddenSize, ops::BlasContext::kQ6Fp8Alpha, engine.dev_.stream, err))
                    return fail();
                qsa_sub_add(ts_proj, qsa_sub_proj_ms);

                // Q and O each need 4096 floats/token. Both 8192-wide buffers fit
                // 512 rows; keep split-KV and non-FP8 indexers on their cells path.
                const bool compact = large_tiles && sc >= 16u && kv.idx_fp8 &&
                    kernels::qsa_prefill_i8_tc_window_supported(S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, kv);
                const uint32_t window = compact ? 2u * ws.T : ws.T;
                const uint32_t stride = static_cast<uint32_t>(budget) >> (compact ? 2u : 0u);
                float* attn_out = compact ? ws.d_t_tmp8192 : ws.d_t_tmp4096;
                EXTENSA_ASSERT(!compact || (window <= 2u * ws.T && (budget & 3) == 0));
                for (uint32_t sub = 0u; sub < sc; sub += window) {
                    const uint32_t tc = std::min<uint32_t>(window, sc - sub);
                    const int32_t cur_base = base_pos + static_cast<int32_t>(off + sub);
                    float* q_sub = d_q_super + static_cast<size_t>(sub) * lw.qsa_q.rows;
                    float* k_sub = d_k_super + static_cast<size_t>(sub) * S::kQsaKvDim;
                    float* v_sub = d_v_super + static_cast<size_t>(sub) * S::kQsaKvDim;
                    float* idx_sub = d_idx_super + static_cast<size_t>(sub) * S::kIdxProjOut;
                    const auto ts_kv = pf_t0();
                    if (!kernels::qsa_prep_qkv_rope_i8_window(q_sub, k_sub, v_sub,
                                                              lw.qsa_q_norm, lw.qsa_k_norm, ws.d_t_hc_gate,
                                                              nullptr, nullptr, nullptr, nullptr,
                                                              cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                              S::kQsaHeadDim, S::kQsaRopeDim, eps, engine.shared_.w->config.rope_theta,
                                                              engine.dev_.stream, err, kv, 0u, engine.seq_.rope_delta, d_mrope_pos3d_all))
                        return fail();
                    if (!kernels::qsa_indexer_append_k_window(idx_sub, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                              lw.idx_k_ln, engine.seq_.d_idx_tail[qsa_idx], nullptr,
                                                              cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                              eps, engine.shared_.w->config.rope_theta, nullptr, 0, 0, engine.dev_.stream, err, kv,
                                                              0u, nullptr, engine.seq_.rope_delta, d_mrope_pos3d_all))
                        return fail();
                    qsa_sub_add(ts_kv, qsa_sub_kv_ms);
                    if (cur_base + static_cast<int32_t>(tc) <= budget) {
                        const auto ts_att = pf_t0();
                        if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, nullptr, 0u, false,
                                                       static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                            return fail();
                        if (!qsa_prefill_attn_i8_window(ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                                     q_sub, attn_out,
                                                                     cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                                     S::kQsaHeadDim, engine.dev_.stream, err, nullptr, 0, kv,
                                                                     ws.d_t_xn, 0u, pf_split_floats))
                            return fail();
                        qsa_sub_add(ts_att, qsa_sub_attn_dense_ms);
                    } else {
                        const uint32_t isub_cap = std::max<uint32_t>(1u, ws.idx_score_rows);
                        for (uint32_t isub = 0u; isub < tc; isub += isub_cap) {
                            const uint32_t ic = std::min<uint32_t>(isub_cap, tc - isub);
                            const int32_t ibase = cur_base + static_cast<int32_t>(isub);
                            const float* idx_isub = idx_sub + static_cast<size_t>(isub) * S::kIdxProjOut;
                            int32_t* cells_isub = ws.d_t_idx_cells + static_cast<size_t>(isub) * stride;
                            // select_window's <=8-row fallback always emits expanded cells.
                            if (compact || (qsa_subprofile && kv.idx_fp8 && ic > 8u)) {
                                const auto ts_is = pf_t0();
                                if (!kernels::qsa_indexer_score_fp8_prefill(
                                        idx_isub, S::kIdxProjOut, lw.idx_q_ln, ws.d_t_idx_scores, ws.sparse_scores_stride,
                                        ibase, ic, budget, S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                        eps, engine.shared_.w->config.rope_theta, engine.dev_.stream, err, kv, engine.seq_.rope_delta, d_mrope_pos3d_all))
                                    return fail();
                                qsa_sub_add(ts_is, qsa_sub_idx_score_ms);
                                const auto ts_it = pf_t0();
                                if (!kernels::qsa_indexer_topk_prefill(
                                        ws.d_t_idx_scores, ws.sparse_scores_stride, cells_isub,
                                        ibase, ic, budget, compact, engine.dev_.stream, err, ws.d_t_xn))
                                    return fail();
                                qsa_sub_add(ts_it, qsa_sub_idx_topk_ms);
                            } else {
                                const auto ts_is = pf_t0();
                                if (!kernels::qsa_indexer_select_window(idx_isub, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                                        ws.d_t_idx_scores, ws.sparse_scores_stride, cells_isub,
                                                                        ibase, ic, budget,
                                                                        S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                                        eps, engine.shared_.w->config.rope_theta, engine.dev_.stream, err, kv,
                                                                        0u, engine.seq_.rope_delta, d_mrope_pos3d_all,
                                                                        /*scores_full_batch=*/true, /*compact_blocks=*/false, ws.d_t_xn))
                                    return fail();
                                qsa_sub_add(ts_is, qsa_sub_idx_score_ms);
                            }
                        }
                        const auto ts_att = pf_t0();
                        if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, ws.d_t_idx_cells, tc * stride,
                                                       compact, static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                            return fail();
                        if (compact) {
                            if (!kernels::qsa_internal::qsa_prefill_i8_tc_compact_window(
                                    ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr, q_sub, attn_out,
                                    cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim,
                                    engine.dev_.stream, err, ws.d_t_idx_cells, budget, kv))
                                return fail();
                        } else if (!qsa_prefill_attn_i8_window(
                                       ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr, q_sub, attn_out,
                                       cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim,
                                       engine.dev_.stream, err, ws.d_t_idx_cells, budget, kv, ws.d_t_xn, 0u, pf_split_floats))
                            return fail();
                        qsa_sub_add(ts_att, qsa_sub_attn_sparse_ms);
                    }
                    const auto ts_qout = pf_t0();
                    if (!engine.dev_.blas.quantize_f32_to_fp8_rowwise(attn_out,
                                                           d_o_in_fp8 + static_cast<size_t>(sub) * (S::kQsaQHeads * S::kQsaHeadDim),
                                                           d_o_in_sc + sub, tc, S::kQsaQHeads * S::kQsaHeadDim, engine.dev_.stream, err))
                        return fail();
                    qsa_sub_add(ts_qout, qsa_sub_out_ms);
                }
                const auto ts_out = pf_t0();
                if (!dense_fp8(w_o, lw.qsa_o.row_scales, d_o_in_fp8, d_o_in_sc,
                               ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                               sc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, ops::BlasContext::kQ6Fp8Alpha,
                               engine.dev_.stream, err))
                    return fail();
                qsa_sub_add(ts_out, qsa_sub_out_ms);
            }
        }
    } else {
        uint16_t* w_q = ws.d_w_bf16_primary;  // 32 MiB (8192 x 2048)
        uint16_t* w_o = ws.d_w_bf16_extra;     // 16 MiB (2048 x 4096)
        uint16_t* w_k = w_o + static_cast<size_t>(S::kHiddenSize) * (S::kQsaQHeads * S::kQsaHeadDim);  // 2 MiB
        uint16_t* w_v = w_k + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                      // 2 MiB
        uint16_t* w_idx = w_v + static_cast<size_t>(S::kQsaKvDim) * S::kHiddenSize;                    // 2.5 MiB (total 22.5 MiB <= 32 MiB!)
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.qsa_q, w_q, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.qsa_o, w_o, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.qsa_k, w_k, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.qsa_v, w_v, engine.dev_.stream, err)) return fail();
        if (!engine.dev_.blas.dequant_q6_to_bf16(lw.idx_qk, w_idx, engine.dev_.stream, err)) return fail();

        for (uint32_t off = 0; off < batch; off += ws.T) {
            const uint32_t tc = std::min<uint32_t>(ws.T, batch - off);
            const int32_t cur_base = base_pos + static_cast<int32_t>(off);
            const uint16_t* mx_bf16 = ws.d_m_mixed_bf16 + static_cast<size_t>(off) * S::kHiddenSize;
            if (!engine.dev_.blas.gemm_bf16_raw(w_q, mx_bf16, ws.d_t_tmp8192, tc, lw.qsa_q.rows, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_k, mx_bf16, ws.d_t_tmp512_c, tc, S::kQsaKvDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_v, mx_bf16, ws.d_t_tmp512_b, tc, S::kQsaKvDim, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_idx, mx_bf16, ws.d_t_tmp512, tc, S::kIdxProjOut, S::kHiddenSize, engine.dev_.stream, err)) return fail();
            const auto kv = engine.kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8_window(ws.d_t_tmp8192, ws.d_t_tmp512_c, ws.d_t_tmp512_b,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, ws.d_t_hc_gate,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, engine.shared_.w->config.rope_theta,
                                                      engine.dev_.stream, err, kv, 0u, engine.seq_.rope_delta, d_mrope_pos3d_all))
                return fail();
            if (!kernels::qsa_indexer_append_k_window(ws.d_t_tmp512, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, engine.seq_.d_idx_tail[qsa_idx], nullptr,
                                                      cur_base, tc, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, engine.shared_.w->config.rope_theta, nullptr, 0, 0, engine.dev_.stream, err, kv,
                                                      0u, nullptr, engine.seq_.rope_delta, d_mrope_pos3d_all))
                return fail();
            const uint32_t pf_split_floats = ws.T * S::kHcStreamDim;
            if (cur_base + static_cast<int32_t>(tc) <= budget) {
                if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, nullptr, 0u, false,
                                               static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                    return fail();
                if (!qsa_prefill_attn_i8_window(ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                             ws.d_t_tmp8192, ws.d_t_tmp4096,
                                                             cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, engine.dev_.stream, err, nullptr, 0, kv,
                                                             ws.d_t_xn, 0u, pf_split_floats))
                    return fail();
            } else {
                const uint32_t isub_cap = std::max<uint32_t>(1u, ws.idx_score_rows);
                for (uint32_t isub = 0u; isub < tc; isub += isub_cap) {
                    const uint32_t ic = std::min<uint32_t>(isub_cap, tc - isub);
                    if (!kernels::qsa_indexer_select_window(
                            ws.d_t_tmp512 + static_cast<size_t>(isub) * S::kIdxProjOut, S::kIdxProjOut,
                            lw.idx_q_ln, nullptr, ws.d_t_idx_scores, ws.sparse_scores_stride,
                            ws.d_t_idx_cells + static_cast<size_t>(isub) * static_cast<uint32_t>(budget),
                            cur_base + static_cast<int32_t>(isub), ic, budget,
                            S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                            eps, engine.shared_.w->config.rope_theta, engine.dev_.stream, err, kv,
                            0u, engine.seq_.rope_delta, d_mrope_pos3d_all,
                            /*scores_full_batch=*/true, /*compact_blocks=*/false, ws.d_t_xn))
                        return fail();
                }
                if (!maybe_stage_nvme_kv_pages(&engine, qsa_idx, ws.d_t_idx_cells, tc * static_cast<uint32_t>(budget),
                                               false, static_cast<uint32_t>(cur_base + static_cast<int32_t>(tc) - 1), err))
                    return fail();
                if (!qsa_prefill_attn_i8_window(ws.d_t_hc_gate, nullptr, nullptr, nullptr, nullptr,
                                                             ws.d_t_tmp8192, ws.d_t_tmp4096,
                                                             cur_base, tc, S::kQsaQHeads, S::kQsaKvHeads,
                                                             S::kQsaHeadDim, engine.dev_.stream, err,
                                                             ws.d_t_idx_cells, budget, kv,
                                                             ws.d_t_xn, 0u, pf_split_floats))
                    return fail();
            }
            if (!engine.dev_.blas.convert_f32_to_bf16(ws.d_t_tmp4096, ws.d_t_x_bf16, tc * (S::kQsaQHeads * S::kQsaHeadDim), engine.dev_.stream, err))
                return fail();
            if (!engine.dev_.blas.gemm_bf16_raw(w_o, ws.d_t_x_bf16, ws.d_m_block_out + static_cast<size_t>(off) * S::kHiddenSize,
                                     tc, S::kHiddenSize, S::kQsaQHeads * S::kQsaHeadDim, engine.dev_.stream, err))
                return fail();
        }
    }
    pf_add(tq0, pf_qsa_ms);
    ++qsa_idx;
    return true;
}

bool Qwen4Engine::PrefillChunk::read_mlp_input(const LayerWeights& lw, uint8_t*& d_m_mlp_fp8, float*& d_m_mlp_sc) {
    // Attn HC Write + MLP HC Read (emits d_m_mixed_bf16 + Phase 14C pre-quantized FP8 for Shared Expert!)
    const auto thc1 = pf_t0();
    const bool mlp_fp8_prequant = use_fp8_tc;
    // Safe in-place alias: each MLP HC tile off reads d_m_block_out[off*2048..(off+tc)*2048) floats (8,192 B
    // per token) before writing d_m_mlp_fp8[off*2048..(off+tc)*2048) bytes, strictly behind future tile reads.
    // Keep scales outside primary: the large HC gate occupies all 32 MiB.
    d_m_mlp_fp8 = mlp_fp8_prequant ? reinterpret_cast<uint8_t*>(ws.d_m_block_out) : nullptr;
    EXTENSA_ASSERT(batch <= ws.T * S::kGdnValDim);
    d_m_mlp_sc = mlp_fp8_prequant ? ws.d_t_tmp4096 : nullptr;
    if (!run_hc_tiled(lw.mlp_hc, /*has_inject=*/true, /*post_res_from_block_out=*/true,
                      (!pf_f32) ? ws.d_m_mixed_bf16 : nullptr, d_m_mlp_fp8, d_m_mlp_sc, /*write_mixed_f32=*/true))
        return fail();
    pf_add(thc1, pf_hc_ms);
    return true;
}

bool Qwen4Engine::PrefillChunk::write_mlp_residual(uint32_t l, bool has_next_layer) {
    // Phase 9D: Fuse MLP HC Write into next layer's Attn HC Read on 38 layers (l=1..38; excluding l=0 before PLE
    // and l=39 final layer), saving 38 kernel launches and 10.5 GB GDDR7 R traffic!
    if (has_next_layer && (l + 1u) != S::kPleLayerIndex) {
        pending_mlp_post_res = true;
    } else {
        if (!kernels::gr_post_residual(ws.d_m_R, ws.d_m_block_out, ws.d_m_hc_inject, S::kHiddenSize, S::kHcCount, engine.dev_.stream, err, batch))
            return fail();
        pending_mlp_post_res = false;
    }
    return true;
}

bool Qwen4Engine::PrefillChunk::record_final_tap(uint32_t l) {
    // SGLang capture_final_mix parity: when target_layer_ids includes layer 39, run final_hc_mixer
    // over all batch rows into ws.d_m_mixed and record all ws.keep_taps rows into ws.d_m_taps.
    if (engine.shared_.drafter && l + 1u == S::kNumLayers && ws.keep_taps > 0) {
        const int slot = engine.shared_.drafter->tap_slot(l);
        if (slot >= 0) {
            const auto thc = pf_t0();
            if (!run_hc_tiled(engine.shared_.w->final_hc_mixer, /*has_inject=*/false,
                              /*post_res_from_block_out=*/false, nullptr, nullptr, nullptr,
                              /*write_mixed_f32=*/true))
                return fail();
            pf_add(thc, pf_hc_ms);
            if (!engine.shared_.drafter->record_tap_mixed_to(
                    ws.d_m_mixed + static_cast<size_t>(tap_start) * S::kHiddenSize,
                    ws.d_m_taps, ws.keep_taps, static_cast<uint32_t>(slot), engine.dev_.stream, err))
                return fail();
        }
    }
    return true;
}

}  // namespace extensa::models::qwen4_moe
