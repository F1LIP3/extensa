#include "engine_prefill_internal.hpp"

#include "extensa/models/qwen4_moe/weights.hpp"

#include <cstdio>
#include <cstring>

namespace extensa::models::qwen4_moe {

bool Qwen4Engine::forward_prefill_gpu(const int32_t* token_ids,
                                      uint32_t batch,
                                      bool compute_last_logits,
                                      std::string& err,
                                      CancelCheck cancel,
                                      bool* out_cancelled,
                                      const uint16_t* vision_embs_bf16,
                                      uint32_t* vision_cursor,
                                      uint32_t vision_emb_count,
                                      const int32_t* d_mrope_pos3d_all,
                                      bool defer_restore) {
    assert_gpu_owner_thread();
    MutationGuard mut_guard(seq_.engine_state);
    if (forward_prefill_gpu_impl(token_ids, batch, compute_last_logits, err, cancel, out_cancelled, vision_embs_bf16,
                                 vision_cursor, vision_emb_count, d_mrope_pos3d_all, defer_restore)) {
        mut_guard.commit();
        EXTENSA_ASSERT(static_cast<size_t>(seq_.pos) == seq_.history_tokens.size());
        return true;
    }
    // Every failed or cancelled exit restores the deferred low-water tail so no resident expert slot is left
    // holding prefill scratch.
    if (deferred_active_slots_ != 0xFFFFFFFFu) {
        std::string ferr;
        if (!flush_deferred_borrowed_slots(ferr)) {
            if (out_cancelled) *out_cancelled = false;
            err += "; deferred borrowed-slot flush failed: " + ferr;
        }
    }
    return false;
}

bool Qwen4Engine::PrefillChunk::run(const PrefillMegaBatchPlan& plan, Clock::time_point pf_setup_t0) {
    engine.stats_.prefill_gpu_tokens += batch;
    if (!start_ple_async()) {
        flush_ignore();
        return false;
    }
    if (!bind_workspace(plan)) return false;
    init_prompt_hits();
    eps = engine.shared_.w->config.rms_norm_eps;
    base_pos = engine.seq_.pos;
    budget = static_cast<int32_t>(engine.shared_.w->config.indexer_budget);

    if (!upload_embeddings()) return false;
    configure_dense();
    init_moe();
    qsa_subprofile = engine.shared_.cfg.qsa_subprofile;
    pf_add(pf_setup_t0, pf_setup_ms);
    configure_moe_dispatch();

    // Stream each missed expert once per layer, overlapping copies with dense compute.
    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "cancelled";
            return fail();
        }
        const auto& lw = engine.shared_.w->layers[l];
        const bool has_next_layer = l + 1u < S::kNumLayers;
        if (!prefetch_layer_experts(l, has_next_layer)) return false;
        if (l == S::kPleLayerIndex && !run_ple()) return false;
        if (!run_attention(l, lw)) return false;
        uint8_t* d_m_mlp_fp8;
        float* d_m_mlp_sc;
        if (!read_mlp_input(lw, d_m_mlp_fp8, d_m_mlp_sc)) return false;

        const auto tm0 = pf_t0();
        if (!run_moe(l, lw, has_next_layer, d_m_mlp_fp8, d_m_mlp_sc)) return false;
        if (!write_mlp_residual(l, has_next_layer)) return false;
        pf_add(tm0, pf_moe_ms);
        if (!record_final_tap(l)) return false;

        if (has_next_layer) {
            cur_plan = next_plan;
            std::memcpy(cur_buf_prefetched, next_buf_prefetched, sizeof(cur_buf_prefetched));
        }
    }

    if (!finish()) return false;
    print_profile();
    engine.seq_.pos += static_cast<int32_t>(batch);
    const size_t old_hist = engine.seq_.history_tokens.size();
    engine.seq_.history_tokens.insert(engine.seq_.history_tokens.end(), token_ids, token_ids + batch);
    engine.ngram_index_range(old_hist, engine.seq_.history_tokens.size());
    return true;
}

void Qwen4Engine::PrefillChunk::print_profile() const {
    if (engine.profile_) {
        std::fprintf(stderr,
                     "[prefill-gpu B=%u borrow=%u streamed=%.2fGB%s%s%s%s] setup=%.1fms pref=%.1fms ple=%.1fms hc=%.1fms gdn=%.1fms qsa=%.1fms moe=%.1fms restore=%.1fms",
                     batch, n_borrow, static_cast<double>(total_streamed_bytes) / 1e9,
                     use_fp8_tc ? " fp8tc" : (pf_f32 ? " f32+q8" : ""),
                     use_fp4_opt ? " fp4_opt" : "",
                     use_l2_discard ? " l2disc" : "",
                     experts_pinned ? "" : " pageable",
                     pf_setup_ms, pf_pref_ms, pf_ple_ms, pf_hc_ms, pf_gdn_ms, pf_qsa_ms, pf_moe_ms, pf_rest_ms);
        if (total_cpu_miss_exps > 0u) {
            std::fprintf(stderr, " (cpu_miss=%llu/%llu %.1fms)",
                         static_cast<unsigned long long>(total_cpu_miss_exps),
                         static_cast<unsigned long long>(total_cpu_miss_exps + total_gpu_miss_exps),
                         pf_cpu_moe_ms);
        }
        std::fprintf(stderr, "\n");
        if (moe_subprofile) {
            std::fprintf(stderr,
                         "[prefill-sub] ple_wait=%.1fms ple_gpu=%.1fms moe_group=%.1fms moe_waves=%.1fms "
                         "cross_layer_bufs=%u unpinned_bounce_layers=%u\n",
                         sub_ple_wait_ms, sub_ple_gpu_ms, sub_moe_group_ms, sub_moe_waves_ms,
                         sub_cross_layer_bufs, sub_unpinned_bounce_layers);
        }
    }
    if (qsa_subprofile) {
        std::fprintf(stderr,
                     "[qsa-sub B=%u%s] deq=%.1fms proj=%.1fms kv_pack=%.1fms idx_score=%.1fms idx_topk=%.1fms attn_dense=%.1fms attn_sparse=%.1fms o_gemm=%.1fms\n",
                     batch, " p8a",
                     qsa_sub_deq_ms, qsa_sub_proj_ms, qsa_sub_kv_ms,
                     qsa_sub_idx_score_ms, qsa_sub_idx_topk_ms,
                     qsa_sub_attn_dense_ms, qsa_sub_attn_sparse_ms, qsa_sub_out_ms);
    }
}

}  // namespace extensa::models::qwen4_moe
