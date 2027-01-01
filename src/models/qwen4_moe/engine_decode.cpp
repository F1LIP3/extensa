// Module: Qwen4Engine core decode execution (single-token & chunked forward passes and per-layer helpers).
// Siblings: engine_decode_moe.cpp (MoE routing/dispatch), engine_decode_spec.cpp (speculative step & rollback).
// Entry points: Qwen4Engine::{run_hyper_conn_read,forward_token,forward_token_and_sample,
//   run_hyper_conn_read_batch,forward_chunk}.

#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/gemv_moe_nvfp4_wide.hpp"
#include "extensa/ops/gemv_q6_batch32.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>

namespace extensa::models::qwen4_moe {

namespace {

// Any failure between submission and the PLE layer must retire the reads
// before another decode can reuse the engine's scratch or the store's ring.
struct ScopedPleWait {
    IoUringStore* io{nullptr};
    ~ScopedPleWait() {
        if (io) {
            std::string ignored;
            (void)io->wait_batch(ignored);
        }
    }
};

// C++20 zero-overhead hooks for optional NVMe KV page staging (binds directly when available).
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

bool Qwen4Engine::run_hyper_conn_read(const HyperConnWeights& hc, bool has_inject, std::string& err, bool xn_ready) {
    using S = Qwen4A3BShape;
    const float eps = shared_.w->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_R_, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err)) return false;
    }
    if (!ops::gemv_q6(hc.down, d_xn_, d_hc_lo_, dev_.stream, err)) return false;
    if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, dev_.stream, err)) return false;
    if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, dev_.stream, err)) return false;
    if (!kernels::gr_pre_gated_mix(d_xn_, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, dev_.stream, err)) return false;
    if (has_inject) {
        if (!ops::gemv_bf16(hc.block_inject, d_xn_, d_hc_inject_, S::kHcCount, S::kHcStreamDim, dev_.stream, err)) return false;
    }
    return true;
}

bool Qwen4Engine::forward_token(int32_t token_id, bool compute_logits, std::string& err) {
    return forward_token_impl(token_id, compute_logits, err, nullptr);
}

bool Qwen4Engine::forward_token_impl(int32_t token_id, bool compute_logits, std::string& err,
                                     ForwardChunkOptions* b1_opts) {
    using S = Qwen4A3BShape;
    assert_gpu_owner_thread();
    if (seq_.pos < 0 || static_cast<uint32_t>(seq_.pos) >= shared_.max_ctx) {
        err = "context length exceeded (max_ctx=" + std::to_string(shared_.max_ctx) + ")";
        return false;
    }
    if (seq_.suffix_req_last_pos >= 0 && seq_.pos < seq_.suffix_req_last_pos && !seq_.suffix_req_buf.empty()) {
        suffix_cache_.record_output(seq_.suffix_req_buf);
        seq_.suffix_req_buf.clear();
        seq_.suffix_req_last_pos = -1;
    }
    // all_vram B=1: replay the fused batched 40L decode graph (~14 launches/layer, 2 graph launches/token)
    // instead of ~950 eager launches/token below. Every condition here is also required by forward_chunk()'s
    // graph gate; forward_chunk() re-checks after its housekeeping and stays correct (eager batched) if a
    // rare mid-call flip (e.g. NVMe KV spill) disables the graph.
    if (b1_opts == nullptr || !b1_opts->b1_graph_redirect) {
        const bool all_vram_tok = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                                   shared_.w->sc6_outlier_count == 0u && d_expert_to_slot_ != nullptr &&
                                   shared_.w->expert_cache_vram.base() != nullptr);
        // Pascal (sm_61) all_vram keeps the eager B=1 path: its batched Q8 B=1 graph is not validated.
        if (all_vram_tok && !dev_.blas.is_sm61() && dev_.decode_graphs.enabled(/*all_vram=*/true) && dev_.decode_graphs.is_initialized() &&
            !profile_ && !has_nvme_spilled_kv() && seq_.rope_delta == 0 && d_idx_scores_ == d_idx_scores_static_ &&
            static_cast<uint64_t>(seq_.pos) + 1ull <= kStaticIdxScoresMaxCtx) {
            ForwardChunkOptions local_opts{};
            ForwardChunkOptions* opts = b1_opts ? b1_opts : &local_opts;
            opts->b1_graph_redirect = true;
            return forward_chunk(&token_id, 1u, compute_logits, err,
                                 false, false, nullptr, nullptr, nullptr, 0u, 0u,
                                 nullptr, nullptr, 0u, nullptr, TreeSpecDesc{}, opts);
        }
    }
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= S::kVocabSize) {
        err = "token_id out of vocab range: " + std::to_string(token_id);
        return false;
    }
    MutationGuard mut_guard(seq_.engine_state);
    uint64_t ple_rows[S::kPleNumHeads];
    compute_ple_row_ids(token_id, seq_.prev_tok1, seq_.prev_tok2, shared_.w->ple, ple_rows);
    ScopedPleWait ple_wait;
    if (decode_ple_) {
        if (!submit_decode_ple(ple_rows, 1, h_ple_fp8_, err)) return false;
        ple_wait.io = &shared_.w->ple.io;
    }
    if (!wait_commit_on_stream(err)) return false;
    if (shared_.drafter && shared_.drafter->has_pending_commit()) {
        if (!shared_.drafter->flush_pending_commit(dev_.stream, err)) return false;
    }
    if (!ensure_kv_pages(static_cast<uint32_t>(seq_.pos) + 1u, err)) return false;

    const float eps = shared_.w->config.rms_norm_eps;

    // Update n-gram predecessor window.
    seq_.prev_tok2 = seq_.prev_tok1;
    seq_.prev_tok1 = token_id;

    // 1. Upload BF16 embedding row and replicate across 4 hyper-connection streams.
    const uint16_t* emb_row = shared_.w->host_embed_tokens.data() + static_cast<size_t>(token_id) * S::kHiddenSize;
    if (!cuda_copy_h2d_async(d_emb_bf16_, emb_row, S::kHiddenSize * sizeof(uint16_t), dev_.stream, err)) return false;
    bool attn_xn_ready = false;
    if (!kernels::replicate_embed_bf16_to_hc(d_emb_bf16_, d_R_, S::kHiddenSize, S::kHcCount, dev_.stream, err)) return false;

    bool ple_fetched = false;
    auto ensure_ple_ready = [&]() -> bool {
        if (ple_fetched) return true;
        ple_fetched = true;
        if (ple_wait.io) {
            if (!finish_decode_ple(h_ple_fp8_, err)) return false;
            ple_wait.io = nullptr;
        } else if (!fetch_ple_with_cache(ple_rows, h_ple_fp8_, err)) return false;
        return cuda_copy_h2d_async(d_ple_raw_fp8_, h_ple_fp8_, S::kPleEmbedDim, dev_.stream, err);
    };

    auto prof_start = [&]() {
        if (profile_) (void) cuda_event_record(dev_.ev_a, dev_.stream, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_) {
            (void) cuda_event_record(dev_.ev_b, dev_.stream, err);
            acc += cuda_event_elapsed_ms(dev_.ev_a, dev_.ev_b);
        }
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;

    for (uint32_t l = 0; l < S::kNumLayers; ++l) {
        const auto& lw = shared_.w->layers[l];

        // Layer 1 PLE block runs in-place on R BEFORE layer 1's attn_hyper_connection.
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_ready()) return false;
            prof_start();
            if (!kernels::ple_dequant_fp8(d_ple_raw_fp8_, shared_.w->ple.weight_scale, d_ple_emb_, S::kPleEmbedDim, dev_.stream, err))
                return false;
            if (!ops::gemv_q6(shared_.w->ple_key_proj, d_ple_emb_, d_ple_key_raw_, dev_.stream, err)) return false;
            if (!ops::gemv_q6(shared_.w->ple_val_proj, d_ple_emb_, d_ple_val_, dev_.stream, err)) return false;
            if (!kernels::rmsnorm_per_stream(d_ple_key_raw_, shared_.w->ple_norm_key, d_ple_key_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_R_, shared_.w->ple_norm_query, d_ple_query_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err))
                return false;
            if (!kernels::ple_gate_broadcast(d_ple_key_, d_ple_query_, d_ple_val_, d_ple_gated_, S::kHiddenSize, S::kHcCount, dev_.stream, err))
                return false;
            if (!kernels::rmsnorm_per_stream(d_ple_gated_, shared_.w->ple_norm_conv, d_ple_norm_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err))
                return false;
            if (!kernels::ple_dilated_conv_residual(seq_.d_ple_hist, d_ple_norm_, shared_.w->ple_conv1d, d_ple_gated_, d_R_, S::kHcStreamDim, dev_.stream, err))
                return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        prof_start();
        if (!run_hyper_conn_read(lw.attn_hc, /*has_inject=*/true, err, attn_xn_ready)) return false;
        attn_xn_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (shared_.drafter && l > 0) {
            const int slot = shared_.drafter->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!shared_.drafter->record_tap_mixed(d_mixed_, 1, static_cast<uint32_t>(slot), dev_.stream, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            // Gated DeltaNet
            prof_start();
            if (!ops::gemv_q6(lw.gdn_qkv, d_mixed_, d_gdn_qkv_in_, dev_.stream, err)) return false;
            if (!ops::gemv_q6(lw.gdn_z, d_mixed_, d_gdn_z_, dev_.stream, err)) return false;
            if (!ops::gemv_bf16_pair_batch(lw.gdn_in_a, lw.gdn_in_b, d_mixed_, d_gdn_alpha_, d_gdn_beta_in_,
                                           1u, S::kGdnValHeads, S::kHiddenSize, dev_.stream, err))
                return false;
            if (!kernels::gdn_conv_silu(seq_.d_gdn_conv_hist[gdn_idx], d_gdn_qkv_in_, lw.gdn_conv1d, d_gdn_qkv_, S::kGdnQkvDim, dev_.stream, err))
                return false;
            float* d_q = d_gdn_qkv_;
            float* d_k = d_gdn_qkv_ + S::kGdnKeyDim;
            if (!kernels::gdn_preprocess(d_q, d_k, d_gdn_alpha_, d_gdn_beta_in_, lw.gdn_dt_bias, lw.gdn_a_negexp,
                                         d_gdn_gate_, d_gdn_beta_, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                                         eps, dev_.stream, err)) {
                return false;
            }
            if (shared_.gdn_state_fp16) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(seq_.d_gdn_state[gdn_idx]),
                                                       d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                       d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, dev_.stream, err,
                                                       d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                    return false;
                }
                if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, dev_.stream, err)) return false;
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(seq_.d_gdn_state[gdn_idx]),
                                                   d_gdn_qkv_, d_gdn_gate_, d_gdn_beta_,
                                                   d_gdn_out_, 1u, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, dev_.stream, err,
                                                   d_gdn_z_, lw.gdn_norm, eps, /*write_state=*/true, d_b_hc_gate_)) {
                    return false;
                }
                if (!ops::gemv_q6(lw.gdn_out, d_gdn_out_, d_block_out_, dev_.stream, err)) return false;
            }
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            // QSA (lossless INT8 KV cache + exact MQA sparse indexer past 2048 tokens)
            prof_start();
            if (!ops::gemv_q6(lw.qsa_q, d_mixed_, d_qsa_qfull_, dev_.stream, err)) return false;
            if (!ops::gemv_q6(lw.qsa_k, d_mixed_, d_qsa_k_, dev_.stream, err)) return false;
            if (!ops::gemv_q6(lw.qsa_v, d_mixed_, d_qsa_v_, dev_.stream, err)) return false;
            if (!ops::gemv_q6(lw.idx_qk, d_mixed_, d_idx_qk_, dev_.stream, err)) return false;

            const auto kv = kv_view(qsa_idx);
            if (!kernels::qsa_prep_qkv_rope_i8(d_qsa_qfull_, d_qsa_k_, d_qsa_v_, lw.qsa_q_norm, lw.qsa_k_norm,
                                               d_qsa_q_, nullptr, nullptr, nullptr, nullptr, seq_.pos,
                                               S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, S::kQsaRopeDim,
                                               eps, shared_.w->config.rope_theta, dev_.stream, err, kv, seq_.rope_delta)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k(d_idx_qk_ + S::kIdxQHeads * S::kIdxHeadDim, lw.idx_k_ln,
                                               seq_.d_idx_tail[qsa_idx], nullptr, seq_.pos,
                                               S::kIdxHeadDim, S::kQsaRopeDim, eps, shared_.w->config.rope_theta,
                                               dev_.stream, err, kv, seq_.rope_delta)) {
                return false;
            }

            const int32_t seq_len = seq_.pos + 1;
            const int32_t budget = static_cast<int32_t>(shared_.w->config.indexer_budget);
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(d_idx_qk_, lw.idx_q_ln, nullptr,
                                                 d_idx_scores_, d_idx_cells_, seq_.pos, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, shared_.w->config.rope_theta, dev_.stream, err, kv, seq_.rope_delta,
                                                 nullptr, d_b_tmp8192_)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            if (!maybe_stage_nvme_kv_pages(this, qsa_idx, sel_ptr,
                                           sel_ptr ? static_cast<uint32_t>(n_cells) : 0u,
                                           false, static_cast<uint32_t>(seq_.pos), err)) {
                return false;
            }
            const uint32_t single_split_floats = static_cast<uint32_t>(
                std::max<uint64_t>(static_cast<uint64_t>(kMaxPrefillBatch) * S::kHcStreamDim, 262144ull));
            if (!kernels::qsa_gqa_decode_i8_gated(d_qsa_q_, nullptr, nullptr, nullptr, nullptr,
                                                  d_qsa_qfull_, sel_ptr, d_qsa_attn_, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, dev_.stream, err, kv,
                                                  d_b_tmp8192_, single_split_floats)) {
                return false;
            }
            if (!ops::gemv_q6(lw.qsa_o, d_qsa_attn_, d_block_out_, dev_.stream, err)) return false;
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention Hyper-Connection Write + MLP Hyper-Connection Read
        prof_start();
        if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_, lw.mlp_hc.hc_norm,
                                               d_xn_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err))
            return false;
        if (!run_hyper_conn_read(lw.mlp_hc, /*has_inject=*/true, err, /*xn_ready=*/true)) return false;
        prof_end(stats_.prof_hc_ms);

        // Early reads can overlap the MoE too. Reap them at the PLE layer.
        if (l == 0 && !ple_wait.io) {
            if (!ensure_ple_ready()) return false;
        }

        // MoE (Router + Shared Expert + Top-8 Routed NVFP4 Experts)
        if (!resolve_and_run_moe(l, err)) return false;

        // Fused MLP Hyper-Connection Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   shared_.w->layers[l + 1u].attn_hc.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, dev_.stream, err))
                return false;
            attn_xn_ready = true;
        } else if (l + 1u == S::kNumLayers && compute_logits) {
            if (!kernels::gr_post_residual_rmsnorm(d_R_, d_block_out_, d_hc_inject_,
                                                   shared_.w->final_hc_mixer.hc_norm, d_xn_,
                                                   S::kHiddenSize, S::kHcCount, eps, dev_.stream, err))
                return false;
            attn_xn_ready = true;
        } else {
            if (!kernels::gr_post_residual(d_R_, d_block_out_, d_hc_inject_, S::kHiddenSize, S::kHcCount, dev_.stream, err))
                return false;
            attn_xn_ready = false;
        }
        prof_end(stats_.prof_hc_ms);
    }

    // SGLang capture_final_mix parity: target_layer_id == num_layers - 1 (layer 39) taps
    // final_hc_mixer(R) (the 2048-dim vector entering lm_head), not raw tap_mean_4stream(R).
    bool final_mixed_ready = false;
    if (shared_.drafter) {
        const int slot39 = shared_.drafter->tap_slot(S::kNumLayers - 1u);
        if (slot39 >= 0) {
            prof_start();
            if (!run_hyper_conn_read(shared_.w->final_hc_mixer, /*has_inject=*/false, err, attn_xn_ready)) return false;
            prof_end(stats_.prof_hc_ms);
            final_mixed_ready = true;
            if (!shared_.drafter->record_tap_mixed(d_mixed_, 1, static_cast<uint32_t>(slot39), dev_.stream, err)) return false;
        }
        if (!shared_.drafter->commit(1, seq_.pos, dev_.stream, err)) return false;
    }

    if (compute_logits) {
        prof_start();
        if (!final_mixed_ready) {
            if (!run_hyper_conn_read(shared_.w->final_hc_mixer, /*has_inject=*/false, err, attn_xn_ready)) return false;
        }
        if (!ops::gemv_q6(shared_.w->lm_head, d_mixed_, d_logits_, dev_.stream, err)) return false;
        prof_end(stats_.prof_lm_head_ms);
    }

    ++seq_.pos;
    const size_t old_hist = seq_.history_tokens.size();
    seq_.history_tokens.push_back(token_id);
    ngram_index_range(old_hist, seq_.history_tokens.size());
    ++stats_.tokens_processed;
    mut_guard.commit();
    EXTENSA_ASSERT(seq_.pos > 0 && static_cast<size_t>(seq_.pos) == seq_.history_tokens.size());
    return true;
}

bool Qwen4Engine::forward_token_and_sample(int32_t token_id,
                                           const SamplingParams& params,
                                           const std::vector<int32_t>& recent_tokens,
                                           int32_t& out_token,
                                           std::string& err,
                                           const server::JsonGrammarRunner* grammar,
                                           server::ToolChoiceRunner* tool_choice) {
    assert_gpu_owner_thread();
    // Mirrors sample_next()'s plain greedy branch: no active grammar / constraining tool_choice, T <= 0, no
    // repetition penalty. Only then may the all_vram B=1 graph skip the full logits write (b1_lmhead_mode = 2).
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr && tool_choice->is_active() &&
                            tool_choice->is_constraining());
    const bool greedy = (!grammar_active && !tc_active && params.temperature <= 0.0f &&
                         params.repetition_penalty == 1.0f && !profile_);
    if (greedy) {
        ForwardChunkOptions b1_opts{};
        b1_opts.b1_greedy_requested = true;
        if (!forward_token_impl(token_id, /*compute_logits=*/true, err, &b1_opts)) return false;
        if (b1_opts.b1_greedy_done) {
            if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), dev_.stream, err)) return false;
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            out_token = *h_argmax_id_;
            return true;
        }
        // Graph not taken this step (hybrid GPU, NVMe KV spill, ...): d_logits_ holds the exact full logits.
    } else if (!forward_token(token_id, /*compute_logits=*/true, err)) {
        return false;
    }
    return sample_next(params, recent_tokens, out_token, err, grammar, tool_choice);
}

bool Qwen4Engine::run_hyper_conn_read_batch(const HyperConnWeights& hc, uint32_t batch, bool has_inject, std::string& err, bool xn_ready,
                                            uint16_t* mixed_f16_out, bool inject_ready) {
    using S = Qwen4A3BShape;
    const float eps = shared_.w->config.rms_norm_eps;
    if (!xn_ready) {
        if (!kernels::rmsnorm_per_stream(d_b_R_, hc.hc_norm, d_b_xn_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err, batch)) {
            return false;
        }
    }
    const bool do_inject = has_inject && !inject_ready;
    if (batch > 8u || hc.down.bf16_ref != nullptr || hc.up.bf16_ref != nullptr) {
        const bool can_wide_up = (batch <= 32u && !dev_.blas.is_sm61() && !dev_.blas.is_sm75() &&
                                  hc.up.bf16_ref == nullptr && !hc.up.is_nvfp4() &&
                                  hc.up.rows == S::kHcStreamDim && hc.up.cols == S::kHcLowRank);
        const bool can_fused_down = (can_wide_up && hc.down.bf16_ref == nullptr && !hc.down.is_nvfp4() &&
                                     !ops::q6_is_bitplane(hc.down) &&
                                     hc.down.rows == S::kHcLowRank && hc.down.cols == S::kHcStreamDim);
        if (can_fused_down) {
            // Zero-memset 8-way Split-K hc.down (128 CTAs) -> inline partial reduction in hc_up_silu_mix_wide!
            if (!ops::hc_down_splitk_wide(hc.down, d_b_xn_, d_b_hc_gate_, batch, dev_.stream, err)) return false;
            if (!ops::hc_up_silu_mix_wide(hc.up, d_b_hc_gate_, d_b_xn_, d_b_mixed_, batch, dev_.stream, err,
                                          mixed_f16_out, /*split_k=*/8u, hc.down.row_scales)) {
                return false;
            }
        } else {
            if (!forward_chunk_q6_proj(hc.down, d_b_xn_, d_b_hc_lo_, batch, err)) return false;
            if (can_wide_up) {
                if (!ops::hc_up_silu_mix_wide(hc.up, d_b_hc_lo_, d_b_xn_, d_b_mixed_, batch, dev_.stream, err, mixed_f16_out)) {
                    return false;
                }
            } else {
                if (!kernels::gr_down_silu(d_b_hc_lo_, batch * S::kHcLowRank, S::kHcCount, dev_.stream, err)) return false;
                if (!ops::gemv_fp8_batch(hc.up, d_b_hc_lo_, d_b_hc_gate_, batch, dev_.stream, err)) return false;
                if (!kernels::gr_pre_gated_mix(d_b_xn_, d_b_hc_gate_, d_b_mixed_, S::kHiddenSize, S::kHcCount, dev_.stream, err, batch)) {
                    return false;
                }
                if (mixed_f16_out != nullptr) {
                    if (!ops::convert_f32_to_f16(d_b_mixed_, mixed_f16_out, batch * S::kHiddenSize, dev_.stream, err)) {
                        return false;
                    }
                }
            }
        }
        if (do_inject) {
            if (batch > 8u) {
                if (!ops::gemv_bf16_verify_tc_b32(hc.block_inject, d_b_xn_, d_b_hc_inject_, batch, S::kHcCount,
                                                  S::kHcStreamDim, dev_.stream, err)) {
                    return false;
                }
            } else if (!ops::gemv_bf16_batch(hc.block_inject, d_b_xn_, d_b_hc_inject_, batch, S::kHcCount,
                                             S::kHcStreamDim, dev_.stream, err)) {
                return false;
            }
        }
        return true;
    }
    // batch <= 8: fused 4-way Split-K Q6 hc.down + block_inject + hc.up + silu + pre_gated_mix (2 kernels).
    if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up, d_b_xn_, d_b_hc_gate_, d_b_mixed_, batch, dev_.stream, err,
                                         do_inject ? hc.block_inject : nullptr,
                                         do_inject ? d_b_hc_inject_ : nullptr,
                                         mixed_f16_out)) {
        return false;
    }
    return true;
}

bool Qwen4Engine::forward_chunk_q6_proj(const ops::Q6Matrix& m,
                                        const float* x,
                                        float* y,
                                        uint32_t batch,
                                        std::string& err,
                                        const uint16_t* x_f16) {
    if (batch <= 8u) {
        return ops::gemv_q6_batch(m, x, y, batch, dev_.stream, err, x_f16);
    }
    return ops::gemv_q6_verify_tc_b32_f16in(m, x, x_f16, y, batch, dev_.stream, err);
}

bool Qwen4Engine::forward_chunk_layer_ple(uint32_t batch,
                                          bool verify_mode,
                                          uint32_t branch_split,
                                          const TreeSpecDesc& tree,
                                          float eps,
                                          std::string& err) {
    using S = Qwen4A3BShape;
    if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, shared_.w->ple.weight_scale, d_b_tmp2048_,
                                  batch * S::kPleEmbedDim, dev_.stream, err)) {
        return false;
    }
    if (!forward_chunk_q6_proj(shared_.w->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_, batch, err)) return false;
    if (!forward_chunk_q6_proj(shared_.w->ple_val_proj, d_b_tmp2048_, d_b_block_out_, batch, err)) return false;
    float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
    if (!kernels::ple_norm_gate_conv_norm(d_b_tmp8192_, d_b_R_, d_b_block_out_,
                                          shared_.w->ple_norm_key, shared_.w->ple_norm_query, shared_.w->ple_norm_conv,
                                          ple_norm_buf, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, eps,
                                          dev_.stream, err, batch)) {
        return false;
    }
    return kernels::ple_dilated_conv_residual_gated_window(seq_.d_ple_hist, ple_norm_buf, shared_.w->ple_conv1d,
                                                           d_b_block_out_, d_b_hc_inject_, d_b_R_,
                                                           S::kHiddenSize, S::kHcCount, batch, dev_.stream, err,
                                                           /*write_hist=*/!verify_mode, branch_split, tree);
}

bool Qwen4Engine::forward_chunk_layer_gdn(uint32_t layer_idx,
                                          uint32_t gdn_idx,
                                          uint32_t batch,
                                          bool verify_mode,
                                          uint32_t branch_split,
                                          const TreeSpecDesc& tree,
                                          const uint16_t* attn_mixed_f16,
                                          float eps,
                                          std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = shared_.w->layers[layer_idx];
    float* gdn_conv_in = verify_mode
        ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gdn_idx) * verify_window_cap_ * S::kGdnQkvDim)
        : d_b_tmp8192_;
    if (batch <= 8u) {
        if (!ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b, S::kGdnValHeads,
                                           d_b_mixed_, gdn_conv_in, d_b_tmp4096_, d_b_small_a_, d_b_small_b_,
                                           batch, dev_.stream, err, attn_mixed_f16)) {
            return false;
        }
    } else {
        if (!ops::gemv_q6_pair_wide(lw.gdn_qkv, lw.gdn_z, d_b_mixed_, attn_mixed_f16,
                                    gdn_conv_in, d_b_tmp4096_, batch, dev_.stream, err)) {
            return false;
        }
        if (!ops::gemv_bf16_pair_wide(lw.gdn_in_a, lw.gdn_in_b, d_b_mixed_, d_b_small_a_, d_b_small_b_,
                                      batch, S::kGdnValHeads, S::kHiddenSize, dev_.stream, err)) {
            return false;
        }
    }

    // Immutable GDN conv history during verify_mode: pre-conv QKV is saved in d_verify_gdn_conv_in_
    // and exact commit runs once after accept (avoids copying small-state snapshot rings).
    float* qkv_base = (verify_mode && d_verify_gdn_qkv_ != nullptr)
        ? (d_verify_gdn_qkv_ + static_cast<size_t>(gdn_idx) * verify_window_cap_ * S::kGdnQkvDim)
        : d_b_xn_;      // [batch, 8192] free during GDN attention
    float* gate_base = verify_mode
        ? (d_verify_gdn_gate_ + static_cast<size_t>(gdn_idx) * verify_window_cap_ * S::kGdnValHeads)
        : d_b_small_a_; // overwritten in-place after alpha read
    float* beta_base = verify_mode
        ? (d_verify_gdn_beta_ + static_cast<size_t>(gdn_idx) * verify_window_cap_ * S::kGdnValHeads)
        : d_b_small_b_; // overwritten in-place after beta_in read

    if (!kernels::gdn_conv_silu_preprocess_window(
            seq_.d_gdn_conv_hist[gdn_idx], gdn_conv_in, lw.gdn_conv1d, qkv_base,
            d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
            batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
            eps, dev_.stream, err, /*write_hist=*/!verify_mode, branch_split, tree)) {
        return false;
    }
    // Immutable recurrent state read during verify_mode (zero GDDR write traffic; committed once after accept).
    if (shared_.gdn_state_fp16) {
        if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(seq_.d_gdn_state[gdn_idx]),
                                               qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                               batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                               S::kGdnKeyHeads, S::kGdnValHeads, dev_.stream, err,
                                               d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                               d_b_hc_gate_, branch_split, tree)) {
            return false;
        }
    } else {
        if (!kernels::gdn_recurrent_window(static_cast<float*>(seq_.d_gdn_state[gdn_idx]),
                                           qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                           batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                           S::kGdnKeyHeads, S::kGdnValHeads, dev_.stream, err,
                                           d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                           d_b_hc_gate_, branch_split, tree)) {
            return false;
        }
    }
    return forward_chunk_q6_proj(lw.gdn_out, d_b_tmp4096_, d_b_block_out_, batch, err);
}

bool Qwen4Engine::forward_chunk_layer_qsa(uint32_t layer_idx,
                                          uint32_t qsa_idx,
                                          uint32_t batch,
                                          bool verify_mode,
                                          int32_t base_pos,
                                          uint32_t branch_split,
                                          const TreeSpecDesc& tree,
                                          const int32_t* d_mrope_pos3d_all,
                                          const uint16_t* attn_mixed_f16,
                                          float eps,
                                          std::string& err) {
    using S = Qwen4A3BShape;
    const auto& lw = shared_.w->layers[layer_idx];
    if (batch <= 8u) {
        if (!ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                           d_b_mixed_, d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                           batch, dev_.stream, err, attn_mixed_f16)) {
            return false;
        }
    } else {
        if (!ops::gemv_q6_qsa4_wide(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk, d_b_mixed_, attn_mixed_f16,
                                    d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                    batch, dev_.stream, err)) {
            return false;
        }
    }

    // Reuse d_b_hc_gate_ (free during QSA) to hold batched q_out [batch, 4096].
    const auto kv = kv_view(qsa_idx);
    float* save_idx_k = (verify_mode && (branch_split > 0u || tree.has_branch()) && d_verify_qsa_idx_k_ != nullptr)
        ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qsa_idx) * verify_window_cap_ * S::kIdxHeadDim)
        : nullptr;
    if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                              lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                              nullptr, nullptr, nullptr, nullptr,
                                              base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                              S::kQsaHeadDim, S::kQsaRopeDim, eps, shared_.w->config.rope_theta,
                                              dev_.stream, err, kv, branch_split, seq_.rope_delta, d_mrope_pos3d_all, tree)) {
        return false;
    }
    if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                              lw.idx_k_ln, seq_.d_idx_tail[qsa_idx], nullptr,
                                              base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                              eps, shared_.w->config.rope_theta,
                                              verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                              seq_.idx_tail_snap_stride_bytes, seq_.idx_tail_off[qsa_idx],
                                              dev_.stream, err, kv, branch_split, save_idx_k,
                                              seq_.rope_delta, d_mrope_pos3d_all, tree)) {
        return false;
    }

    const int32_t budget = static_cast<int32_t>(shared_.w->config.indexer_budget);
    // Reuse free d_logits_ (1.98M floats when drafter active, 248K otherwise) for Split-KV wave fill.
    float* qsa_split_buf = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
    const uint32_t chunk_split_floats = (d_logits_ != nullptr)
        ? (static_cast<uint32_t>(shared_.drafter ? kMaxLogitsRows : 1u) * S::kVocabSize)
        : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    if (base_pos + static_cast<int32_t>(batch) <= budget) {
        if (!maybe_stage_nvme_kv_pages(this, qsa_idx, nullptr, 0u, false,
                                       static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch) - 1), err)) {
            return false;
        }
        if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                     d_b_tmp8192_, d_b_tmp4096_,
                                                     base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                     S::kQsaHeadDim, dev_.stream, err, nullptr, 0, kv,
                                                     qsa_split_buf, branch_split, chunk_split_floats, tree)) {
            return false;
        }
    } else if (batch <= verify_window_cap_) {
        const uint32_t scores_stride = (static_cast<uint32_t>(base_pos) + batch) / S::kIdxCompressRatio + 16u;
        void* par_scratch = (static_cast<size_t>(chunk_split_floats) * sizeof(float) >=
                             kernels::qsa_radix_par_scratch_bytes(8u))
                                ? static_cast<void*>(qsa_split_buf)
                                : nullptr;
        const bool full_idx_scores = (batch <= idx_scores_rows_ && d_idx_scores_ == d_idx_scores_static_ &&
                                      scores_stride <= d_idx_scores_static_cap_blocks_);
        if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                d_idx_scores_, scores_stride, d_idx_cells_,
                                                base_pos, batch, budget,
                                                S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                eps, shared_.w->config.rope_theta, dev_.stream, err, kv, branch_split,
                                                seq_.rope_delta, d_mrope_pos3d_all, full_idx_scores, false, par_scratch, tree)) {
            return false;
        }
        if (!maybe_stage_nvme_kv_pages(this, qsa_idx, d_idx_cells_, batch * static_cast<uint32_t>(budget),
                                       false, static_cast<uint32_t>(base_pos + static_cast<int32_t>(batch) - 1), err)) {
            return false;
        }
        if (!kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                     d_b_tmp8192_, d_b_tmp4096_,
                                                     base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                     S::kQsaHeadDim, dev_.stream, err,
                                                     d_idx_cells_, budget, kv,
                                                     qsa_split_buf, branch_split, chunk_split_floats, tree)) {
            return false;
        }
    } else {
        void* par_scratch = (static_cast<size_t>(chunk_split_floats) * sizeof(float) >=
                             kernels::qsa_radix_par_scratch_bytes(1u))
                                ? static_cast<void*>(qsa_split_buf)
                                : nullptr;
        for (uint32_t t = 0; t < batch; ++t) {
            const int32_t cur_pos = base_pos + static_cast<int32_t>(t);
            const int32_t seq_len = cur_pos + 1;
            const float* qfull_t = d_b_tmp8192_ + t * S::kQsaQProjOut;
            const float* q_t = d_b_hc_gate_ + t * S::kQsaQDim;
            const float* idx_t = d_b_tmp512_ + t * S::kIdxProjOut;
            const int32_t* sel_ptr = nullptr;
            int32_t n_cells = seq_len;
            if (seq_len > budget) {
                if (!kernels::qsa_indexer_select(idx_t, lw.idx_q_ln, nullptr,
                                                 d_idx_scores_, d_idx_cells_, cur_pos, budget,
                                                 S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                 eps, shared_.w->config.rope_theta, dev_.stream, err, kv,
                                                 seq_.rope_delta, d_mrope_pos3d_all, par_scratch)) {
                    return false;
                }
                const int32_t tail_len = seq_len & 3;
                const int32_t need_blocks = (budget - tail_len) >> 2;
                n_cells = (need_blocks << 2) + tail_len;
                sel_ptr = d_idx_cells_;
            }
            if (!maybe_stage_nvme_kv_pages(this, qsa_idx, sel_ptr,
                                           sel_ptr ? static_cast<uint32_t>(n_cells) : 0u,
                                           false, static_cast<uint32_t>(cur_pos), err)) {
                return false;
            }
            if (!kernels::qsa_gqa_decode_i8_gated(q_t, nullptr, nullptr, nullptr, nullptr,
                                                  qfull_t, sel_ptr, d_b_tmp4096_ + t * S::kQsaQDim, n_cells,
                                                  S::kQsaQHeads, S::kQsaKvHeads, S::kQsaHeadDim, dev_.stream, err, kv,
                                                  qsa_split_buf, chunk_split_floats)) {
                return false;
            }
        }
    }
    return forward_chunk_q6_proj(lw.qsa_o, d_b_tmp4096_, d_b_block_out_, batch, err);
}

bool Qwen4Engine::forward_chunk_combine_moe(uint32_t layer_idx,
                                            uint32_t batch,
                                            bool verify_mode,
                                            bool compute_last_logits,
                                            float eps,
                                            const PendingMoeCombine& comb,
                                            bool& attn_xn_ready,
                                            bool& attn_inject_ready,
                                            std::string& err) {
    using S = Qwen4A3BShape;
    if (comb.valid) {
        const float* next_gamma = nullptr;
        const uint16_t* next_block_inject = nullptr;
        if (layer_idx + 1u < S::kNumLayers && (layer_idx + 1u) != S::kPleLayerIndex) {
            next_gamma = shared_.w->layers[layer_idx + 1u].attn_hc.hc_norm;
            next_block_inject = shared_.w->layers[layer_idx + 1u].attn_hc.block_inject;
            attn_xn_ready = true;
        } else if (layer_idx + 1u == S::kNumLayers && (verify_mode || compute_last_logits)) {
            next_gamma = shared_.w->final_hc_mixer.hc_norm;
            attn_xn_ready = true;
        } else {
            attn_xn_ready = false;
        }
        attn_inject_ready = false;
        if (comb.mapped_cpu_out_f16 != nullptr && S::kHiddenSize == 2048u && S::kHcCount == 4u) {
            const bool fuse_next_inj = (next_gamma != nullptr && next_block_inject != nullptr &&
                                        kernels::fuse_router_hc_enabled() && batch <= 32u);
            if (!kernels::moe_combine_mapped_post_residual_rmsnorm(
                    d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                    comb.has_cpu_mask ? comb.mapped_cpu_out_f16 : nullptr,
                    comb.has_gpu_mask, comb.has_cpu_mask, d_b_hc_inject_,
                    next_gamma, next_gamma ? d_b_xn_ : nullptr,
                    S::kHiddenSize, S::kHcCount, eps, batch, dev_.stream, err,
                    fuse_next_inj ? next_block_inject : nullptr,
                    fuse_next_inj ? d_b_hc_inject_ : nullptr)) {
                return false;
            }
            attn_inject_ready = fuse_next_inj;
        } else if (!kernels::moe_combine_post_residual_rmsnorm(
                       d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                       comb.has_cpu_mask ? static_cast<const void*>(d_b_tmp8192_) : nullptr,
                       comb.has_gpu_mask, comb.has_cpu_mask, d_b_hc_inject_,
                       next_gamma, next_gamma ? d_b_xn_ : nullptr,
                       S::kHiddenSize, S::kHcCount, eps, batch, dev_.stream, err, comb.cpu_out_f16)) {
            return false;
        }
        return true;
    }
    if (layer_idx + 1u < S::kNumLayers && (layer_idx + 1u) != S::kPleLayerIndex) {
        if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                               shared_.w->layers[layer_idx + 1u].attn_hc.hc_norm, d_b_xn_,
                                               S::kHiddenSize, S::kHcCount, eps, dev_.stream, err, batch)) {
            return false;
        }
        attn_xn_ready = true;
        attn_inject_ready = false;
        return true;
    }
    if (layer_idx + 1u == S::kNumLayers && (verify_mode || compute_last_logits)) {
        if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                               shared_.w->final_hc_mixer.hc_norm, d_b_xn_,
                                               S::kHiddenSize, S::kHcCount, eps, dev_.stream, err, batch)) {
            return false;
        }
        attn_xn_ready = true;
        attn_inject_ready = false;
        return true;
    }
    if (!kernels::gr_post_residual(d_b_R_, d_b_block_out_, d_b_hc_inject_,
                                   S::kHiddenSize, S::kHcCount, dev_.stream, err, batch)) {
        return false;
    }
    attn_xn_ready = false;
    attn_inject_ready = false;
    return true;
}

bool Qwen4Engine::forward_chunk(const int32_t* token_ids,
                                uint32_t batch,
                                bool compute_last_logits,
                                std::string& err,
                                bool verify_mode,
                                bool greedy_verify,
                                int32_t* verify_argmax_out_dev,
                                int32_t* verify_topk_ids_dev,
                                float* verify_topk_vals_dev,
                                uint32_t verify_topk_k,
                                uint32_t branch_split,
                                const uint16_t* vision_embs_bf16,
                                uint32_t* vision_cursor,
                                uint32_t vision_emb_count,
                                const int32_t* d_mrope_pos3d_all,
                                TreeSpecDesc tree,
                                ForwardChunkOptions* chunk_opts) {
    using S = Qwen4A3BShape;
    assert_gpu_owner_thread();
    if (batch == 0) return true;
    stats_.chunk_forward_tokens += batch;
    const bool b1_redirect = (chunk_opts != nullptr && chunk_opts->b1_graph_redirect);
    if (batch == 1 && !verify_mode && vision_embs_bf16 == nullptr && d_mrope_pos3d_all == nullptr &&
        !b1_redirect) {
        return forward_token_impl(token_ids[0], compute_last_logits, err, chunk_opts);
    }
    if (seq_.pos < 0 || static_cast<uint32_t>(seq_.pos) + batch > shared_.max_ctx) {
        err = "context length exceeded in forward_chunk";
        return false;
    }
    if (verify_mode && (!shared_.drafter || batch > verify_window_cap_)) {
        err = "invalid verify_mode batch size";
        return false;
    }

    // 0. Validate token IDs & compute PLE row IDs upfront at round entry so NVMe io_uring PLE reads
    //    can launch asynchronously before round housekeeping and Layer 0.
    //    Device chunk scratch is sized by chunk_batch_cap (32 on all-VRAM with drafter, 16 on hybrid).
    const uint32_t chunk_batch_cap = std::max<uint32_t>(kMaxPrefillBatch, verify_window_cap_);
    if (batch > chunk_batch_cap) {
        err = "forward_chunk batch exceeds chunk_batch_cap";
        return false;
    }
    std::array<uint64_t, kMaxVerifyWindow * S::kPleNumHeads> ple_rows_stack;
    uint64_t* ple_rows_ptr = ple_rows_stack.data();
    const int32_t init_prev1 = seq_.prev_tok1;
    const int32_t init_prev2 = seq_.prev_tok2;
    int32_t cur_p1 = init_prev1;
    int32_t cur_p2 = init_prev2;
    int32_t next_prev1 = init_prev1;
    int32_t next_prev2 = init_prev2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (tok < 0 || static_cast<uint32_t>(tok) >= S::kVocabSize) {
            err = "token_id out of vocab range: " + std::to_string(tok);
            return false;
        }
        if (tree.has_branch() && t < tree.n_nodes) {
            int32_t tp1 = init_prev1;
            int32_t tp2 = init_prev2;
            if (t > 0u) {
                const uint32_t p = tree.parent[t];
                tp1 = token_ids[p];
                tp2 = (p == 0u) ? init_prev1 : token_ids[tree.parent[p]];
            }
            compute_ple_row_ids(tok, tp1, tp2, shared_.w->ple, ple_rows_ptr + static_cast<size_t>(t) * S::kPleNumHeads);
        } else {
            if (branch_split > 0u && t == branch_split) {
                cur_p2 = init_prev1;
                cur_p1 = token_ids[0];
            }
            compute_ple_row_ids(tok, cur_p1, cur_p2, shared_.w->ple, ple_rows_ptr + static_cast<size_t>(t) * S::kPleNumHeads);
            cur_p2 = cur_p1;
            cur_p1 = tok;
            if (branch_split == 0u || t < branch_split) {
                next_prev2 = next_prev1;
                next_prev1 = tok;
            }
        }
    }

    MutationGuard mut_guard(seq_.engine_state);

    // Snapshot once per round: the resident flag only flips false -> true, so a round that saw it true always
    // takes the RAM copy in submit_decode_ple / fetch_ple_batch_with_cache and may use the flat 40-layer graph.
    const bool ple_ram_round = shared_.w->ple.is_ram_resident();
    // The previous round's H2D from pinned h_b_ple_fp8_ may still be in flight on stream_: fence it before any
    // host write into the buffer (submit_decode_ple / finish_decode_ple / fetch_ple_batch_with_cache).
    auto fence_ple_host_buf = [&]() -> bool {
        if (!dev_.ple_h2d_recorded) return true;
        if (!cuda_event_sync(dev_.ev_ple_h2d, err)) return false;
        dev_.ple_h2d_recorded = false;
        return true;
    };
    ScopedPleWait ple_wait;
    bool ple_prefilled = false;  // submit_decode_ple already completed every row (RAM-resident or all cache hits)
    if (decode_ple_ && batch <= verify_window_cap_) {
        if (!fence_ple_host_buf()) return false;
        if (!submit_decode_ple(ple_rows_ptr, batch, h_b_ple_fp8_, err)) return false;
        if (!ple_ram_round && decode_ple_->count > 0u) {
            ple_wait.io = &shared_.w->ple.io;
        } else {
            ple_prefilled = true;
        }
    }
    if (!wait_commit_on_stream(err)) return false;
    if (shared_.drafter && shared_.drafter->has_pending_commit()) {
        if (!shared_.drafter->flush_pending_commit(dev_.stream, err)) return false;
    }
    // Normally leave unfinished round copies in flight until the next poll.
    if (!drain_round_promotions(/*blocking=*/deterministic_promotions_, err)) return false;
    if (!ensure_kv_pages(static_cast<uint32_t>(seq_.pos) + batch, err)) return false;
    // Guard against mid-round all-VRAM -> hybrid drop (e.g. >128K ctx KV carve): hybrid scratch
    // (h_b_q8_pkt_, resolve_and_run_moe_batch) is sized for kMaxPrefillBatch (16), never >16.
    const bool all_vram_post_kv = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                                   shared_.w->sc6_outlier_count == 0u);
    if (batch > kMaxPrefillBatch && !all_vram_post_kv) {
        err = "forward_chunk: wide batch=" + std::to_string(batch) +
              " requires all-VRAM expert cache (hybrid cap is " + std::to_string(kMaxPrefillBatch) + ")";
        return false;
    }
    // Freeze the expert map only after publishing all outstanding ring copies.
    const bool freeze_map = (verify_mode || free_slot_cursor_ >= S::kTotalExperts) &&
                            (free_slot_cursor_ >= active_expert_slots_ || free_slot_cursor_ >= S::kTotalExperts) &&
                            d_expert_to_slot_ != nullptr;
    if (freeze_map || deterministic_promotions_) {
        if (!drain_promo_ring(/*blocking=*/true, /*update_device_map=*/true, err)) return false;
    }
    if (freeze_map && device_expert_map_dirty_) {
        if (!cuda_copy_h2d_async(d_expert_to_slot_, expert_to_slot_.data(),
                                 S::kTotalExperts * sizeof(int32_t), dev_.stream, err)) {
            return false;
        }
        device_expert_map_dirty_ = false;
    }
    const float eps = shared_.w->config.rms_norm_eps;
    const int32_t base_pos = seq_.pos;

    // 1. Advance n-gram predecessors & gather embeddings into persistent pinned host buffers
    seq_.prev_tok1 = next_prev1;
    seq_.prev_tok2 = next_prev2;
    for (uint32_t t = 0; t < batch; ++t) {
        const int32_t tok = token_ids[t];
        if (vision_embs_bf16 != nullptr && vision_cursor != nullptr &&
            tok == vision_.config().image_token_id) {
            if (*vision_cursor >= vision_emb_count) {
                err = "vision embedding cursor overflow in forward_chunk";
                return false;
            }
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        vision_embs_bf16 + static_cast<size_t>((*vision_cursor)++) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        } else {
            std::memcpy(h_b_emb_ + t * S::kHiddenSize,
                        shared_.w->host_embed_tokens.data() + static_cast<size_t>(tok) * S::kHiddenSize,
                        S::kHiddenSize * sizeof(uint16_t));
        }
    }

    if (!cuda_copy_h2d_async(d_b_emb_bf16_, h_b_emb_, batch * S::kHiddenSize * sizeof(uint16_t), dev_.stream, err)) return false;
    if (!kernels::replicate_embed_bf16_to_hc(d_b_emb_bf16_, d_b_R_, S::kHiddenSize, S::kHcCount, dev_.stream, err, batch)) {
        return false;
    }

    bool ple_batch_fetched = false;
    auto ensure_ple_batch_ready = [&]() -> bool {
        if (ple_batch_fetched) return true;
        ple_batch_fetched = true;
        if (ple_wait.io) {
            if (!finish_decode_ple(h_b_ple_fp8_, err)) return false;
            ple_wait.io = nullptr;
        } else if (!ple_prefilled) {
            if (!fence_ple_host_buf()) return false;
            if (!fetch_ple_batch_with_cache(ple_rows_ptr, batch, h_b_ple_fp8_, err)) return false;
        }
        if (!cuda_copy_h2d_async(d_b_ple_fp8_, h_b_ple_fp8_, batch * S::kPleEmbedDim, dev_.stream, err)) return false;
        if (dev_.ev_ple_h2d != nullptr) {
            if (!cuda_event_record(dev_.ev_ple_h2d, dev_.stream, err)) return false;
            dev_.ple_h2d_recorded = true;
        }
        return true;
    };

    uint32_t gdn_idx = 0;
    uint32_t qsa_idx = 0;
    bool attn_xn_ready = false;
    bool attn_inject_ready = false;

    auto prof_start = [&]() {
        if (profile_ && verify_mode) (void) cuda_event_record(dev_.ev_a, dev_.stream, err);
    };
    auto prof_end = [&](double& acc) {
        if (profile_ && verify_mode) {
            (void) cuda_event_record(dev_.ev_b, dev_.stream, err);
            acc += cuda_event_elapsed_ms(dev_.ev_a, dev_.ev_b);
        }
    };

    // Per-layer pre-MoE CUDA Graphs (40 graphs + CUDA 12.8+ IF conditional nodes) +
    // full 40-layer verify graph hook for all_vram (24-96 GB cards).
    const bool all_vram_g = (active_expert_slots_ >= S::kTotalExperts && free_slot_cursor_ >= S::kTotalExperts &&
                             shared_.w->sc6_outlier_count == 0u);
    // B=1 decode redirected from forward_token(): all_vram only (hybrid GPUs keep forward_token eager).
    const bool b1_decode_g = (!verify_mode && batch == 1u && b1_redirect && all_vram_g);
    // Device-planned MoE needs a frozen, uploaded expert map. `freeze_map` holds once every slot is filled
    // OR every expert is placed: all_vram has free_slot_cursor_ == kTotalExperts < active_expert_slots_,
    // so the old `free_slot_cursor_ >= active_expert_slots_` test never fired a graph on 24-96 GB GPUs.
    const bool dev_plan_ready_g = ((verify_mode || b1_decode_g) && freeze_map &&
                                   shared_.w->expert_cache_vram.base() != nullptr && !device_expert_map_dirty_);
    // Branching rounds (2-branch tree or linear branch_split) graph only on all_vram, in BOTH QSA regimes: the
    // graph-mode indexer (qsa_indexer_select_window with base_pos_dev) and sparse split-KV attention read
    // *base_pos_dev and take branch_split/tree by value, so sparse branching bodies are replay-safe past 2,048 ctx.
    const bool has_branch_g = (branch_split > 0u || tree.has_branch());
    // Auto-on only for all_vram on sm_75+; EXTENSA_DECODE_GRAPH=0/1 overrides everywhere (incl. sm_61, hybrid).
    // All-VRAM linear verify captures wide V=9..32 buckets cleanly with zero eager fallback.
    const uint32_t max_graph_batch = (all_vram_g && verify_mode && !has_branch_g && !dev_.blas.is_sm61())
                                         ? verify_window_cap_
                                         : 8u;
    const bool use_decode_graph = (dev_.decode_graphs.enabled(all_vram_g && !dev_.blas.is_sm61()) && dev_.decode_graphs.is_initialized() &&
                                   dev_plan_ready_g && batch >= 1u && batch <= max_graph_batch &&
                                   (!has_branch_g || all_vram_g) &&
                                   !profile_ && !has_nvme_spilled_kv() && vision_embs_bf16 == nullptr &&
                                   d_mrope_pos3d_all == nullptr && seq_.rope_delta == 0 &&
                                   d_idx_scores_ == d_idx_scores_static_ &&
                                   static_cast<uint64_t>(base_pos + static_cast<int32_t>(batch)) <= kStaticIdxScoresMaxCtx);
    EXTENSA_ASSERT(!use_decode_graph || verify_mode || all_vram_g);

    bool run_layers_loop = true;
    bool is_sparse_now_g = false;
    DecodeGraphKey gkey{};
    std::array<uint32_t, S::kNumLayers> layer_gdn_idx{};
    std::array<uint32_t, S::kNumLayers> layer_qsa_idx{};
    const int32_t budget_g = static_cast<int32_t>(shared_.w->config.indexer_budget);
    const int32_t* d_base_pos_g = dev_.decode_graphs.device_base_pos_ptr();
    const uint32_t static_scores_stride_g = static_cast<uint32_t>(d_idx_scores_cap_blocks_);
    float* qsa_split_buf_g = (d_logits_ != nullptr) ? d_logits_ : d_b_xn_;
    const uint32_t chunk_split_floats_g = (d_logits_ != nullptr)
        ? (static_cast<uint32_t>(shared_.drafter ? kMaxLogitsRows : 1u) * S::kVocabSize)
        : (static_cast<uint32_t>(kMaxPrefillBatch) * S::kHcStreamDim);
    const bool use_sm61_q8_g = dev_.blas.is_sm61();
    auto* d_x_q8_g = reinterpret_cast<uint8_t*>(d_x_bf16_scratch_);
    const size_t x_q8_bytes_g = ((static_cast<size_t>(batch) * S::kHiddenSize) + 255ull) & ~255ull;
    auto* d_x_sc_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_x_bf16_scratch_) + x_q8_bytes_g);
    auto* d_inter_q8_g = reinterpret_cast<uint8_t*>(d_b_moe_inter_);
    const size_t inter_q8_bytes_g = ((static_cast<size_t>(batch) * S::kTopK * S::kMoeInter) + 255ull) & ~255ull;
    auto* d_inter_sc_g = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_b_moe_inter_) + inter_q8_bytes_g);
    uint8_t* cache_base_g = shared_.w->expert_cache_vram.base();

    auto record_ple_and_pre_branch = [&](uint32_t l, std::string& rerr) -> bool {
        const auto& lw = shared_.w->layers[l];
        if (l == S::kPleLayerIndex) {
            if (!kernels::ple_dequant_fp8(d_b_ple_fp8_, shared_.w->ple.weight_scale, d_b_tmp2048_, batch * S::kPleEmbedDim, dev_.stream, rerr))
                return false;
            if (!forward_chunk_q6_proj(shared_.w->ple_key_proj, d_b_tmp2048_, d_b_tmp8192_, batch, rerr)) return false;
            if (!forward_chunk_q6_proj(shared_.w->ple_val_proj, d_b_tmp2048_, d_b_block_out_, batch, rerr)) return false;
            float* ple_norm_buf = verify_mode ? d_verify_ple_norm_ : d_b_xn_;
            if (!kernels::ple_norm_gate_conv_norm(d_b_tmp8192_, d_b_R_, d_b_block_out_,
                                                  shared_.w->ple_norm_key, shared_.w->ple_norm_query, shared_.w->ple_norm_conv,
                                                  ple_norm_buf, d_b_hc_inject_, S::kHiddenSize, S::kHcCount, eps,
                                                  dev_.stream, rerr, batch)) {
                return false;
            }
            if (!kernels::ple_dilated_conv_residual_gated_window(seq_.d_ple_hist, ple_norm_buf, shared_.w->ple_conv1d,
                                                                 d_b_block_out_, d_b_hc_inject_, d_b_R_,
                                                                 S::kHiddenSize, S::kHcCount, batch, dev_.stream, rerr,
                                                                 /*write_hist=*/!verify_mode, branch_split, tree)) {
                return false;
            }
        }
        uint16_t* attn_mixed_f16 = (!use_sm61_q8_g && (batch <= 8u || all_vram_g)) ? d_x_bf16_scratch_ : nullptr;
        const bool attn_inj_ready_g = (all_vram_g && batch > 8u && kernels::fuse_router_hc_enabled() &&
                                       l >= 2u && lw.attn_hc.block_inject != nullptr);
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, rerr,
                                       l >= 2u, attn_mixed_f16, /*inject_ready=*/attn_inj_ready_g)) return false;
        if (shared_.drafter && l > 0u) {
            const int slot = shared_.drafter->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!shared_.drafter->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), dev_.stream, rerr)) return false;
            }
        }
        if (!lw.is_qsa) {
            const uint32_t gi = layer_gdn_idx[l];
            // Verify: immutable state/conv/PLE history (exact commit after accept). B=1 decode: in-place writes
            // through the same d_b_* scratch as the eager non-verify path (zero extra VRAM).
            float* gdn_conv_in = verify_mode
                ? (d_verify_gdn_conv_in_ + static_cast<size_t>(gi) * verify_window_cap_ * S::kGdnQkvDim)
                : d_b_tmp8192_;
            if (batch <= 8u) {
                if (!ops::gemv_q6_gdn_inputs_fused(lw.gdn_qkv, lw.gdn_z, lw.gdn_in_a, lw.gdn_in_b, S::kGdnValHeads,
                                                   d_b_mixed_, gdn_conv_in, d_b_tmp4096_, d_b_small_a_, d_b_small_b_,
                                                   batch, dev_.stream, rerr, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_pair_wide(lw.gdn_qkv, lw.gdn_z, d_b_mixed_, attn_mixed_f16,
                                            gdn_conv_in, d_b_tmp4096_, batch, dev_.stream, rerr)) {
                    return false;
                }
                if (!ops::gemv_bf16_pair_wide(lw.gdn_in_a, lw.gdn_in_b, d_b_mixed_, d_b_small_a_, d_b_small_b_,
                                              batch, S::kGdnValHeads, S::kHiddenSize, dev_.stream, rerr)) {
                    return false;
                }
            }
            float* qkv_base = (verify_mode && d_verify_gdn_qkv_ != nullptr)
                                  ? (d_verify_gdn_qkv_ + static_cast<size_t>(gi) * verify_window_cap_ * S::kGdnQkvDim)
                                  : d_b_xn_;
            float* gate_base = verify_mode
                ? (d_verify_gdn_gate_ + static_cast<size_t>(gi) * verify_window_cap_ * S::kGdnValHeads)
                : d_b_small_a_;
            float* beta_base = verify_mode
                ? (d_verify_gdn_beta_ + static_cast<size_t>(gi) * verify_window_cap_ * S::kGdnValHeads)
                : d_b_small_b_;
            if (!kernels::gdn_conv_silu_preprocess_window(
                    seq_.d_gdn_conv_hist[gi], gdn_conv_in, lw.gdn_conv1d, qkv_base,
                    d_b_small_a_, d_b_small_b_, lw.gdn_dt_bias, lw.gdn_a_negexp, gate_base, beta_base,
                    batch, S::kGdnQkvDim, S::kGdnKeyDim, S::kGdnKeyHeads, S::kGdnValHeads, S::kGdnHeadDim,
                    eps, dev_.stream, rerr, /*write_hist=*/!verify_mode, branch_split, tree)) {
                return false;
            }
            if (shared_.gdn_state_fp16) {
                if (!kernels::gdn_recurrent_window_f16(static_cast<uint16_t*>(seq_.d_gdn_state[gi]),
                                                       qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                       batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                       S::kGdnKeyHeads, S::kGdnValHeads, dev_.stream, rerr,
                                                       d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                       d_b_hc_gate_, branch_split, tree)) {
                    return false;
                }
            } else {
                if (!kernels::gdn_recurrent_window(static_cast<float*>(seq_.d_gdn_state[gi]),
                                                   qkv_base, gate_base, beta_base, d_b_tmp4096_,
                                                   batch, S::kGdnQkvDim, S::kGdnKeyDim,
                                                   S::kGdnKeyHeads, S::kGdnValHeads, dev_.stream, rerr,
                                                   d_b_tmp4096_, lw.gdn_norm, eps, /*write_state=*/!verify_mode,
                                                   d_b_hc_gate_, branch_split, tree)) {
                    return false;
                }
            }
            if (!forward_chunk_q6_proj(lw.gdn_out, d_b_tmp4096_, d_b_block_out_, batch, rerr)) return false;
        } else {
            const uint32_t qi = layer_qsa_idx[l];
            if (batch <= 8u) {
                if (!ops::gemv_q6_qsa_inputs_fused(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk,
                                                   d_b_mixed_, d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                                   batch, dev_.stream, rerr, attn_mixed_f16)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_qsa4_wide(lw.qsa_q, lw.qsa_k, lw.qsa_v, lw.idx_qk, d_b_mixed_, attn_mixed_f16,
                                            d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_, d_b_tmp512_,
                                            batch, dev_.stream, rerr)) {
                    return false;
                }
            }
            const auto kv = kv_view(qi);
            // Branching verify saves raw indexer K rows so the deferred commit replays the winning path.
            float* save_idx_k = (verify_mode && has_branch_g && d_verify_qsa_idx_k_ != nullptr)
                ? (d_verify_qsa_idx_k_ + static_cast<size_t>(qi) * verify_window_cap_ * S::kIdxHeadDim)
                : nullptr;
            if (!kernels::qsa_prep_qkv_rope_i8_window(d_b_tmp8192_, d_b_tmp512_c_, d_b_tmp512_b_,
                                                      lw.qsa_q_norm, lw.qsa_k_norm, d_b_hc_gate_,
                                                      nullptr, nullptr, nullptr, nullptr,
                                                      base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                      S::kQsaHeadDim, S::kQsaRopeDim, eps, shared_.w->config.rope_theta,
                                                      dev_.stream, rerr, kv, branch_split, 0, nullptr, tree, d_base_pos_g)) {
                return false;
            }
            if (!kernels::qsa_indexer_append_k_window(d_b_tmp512_, S::kIdxProjOut, S::kIdxQHeads * S::kIdxHeadDim,
                                                      lw.idx_k_ln, seq_.d_idx_tail[qi], nullptr,
                                                      base_pos, batch, S::kIdxHeadDim, S::kQsaRopeDim,
                                                      eps, shared_.w->config.rope_theta,
                                                      verify_mode ? d_verify_idx_tail_snaps_[0] : nullptr,
                                                      seq_.idx_tail_snap_stride_bytes, seq_.idx_tail_off[qi],
                                                      dev_.stream, rerr, kv, branch_split, save_idx_k, 0, nullptr, tree, 0ull,
                                                      d_base_pos_g)) {
                return false;
            }
        }
        return true;
    };

    auto record_qsa_branch = [&](uint32_t l, bool sparse, std::string& rerr) -> bool {
        const auto& lw = shared_.w->layers[l];
        const uint32_t qi = layer_qsa_idx[l];
        const auto kv = kv_view(qi);
        if (!sparse) {
            return kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                           d_b_tmp8192_, d_b_tmp4096_,
                                                           base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                           S::kQsaHeadDim, dev_.stream, rerr, nullptr, 0, kv,
                                                           qsa_split_buf_g, branch_split, chunk_split_floats_g, tree,
                                                           d_base_pos_g);
        }
        // Sparse body (> 2,048 ctx): branching shapes are baked by value exactly like the eager sparse path.
        const bool full_idx_scores_g = (batch <= idx_scores_rows_ && d_idx_scores_ == d_idx_scores_static_);
        if (!kernels::qsa_indexer_select_window(d_b_tmp512_, S::kIdxProjOut, lw.idx_q_ln, nullptr,
                                                d_idx_scores_, static_scores_stride_g, d_idx_cells_,
                                                base_pos, batch, budget_g,
                                                S::kIdxQHeads, S::kIdxHeadDim, S::kQsaRopeDim,
                                                eps, shared_.w->config.rope_theta, dev_.stream, rerr, kv, branch_split,
                                                0, nullptr, full_idx_scores_g, false, nullptr, tree, d_base_pos_g)) {
            return false;
        }
        return kernels::qsa_gqa_decode_i8_gated_window(d_b_hc_gate_, nullptr, nullptr, nullptr, nullptr,
                                                       d_b_tmp8192_, d_b_tmp4096_,
                                                       base_pos, batch, S::kQsaQHeads, S::kQsaKvHeads,
                                                       S::kQsaHeadDim, dev_.stream, rerr,
                                                       d_idx_cells_, budget_g, kv,
                                                       qsa_split_buf_g, branch_split, chunk_split_floats_g, tree, d_base_pos_g);
    };

    // all_vram flat graphs on large Blackwell: fork the shared expert onto moe_aux_stream_ so it overlaps router ->
    // plan -> grouped experts (captured as a parallel graph branch, joined before moe_combine). Bit-exact: the two
    // branches share only READ-ONLY inputs (d_b_mixed_ + the FP16 copy in d_x_bf16_scratch_ written by the MLP HC
    // read, x_f16_ready=true on both sides) and write disjoint arena buffers:
    //   main: d_b_small_a_, d_b_router_*, d_g_*, d_num_unique_hits_, d_b_moe_inter_, d_b_block_out_
    //   aux : d_b_tmp512_ (FP16 inter), d_b_tmp2048_ (shared out), d_b_small_b_ (shared gate scalar)
    const bool fork_shared_g = (all_vram_g && dev_.moe_aux_stream != nullptr && dev_.ev_moe_fork != nullptr &&
                                dev_.ev_moe_join != nullptr && ops::large_blackwell_decode() && !use_sm61_q8_g &&
                                batch <= verify_window_cap_);

    // Tracks a moe_aux_stream_ fork so every exit path rejoins it onto stream_. During CUDA graph capture an
    // unjoined aux stream makes cudaStreamEndCapture fail with cudaErrorStreamCaptureUnjoined, so an early `false`
    // anywhere between the fork and the join must still emit the join (best effort; the original error wins).
    struct MoeAuxJoinGuard {
        void* main_stream;
        void* aux_stream;
        void* ev_join;
        bool forked = false;
        bool join_recorded = false;
        bool joined = false;
        MoeAuxJoinGuard(void* main, void* aux, void* ev) : main_stream(main), aux_stream(aux), ev_join(ev) {}
        MoeAuxJoinGuard(const MoeAuxJoinGuard&) = delete;
        MoeAuxJoinGuard& operator=(const MoeAuxJoinGuard&) = delete;
        bool join(std::string& err) {
            if (!forked || joined) return true;
            if (!join_recorded) {
                if (!cuda_event_record(ev_join, aux_stream, err)) return false;
                join_recorded = true;
            }
            if (!cuda_stream_wait_event(main_stream, ev_join, err)) return false;
            joined = true;
            return true;
        }
        ~MoeAuxJoinGuard() {
            if (!forked || joined) return;
            std::string dummy_err;
            (void) join(dummy_err);
        }
    };

    auto record_post_attn_to_shared = [&](uint32_t l, bool emit_d2h_and_event, bool fork_shared,
                                          std::string& rerr, MoeAuxJoinGuard* aux_join = nullptr) -> bool {
        const auto& lw = shared_.w->layers[l];
        if (lw.is_qsa) {
            if (!forward_chunk_q6_proj(lw.qsa_o, d_b_tmp4096_, d_b_block_out_, batch, rerr)) return false;
        }
        uint16_t* mlp_mixed_f16 = (!use_sm61_q8_g && (batch <= 8u || all_vram_g)) ? d_x_bf16_scratch_ : nullptr;
        const bool fuse_mlp_inj_g = (batch > 8u && kernels::fuse_router_hc_enabled() && lw.mlp_hc.block_inject != nullptr);
        if (fuse_mlp_inj_g) {
            if (!kernels::gr_post_residual_rmsnorm_inject(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                          d_b_xn_, lw.mlp_hc.block_inject, d_b_hc_inject_,
                                                          S::kHiddenSize, S::kHcCount, eps, dev_.stream, rerr, batch))
                return false;
        } else if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                      d_b_xn_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, rerr, batch)) {
            return false;
        }
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, rerr, /*xn_ready=*/true, mlp_mixed_f16,
                                       /*inject_ready=*/fuse_mlp_inj_g)) return false;
        // The fork requires the FP16 activations to be ready so the shared expert never writes d_x_bf16_scratch_.
        EXTENSA_ASSERT(!fork_shared || mlp_mixed_f16 != nullptr);
        EXTENSA_ASSERT(!fork_shared || aux_join != nullptr);
        auto launch_shared_sliced = [&](void* target_stream) -> bool {
            for (uint32_t off = 0u; off < batch; off += 16u) {
                const uint32_t b = std::min<uint32_t>(16u, batch - off);
                if (!ops::shared_expert_fused_mxfp8_batch(lw.shared_gate, lw.shared_up, lw.shared_down,
                                                          lw.shared_expert_gate,
                                                          d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          d_x_bf16_scratch_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          reinterpret_cast<uint16_t*>(d_b_tmp512_),
                                                          d_b_tmp2048_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          d_b_small_b_ + off, b, target_stream, rerr,
                                                          /*x_f16_ready=*/(mlp_mixed_f16 != nullptr))) {
                    return false;
                }
            }
            return true;
        };
        if (fork_shared) {
            if (!cuda_event_record(dev_.ev_moe_fork, dev_.stream, rerr)) return false;
            if (!cuda_stream_wait_event(dev_.moe_aux_stream, dev_.ev_moe_fork, rerr)) return false;
            aux_join->forked = true;
            if (!launch_shared_sliced(dev_.moe_aux_stream)) return false;
            if (!cuda_event_record(dev_.ev_moe_join, dev_.moe_aux_stream, rerr)) return false;
            aux_join->join_recorded = true;
        }
        if (lw.router_gate_q6.blocks != nullptr) {
            if (batch <= 8u) {
                if (!ops::gemv_q6_batch(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, dev_.stream, rerr, mlp_mixed_f16)) return false;
            } else if (!forward_chunk_q6_proj(lw.router_gate_q6, d_b_mixed_, d_b_small_a_, batch, rerr, mlp_mixed_f16)) {
                return false;
            }
        } else if (batch > 8u) {
            if (!ops::gemv_bf16_verify_tc_b32(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, dev_.stream, rerr))
                return false;
        } else {
            if (!ops::gemv_bf16_batch(lw.router_gate, d_b_mixed_, d_b_small_a_, batch, S::kNumExperts, S::kHiddenSize, dev_.stream, rerr))
                return false;
        }
        if (batch <= 16u) {
            if (!kernels::moe_router_top8_and_plan_batch(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                    cache_base_g, shared_.w->expert_layout.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, rerr)) {
                return false;
            }
        } else {
            if (!ops::moe_router_top8_and_plan_wide(
                    d_b_small_a_, d_b_router_ids_, d_b_router_weights_,
                    d_expert_to_slot_ + static_cast<size_t>(l) * S::kNumExperts,
                    cache_base_g, shared_.w->expert_layout.slot_bytes, batch,
                    d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                    d_g_pair_tok_, d_g_pair_w_, d_num_unique_hits_, dev_.stream, rerr)) {
                return false;
            }
        }
        if (emit_d2h_and_event) {
            if (!cuda_copy_d2h_async(h_b_ids_, d_b_router_ids_, batch * S::kTopK * sizeof(int32_t), dev_.stream, rerr)) return false;
            if (!cuda_copy_d2h_async(h_b_weights_, d_b_router_weights_, batch * S::kTopK * sizeof(float), dev_.stream, rerr)) return false;
            if (!all_vram_g) {
                const bool use_gpu_q8_f16_g = (verify_mode &&
                                               d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr && h_b_cpu_out_f16_ != nullptr &&
                                               !(igpu_enabled_ && dev_.vk_igpu.is_ready()));
                if (use_gpu_q8_f16_g) {
                    const uint32_t q8_ng_g = S::kHiddenSize >> 4;
                    const size_t q8_even_g = static_cast<size_t>(batch) * q8_ng_g * 8u;
                    const size_t q8_odd_g = q8_even_g;
                    const size_t q8_bias_g = q8_even_g * 2u;
                    const size_t q8_scale_g = q8_bias_g + static_cast<size_t>(batch) * q8_ng_g * sizeof(int32_t);
                    const size_t q8_total_g = q8_scale_g + static_cast<size_t>(batch) * q8_ng_g * sizeof(float);
                    if (!kernels::quantize_f32_to_q8_16_interleaved(
                            d_b_mixed_,
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_),
                            reinterpret_cast<int8_t*>(d_b_q8_pkt_ + q8_odd_g),
                            reinterpret_cast<int32_t*>(d_b_q8_pkt_ + q8_bias_g),
                            reinterpret_cast<float*>(d_b_q8_pkt_ + q8_scale_g),
                            S::kHiddenSize, batch, dev_.stream, rerr)) {
                        return false;
                    }
                    if (!cuda_copy_d2h_async(h_b_q8_pkt_, d_b_q8_pkt_, q8_total_g, dev_.stream, rerr)) return false;
                } else {
                    if (!cuda_copy_d2h_async(h_b_mixed_, d_b_mixed_, batch * S::kHiddenSize * sizeof(float), dev_.stream, rerr)) return false;
                }
            }
            if (!cuda_event_record_external(dev_.ev_router, dev_.stream, rerr)) return false;
        }
        if (fork_shared) return true;  // shared expert already queued on moe_aux_stream_ (joined by the caller)
        return launch_shared_sliced(dev_.stream);
    };

    auto record_moe_hits = [&](std::string& rerr) -> bool {
        const auto& el = shared_.w->expert_layout;
        if (use_sm61_q8_g) {
            return ops::nvfp4_experts_batch_grouped_q8(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_x_q8_g, d_x_sc_g, d_inter_q8_g, d_inter_sc_g, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, rerr, /*zero_out=*/true,
                /*x_q8_ready=*/false, /*num_unique_dev=*/d_num_unique_hits_);
        }
        if (batch > 8u) {
            return ops::nvfp4_experts_batch_grouped_wide(
                d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
                std::min<uint32_t>(batch * S::kTopK, S::kNumExperts), d_g_pair_tok_, d_g_pair_w_,
                d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
                batch, S::kHiddenSize, S::kMoeInter,
                el.gate_data_off, el.gate_scale_off,
                el.up_data_off, el.up_scale_off,
                el.down_data_off, el.down_scale_off,
                el.meta_off, dev_.stream, rerr, /*zero_out=*/true,
                /*x_f16_dev=*/d_x_bf16_scratch_,
                /*x_f16_ready=*/true,
                /*num_unique_dev=*/d_num_unique_hits_);
        }
        return ops::nvfp4_experts_batch_grouped(
            d_g_unique_slots_, d_g_unique_off_, d_g_unique_cnt_,
            batch * S::kTopK, d_g_pair_tok_, d_g_pair_w_,
            d_b_mixed_, d_b_moe_inter_, d_b_block_out_,
            batch, S::kHiddenSize, S::kMoeInter,
            el.gate_data_off, el.gate_scale_off,
            el.up_data_off, el.up_scale_off,
            el.down_data_off, el.down_scale_off,
            el.meta_off, dev_.stream, rerr, /*zero_out=*/true,
            /*x_f16_dev=*/d_x_bf16_scratch_,
            /*x_f16_ready=*/true,
            /*num_unique_dev=*/d_num_unique_hits_);
    };

    // Non-verify last-row logits: final_hc_mixer (fused Q6 hc.down + FP8 hc.up/mix, 2 launches) + lm_head.
    // all_vram B=1 decode captures this tail at the end of the flat 40-layer graph (DecodeGraphKey::b1_lmhead_mode):
    //   1 = exact full lm_head into d_logits_ (forward_token(), dump-logits),
    //   2 = greedy fused argmax into d_argmax_id_ (forward_token_and_sample() only), using d_logits_ as scratch.
    const auto& lmh = shared_.w->lm_head;
    // Actual d_logits_ reservation: widened to the B=1 screen scratch on large-Blackwell all_vram no-drafter runs.
    const uint64_t logits_bytes_g = static_cast<uint64_t>(logits_alloc_bytes_);
    const bool lmh_packed_g = (lmh.bf16_ref == nullptr && !lmh.is_nvfp4() && lmh.blocks != nullptr &&
                               lmh.row_scales != nullptr && (lmh.cols & 1023u) == 0u && !dev_.blas.is_sm61() &&
                               d_logits_ != nullptr && d_argmax_id_ != nullptr);
    // Screened argmax (reads only the 68% hi4+gs plane for most rows) needs ~1.5 MiB scratch at batch 1: it fits the
    // 8-row d_logits_ of drafter builds and the widened large-Blackwell no-drafter buffer; any other 1-row (993 KB)
    // buffer takes the bit-identical full-read fused argmax.
    const bool b1_screen_g = (lmh_packed_g && ops::screened_lmhead_enabled() && ops::q6_is_bitplane(lmh) &&
                              ops::gemv_q6_lmhead_screen_scratch_bytes(lmh.rows, lmh.cols, 1u) <= logits_bytes_g);
    const bool b1_argmax_ok_g = (lmh_packed_g &&
                                 static_cast<uint64_t>((lmh.rows + 15u) / 16u) * sizeof(uint64_t) <= logits_bytes_g);
    uint8_t b1_lmhead_mode = 0u;
    const bool b1_greedy_req = (chunk_opts != nullptr && chunk_opts->b1_greedy_requested);
    if (b1_decode_g && use_decode_graph && compute_last_logits) {
        b1_lmhead_mode = (b1_greedy_req && (b1_screen_g || b1_argmax_ok_g)) ? 2u : 1u;
    }
    bool last_logits_in_graph = false;
    auto enqueue_last_logits = [&](uint8_t mode, bool final_xn_ready, std::string& rerr) -> bool {
        EXTENSA_ASSERT(mode == 1u || mode == 2u);
        const auto& hc = shared_.w->final_hc_mixer;
        const float* last_xn = d_xn_;
        if (final_xn_ready) {
            // final_hc_mixer.hc_norm was fused into layer 39's combine (d_b_xn_, per-row 8192-float stride).
            last_xn = d_b_xn_ + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
        } else {
            const float* last_R = d_b_R_ + static_cast<size_t>(batch - 1u) * S::kHcStreamDim;
            if (!kernels::rmsnorm_per_stream(last_R, hc.hc_norm, d_xn_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, rerr))
                return false;
        }
        if (hc.down.bf16_ref == nullptr && hc.up.bf16_ref == nullptr && !dev_.blas.is_sm61()) {
            // d_hc_gate_ (8192 floats) holds the <= 4 KB batch-1 Split-K partial; mixed row -> d_mixed_.
            if (!ops::hc_read_fused_q6_fp8_batch(hc.down, hc.up, last_xn, d_hc_gate_, d_mixed_, 1u, dev_.stream, rerr))
                return false;
        } else {
            if (!ops::gemv_q6(hc.down, last_xn, d_hc_lo_, dev_.stream, rerr)) return false;
            if (!kernels::gr_down_silu(d_hc_lo_, S::kHcLowRank, S::kHcCount, dev_.stream, rerr)) return false;
            if (!ops::gemv_fp8(hc.up, d_hc_lo_, d_hc_gate_, dev_.stream, rerr)) return false;
            if (!kernels::gr_pre_gated_mix(last_xn, d_hc_gate_, d_mixed_, S::kHiddenSize, S::kHcCount, dev_.stream, rerr))
                return false;
        }
        if (mode == 2u) {
            if (b1_screen_g) {
                return ops::gemv_q6_lmhead_screened_argmax_batch(lmh, d_mixed_, 1u, d_logits_, d_argmax_id_,
                                                                 dev_.stream, rerr);
            }
            EXTENSA_ASSERT(b1_argmax_ok_g);
            return ops::gemv_q6_lmhead_argmax_batch(lmh, d_mixed_, 1u, d_logits_, d_argmax_id_, dev_.stream, rerr);
        }
        return ops::gemv_q6(lmh, d_mixed_, d_logits_, dev_.stream, rerr);
    };

    if (use_decode_graph) {
        uint32_t gi = 0u, qi = 0u;
        for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
            layer_gdn_idx[l] = gi;
            layer_qsa_idx[l] = qi;
            if (shared_.w->layers[l].is_qsa) {
                ++qi;
            } else {
                ++gi;
            }
        }
        is_sparse_now_g = (base_pos + static_cast<int32_t>(batch) > budget_g);
        DecodeGraphParams gparams{};
        gparams.base_pos = base_pos;
        gparams.n_tok = batch;
        gparams.is_sparse = is_sparse_now_g ? 1u : 0u;
        gparams.has_hits = 1u;
        gparams.rope_delta = seq_.rope_delta;
        if (!dev_.decode_graphs.update_round_params(gparams, dev_.stream, err)) return false;

        const bool use_gpu_q8_f16_key = (!all_vram_g && verify_mode &&
                                         d_b_q8_pkt_ != nullptr && h_b_q8_pkt_ != nullptr &&
                                         h_b_cpu_out_f16_ != nullptr &&
                                         !(igpu_enabled_ && dev_.vk_igpu.is_ready()));
        gkey = DecodeGraphKey{batch,
                              shared_.q4_kv,
                              shared_.gdn_state_fp16,
                              /*fuse_v2=*/true,
                              shared_.drafter != nullptr,
                              all_vram_g,
                              pdl_enabled(),
                              dev_.blas.is_sm61(),
                              d_idx_scores_,
                              dev_.stream,
                              seq_.d_kv_page_ptrs,
                              seq_.d_idx_page_ptrs,
                              d_verify_gdn_qkv_,
                              use_gpu_q8_f16_key};
        gkey.verify_mode = verify_mode;
        gkey.branch_split = branch_split;
        gkey.single_segment = all_vram_g && ple_ram_round;
        gkey.b1_lmhead_mode = b1_lmhead_mode;
        // The 64 B TreeSpecDesc is passed by value into tree-aware kernels, so its bytes are baked into the graph.
        static_assert(sizeof(TreeSpecDesc) == sizeof(gkey.tree_bytes));
        // det_mask only steers the GPU stochastic acceptance pass (verify_accept_stochastic_kernel), which runs outside
        // the captured forward graph; no forward-pass kernel reads it. Zeroing it in the key is therefore safe and
        // keeps per-round mask changes from spawning duplicate (otherwise identical) graph buckets.
        TreeSpecDesc tree_key = tree;
        tree_key.det_mask = 0u;
        tree_key.flags &= 3u;  // SAM metadata affects verification, never target compute.
        std::memcpy(gkey.tree_bytes.data(), &tree_key, sizeof(TreeSpecDesc));

        if (all_vram_g) {
            DecodeGraphManager::AllVramLayerCallbacks av_cbs{};
            av_cbs.is_qsa_layer = [&](uint32_t l) { return shared_.w->layers[l].is_qsa; };
            av_cbs.record_pre_qsa = [&](uint32_t l, std::string& rerr) {
                return record_ple_and_pre_branch(l, rerr);
            };
            av_cbs.record_qsa_body = [&](uint32_t l, bool sparse, std::string& rerr) {
                return record_qsa_branch(l, sparse, rerr);
            };
            av_cbs.record_post_qsa = [&](uint32_t l, std::string& rerr) -> bool {
                // The guard rejoins moe_aux_stream_ on every early return so graph capture never ends unjoined.
                MoeAuxJoinGuard aux_join(dev_.stream, dev_.moe_aux_stream, dev_.ev_moe_join);
                if (!record_post_attn_to_shared(l, /*emit_d2h_and_event=*/false, fork_shared_g, rerr, &aux_join))
                    return false;
                if (!record_moe_hits(rerr)) return false;
                // Join the shared-expert branch before the combine reads d_b_tmp2048_ / d_b_small_b_.
                if (!aux_join.join(rerr)) return false;
                const uint32_t full_mask = (batch >= 32u) ? 0xFFFFFFFFu : ((1u << batch) - 1u);
                const float* next_gamma = nullptr;
                const uint16_t* next_inj = nullptr;
                if (l + 1u < S::kNumLayers && (l + 1u) != S::kPleLayerIndex) {
                    next_gamma = shared_.w->layers[l + 1u].attn_hc.hc_norm;
                    if (all_vram_g && batch > 8u && kernels::fuse_router_hc_enabled() && (l + 1u) >= 2u) {
                        next_inj = shared_.w->layers[l + 1u].attn_hc.block_inject;
                    }
                } else if (l + 1u == S::kNumLayers) {
                    next_gamma = shared_.w->final_hc_mixer.hc_norm;
                }
                if (next_inj != nullptr) {
                    if (!kernels::moe_combine_mapped_post_residual_rmsnorm(
                            d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                            nullptr, full_mask, 0u, d_b_hc_inject_,
                            next_gamma, next_gamma ? d_b_xn_ : nullptr,
                            S::kHiddenSize, S::kHcCount, eps, batch, dev_.stream, rerr,
                            next_inj, d_b_hc_inject_)) {
                        return false;
                    }
                } else if (!kernels::moe_combine_post_residual_rmsnorm(
                               d_b_R_, d_b_block_out_, d_b_tmp2048_, d_b_small_b_,
                               nullptr, full_mask, 0u, d_b_hc_inject_,
                               next_gamma, next_gamma ? d_b_xn_ : nullptr,
                               S::kHiddenSize, S::kHcCount, eps, batch, dev_.stream, rerr)) {
                    return false;
                }
                return true;
            };
            if (b1_lmhead_mode != 0u) {
                // Layer 39's combine already wrote final_hc_mixer.hc_norm(R) into d_b_xn_ (next_gamma above).
                av_cbs.record_tail = [&](std::string& rerr) -> bool {
                    return enqueue_last_logits(b1_lmhead_mode, /*final_xn_ready=*/true, rerr);
                };
            }
            if (gkey.single_segment) {
                // RAM-resident PLE: the rows were already copied into h_b_ple_fp8_ at round entry, so queue their
                // H2D behind the embedding H2D and replay ONE flat 40-layer graph (no host wait mid-round).
                if (!ensure_ple_batch_ready()) return false;
                if (!dev_.decode_graphs.run_or_capture_all_vram_verify(gkey, is_sparse_now_g, av_cbs, dev_.stream, err)) {
                    return false;
                }
            } else {
                // Segment 0 = layer 0 (needs no PLE) runs on the GPU while the host reaps the PLE rows (NVMe/RAM)
                // and queues their H2D; segment 1 = layers 1..39 (PLE block at layer 1). Restores eager overlap.
                static_assert(S::kPleLayerIndex == 1u, "all_vram graph split assumes the PLE block at layer 1");
                if (!dev_.decode_graphs.run_or_capture_all_vram_segment(gkey, 0u, 0u, S::kPleLayerIndex,
                                                                    is_sparse_now_g, av_cbs, dev_.stream, err)) {
                    return false;
                }
                if (!ensure_ple_batch_ready()) return false;
                if (!dev_.decode_graphs.run_or_capture_all_vram_segment(gkey, 1u, S::kPleLayerIndex, S::kNumLayers,
                                                                    is_sparse_now_g, av_cbs, dev_.stream, err)) {
                    return false;
                }
            }
            if (verify_mode) {
                if (!cuda_event_record(dev_.ev_promo_wait, dev_.stream, err)) return false;
                promo_wait_recorded_ = true;
            }
            stats_.expert_cache_hits += static_cast<uint64_t>(S::kNumLayers) * batch * S::kTopK;
            stats_.decode_expert_hits += static_cast<uint64_t>(S::kNumLayers) * batch * S::kTopK;
            attn_xn_ready = true;
            run_layers_loop = false;
            if (b1_lmhead_mode != 0u) {
                last_logits_in_graph = true;
                if (b1_lmhead_mode == 2u && chunk_opts != nullptr) chunk_opts->b1_greedy_done = true;
            }
        }
    }

    auto enqueue_verify_lm_head = [&](bool final_xn_ready) -> bool {
        (void) greedy_verify;
        prof_start();
        const bool can_wide_lmh = (verify_argmax_out_dev != nullptr && batch > 8u && batch <= verify_window_cap_ &&
                                   shared_.w->lm_head.bf16_ref == nullptr && !shared_.w->lm_head.is_nvfp4() &&
                                   !dev_.blas.is_sm61() && !dev_.blas.is_sm75());
        uint16_t* final_mixed_f16 = can_wide_lmh ? d_x_bf16_scratch_ : nullptr;
        if (!run_hyper_conn_read_batch(shared_.w->final_hc_mixer, batch, /*has_inject=*/false, err, final_xn_ready,
                                       final_mixed_f16)) {
            return false;
        }
        // SGLang capture_final_mix parity: layer 39 taps final_hc_mixer(R) entering lm_head.
        if (shared_.drafter) {
            const int slot39 = shared_.drafter->tap_slot(S::kNumLayers - 1u);
            if (slot39 >= 0) {
                if (!shared_.drafter->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot39), dev_.stream, err)) {
                    return false;
                }
            }
        }
        const bool can_screen = (ops::screened_lmhead_enabled() && ops::q6_is_bitplane(shared_.w->lm_head) &&
                                 shared_.w->lm_head.bf16_ref == nullptr && d_logits_ != nullptr && shared_.drafter != nullptr);
        if (verify_argmax_out_dev != nullptr && batch <= verify_window_cap_) {
            if (shared_.w->lm_head.bf16_ref != nullptr) {
                for (uint32_t off = 0u; off < batch; off += kMaxLogitsRows) {
                    const uint32_t b = std::min<uint32_t>(kMaxLogitsRows, batch - off);
                    if (!ops::gemv_q6_batch(shared_.w->lm_head,
                                            d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                            d_logits_, b, dev_.stream, err)) {
                        return false;
                    }
                    if (!kernels::argmax_batch_f32(d_logits_, b, shared_.w->lm_head.rows, d_b_tmp8192_,
                                                   verify_argmax_out_dev + off, dev_.stream, err)) {
                        return false;
                    }
                }
            } else if (can_wide_lmh) {
                // Single-pass B=9..32 persistent Q6/bitplane lm_head + exact argmax (reads 243 MB vocab ONCE!).
                if (!ops::gemv_q6_lmhead_argmax_b32(shared_.w->lm_head, d_b_mixed_, final_mixed_f16, batch,
                                                    d_b_tmp8192_, verify_argmax_out_dev, dev_.stream, err)) {
                    return false;
                }
            } else if (can_screen) {
                if (!ops::gemv_q6_lmhead_screened_argmax_batch(shared_.w->lm_head, d_b_mixed_, batch,
                                                               d_logits_, verify_argmax_out_dev, dev_.stream, err)) {
                    return false;
                }
            } else {
                for (uint32_t off = 0u; off < batch; off += 8u) {
                    const uint32_t b = std::min<uint32_t>(8u, batch - off);
                    if (!ops::gemv_q6_lmhead_argmax_batch(shared_.w->lm_head,
                                                          d_b_mixed_ + static_cast<size_t>(off) * S::kHiddenSize,
                                                          b, d_b_tmp8192_, verify_argmax_out_dev + off, dev_.stream, err)) {
                        return false;
                    }
                }
            }
        } else if (verify_topk_ids_dev != nullptr && verify_topk_vals_dev != nullptr &&
                   verify_topk_k > 0u && verify_topk_k <= 64u && batch <= kMaxLogitsRows) {
            // d_b_tmp8192_ holds >= 262,144 floats (1 MiB): covers the 336- and 240-CTA grids for all V*k <= 512.
            EXTENSA_ASSERT(ops::gemv_q6_lmhead_topk_scratch_bytes(shared_.w->lm_head.cols, batch, verify_topk_k) <=
                           262144ull * sizeof(float));
            if (!ops::gemv_q6_lmhead_topk_batch(shared_.w->lm_head, d_b_mixed_, batch, verify_topk_k, d_b_tmp8192_,
                                                verify_topk_ids_dev, verify_topk_vals_dev, dev_.stream, err)) {
                return false;
            }
        } else {
            if (batch > kMaxLogitsRows) {
                err = "enqueue_verify_lm_head: full-logits fallback batch=" + std::to_string(batch) +
                      " exceeds kMaxLogitsRows=" + std::to_string(kMaxLogitsRows);
                return false;
            }
            if (!ops::gemv_q6_batch(shared_.w->lm_head, d_b_mixed_, d_logits_, batch, dev_.stream, err)) return false;
        }
        prof_end(stats_.prof_lm_head_ms);
        return true;
    };

    for (uint32_t l = 0; run_layers_loop && l < S::kNumLayers; ++l) {
        const auto& lw = shared_.w->layers[l];

        if (use_decode_graph) {
            if (l == S::kPleLayerIndex) {
                if (!ensure_ple_batch_ready()) return false;
            }
            LayerPreMoeCallbacks cbs{};
            cbs.is_qsa = lw.is_qsa;
            cbs.has_conditional_hits = !use_sm61_q8_g;
            cbs.d_num_unique_hits = d_num_unique_hits_;
            if (!lw.is_qsa) {
                cbs.record_pre_branch = [&](std::string& rerr) -> bool {
                    if (!record_ple_and_pre_branch(l, rerr)) return false;
                    return record_post_attn_to_shared(l, /*emit_d2h_and_event=*/true, /*fork_shared=*/false, rerr);
                };
            } else {
                cbs.record_pre_branch = [&](std::string& rerr) -> bool {
                    return record_ple_and_pre_branch(l, rerr);
                };
                cbs.record_qsa_dense = [&](std::string& rerr) -> bool {
                    return record_qsa_branch(l, /*sparse=*/false, rerr);
                };
                cbs.record_qsa_sparse = [&](std::string& rerr) -> bool {
                    return record_qsa_branch(l, /*sparse=*/true, rerr);
                };
                cbs.record_post_qsa_to_shared = [&](std::string& rerr) -> bool {
                    return record_post_attn_to_shared(l, /*emit_d2h_and_event=*/true, /*fork_shared=*/false, rerr);
                };
            }
            cbs.record_moe_hits = record_moe_hits;
            cbs.record_moe_zero = [&](std::string& rerr) -> bool {
                return cuda_memset_zero_async(d_b_block_out_, batch * S::kHiddenSize * sizeof(float), dev_.stream, rerr);
            };
            if (!dev_.decode_graphs.run_or_capture_layer_pre_moe(gkey, l, is_sparse_now_g, cbs, dev_.stream, err)) {
                return false;
            }
            if (l == 0u && !ple_wait.io) {
                if (!ensure_ple_batch_ready()) return false;
            }
        } else {

        // Layer 1 PLE block (fully batched; fuses 4 norm/gate launches into 1)
        if (l == S::kPleLayerIndex) {
            if (!ensure_ple_batch_ready()) return false;
            prof_start();
            if (!forward_chunk_layer_ple(batch, verify_mode, branch_split, tree, eps, err)) return false;
            prof_end(stats_.prof_ple_gpu_ms);
        }

        // Attention Hyper-Connection Read
        uint16_t* attn_mixed_f16 = (!dev_.blas.is_sm61() && (batch <= 8u || all_vram_g)) ? d_x_bf16_scratch_ : nullptr;
        prof_start();
        if (!run_hyper_conn_read_batch(lw.attn_hc, batch, /*has_inject=*/true, err, attn_xn_ready, attn_mixed_f16,
                                       /*inject_ready=*/attn_inject_ready)) return false;
        attn_xn_ready = false;
        attn_inject_ready = false;
        prof_end(stats_.prof_hc_ms);
        // Qwen4-DFlash2 expects the learned HC mixed attention input entering layer l (for target_layer_id = l-1)!
        if (shared_.drafter && l > 0) {
            const int slot = shared_.drafter->tap_slot(l - 1u);
            if (slot >= 0) {
                if (!shared_.drafter->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot), dev_.stream, err)) return false;
            }
        }

        if (!lw.is_qsa) {
            prof_start();
            if (!forward_chunk_layer_gdn(l, gdn_idx, batch, verify_mode, branch_split, tree, attn_mixed_f16, eps, err)) {
                return false;
            }
            prof_end(stats_.prof_gdn_ms);
            ++gdn_idx;
        } else {
            prof_start();
            if (!forward_chunk_layer_qsa(l, qsa_idx, batch, verify_mode, base_pos, branch_split, tree,
                                         d_mrope_pos3d_all, attn_mixed_f16, eps, err)) {
                return false;
            }
            prof_end(stats_.prof_qsa_ms);
            ++qsa_idx;
        }

        // Fused Attention HC Write + MLP HC RMSNorm (+ inline block_inject) + Fused MLP HC Read!
        uint16_t* mlp_mixed_f16 = (!dev_.blas.is_sm61() && (batch <= 8u || all_vram_g)) ? d_x_bf16_scratch_ : nullptr;
        prof_start();
        const bool fuse_mlp_inj = kernels::fuse_router_hc_enabled() && batch <= 32u && lw.mlp_hc.block_inject != nullptr;
        if (fuse_mlp_inj) {
            if (!kernels::gr_post_residual_rmsnorm_inject(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                          d_b_xn_, lw.mlp_hc.block_inject, d_b_hc_inject_,
                                                          S::kHiddenSize, S::kHcCount, eps, dev_.stream, err, batch))
                return false;
        } else {
            if (!kernels::gr_post_residual_rmsnorm(d_b_R_, d_b_block_out_, d_b_hc_inject_, lw.mlp_hc.hc_norm,
                                                   d_b_xn_, S::kHiddenSize, S::kHcCount, eps, dev_.stream, err, batch))
                return false;
        }
        if (!run_hyper_conn_read_batch(lw.mlp_hc, batch, /*has_inject=*/true, err, /*xn_ready=*/true, mlp_mixed_f16,
                                       /*inject_ready=*/fuse_mlp_inj))
            return false;
        prof_end(stats_.prof_hc_ms);

        // Only the synchronous path fetches before Layer 0 MoE.
        if (l == 0 && !ple_wait.io) {
            if (!ensure_ple_batch_ready()) return false;
        }
        }

        // Batched MoE (grouped GPU hits + grouped CPU misses)
        const bool defer_combine = (verify_mode && !profile_ && batch <= 32u);
        PendingMoeCombine comb{};
        comb.defer_combine = defer_combine;
        prof_start();
        if (!resolve_and_run_moe_batch(l, batch, err, verify_mode, use_decode_graph,
                                       (!dev_.blas.is_sm61() && (batch <= 8u || all_vram_g)), &comb)) {
            return false;
        }
        prof_end(stats_.prof_moe_gpu_ms);

        // Record ev_promo_wait_ immediately after Layer 39 MoE finishes on stream_, then launch
        // final_hc_mixer + lm_head BEFORE host victim planning & batched DMA so planning is 100% off the critical path!
        if (l + 1u == S::kNumLayers && verify_mode) {
            if (!cuda_event_record(dev_.ev_promo_wait, dev_.stream, err)) return false;
            promo_wait_recorded_ = true;
        }

        // Fused MoE Combine + MLP HC Write + next layer's Attn HC (or final_hc_mixer) RMSNorm!
        prof_start();
        if (!forward_chunk_combine_moe(l, batch, verify_mode, compute_last_logits, eps, comb,
                                       attn_xn_ready, attn_inject_ready, err)) {
            return false;
        }
        prof_end(stats_.prof_hc_ms);
    }

    if (verify_mode) {
        // Compute exact Q6_32 lm_head for ALL `batch` verify rows in ONE weight read!
        // Bit-exact screened lm_head reads ONLY hi4+gs (68% of bytes) and rescores survivors in exact FP16-TC order!
        // Reuses free d_logits_ (7.58 MiB when drafter active) as zero-extra-VRAM screen scratch (~5.20 MiB max).
        if (!enqueue_verify_lm_head(attn_xn_ready)) return false;
        // Off-path promotion planning + batched DMA submission while GPU runs lm_head + DFlash2::draft()!
        if (!flush_round_promotions(err)) return false;
    } else {
        if (shared_.drafter) {
            const int slot39 = shared_.drafter->tap_slot(S::kNumLayers - 1u);
            if (slot39 >= 0) {
                if (last_logits_in_graph && batch == 1u) {
                    // Graph tail already ran final_hc_mixer into d_mixed_ for B=1 decode.
                    if (!shared_.drafter->record_tap_mixed(d_mixed_, 1u, static_cast<uint32_t>(slot39), dev_.stream, err))
                        return false;
                } else {
                    if (!run_hyper_conn_read_batch(shared_.w->final_hc_mixer, batch, /*has_inject=*/false, err, attn_xn_ready))
                        return false;
                    if (!shared_.drafter->record_tap_mixed(d_b_mixed_, batch, static_cast<uint32_t>(slot39), dev_.stream, err))
                        return false;
                }
            }
            if (!shared_.drafter->commit(batch, base_pos, dev_.stream, err)) return false;
        }
        if (compute_last_logits && !last_logits_in_graph) {
            if (!enqueue_last_logits(/*mode=*/1u, attn_xn_ready, err)) return false;
        }
    }

    seq_.pos += static_cast<int32_t>(batch);
    const size_t old_hist = seq_.history_tokens.size();
    for (uint32_t t = 0; t < batch; ++t) seq_.history_tokens.push_back(token_ids[t]);
    if (!verify_mode) ngram_index_range(old_hist, seq_.history_tokens.size());
    stats_.tokens_processed += batch;
    mut_guard.commit();
    EXTENSA_ASSERT(seq_.pos > 0 && static_cast<size_t>(seq_.pos) == seq_.history_tokens.size());
    return true;
}

}  // namespace extensa::models::qwen4_moe
