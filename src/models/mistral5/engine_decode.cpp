#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/core/spec_rej_log.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <cuda_runtime.h>

namespace extensa::models::mistral5 {
using namespace kernels;
namespace gpu = extensa::ops;
using extensa::kit::RouteGuard;

namespace {

using SteadyClock = std::chrono::steady_clock;

// Zero-allocation per-thread scratch & round-timing state for 3-tier hybrid verify,
// tail promotions, and full-vocab stochastic fallback verification.
struct DecodeRoundScratch {
    double cpu_miss_ms{0.0};
    double nvme_miss_ms{0.0};
    SteadyClock::time_point cpu_submit_ts{};
    bool cpu_timer_active{false};
    bool route_uses_pin{false};
    bool cpu_partial_in_pin{false};

    std::vector<extensa::kit::ExpertTierManager::RouteHit> vram_hits;
    std::vector<extensa::kit::ExpertTierManager::RouteHit> ram_hits;
    std::vector<extensa::kit::ExpertTierManager::RouteHit> ssd_misses;
    std::vector<uint32_t> inv_pair_pos;
    std::vector<float> hit_weights;
    std::vector<uint32_t> wave_pair_tok;
    std::vector<float> cpu_chunk_partial;
    std::vector<float> gpu_tile_host;
    std::vector<uint8_t> evict_raw_buf;
    std::vector<uint8_t> evict_compact_buf;
    std::vector<std::pair<int32_t, float>> target_dist;

    // Zero-sync per-layer recent expert picks for L-1 CPU L3 WarmList (B<=2) & demand-gated L-3 NVMe lookahead.
    static constexpr uint32_t kMaxLookaheadLayers = 64u;
    static constexpr uint32_t kMaxLookaheadIds = 16u;
    std::array<std::array<int32_t, kMaxLookaheadIds>, kMaxLookaheadLayers> prev_layer_ids{};
    std::array<uint32_t, kMaxLookaheadLayers> prev_layer_cnt{};

    void record_layer_picks(uint32_t layer, const int32_t* ids, uint32_t count) noexcept {
        if (layer >= kMaxLookaheadLayers || !ids || count == 0u) return;
        const uint32_t take = std::min<uint32_t>(count, kMaxLookaheadIds);
        std::memcpy(prev_layer_ids[layer].data(), ids, static_cast<size_t>(take) * sizeof(int32_t));
        prev_layer_cnt[layer] = take;
    }

    void reset_timers() noexcept {
        cpu_miss_ms = 0.0;
        nvme_miss_ms = 0.0;
        cpu_timer_active = false;
    }

    void finish_cpu_timer() noexcept {
        if (cpu_timer_active) {
            cpu_miss_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - cpu_submit_ts).count();
            cpu_timer_active = false;
        }
    }
};

DecodeRoundScratch& round_scratch() {
    thread_local DecodeRoundScratch scratch;
    return scratch;
}

double lookup_draft_q_prob(const extensa::kit::DraftPosDist* draft_dists,
                           const int32_t* draft_ids,
                           bool has_stoch_draft,
                           uint32_t r,
                           int32_t tok_id) {
    if (!has_stoch_draft || draft_dists == nullptr)
        return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const auto& qd = draft_dists[r];
    const uint32_t cnt = std::min<uint32_t>(qd.count, extensa::kit::DraftPosDist::kMaxK);
    if (cnt == 0u)
        return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    double sum_all = 0.0;
    double s = 0.0;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const double p = static_cast<double>(qd.probs[i]);
        sum_all += p;
        if (qd.ids[i] == tok_id)
            s += p;
    }
    return (sum_all > 0.0) ? (s / sum_all) : 0.0;
}

bool build_exact_target_dist(std::vector<float>& logits,
                             std::vector<int32_t>& order,
                             uint32_t vocab_size,
                             const SamplingParams& p,
                             float min_p,
                             std::span<const int32_t> recent,
                             std::vector<std::pair<int32_t, float>>& out_dist,
                             std::string& err) {
    out_dist.clear();
    if (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f) {
        for (int32_t token : recent) {
            if (static_cast<uint32_t>(token) < vocab_size) {
                float& value = logits[static_cast<size_t>(token)];
                value *= (value < 0.0f) ? p.repetition_penalty : (1.0f / p.repetition_penalty);
            }
        }
    }
    size_t count = 0u;
    for (int32_t id = 0; id < static_cast<int32_t>(vocab_size); ++id) {
        if (std::isfinite(logits[static_cast<size_t>(id)]))
            order[count++] = id;
    }
    if (count == 0u) {
        err = "no allowed finite logits";
        return false;
    }
    auto cmp = [&](int32_t a, int32_t b) {
        const float la = logits[static_cast<size_t>(a)];
        const float lb = logits[static_cast<size_t>(b)];
        return la == lb ? a < b : la > lb;
    };
    auto first = order.begin();
    if (p.temperature <= 0.0f) {
        const int32_t best = *std::min_element(first, first + static_cast<std::ptrdiff_t>(count), cmp);
        out_dist.emplace_back(best, 1.0f);
        return true;
    }
    if (min_p > 0.0f) {
        const float peak_raw =
            logits[static_cast<size_t>(*std::min_element(first, first + static_cast<std::ptrdiff_t>(count), cmp))];
        const float floor_logit = peak_raw + p.temperature * std::log(min_p) - 1e-3f;
        count = static_cast<size_t>(
            std::partition(first, first + static_cast<std::ptrdiff_t>(count),
                           [&](int32_t id) { return logits[static_cast<size_t>(id)] >= floor_logit; }) -
            first);
    }
    size_t k = (p.top_k > 0) ? std::min<size_t>(count, static_cast<size_t>(p.top_k)) : count;
    std::partial_sort(first, first + static_cast<std::ptrdiff_t>(k),
                      first + static_cast<std::ptrdiff_t>(count), cmp);
    const float peak = logits[static_cast<size_t>(order[0])];
    const float inv_t = 1.0f / std::max(p.temperature, 1e-6f);
    double sum = 0.0;
    for (size_t j = 0u; j < k; ++j) {
        float& v = logits[static_cast<size_t>(order[j])];
        v = std::exp((v - peak) * inv_t);
        if (min_p > 0.0f && v < min_p && j > 0u) {
            k = j;
            break;
        }
        sum += static_cast<double>(v);
    }
    double mass = 0.0;
    size_t keep = 0u;
    do {
        mass += static_cast<double>(logits[static_cast<size_t>(order[keep++])]);
    } while (keep < k && mass < static_cast<double>(p.top_p) * sum);
    const double inv_mass = (mass > 0.0) ? (1.0 / mass) : (1.0 / static_cast<double>(std::max<size_t>(1u, keep)));
    out_dist.reserve(keep);
    for (size_t j = 0u; j < keep; ++j) {
        const int32_t id = order[j];
        out_dist.emplace_back(id, static_cast<float>(static_cast<double>(logits[static_cast<size_t>(id)]) * inv_mass));
    }
    return true;
}

}  // namespace

bool Mistral5Engine::linear(const Matrix& w, const float* x, float* y, uint32_t n, std::string& err,
                            void* stream, const gpu::Q8_1Vec* x_q8, const float* x_rht) {
    auto s = stream ? stream : stream_;
    const float* x_in = x;
    if (w.rht128) {
        if (x_rht != nullptr) {
            x_in = x_rht;
        } else {
            float* rot_dst = (s == moe_aux_stream_) ? route_x_rht_ : x_rht_;
            if (!rot_dst || w.cols > cfg_.dim) {
                err = "linear: missing RHT-128 activation scratch buffer";
                return false;
            }
            if (!gpu::rht128_rotate_f32(x, rot_dst, n, w.cols, s, err))
                return false;
            x_in = rot_dst;
        }
    }
    if (n == 1) {
        if (w.bf)
            return gpu::gemv_bf16(w.bf, x_in, y, w.rows, w.cols, s, err);
        if (w.mx.data)
            return gpu::gemv_mxfp8(w.mx, x_in, y, s, err);
        if (w.q6_256.blocks)
            return gpu::gemv_q6_256_batch_exact(w.q6_256, x_in, y, 1u, s, err);
        if (w.nvfp4.data)
            return gpu::gemv_nvfp4_batch_exact(w.nvfp4, x_in, y, 1u, s, err);
        if (x_q8 && x_q8->q && !w.rht128 && w.q6.blocks && !gpu::q6_is_bitplane(w.q6) &&
            !gpu::q6_is_colmajor(w.q6) && gpu::q6_dp4a_enabled())
            return gpu::gemv_q6_dp4a_prequant(w.q6, *x_q8, y, 1u, s, err);
        return gpu::gemv_q6(w.q6, x_in, y, s, err);
    }
    // A verify window must preserve bit-identical FP32 outputs vs B=1 decode across B=2..32:
    // Mistral 5's BF16 wide residual (1 ULP = 3.9e-3) turns even ~2e-7 TC rounding drift into
    // discrete BF16 ULP flips that avalanche across 72 layers x 32 steps on free-form text.
    // SMEM-staged exact batch kernels are 0-ULP bit-identical to B=1 decode.
    if (verifying_) {
        if (w.bf)
            return gpu::gemv_bf16_batch_exact(w.bf, x_in, y, n, w.rows, w.cols, s, err);
        if (w.q6_256.blocks)
            return gpu::gemv_q6_256_batch_exact(w.q6_256, x_in, y, n, s, err);
        if (w.nvfp4.data)
            return gpu::gemv_nvfp4_batch_exact(w.nvfp4, x_in, y, n, s, err);
        if (w.q6.blocks) {
            if (n <= 8u && x_q8 && x_q8->q && !w.rht128 && !gpu::q6_is_bitplane(w.q6) &&
                !gpu::q6_is_colmajor(w.q6) && gpu::q6_dp4a_enabled())
                return gpu::gemv_q6_dp4a_prequant(w.q6, *x_q8, y, n, s, err);
            return gpu::gemv_q6_batch_exact(w.q6, x_in, y, n, s, err);
        }
        // This batch kernel runs the single-row arithmetic for each row. Small wide matrices use another one.
        if (w.mx.data && !(w.rows <= 512 && w.cols >= 2048))
            return gpu::gemv_mxfp8_batch(w.mx, x_in, y, n, s, err);
        for (uint32_t row = 0; row < n; ++row) {
            const float* row_rht = w.rht128 ? (x_in + size_t(row) * w.cols) : nullptr;
            if (!linear(w, x + size_t(row) * w.cols, y + size_t(row) * w.rows, 1, err, stream, nullptr, row_rht))
                return false;
        }
        return true;
    }
    if (w.bf)
        return blas_.gemm_bf16_batch(w.bf, x_in, y, n, w.rows, w.cols, ws_x_, s, err);
    if (w.mx.data)
        return blas_.gemm_mxfp8_batch(w.mx, x_in, y, n, ws_w_, ws_x_, s, err);
    if (w.q6_256.blocks)
        return blas_.gemm_q6_256_batch(w.q6_256, x_in, y, n, ws_w_, ws_x_, s, err);
    if (w.nvfp4.data)
        return blas_.gemm_nvfp4_batch(w.nvfp4, x_in, y, n, ws_w_, ws_x_, s, err);
    return blas_.gemm_q6_batch(w.q6, x_in, y, n, ws_w_, ws_x_, s, err);
}

bool Mistral5Engine::mix_gdp(const Block& b, uint32_t n, std::string& err) {
    auto stride = b.qkv_gate.rows, ab = b.decay_beta.rows;
    auto qkv = q_, decay = ab_;
    if (verifying_) {
        // The replay after acceptance reads these again.
        size_t row = size_t(verify_layer_) * window_rows();
        qkv = verify_qkv_ + row * stride;
        decay = verify_ab_ + row * ab;
    }
    auto beta = decay + g_.h_v, z = qkv + g_.qkv_channels();
    gpu::Q8_1Vec xq{};
    const gpu::Q8_1Vec* xq_ptr = nullptr;
    if (!bulk_n_ && x_q8_buf_ && gpu::q6_dp4a_enabled() && (n == 1u || (verifying_ && n <= 8u))) {
        xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, cfg_.dim, false);
        xq_ptr = &xq;
    }
    const float* xr = (!bulk_n_ && b.qkv_gate.rht128) ? x_rht_ : nullptr;
    // b.qkv_gate uses fused RHT-128 x_rht_ (0 extra launches); b.decay_beta MUST stay unrotated x_.
    if (!linear(b.qkv_gate, x_, qkv, n, err, nullptr, xq_ptr, xr) || !linear(b.decay_beta, x_, decay, n, err))
        return false;
    if (n == 1 || verifying_) {
        if (!gdp_decode_fused(b.state, b.ring, b.conv, qkv, decay, beta, b.alog, b.dt, z, b.onorm, out_, g_, n, stride, ab,
                              ab, stride, g_.z_dim(), !verifying_, stream_, err))
            return false;
    } else {
        // WY applies the Mamba-2 gate and grouped RMSNorm when z and gamma are supplied.
        if (!gdp_conv_silu_prefill(b.ring, q_, b.conv, conv_, g_, n, stride, g_.qkv_channels(), true, stream_, err) ||
            !gdp_wy_prefill(b.state, conv_, ab_, beta, b.alog, b.dt, z, b.onorm, out_, wy_, g_, n, g_.qkv_channels(),
                            ab, ab, stride, g_.z_dim(), true, stream_, err))
            return false;
    }
    if (b.wo.rht128) {
        // out_ is dead after b.wo; warp-synchronous in-place RHT-128 supports arbitrary z_dim % 128 == 0.
        if (!gpu::rht128_rotate_f32(out_, out_, n, b.wo.cols, stream_, err))
            return false;
        return linear(b.wo, out_, delta_, n, err, nullptr, nullptr, out_);
    }
    return linear(b.wo, out_, delta_, n, err);
}

bool Mistral5Engine::mix_dsa(const Block& b, uint32_t n, uint32_t pos, std::string& err, bool keys_only) {
    const auto& d = cfg_.dsa;
    const bool is_mtp = (&b == &mtp_);
    const uint32_t topk = is_mtp ? cfg_.mtp.topk : cfg_.dsa.topk;
    const uint32_t heads = is_mtp ? cfg_.mtp.indexer_heads : cfg_.dsa.indexer_heads;
    auto s = stream_;
    // Query live KV/Indexer views on every call so ops_dsa.cu sees dynamic has_host_pages + Fp8_528_Split.
    uint32_t dsa_idx = b.kv.layer_idx;
    if (!is_mtp && !blocks_.empty()) {
        const ptrdiff_t diff = &b - blocks_.data();
        if (diff >= 0 && static_cast<size_t>(diff) < cfg_.blocks.size())
            dsa_idx = cfg_.blocks[static_cast<size_t>(diff)].dsa_index;
    }
    const kernels::DsaKvView kv_view = is_mtp ? mtp_kv_view() : block_kv_view(b, dsa_idx);
    const kernels::DsaIdxKvView idx_view = is_mtp ? mtp_idx_view() : block_idx_view(b, dsa_idx);

    gpu::Q8_1Vec xq{};
    const gpu::Q8_1Vec* xq_ptr = nullptr;
    if (!is_mtp && !bulk_n_ && x_q8_buf_ && gpu::q6_dp4a_enabled() && (n == 1u || (verifying_ && n <= 8u))) {
        xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, cfg_.dim, false);
        xq_ptr = &xq;
    }
    const float* xr = (!is_mtp && !bulk_n_) ? x_rht_ : nullptr;
    if (is_mtp && x_rht_ && (b.wk.rht128 || b.wv.rht128 || (!keys_only && b.wq.rht128))) {
        if (!gpu::rht128_rotate_f32(x_, x_rht_, n, cfg_.dim, s, err))
            return false;
        xr = x_rht_;
    }
    const int32_t* dyn_pos = (capturing_ && dsa_graph_active_ && !is_mtp && graphs_.device_params())
                                 ? &graphs_.device_params()->base_pos
                                 : nullptr;
    // wk/wv/wq use rotated xr when rht128; ik, q_input_norm, iq, and idx_weights MUST use unrotated x_.
    if (!linear(b.wk, x_, k_, n, err, nullptr, xq_ptr, xr) ||
        !linear(b.wv, x_, v_, n, err, nullptr, xq_ptr, xr) ||
        !dsa_kv_append(k_, v_, false, kv_view, pos, n, s, err, dyn_pos) ||
        !linear(b.ik, x_, ik_, n, err, nullptr, xq_ptr) ||
        !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, idx_view, pos, n, d.indexer_eps, s, err, dyn_pos))
        return false;
    if (keys_only)
        return true;
    if (!linear(b.wq, x_, q_, n, err, nullptr, xq_ptr, xr))
        return false;
    const int32_t* selection = nullptr;
    if (pos + n > topk) {
        if (!dsa_layernorm(x_, false, b.qgamma, b.qbias, nullptr, norm_, cfg_.dim, n, d.indexer_eps, s, err) ||
            !linear(b.iq, norm_, iq_, n, err) ||
            !dsa_indexer_weights_proj_f32(x_, false, b.idx_weights, raw_, cfg_.dim, heads, n, s, err) ||
            !dsa_indexer_prep_q(iq_, false, raw_, fp8_, scaled_, heads, n, s, err))
            return false;
        const uint32_t srows = score_rows();
        for (uint32_t t = 0; t < n; t += srows) {
            const uint32_t rows = std::min(srows, n - t);
            auto select = [&] {
                const bool use_tiled_select = (n == 1 || verifying_);
                if (!use_tiled_select || pos + n < kTiledSelectMinSeq)
                    return dsa_indexer_topk_select(scores_, max_ctx(), selected_ + size_t(t) * topk, pos + t, rows,
                                                   topk, s, err);
                for (uint32_t j = 0; j < rows; ++j) {
                    const float* row = scores_ + size_t(j) * max_ctx();
                    auto* out = selected_ + size_t(t + j) * topk;
                    const uint32_t seq = pos + t + j + 1;
                    if (!(seq >= kTiledSelectMinSeq
                              ? dsa_indexer_topk_select_tiled(row, out, seq, topk, select_, s, err)
                              : dsa_indexer_topk_select(row, max_ctx(), out, seq - 1, 1, topk, s, err)))
                        return false;
                }
                return true;
            };
            if (!dsa_indexer_score_fp8(fp8_ + size_t(t) * heads * 128, scaled_ + size_t(t) * heads, idx_view, scores_,
                                       max_ctx(), pos + t, rows, heads, topk, s, err) ||
                !select())
                return false;
        }
        selection = selected_;
        // Capture sparse top-K indexer snapshot for DFly2's aliased target_index_layer blocks.
        if (!is_mtp && dfly2_active_ && !blocks_.empty()) {
            const ptrdiff_t bdiff = &b - blocks_.data();
            if (bdiff >= 0 && static_cast<size_t>(bdiff) < dfly2_block_sel_slot_.size()) {
                const int8_t slot = dfly2_block_sel_slot_[static_cast<size_t>(bdiff)];
                if (slot >= 0) {
                    if (verifying_ && dfly2_sel_work_ != nullptr) {
                        const uint32_t win = window_rows();
                        if (n <= win &&
                            !cuda_copy_d2d_async(dfly2_sel_work_ + static_cast<size_t>(slot) * win * topk,
                                                 selected_, static_cast<uint64_t>(n) * topk * sizeof(int32_t), s, err))
                            return false;
                    } else if (!verifying_ && dfly2_sel_snap_ != nullptr) {
                        if (!cuda_copy_d2d_async(dfly2_sel_snap_ + static_cast<size_t>(slot) * topk,
                                                 selected_ + static_cast<size_t>(n - 1u) * topk,
                                                 static_cast<uint64_t>(topk) * sizeof(int32_t), s, err))
                            return false;
                    }
                }
            }
        }
    }
    if (!is_mtp && kv_pager_active_ && kv_pager_.has_nvme_spilled_pages()) {
        const bool all_sparse = (selection != nullptr && pos >= topk);
        if (!kv_pager_.stage_nvme_pages(dsa_idx, all_sparse ? selection : nullptr,
                                        all_sparse ? (n * topk) : 0u, pos + n - 1u, s, err))
            return false;
    }
    if (n == 1 || verifying_) {
        if (dyn_pos != nullptr) {
            const uint32_t splits = (dsa_graph_mode_ == 2u) ? kDsaSplits : 1u;
            if (!dsa_mqa_decode(q_, false, kv_view, nullptr, out_, false, pos, n, d.n_heads, topk,
                                kDsaDefaultSoftmaxScale, split_, splits, s, err, dyn_pos))
                return false;
        } else {
            // A window crossing the split threshold needs both single-token reduction orders.
            const uint32_t prefix = pos < kDsaSplitMinPos ? std::min(n, kDsaSplitMinPos - pos) : 0u;
            if (prefix && !dsa_mqa_decode(q_, false, kv_view, selection, out_, false, pos, prefix, d.n_heads, topk,
                                          kDsaDefaultSoftmaxScale, split_, 1, s, err))
                return false;
            if (prefix < n) {
                const size_t offset = size_t(prefix) * d.n_heads * kDsaHeadDim;
                const auto* indices = selection ? selection + size_t(prefix) * topk : nullptr;
                if (!dsa_mqa_decode(q_ + offset, false, kv_view, indices, out_ + offset, false, pos + prefix, n - prefix,
                                    d.n_heads, topk, kDsaDefaultSoftmaxScale, split_, kDsaSplits, s, err))
                    return false;
            }
        }
    } else if (!dsa_mqa_prefill(q_, false, kv_view, selection, out_, false, pos, n, d.n_heads, topk,
                                kDsaDefaultSoftmaxScale,
                                (bulk_n_ && !(kv_pager_active_ && kv_pager_.has_nvme_spilled_pages())) ? kv_ws_ : nullptr,
                                s, err))
        return false;
    if (b.wo.rht128) {
        if (!gpu::rht128_rotate_f32(out_, out_, n, b.wo.cols, s, err))
            return false;
        return linear(b.wo, out_, delta_, n, err, nullptr, nullptr, out_);
    }
    return linear(b.wo, out_, delta_, n, err);
}

bool Mistral5Engine::route_begin_eager_3tier(const Block& b, const float* x, uint32_t /*layer*/, uint32_t n,
                                             std::string& err) {
    const auto& m = cfg_.moe;
    gpu::Q8_1Vec rq{};
    const gpu::Q8_1Vec* rq_ptr = nullptr;
    if (&b != &mtp_ && x == route_x_ && !bulk_n_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
        (n == 1u || (verifying_ && n <= 8u))) {
        rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, cfg_.dim, false);
        rq_ptr = &rq;
    }
    const float* rx_rht = (&b != &mtp_ && x == route_x_ && !bulk_n_) ? route_x_rht_ : nullptr;
    const auto space =
        m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
    const size_t need_pairs = static_cast<size_t>(n) * m.top_k;
    const size_t need_x = static_cast<size_t>(n) * m.expert_latent_dim;
    const bool use_pin = (pin_ids_ != nullptr && n <= decode_pin_rows_);
    round_scratch().route_uses_pin = use_pin;

    int32_t* ids_dst = use_pin ? pin_ids_ : ids_.data();
    float* w_dst = use_pin ? pin_weights_ : weights_.data();
    float* x_dst = use_pin ? pin_host_x_ : host_x_.data();
    if (!use_pin) {
        if (ids_.size() < need_pairs)
            ids_.resize(need_pairs);
        if (weights_.size() < need_pairs)
            weights_.resize(need_pairs);
        if (host_x_.size() < need_x)
            host_x_.resize(need_x);
        ids_dst = ids_.data();
        w_dst = weights_.data();
        x_dst = host_x_.data();
    }
    if (!ops::router_gemv_topk_m5(b.gate, b.bias, x, router_, routes_, route_w_, n, m.num_experts, m.top_k, cfg_.dim,
                                  space, m.routed_scale, stream_, err) ||
        !linear(b.down, x, latent_, n, err, stream_, rq_ptr, rx_rht) ||
        !cuda_copy_d2h_async(ids_dst, routes_, 4ull * need_pairs, stream_, err) ||
        !cuda_copy_d2h_async(w_dst, route_w_, 4ull * need_pairs, stream_, err) ||
        !cuda_copy_d2h_async(x_dst, latent_, 4ull * need_x, stream_, err) ||
        !cuda_event_record(route_ready_, stream_, err))
        return false;
    return true;
}

bool Mistral5Engine::route_finish_eager_3tier(uint32_t layer, uint32_t n, std::string& err) {
    // Wait ONLY for router + b.down + pinned D2H to finish while GPU concurrently executes
    // mix_gdp/mix_dsa + wide_write_dual_read_rmsnorm + shared_ffn on stream_!
    if (!cuda_event_sync(route_ready_, err))
        return false;
    const uint32_t base = cfg_.expert_slot_id(layer, 0);
    return route_hybrid_verify(base, layer, n, err);
}

bool Mistral5Engine::route(const Block& b, const float* x, uint32_t layer, uint32_t n, std::string& err) {
    if (&b == &mtp_ && mtp_hot_quant_active_ && mtp_hot_plan_.format != MtpExpertQuantFormat::MxFp4)
        return mtp_route_hot_q2_q3(x, err);
    if (doorbell_capturing_ && &b != &mtp_)
        return queue_doorbell_experts(b, x, layer, n, err);
    if (gpu_route_ && (n == 1 || verifying_))
        return queue_experts(b, x, layer, n, err);
    auto& m = cfg_.moe;
    gpu::Q8_1Vec rq{};
    const gpu::Q8_1Vec* rq_ptr = nullptr;
    if (&b != &mtp_ && x == route_x_ && !bulk_n_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
        (n == 1u || (verifying_ && n <= 8u))) {
        rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, cfg_.dim, false);
        rq_ptr = &rq;
    }
    const float* rx_rht = (&b != &mtp_ && x == route_x_ && !bulk_n_) ? route_x_rht_ : nullptr;
    const auto space =
        m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
    const size_t need_pairs = static_cast<size_t>(n) * m.top_k;
    round_scratch().route_uses_pin = false;
    if (weights_.size() < need_pairs)
        weights_.resize(need_pairs);
    if (!ops::router_gemv_topk_m5(b.gate, b.bias, x, router_, routes_, route_w_, n, m.num_experts, m.top_k, cfg_.dim,
                                  space, m.routed_scale, stream_, err) ||
        !linear(b.down, x, latent_, n, err, stream_, rq_ptr, rx_rht) ||
        !cuda_copy_d2h_async(ids_.data(), routes_, 4ull * need_pairs, stream_, err))
        return false;
    const bool use_hybrid_batch = three_tier_compact_ || (verifying_ && !gpu_route_);
    if (use_hybrid_batch || n == 1u) {
        if (!cuda_copy_d2h_async(weights_.data(), route_w_, 4ull * need_pairs, stream_, err))
            return false;
        const uint32_t tile_cap = std::max<uint32_t>(1u, std::min<uint32_t>(window_rows(), gpu::kCpuMxfp4MaxVerifyBatch));
        const bool need_host_x = (three_tier_compact_ || !dma_ || dma_cpu_miss_) && (n <= tile_cap);
        if (need_host_x) {
            const size_t need_x = static_cast<size_t>(n) * m.expert_latent_dim;
            if (host_x_.size() < need_x)
                host_x_.resize(need_x);
            if (!cuda_copy_d2h_async(host_x_.data(), latent_, 4ull * need_x, stream_, err))
                return false;
        }
    }
    if (!cuda_stream_sync(stream_, err))
        return false;
    const uint32_t base = cfg_.expert_slot_id(layer, 0);
    if (use_hybrid_batch)
        return route_hybrid_verify(base, layer, n, err);
    for (uint32_t j = 0; j < n * m.top_k; j++) {
        if (uint32_t(ids_[j]) >= m.num_experts) {
            err = "invalid router index";
            return false;
        }
        if (slots_[base + ids_[j]])
            ++stats_.expert_cache_hits;
        else
            ++stats_.expert_cache_misses;
    }
    return n == 1 ? decode_experts(base, err) : grouped_experts(base, n, err);
}

bool Mistral5Engine::route_hybrid_verify(uint32_t base, uint32_t layer, uint32_t n, std::string& err) {
    const auto& m = cfg_.moe;
    const uint32_t k = m.top_k;
    const uint32_t E = m.num_experts;
    const uint32_t L = layout_.latent_dim;
    const uint32_t I = layout_.expert_hidden_dim;
    const uint32_t tile_cap = std::max<uint32_t>(1u, std::min<uint32_t>(window_rows(), gpu::kCpuMxfp4MaxVerifyBatch));
    const bool single_tile = (n <= tile_cap);
    auto s = moe_aux_stream_;
    auto& sc = round_scratch();
    const bool use_pin = sc.route_uses_pin && single_tile && pin_ids_ != nullptr && n <= decode_pin_rows_;
    sc.cpu_partial_in_pin = false;

    if (three_tier_compact_ && ram_resident_mask_.size() < E)
        ram_resident_mask_.resize(E);

    for (uint32_t t = 0u; t < n; t += tile_cap) {
        const uint32_t rows = std::min(tile_cap, n - t);
        const uint32_t pairs = rows * k;
        const int32_t* ids_tile = (use_pin ? pin_ids_ : ids_.data()) + static_cast<size_t>(t) * k;
        const float* weights_tile = (use_pin ? pin_weights_ : weights_.data()) + static_cast<size_t>(t) * k;

        if (!single_tile && (three_tier_compact_ || !dma_ || dma_cpu_miss_)) {
            const size_t need_x = static_cast<size_t>(rows) * L;
            if (host_x_.size() < need_x)
                host_x_.resize(need_x);
            if (!cuda_copy_d2h_async(host_x_.data(), latent_ + static_cast<size_t>(t) * L, 4ull * need_x, stream_,
                                     err) ||
                !cuda_stream_sync(stream_, err))
                return false;
        }

        const uint8_t* ram_mask_ptr = nullptr;
        if (three_tier_compact_) {
            (void)tier_mgr_.drain_ready_l3_lookahead();
            for (uint32_t e = 0u; e < E; ++e)
                ram_resident_mask_[e] = (tier_mgr_.tier_of(base + e) == extensa::kit::ExpertTier::Ram) ? 1u : 0u;
            ram_mask_ptr = ram_resident_mask_.data();
        }

        if (!plan_hybrid_verify_routes(rows, k, E, ids_tile, weights_tile, slots_.data() + base, ram_mask_ptr,
                                       hybrid_route_plan_, err))
            return false;

        if (three_tier_compact_) {
            tier_mgr_.classify_layer_picks(layer, ids_tile, pairs, sc.vram_hits, sc.ram_hits, sc.ssd_misses);
        }

        stats_.expert_cache_hits += hybrid_route_plan_.gpu_hit_pairs;
        stats_.expert_cache_misses += hybrid_route_plan_.cpu_miss_pairs;
        stats_.decode_expert_hits += hybrid_route_plan_.gpu_hit_pairs;
        stats_.decode_expert_misses += hybrid_route_plan_.cpu_miss_pairs;

        // 1. Launch GPU-resident hits FIRST on moe_aux_stream_ so they overlap NVMe + CPU misses + mixer!
        const uint32_t u_gpu = static_cast<uint32_t>(hybrid_route_plan_.gpu_unique_slots.size());
        const uint32_t gpu_pairs = hybrid_route_plan_.gpu_hit_pairs;
        float* gpu_dst = gpu_ + static_cast<size_t>(t) * L;
        const float* lat_src = latent_ + static_cast<size_t>(t) * L;

        if (u_gpu > 0u && gpu_pairs > 0u) {
            sc.inv_pair_pos.assign(pairs, 0u);
            sc.hit_weights.assign(pairs, 0.0f);
            for (uint32_t dst = 0u; dst < gpu_pairs; ++dst) {
                const uint32_t tok = hybrid_route_plan_.gpu_pair_tok[dst];
                const uint32_t k_ord = hybrid_route_plan_.gpu_pair_pos[dst];
                const uint32_t orig = tok * k + k_ord;
                sc.inv_pair_pos[orig] = dst;
                sc.hit_weights[orig] = hybrid_route_plan_.gpu_pair_w[dst];
            }
            const void* src_slots = hybrid_route_plan_.gpu_unique_slots.data();
            const void* src_off = hybrid_route_plan_.gpu_unique_off.data();
            const void* src_cnt = hybrid_route_plan_.gpu_unique_cnt.data();
            const void* src_ptok = hybrid_route_plan_.gpu_pair_tok.data();
            const void* src_ppos = sc.inv_pair_pos.data();
            const void* src_pw = sc.hit_weights.data();
            if (use_pin && pin_gpu_slots_ != nullptr) {
                std::memcpy(pin_gpu_slots_, src_slots, sizeof(const uint8_t*) * u_gpu);
                std::memcpy(pin_gpu_off_, src_off, sizeof(uint32_t) * u_gpu);
                std::memcpy(pin_gpu_cnt_, src_cnt, sizeof(uint32_t) * u_gpu);
                std::memcpy(pin_pair_tok_, src_ptok, sizeof(uint32_t) * gpu_pairs);
                std::memcpy(pin_pair_pos_, src_ppos, sizeof(uint32_t) * pairs);
                std::memcpy(pin_pair_w_, src_pw, sizeof(float) * pairs);
                src_slots = pin_gpu_slots_;
                src_off = pin_gpu_off_;
                src_cnt = pin_gpu_cnt_;
                src_ptok = pin_pair_tok_;
                src_ppos = pin_pair_pos_;
                src_pw = pin_pair_w_;
            }
            if (!cuda_copy_h2d_async(unique_, src_slots, sizeof(const uint8_t*) * u_gpu, s, err) ||
                !cuda_copy_h2d_async(off_, src_off, sizeof(uint32_t) * u_gpu, s, err) ||
                !cuda_copy_h2d_async(count_, src_cnt, sizeof(uint32_t) * u_gpu, s, err) ||
                !cuda_copy_h2d_async(pair_tok_, src_ptok, sizeof(uint32_t) * gpu_pairs, s, err) ||
                !cuda_copy_h2d_async(pair_pos_, src_ppos, sizeof(uint32_t) * pairs, s, err) ||
                !cuda_copy_h2d_async(pair_w_, src_pw, sizeof(float) * pairs, s, err) ||
                !gpu::mxfp4_experts_grouped_decode_tc(unique_, off_, count_, u_gpu, pair_tok_, pair_pos_, pair_w_,
                                                      lat_src, experts_, gpu_dst, rows, k, layout_,
                                                      cfg_.squared_relu_tanh_clamp_scale, s, err, true, nullptr))
                return false;
        } else {
            if (!cuda_memset_zero_async(gpu_dst, 4ull * rows * L, s, err))
                return false;
        }

        // 2. Execute cold misses (3-tier Compact RAM + batched NVMe cold reader, or legacy raw host fallback).
        const uint32_t u_cpu = static_cast<uint32_t>(hybrid_route_plan_.cpu_unique_experts.size());
        if (u_cpu > 0u) {
            if (three_tier_compact_) {
                if (!hybrid_route_plan_.nvme_unique_experts.empty()) {
                    const uint32_t n_miss = static_cast<uint32_t>(hybrid_route_plan_.nvme_unique_experts.size());
                    miss_gids_scratch_.resize(n_miss);
                    for (uint32_t i = 0u; i < n_miss; ++i)
                        miss_gids_scratch_[i] = base + hybrid_route_plan_.nvme_unique_experts[i];
                    const auto t_nvme0 = SteadyClock::now();
                    if (!tier_mgr_.fetch_and_admit_cold_misses(cold_reader_, miss_gids_scratch_.data(), n_miss,
                                                               miss_handles_scratch_, err))
                        return false;
                    sc.nvme_miss_ms +=
                        std::chrono::duration<double, std::milli>(SteadyClock::now() - t_nvme0).count();
                    round_ssd_misses_ += n_miss;
                }
                cpu_compact_ptrs_.resize(u_cpu);
                for (uint32_t u = 0u; u < u_cpu; ++u) {
                    const uint32_t gid = base + hybrid_route_plan_.cpu_unique_experts[u];
                    const uint8_t* ptr = tier_mgr_.ram_record_ptr(gid);
                    if (!ptr) {
                        // Tiny-arena safety net: re-admit if a concurrent batch exceeded arena capacity.
                        if (!tier_mgr_.fetch_and_admit_cold_misses(cold_reader_, &gid, 1u, miss_handles_scratch_, err))
                            return false;
                        ptr = tier_mgr_.ram_record_ptr(gid);
                        if (!ptr) {
                            err = "route_hybrid_verify: compact RAM pointer missing after admission";
                            return false;
                        }
                    }
                    cpu_compact_ptrs_[u] = ptr;
                }

                const size_t out_floats = static_cast<size_t>(rows) * L;
                const float* cpu_x_src = use_pin ? pin_host_x_ : host_x_.data();
                float* cpu_y_dst = (use_pin && single_tile && pin_partial_ != nullptr) ? pin_partial_ : partial_.data();
                if (!use_pin || !single_tile || pin_partial_ == nullptr) {
                    if (partial_.size() < out_floats)
                        partial_.resize(out_floats);
                    cpu_y_dst = partial_.data();
                }

                if (single_tile && u_cpu <= gpu::kCpuMxfp4MaxGroupedExperts) {
                    sc.cpu_submit_ts = SteadyClock::now();
                    sc.cpu_timer_active = true;
                    sc.cpu_partial_in_pin = (cpu_y_dst == pin_partial_);
                    cpu_.submit_grouped_compact(
                        cpu_compact_ptrs_.data(), hybrid_route_plan_.cpu_unique_off.data(),
                        hybrid_route_plan_.cpu_unique_cnt.data(), u_cpu, hybrid_route_plan_.cpu_pair_tok.data(),
                        hybrid_route_plan_.cpu_pair_w.data(), cpu_x_src, cpu_y_dst, rows, L, I,
                        cfg_.squared_relu_tanh_clamp_scale);
                    cpu_pending_ = true;
                    if (serial_) {
                        cpu_.wait();
                        sc.finish_cpu_timer();
                    }
                } else {
                    const auto t_cpu0 = SteadyClock::now();
                    std::fill_n(cpu_y_dst, out_floats, 0.0f);
                    sc.cpu_chunk_partial.resize(out_floats);
                    for (uint32_t u0 = 0u; u0 < u_cpu; u0 += gpu::kCpuMxfp4MaxGroupedExperts) {
                        const uint32_t uc = std::min(gpu::kCpuMxfp4MaxGroupedExperts, u_cpu - u0);
                        float* chunk_dst = (u0 == 0u) ? cpu_y_dst : sc.cpu_chunk_partial.data();
                        cpu_.compute_grouped_compact(
                            cpu_compact_ptrs_.data() + u0, hybrid_route_plan_.cpu_unique_off.data() + u0,
                            hybrid_route_plan_.cpu_unique_cnt.data() + u0, uc,
                            hybrid_route_plan_.cpu_pair_tok.data(), hybrid_route_plan_.cpu_pair_w.data(),
                            cpu_x_src, chunk_dst, rows, L, I, cfg_.squared_relu_tanh_clamp_scale);
                        if (u0 > 0u) {
                            for (size_t i = 0u; i < out_floats; ++i)
                                cpu_y_dst[i] += sc.cpu_chunk_partial[i];
                        }
                    }
                    sc.cpu_miss_ms +=
                        std::chrono::duration<double, std::milli>(SteadyClock::now() - t_cpu0).count();
                    if (single_tile) {
                        sc.cpu_partial_in_pin = (cpu_y_dst == pin_partial_);
                        cpu_pending_ = true;
                    } else {
                        // Tiled short-prefill fallback: fold CPU partial into gpu_dst in exact FP32.
                        sc.gpu_tile_host.resize(out_floats);
                        if (!cuda_stream_sync(s, err) ||
                            !cuda_copy_d2h_async(sc.gpu_tile_host.data(), gpu_dst, 4ull * out_floats, s, err) ||
                            !cuda_stream_sync(s, err))
                            return false;
                        for (size_t i = 0u; i < out_floats; ++i)
                            sc.gpu_tile_host[i] += cpu_y_dst[i];
                        if (!cuda_copy_h2d_async(gpu_dst, sc.gpu_tile_host.data(), 4ull * out_floats, s, err))
                            return false;
                    }
                }
            } else {
                // Legacy non-3-tier hybrid verify (!gpu_route_, raw canonical host slots in host_).
                const bool cpu_miss = !dma_ || dma_cpu_miss_;
                if (cpu_miss) {
                    if (dma_ && lru_ && !cuda_stream_sync(evict_stream_, err))
                        return false;
                    const size_t out_floats = static_cast<size_t>(rows) * L;
                    if (partial_.size() < out_floats)
                        partial_.resize(out_floats);
                    std::fill_n(partial_.data(), out_floats, 0.0f);
                    sc.cpu_chunk_partial.resize(L);
                    const auto t_cpu0 = SteadyClock::now();
                    for (uint32_t row = 0u; row < rows; ++row) {
                        uint32_t rmiss = 0u;
                        for (uint32_t j = 0u; j < k; ++j) {
                            const uint32_t id = base + static_cast<uint32_t>(ids_tile[row * k + j]);
                            if (!slots_[id]) {
                                cold_[rmiss] = id;
                                miss_weights_[rmiss++] = weights_tile[row * k + j];
                            }
                        }
                        if (rmiss == 0u)
                            continue;
                        if (!stage_slots(rmiss, nullptr, err))
                            return false;
                        cpu_.compute_experts(misses_.data(), layout_.slot_bytes, miss_weights_.data(), rmiss,
                                             host_x_.data() + static_cast<size_t>(row) * L,
                                             partial_.data() + static_cast<size_t>(row) * L, 1u, L, I,
                                             cfg_.squared_relu_tanh_clamp_scale);
                    }
                    sc.cpu_miss_ms +=
                        std::chrono::duration<double, std::milli>(SteadyClock::now() - t_cpu0).count();
                    if (single_tile) {
                        cpu_pending_ = true;
                    } else {
                        sc.gpu_tile_host.resize(out_floats);
                        if (!cuda_stream_sync(s, err) ||
                            !cuda_copy_d2h_async(sc.gpu_tile_host.data(), gpu_dst, 4ull * out_floats, s, err) ||
                            !cuda_stream_sync(s, err))
                            return false;
                        for (size_t i = 0u; i < out_floats; ++i)
                            sc.gpu_tile_host[i] += partial_[i];
                        if (!cuda_copy_h2d_async(gpu_dst, sc.gpu_tile_host.data(), 4ull * out_floats, s, err))
                            return false;
                    }
                } else {
                    // Pure DMA without gpu_route_: stage cold experts in <= top_k waves via grouped decode TC.
                    for (uint32_t u0 = 0u; u0 < u_cpu; u0 += k) {
                        const uint32_t uc = std::min(k, u_cpu - u0);
                        for (uint32_t c = 0u; c < uc; ++c)
                            cold_[c] = base + hybrid_route_plan_.cpu_unique_experts[u0 + c];
                        if (u0 > 0u && !cuda_stream_sync(s, err))
                            return false;
                        if (!stage_slots(uc, copy_stream_, err) ||
                            !cuda_event_record(ready_, copy_stream_, err) ||
                            !cuda_stream_wait_event(s, ready_, err))
                            return false;
                        uint32_t wave_pairs = 0u;
                        sc.inv_pair_pos.assign(pairs, 0u);
                        sc.hit_weights.assign(pairs, 0.0f);
                        std::array<const uint8_t*, gpu::kCpuMxfp4MaxExperts> w_slots{};
                        std::array<uint32_t, gpu::kCpuMxfp4MaxExperts> w_off{};
                        std::array<uint32_t, gpu::kCpuMxfp4MaxExperts> w_cnt{};
                        sc.wave_pair_tok.clear();
                        for (uint32_t c = 0u; c < uc; ++c) {
                            w_slots[c] = lru_ ? spare_vram_[c] : (stage_ + c * layout_.slot_bytes);
                            w_off[c] = wave_pairs;
                            const uint32_t orig_off = hybrid_route_plan_.cpu_unique_off[u0 + c];
                            const uint32_t cnt = hybrid_route_plan_.cpu_unique_cnt[u0 + c];
                            w_cnt[c] = cnt;
                            const uint32_t eid = hybrid_route_plan_.cpu_unique_experts[u0 + c];
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint32_t tok = hybrid_route_plan_.cpu_pair_tok[orig_off + i];
                                sc.wave_pair_tok.push_back(tok);
                                for (uint32_t kk = 0u; kk < k; ++kk) {
                                    if (static_cast<uint32_t>(ids_tile[tok * k + kk]) == eid &&
                                        sc.hit_weights[tok * k + kk] == 0.0f) {
                                        sc.inv_pair_pos[tok * k + kk] = wave_pairs;
                                        sc.hit_weights[tok * k + kk] = hybrid_route_plan_.cpu_pair_w[orig_off + i];
                                        break;
                                    }
                                }
                                ++wave_pairs;
                            }
                        }
                        if (wave_pairs > 0u) {
                            const bool zero_wave = (u0 == 0u && gpu_pairs == 0u);
                            if (!cuda_copy_h2d_async(unique_, w_slots.data(), sizeof(const uint8_t*) * uc, s, err) ||
                                !cuda_copy_h2d_async(off_, w_off.data(), sizeof(uint32_t) * uc, s, err) ||
                                !cuda_copy_h2d_async(count_, w_cnt.data(), sizeof(uint32_t) * uc, s, err) ||
                                !cuda_copy_h2d_async(pair_tok_, sc.wave_pair_tok.data(),
                                                     sizeof(uint32_t) * wave_pairs, s, err) ||
                                !cuda_copy_h2d_async(pair_pos_, sc.inv_pair_pos.data(), sizeof(uint32_t) * pairs, s,
                                                     err) ||
                                !cuda_copy_h2d_async(pair_w_, sc.hit_weights.data(), sizeof(float) * pairs, s, err) ||
                                !gpu::mxfp4_experts_grouped_decode_tc(
                                    unique_, off_, count_, uc, pair_tok_, pair_pos_, pair_w_, lat_src, experts_,
                                    gpu_dst, rows, k, layout_, cfg_.squared_relu_tanh_clamp_scale, s, err, zero_wave,
                                    nullptr))
                                return false;
                        }
                    }
                }
            }
        }
    }

    if (three_tier_compact_ && single_tile && layer < cfg_.num_moe_layers) {
        sc.record_layer_picks(layer, use_pin ? pin_ids_ : ids_.data(), n * k);
        // Only submit background L-3 lookahead when active SSD misses occurred in this round;
        // when the working set is already warm (0 SSD misses), avoid waking background NVMe/CodecPool contention.
        if (round_ssd_misses_ > 0u && tier_mgr_.l3_lookahead_active() && layer + 3u < cfg_.num_moe_layers &&
            layer + 3u < DecodeRoundScratch::kMaxLookaheadLayers && sc.prev_layer_cnt[layer + 3u] > 0u) {
            (void)tier_mgr_.submit_l3_lookahead(layer + 3u, sc.prev_layer_ids[layer + 3u].data(),
                                                sc.prev_layer_cnt[layer + 3u]);
        }
        if (!cpu_pending_ && n <= 2u && layer + 1u < cfg_.num_moe_layers &&
            layer + 1u < DecodeRoundScratch::kMaxLookaheadLayers && sc.prev_layer_cnt[layer + 1u] > 0u) {
            const uint8_t* warm_recs[8]{};
            const uint32_t nw = tier_mgr_.collect_l1_warm_records(
                layer + 1u, sc.prev_layer_ids[layer + 1u].data(), sc.prev_layer_cnt[layer + 1u], n, warm_recs, 8u);
            if (nw > 0u)
                cpu_.set_warm_list(warm_recs, nw);
        }
    }

    return cuda_event_record(done_, s, err) && (!serial_ || cuda_event_sync(done_, err));
}

bool Mistral5Engine::ensure_doorbell_and_graphs_init(std::string& err) {
    if (doorbell_.init_attempted)
        return true;
    doorbell_.init_attempted = true;

    doorbell_.last_moe_block_idx = UINT32_MAX;
    for (size_t j = blocks_.size(); j-- > 0u;) {
        if (cfg_.blocks[j].ffn == FfnKind::Moe) {
            doorbell_.last_moe_block_idx = static_cast<uint32_t>(j);
            break;
        }
    }

    uint64_t vram_free = 0ull, vram_total = 0ull;
    std::string qerr;
    if (!query_vram_usage(vram_free, vram_total, qerr)) {
        vram_total = 0ull;
        vram_free = 0ull;
    }

    auto parse_tri = [](const char* v) -> int {
        if (!v || !*v) return -1;
        if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return -1;
        return std::atoi(v) != 0 ? 1 : 0;
    };
    auto parse_int = [](const char* v, int def) -> int {
        return (v && *v) ? std::atoi(v) : def;
    };
    auto parse_i64 = [](const char* v, int64_t def) -> int64_t {
        return (v && *v) ? std::strtoll(v, nullptr, 10) : def;
    };

    const char* ml_env = std::getenv("CUDA_MODULE_LOADING");
    const bool module_loading_lazy =
        (ml_env != nullptr && (std::strcmp(ml_env, "LAZY") == 0 || std::strcmp(ml_env, "lazy") == 0));
    const bool legacy_moe = (gpu::mxfp4_decode_moe_mode() == gpu::MxFp4DecodeMoeMode::Legacy);

    const DoorbellGraphPolicy pol = resolve_doorbell_graph_policy(
        vram_total, three_tier_compact_, gpu_route_, serial_, legacy_moe, module_loading_lazy,
        cfg_.moe.num_experts,
        parse_tri(std::getenv("EXTENSA_M5_DOORBELL_GRAPH")),
        parse_tri(std::getenv("EXTENSA_DECODE_GRAPH")),
        parse_int(std::getenv("EXTENSA_M5_GRAPH_POOL_MIB"), 0),
        parse_i64(std::getenv("EXTENSA_M5_DOORBELL_TIMEOUT_US"), 0),
        parse_int(std::getenv("EXTENSA_M5_DOORBELL_AHEAD_KB"), -1),
        parse_int(std::getenv("EXTENSA_M5_VERIFY_GRAPH_MAX_BATCH"), 0));

    doorbell_.policy = pol;
    const uint64_t min_free_floor = (vram_total <= (12ull << 30) + (512ull << 20)) ? (64ull << 20) : (128ull << 20);
    doorbell_.pool_budget.configure(pol.graph_pool_cap_bytes, min_free_floor);
    verify_graph_max_batch_ = std::min<uint32_t>(pol.verify_graph_max_batch, std::max<uint32_t>(1u, window_rows()));

    // Dedicated idle-tail promote_stream for 3-tier demote=ssd async H2D promotions (DEAD_ENDS #2/#41).
    if (three_tier_compact_ && !serial_ && tier_mgr_.active_vram_slots() > 0u && cache_.base() != nullptr) {
        std::string promo_err;
        if (!doorbell_.init_promote_stream(layout_.slot_bytes, promo_err)) {
            std::fprintf(stderr, "[m5] promote_stream init skipped (using sync promotions): %s\n", promo_err.c_str());
        }
    }

    // Decouple 3-tier hybrid doorbell CUDA graphs (`moeg` + `AheadArg`) from `!io_base_`.
    if (three_tier_compact_ && pol.doorbell_enabled && cfg_.num_moe_layers > 0u && dev_slots_ != nullptr) {
        const uint32_t max_db_batch =
            std::min<uint32_t>({std::max<uint32_t>(1u, verify_graph_max_batch_), window_rows(), kDoorbellMaxBatch});
        std::string db_err;
        bool ok = doorbell_.init_doorbell(cfg_.num_moe_layers, max_db_batch, cfg_.moe.top_k,
                                          cfg_.moe.expert_latent_dim, stream_, db_err);
        if (ok && !graphs_.is_initialized()) {
            ok = graphs_.init(kMaxGraphBuckets, db_err);
        }
        if (ok) {
            doorbell_graph_ = true;
            graph_ = true;
            verify_graph_ = (max_db_batch >= 2u);
            slots_dirty_ = true;
        } else {
            doorbell_.release();
            if (three_tier_compact_ && !serial_ && tier_mgr_.active_vram_slots() > 0u && cache_.base() != nullptr) {
                std::string promo_err;
                (void)doorbell_.init_promote_stream(layout_.slot_bytes, promo_err);
            }
            std::fprintf(stderr, "[m5] doorbell graph init failed (using eager hybrid): %s\n", db_err.c_str());
        }
        (void)err;
        return true;
    }

    // 2-tier / all-VRAM: unlock 16 GB bounded graphs + V=16/32 verify buckets when policy allows.
    if (!three_tier_compact_ && gpu_route_ && !serial_) {
        if (pol.decode_graph_enabled && !graph_) {
            std::string g_err;
            if (graphs_.is_initialized() || graphs_.init(kMaxGraphBuckets, g_err)) {
                graph_ = true;
                verify_graph_ = pol.verify_graph_enabled;
            }
        } else if (!pol.decode_graph_enabled) {
            graph_ = false;
            verify_graph_ = false;
        }
    }
    (void)err;
    return true;
}

kernels::DoorbellAheadArg Mistral5Engine::next_block_ahead_arg(size_t block_idx) const noexcept {
    DoorbellAheadArg arg{};
    const uint32_t cap = doorbell_.policy.ahead_prefetch_bytes;
    if (cap == 0u || block_idx >= blocks_.size())
        return arg;

    auto matrix_payload = [](const Matrix& m, uint32_t& out_bytes) -> const uint8_t* {
        if (m.bf != nullptr) {
            out_bytes = static_cast<uint32_t>(
                std::min<uint64_t>(uint64_t(m.rows) * m.cols * sizeof(uint16_t), kDoorbellMaxAheadBytes));
            return reinterpret_cast<const uint8_t*>(m.bf);
        }
        if (m.q6_256.blocks != nullptr) {
            out_bytes = static_cast<uint32_t>(
                std::min<uint64_t>(uint64_t(m.rows) * (m.cols / 256u) * 200ull, kDoorbellMaxAheadBytes));
            return reinterpret_cast<const uint8_t*>(m.q6_256.blocks);
        }
        if (m.q6.blocks != nullptr) {
            out_bytes = static_cast<uint32_t>(
                std::min<uint64_t>(uint64_t(m.rows) * (m.cols / 1024u) * 800ull, kDoorbellMaxAheadBytes));
            return reinterpret_cast<const uint8_t*>(m.q6.blocks);
        }
        if (m.nvfp4.data != nullptr) {
            out_bytes = static_cast<uint32_t>(
                std::min<uint64_t>(uint64_t(m.rows) * (m.cols / 2u), kDoorbellMaxAheadBytes));
            return m.nvfp4.data;
        }
        if (m.mx.data != nullptr) {
            out_bytes = static_cast<uint32_t>(
                std::min<uint64_t>(uint64_t(m.rows) * m.cols, kDoorbellMaxAheadBytes));
            return m.mx.data;
        }
        return nullptr;
    };

    // Prefetch the immediately following VRAM projection: current block's `up` (or next block's mixer).
    uint32_t bytes = 0u;
    const uint8_t* ptr = nullptr;
    if (blocks_[block_idx].up_exact != nullptr) {
        ptr = reinterpret_cast<const uint8_t*>(blocks_[block_idx].up_exact);
        bytes = static_cast<uint32_t>(
            std::min<uint64_t>(uint64_t(cfg_.dim) * layout_.latent_dim * sizeof(uint16_t), kDoorbellMaxAheadBytes));
    } else {
        ptr = matrix_payload(blocks_[block_idx].up, bytes);
    }
    if (ptr == nullptr && block_idx + 1u < blocks_.size()) {
        const auto& nb = blocks_[block_idx + 1u];
        ptr = nb.state ? matrix_payload(nb.qkv_gate, bytes) : matrix_payload(nb.wq, bytes);
    }
    if (ptr != nullptr && bytes > 0u) {
        arg.ptr = ptr;
        arg.bytes = std::min<uint32_t>(bytes, cap);
    }
    return arg;
}

bool Mistral5Engine::queue_doorbell_experts(const Block& b, const float* x, uint32_t layer, uint32_t n,
                                            std::string& err) {
    const auto& m = cfg_.moe;
    const uint32_t k = m.top_k;
    auto s = moe_aux_stream_;

    gpu::Q8_1Vec rq{};
    const gpu::Q8_1Vec* rq_ptr = nullptr;
    if (x == route_x_ && !bulk_n_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
        (n == 1u || (verifying_ && n <= 8u))) {
        rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, cfg_.dim, false);
        rq_ptr = &rq;
    }
    const float* rx_rht = (x == route_x_ && !bulk_n_) ? route_x_rht_ : nullptr;
    const bool score_space = (m.router_bias_space == RouterBiasSpace::Score);

    if (!cuda_event_record(ready_, stream_, err) || !cuda_stream_wait_event(s, ready_, err) ||
        !gpu::router_gate_gemv_bf16_f32(b.gate, x, router_, n, m.num_experts, cfg_.dim, s, err) ||
        !linear(b.down, x, latent_, n, err, s, rq_ptr, rx_rht))
        return false;

    if (!kernels::moe_router_and_plan_e512(
            router_, b.bias, dev_slots_ + cfg_.expert_slot_id(layer, 0), latent_, doorbell_.dev_step_gen(),
            doorbell_.dev_slot_base(layer), doorbell_.slot_layout(), n, m.num_experts, k, layout_.latent_dim,
            score_space, m.routed_scale, routes_, route_w_, unique_, off_, count_, pair_tok_, pair_pos_,
            doorbell_.dev_hit_weights(), num_unique_, doorbell_.dev_has_miss(layer), doorbell_.dev_has_gpu_hits(layer),
            s, err))
        return false;

    const uint32_t max_unique = std::min(m.num_experts, n * k);
    if (!gpu::mxfp4_experts_grouped_decode_tc(unique_, off_, count_, max_unique, pair_tok_, pair_pos_,
                                              doorbell_.dev_hit_weights(), latent_, experts_, gpu_, n, k, layout_,
                                              cfg_.squared_relu_tanh_clamp_scale, s, err, true, num_unique_))
        return false;

    return cuda_event_record(done_, s, err);
}

bool Mistral5Engine::finish_doorbell_moe(const Block& b, size_t block_idx, uint32_t layer, uint32_t n,
                                         std::string& err) {
    if (!cuda_stream_wait_event(stream_, done_, err))
        return false;
    if (!kernels::moe_sum_rmsnorm_doorbell(
            gpu_, doorbell_.dev_y_cpu_out(layer), nullptr, b.latent_norm, normalized_,
            doorbell_.dev_bell_ptr(layer), doorbell_.dev_ctrl(), doorbell_.dev_step_gen(),
            doorbell_.dev_has_miss(layer), doorbell_.dev_has_gpu_hits(layer), next_block_ahead_arg(block_idx), layer,
            n, layout_.latent_dim, cfg_.norm_eps, doorbell_.policy.timeout_us, stream_, err))
        return false;

    auto up = b.up.bf ? b.up.bf : b.up_exact;
    if (!up && b.up.q6_256.blocks && n <= 16u && (b.up.q6_256.cols % 256u == 0u)) {
        return gpu::gemv_q6_256_batch_exact(b.up.q6_256, normalized_, x_, n, stream_, err) &&
               vision_ops::add_residual_f32(x_, delta_, static_cast<uint64_t>(n) * cfg_.dim, stream_, err);
    }
    if (!up) {
        if (b.up.mx.data) {
            if (!blas_.dequant_mxfp8_to_bf16(b.up.mx, ws_w_, stream_, err))
                return false;
        } else if (b.up.q6_256.blocks) {
            if (!blas_.dequant_q6_256_to_bf16(b.up.q6_256, ws_w_, stream_, err))
                return false;
        } else if (b.up.nvfp4.data) {
            if (!blas_.dequant_nvfp4_to_bf16(b.up.nvfp4, ws_w_, stream_, err))
                return false;
        } else if (!blas_.dequant_q6_to_bf16(b.up.q6, ws_w_, stream_, err)) {
            return false;
        }
        up = ws_w_;
    }
    return ops::moe_up_proj_add_shared_m5(up, normalized_, delta_, x_, n, cfg_.dim, layout_.latent_dim, stream_, err);
}

bool Mistral5Engine::pump_doorbell_layers(size_t begin, size_t end, uint32_t n, uint32_t gen, std::string& err) {
    // Non-blocking flush guarantees WDDM / Linux command queues have submitted the graph before spinning.
    if (!kernels::doorbell_flush_stream(stream_, err))
        return false;

    const auto& m = cfg_.moe;
    const uint32_t k = m.top_k;
    const uint32_t E = m.num_experts;
    const uint32_t L = layout_.latent_dim;
    const uint32_t I = layout_.expert_hidden_dim;
    auto& sc = round_scratch();
    auto* ctrl = doorbell_.host_ctrl();

    if (ram_resident_mask_.size() < E)
        ram_resident_mask_.resize(E);

    constexpr auto kHostWatchdog = std::chrono::seconds(10);

    for (size_t j = begin; j < end; ++j) {
        if (cfg_.blocks[j].ffn != FfnKind::Moe)
            continue;
        const uint32_t layer = cfg_.blocks[j].moe_index;
        const uint32_t base = cfg_.expert_slot_id(layer, 0);
        auto* route_hdr = doorbell_.host_route_hdr(layer);
        auto* bell_hdr = doorbell_.host_bell_hdr(layer);

        // 1. Wait for GPU moe_router_and_plan_e512 to publish this layer's route_seq == gen.
        std::atomic_ref<uint32_t> route_seq_ref(route_hdr->route_seq);
        if (route_seq_ref.load(std::memory_order_acquire) != gen) {
            const auto t_start = SteadyClock::now();
            for (uint32_t spins = 1u; route_seq_ref.load(std::memory_order_acquire) != gen; ++spins) {
                extensa::kit::cpu_spin_pause();
                if ((spins & 0x3FFu) == 0u) {
                    if (std::atomic_ref<uint32_t>(ctrl->gpu_timeout).load(std::memory_order_acquire) != 0u) {
                        err = "doorbell GPU timeout at layer " + std::to_string(ctrl->timeout_layer);
                        return false;
                    }
                    if ((spins & 0xFFFFFu) == 0u && (SteadyClock::now() - t_start) > kHostWatchdog) {
                        err = "host timed out waiting for doorbell route at layer " + std::to_string(layer);
                        return false;
                    }
                }
            }
        }

        const uint32_t pairs = n * k;
        const int32_t* ids_ptr = doorbell_.host_ids(layer);
        const float* weights_ptr = doorbell_.host_weights(layer);
        const uint32_t miss_pairs = route_hdr->miss_pair_count;

        // 2. Non-blocking L-3 NVMe->RAM drain (1 atomic acquire when idle) + B7 LRFU tier stats.
        (void)tier_mgr_.drain_ready_l3_lookahead();
        tier_mgr_.classify_layer_picks(layer, ids_ptr, pairs, sc.vram_hits, sc.ram_hits, sc.ssd_misses);
        sc.record_layer_picks(layer, ids_ptr, pairs);

        auto issue_layer_lookahead = [&]() {
            if (round_ssd_misses_ > 0u && tier_mgr_.l3_lookahead_active() && layer + 3u < cfg_.num_moe_layers &&
                layer + 3u < DecodeRoundScratch::kMaxLookaheadLayers && sc.prev_layer_cnt[layer + 3u] > 0u) {
                (void)tier_mgr_.submit_l3_lookahead(layer + 3u, sc.prev_layer_ids[layer + 3u].data(),
                                                    sc.prev_layer_cnt[layer + 3u]);
            }
            if (n <= 2u && layer + 1u < cfg_.num_moe_layers &&
                layer + 1u < DecodeRoundScratch::kMaxLookaheadLayers && sc.prev_layer_cnt[layer + 1u] > 0u) {
                const uint8_t* warm_recs[8]{};
                const uint32_t nw = tier_mgr_.collect_l1_warm_records(
                    layer + 1u, sc.prev_layer_ids[layer + 1u].data(), sc.prev_layer_cnt[layer + 1u], n, warm_recs, 8u);
                if (nw > 0u)
                    cpu_.set_warm_list(warm_recs, nw);
            }
        };

        const uint32_t hit_pairs = (pairs >= miss_pairs) ? (pairs - miss_pairs) : 0u;
        stats_.expert_cache_hits += hit_pairs;
        stats_.expert_cache_misses += miss_pairs;
        stats_.decode_expert_hits += hit_pairs;
        stats_.decode_expert_misses += miss_pairs;

        // 100% VRAM hit layer: GPU bypassed the doorbell spin-wait, so issue lookahead and advance immediately.
        if (miss_pairs == 0u) {
            issue_layer_lookahead();
            continue;
        }

        // 3. Pure host CPU miss evaluation — ZERO CUDA API calls allowed while GPU waits on bell!
        for (uint32_t e = 0u; e < E; ++e)
            ram_resident_mask_[e] = (tier_mgr_.tier_of(base + e) == extensa::kit::ExpertTier::Ram) ? 1u : 0u;

        if (!plan_hybrid_verify_routes(n, k, E, ids_ptr, weights_ptr, slots_.data() + base,
                                       ram_resident_mask_.data(), hybrid_route_plan_, err))
            return false;

        if (!hybrid_route_plan_.nvme_unique_experts.empty()) {
            const uint32_t n_miss = static_cast<uint32_t>(hybrid_route_plan_.nvme_unique_experts.size());
            miss_gids_scratch_.resize(n_miss);
            for (uint32_t i = 0u; i < n_miss; ++i)
                miss_gids_scratch_[i] = base + hybrid_route_plan_.nvme_unique_experts[i];
            const auto t_nvme0 = SteadyClock::now();
            if (!tier_mgr_.fetch_and_admit_cold_misses(cold_reader_, miss_gids_scratch_.data(), n_miss,
                                                       miss_handles_scratch_, err))
                return false;
            sc.nvme_miss_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t_nvme0).count();
            round_ssd_misses_ += n_miss;
        }

        const uint32_t u_cpu = static_cast<uint32_t>(hybrid_route_plan_.cpu_unique_experts.size());
        float* y_cpu_dst = doorbell_.host_y_cpu_out(layer);
        const size_t out_floats = static_cast<size_t>(n) * L;
        if (u_cpu == 0u) {
            std::fill_n(y_cpu_dst, out_floats, 0.0f);
        } else {
            cpu_compact_ptrs_.resize(u_cpu);
            for (uint32_t u = 0u; u < u_cpu; ++u) {
                const uint32_t gid = base + hybrid_route_plan_.cpu_unique_experts[u];
                const uint8_t* ptr = tier_mgr_.ram_record_ptr(gid);
                if (!ptr) {
                    if (!tier_mgr_.fetch_and_admit_cold_misses(cold_reader_, &gid, 1u, miss_handles_scratch_, err))
                        return false;
                    ptr = tier_mgr_.ram_record_ptr(gid);
                    if (!ptr) {
                        err = "pump_doorbell_layers: compact RAM pointer missing after admission";
                        return false;
                    }
                }
                cpu_compact_ptrs_[u] = ptr;
            }

            const float* x_lat = doorbell_.host_latent_in(layer);
            const auto t_cpu0 = SteadyClock::now();
            if (u_cpu <= gpu::kCpuMxfp4MaxGroupedExperts) {
                cpu_.compute_grouped_compact(
                    cpu_compact_ptrs_.data(), hybrid_route_plan_.cpu_unique_off.data(),
                    hybrid_route_plan_.cpu_unique_cnt.data(), u_cpu, hybrid_route_plan_.cpu_pair_tok.data(),
                    hybrid_route_plan_.cpu_pair_w.data(), x_lat, y_cpu_dst, n, L, I,
                    cfg_.squared_relu_tanh_clamp_scale);
            } else {
                std::fill_n(y_cpu_dst, out_floats, 0.0f);
                sc.cpu_chunk_partial.resize(out_floats);
                for (uint32_t u0 = 0u; u0 < u_cpu; u0 += gpu::kCpuMxfp4MaxGroupedExperts) {
                    const uint32_t uc = std::min(gpu::kCpuMxfp4MaxGroupedExperts, u_cpu - u0);
                    float* chunk_dst = (u0 == 0u) ? y_cpu_dst : sc.cpu_chunk_partial.data();
                    cpu_.compute_grouped_compact(
                        cpu_compact_ptrs_.data() + u0, hybrid_route_plan_.cpu_unique_off.data() + u0,
                        hybrid_route_plan_.cpu_unique_cnt.data() + u0, uc,
                        hybrid_route_plan_.cpu_pair_tok.data(), hybrid_route_plan_.cpu_pair_w.data(),
                        x_lat, chunk_dst, n, L, I, cfg_.squared_relu_tanh_clamp_scale);
                    if (u0 > 0u) {
                        for (size_t idx = 0u; idx < out_floats; ++idx)
                            y_cpu_dst[idx] += sc.cpu_chunk_partial[idx];
                    }
                }
            }
            sc.cpu_miss_ms += std::chrono::duration<double, std::milli>(SteadyClock::now() - t_cpu0).count();
        }

        // 4. Release-store bell_seq = gen so GPU's ld.acquire.sys wakes and reads coherent y_cpu_dst.
        std::atomic_ref<uint32_t>(bell_hdr->bell_seq).store(gen, std::memory_order_release);
        issue_layer_lookahead();

        if (std::atomic_ref<uint32_t>(ctrl->gpu_timeout).load(std::memory_order_acquire) != 0u) {
            err = "doorbell GPU timeout at layer " + std::to_string(ctrl->timeout_layer);
            return false;
        }
    }

    if (std::atomic_ref<uint32_t>(ctrl->gpu_timeout).load(std::memory_order_acquire) != 0u) {
        err = "doorbell GPU timeout at layer " + std::to_string(ctrl->timeout_layer);
        return false;
    }
    return true;
}

bool Mistral5Engine::launch_tail_promotions_async(void* wait_stream, std::string& err) {
    if (!three_tier_compact_ || !doorbell_.is_promote_ready() || serial_ || !tier_mgr_.demote_to_ssd() ||
        tier_mgr_.active_vram_slots() == 0u || !cache_.base() || tier_mgr_.vacated_vram_count() > 0u ||
        doorbell_.promote_in_flight || doorbell_.promote_stage_host() == nullptr)
        return true;

    tier_mgr_.plan_tail_promotions(round_ssd_misses_, promo_moves_);
    if (promo_moves_.empty()) {
        promoted_this_round_ = true;
        return true;
    }

    const uint32_t active_slots = tier_mgr_.active_vram_slots();
    uint32_t batch_cnt = 0u;
    bool skipped_warm_demote = false;
    for (const auto& mv : promo_moves_) {
        if (batch_cnt >= kDoorbellPromoMaxMoves)
            break;
        if (mv.demote_evicted_to_ram) {
            skipped_warm_demote = true;
            continue;
        }
        if (mv.promote_gid >= slots_.size() || mv.vram_slot >= active_slots)
            continue;
        if (tier_mgr_.tier_of(mv.promote_gid) != extensa::kit::ExpertTier::Ram)
            continue;
        if (mv.evict_gid >= 0) {
            const uint32_t ev_u = static_cast<uint32_t>(mv.evict_gid);
            if (ev_u >= slots_.size() ||
                tier_mgr_.tier_of(ev_u) != extensa::kit::ExpertTier::Vram ||
                tier_mgr_.vram_slot_of(ev_u) != static_cast<int32_t>(mv.vram_slot) ||
                (ev_u < pinned_slot_.size() && pinned_slot_[ev_u] != 0u))
                continue;
        }
        bool dup = false;
        for (uint32_t idx = 0u; idx < batch_cnt; ++idx) {
            if (doorbell_.promote_pending[idx].mv.promote_gid == mv.promote_gid ||
                doorbell_.promote_pending[idx].mv.vram_slot == mv.vram_slot) {
                dup = true;
                break;
            }
        }
        if (dup)
            continue;
        const uint32_t live_handle = tier_mgr_.ram_handle_of(mv.promote_gid);
        if (live_handle == extensa::kit::CompactRamArena::kInvalidSlot)
            continue;
        doorbell_.promote_pending[batch_cnt++] = PendingPromoteMove{mv, live_handle, 0u};
    }
    if (batch_cnt == 0u) {
        if (!skipped_warm_demote)
            promoted_this_round_ = true;
        return true;
    }

    uint8_t* stage_base = doorbell_.promote_stage_host();
    cold_reader_.parallel_for(batch_cnt, [&](uint32_t i) {
        uint8_t* dst = stage_base + static_cast<size_t>(i) * layout_.slot_bytes;
        if (tier_mgr_.ram_arena().expand_to_canonical(doorbell_.promote_pending[i].live_handle, dst,
                                                      layout_.slot_bytes))
            doorbell_.promote_pending[i].expanded = 1u;
    });

    // Wait strictly after the last MoE block has completed on BOTH moe_aux_stream_ and stream_
    // (wait_stream has already joined done_ from moe_aux_stream_).
    if (!cuda_event_record(doorbell_.promote_ready_event(), wait_stream, err) ||
        !cuda_stream_wait_event(doorbell_.promote_stream(), doorbell_.promote_ready_event(), err))
        return false;

    auto commit_queued_prefix = [&](uint32_t limit) {
        if (limit == 0u)
            return;
        std::string sync_ignored;
        if (cuda_stream_sync(doorbell_.promote_stream(), sync_ignored)) {
            for (uint32_t j = 0u; j < limit; ++j) {
                if (!doorbell_.promote_pending[j].expanded)
                    continue;
                auto live_mv = doorbell_.promote_pending[j].mv;
                live_mv.ram_handle = doorbell_.promote_pending[j].live_handle;
                uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(live_mv.vram_slot) * layout_.slot_bytes;
                if (tier_mgr_.commit_promotion(live_mv, nullptr, 0u)) {
                    if (live_mv.evict_gid >= 0 && static_cast<size_t>(live_mv.evict_gid) < slots_.size())
                        slots_[static_cast<size_t>(live_mv.evict_gid)] = nullptr;
                    slots_[live_mv.promote_gid] = vram_dst;
                    slots_dirty_ = true;
                }
            }
        }
    };

    uint32_t queued = 0u;
    for (uint32_t i = 0u; i < batch_cnt; ++i) {
        if (!doorbell_.promote_pending[i].expanded)
            continue;
        uint8_t* vram_dst =
            cache_.base() + static_cast<uint64_t>(doorbell_.promote_pending[i].mv.vram_slot) * layout_.slot_bytes;
        const uint8_t* host_src = stage_base + static_cast<size_t>(i) * layout_.slot_bytes;
        if (!cuda_copy_h2d_async(vram_dst, host_src, layout_.slot_bytes, doorbell_.promote_stream(), err)) {
            // Sync promote_stream and commit [0..i-1] into BOTH tier_mgr_ and slots_[] so
            // already-overwritten VRAM slots stay 100% consistent with tier metadata.
            commit_queued_prefix(i);
            return false;
        }
        ++queued;
    }
    if (queued == 0u) {
        promoted_this_round_ = true;
        return true;
    }
    if (!cuda_event_record(doorbell_.promote_done_event(), doorbell_.promote_stream(), err)) {
        // All [0..batch_cnt-1] copies were already queued; drain & commit them synchronously.
        commit_queued_prefix(batch_cnt);
        return false;
    }
    doorbell_.promote_pending_cnt = batch_cnt;
    doorbell_.promote_in_flight = true;
    promoted_this_round_ = true;
    return true;
}

bool Mistral5Engine::drain_pending_promotions(std::string& err) {
    if (!doorbell_.promote_in_flight)
        return true;
    const uint32_t cnt = doorbell_.promote_pending_cnt;
    auto clear_on_err = [&](uint32_t from) {
        for (uint32_t j = from; j < cnt; ++j) {
            if (doorbell_.promote_pending[j].expanded && doorbell_.promote_pending[j].mv.evict_gid >= 0 &&
                static_cast<size_t>(doorbell_.promote_pending[j].mv.evict_gid) < slots_.size())
                slots_[static_cast<size_t>(doorbell_.promote_pending[j].mv.evict_gid)] = nullptr;
        }
        slots_dirty_ = true;
        doorbell_.promote_in_flight = false;
        doorbell_.promote_pending_cnt = 0u;
    };
    if (!cuda_event_sync(doorbell_.promote_done_event(), err)) {
        clear_on_err(0u);
        return false;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        if (!doorbell_.promote_pending[i].expanded)
            continue;
        auto live_mv = doorbell_.promote_pending[i].mv;
        live_mv.ram_handle = doorbell_.promote_pending[i].live_handle;
        uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(live_mv.vram_slot) * layout_.slot_bytes;
        if (!tier_mgr_.commit_promotion(live_mv, nullptr, 0u)) {
            clear_on_err(i);
            err = "drain_pending_promotions: commit_promotion failed after VRAM slot overwrite";
            return false;
        }
        if (live_mv.evict_gid >= 0 && static_cast<size_t>(live_mv.evict_gid) < slots_.size())
            slots_[static_cast<size_t>(live_mv.evict_gid)] = nullptr;
        slots_[live_mv.promote_gid] = vram_dst;
        slots_dirty_ = true;
    }
    doorbell_.promote_in_flight = false;
    doorbell_.promote_pending_cnt = 0u;
    return true;
}

bool Mistral5Engine::run_tail_promotions(std::string& err) {
    if (doorbell_.promote_in_flight && !drain_pending_promotions(err))
        return false;
    if (promoted_this_round_) {
        promoted_this_round_ = false;
        return true;
    }
    if (!three_tier_compact_ || tier_mgr_.active_vram_slots() == 0u || !cache_.base())
        return true;
    tier_mgr_.plan_tail_promotions(round_ssd_misses_, promo_moves_);
    if (promo_moves_.empty())
        return true;
    // Idle-tail invariant (DEAD_ENDS #2): wait for all MoE work to finish before touching VRAM slots.
    if (!cuda_stream_sync(moe_aux_stream_, err))
        return false;

    struct ValidPromo {
        extensa::kit::PromotionMove mv;
        uint32_t live_handle;
        uint8_t expanded{0u};
    };
    std::array<ValidPromo, 16u> batch{};
    uint32_t batch_cnt = 0u;
    const uint32_t active_slots = tier_mgr_.active_vram_slots();
    for (const auto& mv : promo_moves_) {
        if (batch_cnt >= batch.size())
            break;
        if (mv.promote_gid >= slots_.size() || mv.vram_slot >= active_slots)
            continue;
        if (tier_mgr_.tier_of(mv.promote_gid) != extensa::kit::ExpertTier::Ram)
            continue;
        if (mv.evict_gid >= 0) {
            const uint32_t ev_u = static_cast<uint32_t>(mv.evict_gid);
            if (ev_u >= slots_.size() ||
                tier_mgr_.tier_of(ev_u) != extensa::kit::ExpertTier::Vram ||
                tier_mgr_.vram_slot_of(ev_u) != static_cast<int32_t>(mv.vram_slot) ||
                (ev_u < pinned_slot_.size() && pinned_slot_[ev_u] != 0u))
                continue;
        }
        bool dup = false;
        for (uint32_t k = 0u; k < batch_cnt; ++k) {
            if (batch[k].mv.promote_gid == mv.promote_gid || batch[k].mv.vram_slot == mv.vram_slot) {
                dup = true;
                break;
            }
        }
        if (dup)
            continue;
        const uint32_t live_handle = tier_mgr_.ram_handle_of(mv.promote_gid);
        if (live_handle == extensa::kit::CompactRamArena::kInvalidSlot)
            continue;
        batch[batch_cnt++] = ValidPromo{mv, live_handle, 0u};
    }
    if (batch_cnt == 0u)
        return true;

    // Expand all validated promotion candidates in parallel into pinned staging (or fallback buffer).
    uint8_t* expand_base = nullptr;
    const size_t need_bytes = static_cast<size_t>(batch_cnt) * layout_.slot_bytes;
    if (bulk_compact_stage_.host_base() && batch_cnt <= kBulkStage) {
        if (!cuda_stream_sync(copy_stream_, err))
            return false;
        expand_base = bulk_compact_stage_.host_base();
    } else {
        if (promo_expand_buf_.size() < need_bytes)
            promo_expand_buf_.resize(need_bytes);
        expand_base = promo_expand_buf_.data();
    }

    cold_reader_.parallel_for(batch_cnt, [&](uint32_t i) {
        uint8_t* dst = expand_base + static_cast<size_t>(i) * layout_.slot_bytes;
        if (tier_mgr_.ram_arena().expand_to_canonical(batch[i].live_handle, dst, layout_.slot_bytes))
            batch[i].expanded = 1u;
    });

    auto& sc = round_scratch();
    // Fast path (demote_to_ssd == true, all 8/12/16 GB tiers): pipeline all H2D copies in one sync!
    bool any_demote_to_ram = false;
    for (uint32_t i = 0u; i < batch_cnt; ++i) {
        if (batch[i].expanded && batch[i].mv.evict_gid >= 0 && batch[i].mv.demote_evicted_to_ram) {
            any_demote_to_ram = true;
            break;
        }
    }

    if (!any_demote_to_ram) {
        uint32_t queued = 0u;
        for (uint32_t i = 0u; i < batch_cnt; ++i) {
            if (!batch[i].expanded)
                continue;
            uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(batch[i].mv.vram_slot) * layout_.slot_bytes;
            const uint8_t* host_src = expand_base + static_cast<size_t>(i) * layout_.slot_bytes;
            if (!cuda_copy_h2d_async(vram_dst, host_src, layout_.slot_bytes, copy_stream_, err)) {
                for (uint32_t j = 0u; j <= i; ++j) {
                    if (batch[j].expanded && batch[j].mv.evict_gid >= 0 &&
                        static_cast<size_t>(batch[j].mv.evict_gid) < slots_.size())
                        slots_[static_cast<size_t>(batch[j].mv.evict_gid)] = nullptr;
                }
                slots_dirty_ = true;
                return false;
            }
            ++queued;
        }
        if (queued == 0u)
            return true;
        if (!cuda_stream_sync(copy_stream_, err)) {
            for (uint32_t j = 0u; j < batch_cnt; ++j) {
                if (batch[j].expanded && batch[j].mv.evict_gid >= 0 &&
                    static_cast<size_t>(batch[j].mv.evict_gid) < slots_.size())
                    slots_[static_cast<size_t>(batch[j].mv.evict_gid)] = nullptr;
            }
            slots_dirty_ = true;
            return false;
        }
        for (uint32_t i = 0u; i < batch_cnt; ++i) {
            if (!batch[i].expanded)
                continue;
            auto live_mv = batch[i].mv;
            live_mv.ram_handle = batch[i].live_handle;
            uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(live_mv.vram_slot) * layout_.slot_bytes;
            if (!tier_mgr_.commit_promotion(live_mv, nullptr, 0u)) {
                for (uint32_t j = i; j < batch_cnt; ++j) {
                    if (batch[j].expanded && batch[j].mv.evict_gid >= 0 &&
                        static_cast<size_t>(batch[j].mv.evict_gid) < slots_.size())
                        slots_[static_cast<size_t>(batch[j].mv.evict_gid)] = nullptr;
                }
                slots_dirty_ = true;
                err = "run_tail_promotions: commit_promotion failed after VRAM slot overwrite";
                return false;
            }
            if (live_mv.evict_gid >= 0 && static_cast<size_t>(live_mv.evict_gid) < slots_.size())
                slots_[static_cast<size_t>(live_mv.evict_gid)] = nullptr;
            slots_[live_mv.promote_gid] = vram_dst;
            slots_dirty_ = true;
        }
        return true;
    }

    // Batched warm-demote path: pipeline all D2H copies -> parallel MXC2 encode -> pipeline all H2D
    // copies -> commit with all batch promote_gids protected against cross-move eviction.
    std::array<uint32_t, 16u> promote_gids{};
    uint32_t promote_gid_cnt = 0u;
    std::array<int32_t, 16u> demote_idx{};
    demote_idx.fill(-1);
    uint32_t demote_cnt = 0u;
    for (uint32_t i = 0u; i < batch_cnt; ++i) {
        if (!batch[i].expanded)
            continue;
        promote_gids[promote_gid_cnt++] = batch[i].mv.promote_gid;
        if (batch[i].mv.evict_gid >= 0 && batch[i].mv.demote_evicted_to_ram) {
            demote_idx[i] = static_cast<int32_t>(demote_cnt++);
        }
    }

    const size_t max_rec = gpu::compact_mxfp4_max_bytes(layout_.latent_dim, layout_.expert_hidden_dim);
    std::array<size_t, 16u> demote_enc_bytes{};
    if (demote_cnt > 0u) {
        const size_t raw_need = static_cast<size_t>(demote_cnt) * layout_.slot_bytes;
        if (sc.evict_raw_buf.size() < raw_need)
            sc.evict_raw_buf.resize(raw_need);
        const size_t comp_need = static_cast<size_t>(demote_cnt) * max_rec;
        if (sc.evict_compact_buf.size() < comp_need)
            sc.evict_compact_buf.resize(comp_need);

        for (uint32_t i = 0u; i < batch_cnt; ++i) {
            if (demote_idx[i] < 0)
                continue;
            const uint8_t* vram_src = cache_.base() + static_cast<uint64_t>(batch[i].mv.vram_slot) * layout_.slot_bytes;
            uint8_t* raw_dst = sc.evict_raw_buf.data() + static_cast<size_t>(demote_idx[i]) * layout_.slot_bytes;
            if (!cuda_copy_d2h_async(raw_dst, vram_src, layout_.slot_bytes, copy_stream_, err))
                return false;
        }
        if (!cuda_stream_sync(copy_stream_, err))
            return false;

        cold_reader_.parallel_for(demote_cnt, [&](uint32_t di) {
            const uint8_t* raw_src = sc.evict_raw_buf.data() + static_cast<size_t>(di) * layout_.slot_bytes;
            uint8_t* comp_dst = sc.evict_compact_buf.data() + static_cast<size_t>(di) * max_rec;
            demote_enc_bytes[di] = gpu::compact_mxfp4_encode(
                raw_src, layout_.latent_dim, layout_.expert_hidden_dim, comp_dst, max_rec);
        });
    }

    uint32_t queued = 0u;
    for (uint32_t i = 0u; i < batch_cnt; ++i) {
        if (!batch[i].expanded)
            continue;
        uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(batch[i].mv.vram_slot) * layout_.slot_bytes;
        const uint8_t* host_src = expand_base + static_cast<size_t>(i) * layout_.slot_bytes;
        if (!cuda_copy_h2d_async(vram_dst, host_src, layout_.slot_bytes, copy_stream_, err)) {
            for (uint32_t j = 0u; j <= i; ++j) {
                if (batch[j].expanded && batch[j].mv.evict_gid >= 0 &&
                    static_cast<size_t>(batch[j].mv.evict_gid) < slots_.size())
                    slots_[static_cast<size_t>(batch[j].mv.evict_gid)] = nullptr;
            }
            slots_dirty_ = true;
            return false;
        }
        ++queued;
    }
    if (queued == 0u)
        return true;
    if (!cuda_stream_sync(copy_stream_, err)) {
        for (uint32_t j = 0u; j < batch_cnt; ++j) {
            if (batch[j].expanded && batch[j].mv.evict_gid >= 0 &&
                static_cast<size_t>(batch[j].mv.evict_gid) < slots_.size())
                slots_[static_cast<size_t>(batch[j].mv.evict_gid)] = nullptr;
        }
        slots_dirty_ = true;
        return false;
    }

    const std::span<const uint32_t> protected_promos(promote_gids.data(), promote_gid_cnt);
    for (uint32_t i = 0u; i < batch_cnt; ++i) {
        if (!batch[i].expanded)
            continue;
        auto live_mv = batch[i].mv;
        live_mv.ram_handle = tier_mgr_.ram_handle_of(live_mv.promote_gid);
        uint8_t* vram_dst = cache_.base() + static_cast<uint64_t>(live_mv.vram_slot) * layout_.slot_bytes;
        const uint8_t* ev_ptr = nullptr;
        size_t ev_bytes = 0u;
        if (demote_idx[i] >= 0) {
            const uint32_t di = static_cast<uint32_t>(demote_idx[i]);
            if (demote_enc_bytes[di] > 0u) {
                ev_ptr = sc.evict_compact_buf.data() + static_cast<size_t>(di) * max_rec;
                ev_bytes = demote_enc_bytes[di];
            }
        }
        if (!tier_mgr_.commit_promotion(live_mv, ev_ptr, ev_bytes, protected_promos)) {
            for (uint32_t j = i; j < batch_cnt; ++j) {
                if (batch[j].expanded && batch[j].mv.evict_gid >= 0 &&
                    static_cast<size_t>(batch[j].mv.evict_gid) < slots_.size())
                    slots_[static_cast<size_t>(batch[j].mv.evict_gid)] = nullptr;
            }
            slots_dirty_ = true;
            err = "run_tail_promotions: commit_promotion failed after VRAM slot overwrite";
            return false;
        }
        if (live_mv.evict_gid >= 0 && static_cast<size_t>(live_mv.evict_gid) < slots_.size())
            slots_[static_cast<size_t>(live_mv.evict_gid)] = nullptr;
        slots_[live_mv.promote_gid] = vram_dst;
        slots_dirty_ = true;
    }
    return true;
}

// A null destination stream means the CPU consumes the cold slots directly.
bool Mistral5Engine::stage_slots(uint32_t count, void* stream, std::string& err) {
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    uint32_t reads = 0;
    for (uint32_t j = 0; j < count; j++) {
        uint64_t offset = (cold_index_.empty() ? cold_[j] : cold_index_[cold_[j]]) * stride;
        misses_[j] = host_.host_base() + offset;
        if (!io_base_)
            continue;
        // Probe at most 512 pages at a time to keep mincore scratch on the stack.
        // Reuse resident mmap pages for CPU jobs. DMA always uses pinned staging.
        bool resident = !stream;
        constexpr uint64_t slice = 512 * 4096;
        for (uint64_t off = 0; resident && off < stride; off += slice)
            resident = host_.is_range_resident(offset + off, std::min(slice, stride - off));
        if (!resident) {
            auto dst = io_base_ + j * stride;
            requests_[reads++] = {0, kExpertStoreHeaderBytes + offset, uint32_t(stride), dst};
            misses_[j] = dst;
        }
    }
    if (reads && !io_.read_batch(requests_.data(), reads, err))
        return false;
    if (stream)
        for (uint32_t j = 0; j < count; j++) {
            auto dst = lru_ ? spare_vram_[j] : stage_ + j * layout_.slot_bytes;
            if (io_base_) {
                if (!cuda_copy_h2d_async(dst, misses_[j], layout_.slot_bytes, stream, err))
                    return false;
            } else if (!host_.copy_h2d_async(dst, misses_[j] - host_.host_base(), layout_.slot_bytes, stream, err))
                return false;
        }
    return true;
}

// Move a resident (or self-linked new) expert to the most recently used end.
// Pinned experts are permanently VRAM-resident and never enter the LRU list.
void Mistral5Engine::lru_touch(uint32_t id) {
    lru_policy_.touch(id);
}

// Make a missing expert resident and queue its copies. Callers first touch every expert this layer uses, so
// the victim is never read by the pending kernel; route() already waited for all earlier layers.
void Mistral5Engine::plan_swap(uint32_t id, void* stream) {
    // Only decode's copy stream orders the staged H2D before publication.
    if (stream != copy_stream_)
        l1_.count = 0;
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const int32_t vic = lru_policy_.evict_lru();
    EXTENSA_ASSERT(vic >= 0);
    const uint32_t victim = static_cast<uint32_t>(vic);
    auto& spare = spare_vram_[spare_cursor_];
    const bool staged = l1_.count && l1_.take(id, spare);
    auto* evicted = const_cast<uint8_t*>(slots_[victim]);
    Swap swap{host_.host_base() + (cold_index_.empty() ? id : cold_index_[id]) * stride, spare, nullptr, nullptr};
    if (staged)
        swap.src = nullptr; // Already queued on copy_stream_ before the slot publication.
    if (!cold_index_.empty()) {
        // The victim takes the spare host slot; the slot being read becomes the next spare.
        auto& host = spare_host_[spare_cursor_];
        swap.victim = evicted;
        swap.writeback = host_.host_base() + host * stride;
        cold_index_[victim] = host;
        host = cold_index_[id];
    }
    if (swaps_.empty())
        victims_.clear();
    victims_.push_back(victim);
    slots_[id] = spare;
    slots_[victim] = nullptr;
    spare = evicted;
    spare_cursor_ = (spare_cursor_ + 1) % spare_vram_.size();
    lru_policy_.insert_mru(id);
    swaps_.push_back(swap);
}

// Issue at most top_k planned swaps. Spares are recycled in FIFO order, so one generation of events covers
// them: uploads wait for the previous write-backs, write-backs wait for the previous uploads.
bool Mistral5Engine::run_swaps(uint32_t begin, uint32_t end, void* stream, std::string& err) {
    const bool writeback = !cold_index_.empty();
    if (writeback && (!cuda_stream_wait_event(stream, evicted_, err) ||
                      !cuda_stream_wait_event(evict_stream_, copied_, err)))
        return false;
    for (uint32_t j = begin; j < end; ++j) {
        if (!swaps_[j].src) {
            EXTENSA_ASSERT(stream == copy_stream_);
            continue;
        }
        if (!cuda_copy_h2d_async(swaps_[j].dst, swaps_[j].src, layout_.slot_bytes, stream, err))
            return false;
    }
    if (!writeback)
        return true;
    if (!cuda_event_record(copied_, stream, err))
        return false;
    for (uint32_t j = begin; j < end; ++j)
        if (!cuda_copy_d2h_async(swaps_[j].writeback, swaps_[j].victim, layout_.slot_bytes, evict_stream_, err))
            return false;
    return cuda_event_record(evicted_, evict_stream_, err);
}

// Prefill moves experts without updating the GPU's residency table. Refresh it before the next resolve.
bool Mistral5Engine::upload_slots(std::string& err) {
    if (slots_dirty_ &&
        !cuda_copy_h2d_async(dev_slots_, slots_.data(), slots_.size() * sizeof(uint8_t*), stream_, err))
        return false;
    slots_dirty_ = false;
    return true;
}

// Launch the router and experts of one token, or of every row of a verify window, on the auxiliary stream, next to
// the mixer. The slot pointers are resolved on the GPU, once per layer for all rows, so an expert missing from
// several rows is fetched once. x must stay intact until finish_moe().
bool Mistral5Engine::queue_experts(const Block& b, const float* x, uint32_t layer, uint32_t n, std::string& err) {
    const auto& m = cfg_.moe;
    const uint32_t k = m.top_k;
    const auto space =
        m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
    if (dma_cpu_miss_ && n == 1 && !verifying_ && cpu_.num_threads()) {
        if (capturing_) {
            gpu_route_ = false;
            graph_ = verify_graph_ = false;
            err = "hybrid CPU cold-miss decode cannot run inside CUDA graph capture";
            return false;
        }
        if (!serve_routes(0, true, err))
            return false;
        gpu_route_ = false;
        graph_ = verify_graph_ = false;
        return route(b, x, layer, n, err);
    }
    auto s = moe_aux_stream_;
    const bool resident_layer = layer < fully_resident_.size() && fully_resident_[layer] != 0u;
    if (!capturing_) {
        if (!resident_layer) {
            const size_t limit = (n <= 8u ? kMaxQueuedRoutes : kMaxQueuedRoutes / 2) - 1;
            const size_t keep = mailbox_.keep_budget_for_layer(layer, limit);
            if (!serve_routes(keep, true, err))
                return false;
        }
        if (!upload_slots(err))
            return false;
    }
    gpu::Q8_1Vec rq{};
    const gpu::Q8_1Vec* rq_ptr = nullptr;
    if (&b != &mtp_ && x == route_x_ && !bulk_n_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
        (n == 1u || (verifying_ && n <= 8u))) {
        rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, cfg_.dim, false);
        rq_ptr = &rq;
    }
    const float* rx_rht = (&b != &mtp_ && x == route_x_ && !bulk_n_) ? route_x_rht_ : nullptr;
    // Snapshot the incoming wide residual before this mixer writes it. The next
    // shortcut uses its own read logits and gamma, without any learned predictor.
    const uint32_t next = l1_.budget && layer < l1_.next_block.size() ? l1_.next_block[layer] : UINT32_MAX;
    if (next != UINT32_MAX) {
        EXTENSA_ASSERT(n <= window_rows());
        if (!wide_res_read_rmsnorm(h_, blocks_[next].shortcut, blocks_[next].pre_norm, nullptr, l1_.input,
                                   cfg_.dim, n, cfg_.norm_eps, stream_, err))
            return false;
    }
    if (!cuda_event_record(ready_, stream_, err) || !cuda_stream_wait_event(s, ready_, err))
        return false;
    if (next != UINT32_MAX) {
        // The resolve kernel publishes the mailbox after both routers. Reuse
        // logits and weights on the same stream, retaining only predicted IDs.
        auto* ids = reinterpret_cast<int32_t*>(mailbox_.dev_slot(layer) + ops::kRouteMailboxWords);
        if (!ops::router_gemv_topk_m5(blocks_[next].gate, blocks_[next].bias, l1_.input, router_, ids, route_w_,
                                      n, m.num_experts, k, cfg_.dim, space, m.routed_scale, s, err))
            return false;
    }
    if (!ops::router_gemv_topk_m5(b.gate, b.bias, x, router_, routes_, route_w_, n, m.num_experts, k, cfg_.dim, space,
                                 m.routed_scale, s, err) ||
        !linear(b.down, x, latent_, n, err, s, rq_ptr, rx_rht))
        return false;
    uint32_t* mailbox_ptr = resident_layer ? dev_dummy_mail_ : mailbox_.dev_slot(layer);
    uint32_t* control_ptr = resident_layer ? dev_dummy_ctrl_ : mailbox_.dev_control();
    if (n == 1) {
        if (!ops::moe_resolve_slots_m5(routes_, dev_slots_ + cfg_.expert_slot_id(layer, 0), slot_table_,
                                       mailbox_ptr, control_ptr, stage_, m.num_experts, k, s, err))
            return false;
        if (!capturing_) {
            if (resident_layer) {
                stats_.expert_cache_hits += k;
                stats_.decode_expert_hits += k;
            } else {
                mailbox_.push_route(layer, n);
            }
        }
        if (!gpu::mxfp4_experts_decode_tc(slot_table_, route_w_, latent_, experts_, gpu_, k, layout_,
                                          cfg_.squared_relu_tanh_clamp_scale, s, err, true))
            return false;
    } else {
        if (!ops::moe_resolve_and_group_slots_m5(routes_, route_w_, dev_slots_ + cfg_.expert_slot_id(layer, 0),
                                                 mailbox_ptr, control_ptr, stage_, n, k, m.num_experts, unique_, off_,
                                                 count_, pair_tok_, nullptr, pair_pos_, num_unique_, s, err, nullptr))
            return false;
        if (!capturing_) {
            if (resident_layer) {
                stats_.expert_cache_hits += n * k;
                stats_.decode_expert_hits += n * k;
            } else {
                mailbox_.push_route(layer, n);
            }
        }
        const uint32_t max_unique = std::min(m.num_experts, n * k);
        if (!gpu::mxfp4_experts_grouped_decode_tc(unique_, off_, count_, max_unique, pair_tok_, pair_pos_, route_w_,
                                                  latent_, experts_, gpu_, n, k, layout_,
                                                  cfg_.squared_relu_tanh_clamp_scale, s, err, true, num_unique_))
            return false;
    }
    if (!cuda_event_record(done_, s, err))
        return false;
    return !serial_ || (serve_routes(0, true, err) && cuda_event_sync(done_, err));
}

// The CLI reads graph replay counts at the end of --profile generation.
uint64_t Mistral5Engine::graph_replays() const {
    if (l1_.budget)
        std::fprintf(stderr, "[m5] L-1 DMA budget=%u prefetched=%llu hits=%llu hit_rate=%.2f%%\n",
                     l1_.budget, static_cast<unsigned long long>(l1_.issued), static_cast<unsigned long long>(l1_.hits),
                     100.0 * l1_.hits / std::max<uint64_t>(1, l1_.issued));
    return graphs_.total_replays();
}

bool Mistral5Engine::prefetch_next(uint32_t layer, uint32_t rows, std::string& err) {
    l1_.count = 0;
    if (l1_.next_block[layer] == UINT32_MAX)
        return true;
    // Adjacent unpinned MoE layers post in order. Leave an already posted
    // exact route to poll_next(), without putting speculative DMA ahead of it.
    if (mailbox_.has_pending() &&
        std::atomic_ref<uint32_t>(*mailbox_.host_slot(layer + 1)).load(std::memory_order_acquire))
        return true;
    const auto* picks = mailbox_.host_slot(layer) + ops::kRouteMailboxWords;
    const uint32_t base = cfg_.expert_slot_id(layer + 1, 0);
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    // Rank first, row second for verify. Deduplicate before spending PCIe budget.
    for (uint32_t i = 0; i < rows * cfg_.moe.top_k && l1_.count < l1_.budget; ++i) {
        const auto e = picks[(i % rows) * cfg_.moe.top_k + i / rows];
        if (e >= cfg_.moe.num_experts)
            continue;
        const uint32_t id = base + e;
        if (slots_[id] || std::find(l1_.ids.begin(), l1_.ids.begin() + l1_.count, id) != l1_.ids.begin() + l1_.count)
            continue;
        const uint64_t offset = (cold_index_.empty() ? id : cold_index_[id]) * stride;
        if (!host_.is_range_fully_pinned(offset, layout_.slot_bytes))
            continue;
        // A newly evicted prediction may still be writing back to its host slot.
        if (!l1_.count && !cold_index_.empty() && !cuda_stream_wait_event(copy_stream_, evicted_, err))
            return false;
        if (!host_.copy_h2d_async(l1_.buffers[l1_.count], offset, layout_.slot_bytes, copy_stream_, err))
            return false;
        l1_.ids[l1_.count++] = id;
        ++l1_.issued;
    }
    return true;
}

// Replay posted routes in launch order until at most `keep` remain. Without `block`, stop at the first layer
// the GPU has not reached yet.
bool Mistral5Engine::serve_routes(size_t keep, bool block, std::string& err) {
    while (mailbox_.pending_count() > keep) {
        extensa::kit::GpuRouteMailbox::QueuedRoute r{};
        const uint32_t* payload = nullptr;
        const int st = mailbox_.poll_next(block, r, payload, err);
        if (st < 0)
            return false;
        if (st == 0)
            return true;
        const uint32_t k = r.rows * cfg_.moe.top_k;
        const uint32_t base = cfg_.expert_slot_id(r.layer, 0);
        uint32_t miss = 0;
        for (uint32_t j = 0; j < k; ++j) {
            if (payload[j] >= cfg_.moe.num_experts) {
                err = "invalid router index";
                return false;
            }
            const uint32_t id = base + payload[j];
            if (!slots_[id]) {
                if (std::find(cold_.begin(), cold_.begin() + miss, id) == cold_.begin() + miss)
                    cold_[miss++] = id;
            } else if (lru_)
                lru_touch(id);
        }
        stats_.expert_cache_hits += k - miss;
        stats_.expert_cache_misses += miss;
        stats_.decode_expert_hits += k - miss;
        stats_.decode_expert_misses += miss;
        if (!miss) {
            if (l1_.budget && !prefetch_next(r.layer, r.rows, err))
                return false;
            continue;
        }
        swaps_.clear();
        for (uint32_t j = 0; j < miss; ++j)
            plan_swap(cold_[j], copy_stream_);
        // The kernel leaves its wait once every entry is set, so victims must be cleared before that.
        const uint8_t* none = nullptr;
        for (uint32_t j = 0; j < miss; j += cfg_.moe.top_k)
            if (!run_swaps(j, std::min(miss, j + cfg_.moe.top_k), copy_stream_, err))
                return false;
        for (uint32_t j = 0; j < miss; ++j)
            if (!cuda_copy_h2d_async(dev_slots_ + victims_[j], &none, sizeof(none), copy_stream_, err))
                return false;
        for (uint32_t j = 0; j < miss; ++j)
            if (!cuda_copy_h2d_async(dev_slots_ + cold_[j], &slots_[cold_[j]], sizeof(none), copy_stream_, err))
                return false;
        if (l1_.budget && !prefetch_next(r.layer, r.rows, err))
            return false;
    }
    mailbox_.maybe_compact_queue();
    return true;
}

// Wait for the token's results and reject them if a kernel gave up waiting for an expert.
bool Mistral5Engine::finish_sync(std::string& err) {
    if (!cuda_stream_sync(stream_, err))
        return false;
    if (doorbell_graph_ && doorbell_.is_doorbell_ready() &&
        std::atomic_ref<uint32_t>(doorbell_.host_ctrl()->gpu_timeout).load(std::memory_order_acquire) != 0u) {
        const uint32_t t_layer = doorbell_.host_ctrl()->timeout_layer;
        abort_routes();
        logits_valid_ = false;
        err = "GPU doorbell timed out waiting for CPU experts at layer " + std::to_string(t_layer);
        return false;
    }
    if (!gpu_route_ || !mailbox_.gpu_timed_out())
        return true;
    abort_routes();
    logits_valid_ = false;
    err = "GPU timed out waiting for a routed expert";
    return false;
}

// Release kernels still waiting for an expert after a failure, so that stream syncs cannot hang.
void Mistral5Engine::abort_routes() {
    l1_.count = 0;
    if (cpu_pending_) {
        cpu_.wait();
        cpu_pending_ = false;
        round_scratch().finish_cpu_timer();
    }
    if (three_tier_compact_)
        cpu_.clear_warm_list();
    if (doorbell_.is_doorbell_ready() || doorbell_.is_promote_ready()) {
        // First unblock any GPU doorbell waiters so promote_ready_event on stream_ can complete.
        if (doorbell_.host_ctrl() != nullptr) {
            std::atomic_ref<uint32_t>(doorbell_.host_ctrl()->host_abort).store(1u, std::memory_order_release);
        }
        // Drain & commit any in-flight promote_stream H2D overwrites into BOTH tier_mgr_ and slots_[]
        // BEFORE abort_and_reset clears promote_in_flight, preventing silent VRAM/metadata divergence.
        if (doorbell_.promote_in_flight) {
            std::string promo_ignored;
            (void)drain_pending_promotions(promo_ignored);
        }
        doorbell_.abort_and_reset(stream_, moe_aux_stream_);
        slots_dirty_ = true;
    }
    if (!gpu_route_)
        return;
    mailbox_.abort_and_sync({moe_aux_stream_, stream_, copy_stream_});
    slots_dirty_ = true;
}

bool Mistral5Engine::decode_experts(uint32_t base, std::string& err) {
    uint32_t hits = 0, miss = 0;
    for (uint32_t j = 0; j < cfg_.moe.top_k; j++) {
        uint32_t id = base + ids_[j];
        if (slots_[id]) {
            table_[hits] = slots_[id];
            weights_[hits++] = weights_[j];
        } else {
            cold_[miss] = id;
            miss_weights_[miss++] = weights_[j];
        }
    }
    stats_.decode_expert_hits += hits;
    stats_.decode_expert_misses += miss;
    auto s = moe_aux_stream_;
    auto launch = [&](uint32_t count, const float* weights, bool clear) {
        return cuda_copy_h2d_async(slot_table_, table_.data(), count * sizeof(uint8_t*), s, err) &&
               cuda_copy_h2d_async(route_w_, weights, 4 * count, s, err) &&
               gpu::mxfp4_experts_decode_tc(slot_table_, route_w_, latent_, experts_, gpu_, count, layout_,
                                            cfg_.squared_relu_tanh_clamp_scale, s, err, clear);
    };
    if (hits && !launch(hits, weights_.data(), true))
        return false;
    if (miss) {
        const bool cpu_miss = !dma_ || dma_cpu_miss_;
        if (cpu_miss && dma_ && lru_ && !cuda_stream_sync(evict_stream_, err))
            return false;
        if (cpu_miss && dma_ &&
            !cuda_copy_d2h_async(host_x_.data(), latent_, 4 * layout_.latent_dim, stream_, err))
            return false;
        if (!stage_slots(miss, cpu_miss ? nullptr : copy_stream_, err))
            return false;
        if (cpu_miss && dma_ && !cuda_stream_sync(stream_, err))
            return false;
        if (!cpu_miss) {
            for (uint32_t j = 0; j < miss; j++)
                table_[j] = stage_ + j * layout_.slot_bytes;
            if (!cuda_event_record(ready_, copy_stream_, err) || !cuda_stream_wait_event(s, ready_, err) ||
                !launch(miss, miss_weights_.data(), !hits))
                return false;
        } else {
            auto& sc = round_scratch();
            sc.cpu_submit_ts = SteadyClock::now();
            sc.cpu_timer_active = true;
            cpu_.submit(misses_.data(), layout_.slot_bytes, miss_weights_.data(), miss, host_x_.data(), partial_.data(),
                        1, layout_.latent_dim, layout_.expert_hidden_dim, cfg_.squared_relu_tanh_clamp_scale);
            cpu_pending_ = true;
            if (!hits && !cuda_memset_zero_async(gpu_, 4 * layout_.latent_dim, s, err))
                return false;
            if (serial_) {
                cpu_.wait();
                sc.finish_cpu_timer();
            }
        }
    }
    return cuda_event_record(done_, s, err) && (!serial_ || cuda_event_sync(done_, err));
}

bool Mistral5Engine::finish_moe(const Block& b, uint32_t n, std::string& err, size_t block_idx, uint32_t moe_layer) {
    if (doorbell_capturing_ && &b != &mtp_ && moe_layer != UINT32_MAX)
        return finish_doorbell_moe(b, block_idx, moe_layer, n, err);
    const float* cpu = nullptr;
    if (cpu_pending_) {
        cpu_.wait();
        cpu_pending_ = false;
        auto& sc = round_scratch();
        sc.finish_cpu_timer();
        if (three_tier_compact_ && &b != &mtp_ && n <= 2u && moe_layer != UINT32_MAX &&
            moe_layer + 1u < cfg_.num_moe_layers && moe_layer + 1u < DecodeRoundScratch::kMaxLookaheadLayers &&
            sc.prev_layer_cnt[moe_layer + 1u] > 0u) {
            const uint8_t* warm_recs[8]{};
            const uint32_t nw = tier_mgr_.collect_l1_warm_records(
                moe_layer + 1u, sc.prev_layer_ids[moe_layer + 1u].data(), sc.prev_layer_cnt[moe_layer + 1u], n,
                warm_recs, 8u);
            if (nw > 0u)
                cpu_.set_warm_list(warm_recs, nw);
        }
        const float* partial_src = (sc.cpu_partial_in_pin && pin_partial_ != nullptr) ? pin_partial_ : partial_.data();
        sc.cpu_partial_in_pin = false;
        if (!cuda_copy_h2d_async(cpu_out_, partial_src, 4ull * n * layout_.latent_dim, stream_, err))
            return false;
        cpu = cpu_out_;
    }
    if ((n == 1 || verifying_ || three_tier_compact_ || (&b == &mtp_ && mtp_hot_quant_active_)) &&
        !cuda_stream_wait_event(stream_, done_, err))
        return false;
    // Direct Q6_256 up-projection epilogue for decode/verify (n <= 16): eliminates 28x per-round
    // Q6_256 -> BF16 ws_w_ dequantization + 6 MiB BF16 write/readback (-336 MiB/round GDDR7, 0.000 KLD!).
    auto up = b.up.bf ? b.up.bf : b.up_exact;
    if (!up && b.up.q6_256.blocks && n <= 16u && (b.up.q6_256.cols % 256u == 0u)) {
        return ops::moe_latent_sum_rmsnorm_m5(gpu_, cpu, nullptr, b.latent_norm, normalized_, n,
                                              layout_.latent_dim, cfg_.norm_eps, stream_, err) &&
               gpu::gemv_q6_256_batch_exact(b.up.q6_256, normalized_, x_, n, stream_, err) &&
               vision_ops::add_residual_f32(x_, delta_, static_cast<uint64_t>(n) * cfg_.dim, stream_, err);
    }
    if (!up) {
        if (b.up.mx.data) {
            if (!blas_.dequant_mxfp8_to_bf16(b.up.mx, ws_w_, stream_, err))
                return false;
        } else if (b.up.q6_256.blocks) {
            if (!blas_.dequant_q6_256_to_bf16(b.up.q6_256, ws_w_, stream_, err))
                return false;
        } else if (b.up.nvfp4.data) {
            if (!blas_.dequant_nvfp4_to_bf16(b.up.nvfp4, ws_w_, stream_, err))
                return false;
        } else if (!blas_.dequant_q6_to_bf16(b.up.q6, ws_w_, stream_, err)) {
            return false;
        }
        up = ws_w_;
    }
    return ops::moe_latent_epilogue_m5(gpu_, cpu, nullptr, b.latent_norm, up, delta_, normalized_, x_, n,
                                       layout_.latent_dim, cfg_.dim, cfg_.norm_eps, stream_, err);
}

bool Mistral5Engine::record_dflash2_block_tap(size_t block_idx, const float* x_dev, uint32_t n, std::string& err) {
    if (!dflash2_active_ || !dflash2_ || !x_dev || n == 0u || block_idx >= dflash2_block_tap_slot_.size())
        return true;
    const int8_t slot = dflash2_block_tap_slot_[block_idx];
    if (slot < 0)
        return true;
    if (n > extensa::kit::DFlash2Drafter::kMaxTapBatch)
        return true;
    return dflash2_->record_tap(x_dev, n, static_cast<uint32_t>(slot), stream_, err);
}

bool Mistral5Engine::record_dflash2_final_tap(const float* trunk_dev, uint32_t n, std::string& err) {
    if (!dflash2_active_ || !dflash2_ || !trunk_dev || n == 0u || dflash2_final_tap_slot_ < 0)
        return true;
    if (n > extensa::kit::DFlash2Drafter::kMaxTapBatch)
        return true;
    return dflash2_->record_tap(trunk_dev, n, static_cast<uint32_t>(dflash2_final_tap_slot_), stream_, err);
}

bool Mistral5Engine::run_block(size_t j, uint32_t n, std::string& err) {
    auto d = cfg_.dim;
    auto& b = blocks_[j];
    auto& desc = cfg_.blocks[j];
    const bool moe = (desc.ffn == FfnKind::Moe);
    const bool emit_q8 = !bulk_n_ && x_q8_buf_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
                         (n == 1u || (verifying_ && n <= 8u));
    auto needs_mixer_rht = [](const Block& blk) {
        return blk.qkv_gate.rht128 || blk.wq.rht128 || blk.wk.rht128 || blk.wv.rht128;
    };
    const bool block_readout_tap =
        dflash2_active_ && dflash2_ &&
        dflash2_->config().tap_mode == extensa::kit::DFlash2TapMode::BlockReadout &&
        j < dflash2_block_tap_slot_.size() && dflash2_block_tap_slot_[j] >= 0;

    auto write_and_prep_next = [&](const Connection& w_conn, const float* w_delta) -> bool {
        if (j + 1 < blocks_.size()) {
            const auto& nb = blocks_[j + 1];
            const bool next_moe = (cfg_.blocks[j + 1].ffn == FfnKind::Moe);
            WideWriteDualReadParams p{};
            p.H_bf16 = h_;
            p.delta_a = w_delta;
            p.delta_is_bf16 = false;
            p.write_logits = w_conn.write;
            p.retention_logits = w_conn.retention;
            p.max_forget = cfg_.wide_residual.retention_max_forget;
            p.read1_logits = nb.mix.read;
            p.gamma1 = nb.mix.norm;
            p.eps1 = cfg_.norm_eps;
            p.out1_f32 = x_;
            if (x_rht_ && !bulk_n_ && needs_mixer_rht(nb))
                p.out1_rht128_f32 = x_rht_;
            if (emit_q8) {
                auto xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, d, false);
                p.out1_q8 = xq.q;
                p.out1_q8_sc = xq.sc;
            }
            if (next_moe) {
                p.read2_logits = nb.shortcut;
                p.gamma2 = nb.pre_norm;
                p.eps2 = cfg_.norm_eps;
                p.out2_f32 = route_x_;
                if (route_x_rht_ && !bulk_n_ && nb.down.rht128)
                    p.out2_rht128_f32 = route_x_rht_;
                if (emit_q8) {
                    auto rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, d, false);
                    p.out2_q8 = rq.q;
                    p.out2_q8_sc = rq.sc;
                }
            }
            p.dim = d;
            p.batch = n;
            if (!wide_write_dual_read_rmsnorm(p, stream_, err))
                return false;
        } else if (!wide_res_write(h_, w_delta, nullptr, false, w_conn.write, w_conn.retention, d, n,
                                   cfg_.wide_residual.retention_max_forget, stream_, err)) {
            return false;
        }
        if (block_readout_tap) {
            if (!wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, norm_, d, n, cfg_.norm_eps, stream_, err) ||
                !record_dflash2_block_tap(j, norm_, n, err))
                return false;
        }
        return true;
    };

    verify_layer_ = desc.gdp_index;
    // Entry invariant: x_ holds unrotated b.mix read+RMSNorm, x_rht_ holds fused RHT-128 rotated x_ (if needed),
    // and (if moe) route_x_ / route_x_rht_ hold shortcut read+RMSNorm.
    if (dflash2_active_ && dflash2_ &&
        dflash2_->config().tap_mode != extensa::kit::DFlash2TapMode::BlockReadout) {
        if (!record_dflash2_block_tap(j, x_, n, err))
            return false;
    }
    const uint32_t eager_tile_cap =
        std::max<uint32_t>(1u, std::min<uint32_t>(window_rows(), gpu::kCpuMxfp4MaxVerifyBatch));
    const bool eager_3tier_overlap =
        moe && three_tier_compact_ && !doorbell_capturing_ && !gpu_route_ && !serial_ && !bulk_n_ &&
        (n <= eager_tile_cap) && (route_ready_ != nullptr);
    if (eager_3tier_overlap) {
        if (!route_begin_eager_3tier(b, route_x_, desc.moe_index, n, err))
            return false;
    } else if (moe && !route(b, route_x_, desc.moe_index, n, err)) {
        return false;
    }
    if (!(b.state ? mix_gdp(b, n, err) : mix_dsa(b, n, current_pos(), err)))
        return false;
    if (desc.ffn == FfnKind::None)
        return write_and_prep_next(b.mix, delta_);
    {
        WideWriteDualReadParams p{};
        p.H_bf16 = h_;
        p.delta_a = delta_;
        p.delta_is_bf16 = false;
        p.write_logits = b.mix.write;
        p.retention_logits = b.mix.retention;
        p.max_forget = cfg_.wide_residual.retention_max_forget;
        p.read1_logits = b.ffn.read;
        p.gamma1 = b.ffn.norm;
        p.eps1 = cfg_.norm_eps;
        p.out1_f32 = x_;
        if (x_rht_ && !bulk_n_ && b.w1.rht128)
            p.out1_rht128_f32 = x_rht_;
        if (emit_q8) {
            auto xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, d, false);
            p.out1_q8 = xq.q;
            p.out1_q8_sc = xq.sc;
        }
        p.dim = d;
        p.batch = n;
        if (!wide_write_dual_read_rmsnorm(p, stream_, err))
            return false;
    }
    if (!shared_ffn(b, n, err))
        return false;
    if (eager_3tier_overlap && !route_finish_eager_3tier(desc.moe_index, n, err))
        return false;
    if (moe && !finish_moe(b, n, err, j, desc.moe_index))
        return false;
    return write_and_prep_next(b.ffn, moe ? x_ : delta_);
}

// Replay blocks [begin, end) of a single-token (n==1) or verify (V in {2..8, 16, 32}) step,
// capturing on first use via kit::CudaGraphManager with bounded VRAM pool enforcement.
bool Mistral5Engine::run_graph(size_t begin, size_t end, uint32_t n, std::string& err) {
    const bool use_doorbell = doorbell_graph_ && doorbell_.is_doorbell_ready();
    const GraphKey key{n, dsa_graph_active_ ? dsa_graph_mode_ : static_cast<uint8_t>(0u), verifying_, use_doorbell};
    const uint32_t seg = static_cast<uint32_t>(begin);
    if (seg >= kMaxGraphSegments || !graphs_.is_initialized()) {
        for (size_t j = begin; j < end; ++j)
            if (!run_block(j, n, err))
                return false;
        return true;
    }

    uint32_t cached_b = 0u, cached_e = 0u;
    const bool already_cached = graphs_.has_cached_segment(key, seg, cached_b, cached_e);
    uint64_t free_before = 0ull, total_vram = 0ull;

    if (!already_cached && !graphs_.is_failed(key)) {
        // Bounded graph pool VRAM gate (DEAD_ENDS #8): run THIS uncaptured segment eagerly
        // without calling graphs_.mark_failed(key), so all already-captured segments of `key`
        // continue replaying at full graph speed even past pos > 2048 multi-segment splits.
        std::string qerr;
        if (query_vram_usage(free_before, total_vram, qerr) && !doorbell_.pool_budget.can_capture(free_before)) {
            for (size_t j = begin; j < end; ++j)
                if (!run_block(j, n, err))
                    return false;
            return true;
        }
    }

    if (!use_doorbell) {
        size_t layers = 0;
        for (size_t j = begin; j < end; ++j)
            if (cfg_.blocks[j].ffn == FfnKind::Moe) {
                const uint32_t ml = cfg_.blocks[j].moe_index;
                if (!(ml < fully_resident_.size() && fully_resident_[ml]))
                    ++layers;
            }
        const size_t cap = (n == 1) ? kMaxQueuedRoutes : std::max<size_t>(layers, kMaxQueuedRoutes / 2);
        if (!already_cached && !graphs_.is_failed(key)) {
            if (!serve_routes(0, true, err) || !cuda_stream_sync(copy_stream_, err))
                return false;
        }
        if (!serve_routes(cap - std::min(cap, layers), true, err) || !upload_slots(err))
            return false;
    } else {
        if (!upload_slots(err))
            return false;
    }

    if (kv_pager_active_)
        kv_pager_.begin_graph_step();
    RouteGuard end_graph_guard{[this] {
        if (kv_pager_active_)
            kv_pager_.end_graph_step();
    }};

    const uint64_t replays_before = graphs_.total_replays();
    auto record_fn = [&](std::string& e) -> bool {
        // CRITICAL deadlock guard: ONLY emit doorbell kernels when stream_ is ACTUALLY capturing
        // into a CUDA graph (if CudaGraphManager invokes record_fn eagerly on capture failure or
        // is_failed(key), doorbell_capturing_ stays false so eager route_hybrid_verify runs instead).
        const bool is_cap = !graphs_.is_failed(key) && kernels::doorbell_stream_is_capturing(stream_);
        capturing_ = is_cap;
        doorbell_capturing_ = use_doorbell && is_cap;
        for (size_t j = begin; j < end; ++j) {
            if (!run_block(j, n, e)) {
                capturing_ = false;
                doorbell_capturing_ = false;
                return false;
            }
        }
        capturing_ = false;
        doorbell_capturing_ = false;
        return true;
    };
    auto on_fail = [&](const GraphKey& fk, const std::string& cap_err) {
        if (fk.batch > 1u)
            verify_graph_ = false;
        else
            graph_ = verify_graph_ = false;
        if (fk.doorbell && fk.batch == 1u)
            doorbell_graph_ = false;
        std::fprintf(stderr, "[m5] graph capture (B=%u, dsa=%u, db=%u) failed, using eager: %s\n",
                     fk.batch, unsigned(fk.dsa_mode), unsigned(fk.doorbell), cap_err.c_str());
    };
    if (!graphs_.run_or_capture(key, seg, 0u, stream_, record_fn, err, 0u, moe_aux_stream_, on_fail))
        return false;

    if (graphs_.total_replays() > replays_before) {
        graphs_.set_segment_meta(key, seg, static_cast<uint32_t>(begin), static_cast<uint32_t>(end));
        if (!already_cached && free_before > 0ull) {
            uint64_t free_after = 0ull, ignored_tot = 0ull;
            std::string qerr;
            if (query_vram_usage(free_after, ignored_tot, qerr))
                doorbell_.pool_budget.record_capture(free_before, free_after);
        }
        if (use_doorbell) {
            if (!pump_doorbell_layers(begin, end, n, active_doorbell_gen_, err))
                return false;
        } else {
            for (size_t j = begin; j < end; ++j)
                if (cfg_.blocks[j].ffn == FfnKind::Moe) {
                    const uint32_t ml = cfg_.blocks[j].moe_index;
                    if (ml < fully_resident_.size() && fully_resident_[ml]) {
                        stats_.expert_cache_hits += n * cfg_.moe.top_k;
                        stats_.decode_expert_hits += n * cfg_.moe.top_k;
                    } else {
                        mailbox_.push_route(ml, n);
                    }
                }
        }
    }
    return true;
}

bool Mistral5Engine::ensure_operable_state(std::string& err) const {
    if (engine_state_ == EngineState::Uninitialized) {
        err = "Mistral5Engine is not initialized";
        return false;
    }
    if (engine_state_ == EngineState::Dirty) {
        err = "Mistral5Engine is dirty after a failed or cancelled operation; call reset() or prefill() first";
        return false;
    }
    return true;
}

bool Mistral5Engine::run(std::span<const int32_t> tokens, bool logits, std::string& err) {
    if (!ensure_operable_state(err))
        return false;
    auto d = cfg_.dim;
    const uint32_t n = static_cast<uint32_t>(tokens.size());
    if (!n || n > chunk_ || n + history_.size() > max_ctx()) {
        err = "empty batch or context exceeded";
        return false;
    }
    for (uint32_t j = 0; j < n; j++) {
        if (uint32_t(tokens[j]) >= cfg_.vocab_size) {
            err = "token outside vocabulary";
            return false;
        }
    }
    MutationGuard mut_guard(engine_state_);
    if (!doorbell_.init_attempted && !ensure_doorbell_and_graphs_init(err))
        return false;
    if (doorbell_.promote_in_flight && !drain_pending_promotions(err))
        return false;
    promoted_this_round_ = false;
    // Keep short non-bulk prefill chunks <= DFlash2Drafter::kMaxTapBatch (32) so every prompt token's
    // taps populate the DFlash2 sliding-window KV ring cleanly without truncation.
    if (dflash2_active_ && dflash2_ && !verifying_ && dump_last_hidden_path_.empty() &&
        n > extensa::kit::DFlash2Drafter::kMaxTapBatch) {
        for (size_t off = 0u; off < tokens.size(); off += extensa::kit::DFlash2Drafter::kMaxTapBatch) {
            const size_t step = std::min<size_t>(extensa::kit::DFlash2Drafter::kMaxTapBatch, tokens.size() - off);
            const bool want_logits = logits && (off + step == tokens.size());
            if (!run(tokens.subspan(off, step), want_logits, err))
                return false;
        }
        mut_guard.commit();
        return true;
    }

    // Flush any deferred DFlash2 commit BEFORE block 0 overwrites d_taps_.
    if (dflash2_active_ && dflash2_ && dflash2_->has_pending_commit()) {
        if (!dflash2_->flush_pending_commit(stream_, err))
            return false;
    }

    // Demand-allocate elastic KV + Indexer pages strictly at the step boundary (never mid-graph!).
    if (!ensure_kv_pages_for(static_cast<uint32_t>(history_.size()) + n, err))
        return false;

    ++decode_round_id_;
    if (three_tier_compact_) {
        tier_mgr_.begin_round(decode_round_id_);
        round_ssd_misses_ = 0u;
    }

    for (uint32_t j = 0; j < n; j++) {
        if (uint32_t(tokens[j]) >= cfg_.vocab_size) {
            err = "token outside vocabulary";
            return false;
        }
        if (!fetch_embed_row(tokens[j], input_.data() + size_t(j) * d, err))
            return false;
    }
    logits_valid_ = false;
    RouteGuard guard{[this] { abort_routes(); }};
    if (!cuda_copy_h2d_async(emb_, input_.data(), 2ull * n * d, stream_, err) ||
        !wide_res_init(emb_, h_, d, n, stream_, err))
        return false;
    if (!blocks_.empty()) {
        const auto& b0 = blocks_[0];
        const bool moe0 = (cfg_.blocks[0].ffn == FfnKind::Moe);
        const bool emit_q8 = !bulk_n_ && x_q8_buf_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
                             (n == 1u || (verifying_ && n <= 8u));
        const bool rht0 = x_rht_ && !bulk_n_ &&
                          (b0.qkv_gate.rht128 || b0.wq.rht128 || b0.wk.rht128 || b0.wv.rht128);
        WideWriteDualReadParams p{};
        p.H_bf16 = h_;
        p.read1_logits = b0.mix.read;
        p.gamma1 = b0.mix.norm;
        p.eps1 = cfg_.norm_eps;
        p.out1_f32 = x_;
        if (rht0)
            p.out1_rht128_f32 = x_rht_;
        if (emit_q8) {
            auto xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, d, false);
            p.out1_q8 = xq.q;
            p.out1_q8_sc = xq.sc;
        }
        if (moe0) {
            p.read2_logits = b0.shortcut;
            p.gamma2 = b0.pre_norm;
            p.eps2 = cfg_.norm_eps;
            p.out2_f32 = route_x_;
            if (route_x_rht_ && !bulk_n_ && b0.down.rht128)
                p.out2_rht128_f32 = route_x_rht_;
            if (emit_q8) {
                auto rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, d, false);
                p.out2_q8 = rq.q;
                p.out2_q8_sc = rq.sc;
            }
        }
        p.dim = d;
        p.batch = n;
        if (!wide_write_dual_read_rmsnorm(p, stream_, err))
            return false;
    }
    const bool doorbell_can_n =
        !doorbell_graph_ || (doorbell_.is_doorbell_ready() && n <= doorbell_.slot_layout().max_batch);
    const bool can_graph =
        doorbell_can_n &&
        ((n == 1 && !verifying_ && graph_) ||
         (verifying_ && verify_graph_ && kernels::is_verify_graph_bucket_batch(n, verify_graph_max_batch_))) &&
        graphs_.is_initialized();
    const uint32_t pos_now = static_cast<uint32_t>(current_pos());
    const bool dense_dsa_ok = can_graph && (pos_now + n <= cfg_.dsa.topk) &&
                              ((pos_now + n <= kDsaSplitMinPos) || (pos_now >= kDsaSplitMinPos)) &&
                              !(kv_pager_active_ && kv_pager_.any_host_kv_page());
    dsa_graph_active_ = dense_dsa_ok;
    dsa_graph_mode_ = dense_dsa_ok ? ((pos_now >= kDsaSplitMinPos) ? 2u : 1u) : 0u;
    if (dsa_graph_active_) {
        extensa::kit::StandardGraphParams gp{};
        gp.base_pos = current_pos();
        gp.n_tok = n;
        gp.is_sparse = 0u;
        gp.has_hits = 1u;
        if (!graphs_.update_params(gp, stream_, err))
            return false;
    }
    if (can_graph && doorbell_graph_ && doorbell_.is_doorbell_ready()) {
        doorbell_.reset_control_flags();
        if (!upload_slots(err) || !doorbell_.advance_step_gen(stream_, active_doorbell_gen_, err))
            return false;
    }
    const size_t max_seg_moe =
        doorbell_graph_ ? blocks_.size() : ((n == 1) ? kMaxQueuedRoutes : std::max<size_t>(1u, kMaxQueuedRoutes / 2));
    for (size_t j = 0; j < blocks_.size();) {
        size_t end = j;
        if (can_graph) {
            size_t unpinned_moe = 0;
            while (end < blocks_.size() && (blocks_[end].state || dsa_graph_active_)) {
                const bool is_unpinned_moe =
                    (cfg_.blocks[end].ffn == FfnKind::Moe) &&
                    !(cfg_.blocks[end].moe_index < fully_resident_.size() &&
                      fully_resident_[cfg_.blocks[end].moe_index]);
                if (is_unpinned_moe && unpinned_moe >= max_seg_moe && end > j)
                    break;
                if (is_unpinned_moe)
                    ++unpinned_moe;
                ++end;
            }
        }
        const size_t step_end = (end > j) ? end : (j + 1u);
        if (end > j ? !run_graph(j, end, n, err) : !run_block(j, n, err))
            return false;
        // Launch idle-tail async promote_stream right after the last MoE block completes so H2D
        // copies overlap tail dense blocks (M-M-) + readout + lm_head with 100% idle DDR5.
        if (three_tier_compact_ && !promoted_this_round_ && doorbell_.last_moe_block_idx != UINT32_MAX &&
            j <= doorbell_.last_moe_block_idx && doorbell_.last_moe_block_idx < step_end &&
            (n == 1u || verifying_)) {
            if (!launch_tail_promotions_async(stream_, err))
                return false;
        }
        j = step_end;
        // Answer misses early while the GPU is still working on submitted layers.
        if (!serve_routes(0, false, err))
            return false;
    }
    dsa_graph_active_ = false;
    // Catchup can overwrite scratch before the head runs. Only fuse a direct readout.
    gpu::Q8_1Vec head_q8{};
    const uint32_t head_rows = verifying_ ? n : 1u;
    if (logits && (verifying_ || (!mtp_active() && !dflash2_active_ && !dfly2_active_)) && head_rows <= 8 &&
        x_q8_buf_ && head_.q6.blocks && gpu::q6_dp4a_enabled() && !gpu::q6_is_bitplane(head_.q6))
        head_q8 = gpu::q8_1_vec_from_buf(x_q8_buf_, head_rows, d, false);
    auto readout = [&](const uint16_t* h, float* dst, uint32_t rows) {
        return wide_res_read_rmsnorm(h, readout_, final_norm_, nullptr, dst, d, rows, cfg_.norm_eps, stream_, err,
                                     kDefaultWideResStreams, {}, head_q8.q, head_q8.sc);
    };
    if (verifying_ || mtp_active() || dflash2_active_ || dfly2_active_) {
        if (!readout(h_, trunk_, n))
            return false;
        if (dflash2_active_ && !record_dflash2_final_tap(trunk_, n, err))
            return false;
        if (verifying_) {
            if (three_tier_compact_) {
                cpu_.clear_warm_list();
                (void)tier_mgr_.drain_ready_l3_lookahead();
                tier_mgr_.observe_round_ssd_misses(round_ssd_misses_, n);
            }
            const bool ok = guard.finish(
                serve_routes(0, true, err) &&
                (!logits || linear(head_, trunk_, device_logits_, n, err, stream_, &head_q8)) &&
                drain_pending_promotions(err));
            if (ok)
                mut_guard.commit();
            return ok;
        }
        if (dflash2_active_ && dflash2_) {
            if (n <= extensa::kit::DFlash2Drafter::kMaxTapBatch &&
                !dflash2_->defer_commit(n, current_pos(), stream_, err))
                return false;
            if (logits && !linear(head_, trunk_ + size_t(n - 1u) * d, device_logits_, 1, err))
                return false;
        } else if (dfly2_active_ && dfly2_) {
            if (last_hidden_ &&
                !cuda_copy_d2d_async(last_hidden_, trunk_ + size_t(n - 1u) * d, 4ull * d, stream_, err))
                return false;
            if (logits && !linear(head_, trunk_ + size_t(n - 1u) * d, device_logits_, 1, err))
                return false;
        } else if (mtp_active()) {
            if (!drain_pending_promotions(err) || !catchup(tokens, err) ||
                (logits && !linear(head_, last_hidden_, device_logits_, 1, err)))
                return false;
        }
    } else if (logits && (!readout(h_ + 3ull * (n - 1) * d, x_, 1) ||
                          !linear(head_, x_, device_logits_, 1, err, stream_, &head_q8)))
        return false;
    if (three_tier_compact_) {
        cpu_.clear_warm_list();
        (void)tier_mgr_.drain_ready_l3_lookahead();
        if (n == 1u)
            tier_mgr_.observe_round_ssd_misses(round_ssd_misses_, n);
    }
    if (!guard.finish(serve_routes(0, true, err) && drain_pending_promotions(err)))
        return false;
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    if (dfly2_active_ && dfly2_) {
        dfly2_state_pos_ = static_cast<int32_t>(history_.size());
        dfly2_->add_supplement_tokens(tokens.data(), n);
    }
    stats_.tokens_processed += n;
    logits_valid_ = logits;
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::forward_token(int32_t id, bool logits, std::string& err) {
    if (!ensure_operable_state(err))
        return false;
    if (uint32_t(id) >= cfg_.vocab_size || history_.size() >= max_ctx()) {
        err = "invalid token or context exceeded";
        return false;
    }
    MutationGuard mut_guard(engine_state_);
    if (!run({&id, 1}, logits, err))
        return false;
    if (three_tier_compact_) {
        if (pending_post_ingest_refill_) {
            ++post_ingest_decode_tokens_;
            if (post_ingest_decode_tokens_ >= 2u && !finish_3tier_bulk_refill(err))
                return false;
        }
        if (!run_tail_promotions(err))
            return false;
    }
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::copy_logits_to_host(std::vector<float>& row, std::string& err) {
    if (!ensure_operable_state(err))
        return false;
    if (!logits_valid_) {
        err = "no current logits";
        return false;
    }
    row.resize(cfg_.vocab_size);
    return cuda_copy_d2h_async(row.data(), device_logits_, row.size() * sizeof(float), stream_, err) &&
           finish_sync(err);
}

bool Mistral5Engine::q2_lmhead_topk(const float* x, uint32_t batch, uint32_t top_k, int32_t* out_ids,
                                    float* out_vals, std::string& err) {
    gpu::Q2ExactFormat fmt = gpu::Q2ExactFormat::Q6_32;
    const void* exact_w = nullptr;
    const void* exact_aux = nullptr;
    const gpu::Q6Matrix* exact_q6 = nullptr;
    if (head_.q6.blocks) {
        fmt = gpu::Q2ExactFormat::Q6_32;
        exact_q6 = &head_.q6;
    } else if (head_.bf) {
        fmt = gpu::Q2ExactFormat::Bf16;
        exact_w = head_.bf;
    } else if (head_.mx.data) {
        fmt = gpu::Q2ExactFormat::MxFp8;
        exact_w = head_.mx.data;
        exact_aux = head_.mx.scales;
    } else {
        err = "q2_lmhead_topk: unsupported exact lm_head format";
        return false;
    }
    const uint32_t max_cand = std::min<uint32_t>(kQ2LmheadMaxCand, head_.rows);
    const uint32_t k = std::min(top_k, max_cand);
    for (uint32_t off = 0; off < batch; off += kQ2LmheadMaxBatch) {
        const uint32_t n = std::min(kQ2LmheadMaxBatch, batch - off);
        if (!gpu::gemv_q2_lmhead_screened_topk(head_.q2, fmt, exact_w, exact_aux, exact_q6, head_.rows, head_.cols,
                                               x + size_t(off) * head_.cols, n, k, max_cand, q2_ws_,
                                               out_ids + size_t(off) * k, out_vals + size_t(off) * k, stream_, err))
            return false;
    }
    return true;
}

bool Mistral5Engine::can_screen(const SamplingParams& p) const {
    return (q2_lmhead_active() || (screen_ && gpu::q6_is_bitplane(head_.q6))) && p.temperature <= 0 &&
           p.repetition_penalty == 1;
}

bool Mistral5Engine::can_gpu_topk_sample(const SamplingParams& p) const {
    if (!screen_ || !head_.q6.blocks || head_.q6.bf16_ref != nullptr || (head_.cols & 1023u) != 0u)
        return false;
    if (p.temperature <= 0.0f || p.repetition_penalty != 1.0f)
        return false;
    if (p.top_k > 0)
        return static_cast<uint32_t>(p.top_k) <= kSampleTopK;
    return p.top_k == 0 && min_p_ > 0.0f;
}

bool Mistral5Engine::lmhead_topk_unscreened(const float* x, uint32_t batch, uint32_t top_k, int32_t* out_ids,
                                            float* out_vals, std::string& err, float min_p_delta) {
    if (gpu::q6_is_bitplane(head_.q6)) {
        return gpu::gemv_q6_lmhead_screened_topk_batch(head_.q6, x, batch, top_k, screen_, out_ids, out_vals,
                                                       stream_, err, nullptr, min_p_delta);
    }
    for (uint32_t off = 0u; off < batch; off += 8u) {
        const uint32_t n = std::min<uint32_t>(8u, batch - off);
        if (!gpu::gemv_q6_lmhead_topk_batch(head_.q6, x + size_t(off) * head_.cols, n, top_k, screen_,
                                            out_ids + size_t(off) * top_k, out_vals + size_t(off) * top_k,
                                            stream_, err))
            return false;
    }
    return true;
}

bool Mistral5Engine::sample_topk_candidates(const int32_t* ids,
                                            const float* vals,
                                            uint32_t k,
                                            uint32_t vocab_size,
                                            const SamplingParams& p,
                                            float min_p,
                                            uint64_t seed,
                                            int32_t& out_token) {
    if (!ids || !vals || k == 0u || k > kSampleTopK || p.temperature <= 0.0f)
        return false;
    for (uint32_t j = 0u; j < k; ++j) {
        if (!std::isfinite(vals[j]) || uint32_t(ids[j]) >= vocab_size)
            return false;
    }
    const float peak = vals[0];
    // Exact mathematical tail certificate when top_k == 0 && min_p > 0:
    // Because vals[0..k-1] are the exact top-k logits in descending order, every remaining
    // token in the vocabulary has logit <= vals[k-1]. If exp((vals[k-1] - vals[0]) / T) < min_p,
    // token k-1 (and every lower-logit token) is strictly pruned by min_p, so the surviving
    // distribution is bit-identical to full-vocabulary sampling.
    if (p.top_k == 0 && k < vocab_size) {
        if (min_p <= 0.0f)
            return false;
        const float tail_prob = std::exp((vals[k - 1u] - peak) / p.temperature);
        if (!(tail_prob < min_p))
            return false;
    }
    uint32_t eff_k = (p.top_k > 0) ? std::min<uint32_t>(k, static_cast<uint32_t>(p.top_k)) : k;
    std::array<float, kSampleTopK> probs{};
    double sum = 0.0;
    for (uint32_t j = 0u; j < eff_k; ++j) {
        const float v = std::exp((vals[j] - peak) / p.temperature);
        if (min_p > 0.0f && v < min_p && j > 0u) {
            eff_k = j;
            break;
        }
        probs[j] = v;
        sum += v;
    }
    double mass = 0.0;
    uint32_t keep = 0u;
    do {
        mass += probs[keep++];
    } while (keep < eff_k && mass < p.top_p * sum);
    std::mt19937_64 rng(seed);
    double draw = std::generate_canonical<double, 53>(rng) * mass;
    out_token = ids[0];
    for (uint32_t j = 0u; j < keep; ++j) {
        out_token = ids[j];
        draw -= probs[j];
        if (draw <= 0.0)
            break;
    }
    return true;
}

void Mistral5Engine::record_suffix_tokens(int32_t anchor, std::span<const int32_t> emitted) {
    if (!suffix_cache_.is_enabled())
        return;
    if (suffix_req_buf_.empty() && anchor >= 0)
        suffix_req_buf_.push_back(anchor);
    bool hit_eos = false;
    for (int32_t t : emitted) {
        if (t >= 0)
            suffix_req_buf_.push_back(t);
        if (t == extensa::kit::kTekkenStopTokenId)
            hit_eos = true;
    }
    if (hit_eos && !suffix_req_buf_.empty()) {
        suffix_cache_.record_output(suffix_req_buf_);
        suffix_req_buf_.clear();
        note_suffix_cache_request_completed();
    }
}

bool Mistral5Engine::forward_token_and_sample(int32_t id, const SamplingParams& p, const std::vector<int32_t>& recent,
                                              int32_t& result, std::string& err,
                                              const server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tc) {
    if (!ensure_operable_state(err))
        return false;
    if (uint32_t(id) >= cfg_.vocab_size || history_.size() >= max_ctx()) {
        err = "invalid token or context exceeded";
        return false;
    }
    MutationGuard mut_guard(engine_state_);
    const bool step_ok = [&]() -> bool {
        if (can_screen(p) && !grammar && !tc) {
            if (!forward_token(id, false, err))
                return false;
            const bool trunk_ready = dflash2_active_ || dfly2_active_;
            const float* h_out = trunk_ready ? trunk_ : x_;
            if (!trunk_ready &&
                !wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, x_, cfg_.dim, 1, cfg_.norm_eps, stream_, err))
                return false;
            const bool ok = q2_lmhead_active()
                                ? q2_lmhead_topk(h_out, 1, 1, routes_, route_w_, err)
                                : gpu::gemv_q6_lmhead_screened_argmax_batch(head_.q6, h_out, 1, screen_, routes_, stream_,
                                                                            err);
            if (!ok || !cuda_copy_d2h_async(&result, routes_, 4, stream_, err) || !finish_sync(err))
                return false;
            if (dflash2_active_ && dflash2_)
                dflash2_->add_supplement_tokens(&result, 1u);
            if (dfly2_active_ && dfly2_)
                dfly2_->add_supplement_tokens(&result, 1u);
            record_suffix_tokens(id, {&result, 1});
            return true;
        }
        if (can_gpu_topk_sample(p) && !grammar && !tc) {
            if (!forward_token(id, false, err))
                return false;
            const bool trunk_ready = dflash2_active_ || dfly2_active_;
            const float* h_out = trunk_ready ? trunk_ : x_;
            if (!trunk_ready &&
                !wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, x_, cfg_.dim, 1, cfg_.norm_eps, stream_, err))
                return false;
            const uint32_t topk_k =
                std::min<uint32_t>(p.top_k > 0 ? static_cast<uint32_t>(p.top_k) : kSampleTopK, cfg_.vocab_size);
            const float min_p_delta = (min_p_ > 0.0f && p.temperature > 0.0f)
                                          ? (p.temperature * std::log(min_p_))
                                          : -std::numeric_limits<float>::infinity();
            if (!lmhead_topk_unscreened(h_out, 1u, topk_k, routes_, route_w_, err, min_p_delta) ||
                !cuda_copy_d2h_async(topk_ids_.data(), routes_, sizeof(int32_t) * topk_k, stream_, err) ||
                !cuda_copy_d2h_async(topk_vals_.data(), route_w_, sizeof(float) * topk_k, stream_, err) ||
                !finish_sync(err))
                return false;
            if (!sample_topk_candidates(topk_ids_.data(), topk_vals_.data(), topk_k, cfg_.vocab_size, p, min_p_,
                                        p.seed + history_.size(), result)) {
                // Rare flat-entropy tail-certificate fallback: score full vocabulary for this row only.
                if (!linear(head_, h_out, device_logits_, 1u, err) ||
                    !cuda_copy_d2h_async(logits_.data(), device_logits_, 4ull * cfg_.vocab_size, stream_, err) ||
                    !finish_sync(err) ||
                    !sample_row(p, recent, p.seed + history_.size(), result, err))
                    return false;
            }
            if (dflash2_active_ && dflash2_)
                dflash2_->add_supplement_tokens(&result, 1u);
            if (dfly2_active_ && dfly2_)
                dfly2_->add_supplement_tokens(&result, 1u);
            record_suffix_tokens(id, {&result, 1});
            return true;
        }
        if (!forward_token(id, true, err) || !sample_next(p, recent, result, err, grammar, tc))
            return false;
        if (dflash2_active_ && dflash2_)
            dflash2_->add_supplement_tokens(&result, 1u);
        if (dfly2_active_ && dfly2_)
            dfly2_->add_supplement_tokens(&result, 1u);
        record_suffix_tokens(id, {&result, 1});
        return true;
    }();
    if (step_ok)
        mut_guard.commit();
    return step_ok;
}

bool Mistral5Engine::sample_next(const SamplingParams& p, const std::vector<int32_t>& recent, int32_t& result,
                                 std::string& err, const server::JsonGrammarRunner* grammar,
                                 server::ToolChoiceRunner* tc) {
    if (!copy_logits_to_host(logits_, err))
        return false;
    return sample_row(p, recent, p.seed + history_.size(), result, err, grammar, tc);
}

bool Mistral5Engine::sample_logits_cpu(std::vector<float>& logits,
                                       std::vector<int32_t>& order,
                                       const SamplingParams& p,
                                       float min_p,
                                       std::span<const int32_t> recent,
                                       uint64_t seed,
                                       int32_t& result,
                                       std::string& err,
                                       const server::JsonGrammarRunner* grammar,
                                       server::ToolChoiceRunner* tc) {
    const uint32_t vocab_size = static_cast<uint32_t>(logits.size());
    if (order.size() < logits.size()) order.resize(logits.size());
    if (p.repetition_penalty > 0 && p.repetition_penalty != 1)
        for (auto token : recent)
            if (uint32_t(token) < vocab_size) {
                auto& value = logits[token];
                value *= value < 0 ? p.repetition_penalty : 1 / p.repetition_penalty;
            }
    size_t count = 0;
    for (int32_t id = 0; id < int32_t(vocab_size); id++) {
        if (!std::isfinite(logits[id]))
            continue;
        if (grammar && grammar->is_active() && !grammar->is_token_allowed(grammar->state(), id))
            continue;
        if (tc && tc->is_active() && tc->is_constraining() && !tc->is_token_allowed(tc->state(), id))
            continue;
        order[count++] = id;
    }
    if (!count) {
        err = "no allowed finite logits";
        return false;
    }
    auto cmp = [&](int a, int b) { return logits[a] == logits[b] ? a < b : logits[a] > logits[b]; };
    auto first = order.begin();
    if (p.temperature <= 0) {
        result = *std::min_element(first, first + count, cmp);
        return true;
    }
    if (min_p > 0.0f) {
        const float peak_raw = logits[*std::min_element(first, first + count, cmp)];
        const float floor_logit = peak_raw + p.temperature * std::log(min_p) - 1e-3f;
        count = static_cast<size_t>(
            std::partition(first, first + count, [&](int id) { return logits[id] >= floor_logit; }) - first);
    }
    auto k = p.top_k > 0 ? std::min<size_t>(count, p.top_k) : count;
    const bool need_sort = (p.top_p < 1.0f) || (min_p > 0.0f);
    if (need_sort) {
        std::partial_sort(first, first + k, first + count, cmp);
    } else if (k < count) {
        std::nth_element(first, first + k, first + count, cmp);
    }
    const float peak = need_sort ? logits[order[0]] : logits[*std::min_element(first, first + k, cmp)];
    double sum = 0;
    for (size_t j = 0; j < k; j++) {
        float& v = logits[order[j]];
        v = std::exp((v - peak) / p.temperature);
        if (min_p > 0.0f && v < min_p && j) {
            k = j;
            break;
        }
        sum += v;
    }
    double mass = 0;
    size_t keep = 0;
    if (!need_sort) {
        mass = sum;
        keep = k;
    } else {
        do {
            mass += logits[order[keep++]];
        } while (keep < k && mass < p.top_p * sum);
    }
    std::mt19937_64 rng(seed);
    double draw = std::generate_canonical<double, 53>(rng) * mass;
    for (size_t j = 0; j < keep; j++) {
        result = order[j];
        draw -= logits[result];
        if (draw <= 0)
            break;
    }
    return true;
}

bool Mistral5Engine::sample_row(const SamplingParams& p, std::span<const int32_t> recent, uint64_t seed,
                                int32_t& result, std::string& err, const server::JsonGrammarRunner* grammar,
                                server::ToolChoiceRunner* tc) {
    return sample_logits_cpu(logits_, order_, p, min_p_, recent, seed, result, err, grammar, tc);
}

bool Mistral5Engine::shared_ffn(const Block& b, uint32_t n, std::string& err) {
    gpu::Q8_1Vec xq{};
    const gpu::Q8_1Vec* xq_ptr = nullptr;
    if (&b != &mtp_ && !bulk_n_ && x_q8_buf_ && gpu::q6_dp4a_enabled() && (n == 1u || (verifying_ && n <= 8u))) {
        xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, cfg_.dim, false);
        xq_ptr = &xq;
    }
    const float* xr = (&b != &mtp_ && !bulk_n_ && b.w1.rht128) ? x_rht_ : nullptr;
    return linear(b.w1, x_, hidden_, n, err, nullptr, xq_ptr, xr) &&
           ops::clamped_relu2_f32(hidden_, hidden_, size_t(n) * b.w1.rows, cfg_.squared_relu_tanh_clamp_scale, stream_,
                                  err) &&
           linear(b.w2, hidden_, delta_, n, err);
}

bool Mistral5Engine::mtp_route_hot_q2_q3(const float* x, std::string& err) {
    const auto& m = cfg_.moe;
    const uint32_t k = m.top_k;
    const auto space =
        m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
    auto s = moe_aux_stream_;

    if (mtp_hot_slots_host_.empty() && mtp_hot_slots_dev_ != nullptr) {
        mtp_hot_slots_host_.assign(m.num_experts, nullptr);
        if (!cuda_copy_d2h(mtp_hot_slots_host_.data(), mtp_hot_slots_dev_,
                           sizeof(const uint8_t*) * m.num_experts, err))
            return false;
    }
    if (!cuda_event_record(ready_, stream_, err) || !cuda_stream_wait_event(s, ready_, err) ||
        !ops::router_gemv_topk_m5(mtp_.gate, mtp_.bias, x, router_, routes_, route_w_, 1u, m.num_experts, k, cfg_.dim,
                                  space, m.routed_scale, s, err) ||
        !linear(mtp_.down, x, latent_, 1u, err, s) ||
        !cuda_copy_d2h_async(ids_.data(), routes_, sizeof(int32_t) * k, s, err) ||
        !cuda_stream_sync(s, err))
        return false;

    uint32_t hits = 0u;
    for (uint32_t j = 0u; j < k; ++j) {
        const uint32_t eid = static_cast<uint32_t>(ids_[j]);
        if (eid >= m.num_experts) {
            err = "mtp_route_hot_q2_q3: invalid router index";
            return false;
        }
        const uint8_t* ptr = (eid < mtp_hot_slots_host_.size()) ? mtp_hot_slots_host_[eid] : nullptr;
        table_[j] = ptr;
        if (ptr != nullptr)
            ++hits;
    }
    stats_.decode_expert_hits += hits;
    stats_.decode_expert_misses += (k - hits);

    if (hits == 0u) {
        if (!cuda_memset_zero_async(gpu_, sizeof(float) * layout_.latent_dim, s, err))
            return false;
        return cuda_event_record(done_, s, err) && (!serial_ || cuda_event_sync(done_, err));
    }

    const uint8_t** ptrs_dev = mtp_active_ptrs_dev_ ? mtp_active_ptrs_dev_ : slot_table_;
    if (!cuda_copy_h2d_async(ptrs_dev, table_.data(), sizeof(const uint8_t*) * k, s, err))
        return false;

    const bool ok = (mtp_hot_plan_.format == MtpExpertQuantFormat::Q3_32)
                        ? mtp_hot_experts_q3_gpu(ptrs_dev, route_w_, latent_, static_cast<float*>(experts_), gpu_, 1u,
                                                 k, layout_.latent_dim, layout_.expert_hidden_dim,
                                                 cfg_.squared_relu_tanh_clamp_scale, s, err)
                        : mtp_hot_experts_q2_gpu(ptrs_dev, route_w_, latent_, static_cast<float*>(experts_), gpu_, 1u,
                                                 k, layout_.latent_dim, layout_.expert_hidden_dim,
                                                 cfg_.squared_relu_tanh_clamp_scale, s, err);
    if (!ok)
        return false;
    return cuda_event_record(done_, s, err) && (!serial_ || cuda_event_sync(done_, err));
}

bool Mistral5Engine::maybe_slide_mtp_kv_ring(uint32_t& pos_in_ring, std::string& err) {
    const uint32_t cap = mtp_hot_plan_.kv_ring.capacity_tokens;
    if (cap == 0u || cap >= max_ctx())
        return true;
    const auto kv_view = mtp_kv_view();
    const auto idx_view = mtp_idx_view();
    if (kv_view.pages != nullptr || kv_view.contiguous == nullptr || idx_view.contiguous == nullptr)
        return true;
    if (pos_in_ring < mtp_kv_ring_base_pos_) {
        mtp_kv_ring_base_pos_ = 0u;
        mtp_kv_ring_len_ = 0u;
    }
    uint32_t rel = pos_in_ring - mtp_kv_ring_base_pos_;
    while (mtp_hot_plan_.kv_ring.needs_slide(rel)) {
        const uint32_t keep = mtp_hot_plan_.kv_ring.slide_keep_count();
        const uint32_t drop = mtp_hot_plan_.kv_ring.slide_drop_count();
        if (drop == 0u || keep > drop) {
            err = "maybe_slide_mtp_kv_ring: invalid ring capacity";
            return false;
        }
        if (kv_view.format == DsaKvFormat::Fp8_528_Split) {
            if (!cuda_copy_d2d_async(kv_view.contiguous,
                                     kv_view.contiguous + uint64_t(drop) * sizeof(DsaFp8KvCodes),
                                     uint64_t(keep) * sizeof(DsaFp8KvCodes), stream_, err) ||
                !cuda_copy_d2d_async(kv_view.contiguous + kv_view.split_scale_offset_bytes,
                                     kv_view.contiguous + kv_view.split_scale_offset_bytes +
                                         uint64_t(drop) * sizeof(DsaFp8KvScales),
                                     uint64_t(keep) * sizeof(DsaFp8KvScales), stream_, err))
                return false;
        } else {
            const uint64_t row_bytes =
                (kv_view.format == DsaKvFormat::Bf16_1024) ? sizeof(DsaBf16KvRow) : sizeof(DsaFp8KvRow);
            if (!cuda_copy_d2d_async(kv_view.contiguous, kv_view.contiguous + uint64_t(drop) * row_bytes,
                                     uint64_t(keep) * row_bytes, stream_, err))
                return false;
        }
        if (!cuda_copy_d2d_async(idx_view.contiguous,
                                 idx_view.contiguous + uint64_t(drop) * sizeof(DsaIdxKRow),
                                 uint64_t(keep) * sizeof(DsaIdxKRow), stream_, err))
            return false;
        mtp_kv_ring_base_pos_ += drop;
        rel = pos_in_ring - mtp_kv_ring_base_pos_;
        mtp_kv_ring_len_ = keep;
    }
    pos_in_ring = rel;
    if (rel + 1u > mtp_kv_ring_len_)
        mtp_kv_ring_len_ = rel + 1u;
    return true;
}

bool Mistral5Engine::mtp_step(int32_t token, uint32_t pos, const float* previous, MtpStepMode mode, std::string& err) {
    auto d = cfg_.dim;
    if (mtp_kv_view().pages != nullptr) {
        if (!ensure_kv_pages_for(pos + 1u, err))
            return false;
    }
    uint32_t ring_pos = pos;
    if (!maybe_slide_mtp_kv_ring(ring_pos, err))
        return false;
    RouteGuard guard{[this] { abort_routes(); }};
    auto rms = [&](const float* in, const float* gamma, float* dst) {
        return ops::moe_latent_sum_rmsnorm_m5(in, nullptr, gamma, nullptr, dst, 1, d, cfg_.norm_eps, stream_, err);
    };
    auto add = [&](const float* src) {
        // Exact FP32 residual_ += src via single-stream wide_res_write (rho = 1 - 2*0.5 = 0, w = 2*0.5 = 1).
        return wide_res_write(emb_, residual_, src, false, mtp_zero_f32_, mtp_zero_f32_, d, 1, 2.0f, stream_, err, 1u,
                              residual_);
    };
    if (!fetch_embed_row(token, input_.data(), err) ||
        !cuda_copy_h2d_async(emb_, input_.data(), 2ull * d, stream_, err) ||
        !blas_.convert_bf16_to_f32(emb_, x_, d, stream_, err) || !rms(x_, norm_e_, concat_) ||
        !rms(previous, norm_h_, concat_ + d) || !linear(mtp_linear_, concat_, residual_, 1, err) ||
        !rms(residual_, mtp_.mix.norm, x_))
        return false;
    if (mode == MtpStepMode::KeysOnly)
        return guard.finish(mix_dsa(mtp_, 1, ring_pos, err, true));
    const bool shortcut = cfg_.mtp.shortcut_moe;
    if (shortcut && (!rms(residual_, mtp_.pre_norm, route_x_) || !route(mtp_, route_x_, cfg_.num_moe_layers, 1, err)))
        return false;
    return guard.finish(
        mix_dsa(mtp_, 1, ring_pos, err) && add(delta_) && rms(residual_, mtp_.ffn.norm, x_) &&
        (shortcut || route(mtp_, x_, cfg_.num_moe_layers, 1, err)) && shared_ffn(mtp_, 1, err) &&
        finish_moe(mtp_, 1, err) &&
        ops::moe_latent_sum_rmsnorm_m5(residual_, x_, mtp_norm_, nullptr, draft_hidden_, 1, d, cfg_.norm_eps, stream_,
                                       err) &&
        serve_routes(0, true, err));
}

// Launch the greedy choice for n rows of final hidden states. Same result as forward_token_and_sample().
bool Mistral5Engine::greedy(const float* x, uint32_t n, std::string& err) {
    const bool ok = q2_lmhead_active()
                        ? q2_lmhead_topk(x, n, 1, routes_, route_w_, err)
                        : gpu::gemv_q6_lmhead_screened_argmax_batch(head_.q6, x, n, screen_, routes_, stream_, err);
    return ok && cuda_copy_d2h_async(ids_.data(), routes_, 4ull * n, stream_, err) && finish_sync(err);
}

// Row i pairs trunk hidden i with token i+1. Both caches use absolute positions:
// rejected suffixes are unreachable and overwritten before the next causal read.
bool Mistral5Engine::catchup(std::span<const int32_t> tokens, std::string& err, bool drafted, bool exact) {
    const size_t start = history_.empty() || drafted || mtp_anchor_cached_ ? 1 : 0;
    mtp_anchor_cached_ = false;
    const size_t total = tokens.size() > start ? tokens.size() - start : 0;
    const uint32_t d = cfg_.dim;
    if (total > 0u && mtp_kv_view().pages != nullptr) {
        if (!ensure_kv_pages_for(static_cast<uint32_t>(history_.size() + start + total), err))
            return false;
    }
    if (total == 1) {
        if (!mtp_step(tokens[start], static_cast<uint32_t>(history_.size() + start - 1),
                      start ? trunk_ + (start - 1) * d : last_hidden_, MtpStepMode::KeysOnly, err))
            return false;
    } else if (total > 1) {
        const bool saved_verifying = verifying_;
        RouteGuard restore_verify{[this, saved_verifying] { verifying_ = saved_verifying; }};
        if (exact)
            verifying_ = true;
        const uint32_t tile_max = std::min<uint32_t>(chunk_, bulk_n_ ? bulk_dense_rows() : chunk_);
        auto cs = static_cast<cudaStream_t>(stream_);
        const size_t row_bytes = size_t(d) * sizeof(float);
        const uint32_t ring_cap = mtp_hot_plan_.kv_ring.capacity_tokens;
        const bool bounded_ring = (ring_cap > 0u && ring_cap < max_ctx() && mtp_kv_view().pages == nullptr);
        for (size_t off = 0; off < total;) {
            uint32_t tile = uint32_t(std::min<size_t>(tile_max, total - off));
            uint32_t ring_pos = uint32_t(history_.size() + start + off - 1);
            if (!maybe_slide_mtp_kv_ring(ring_pos, err))
                return false;
            if (bounded_ring && ring_pos + tile > ring_cap)
                tile = ring_cap - ring_pos;
            if (off && !cuda_stream_sync(stream_, err))
                return false;
            for (uint32_t r = 0; r < tile; ++r)
                if (!fetch_embed_row(tokens[start + off + r], input_.data() + size_t(r) * d, err))
                    return false;
            if (!cuda_copy_h2d_async(emb_, input_.data(), 2ull * tile * d, stream_, err) ||
                !blas_.convert_bf16_to_f32(emb_, x_, tile * d, stream_, err) ||
                !ops::moe_latent_sum_rmsnorm_m5(x_, nullptr, norm_e_, nullptr, delta_, tile, d, cfg_.norm_eps, stream_,
                                                err))
                return false;
            const float* prev_ptr = nullptr;
            if (start + off >= 1) {
                prev_ptr = trunk_ + (start + off - 1) * d;
            } else if (tile == 1) {
                prev_ptr = last_hidden_;
            } else {
                if (!cuda_copy_d2d_async(x_, last_hidden_, row_bytes, stream_, err) ||
                    !cuda_copy_d2d_async(x_ + d, trunk_, size_t(tile - 1) * row_bytes, stream_, err))
                    return false;
                prev_ptr = x_;
            }
            if (!ops::moe_latent_sum_rmsnorm_m5(prev_ptr, nullptr, norm_h_, nullptr, norm_, tile, d, cfg_.norm_eps,
                                                stream_, err))
                return false;
            const cudaError_t c1 =
                cudaMemcpy2DAsync(hidden_, 2 * row_bytes, delta_, row_bytes, row_bytes, tile, cudaMemcpyDeviceToDevice,
                                  cs);
            const cudaError_t c2 =
                c1 == cudaSuccess
                    ? cudaMemcpy2DAsync(hidden_ + d, 2 * row_bytes, norm_, row_bytes, row_bytes, tile,
                                        cudaMemcpyDeviceToDevice, cs)
                    : c1;
            if (c2 != cudaSuccess) {
                err = std::string("MTP batched concat copy failed: ") + cudaGetErrorString(c2);
                return false;
            }
            if (!linear(mtp_linear_, hidden_, delta_, tile, err) ||
                !ops::moe_latent_sum_rmsnorm_m5(delta_, nullptr, mtp_.mix.norm, nullptr, x_, tile, d, cfg_.norm_eps,
                                                stream_, err) ||
                !mix_dsa(mtp_, tile, ring_pos, err, true))
                return false;
            if (bounded_ring && ring_pos + tile > mtp_kv_ring_len_)
                mtp_kv_ring_len_ = ring_pos + tile;
            off += tile;
        }
        verifying_ = saved_verifying;
        restore_verify.armed = false;
    }
    return cuda_copy_d2d_async(last_hidden_, trunk_ + (tokens.size() - 1) * d, 4ull * d, stream_, err);
}

bool Mistral5Engine::verify(std::span<const int32_t> window, const SamplingParams& p,
                            const std::vector<int32_t>& recent, std::vector<int32_t>& out, std::string& err,
                            bool drafted, bool used_suffix) {
    if (!ensure_operable_state(err))
        return false;
    MutationGuard mut_guard(engine_state_);
    const bool argmax = can_screen(p);
    const bool gpu_topk = !argmax && can_gpu_topk_sample(p);
    const uint32_t topk_k =
        gpu_topk ? std::min<uint32_t>(p.top_k > 0 ? static_cast<uint32_t>(p.top_k) : kSampleTopK, cfg_.vocab_size)
                 : 0u;
    const bool need_full_logits = !(argmax || gpu_topk);
    verifying_ = true;
    bool ok = run(window, need_full_logits, err);
    if (ok && argmax)
        ok = greedy(trunk_, static_cast<uint32_t>(window.size()), err);
    else if (ok && gpu_topk) {
        const float min_p_delta = (min_p_ > 0.0f && p.temperature > 0.0f)
                                      ? (p.temperature * std::log(min_p_))
                                      : -std::numeric_limits<float>::infinity();
        ok = lmhead_topk_unscreened(trunk_, static_cast<uint32_t>(window.size()), topk_k, routes_, route_w_, err,
                                    min_p_delta) &&
             cuda_copy_d2h_async(topk_ids_.data(), routes_, sizeof(int32_t) * window.size() * topk_k, stream_, err) &&
             cuda_copy_d2h_async(topk_vals_.data(), route_w_, sizeof(float) * window.size() * topk_k, stream_, err) &&
             finish_sync(err);
    }
    verifying_ = false;
    if (!ok)
        return false;
    recent_.assign(recent.begin(), recent.end());
    out.clear();
    // A deterministic proposal is a point mass q(d)=1. A single target draw accepts d
    // with probability p(d); on rejection it already has law (p-q)+ / (1-p(d)).
    // Reusing the ordinary per-position seed also preserves stochastic replay.
    for (size_t j = 0; j < window.size(); ++j) {
        int32_t token = argmax ? ids_[j] : 0;
        if (gpu_topk) {
            const uint64_t row_seed = p.seed + history_.size() + j + 1;
            if (!sample_topk_candidates(topk_ids_.data() + j * topk_k, topk_vals_.data() + j * topk_k, topk_k,
                                        cfg_.vocab_size, p, min_p_, row_seed, token)) {
                // Rare flat-entropy tail-certificate fallback: score full vocabulary for this row only.
                if (!linear(head_, trunk_ + size_t(j) * cfg_.dim, device_logits_, 1u, err) ||
                    !cuda_copy_d2h_async(logits_.data(), device_logits_, 4ull * cfg_.vocab_size, stream_, err) ||
                    !finish_sync(err) || !sample_row(p, recent_, row_seed, token, err))
                    return false;
            }
        } else if (!argmax) {
            if (!cuda_copy_d2h_async(logits_.data(), device_logits_ + j * cfg_.vocab_size, 4ull * cfg_.vocab_size,
                                     stream_, err) ||
                !finish_sync(err) || !sample_row(p, recent_, p.seed + history_.size() + j + 1, token, err))
                return false;
        }
        out.push_back(token);
        if (j + 1 == window.size() || token != window[j + 1])
            break;
        recent_.push_back(token);
    }
    const uint32_t count = static_cast<uint32_t>(out.size());
    if (cfg_.num_gdp_layers) {
        const uint32_t stride = g_.qkv_channels() + g_.z_dim(), ab = 4u * g_.h_v;
        if (!gdp_conv_replay_commit_all_layers(gdp_states_base_, gdp_state_stride_, gdp_rings_base_, gdp_ring_stride_,
                                               gdp_conv_ptrs_, verify_qkv_, verify_ab_, verify_ab_ + g_.h_v,
                                               gdp_alog_ptrs_, gdp_dt_ptrs_, g_, cfg_.num_gdp_layers, window_rows(),
                                               count, stride, ab, ab, 0, stream_, err))
            return false;
    }
    if (dflash2_active_ && dflash2_) {
        if (!dflash2_->defer_commit(count, current_pos(), stream_, err))
            return false;
        dflash2_->add_supplement_tokens(out.data(), count);
    }
    if (dfly2_active_ && dfly2_) {
        if (last_hidden_ &&
            !cuda_copy_d2d_async(last_hidden_, trunk_ + size_t(count - 1u) * cfg_.dim, 4ull * cfg_.dim, stream_, err))
            return false;
        if (static_cast<uint32_t>(history_.size()) + count > cfg_.dsa.topk &&
            dfly2_sel_work_ != nullptr && dfly2_sel_snap_ != nullptr) {
            const uint32_t win = window_rows();
            const uint32_t topk = cfg_.dsa.topk;
            for (uint32_t slot = 0u; slot < dfly2_num_sel_slots_; ++slot) {
                if (!cuda_copy_d2d_async(
                        dfly2_sel_snap_ + static_cast<size_t>(slot) * topk,
                        dfly2_sel_work_ + (static_cast<size_t>(slot) * win + (count - 1u)) * topk,
                        static_cast<uint64_t>(topk) * sizeof(int32_t), stream_, err))
                    return false;
            }
        }
        dfly2_->add_supplement_tokens(out.data(), count);
    }
    if (mtp_active() && !catchup(window.first(count), err, drafted, true))
        return false;
    if (need_full_logits && count > 1 &&
        !cuda_copy_d2d_async(device_logits_, device_logits_ + size_t(count - 1) * cfg_.vocab_size,
                             4ull * cfg_.vocab_size, stream_, err))
        return false;
    if (extensa::core::SpecRejLog::enabled()) {
        const uint32_t draft_len = static_cast<uint32_t>(window.size() - 1);
        if (draft_len >= 1u) {
            const uint32_t matched = count - 1u;
            bool ended_on_eos = false;
            for (int32_t t : out) {
                if (t == extensa::kit::kTekkenStopTokenId) {
                    ended_on_eos = true;
                    break;
                }
            }
            extensa::core::SpecRejLog::record_round(static_cast<int64_t>(history_.size()), window[0], matched,
                                                    draft_len, used_suffix ? 1u : 0u, ended_on_eos);
        }
    }
    history_.insert(history_.end(), window.begin(), window.begin() + count);
    if (dfly2_active_ && dfly2_)
        dfly2_state_pos_ = static_cast<int32_t>(history_.size());
    logits_valid_ = need_full_logits;
    stats_.tokens_processed += count;
    ++stats_.spec_rounds;
    stats_.spec_drafted += window.size() - 1;
    stats_.spec_accepted += count - 1;
    if (three_tier_compact_) {
        if (pending_post_ingest_refill_) {
            post_ingest_decode_tokens_ += count;
            if (post_ingest_decode_tokens_ >= 2u && !finish_3tier_bulk_refill(err))
                return false;
        }
        if (!run_tail_promotions(err))
            return false;
    }
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::verify_dflash2(std::span<const int32_t> window, const SamplingParams& p,
                                    const std::vector<int32_t>& recent,
                                    const extensa::kit::DFlash2DraftOutput& draft_out, uint32_t eff_k,
                                    std::vector<int32_t>& out, std::string& err) {
    if (!ensure_operable_state(err))
        return false;
    const uint32_t V = static_cast<uint32_t>(window.size());
    if (V == 0u || V > 16u) {
        err = "verify_dflash2: invalid window size";
        return false;
    }
    MutationGuard mut_guard(engine_state_);
    const int32_t base_pos = current_pos();
    const bool is_greedy = (p.temperature <= 0.0f);
    const bool has_rep_pen = (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
    const bool use_screen_argmax = is_greedy && can_screen(p);
    const bool use_gpu_topk = !is_greedy && can_gpu_topk_sample(p);
    const uint32_t topk_k =
        use_gpu_topk
            ? std::min<uint32_t>(
                  std::max<uint32_t>(1u, (p.top_k > 0) ? static_cast<uint32_t>(p.top_k) : eff_k),
                  std::min<uint32_t>(kSampleTopK, cfg_.vocab_size))
            : 0u;
    bool need_full_logits = !(use_screen_argmax || use_gpu_topk);

    verifying_ = true;
    bool ok = run(window, need_full_logits, err);
    if (ok && use_screen_argmax)
        ok = greedy(trunk_, V, err);
    else if (ok && use_gpu_topk) {
        const float min_p_delta = (min_p_ > 0.0f && p.temperature > 0.0f)
                                      ? (p.temperature * std::log(min_p_))
                                      : -std::numeric_limits<float>::infinity();
        ok = lmhead_topk_unscreened(trunk_, V, topk_k, routes_, route_w_, err, min_p_delta);
    }
    verifying_ = false;
    if (!ok)
        return false;

    extensa::kit::BlockVerifyResult res{};
    constexpr int32_t kEos = extensa::kit::kTekkenStopTokenId;
    const uint32_t n_draft = V - 1u;
    const int32_t* draft_ids = (V > 1u) ? (window.data() + 1) : nullptr;

    if (use_screen_argmax) {
        // Exact T=0 greedy parity with plain B=1 decode.
        uint32_t matched = 0u;
        int32_t bonus_tok = -1;
        for (uint32_t r = 0u; r < n_draft; ++r) {
            if (draft_ids[r] == ids_[r]) {
                ++matched;
            } else {
                bonus_tok = ids_[r];
                break;
            }
        }
        if (bonus_tok < 0)
            bonus_tok = ids_[n_draft];
        res.matched_drafts = matched;
        res.accepted = matched + 1u;
        res.bonus_tok = bonus_tok;
        for (uint32_t i = 0u; i < matched; ++i) {
            res.emitted_tokens[i] = draft_ids[i];
            if (draft_ids[i] == kEos) {
                res.matched_drafts = i + 1u;
                res.accepted = i + 1u;
                res.bonus_tok = -1;
                res.stopped_on_eos = 1u;
                break;
            }
        }
        if (!res.stopped_on_eos) {
            res.emitted_tokens[matched] = bonus_tok;
            if (bonus_tok == kEos)
                res.stopped_on_eos = 1u;
        }
    } else if (is_greedy) {
        // Full-vocab greedy (e.g. non-bitplane lm_head or repetition_penalty != 1).
        recent_.assign(recent.begin(), recent.end());
        uint32_t matched = 0u;
        int32_t bonus_tok = -1;
        for (uint32_t j = 0u; j < V; ++j) {
            int32_t tok = 0;
            if (!cuda_copy_d2h_async(logits_.data(), device_logits_ + size_t(j) * cfg_.vocab_size,
                                     4ull * cfg_.vocab_size, stream_, err) ||
                !finish_sync(err) || !sample_row(p, recent_, p.seed + history_.size() + j + 1, tok, err))
                return false;
            if (j < n_draft && tok == draft_ids[j]) {
                res.emitted_tokens[matched++] = tok;
                recent_.push_back(tok);
                if (tok == kEos) {
                    res.matched_drafts = matched;
                    res.accepted = matched;
                    res.bonus_tok = -1;
                    res.stopped_on_eos = 1u;
                    break;
                }
            } else {
                bonus_tok = tok;
                res.matched_drafts = matched;
                res.accepted = matched + 1u;
                res.bonus_tok = bonus_tok;
                res.emitted_tokens[matched] = bonus_tok;
                if (bonus_tok == kEos)
                    res.stopped_on_eos = 1u;
                break;
            }
        }
    } else {
        // Stochastic T > 0 lossless verification (Sun et al. Block Verification with min_p + top_p + top_k).
        bool topk_cert_ok = false;
        if (use_gpu_topk) {
            const bool need_tail_cert = (p.top_k == 0 && topk_k < cfg_.vocab_size);
            const bool can_run_gpu_verify =
                draft_out.gpu_stoch_used && d_block_verify_res_ != nullptr && dflash2_ &&
                dflash2_->draft_dists_dev() != nullptr && selected_ != nullptr;
            if (!need_tail_cert && can_run_gpu_verify) {
                // Exact top-K (no tail cert needed): run Sun Block Verification 100% on GPU!
                int32_t* draft_ids_dev = selected_;
                if (n_draft > 0u &&
                    !cuda_copy_h2d_async(draft_ids_dev, draft_ids, sizeof(int32_t) * n_draft, stream_, err))
                    return false;
                if (!extensa::kit::verify_accept_block_min_p_gpu(
                        routes_, route_w_, V, topk_k, (n_draft > 0u) ? draft_ids_dev : nullptr,
                        dflash2_->draft_dists_dev(), /*has_stoch_draft=*/true, /*use_block_verify=*/true,
                        p.temperature, p.top_p, min_p_, p.seed, base_pos, kEos, kEos, d_block_verify_res_, stream_,
                        err) ||
                    !cuda_copy_d2h_async(&res, d_block_verify_res_, sizeof(res), stream_, err) ||
                    !finish_sync(err))
                    return false;
                topk_cert_ok = true;
            } else {
                // Copy compact top-K (<= 8 KiB) to host and verify the exact mathematical min_p tail certificate.
                if (!cuda_copy_d2h_async(topk_ids_.data(), routes_, sizeof(int32_t) * V * topk_k, stream_, err) ||
                    !cuda_copy_d2h_async(topk_vals_.data(), route_w_, sizeof(float) * V * topk_k, stream_, err) ||
                    !finish_sync(err))
                    return false;
                topk_cert_ok = true;
                for (uint32_t r = 0u; r < V && topk_cert_ok; ++r) {
                    const float* rvals = topk_vals_.data() + static_cast<size_t>(r) * topk_k;
                    for (uint32_t c = 0u; c < topk_k; ++c) {
                        if (!std::isfinite(rvals[c])) {
                            topk_cert_ok = false;
                            break;
                        }
                    }
                    if (topk_cert_ok && need_tail_cert) {
                        const float tail_prob = std::exp((rvals[topk_k - 1u] - rvals[0]) / p.temperature);
                        if (!(tail_prob < min_p_))
                            topk_cert_ok = false;
                    }
                }
                if (topk_cert_ok) {
                    if (can_run_gpu_verify) {
                        int32_t* draft_ids_dev = selected_;
                        if (n_draft > 0u &&
                            !cuda_copy_h2d_async(draft_ids_dev, draft_ids, sizeof(int32_t) * n_draft, stream_, err))
                            return false;
                        if (!extensa::kit::verify_accept_block_min_p_gpu(
                                routes_, route_w_, V, topk_k, (n_draft > 0u) ? draft_ids_dev : nullptr,
                                dflash2_->draft_dists_dev(), /*has_stoch_draft=*/true, /*use_block_verify=*/true,
                                p.temperature, p.top_p, min_p_, p.seed, base_pos, kEos, kEos, d_block_verify_res_,
                                stream_, err) ||
                            !cuda_copy_d2h_async(&res, d_block_verify_res_, sizeof(res), stream_, err) ||
                            !finish_sync(err))
                            return false;
                    } else {
                        std::array<extensa::kit::DraftPosDist, 16> copied_dists{};
                        const extensa::kit::DraftPosDist* host_dists_ptr = draft_out.host_dists;
                        if (host_dists_ptr == nullptr && draft_out.gpu_stoch_used && dflash2_ &&
                            dflash2_->draft_dists_dev() && n_draft > 0u) {
                            if (!cuda_copy_d2h_async(copied_dists.data(), dflash2_->draft_dists_dev(),
                                                     sizeof(extensa::kit::DraftPosDist) * n_draft, stream_, err) ||
                                !finish_sync(err))
                                return false;
                            host_dists_ptr = copied_dists.data();
                        }
                        res = extensa::kit::verify_accept_block_min_p_cpu(
                            topk_ids_.data(), topk_vals_.data(), V, topk_k, draft_ids, host_dists_ptr,
                            /*has_stoch_draft=*/host_dists_ptr != nullptr, /*use_block_verify=*/true, p.temperature,
                            p.top_p, min_p_, p.seed, base_pos, kEos, kEos);
                    }
                }
            }
        }

        if (!topk_cert_ok) {
            // Exact full-vocabulary lossless stochastic verification (flat-entropy tail-cert miss,
            // non-Q6 head, top_k > 64, min_p == 0, or repetition_penalty != 1).
            // When `run()` did not compute full logits, evaluate lm_head on demand per row (n=1,
            // 0-ULP exact, never invoking blas_.gemm_q6_batch on full vocab into ws_w_).
            std::array<extensa::kit::DraftPosDist, 16> copied_dists{};
            const extensa::kit::DraftPosDist* host_dists_ptr = draft_out.host_dists;
            if (host_dists_ptr == nullptr && draft_out.gpu_stoch_used && dflash2_ &&
                dflash2_->draft_dists_dev() && n_draft > 0u) {
                if (!cuda_copy_d2h_async(copied_dists.data(), dflash2_->draft_dists_dev(),
                                         sizeof(extensa::kit::DraftPosDist) * n_draft, stream_, err) ||
                    !finish_sync(err))
                    return false;
                host_dists_ptr = copied_dists.data();
            }
            const bool has_stoch_draft = (host_dists_ptr != nullptr);
            recent_.assign(recent.begin(), recent.end());
            auto& sc = round_scratch();
            uint32_t matched = 0u;
            int32_t bonus_tok = -1;
            for (uint32_t r = 0u; r < V; ++r) {
                const float* row_logits_dev = device_logits_ + size_t(r) * cfg_.vocab_size;
                if (!need_full_logits) {
                    if (!linear(head_, trunk_ + size_t(r) * cfg_.dim, device_logits_, 1u, err))
                        return false;
                    row_logits_dev = device_logits_;
                }
                if (!cuda_copy_d2h_async(logits_.data(), row_logits_dev, 4ull * cfg_.vocab_size, stream_, err) ||
                    !finish_sync(err) ||
                    !build_exact_target_dist(logits_, order_, cfg_.vocab_size, p, min_p_, recent_, sc.target_dist,
                                             err))
                    return false;
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                if (r == n_draft) {
                    double draw = static_cast<double>(gpu::philox_u01(p.seed, sample_pos, gpu::kPhiloxBonus));
                    bonus_tok = sc.target_dist.back().first;
                    for (const auto& [tid, prob] : sc.target_dist) {
                        draw -= static_cast<double>(prob);
                        if (draw <= 0.0) {
                            bonus_tok = tid;
                            break;
                        }
                    }
                    break;
                }
                const int32_t d = draft_ids[r];
                double pd = 0.0;
                for (const auto& [tid, prob] : sc.target_dist) {
                    if (tid == d) {
                        pd = static_cast<double>(prob);
                        break;
                    }
                }
                const double qd = lookup_draft_q_prob(host_dists_ptr, draft_ids, has_stoch_draft, r, d);
                const double accept_prob = (qd > 0.0) ? std::min(1.0, pd / qd) : std::min(1.0, pd);
                if (static_cast<double>(gpu::philox_u01(p.seed, sample_pos, gpu::kPhiloxAccept)) < accept_prob) {
                    ++matched;
                    if (has_rep_pen)
                        recent_.push_back(d);
                } else {
                    double rem = 0.0;
                    for (const auto& [tid, prob] : sc.target_dist) {
                        const double qx = lookup_draft_q_prob(host_dists_ptr, draft_ids, has_stoch_draft, r, tid);
                        const double diff = static_cast<double>(prob) - qx;
                        if (diff > 0.0)
                            rem += diff;
                    }
                    bonus_tok = d;
                    if (rem > 0.0) {
                        double draw =
                            static_cast<double>(gpu::philox_u01(p.seed, sample_pos, gpu::kPhiloxCorrect)) * rem;
                        for (const auto& [tid, prob] : sc.target_dist) {
                            const double qx =
                                lookup_draft_q_prob(host_dists_ptr, draft_ids, has_stoch_draft, r, tid);
                            const double diff = static_cast<double>(prob) - qx;
                            if (diff <= 0.0)
                                continue;
                            bonus_tok = tid;
                            draw -= diff;
                            if (draw <= 0.0)
                                break;
                        }
                    }
                    break;
                }
            }
            res.matched_drafts = matched;
            res.accepted = matched + 1u;
            res.bonus_tok = bonus_tok;
            for (uint32_t i = 0u; i < matched; ++i) {
                res.emitted_tokens[i] = draft_ids[i];
                if (draft_ids[i] == kEos) {
                    res.matched_drafts = i + 1u;
                    res.accepted = i + 1u;
                    res.bonus_tok = -1;
                    res.stopped_on_eos = 1u;
                    break;
                }
            }
            if (!res.stopped_on_eos) {
                res.emitted_tokens[matched] = bonus_tok;
                if (bonus_tok == kEos)
                    res.stopped_on_eos = 1u;
            }
        }
    }

    if (res.accepted == 0u || res.accepted > V) {
        err = "verify_dflash2: invalid accepted token count";
        return false;
    }
    const uint32_t count = res.accepted;
    out.assign(res.emitted_tokens, res.emitted_tokens + count);

    if (cfg_.num_gdp_layers) {
        const uint32_t stride = g_.qkv_channels() + g_.z_dim(), ab = 4u * g_.h_v;
        if (!gdp_conv_replay_commit_all_layers(gdp_states_base_, gdp_state_stride_, gdp_rings_base_, gdp_ring_stride_,
                                               gdp_conv_ptrs_, verify_qkv_, verify_ab_, verify_ab_ + g_.h_v,
                                               gdp_alog_ptrs_, gdp_dt_ptrs_, g_, cfg_.num_gdp_layers, window_rows(),
                                               count, stride, ab, ab, 0, stream_, err))
            return false;
    }
    // Commit ONLY the `count` accepted target taps to DFlash2's KV ring (rejected tokens rolled back!).
    if (dflash2_active_ && dflash2_) {
        if (!dflash2_->defer_commit(count, base_pos, stream_, err))
            return false;
        dflash2_->add_supplement_tokens(out.data(), count);
    }
    if (need_full_logits && count > 1u &&
        !cuda_copy_d2d_async(device_logits_, device_logits_ + size_t(count - 1u) * cfg_.vocab_size,
                             4ull * cfg_.vocab_size, stream_, err))
        return false;
    if (extensa::core::SpecRejLog::enabled() && n_draft >= 1u) {
        const uint32_t matched = std::min<uint32_t>(res.matched_drafts, n_draft);
        extensa::core::SpecRejLog::record_round(static_cast<int64_t>(base_pos), window[0], matched, n_draft, 0u,
                                                res.stopped_on_eos != 0u);
    }
    history_.insert(history_.end(), window.begin(), window.begin() + count);
    logits_valid_ = need_full_logits;
    stats_.tokens_processed += count;
    ++stats_.spec_rounds;
    stats_.spec_drafted += n_draft;
    stats_.spec_accepted += std::min<uint32_t>(res.matched_drafts, n_draft);
    if (three_tier_compact_) {
        if (pending_post_ingest_refill_) {
            post_ingest_decode_tokens_ += count;
            if (post_ingest_decode_tokens_ >= 2u && !finish_3tier_bulk_refill(err))
                return false;
        }
        if (!run_tail_promotions(err))
            return false;
    }
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::verify_dfly2(std::span<const int32_t> window, const SamplingParams& p,
                                  const std::vector<int32_t>& recent,
                                  const extensa::kit::DFly2DraftOutput& draft_out, uint32_t eff_k,
                                  std::vector<int32_t>& out, std::string& err) {
    if (!ensure_operable_state(err))
        return false;
    const uint32_t V = static_cast<uint32_t>(window.size());
    if (V == 0u || V > 16u) {
        err = "verify_dfly2: invalid window size";
        return false;
    }
    MutationGuard mut_guard(engine_state_);
    const int32_t base_pos = current_pos();
    const bool is_greedy = (p.temperature <= 0.0f);
    const bool has_rep_pen = (p.repetition_penalty > 0.0f && p.repetition_penalty != 1.0f);
    const bool use_screen_argmax = is_greedy && can_screen(p);
    const bool use_gpu_topk = !is_greedy && can_gpu_topk_sample(p);
    const uint32_t topk_k =
        use_gpu_topk
            ? std::min<uint32_t>(
                  std::max<uint32_t>(1u, (p.top_k > 0) ? static_cast<uint32_t>(p.top_k) : eff_k),
                  std::min<uint32_t>(kSampleTopK, cfg_.vocab_size))
            : 0u;
    bool need_full_logits = !(use_screen_argmax || use_gpu_topk);

    verifying_ = true;
    bool ok = run(window, need_full_logits, err);
    if (ok && use_screen_argmax)
        ok = greedy(trunk_, V, err);
    else if (ok && use_gpu_topk) {
        const float min_p_delta = (min_p_ > 0.0f && p.temperature > 0.0f)
                                      ? (p.temperature * std::log(min_p_))
                                      : -std::numeric_limits<float>::infinity();
        ok = lmhead_topk_unscreened(trunk_, V, topk_k, routes_, route_w_, err, min_p_delta);
    }
    verifying_ = false;
    if (!ok)
        return false;

    extensa::kit::BlockVerifyResult res{};
    constexpr int32_t kEos = extensa::kit::kTekkenStopTokenId;
    const uint32_t n_draft = V - 1u;
    const int32_t* draft_ids = (V > 1u) ? (window.data() + 1) : nullptr;

    if (use_screen_argmax) {
        uint32_t matched = 0u;
        int32_t bonus_tok = -1;
        for (uint32_t r = 0u; r < n_draft; ++r) {
            if (draft_ids[r] == ids_[r]) {
                ++matched;
            } else {
                bonus_tok = ids_[r];
                break;
            }
        }
        if (bonus_tok < 0)
            bonus_tok = ids_[n_draft];
        res.matched_drafts = matched;
        res.accepted = matched + 1u;
        res.bonus_tok = bonus_tok;
        for (uint32_t i = 0u; i < matched; ++i) {
            res.emitted_tokens[i] = draft_ids[i];
            if (draft_ids[i] == kEos) {
                res.matched_drafts = i + 1u;
                res.accepted = i + 1u;
                res.bonus_tok = -1;
                res.stopped_on_eos = 1u;
                break;
            }
        }
        if (!res.stopped_on_eos) {
            res.emitted_tokens[matched] = bonus_tok;
            if (bonus_tok == kEos)
                res.stopped_on_eos = 1u;
        }
    } else if (is_greedy) {
        recent_.assign(recent.begin(), recent.end());
        uint32_t matched = 0u;
        int32_t bonus_tok = -1;
        for (uint32_t j = 0u; j < V; ++j) {
            int32_t tok = 0;
            if (!cuda_copy_d2h_async(logits_.data(), device_logits_ + size_t(j) * cfg_.vocab_size,
                                     4ull * cfg_.vocab_size, stream_, err) ||
                !finish_sync(err) || !sample_row(p, recent_, p.seed + history_.size() + j + 1, tok, err))
                return false;
            if (j < n_draft && tok == draft_ids[j]) {
                res.emitted_tokens[matched++] = tok;
                recent_.push_back(tok);
                if (tok == kEos) {
                    res.matched_drafts = matched;
                    res.accepted = matched;
                    res.bonus_tok = -1;
                    res.stopped_on_eos = 1u;
                    break;
                }
            } else {
                bonus_tok = tok;
                res.matched_drafts = matched;
                res.accepted = matched + 1u;
                res.bonus_tok = bonus_tok;
                res.emitted_tokens[matched] = bonus_tok;
                if (bonus_tok == kEos)
                    res.stopped_on_eos = 1u;
                break;
            }
        }
    } else {
        bool topk_cert_ok = false;
        if (use_gpu_topk) {
            const bool need_tail_cert = (p.top_k == 0 && topk_k < cfg_.vocab_size);
            const bool can_run_gpu_verify =
                draft_out.gpu_stoch_used && d_block_verify_res_ != nullptr && dfly2_ &&
                dfly2_->draft_dists_dev() != nullptr && selected_ != nullptr;
            if (!need_tail_cert && can_run_gpu_verify) {
                int32_t* draft_ids_dev = selected_;
                if (n_draft > 0u &&
                    !cuda_copy_h2d_async(draft_ids_dev, draft_ids, sizeof(int32_t) * n_draft, stream_, err))
                    return false;
                if (!extensa::kit::verify_accept_block_min_p_gpu(
                        routes_, route_w_, V, topk_k, (n_draft > 0u) ? draft_ids_dev : nullptr,
                        dfly2_->draft_dists_dev(), /*has_stoch_draft=*/true, /*use_block_verify=*/true,
                        p.temperature, p.top_p, min_p_, p.seed, base_pos, kEos, kEos, d_block_verify_res_, stream_,
                        err) ||
                    !cuda_copy_d2h_async(&res, d_block_verify_res_, sizeof(res), stream_, err) ||
                    !finish_sync(err))
                    return false;
                topk_cert_ok = true;
            } else {
                if (!cuda_copy_d2h_async(topk_ids_.data(), routes_, sizeof(int32_t) * V * topk_k, stream_, err) ||
                    !cuda_copy_d2h_async(topk_vals_.data(), route_w_, sizeof(float) * V * topk_k, stream_, err) ||
                    !finish_sync(err))
                    return false;
                topk_cert_ok = true;
                for (uint32_t r = 0u; r < V && topk_cert_ok; ++r) {
                    const float* rvals = topk_vals_.data() + static_cast<size_t>(r) * topk_k;
                    for (uint32_t c = 0u; c < topk_k; ++c) {
                        if (!std::isfinite(rvals[c])) {
                            topk_cert_ok = false;
                            break;
                        }
                    }
                    if (topk_cert_ok && need_tail_cert) {
                        const float tail_prob = std::exp((rvals[topk_k - 1u] - rvals[0]) / p.temperature);
                        if (!(tail_prob < min_p_))
                            topk_cert_ok = false;
                    }
                }
                if (topk_cert_ok) {
                    if (can_run_gpu_verify) {
                        int32_t* draft_ids_dev = selected_;
                        if (n_draft > 0u &&
                            !cuda_copy_h2d_async(draft_ids_dev, draft_ids, sizeof(int32_t) * n_draft, stream_, err))
                            return false;
                        if (!extensa::kit::verify_accept_block_min_p_gpu(
                                routes_, route_w_, V, topk_k, (n_draft > 0u) ? draft_ids_dev : nullptr,
                                dfly2_->draft_dists_dev(), /*has_stoch_draft=*/true, /*use_block_verify=*/true,
                                p.temperature, p.top_p, min_p_, p.seed, base_pos, kEos, kEos, d_block_verify_res_,
                                stream_, err) ||
                            !cuda_copy_d2h_async(&res, d_block_verify_res_, sizeof(res), stream_, err) ||
                            !finish_sync(err))
                            return false;
                    } else {
                        std::array<extensa::kit::DraftPosDist, 16> copied_dists{};
                        const extensa::kit::DraftPosDist* host_dists_ptr = draft_out.host_dists;
                        if (host_dists_ptr == nullptr && draft_out.gpu_stoch_used && dfly2_ &&
                            dfly2_->draft_dists_dev() && n_draft > 0u) {
                            if (!cuda_copy_d2h_async(copied_dists.data(), dfly2_->draft_dists_dev(),
                                                     sizeof(extensa::kit::DraftPosDist) * n_draft, stream_, err) ||
                                !finish_sync(err))
                                return false;
                            host_dists_ptr = copied_dists.data();
                        }
                        res = extensa::kit::verify_accept_block_min_p_cpu(
                            topk_ids_.data(), topk_vals_.data(), V, topk_k, draft_ids, host_dists_ptr,
                            /*has_stoch_draft=*/host_dists_ptr != nullptr, /*use_block_verify=*/true, p.temperature,
                            p.top_p, min_p_, p.seed, base_pos, kEos, kEos);
                    }
                }
            }
        }

        if (!topk_cert_ok) {
            std::array<extensa::kit::DraftPosDist, 16> copied_dists{};
            const extensa::kit::DraftPosDist* host_dists_ptr = draft_out.host_dists;
            if (host_dists_ptr == nullptr && draft_out.gpu_stoch_used && dfly2_ &&
                dfly2_->draft_dists_dev() && n_draft > 0u) {
                if (!cuda_copy_d2h_async(copied_dists.data(), dfly2_->draft_dists_dev(),
                                         sizeof(extensa::kit::DraftPosDist) * n_draft, stream_, err) ||
                    !finish_sync(err))
                    return false;
                host_dists_ptr = copied_dists.data();
            }
            const bool has_stoch_draft = (host_dists_ptr != nullptr);
            recent_.assign(recent.begin(), recent.end());
            auto& sc = round_scratch();
            uint32_t matched = 0u;
            int32_t bonus_tok = -1;
            for (uint32_t r = 0u; r < V; ++r) {
                const float* row_logits_dev = device_logits_ + size_t(r) * cfg_.vocab_size;
                if (!need_full_logits) {
                    if (!linear(head_, trunk_ + size_t(r) * cfg_.dim, device_logits_, 1u, err))
                        return false;
                    row_logits_dev = device_logits_;
                }
                if (!cuda_copy_d2h_async(logits_.data(), row_logits_dev, 4ull * cfg_.vocab_size, stream_, err) ||
                    !finish_sync(err) ||
                    !build_exact_target_dist(logits_, order_, cfg_.vocab_size, p, min_p_, recent_, sc.target_dist,
                                             err))
                    return false;
                const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
                if (r == n_draft) {
                    double draw = static_cast<double>(gpu::philox_u01(p.seed, sample_pos, gpu::kPhiloxBonus));
                    bonus_tok = sc.target_dist.back().first;
                    for (const auto& [tid, prob] : sc.target_dist) {
                        draw -= static_cast<double>(prob);
                        if (draw <= 0.0) {
                            bonus_tok = tid;
                            break;
                        }
                    }
                    break;
                }
                const int32_t d = draft_ids[r];
                double pd = 0.0;
                for (const auto& [tid, prob] : sc.target_dist) {
                    if (tid == d) {
                        pd = static_cast<double>(prob);
                        break;
                    }
                }
                const double qd = lookup_draft_q_prob(host_dists_ptr, draft_ids, has_stoch_draft, r, d);
                const double accept_prob = (qd > 0.0) ? std::min(1.0, pd / qd) : std::min(1.0, pd);
                if (static_cast<double>(gpu::philox_u01(p.seed, sample_pos, gpu::kPhiloxAccept)) < accept_prob) {
                    ++matched;
                    if (has_rep_pen)
                        recent_.push_back(d);
                } else {
                    double rem = 0.0;
                    for (const auto& [tid, prob] : sc.target_dist) {
                        const double qx = lookup_draft_q_prob(host_dists_ptr, draft_ids, has_stoch_draft, r, tid);
                        const double diff = static_cast<double>(prob) - qx;
                        if (diff > 0.0)
                            rem += diff;
                    }
                    bonus_tok = d;
                    if (rem > 0.0) {
                        double draw =
                            static_cast<double>(gpu::philox_u01(p.seed, sample_pos, gpu::kPhiloxCorrect)) * rem;
                        for (const auto& [tid, prob] : sc.target_dist) {
                            const double qx =
                                lookup_draft_q_prob(host_dists_ptr, draft_ids, has_stoch_draft, r, tid);
                            const double diff = static_cast<double>(prob) - qx;
                            if (diff <= 0.0)
                                continue;
                            bonus_tok = tid;
                            draw -= diff;
                            if (draw <= 0.0)
                                break;
                        }
                    }
                    break;
                }
            }
            res.matched_drafts = matched;
            res.accepted = matched + 1u;
            res.bonus_tok = bonus_tok;
            for (uint32_t i = 0u; i < matched; ++i) {
                res.emitted_tokens[i] = draft_ids[i];
                if (draft_ids[i] == kEos) {
                    res.matched_drafts = i + 1u;
                    res.accepted = i + 1u;
                    res.bonus_tok = -1;
                    res.stopped_on_eos = 1u;
                    break;
                }
            }
            if (!res.stopped_on_eos) {
                res.emitted_tokens[matched] = bonus_tok;
                if (bonus_tok == kEos)
                    res.stopped_on_eos = 1u;
            }
        }
    }

    if (res.accepted == 0u || res.accepted > V) {
        err = "verify_dfly2: invalid accepted token count";
        return false;
    }
    const uint32_t count = res.accepted;
    out.assign(res.emitted_tokens, res.emitted_tokens + count);

    if (cfg_.num_gdp_layers) {
        const uint32_t stride = g_.qkv_channels() + g_.z_dim(), ab = 4u * g_.h_v;
        if (!gdp_conv_replay_commit_all_layers(gdp_states_base_, gdp_state_stride_, gdp_rings_base_, gdp_ring_stride_,
                                               gdp_conv_ptrs_, verify_qkv_, verify_ab_, verify_ab_ + g_.h_v,
                                               gdp_alog_ptrs_, gdp_dt_ptrs_, g_, cfg_.num_gdp_layers, window_rows(),
                                               count, stride, ab, ab, 0, stream_, err))
            return false;
    }
    // Refresh DFly2 target_hidden (row count - 1) and sparse selected_ snapshot (row count - 1) — 0 KV writes!
    if (dfly2_active_ && dfly2_) {
        if (last_hidden_ &&
            !cuda_copy_d2d_async(last_hidden_, trunk_ + size_t(count - 1u) * cfg_.dim, 4ull * cfg_.dim, stream_, err))
            return false;
        if (static_cast<uint32_t>(base_pos) + count > cfg_.dsa.topk &&
            dfly2_sel_work_ != nullptr && dfly2_sel_snap_ != nullptr) {
            const uint32_t win = window_rows();
            const uint32_t topk = cfg_.dsa.topk;
            for (uint32_t slot = 0u; slot < dfly2_num_sel_slots_; ++slot) {
                if (!cuda_copy_d2d_async(
                        dfly2_sel_snap_ + static_cast<size_t>(slot) * topk,
                        dfly2_sel_work_ + (static_cast<size_t>(slot) * win + (count - 1u)) * topk,
                        static_cast<uint64_t>(topk) * sizeof(int32_t), stream_, err))
                    return false;
            }
        }
        dfly2_->add_supplement_tokens(out.data(), count);
    }
    if (need_full_logits && count > 1u &&
        !cuda_copy_d2d_async(device_logits_, device_logits_ + size_t(count - 1u) * cfg_.vocab_size,
                             4ull * cfg_.vocab_size, stream_, err))
        return false;
    if (extensa::core::SpecRejLog::enabled() && n_draft >= 1u) {
        const uint32_t matched = std::min<uint32_t>(res.matched_drafts, n_draft);
        extensa::core::SpecRejLog::record_round(static_cast<int64_t>(base_pos), window[0], matched, n_draft, 0u,
                                                res.stopped_on_eos != 0u);
    }
    history_.insert(history_.end(), window.begin(), window.begin() + count);
    if (dfly2_active_ && dfly2_)
        dfly2_state_pos_ = static_cast<int32_t>(history_.size());
    logits_valid_ = need_full_logits;
    stats_.tokens_processed += count;
    ++stats_.spec_rounds;
    stats_.spec_drafted += n_draft;
    stats_.spec_accepted += std::min<uint32_t>(res.matched_drafts, n_draft);
    if (three_tier_compact_) {
        if (pending_post_ingest_refill_) {
            post_ingest_decode_tokens_ += count;
            if (post_ingest_decode_tokens_ >= 2u && !finish_3tier_bulk_refill(err))
                return false;
        }
        if (!run_tail_promotions(err))
            return false;
    }
    mut_guard.commit();
    return true;
}

// Pick the draft from the MTP hidden state. The probability is exact without the Q6 head, otherwise it is relative
// to the best kDraftTopK tokens, which overestimates it slightly.
bool Mistral5Engine::draft_token(int32_t& token, float& prob, std::string& err) {
    double mass = 0;
    if (q2_lmhead_active()) {
        std::array<float, kDraftTopK> top;
        if (!q2_lmhead_topk(draft_hidden_, 1, kDraftTopK, routes_, route_w_, err) ||
            !cuda_copy_d2h_async(&token, routes_, 4, stream_, err) ||
            !cuda_copy_d2h_async(top.data(), route_w_, sizeof(top), stream_, err) || !finish_sync(err))
            return false;
        for (float v : top)
            mass += std::exp(double(v) - top[0]);
    } else if (screen_ && head_.q6.blocks) {
        const auto draft_head = MtpDraftVocabPolicy::prefix_view(head_.q6, draft_vocab_rows_);
        std::array<float, kDraftTopK> top;
        if (!gpu::gemv_q6_lmhead_screened_topk_batch(draft_head, draft_hidden_, 1, kDraftTopK, screen_, routes_,
                                                     route_w_, stream_, err) ||
            !cuda_copy_d2h_async(&token, routes_, 4, stream_, err) ||
            !cuda_copy_d2h_async(top.data(), route_w_, sizeof(top), stream_, err) || !finish_sync(err))
            return false;
        for (float v : top)
            mass += std::exp(double(v) - top[0]);
    } else if (draft_topk_) {
        const auto draft_head = MtpDraftVocabPolicy::prefix_view(head_.q6, draft_vocab_rows_);
        std::array<float, kDraftTopK> top;
        if (!gpu::gemv_q6_lmhead_topk_batch(draft_head, draft_hidden_, 1, kDraftTopK, draft_topk_, routes_, route_w_,
                                            stream_, err) ||
            !cuda_copy_d2h_async(&token, routes_, 4, stream_, err) ||
            !cuda_copy_d2h_async(top.data(), route_w_, sizeof(top), stream_, err) || !finish_sync(err))
            return false;
        for (float v : top)
            mass += std::exp(double(v) - top[0]);
    } else {
        if (!linear(head_, draft_hidden_, device_logits_, 1, err) ||
            !cuda_copy_d2h_async(logits_.data(), device_logits_, 4ull * cfg_.vocab_size, stream_, err) ||
            !finish_sync(err))
            return false;
        auto best = std::max_element(logits_.begin(), logits_.end());
        for (float v : logits_)
            mass += std::exp(double(v) - *best);
        token = int32_t(best - logits_.begin());
    }
    prob = float(1 / mass);
    return true;
}

bool Mistral5Engine::speculative_step(int32_t anchor, uint32_t remaining, const SamplingParams& p,
                                      const std::vector<int32_t>& recent, std::vector<int32_t>& out, std::string& err,
                                      server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tc) {
    out.clear();
    if (!ensure_operable_state(err))
        return false;
    if (!remaining)
        return true;
    if (uint32_t(anchor) >= cfg_.vocab_size || history_.size() >= max_ctx()) {
        err = "invalid speculative anchor or context exceeded";
        return false;
    }
    MutationGuard mut_guard(engine_state_);
    const bool step_ok = [&]() -> bool {
    auto& sc = round_scratch();
    const auto start = SteadyClock::now();
    const uint32_t room = std::min(remaining, max_ctx() - uint32_t(history_.size())) - 1;
    const bool draft = has_drafter() && room && !history_.empty() && !grammar && !tc;
    const bool is_stoch = (p.temperature > 0.0f);
    auto& cost_model = is_stoch ? spec_cost_stoch_ : spec_cost_greedy_;
    std::array<int32_t, kMaxWindow> window{anchor};

    // 1. Zero-GPU-cost LookupDrafter + Engine-owned ShadowViewSam + CrossRequestSuffixCache
    //    (works ahead of DFlash2, DFly2, MTP, and plain decode across all 8/12/16/32 GB tiers!).
    auto& sam_ctrl = is_stoch ? sam_skip_stoch_ : sam_skip_greedy_;
    if (sam_ctrl.prompt_len == 0u && !history_.empty())
        sam_ctrl.prompt_len = history_.size();
    const bool sam_skip_on = extensa::kit::SamSkipController::env_enabled();
    const uint32_t sam_min = extensa::kit::SamSkipController::env_min_match();
    const bool sam_min_explicit = extensa::kit::SamSkipController::env_min_match_explicit();

    if (draft && suffix_enabled_ && window_rows() > 1u) {
        const auto slots = std::span(window).subspan(1, std::min(room, window_rows() - 1u));
        if (uint32_t copied = lookup_drafter_.draft(history_, anchor, slots)) {
            const uint32_t match_len = std::max(copied, lookup_drafter_.last_match_score());
            bool take_lookup = true;
            if (dflash2_active_ || (dfly2_active_ && dfly2_)) {
                if (is_stoch) {
                    // Pass true suffix match_len (not level_=0 budget-capped copied <= 4!) to avoid
                    // permanently deadlocking LookupDrafter at T > 0!
                    take_lookup = sam_skip_on && (copied >= 3u) &&
                                  sam_ctrl.should_skip(match_len, sam_min, /*stochastic=*/true, history_.size(),
                                                       sam_min_explicit, /*from_prompt=*/true);
                } else {
                    take_lookup = sam_skip_on &&
                                  (copied >= 3u || (copied >= 2u && match_len >= sam_min)) &&
                                  sam_ctrl.should_skip(match_len, sam_min, /*stochastic=*/false, history_.size(),
                                                       sam_min_explicit, /*from_prompt=*/true);
                }
            }
            if (take_lookup) {
                // Always align V=9 -> V=8 and V=17 -> V=16 so 8 GB never crosses the N=8 FP16-TC tile stair!
                copied = kernels::align_lookup_draft_for_verify_bucket(
                    copied, std::max<uint32_t>(16u, verify_graph_ ? verify_graph_max_batch_ : 16u));
                sc.reset_timers();
                if (!verify(std::span(window).first(copied + 1u), p, recent, out, err, false, /*used_suffix=*/true))
                    return false;
                const uint32_t accepted = static_cast<uint32_t>(out.size() - 1u);
                lookup_drafter_.report(copied, accepted);
                sam_ctrl.observe_skip(copied, accepted);
                if (dflash2_active_ && dflash2_)
                    dflash2_->sam_skip(is_stoch).observe_skip(copied, accepted);
                else if (dfly2_active_ && dfly2_)
                    dfly2_->sam_skip(is_stoch).observe_skip(copied, accepted);
                record_suffix_tokens(anchor, out);
                return true;
            }
        }
        // Engine-owned Shadow-View SAM (JSON-escaped write_file, unified diff +/-, re-indentation,
        // degree 0..3 numeric progressions): works ahead of both DFlash2 and DFly2!
        if (sam_skip_on && !slots.empty() && history_.size() >= 12u) {
            if (const auto* shadow_tok = ensure_shadow_tokenizer()) {
                const uint32_t max_out = std::min<uint32_t>(static_cast<uint32_t>(slots.size()), 15u);
                if (max_out >= 3u) {
                    std::array<int32_t, 16> shadow_cand{};
                    const auto sh_prop = shadow_sam_.propose_tokens(
                        history_.data(), history_.size(), anchor, shadow_cand.data(), max_out,
                        [shadow_tok](int32_t id) { return shadow_tok->decode_token(id); },
                        [shadow_tok](std::string_view sv) { return shadow_tok->encode(sv, /*allow_special=*/false); },
                        extensa::kit::kTekkenStopTokenId, extensa::kit::kTekkenStopTokenId, sam_ctrl.prompt_len);
                    if (sh_prop.kind != extensa::kit::ShadowViewSam::MatchKind::None && sh_prop.count >= 3u) {
                        const uint32_t equiv_match_toks = std::max<uint32_t>(sh_prop.count, sh_prop.match_bytes / 4u);
                        const bool stoch_shadow_ok =
                            !is_stoch ||
                            (sh_prop.match_bytes >= 32u && sh_prop.count >= 4u &&
                             static_cast<float>(sh_prop.count) * 0.70f >
                                 std::max(2.0f, cost_model.expected_accepted_ema()));
                        if (stoch_shadow_ok &&
                            sam_ctrl.should_skip(equiv_match_toks, sam_min, is_stoch, history_.size(),
                                                 sam_min_explicit, sh_prop.from_prompt)) {
                            const uint32_t base_cap = std::min<uint32_t>(window_rows(), 16u);
                            const uint32_t target_cap = sam_ctrl.max_skip_verify_window(
                                equiv_match_toks, sam_min, is_stoch, base_cap, 16u, sh_prop.from_prompt);
                            uint32_t take = std::min<uint32_t>(
                                sh_prop.count,
                                std::min<uint32_t>(static_cast<uint32_t>(slots.size()),
                                                   target_cap > 1u ? (target_cap - 1u) : 0u));
                            take = kernels::align_lookup_draft_for_verify_bucket(take, 16u);
                            if (take >= 3u) {
                                for (uint32_t k = 0u; k < take; ++k)
                                    window[1u + k] = shadow_cand[k];
                                sc.reset_timers();
                                if (!verify(std::span(window).first(take + 1u), p, recent, out, err, false,
                                            /*used_suffix=*/true))
                                    return false;
                                const uint32_t accepted = static_cast<uint32_t>(out.size() - 1u);
                                sam_ctrl.observe_skip(take, accepted);
                                if (dflash2_active_ && dflash2_)
                                    dflash2_->sam_skip(is_stoch).observe_skip(take, accepted);
                                else if (dfly2_active_ && dfly2_)
                                    dfly2_->sam_skip(is_stoch).observe_skip(take, accepted);
                                record_suffix_tokens(anchor, out);
                                return true;
                            }
                        }
                    }
                }
            }
        }
        // Cross-request persistent/repo-seeded suffix cache fallthrough (windows 8 & 4, lossless at T=0 and T>0).
        if (suffix_cache_.is_enabled() && !slots.empty()) {
            const size_t n_hist = history_.size();
            const size_t tail_hist = std::min<size_t>(n_hist, 127u);
            if (tail_hist + 1u >= extensa::kit::CrossRequestSuffixCache::kWindows.back()) {
                std::array<int32_t, 128> suffix_ctx{};
                for (size_t i = 0u; i < tail_hist; ++i)
                    suffix_ctx[i] = history_[n_hist - tail_hist + i];
                suffix_ctx[tail_hist] = anchor;
                const auto prop = suffix_cache_.propose(
                    suffix_ctx.data(), tail_hist + 1u, slots.data(), static_cast<uint32_t>(slots.size()),
                    extensa::kit::kTekkenStopTokenId, extensa::kit::kTekkenStopTokenId);
                bool take_prop = false;
                if ((dflash2_active_ && dflash2_) || (dfly2_active_ && dfly2_)) {
                    take_prop = is_stoch
                                    ? (prop.count >= 3u &&
                                       prop.expected_accepted > std::max(2.0f, cost_model.expected_accepted_ema()))
                                    : (prop.count >= 3u && (prop.match_len >= 8u || prop.expected_accepted >= 1.5f));
                } else {
                    take_prop = mtp_active()
                                    ? (prop.count >= 2u && (prop.match_len >= 8u || prop.expected_accepted >= 1.5f))
                                    : (prop.count >= 1u);
                }
                if (take_prop) {
                    uint32_t take = std::min<uint32_t>(prop.count, static_cast<uint32_t>(slots.size()));
                    take = kernels::align_lookup_draft_for_verify_bucket(take, 16u);
                    sc.reset_timers();
                    if (!verify(std::span(window).first(take + 1u), p, recent, out, err, false, /*used_suffix=*/true))
                        return false;
                    suffix_cache_.observe(out.data(), static_cast<uint32_t>(out.size()));
                    record_suffix_tokens(anchor, out);
                    return true;
                }
            }
        }
    }

    // 2. Model-agnostic kit::DFlash2Drafter + SSD-aware SpecCostModel (min_V=1 candidate included).
    if (draft && dflash2_active_ && dflash2_ && dflash2_->is_loaded() && head_.q6.blocks != nullptr) {
        const auto& df_cfg = dflash2_->config();
        const uint32_t spec_cap = std::max<uint32_t>(2u, spec_window_);
        const uint32_t max_V =
            std::min<uint32_t>({room + 1u, window_rows(), df_cfg.block_size, spec_cap, 16u});
        const bool can_run_df =
            (max_V >= 2u) &&
            (df_cfg.is_causal ||
             (df_cfg.block_size >= 2u && df_cfg.block_size <= 16u && (df_cfg.block_size - 1u) <= window_rows()));
        if (can_run_df) {
            // Pre-draft plain-decode bypass when SSD spikes or collapsing acceptance make W=1 optimal
            // (re-probe periodically every 16 rounds so DFlash2 recovers immediately on regime shifts).
            const bool pre_bypass =
                (cost_model.cost_obs >= 4u) &&
                (cost_model.choose_verify_window(nullptr, max_V, /*min_V=*/1u, is_stoch) <= 1u) &&
                ((decode_round_id_ & 15u) != 0u);
            if (pre_bypass) {
                sc.reset_timers();
                const auto t_p0 = SteadyClock::now();
                int32_t next = 0;
                if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
                    return false;
                const float plain_ms = static_cast<float>(
                    std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
                cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
                out.push_back(next);
                return true;
            }

            extensa::kit::DFlash2DraftRequest req{};
            req.anchor_tok = anchor;
            req.pos = current_pos();
            req.exec_block_size = df_cfg.is_causal ? max_V : df_cfg.block_size;
            if (req.exec_block_size < 2u)
                req.exec_block_size = 2u;
            req.temperature = is_stoch ? p.temperature : 0.0f;
            req.top_p = p.top_p;
            req.min_p = min_p_;
            req.target_top_k = (p.top_k > 0)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(p.top_k), df_cfg.selector_top_k)
                                   : df_cfg.selector_top_k;
            req.seed = p.seed;
            // Fixed entropy-bucketed draft temperature shaping (DEAD_ENDS #13: fixed 0.60 / 0.90).
            req.beta_low_h = 0.60f;
            req.beta_high_h = 0.90f;

            extensa::kit::DFlash2TargetView target{};
            target.lm_head = &head_.q6;
            if (!hot_embed_active_ && !embedding_.empty()) {
                target.host_embed_table = embedding_.data();
                target.embed_vocab_size = cfg_.vocab_size;
            } else {
                target.fetch_embed_row = &Mistral5Engine::dflash2_fetch_embed_cb;
                target.fetch_ctx = this;
            }

            std::array<int32_t, 16> draft_tokens{};
            std::array<float, 16> draft_probs{};
            std::array<float, 16> draft_conf{};
            std::array<extensa::kit::DraftPosDist, 16> host_dists{};
            extensa::kit::DFlash2DraftOutput draft_out{};
            draft_out.draft_tokens = draft_tokens.data();
            draft_out.draft_probs = draft_probs.data();
            draft_out.draft_conf = draft_conf.data();
            draft_out.host_dists = (is_stoch && !dflash2_->using_gpu_selector()) ? host_dists.data() : nullptr;

            const auto t_d0 = SteadyClock::now();
            if (!dflash2_->draft(req, target, device_logits_, stream_, draft_out, err))
                return false;
            const float draft_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_d0).count());

            const uint32_t cand_max_V = std::min<uint32_t>(max_V, req.exec_block_size);
            // Once draft() has executed, draft_ms is a sunk cost (pre_bypass above already accounts
            // for draft_overhead_ms). Force min_V=2 on initial calibration (cost_obs < 2) and periodic
            // re-probe rounds so SpecCostModel always observes live verify timings & acceptance.
            const bool must_probe = (cost_model.cost_obs < 2u) || ((decode_round_id_ & 15u) == 0u);
            auto post_draft_cost = cost_model;
            post_draft_cost.draft_overhead_ms = 0.0f;
            const uint32_t chosen_W = post_draft_cost.choose_verify_window(
                draft_probs.data(), cand_max_V, /*min_V=*/must_probe ? 2u : 1u, is_stoch);
            if (chosen_W <= 1u) {
                sc.reset_timers();
                const auto t_p0 = SteadyClock::now();
                int32_t next = 0;
                if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
                    return false;
                const float plain_ms = static_cast<float>(
                    std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
                cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
                out.push_back(next);
                return true;
            }

            for (uint32_t i = 0u; i + 1u < chosen_W; ++i)
                window[1u + i] = draft_tokens[i];
            const uint32_t eff_k = is_stoch
                                       ? ((p.top_k > 0) ? std::min<uint32_t>(static_cast<uint32_t>(p.top_k), kSampleTopK)
                                                        : kSampleTopK)
                                       : 1u;
            sc.reset_timers();
            const auto t_v0 = SteadyClock::now();
            if (!verify_dflash2(std::span(window).first(chosen_W), p, recent, draft_out, eff_k, out, err))
                return false;
            const float verify_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_v0).count());
            const uint32_t n_draft_verify = chosen_W - 1u;
            const bool stopped_on_draft_eos =
                !out.empty() && out.back() == extensa::kit::kTekkenStopTokenId &&
                out.size() <= n_draft_verify && out.back() == window[out.size()];
            const uint32_t matched_drafts =
                out.empty() ? 0u
                            : std::min<uint32_t>(
                                  stopped_on_draft_eos ? static_cast<uint32_t>(out.size())
                                                       : static_cast<uint32_t>(out.size() - 1u),
                                  n_draft_verify);
            cost_model.observe_round(chosen_W, n_draft_verify, matched_drafts, draft_probs.data(), draft_ms, verify_ms,
                                     static_cast<float>(sc.cpu_miss_ms), /*update_acceptance=*/true,
                                     static_cast<float>(sc.nvme_miss_ms));
            sam_ctrl.tick_dflash_round();
            dflash2_->sam_skip(is_stoch).tick_dflash_round();
            record_suffix_tokens(anchor, out);
            return true;
        }
    }

    // 2B. 0-KV Long-Context kit::DFly2Drafter aliasing target Mistral 5 DSA KV + indexer snapshot.
    if (draft && dfly2_active_ && dfly2_ && dfly2_->is_loaded() && head_.q6.blocks != nullptr &&
        last_hidden_ != nullptr && dfly2_state_pos_ == current_pos()) {
        const auto& df_cfg = dfly2_->config();
        const uint32_t spec_cap = std::max<uint32_t>(2u, spec_window_);
        const uint32_t max_V = std::min<uint32_t>(
            {room + 1u, window_rows(), extensa::kit::DFly2Drafter::kMaxQueryWidth, spec_cap, 16u});
        if (max_V >= 2u) {
            const bool pre_bypass =
                (cost_model.cost_obs >= 4u) &&
                (cost_model.choose_verify_window(nullptr, max_V, /*min_V=*/1u, is_stoch) <= 1u) &&
                ((decode_round_id_ & 15u) != 0u);
            if (pre_bypass) {
                sc.reset_timers();
                const auto t_p0 = SteadyClock::now();
                int32_t next = 0;
                if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
                    return false;
                const float plain_ms = static_cast<float>(
                    std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
                cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
                out.push_back(next);
                return true;
            }

            const uint32_t ctx_len = static_cast<uint32_t>(current_pos());
            // Ensure OOV tokens from bulk prefill / radix restore are registered in DFly2's supplement.
            if (dfly2_supp_synced_len_ < history_.size()) {
                const size_t start_sync = (history_.size() - dfly2_supp_synced_len_ > 32768u)
                                              ? (history_.size() - 32768u)
                                              : dfly2_supp_synced_len_;
                dfly2_->add_supplement_tokens(history_.data() + start_sync,
                                              static_cast<uint32_t>(history_.size() - start_sync));
                dfly2_supp_synced_len_ = history_.size();
            }
            const bool is_sparse = (ctx_len > cfg_.dsa.topk);
            extensa::kit::DFly2TargetKvBinding binding{};
            binding.num_layers = df_cfg.num_hidden_layers;
            binding.ctx_len = ctx_len;
            binding.target_index_topk = cfg_.dsa.topk;
            binding.is_sparse = is_sparse;
            binding.target_hidden_dev = last_hidden_;
            for (uint32_t l = 0u; l < df_cfg.num_hidden_layers; ++l) {
                const uint32_t kv_blk = df_cfg.target_kv_layers[l];
                binding.target_kv[l] = block_kv_view(blocks_[kv_blk], cfg_.blocks[kv_blk].dsa_index);
                const uint32_t sel_slot = dfly2_layer_sel_slot_[l];
                binding.selected_snap[l] =
                    (is_sparse && dfly2_sel_snap_ != nullptr)
                        ? (dfly2_sel_snap_ + static_cast<size_t>(sel_slot) * cfg_.dsa.topk)
                        : nullptr;
            }
            struct Dfly2NvmeStageCtx {
                Mistral5Engine* engine{nullptr};
                const extensa::kit::DFly2ModelConfig* df_cfg{nullptr};
                const extensa::kit::DFly2TargetKvBinding* binding{nullptr};
            } dfly2_stage_ctx{this, &df_cfg, &binding};
            if (kv_pager_active_ && kv_pager_.has_nvme_spilled_pages() && ctx_len > 0u) {
                binding.prepare_layer_kv_ctx = &dfly2_stage_ctx;
                binding.prepare_layer_kv = [](void* raw, uint32_t layer_idx, void* s, std::string& e) -> bool {
                    const auto* scx = static_cast<const Dfly2NvmeStageCtx*>(raw);
                    const uint32_t kv_blk = scx->df_cfg->target_kv_layers[layer_idx];
                    const uint32_t dsa_idx = scx->engine->cfg_.blocks[kv_blk].dsa_index;
                    const int32_t* sel = scx->binding->is_sparse ? scx->binding->selected_snap[layer_idx] : nullptr;
                    const uint32_t cnt = sel ? scx->binding->target_index_topk : 0u;
                    return scx->engine->kv_pager_.stage_nvme_pages(
                        dsa_idx, sel, cnt, scx->binding->ctx_len - 1u, s, e, scx->df_cfg->context_local_window);
                };
            }

            extensa::kit::DFly2DraftRequest req{};
            req.anchor_tok = anchor;
            req.pos = current_pos();
            req.num_draft_tokens = max_V - 1u;
            req.temperature = is_stoch ? p.temperature : 0.0f;
            req.top_p = p.top_p;
            req.min_p = min_p_;
            req.target_top_k = (p.top_k > 0) ? std::min<uint32_t>(static_cast<uint32_t>(p.top_k), kSampleTopK)
                                             : kSampleTopK;
            req.seed = p.seed;
            req.beta_low_h = 0.60f;
            req.beta_high_h = 0.90f;

            extensa::kit::DFlash2TargetView target{};
            target.lm_head = &head_.q6;
            if (!hot_embed_active_ && !embedding_.empty()) {
                target.host_embed_table = embedding_.data();
                target.embed_vocab_size = cfg_.vocab_size;
            } else {
                target.fetch_embed_row = &Mistral5Engine::dflash2_fetch_embed_cb;
                target.fetch_ctx = this;
            }

            std::array<int32_t, 16> draft_tokens{};
            std::array<float, 16> draft_probs{};
            std::array<float, 16> draft_conf{};
            extensa::kit::DFly2DraftOutput draft_out{};
            draft_out.draft_tokens = draft_tokens.data();
            draft_out.draft_probs = draft_probs.data();
            draft_out.draft_conf = draft_conf.data();

            const auto t_d0 = SteadyClock::now();
            if (!dfly2_->draft(req, binding, target, device_logits_, stream_, draft_out, err))
                return false;
            const float draft_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_d0).count());

            const float* score_probs = df_cfg.enable_confidence_head ? draft_conf.data() : draft_probs.data();
            const bool must_probe = (cost_model.cost_obs < 2u) || ((decode_round_id_ & 15u) == 0u);
            auto post_draft_cost = cost_model;
            post_draft_cost.draft_overhead_ms = 0.0f;
            const uint32_t chosen_W = post_draft_cost.choose_verify_window(
                score_probs, max_V, /*min_V=*/must_probe ? 2u : 1u, is_stoch);
            if (chosen_W <= 1u) {
                sc.reset_timers();
                const auto t_p0 = SteadyClock::now();
                int32_t next = 0;
                if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
                    return false;
                const float plain_ms = static_cast<float>(
                    std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
                cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
                out.push_back(next);
                return true;
            }

            for (uint32_t i = 0u; i + 1u < chosen_W; ++i)
                window[1u + i] = draft_tokens[i];
            const uint32_t eff_k = is_stoch
                                       ? ((p.top_k > 0) ? std::min<uint32_t>(static_cast<uint32_t>(p.top_k), kSampleTopK)
                                                        : kSampleTopK)
                                       : 1u;
            sc.reset_timers();
            const auto t_v0 = SteadyClock::now();
            if (!verify_dfly2(std::span(window).first(chosen_W), p, recent, draft_out, eff_k, out, err))
                return false;
            const float verify_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_v0).count());
            const uint32_t n_draft_verify = chosen_W - 1u;
            const bool stopped_on_draft_eos =
                !out.empty() && out.back() == extensa::kit::kTekkenStopTokenId &&
                out.size() <= n_draft_verify && out.back() == window[out.size()];
            const uint32_t matched_drafts =
                out.empty() ? 0u
                            : std::min<uint32_t>(
                                  stopped_on_draft_eos ? static_cast<uint32_t>(out.size())
                                                       : static_cast<uint32_t>(out.size() - 1u),
                                  n_draft_verify);
            cost_model.observe_round(chosen_W, n_draft_verify, matched_drafts, score_probs, draft_ms, verify_ms,
                                     static_cast<float>(sc.cpu_miss_ms), /*update_acceptance=*/true,
                                     static_cast<float>(sc.nvme_miss_ms));
            sam_ctrl.tick_dflash_round();
            dfly2_->sam_skip(is_stoch).tick_dflash_round();
            record_suffix_tokens(anchor, out);
            return true;
        }
    }

    // 3. Native Hot-K Q2/Q3 (or full MXFP4) MTP drafter + plain decode fallback.
    if (!draft || !mtp_active() || (automatic_ && adaptive_.consume_cooldown_step())) {
        sc.reset_timers();
        const auto t_p0 = SteadyClock::now();
        int32_t next = 0;
        if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
            return false;
        if (three_tier_compact_) {
            const float plain_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
            cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
        }
        out.push_back(next);
        return true;
    }

    if (three_tier_compact_ && automatic_ && cost_model.cost_obs >= 4u) {
        const uint32_t max_mtp_V = std::min<uint32_t>(room + 1u, drafter_.max_depth() + 1u);
        if (cost_model.choose_verify_window(nullptr, max_mtp_V, /*min_V=*/1u, is_stoch) <= 1u &&
            ((decode_round_id_ & 15u) != 0u)) {
            sc.reset_timers();
            const auto t_p0 = SteadyClock::now();
            int32_t next = 0;
            if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
                return false;
            const float plain_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
            cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
            out.push_back(next);
            return true;
        }
    }

    const uint32_t k = std::min(room, drafter_.max_depth());
    uint32_t n = 0;
    float cum_prob = 1.0f;
    std::array<float, 4> mtp_probs{};
    const auto t_d0 = SteadyClock::now();
    while (n < k) {
        if (!mtp_step(window[n], static_cast<uint32_t>(history_.size() - 1 + n), n ? draft_hidden_ : last_hidden_,
                      MtpStepMode::FullDraft, err))
            return false;
        float prob = 0;
        if (!draft_token(window[n + 1], prob, err))
            return false;
        cum_prob *= prob;
        if (automatic_) {
            if (!adaptive_.should_keep_draft(n, prob, cum_prob))
                break;
            if (n < mtp_probs.size())
                mtp_probs[n] = prob;
            ++n;
            if (n < k && !adaptive_.should_chain_next(n, cum_prob))
                break;
        } else {
            if (!drafter_.should_continue(prob))
                break;
            if (n < mtp_probs.size())
                mtp_probs[n] = prob;
            ++n;
        }
    }
    const float draft_ms =
        static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_d0).count());
    if (!n) {
        // Nothing worth verifying. mtp_step(FullDraft) already wrote the MTP KV/indexer row
        // for anchor at history_.size() - 1, so skip the duplicate KeysOnly step in catchup().
        out.resize(1);
        mtp_anchor_cached_ = true;
        RouteGuard clear_cached{[this] { mtp_anchor_cached_ = false; }};
        sc.reset_timers();
        const auto t_p0 = SteadyClock::now();
        if (!forward_token_and_sample(anchor, p, recent, out[0], err))
            return false;
        clear_cached.armed = false;
        if (three_tier_compact_) {
            const float plain_ms =
                static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_p0).count());
            cost_model.observe_plain_step(plain_ms, static_cast<float>(sc.nvme_miss_ms));
        }
    } else {
        sc.reset_timers();
        const auto t_v0 = SteadyClock::now();
        if (!verify(std::span(window).first(n + 1), p, recent, out, err, true, /*used_suffix=*/false))
            return false;
        const float verify_ms =
            static_cast<float>(std::chrono::duration<double, std::milli>(SteadyClock::now() - t_v0).count());
        record_suffix_tokens(anchor, out);
        if (three_tier_compact_) {
            cost_model.observe_round(n + 1u, n, static_cast<uint32_t>(out.size() - 1u), mtp_probs.data(), draft_ms,
                                     verify_ms, static_cast<float>(sc.cpu_miss_ms), /*update_acceptance=*/true,
                                     static_cast<float>(sc.nvme_miss_ms));
        }
        if (automatic_) {
            const double elapsed = std::chrono::duration<double, std::milli>(SteadyClock::now() - start).count();
            adaptive_.report_round(n, static_cast<uint32_t>(out.size() - 1), elapsed);
        }
    }
    return true;
    }();
    if (step_ok)
        mut_guard.commit();
    return step_ok;
}
} // namespace extensa::models::mistral5
