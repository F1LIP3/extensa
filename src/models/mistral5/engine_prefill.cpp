#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include <algorithm>
#include <numeric>

namespace extensa::models::mistral5 {
namespace gpu = extensa::ops;

bool Mistral5Engine::grouped_experts(uint32_t base, uint32_t n, std::string& err) {
    auto& m = cfg_.moe;
    uint32_t pairs = n * m.top_k;
    // The device plan compacts in ascending expert order. Give each cold
    // expert a reusable staging address, then consume that plan in waves.
    auto first = ids_.begin();
    std::sort(first, first + pairs);
    uint32_t used = std::unique(first, first + pairs) - first;
    uint32_t cold = 0;
    // Admission needs room for every expert this layer uses at once, so that no victim is among them.
    const bool admit = lru_ && active_expert_slots() >= used;
    swaps_.clear();
    slots_dirty_ = true;
    if (lru_)
        for (uint32_t j = 0; j < used; j++)
            if (slots_[base + ids_[j]])
                lru_touch(base + ids_[j]);
    for (uint32_t j = 0; j < used; j++) {
        auto id = ids_[j];
        auto slot = slots_[base + id];
        missing_[j] = !slot;
        if (!slot && admit) {
            plan_swap(base + id);
            slot = slots_[base + id];
        } else if (!slot) {
            slot = lru_ ? spare_vram_[cold++ % m.top_k] : stage_ + (cold++ % m.top_k) * layout_.slot_bytes;
        }
        table_[id] = slot;
    }
    if (cold && lru_ && !cuda_stream_wait_event(stream_, evicted_, err))
        return false;
    uint32_t swapped = 0;
    if (!cuda_copy_h2d_async(slot_table_, table_.data(), table_.size() * sizeof(uint8_t*), stream_, err) ||
        !ops::moe_build_routing_plan_m5(routes_, route_w_, slot_table_, n, m.top_k, m.num_experts, routing_, unique_,
                                        off_, count_, pair_tok_, pair_w_, num_unique_, stream_, err))
        return false;
    for (uint32_t begin = 0; begin < used;) {
        uint32_t end = begin, miss = 0;
        while (end < used) {
            auto id = base + ids_[end];
            if (missing_[end]) {
                if (miss == m.top_k)
                    break;
                cold_[miss++] = id;
            }
            end++;
        }
        // A direct read must not overwrite pinned data still being copied.
        if (miss && io_base_ && begin && !cuda_stream_sync(stream_, err))
            return false;
        if (miss && !(admit ? run_swaps(swapped, swapped + miss, stream_, err) : stage_slots(miss, stream_, err)))
            return false;
        swapped += miss;
        if (!gpu::mxfp4_experts_batch_grouped(unique_ + begin, off_ + begin, count_ + begin, end - begin, pair_tok_,
                                              pair_w_, latent_, experts_, gpu_, n, pairs, layout_,
                                              cfg_.squared_relu_tanh_clamp_scale, stream_, err,
                                              gpu::MxFp4Path::PortableW4A16, begin == 0, nullptr, false, det_acc_))
            return false;
        begin = end;
    }
    if (det_acc_ && !gpu::mxfp4_det_acc_finalize_f32(det_acc_, gpu_, uint64_t(n) * m.expert_latent_dim, stream_, err))
        return false;
    return true;
}

// Workspace of a bulk pass over n tokens. Leaves the live pointers alone.
uint64_t Mistral5Engine::bulk_bytes(uint32_t n) {
    bulk_n_ = n;
    // Sizing run: workspace() overwrites its pointers, so point them back at the regular allocation.
    const uint64_t bytes = workspace(nullptr);
    bulk_n_ = 0;
    workspace(ws_base_);
    return bytes;
}

uint32_t Mistral5Engine::bulk_slots(uint32_t n) {
    return uint32_t((bulk_bytes(n) + layout_.slot_bytes - 1) / layout_.slot_bytes);
}

// Move the experts out of the first `count` cache slots. The LRU order is untouched, so reclaim_slots() restores
// the exact previous state.
bool Mistral5Engine::lend_slots(uint32_t count, std::string& err) {
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const uint32_t first = lender_.has_host_parking() ? (spare_host_base_ + uint32_t(spare_vram_.size())) : 0u;
    return lender_.lend_prefix(cache_.base(), count, layout_.slot_bytes, stride, first, host_.host_base(),
                               slots_, cold_index_, copy_stream_, evict_stream_, err);
}

bool Mistral5Engine::reclaim_slots(std::string& err) {
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    return lender_.reclaim_prefix(layout_.slot_bytes, stride, host_.host_base(), slots_, cold_index_, copy_stream_, err);
}

// Run one layer's experts for a whole pass on the auxiliary stream. Resident experts start at once while the cold
// ones stream through two staging buffers. The plan is built on the host, which has to see the routes anyway.
bool Mistral5Engine::bulk_experts(uint32_t base, uint32_t n, std::string& err, bool routes_copied) {
    const auto& m = cfg_.moe;
    const uint32_t pairs = n * m.top_k, limit = std::min(bulk_n_ * m.top_k, kBulkPairs);
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const uint64_t entries = m.num_experts;
    auto* ids = reinterpret_cast<int32_t*>(bulk_host_.host_base());
    auto* weights = reinterpret_cast<float*>(ids + uint64_t(bulk_max_) * m.top_k);
    auto* tok = reinterpret_cast<uint32_t*>(weights + uint64_t(bulk_max_) * m.top_k);
    auto* pair_w = reinterpret_cast<float*>(tok + uint64_t(bulk_max_) * m.top_k);
    auto* slot = reinterpret_cast<const uint8_t**>(pair_w + uint64_t(bulk_max_) * m.top_k);
    auto* off = reinterpret_cast<uint32_t*>(slot + entries);
    auto* count = off + entries;
    if (routes_copied) {
        // Routes were queued on copy_stream_ before b.down; wait only for copy_stream_ so PCIe DMA overlaps b.down.
        if (!cuda_stream_sync(copy_stream_, err))
            return false;
    } else if (!cuda_copy_d2h_async(ids, routes_, 4ull * pairs, stream_, err) ||
               !cuda_copy_d2h_async(weights, route_w_, 4ull * pairs, stream_, err) || !cuda_stream_sync(stream_, err))
        return false;

    std::vector<uint32_t> uses(m.num_experts), next(m.num_experts);
    for (uint32_t j = 0; j < pairs; ++j) {
        if (uint32_t(ids[j]) >= m.num_experts) {
            err = "invalid router index";
            return false;
        }
        ++uses[ids[j]];
    }
    struct Wave {
        uint32_t entry, entries, pair, pairs, cold, colds;
    };
    std::vector<Wave> waves;
    std::vector<uint32_t> cold;
    uint32_t entry = 0, pair = 0;
    for (bool resident : {true, false}) {
        bool open = false;
        for (uint32_t id = 0; id < m.num_experts; ++id) {
            if (!uses[id] || bool(slots_[base + id]) != resident)
                continue;
            if (!open || waves.back().pairs + uses[id] > limit || waves.back().colds == kBulkStage)
                waves.push_back({entry, 0, pair, 0, uint32_t(cold.size()), 0});
            open = true;
            auto& w = waves.back();
            const uint8_t* src = slots_[base + id];
            if (!resident) {
                src = bulk_stage_ + (((bulk_wave_ + waves.size()) & 1) * kBulkStage + w.colds++) * layout_.slot_bytes;
                cold.push_back(base + id);
            }
            next[id] = pair;
            slot[entry] = src;
            off[entry] = w.pairs;
            count[entry] = uses[id];
            ++entry;
            ++w.entries;
            w.pairs += uses[id];
            pair += uses[id];
            (resident ? stats_.expert_cache_hits : stats_.expert_cache_misses) += uses[id];
        }
    }
    for (uint32_t j = 0; j < pairs; ++j) {
        const uint32_t dst = next[ids[j]]++;
        tok[dst] = j / m.top_k;
        pair_w[dst] = weights[j];
    }
    auto s = moe_aux_stream_;
    if (!cuda_copy_h2d_async(pair_tok_, tok, 4ull * pairs, s, err) ||
        !cuda_copy_h2d_async(pair_w_, pair_w, 4ull * pairs, s, err) ||
        !cuda_copy_h2d_async(unique_, slot, 8ull * entry, s, err) ||
        !cuda_copy_h2d_async(off_, off, 4ull * entry, s, err) ||
        !cuda_copy_h2d_async(count_, count, 4ull * entry, s, err))
        return false;
    if (routes_copied && !cuda_stream_wait_event(s, down_done_, err))
        return false;
    for (size_t j = 0; j < waves.size(); ++j) {
        const auto& w = waves[j];
        const uint32_t buf = (bulk_wave_ + j + 1) & 1;
        if (w.colds) {
            if (!cuda_stream_wait_event(copy_stream_, bulk_done_[buf], err))
                return false;
            for (uint32_t c = 0; c < w.colds; ++c) {
                const uint32_t id = cold[w.cold + c];
                if (!cuda_copy_h2d_async(bulk_stage_ + (buf * kBulkStage + c) * layout_.slot_bytes,
                                         host_.host_base() + (cold_index_.empty() ? id : cold_index_[id]) * stride,
                                         layout_.slot_bytes, copy_stream_, err))
                    return false;
            }
            if (!cuda_event_record(bulk_ready_[buf], copy_stream_, err) ||
                !cuda_stream_wait_event(s, bulk_ready_[buf], err))
                return false;
        }
        if (!gpu::mxfp4_experts_batch_grouped(unique_ + w.entry, off_ + w.entry, count_ + w.entry, w.entries,
                                              pair_tok_ + w.pair, pair_w_ + w.pair, latent_, experts_, gpu_, n,
                                              w.pairs, layout_, cfg_.squared_relu_tanh_clamp_scale, s, err,
                                              bulk_path_, j == 0, nullptr, j > 0, det_acc_) ||
            (w.colds && !cuda_event_record(bulk_done_[buf], s, err)))
            return false;
    }
    if (det_acc_ && !gpu::mxfp4_det_acc_finalize_f32(det_acc_, gpu_, uint64_t(n) * m.expert_latent_dim, s, err))
        return false;
    bulk_wave_ += waves.size();
    return cuda_event_record(done_, s, err);
}

// Dequantize one dense weight matrix ONCE per layer into ws_w_ (either FP8-E4M3 for cublasLt FP8-TC or BF16).
bool Mistral5Engine::prepare_bulk_matrix(const Matrix& w, bool is_qat, uint64_t& cur, uint64_t cap,
                                         PreparedMatrix& out, std::string& err) {
    out = {};
    out.rows = w.rows;
    out.cols = w.cols;
    if (blas_.is_sm61()) {
        out.fallback = &w;
        return true;
    }
    auto* base = reinterpret_cast<uint8_t*>(ws_w_);
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const bool use_fp8 =
        allow_bulk_fp8(is_qat) && blas_.fp8_tc_supported() && ((w.rows & 15u) == 0u) && ((w.cols & 15u) == 0u);
    if (use_fp8) {
        const uint64_t w_bytes = align256(uint64_t(w.rows) * w.cols);
        const uint64_t sc_bytes = w.q6.blocks ? 0ull : align256(uint64_t(w.rows) * sizeof(float));
        if (cur + w_bytes + sc_bytes <= cap) {
            uint8_t* dst_fp8 = base + cur;
            cur += w_bytes;
            if (w.q6.blocks) {
                if (!blas_.dequant_q6_to_fp8(w.q6, dst_fp8, stream_, err))
                    return false;
                out.fp8 = true;
                out.fp8_w = dst_fp8;
                out.fp8_w_scales = w.q6.row_scales;
                out.fp8_alpha = gpu::BlasContext::kQ6Fp8Alpha;
                return true;
            }
            auto* dst_sc = reinterpret_cast<float*>(base + cur);
            cur += sc_bytes;
            if (w.mx.data) {
                if (!blas_.dequant_mxfp8_to_fp8(w.mx, dst_fp8, dst_sc, stream_, err))
                    return false;
            } else if (!blas_.quantize_bf16_to_fp8_rowwise(w.bf, dst_fp8, dst_sc, w.rows, w.cols, stream_, err)) {
                return false;
            }
            out.fp8 = true;
            out.fp8_w = dst_fp8;
            out.fp8_w_scales = dst_sc;
            out.fp8_alpha = 1.0f;
            return true;
        }
    }
    if (w.bf) {
        out.bf = w.bf;
        return true;
    }
    const uint64_t bf_bytes = align256(2ull * w.rows * w.cols);
    if (cur + bf_bytes <= cap) {
        auto* dst_bf = reinterpret_cast<uint16_t*>(base + cur);
        cur += bf_bytes;
        if (w.mx.data) {
            if (!blas_.dequant_mxfp8_to_bf16(w.mx, dst_bf, stream_, err))
                return false;
        } else if (!blas_.dequant_q6_to_bf16(w.q6, dst_bf, stream_, err)) {
            return false;
        }
        out.bf = dst_bf;
        return true;
    }
    out.fallback = &w;
    return true;
}

bool Mistral5Engine::run_prepared(const PreparedMatrix& pm, const float* x_f32, float* y_f32, uint32_t count,
                                  std::string& err, const uint8_t* x_fp8, const float* x_sc,
                                  const uint16_t* x_bf16) {
    if (pm.fallback)
        return linear(*pm.fallback, x_f32, y_f32, count, err);
    if (pm.fp8) {
        if (!x_fp8) {
            auto* dst_fp8 = reinterpret_cast<uint8_t*>(ws_x_);
            if (!blas_.quantize_f32_to_fp8_rowwise(x_f32, dst_fp8, ws_x_sc_, count, pm.cols, stream_, err))
                return false;
            x_fp8 = dst_fp8;
            x_sc = ws_x_sc_;
        }
        return blas_.gemm_fp8_raw(pm.fp8_w, pm.fp8_w_scales, x_fp8, x_sc, y_f32, count, pm.rows, pm.cols,
                                  pm.fp8_alpha, stream_, err);
    }
    if (!x_bf16) {
        if (!blas_.convert_f32_to_bf16(x_f32, ws_x_, count * pm.cols, stream_, err))
            return false;
        x_bf16 = ws_x_;
    }
    return blas_.gemm_bf16_raw(pm.bf, x_bf16, y_f32, count, pm.rows, pm.cols, stream_, err);
}

// One GDP layer over n rows. Hoists qkv_gate and wo dequantization once per layer.
bool Mistral5Engine::bulk_gdp(const Block& b, uint32_t n, std::string& err) {
    using namespace kernels;
    const uint64_t d = cfg_.dim;
    const uint32_t stride = b.qkv_gate.rows, ab = b.decay_beta.rows, channels = g_.qkv_channels(), z = g_.z_dim();
    auto s = stream_;
    uint64_t cur = 0;
    const uint64_t cap = 2ull * ws_elements_;
    PreparedMatrix pm_qkv, pm_wo;
    // GDP qkv_gate and wo are BF16-native in the checkpoint (is_qat = false).
    if (!prepare_bulk_matrix(b.qkv_gate, false, cur, cap, pm_qkv, err) ||
        !prepare_bulk_matrix(b.wo, false, cur, cap, pm_wo, err))
        return false;
    auto prepare = [&](uint32_t t, uint32_t count, uint32_t set) {
        auto& r = gdp_rows_[set];
        if (!wide_res_read_rmsnorm(h_ + 3 * d * t, b.mix.read, b.mix.norm, nullptr, x_, d, count, cfg_.norm_eps, s,
                                   err))
            return false;
        if (pm_qkv.fp8 && 3ull * count * d <= 2ull * ws_x_elements_) {
            auto* x_fp8 = reinterpret_cast<uint8_t*>(ws_x_);
            const uint64_t fp8_off = (uint64_t(count) * d + 255ull) & ~255ull;
            auto* x_bf16 = reinterpret_cast<uint16_t*>(x_fp8 + fp8_off);
            if (!blas_.quantize_f32_to_fp8_and_bf16(x_, x_fp8, ws_x_sc_, x_bf16, count, d, s, err) ||
                !run_prepared(pm_qkv, x_, r.qkv, count, err, x_fp8, ws_x_sc_) ||
                !blas_.gemm_bf16_raw(b.decay_beta.bf, x_bf16, ab_, count, ab, d, s, err))
                return false;
        } else if (!pm_qkv.fp8 && !pm_qkv.fallback) {
            if (!blas_.convert_f32_to_bf16(x_, ws_x_, count * d, s, err) ||
                !run_prepared(pm_qkv, x_, r.qkv, count, err, nullptr, nullptr, ws_x_) ||
                !blas_.gemm_bf16_raw(b.decay_beta.bf, ws_x_, ab_, count, ab, d, s, err))
                return false;
        } else if (!run_prepared(pm_qkv, x_, r.qkv, count, err) || !linear(b.decay_beta, x_, ab_, count, err)) {
            return false;
        }
        return gdp_conv_silu_prefill(b.ring, r.qkv, b.conv, r.conv, g_, count, stride, channels, true, s, err) &&
               gdp_wy_prefill_prep(r.conv, ab_, ab_ + g_.h_v, b.alog, b.dt, r.wy, g_, count, channels, ab, ab, s,
                                   err) &&
               cuda_event_record(scan_ready_[set], s, err) &&
               cuda_stream_wait_event(scan_stream_, scan_ready_[set], err) &&
               gdp_wy_prefill_scan(b.state, r.conv, r.wy, r.out, g_, count, channels, z, true, scan_stream_, err) &&
               cuda_event_record(scan_done_[set], scan_stream_, err);
    };
    auto finish = [&](uint32_t t, uint32_t count, uint32_t set) {
        auto& r = gdp_rows_[set];
        return cuda_stream_wait_event(s, scan_done_[set], err) &&
               gdp_mamba2_gated_rmsnorm(r.out, r.qkv + channels, b.onorm, r.out, g_, count, z, stride, z, s, err) &&
               run_prepared(pm_wo, r.out, delta_, count, err) &&
               wide_res_write(h_ + 3 * d * t, delta_, nullptr, false, b.mix.write, b.mix.retention, d, count,
                              cfg_.wide_residual.retention_max_forget, s, err);
    };
    for (uint32_t t = 0; t < n; t += kBulkRows) {
        const uint32_t set = (t / kBulkRows) & 1;
        if (!prepare(t, std::min(kBulkRows, n - t), set) || (t && !finish(t - kBulkRows, kBulkRows, set ^ 1)))
            return false;
    }
    const uint32_t last = (n - 1) / kBulkRows * kBulkRows;
    return finish(last, n - last, (last / kBulkRows) & 1);
}

// One DSA layer over n rows. Hoists all 6 projection weights once per layer and shares x_ quantization.
bool Mistral5Engine::bulk_dsa(const Block& b, uint32_t n, std::string& err) {
    using namespace kernels;
    const auto& dsa = cfg_.dsa;
    const uint64_t d = cfg_.dim;
    const uint32_t topk = dsa.topk, heads = dsa.indexer_heads, srows = score_rows();
    auto s = stream_;
    uint64_t cur = 0;
    const uint64_t cap = 2ull * ws_elements_;
    PreparedMatrix pm_wq, pm_wk, pm_wv, pm_wo, pm_iq, pm_ik;
    // wq/wk/wv/wo/iq are QAT-MXFP8 in the checkpoint; ik (indexer.wk) is BF16-native.
    if (!prepare_bulk_matrix(b.wq, true, cur, cap, pm_wq, err) ||
        !prepare_bulk_matrix(b.wk, true, cur, cap, pm_wk, err) ||
        !prepare_bulk_matrix(b.wv, true, cur, cap, pm_wv, err) ||
        !prepare_bulk_matrix(b.wo, true, cur, cap, pm_wo, err) ||
        !prepare_bulk_matrix(b.iq, true, cur, cap, pm_iq, err) ||
        !prepare_bulk_matrix(b.ik, false, cur, cap, pm_ik, err))
        return false;
    for (uint32_t t = 0; t < n; t += kBulkRows) {
        const uint32_t count = std::min(kBulkRows, n - t);
        const uint32_t pos = current_pos() + t;
        uint16_t* h = h_ + 3 * d * t;
        if (!wide_res_read_rmsnorm(h, b.mix.read, b.mix.norm, nullptr, x_, d, count, cfg_.norm_eps, s, err))
            return false;
        const uint8_t* x_fp8 = nullptr;
        const float* x_sc = nullptr;
        const uint16_t* x_bf16 = nullptr;
        const bool need_fp8 = pm_wq.fp8 || pm_wk.fp8 || pm_wv.fp8 || pm_ik.fp8;
        const bool need_bf16 = (!pm_wq.fp8 && !pm_wq.fallback) || (!pm_wk.fp8 && !pm_wk.fallback) ||
                               (!pm_wv.fp8 && !pm_wv.fallback) || (!pm_ik.fp8 && !pm_ik.fallback);
        if (need_fp8 && need_bf16 && 3ull * count * d <= 2ull * ws_x_elements_) {
            auto* fp8_buf = reinterpret_cast<uint8_t*>(ws_x_);
            const uint64_t fp8_off = (uint64_t(count) * d + 255ull) & ~255ull;
            auto* bf16_buf = reinterpret_cast<uint16_t*>(fp8_buf + fp8_off);
            if (!blas_.quantize_f32_to_fp8_and_bf16(x_, fp8_buf, ws_x_sc_, bf16_buf, count, d, s, err))
                return false;
            x_fp8 = fp8_buf;
            x_sc = ws_x_sc_;
            x_bf16 = bf16_buf;
        } else if (need_fp8 && !need_bf16) {
            auto* fp8_buf = reinterpret_cast<uint8_t*>(ws_x_);
            if (!blas_.quantize_f32_to_fp8_rowwise(x_, fp8_buf, ws_x_sc_, count, d, s, err))
                return false;
            x_fp8 = fp8_buf;
            x_sc = ws_x_sc_;
        } else if (!need_fp8 && need_bf16) {
            if (!blas_.convert_f32_to_bf16(x_, ws_x_, count * d, s, err))
                return false;
            x_bf16 = ws_x_;
        }
        if (!run_prepared(pm_wk, x_, k_, count, err, x_fp8, x_sc, x_bf16) ||
            !run_prepared(pm_wv, x_, v_, count, err, x_fp8, x_sc, x_bf16) ||
            !dsa_kv_append(k_, v_, false, b.kv, pos, count, s, err) ||
            !run_prepared(pm_ik, x_, ik_, count, err, x_fp8, x_sc, x_bf16) ||
            !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, b.index, pos, count, dsa.indexer_eps, s, err) ||
            !run_prepared(pm_wq, x_, q_, count, err, x_fp8, x_sc, x_bf16))
            return false;
        const int32_t* selection = nullptr;
        if (pos + count > topk) {
            if (!dsa_layernorm(x_, false, b.qgamma, b.qbias, nullptr, norm_, d, count, dsa.indexer_eps, s, err) ||
                !run_prepared(pm_iq, norm_, iq_, count, err) ||
                !dsa_indexer_weights_proj_f32(x_, false, b.idx_weights, raw_, d, heads, count, s, err) ||
                !dsa_indexer_prep_q(iq_, false, raw_, fp8_, scaled_, heads, count, s, err))
                return false;
            for (uint32_t r0 = 0; r0 < count; r0 += srows) {
                const uint32_t rows = std::min(srows, count - r0);
                if (!dsa_indexer_score_fp8(fp8_ + size_t(r0) * heads * 128, scaled_ + size_t(r0) * heads, b.index,
                                           scores_, max_ctx(), pos + r0, rows, heads, topk, s, err) ||
                    !dsa_indexer_topk_select(scores_, max_ctx(), selected_ + size_t(r0) * topk, pos + r0, rows, topk,
                                             s, err))
                    return false;
            }
            selection = selected_;
        }
        if (!dsa_mqa_prefill(q_, false, b.kv, selection, out_, false, pos, count, dsa.n_heads, topk,
                             kDsaDefaultSoftmaxScale, dsa.fp8_kv_cache ? kv_ws_ : nullptr, s, err) ||
            !run_prepared(pm_wo, out_, delta_, count, err) ||
            !wide_res_write(h, delta_, nullptr, false, b.mix.write, b.mix.retention, d, count,
                            cfg_.wide_residual.retention_max_forget, s, err))
            return false;
    }
    return true;
}

bool Mistral5Engine::bulk_block(size_t j, uint32_t n, std::string& err) {
    const auto& b = blocks_[j];
    const auto& desc = cfg_.blocks[j];
    const auto& m = cfg_.moe;
    const uint64_t d = cfg_.dim;
    const bool moe = desc.ffn == FfnKind::Moe;
    auto rows = [&](auto&& body) {
        for (uint32_t t = 0; t < n; t += kBulkRows)
            if (!body(t, std::min(kBulkRows, n - t), h_ + 3 * d * t))
                return false;
        return true;
    };
    auto read = [&](const Connection& c, const uint16_t* h, uint32_t count) {
        return kernels::wide_res_read_rmsnorm(h, c.read, c.norm, nullptr, x_, d, count, cfg_.norm_eps, stream_, err);
    };
    auto write = [&](const Connection& c, uint16_t* h, const float* delta, uint32_t count,
                     const float* add = nullptr) {
        return kernels::wide_res_write(h, delta, add, false, c.write, c.retention, d, count,
                                       cfg_.wide_residual.retention_max_forget, stream_, err);
    };
    if (moe) {
        const auto space =
            m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
        // L3a + L5: Run cuBLAS router across all chunks first, then kick off routes D2H on copy_stream_
        // BEFORE hoisted b.down so cold-expert PCIe DMA overlaps with down-projection compute.
        if (!rows([&](uint32_t t, uint32_t count, uint16_t* h) {
                return kernels::wide_res_read_rmsnorm(h, b.shortcut, b.pre_norm, nullptr, route_x_, d, count,
                                                      cfg_.norm_eps, stream_, err) &&
                       blas_.gemm_bf16_batch(b.gate, route_x_, router_, count, m.num_experts, d, ws_x_, stream_, err) &&
                       ops::router_topk_m5(router_, b.bias, routes_ + t * m.top_k, route_w_ + t * m.top_k, count,
                                           m.num_experts, m.top_k, space, m.routed_scale, stream_, err);
            }))
            return false;
        const uint32_t pairs = n * m.top_k;
        auto* ids = reinterpret_cast<int32_t*>(bulk_host_.host_base());
        auto* weights = reinterpret_cast<float*>(ids + uint64_t(bulk_max_) * m.top_k);
        if (!cuda_event_record(ready_, stream_, err) || !cuda_stream_wait_event(copy_stream_, ready_, err) ||
            !cuda_copy_d2h_async(ids, routes_, 4ull * pairs, copy_stream_, err) ||
            !cuda_copy_d2h_async(weights, route_w_, 4ull * pairs, copy_stream_, err))
            return false;
        uint64_t cur = 0;
        PreparedMatrix pm_down;
        if (!prepare_bulk_matrix(b.down, false, cur, 2ull * ws_elements_, pm_down, err))
            return false;
        // Last chunk's normalized input is still live in route_x_ from the router pass.
        const uint32_t last_t = ((n - 1) / kBulkRows) * kBulkRows;
        if (!run_prepared(pm_down, route_x_, latent_ + uint64_t(last_t) * m.expert_latent_dim, n - last_t, err))
            return false;
        for (uint32_t t = 0; t < last_t; t += kBulkRows) {
            if (!kernels::wide_res_read_rmsnorm(h_ + 3 * d * t, b.shortcut, b.pre_norm, nullptr, route_x_, d,
                                                kBulkRows, cfg_.norm_eps, stream_, err) ||
                !run_prepared(pm_down, route_x_, latent_ + uint64_t(t) * m.expert_latent_dim, kBulkRows, err))
                return false;
        }
        if (!cuda_event_record(down_done_, stream_, err) ||
            !bulk_experts(cfg_.expert_slot_id(desc.moe_index, 0), n, err, true))
            return false;
    }
    if (b.state ? !bulk_gdp(b, n, err) : !bulk_dsa(b, n, err))
        return false;
    if (desc.ffn == FfnKind::None)
        return true;
    uint64_t cur = 0;
    const uint64_t cap = 2ull * ws_elements_;
    PreparedMatrix pm_w1, pm_w2, pm_up;
    const auto* up = b.up.bf ? b.up.bf : b.up_exact;
    // Dense and shared FFN w1/w2 are QAT-MXFP8; up is BF16-native.
    if (!prepare_bulk_matrix(b.w1, true, cur, cap, pm_w1, err) ||
        !prepare_bulk_matrix(b.w2, true, cur, cap, pm_w2, err) ||
        (moe && !up && !prepare_bulk_matrix(b.up, false, cur, cap, pm_up, err)))
        return false;
    if (moe && !cuda_stream_wait_event(stream_, done_, err))
        return false;
    return rows([&](uint32_t t, uint32_t count, uint16_t* h) {
        if (!read(b.ffn, h, count) || !run_prepared(pm_w1, x_, hidden_, count, err) ||
            !ops::clamped_relu2_f32(hidden_, hidden_, size_t(count) * b.w1.rows, cfg_.squared_relu_tanh_clamp_scale,
                                    stream_, err) ||
            !run_prepared(pm_w2, hidden_, delta_, count, err))
            return false;
        if (!moe)
            return write(b.ffn, h, delta_, count);
        return ops::moe_latent_sum_rmsnorm_m5(gpu_ + uint64_t(t) * m.expert_latent_dim, nullptr, nullptr, b.latent_norm,
                                              normalized_, count, m.expert_latent_dim, cfg_.norm_eps, stream_, err) &&
               (up ? blas_.gemm_bf16_batch(up, normalized_, x_, count, d, m.expert_latent_dim, ws_x_, stream_, err)
                   : run_prepared(pm_up, normalized_, x_, count, err)) &&
               write(b.ffn, h, x_, count, delta_);
    });
}

bool Mistral5Engine::dump_last_hidden_rows(std::span<const int32_t> tokens, const float* hidden_dev,
                                           uint32_t seq_pos_base, std::string& err) {
    const size_t count = tokens.size();
    if (count == 0)
        return true;
    const uint32_t d = cfg_.dim;
    const uint32_t k = std::min<uint32_t>(kMtpHiddenTopK, cfg_.vocab_size);
    if (!hidden_writer_.is_open() &&
        !hidden_writer_.open(dump_last_hidden_path_, d, k, cfg_.vocab_size,
                             kMtpHiddenFlagTopK | kMtpHiddenFlagPostNorm, err))
        return false;
    const bool use_q6_topk = head_.q6.blocks != nullptr && head_.q6.bf16_ref == nullptr && (d & 1023u) == 0u;
    if (use_q6_topk) {
        constexpr uint32_t kMaxTile = 8u;
        const uint64_t sb = align_up(gpu::gemv_q6_lmhead_topk_scratch_bytes(d, kMaxTile, k), 256);
        const uint64_t need = sb + align_up(uint64_t(kMaxTile) * k * sizeof(int32_t), 256) +
                              align_up(uint64_t(kMaxTile) * k * sizeof(float), 256);
        if (!hidden_dump_scratch_.base() || hidden_dump_scratch_.capacity() < need) {
            hidden_dump_scratch_.release();
            if (!hidden_dump_scratch_.init(need, err))
                return false;
        }
        hidden_dump_scratch_.reset();
        void* topk_ws = hidden_dump_scratch_.alloc(sb);
        auto* ids_dev = static_cast<int32_t*>(hidden_dump_scratch_.alloc(uint64_t(kMaxTile) * k * sizeof(int32_t)));
        auto* vals_dev = static_cast<float*>(hidden_dump_scratch_.alloc(uint64_t(kMaxTile) * k * sizeof(float)));
        std::vector<float> h_f32(size_t(kMaxTile) * d);
        std::vector<uint16_t> h_bf16(size_t(kMaxTile) * d);
        std::vector<int32_t> topk_ids(size_t(kMaxTile) * k);
        std::vector<float> topk_vals(size_t(kMaxTile) * k);
        for (size_t off = 0; off < count; off += kMaxTile) {
            const uint32_t b = static_cast<uint32_t>(std::min<size_t>(kMaxTile, count - off));
            if (!gpu::gemv_q6_lmhead_topk_batch(head_.q6, hidden_dev + off * d, b, k, topk_ws, ids_dev, vals_dev,
                                                stream_, err) ||
                !cuda_copy_d2h_async(h_f32.data(), hidden_dev + off * d, uint64_t(b) * d * sizeof(float), stream_,
                                     err) ||
                !cuda_copy_d2h_async(topk_ids.data(), ids_dev, uint64_t(b) * k * sizeof(int32_t), stream_, err) ||
                !cuda_copy_d2h_async(topk_vals.data(), vals_dev, uint64_t(b) * k * sizeof(float), stream_, err) ||
                !cuda_stream_sync(stream_, err))
                return false;
            for (size_t i = 0; i < size_t(b) * d; ++i)
                h_bf16[i] = f32_to_bf16_rne(h_f32[i]);
            if (!hidden_writer_.write_rows(tokens.subspan(off, b), seq_pos_base + static_cast<uint32_t>(off),
                                           std::span<const uint16_t>(h_bf16.data(), size_t(b) * d),
                                           std::span<const int32_t>(topk_ids.data(), size_t(b) * k),
                                           std::span<const float>(topk_vals.data(), size_t(b) * k), err))
                return false;
        }
    } else {
        const uint64_t need = uint64_t(cfg_.vocab_size) * sizeof(float);
        if (!hidden_dump_scratch_.base() || hidden_dump_scratch_.capacity() < need) {
            hidden_dump_scratch_.release();
            if (!hidden_dump_scratch_.init(need, err))
                return false;
        }
        hidden_dump_scratch_.reset();
        auto* row_logits_dev = static_cast<float*>(hidden_dump_scratch_.alloc(need));
        std::vector<float> h_f32(d), row_logits(cfg_.vocab_size);
        std::vector<uint16_t> h_bf16(d);
        std::vector<int32_t> order(cfg_.vocab_size), topk_ids(k);
        std::vector<float> topk_vals(k);
        for (size_t off = 0; off < count; ++off) {
            if (!linear(head_, hidden_dev + off * d, row_logits_dev, 1, err) ||
                !cuda_copy_d2h_async(h_f32.data(), hidden_dev + off * d, uint64_t(d) * sizeof(float), stream_, err) ||
                !cuda_copy_d2h_async(row_logits.data(), row_logits_dev, need, stream_, err) ||
                !cuda_stream_sync(stream_, err))
                return false;
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int32_t a, int32_t b) {
                return row_logits[a] == row_logits[b] ? a < b : row_logits[a] > row_logits[b];
            });
            for (uint32_t j = 0; j < k; ++j) {
                topk_ids[j] = order[j];
                topk_vals[j] = row_logits[order[j]];
            }
            for (uint32_t i = 0; i < d; ++i)
                h_bf16[i] = f32_to_bf16_rne(h_f32[i]);
            if (!hidden_writer_.write_rows(tokens.subspan(off, 1), seq_pos_base + static_cast<uint32_t>(off), h_bf16,
                                           topk_ids, topk_vals, err))
                return false;
        }
    }
    return hidden_writer_.flush_header(err);
}

bool Mistral5Engine::run_bulk(std::span<const int32_t> tokens, std::string& err, CancelCheck cancel, bool* cancelled) {
    const uint32_t n = tokens.size();
    const uint64_t d = cfg_.dim;
    for (auto token : tokens)
        if (uint32_t(token) >= cfg_.vocab_size) {
            err = "token outside vocabulary";
            return false;
        }
    logits_valid_ = false;
    if (!cuda_stream_sync(stream_, err) || !cuda_stream_sync(moe_aux_stream_, err) || !lend_slots(bulk_slots(n), err))
        return false;
    bulk_n_ = n;
    workspace(lender_.lent_base());
    bool blas_ws_bound = false;
    const size_t before = history_.size();
    auto pass = [&] {
        if (blas_ws_ && !blas_.set_workspace(blas_ws_, kBulkBlasWsBytes, err))
            return false;
        blas_ws_bound = blas_ws_ != nullptr;
        std::vector<uint16_t> input(std::min<uint64_t>(n, kBulkRows) * d);
        for (uint32_t t = 0; t < n; t += kBulkRows) {
            const uint32_t rows = std::min(kBulkRows, n - t);
            for (uint32_t j = 0; j < rows; ++j)
                std::copy_n(embedding_.data() + size_t(tokens[t + j]) * d, d, input.data() + j * d);
            // The source is reused, so wait for the copy.
            if (!cuda_copy_h2d_async(emb_, input.data(), 2ull * rows * d, stream_, err) ||
                !cuda_stream_sync(stream_, err) ||
                !kernels::wide_res_init(emb_, h_ + 3 * d * t, d, rows, stream_, err))
                return false;
        }
        for (size_t j = 0; j < blocks_.size(); ++j) {
            if (cancel.is_cancelled()) {
                if (cancelled)
                    *cancelled = true;
                err = "prefill cancelled";
                return false;
            }
            if (!bulk_block(j, n, err))
                return false;
        }
        const bool want_trunk = mtp_active() || !dump_last_hidden_path_.empty();
        for (uint32_t t = 0; want_trunk && t < n; t += kBulkRows) {
            const auto part = tokens.subspan(t, std::min(kBulkRows, n - t));
            float* h_dst = mtp_active() ? trunk_ : x_;
            if (!kernels::wide_res_read_rmsnorm(h_ + 3 * d * t, readout_, final_norm_, nullptr, h_dst, d, part.size(),
                                                cfg_.norm_eps, stream_, err))
                return false;
            if (!dump_last_hidden_path_.empty() &&
                !dump_last_hidden_rows(part, h_dst, static_cast<uint32_t>(before + t), err))
                return false;
            if (mtp_active()) {
                if (!catchup(part, err))
                    return false;
                history_.insert(history_.end(), part.begin(), part.end());
            }
        }
        return true;
    };
    bool ok = pass();
    // Nothing may still touch the borrowed slots when their experts return.
    std::string restore_err;
    for (auto s : {copy_stream_, moe_aux_stream_, scan_stream_, stream_})
        if (!cuda_stream_sync(s, restore_err) && ok) {
            err = restore_err;
            ok = false;
        }
    if (blas_ws_bound && !blas_.set_workspace(nullptr, 0, restore_err) && ok) {
        err = restore_err;
        ok = false;
    }
    bulk_n_ = 0;
    workspace(ws_base_);
    if (!reclaim_slots(restore_err) && ok) {
        err = restore_err;
        ok = false;
    }
    if (!ok) {
        // The recurrent state is part way through the pass.
        reset(restore_err);
        return false;
    }
    history_.resize(before);
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    stats_.tokens_processed += n;
    return true;
}

bool Mistral5Engine::prefill_tokens(std::span<const int32_t> ids, std::string& err, CancelCheck cancel,
                                    bool* cancelled) {
    while (!ids.empty()) {
        if (cancel.is_cancelled()) {
            if (cancelled)
                *cancelled = true;
            err = "prefill cancelled";
            return false;
        }
        size_t n = std::min<size_t>(chunk_, ids.size());
        if (bulk_max_ && ids.size() > kBulkMinTokens) {
            // The last token takes the regular path, which leaves its logits in the regular workspace.
            n = std::min<size_t>(bulk_max_, ids.size() - 1);
            if (n % kBulkRows == 1)
                --n;  // single rows select the decode kernels
            if (!run_bulk(ids.first(n), err, cancel, cancelled))
                return false;
        } else {
            if (!run(ids.first(n), n == ids.size(), err))
                return false;
            if (!dump_last_hidden_path_.empty()) {
                const uint32_t rows = static_cast<uint32_t>(n);
                float* h_src = mtp_active() ? trunk_ : x_;
                if (!mtp_active() &&
                    !kernels::wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, h_src, cfg_.dim, rows,
                                                    cfg_.norm_eps, stream_, err))
                    return false;
                if (!dump_last_hidden_rows(ids.first(n), h_src, static_cast<uint32_t>(history_.size() - n), err))
                    return false;
            }
        }
        ids = ids.subspan(n);
    }
    return cuda_stream_sync(stream_, err);
}

bool Mistral5Engine::prefill(std::span<const int32_t> ids, std::string& err) {
    if (ids.empty() || ids.size() > max_ctx()) {
        err = "empty or oversized prompt";
        return false;
    }
    return reset(err) && prefill_tokens(ids, err);
}

server::CompactPrefixStatus Mistral5Engine::compact_prefix(const std::vector<int32_t>& /*base_tokens*/,
                                                           const std::vector<int32_t>& /*suffix_tokens*/,
                                                           CancelCheck /*cancel*/,
                                                           bool& out_engine_dirty,
                                                           std::string& /*err*/) {
    out_engine_dirty = false;
    return server::CompactPrefixStatus::Skipped;
}

bool Mistral5Engine::prefill_cached(const std::vector<int32_t>& ids, uint32_t& cached, std::string& err, uint32_t,
                                    const std::vector<uint32_t>&, CancelCheck cancel, bool* cancelled) {
    if (cancelled)
        *cancelled = false;
    cached = 0;
    if (ids.empty() || ids.size() > max_ctx()) {
        err = "empty or oversized prompt";
        return false;
    }
    // Recurrent state is reusable only at its live endpoint.
    if (history_.size() <= ids.size() && (history_.size() < ids.size() || logits_valid_) &&
        std::equal(history_.begin(), history_.end(), ids.begin()))
        cached = history_.size();
    else if (!reset(err))
        return false;
    return prefill_tokens(std::span(ids).subspan(cached), err, cancel, cancelled);
}
} // namespace extensa::models::mistral5
