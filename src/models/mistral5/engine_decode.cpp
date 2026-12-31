#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/core/spec_rej_log.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cmath>
#include <random>
#include <chrono>
#include <cuda_runtime.h>

namespace extensa::models::mistral5 {
using namespace kernels;
namespace gpu = extensa::ops;
using extensa::kit::RouteGuard;

bool Mistral5Engine::linear(const Matrix& w, const float* x, float* y, uint32_t n, std::string& err,
                            void* stream, const gpu::Q8_1Vec* x_q8) {
    auto s = stream ? stream : stream_;
    if (n == 1) {
        if (w.bf)
            return gpu::gemv_bf16(w.bf, x, y, w.rows, w.cols, s, err);
        if (w.mx.data)
            return gpu::gemv_mxfp8(w.mx, x, y, s, err);
        if (x_q8 && x_q8->q && w.q6.blocks && !gpu::q6_is_bitplane(w.q6) && gpu::q6_dp4a_enabled())
            return gpu::gemv_q6_dp4a_prequant(w.q6, *x_q8, y, 1u, s, err);
        return gpu::gemv_q6(w.q6, x, y, s, err);
    }
    // A verify window must preserve bit-identical FP32 outputs vs B=1 decode across B=2..32:
    // Mistral 5's BF16 wide residual (1 ULP = 3.9e-3) turns even ~2e-7 TC rounding drift into
    // discrete BF16 ULP flips that avalanche across 72 layers x 32 steps on free-form text.
    // SMEM-staged gemv_q6_batch_exact & gemv_bf16_batch_exact are bit-identical to B=1 decode.
    if (verifying_) {
        if (w.bf)
            return gpu::gemv_bf16_batch_exact(w.bf, x, y, n, w.rows, w.cols, s, err);
        if (w.q6.blocks) {
            if (n <= 8u && x_q8 && x_q8->q && !gpu::q6_is_bitplane(w.q6) && gpu::q6_dp4a_enabled())
                return gpu::gemv_q6_dp4a_prequant(w.q6, *x_q8, y, n, s, err);
            return gpu::gemv_q6_batch_exact(w.q6, x, y, n, s, err);
        }
        // This batch kernel runs the single-row arithmetic for each row. Small wide matrices use another one.
        if (w.mx.data && !(w.rows <= 512 && w.cols >= 2048))
            return gpu::gemv_mxfp8_batch(w.mx, x, y, n, s, err);
        for (uint32_t row = 0; row < n; ++row)
            if (!linear(w, x + size_t(row) * w.cols, y + size_t(row) * w.rows, 1, err, stream))
                return false;
        return true;
    }
    if (w.bf)
        return blas_.gemm_bf16_batch(w.bf, x, y, n, w.rows, w.cols, ws_x_, stream_, err);
    if (w.mx.data)
        return blas_.gemm_mxfp8_batch(w.mx, x, y, n, ws_w_, ws_x_, stream_, err);
    return blas_.gemm_q6_batch(w.q6, x, y, n, ws_w_, ws_x_, stream_, err);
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
    if (!linear(b.qkv_gate, x_, qkv, n, err, nullptr, xq_ptr) || !linear(b.decay_beta, x_, decay, n, err))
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
    return linear(b.wo, out_, delta_, n, err);
}

bool Mistral5Engine::mix_dsa(const Block& b, uint32_t n, uint32_t pos, std::string& err, bool keys_only) {
    const auto& d = cfg_.dsa;
    auto topk = &b == &mtp_ ? cfg_.mtp.topk : cfg_.dsa.topk;
    auto heads = &b == &mtp_ ? cfg_.mtp.indexer_heads : cfg_.dsa.indexer_heads;
    auto s = stream_;
    gpu::Q8_1Vec xq{};
    const gpu::Q8_1Vec* xq_ptr = nullptr;
    if (&b != &mtp_ && !bulk_n_ && x_q8_buf_ && gpu::q6_dp4a_enabled() && (n == 1u || (verifying_ && n <= 8u))) {
        xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, cfg_.dim, false);
        xq_ptr = &xq;
    }
    const int32_t* dyn_pos = (capturing_ && dsa_graph_active_ && &b != &mtp_ && graphs_.device_params())
                                 ? &graphs_.device_params()->base_pos
                                 : nullptr;
    if (!linear(b.wk, x_, k_, n, err, nullptr, xq_ptr) || !linear(b.wv, x_, v_, n, err, nullptr, xq_ptr) ||
        !dsa_kv_append(k_, v_, false, b.kv, pos, n, s, err, dyn_pos) || !linear(b.ik, x_, ik_, n, err, nullptr, xq_ptr) ||
        !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, b.index, pos, n, d.indexer_eps, s, err, dyn_pos))
        return false;
    if (keys_only)
        return true;
    if (!linear(b.wq, x_, q_, n, err, nullptr, xq_ptr))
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
                const bool by_row = n == 1 || verifying_;
                if (!by_row || pos + n < kTiledSelectMinSeq)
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
            if (!dsa_indexer_score_fp8(fp8_ + size_t(t) * heads * 128, scaled_ + size_t(t) * heads, b.index, scores_,
                                       max_ctx(), pos + t, rows, heads, topk, s, err) ||
                !select())
                return false;
        }
        selection = selected_;
    }
    if (n == 1 || verifying_) {
        if (dyn_pos != nullptr) {
            const uint32_t splits = (dsa_graph_mode_ == 2u) ? kDsaSplits : 1u;
            if (!dsa_mqa_decode(q_, false, b.kv, nullptr, out_, false, pos, n, d.n_heads, topk,
                                kDsaDefaultSoftmaxScale, split_, splits, s, err, dyn_pos))
                return false;
        } else {
            // A window crossing the split threshold needs both single-token reduction orders.
            const uint32_t prefix = pos < kDsaSplitMinPos ? std::min(n, kDsaSplitMinPos - pos) : 0u;
            if (prefix && !dsa_mqa_decode(q_, false, b.kv, selection, out_, false, pos, prefix, d.n_heads, topk,
                                          kDsaDefaultSoftmaxScale, split_, 1, s, err))
                return false;
            if (prefix < n) {
                const size_t offset = size_t(prefix) * d.n_heads * kDsaHeadDim;
                const auto* indices = selection ? selection + size_t(prefix) * topk : nullptr;
                if (!dsa_mqa_decode(q_ + offset, false, b.kv, indices, out_ + offset, false, pos + prefix, n - prefix,
                                    d.n_heads, topk, kDsaDefaultSoftmaxScale, split_, kDsaSplits, s, err))
                    return false;
            }
        }
    } else if (!dsa_mqa_prefill(q_, false, b.kv, selection, out_, false, pos, n, d.n_heads, topk,
                                kDsaDefaultSoftmaxScale, bulk_n_ ? kv_ws_ : nullptr, s, err))
        return false;
    return linear(b.wo, out_, delta_, n, err);
}

bool Mistral5Engine::route(const Block& b, const float* x, uint32_t layer, uint32_t n, std::string& err) {
    if (gpu_route_ && (n == 1 || verifying_))
        return queue_experts(b, x, layer, n, err);
    // Row-wise host verification copies only FP32 shortcut rows. MTP uses its own RMSNorm.
    gpu::Q8_1Vec rq{};
    if (n == 1 && !verifying_ && &b != &mtp_ && x == route_x_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled())
        rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, 1, cfg_.dim, false);
    auto& m = cfg_.moe;
    auto space =
        m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
    if (!ops::router_gemv_topk_m5(b.gate, b.bias, x, router_, routes_, route_w_, n, m.num_experts, m.top_k, cfg_.dim,
                                  space, m.routed_scale, stream_, err) ||
        !linear(b.down, x, latent_, n, err, stream_, &rq) ||
        !cuda_copy_d2h_async(ids_.data(), routes_, 4 * n * m.top_k, stream_, err))
        return false;
    if (n == 1 &&
        (!cuda_copy_d2h_async(weights_.data(), route_w_, 4 * m.top_k, stream_, err) ||
         (!dma_ && !cuda_copy_d2h_async(host_x_.data(), latent_, 4 * m.expert_latent_dim, stream_, err))))
        return false;
    if (!cuda_stream_sync(stream_, err))
        return false;
    auto base = cfg_.expert_slot_id(layer, 0);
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
void Mistral5Engine::plan_swap(uint32_t id) {
    const uint64_t stride = (layout_.slot_bytes + 4095) & ~4095ull;
    const int32_t vic = lru_policy_.evict_lru();
    EXTENSA_ASSERT(vic >= 0);
    const uint32_t victim = static_cast<uint32_t>(vic);
    auto& spare = spare_vram_[spare_cursor_];
    auto* evicted = const_cast<uint8_t*>(slots_[victim]);
    Swap swap{host_.host_base() + (cold_index_.empty() ? id : cold_index_[id]) * stride, spare, nullptr, nullptr};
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
    for (uint32_t j = begin; j < end; ++j)
        if (!cuda_copy_h2d_async(swaps_[j].dst, swaps_[j].src, layout_.slot_bytes, stream, err))
            return false;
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
    // Hybrid cold-miss mode (EXTENSA_M5_DMA_CPU_MISS): cold experts are computed on the CPU pool
    // next to GPU-resident hits, so GPU-resolved routing - which stalls the GPU on PCIe weight
    // DMA - is retired. From the next route() call on, single tokens take the host-routed path
    // (and verify windows go row by row) exactly like plain hybrid mode, while the pinned host
    // store and the VRAM expert cache keep serving hits. Re-enter route() with GPU routing disabled.
    // Never fires mid-verify-window: windows route all rows at once (n > 1), and flipping
    // gpu_route_ between blocks would mismatch the route_x_/shortcut_rows_ prep buffers.
    if (dma_cpu_miss_ && n == 1 && !verifying_ && cpu_.num_threads()) {
        if (capturing_) {
            // Host routing synchronizes the stream, which capture forbids; run_graph() disables
            // graphs and re-runs the blocks eagerly, where route() takes the host branch.
            gpu_route_ = false;
            graph_ = verify_graph_ = false;
            err = "hybrid CPU cold-miss decode cannot run inside CUDA graph capture";
            return false;
        }
        // Drain routes queued under GPU-resolved routing before retiring it (normally empty).
        if (!serve_routes(0, true, err))
            return false;
        gpu_route_ = false;
        graph_ = verify_graph_ = false;
        return route(b, x, layer, n, err);
    }
    auto s = moe_aux_stream_;
    const bool resident_layer = layer < fully_resident_.size() && fully_resident_[layer] != 0u;
    // A captured layer is queued by run_graph() each time it is launched.
    // Fully-resident pinned layers resolve directly in VRAM via dev_slots_ and skip the host mailbox entirely.
    if (!capturing_) {
        if (!resident_layer) {
            // The mailbox holds one route: serve this layer's previous one before posting the next.
            // A verify window launches several times more kernels per layer.
            const size_t limit = (n <= kVerifyGraphMaxBatch ? kMaxQueuedRoutes : kMaxQueuedRoutes / 2) - 1;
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
        (n == 1u || (verifying_ && n <= 8u)) && !(verifying_ && !gpu_route_)) {
        rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, cfg_.dim, false);
        rq_ptr = &rq;
    }
    if (!cuda_event_record(ready_, stream_, err) || !cuda_stream_wait_event(s, ready_, err) ||
        !ops::router_gemv_topk_m5(b.gate, b.bias, x, router_, routes_, route_w_, n, m.num_experts, k, cfg_.dim, space,
                                  m.routed_scale, s, err) ||
        !linear(b.down, x, latent_, n, err, s, rq_ptr))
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
        if (!miss)
            continue;
        swaps_.clear();
        for (uint32_t j = 0; j < miss; ++j)
            plan_swap(cold_[j]);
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
    }
    mailbox_.maybe_compact_queue();
    return true;
}

// Wait for the token's results and reject them if a kernel gave up waiting for an expert.
bool Mistral5Engine::finish_sync(std::string& err) {
    if (!cuda_stream_sync(stream_, err))
        return false;
    if (!gpu_route_ || !mailbox_.gpu_timed_out())
        return true;
    abort_routes();
    logits_valid_ = false;
    err = "GPU timed out waiting for a routed expert";
    return false;
}

// Release kernels still waiting for an expert after a failure, so that stream syncs cannot hang.
void Mistral5Engine::abort_routes() {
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
        // Hybrid cold-miss mode computes misses on the CPU pool even in DMA mode; only the
        // small input/output vectors cross PCIe, never the multi-MB expert weights.
        const bool cpu_miss = !dma_ || dma_cpu_miss_;
        if (cpu_miss && dma_ && lru_ && !cuda_stream_sync(evict_stream_, err))
            // LRU admissions write evicted experts back into host slots on the evict stream;
            // let those land before the pool reads cold slots directly.
            return false;
        if (cpu_miss && dma_ &&
            !cuda_copy_d2h_async(host_x_.data(), latent_, 4 * layout_.latent_dim, stream_, err))
            // route() fetches the latent input only in plain hybrid mode; DMA mode fetches it here.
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
            cpu_.submit(misses_.data(), layout_.slot_bytes, miss_weights_.data(), miss, host_x_.data(), partial_.data(),
                        1, layout_.latent_dim, layout_.expert_hidden_dim, cfg_.squared_relu_tanh_clamp_scale);
            cpu_pending_ = true;
            if (!hits && !cuda_memset_zero_async(gpu_, 4 * layout_.latent_dim, s, err))
                return false;
            if (serial_)
                cpu_.wait();
        }
    }
    return cuda_event_record(done_, s, err) && (!serial_ || cuda_event_sync(done_, err));
}

bool Mistral5Engine::finish_moe(const Block& b, uint32_t n, std::string& err) {
    const float* cpu = nullptr;
    if (cpu_pending_) {
        cpu_.wait();
        cpu_pending_ = false;
        if (!cuda_copy_h2d_async(cpu_out_, partial_.data(), 4 * layout_.latent_dim, stream_, err))
            return false;
        cpu = cpu_out_;
    }
    if ((n == 1 || verifying_) && !cuda_stream_wait_event(stream_, done_, err))
        return false;
    // The epilogue consumes BF16 weights. Expand only this layer's packed up projection.
    auto up = b.up.bf ? b.up.bf : b.up_exact;
    if (!up) {
        if (b.up.mx.data) {
            if (!blas_.dequant_mxfp8_to_bf16(b.up.mx, ws_w_, stream_, err))
                return false;
        } else if (!blas_.dequant_q6_to_bf16(b.up.q6, ws_w_, stream_, err))
            return false;
        up = ws_w_;
    }
    return ops::moe_latent_epilogue_m5(gpu_, cpu, nullptr, b.latent_norm, up, delta_, normalized_, x_, n,
                                       layout_.latent_dim, cfg_.dim, cfg_.norm_eps, stream_, err);
}

bool Mistral5Engine::run_block(size_t j, uint32_t n, std::string& err) {
    auto d = cfg_.dim;
    auto& b = blocks_[j];
    auto& desc = cfg_.blocks[j];
    bool moe = desc.ffn == FfnKind::Moe;
    // Without GPU routing, a window's rows take turns through the single-token expert path.
    const bool by_row = verifying_ && !gpu_route_;
    const bool emit_q8 = !bulk_n_ && x_q8_buf_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
                         (n == 1u || (verifying_ && n <= 8u));
    auto write_and_prep_next = [&](const Connection& w_conn, const float* w_delta) {
        if (j + 1 < blocks_.size()) {
            const auto& nb = blocks_[j + 1];
            const bool next_moe = cfg_.blocks[j + 1].ffn == FfnKind::Moe;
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
            if (emit_q8) {
                auto xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, d, false);
                p.out1_q8 = xq.q;
                p.out1_q8_sc = xq.sc;
            }
            if (next_moe) {
                p.read2_logits = nb.shortcut;
                p.gamma2 = nb.pre_norm;
                p.eps2 = cfg_.norm_eps;
                p.out2_f32 = by_row ? shortcut_rows_ : route_x_;
                if (emit_q8 && !by_row) {
                    auto rq = gpu::q8_1_vec_from_buf(route_x_q8_buf_, n, d, false);
                    p.out2_q8 = rq.q;
                    p.out2_q8_sc = rq.sc;
                }
            }
            p.dim = d;
            p.batch = n;
            return wide_write_dual_read_rmsnorm(p, stream_, err);
        }
        return wide_res_write(h_, w_delta, nullptr, false, w_conn.write, w_conn.retention, d, n,
                              cfg_.wide_residual.retention_max_forget, stream_, err);
    };
    verify_layer_ = desc.gdp_index;
    // Entry invariant: x_ holds b.mix read+RMSNorm, and (if moe) route_x_/shortcut_rows_ holds shortcut read+RMSNorm.
    if (moe && !by_row && !route(b, route_x_, desc.moe_index, n, err))
        return false;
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
    if (moe && by_row) {
        // Preserve decode's hot/cold split and accumulation order for each row.
        if (!cuda_copy_d2d_async(shared_rows_, delta_, 4ull * n * d, stream_, err))
            return false;
        for (uint32_t row = 0; row < n; ++row) {
            if (!cuda_copy_d2d_async(route_x_, shortcut_rows_ + row * d, 4ull * d, stream_, err) ||
                !route(b, route_x_, desc.moe_index, 1, err) ||
                !cuda_copy_d2d_async(delta_, shared_rows_ + row * d, 4ull * d, stream_, err) ||
                !finish_moe(b, 1, err) ||
                !cuda_copy_d2d_async(shortcut_rows_ + row * d, x_, 4ull * d, stream_, err))
                return false;
        }
        return write_and_prep_next(b.ffn, shortcut_rows_);
    }
    if (moe && !finish_moe(b, n, err))
        return false;
    return write_and_prep_next(b.ffn, moe ? x_ : delta_);
}

// Replay blocks [begin, end) of a single-token (n==1) or verify (2<=n<=kVerifyGraphMaxBatch) step,
// capturing on first use via kit::CudaGraphManager (zero std::function overhead on hot replay).
bool Mistral5Engine::run_graph(size_t begin, size_t end, uint32_t n, std::string& err) {
    const GraphKey key{n, dsa_graph_active_ ? dsa_graph_mode_ : static_cast<uint8_t>(0u), verifying_};
    const uint32_t seg = static_cast<uint32_t>(begin);
    if (seg >= kMaxGraphSegments || !graphs_.is_initialized()) {
        for (size_t j = begin; j < end; ++j)
            if (!run_block(j, n, err))
                return false;
        return true;
    }

    size_t layers = 0;
    for (size_t j = begin; j < end; ++j)
        if (cfg_.blocks[j].ffn == FfnKind::Moe) {
            const uint32_t ml = cfg_.blocks[j].moe_index;
            if (!(ml < fully_resident_.size() && fully_resident_[ml]))
                ++layers;
        }
    const size_t cap = (n == 1) ? kMaxQueuedRoutes : std::max<size_t>(layers, kMaxQueuedRoutes / 2);

    uint32_t cached_b = 0u, cached_e = 0u;
    const bool already_cached = graphs_.has_cached_segment(key, seg, cached_b, cached_e);
    if (!already_cached && !graphs_.is_failed(key)) {
        // Instantiation can need an idle device, so drain mailbox waiters & cold-cache H2D before capture.
        if (!serve_routes(0, true, err) || !cuda_stream_sync(copy_stream_, err))
            return false;
    }
    if (!serve_routes(cap - std::min(cap, layers), true, err) || !upload_slots(err))
        return false;

    const uint64_t replays_before = graphs_.total_replays();
    auto record_fn = [&](std::string& e) -> bool {
        const bool was_failed = graphs_.is_failed(key);
        capturing_ = !was_failed;
        for (size_t j = begin; j < end; ++j) {
            if (!run_block(j, n, e)) {
                capturing_ = false;
                return false;
            }
        }
        capturing_ = false;
        return true;
    };
    auto on_fail = [&](const GraphKey& fk, const std::string& cap_err) {
        if (fk.batch > 1u)
            verify_graph_ = false;
        else
            graph_ = verify_graph_ = false;
        std::fprintf(stderr, "[m5] graph capture (B=%u, dsa=%u) failed, using eager: %s\n",
                     fk.batch, unsigned(fk.dsa_mode), cap_err.c_str());
    };
    if (!graphs_.run_or_capture(key, seg, 0u, stream_, record_fn, err, 0u, moe_aux_stream_, on_fail))
        return false;
    if (graphs_.total_replays() > replays_before) {
        graphs_.set_segment_meta(key, seg, static_cast<uint32_t>(begin), static_cast<uint32_t>(end));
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
    return true;
}

bool Mistral5Engine::run(std::span<const int32_t> tokens, bool logits, std::string& err) {
    auto d = cfg_.dim;
    uint32_t n = tokens.size();
    if (!n || n > chunk_ || n + history_.size() > max_ctx()) {
        err = "empty batch or context exceeded";
        return false;
    }
    for (uint32_t j = 0; j < n; j++) {
        if (uint32_t(tokens[j]) >= cfg_.vocab_size) {
            err = "token outside vocabulary";
            return false;
        }
        std::copy_n(embedding_.data() + size_t(tokens[j]) * d, d, input_.data() + size_t(j) * d);
    }
    logits_valid_ = false;
    RouteGuard guard{[this] { abort_routes(); }};
    if (!cuda_copy_h2d_async(emb_, input_.data(), 2ull * n * d, stream_, err) ||
        !wide_res_init(emb_, h_, d, n, stream_, err))
        return false;
    if (!blocks_.empty()) {
        const auto& b0 = blocks_[0];
        const bool moe0 = cfg_.blocks[0].ffn == FfnKind::Moe;
        const bool by_row = verifying_ && !gpu_route_;
        const bool emit_q8 = !bulk_n_ && x_q8_buf_ && route_x_q8_buf_ && gpu::q6_dp4a_enabled() &&
                             (n == 1u || (verifying_ && n <= 8u));
        WideWriteDualReadParams p{};
        p.H_bf16 = h_;
        p.read1_logits = b0.mix.read;
        p.gamma1 = b0.mix.norm;
        p.eps1 = cfg_.norm_eps;
        p.out1_f32 = x_;
        if (emit_q8) {
            auto xq = gpu::q8_1_vec_from_buf(x_q8_buf_, n, d, false);
            p.out1_q8 = xq.q;
            p.out1_q8_sc = xq.sc;
        }
        if (moe0) {
            p.read2_logits = b0.shortcut;
            p.gamma2 = b0.pre_norm;
            p.eps2 = cfg_.norm_eps;
            p.out2_f32 = by_row ? shortcut_rows_ : route_x_;
            if (emit_q8 && !by_row) {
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
    const bool can_graph = ((n == 1 && !verifying_ && graph_) ||
                            (verifying_ && verify_graph_ && n >= 2 && n <= kVerifyGraphMaxBatch)) &&
                           graphs_.is_initialized();
    const uint32_t pos_now = static_cast<uint32_t>(current_pos());
    const bool dense_dsa_ok = can_graph && (pos_now + n <= cfg_.dsa.topk) &&
                              ((pos_now + n <= kDsaSplitMinPos) || (pos_now >= kDsaSplitMinPos));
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
    const size_t max_seg_moe = (n == 1) ? kMaxQueuedRoutes : std::max<size_t>(1u, kMaxQueuedRoutes / 2);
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
        if (end > j ? !run_graph(j, end, n, err) : !run_block(j, n, err))
            return false;
        j = std::max(end, j + 1);
        // Answer misses early while the GPU is still working on submitted layers.
        if (!serve_routes(0, false, err))
            return false;
    }
    dsa_graph_active_ = false;
    // Catchup can overwrite scratch before the head runs. Only fuse a direct readout.
    gpu::Q8_1Vec head_q8{};
    const uint32_t head_rows = verifying_ ? n : 1u;
    if (logits && (verifying_ || !mtp_active()) && head_rows <= 8 && x_q8_buf_ && head_.q6.blocks &&
        gpu::q6_dp4a_enabled() && !gpu::q6_is_bitplane(head_.q6))
        head_q8 = gpu::q8_1_vec_from_buf(x_q8_buf_, head_rows, d, false);
    auto readout = [&](const uint16_t* h, float* dst, uint32_t rows) {
        return wide_res_read_rmsnorm(h, readout_, final_norm_, nullptr, dst, d, rows, cfg_.norm_eps, stream_, err,
                                     kDefaultWideResStreams, {}, head_q8.q, head_q8.sc);
    };
    if (verifying_ || mtp_active()) {
        if (!readout(h_, trunk_, n))
            return false;
        if (verifying_)
            return guard.finish(serve_routes(0, true, err) &&
                                (!logits || linear(head_, trunk_, device_logits_, n, err, stream_, &head_q8)));
        if (!catchup(tokens, err) || (logits && !linear(head_, last_hidden_, device_logits_, 1, err)))
            return false;
    } else if (logits && (!readout(h_ + 3ull * (n - 1) * d, x_, 1) ||
                          !linear(head_, x_, device_logits_, 1, err, stream_, &head_q8)))
        return false;
    if (!guard.finish(serve_routes(0, true, err)))
        return false;
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    stats_.tokens_processed += n;
    logits_valid_ = logits;
    return true;
}

bool Mistral5Engine::forward_token(int32_t id, bool logits, std::string& err) { return run({&id, 1}, logits, err); }
bool Mistral5Engine::copy_logits_to_host(std::vector<float>& row, std::string& err) {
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
                                            float* out_vals, std::string& err) {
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
    if (can_screen(p) && !grammar && !tc) {
        if (!forward_token(id, false, err) ||
            !wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, x_, cfg_.dim, 1, cfg_.norm_eps, stream_, err))
            return false;
        const bool ok = q2_lmhead_active()
                            ? q2_lmhead_topk(x_, 1, 1, routes_, route_w_, err)
                            : gpu::gemv_q6_lmhead_screened_argmax_batch(head_.q6, x_, 1, screen_, routes_, stream_,
                                                                        err);
        if (!ok || !cuda_copy_d2h_async(&result, routes_, 4, stream_, err) || !finish_sync(err))
            return false;
        record_suffix_tokens(id, {&result, 1});
        return true;
    }
    if (can_gpu_topk_sample(p) && !grammar && !tc) {
        if (!forward_token(id, false, err) ||
            !wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, x_, cfg_.dim, 1, cfg_.norm_eps, stream_, err))
            return false;
        const uint32_t topk_k =
            std::min<uint32_t>(p.top_k > 0 ? static_cast<uint32_t>(p.top_k) : kSampleTopK, cfg_.vocab_size);
        if (!lmhead_topk_unscreened(x_, 1u, topk_k, routes_, route_w_, err) ||
            !cuda_copy_d2h_async(topk_ids_.data(), routes_, sizeof(int32_t) * topk_k, stream_, err) ||
            !cuda_copy_d2h_async(topk_vals_.data(), route_w_, sizeof(float) * topk_k, stream_, err) ||
            !finish_sync(err))
            return false;
        if (!sample_topk_candidates(topk_ids_.data(), topk_vals_.data(), topk_k, cfg_.vocab_size, p, min_p_,
                                    p.seed + history_.size(), result)) {
            // Rare flat-entropy tail-certificate fallback: score full vocabulary for this row only.
            if (!linear(head_, x_, device_logits_, 1u, err) ||
                !cuda_copy_d2h_async(logits_.data(), device_logits_, 4ull * cfg_.vocab_size, stream_, err) ||
                !finish_sync(err) ||
                !sample_row(p, recent, p.seed + history_.size(), result, err))
                return false;
        }
        record_suffix_tokens(id, {&result, 1});
        return true;
    }
    if (!forward_token(id, true, err) || !sample_next(p, recent, result, err, grammar, tc))
        return false;
    record_suffix_tokens(id, {&result, 1});
    return true;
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
    return linear(b.w1, x_, hidden_, n, err, nullptr, xq_ptr) &&
           ops::clamped_relu2_f32(hidden_, hidden_, size_t(n) * b.w1.rows, cfg_.squared_relu_tanh_clamp_scale, stream_,
                                  err) &&
           linear(b.w2, hidden_, delta_, n, err);
}

bool Mistral5Engine::mtp_step(int32_t token, uint32_t pos, const float* previous, MtpStepMode mode, std::string& err) {
    auto d = cfg_.dim;
    RouteGuard guard{[this] { abort_routes(); }};
    auto rms = [&](const float* in, const float* gamma, float* dst) {
        return ops::moe_latent_sum_rmsnorm_m5(in, nullptr, gamma, nullptr, dst, 1, d, cfg_.norm_eps, stream_, err);
    };
    auto add = [&](const float* src) {
        // Exact FP32 residual_ += src via single-stream wide_res_write (rho = 1 - 2*0.5 = 0, w = 2*0.5 = 1).
        return wide_res_write(emb_, residual_, src, false, mtp_zero_f32_, mtp_zero_f32_, d, 1, 2.0f, stream_, err, 1u,
                              residual_);
    };
    if (!cuda_copy_h2d_async(emb_, embedding_.data() + size_t(token) * d, 2ull * d, stream_, err) ||
        !blas_.convert_bf16_to_f32(emb_, x_, d, stream_, err) || !rms(x_, norm_e_, concat_) ||
        !rms(previous, norm_h_, concat_ + d) || !linear(mtp_linear_, concat_, residual_, 1, err) ||
        !rms(residual_, mtp_.mix.norm, x_))
        return false;
    if (mode == MtpStepMode::KeysOnly)
        return guard.finish(mix_dsa(mtp_, 1, pos, err, true));
    bool shortcut = cfg_.mtp.shortcut_moe;
    if (shortcut && (!rms(residual_, mtp_.pre_norm, route_x_) || !route(mtp_, route_x_, cfg_.num_moe_layers, 1, err)))
        return false;
    return guard.finish(
        mix_dsa(mtp_, 1, pos, err) && add(delta_) && rms(residual_, mtp_.ffn.norm, x_) &&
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
    if (total == 1) {
        if (!mtp_step(tokens[start], history_.size() + start - 1, start ? trunk_ + (start - 1) * d : last_hidden_,
                      MtpStepMode::KeysOnly, err))
            return false;
    } else if (total > 1) {
        const bool saved_verifying = verifying_;
        RouteGuard restore_verify{[this, saved_verifying] { verifying_ = saved_verifying; }};
        if (exact)
            verifying_ = true;
        const uint32_t tile_max = std::min<uint32_t>(chunk_, bulk_n_ ? kBulkRows : chunk_);
        auto cs = static_cast<cudaStream_t>(stream_);
        const size_t row_bytes = size_t(d) * sizeof(float);
        for (size_t off = 0; off < total; off += tile_max) {
            const uint32_t tile = uint32_t(std::min<size_t>(tile_max, total - off));
            if (off && !cuda_stream_sync(stream_, err))
                return false;
            for (uint32_t r = 0; r < tile; ++r)
                std::copy_n(embedding_.data() + size_t(tokens[start + off + r]) * d, d, input_.data() + size_t(r) * d);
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
                !mix_dsa(mtp_, tile, uint32_t(history_.size() + start + off - 1), err, true))
                return false;
        }
        verifying_ = saved_verifying;
        restore_verify.armed = false;
    }
    return cuda_copy_d2d_async(last_hidden_, trunk_ + (tokens.size() - 1) * d, 4ull * d, stream_, err);
}

bool Mistral5Engine::verify(std::span<const int32_t> window, const SamplingParams& p,
                            const std::vector<int32_t>& recent, std::vector<int32_t>& out, std::string& err,
                            bool drafted, bool used_suffix) {
    const bool argmax = can_screen(p);
    const bool gpu_topk = !argmax && can_gpu_topk_sample(p);
    const uint32_t topk_k =
        gpu_topk ? std::min<uint32_t>(p.top_k > 0 ? static_cast<uint32_t>(p.top_k) : kSampleTopK, cfg_.vocab_size)
                 : 0u;
    const bool need_full_logits = !(argmax || gpu_topk);
    verifying_ = true;
    bool ok = run(window, need_full_logits, err);
    if (ok && argmax)
        ok = greedy(trunk_, window.size(), err);
    else if (ok && gpu_topk)
        ok = lmhead_topk_unscreened(trunk_, window.size(), topk_k, routes_, route_w_, err) &&
             cuda_copy_d2h_async(topk_ids_.data(), routes_, sizeof(int32_t) * window.size() * topk_k, stream_, err) &&
             cuda_copy_d2h_async(topk_vals_.data(), route_w_, sizeof(float) * window.size() * topk_k, stream_, err) &&
             finish_sync(err);
    verifying_ = false;
    if (!ok)
        return false;
    recent_.assign(recent.begin(), recent.end());
    out.clear();
    // A greedy proposal is a point mass q(d)=1. A single target draw accepts d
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
    uint32_t count = out.size();
    if (cfg_.num_gdp_layers) {
        const uint32_t stride = g_.qkv_channels() + g_.z_dim(), ab = 4u * g_.h_v;
        if (!gdp_conv_replay_commit_all_layers(gdp_states_base_, gdp_state_stride_, gdp_rings_base_, gdp_ring_stride_,
                                               gdp_conv_ptrs_, verify_qkv_, verify_ab_, verify_ab_ + g_.h_v,
                                               gdp_alog_ptrs_, gdp_dt_ptrs_, g_, cfg_.num_gdp_layers, window_rows(),
                                               count, stride, ab, ab, 0, stream_, err))
            return false;
    }
    if (mtp_active() && !catchup(window.first(count), err, drafted, true))
        return false;
    if (need_full_logits && count > 1 &&
        !cuda_copy_d2d_async(device_logits_, device_logits_ + size_t(count - 1) * cfg_.vocab_size,
                             4ull * cfg_.vocab_size, stream_, err))
        return false;
    // Opt-in rejection-trace logging (EXTENSA_SPEC_LOG_PATH) before advancing history_.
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
    logits_valid_ = need_full_logits;
    stats_.tokens_processed += count;
    ++stats_.spec_rounds;
    stats_.spec_drafted += window.size() - 1;
    stats_.spec_accepted += count - 1;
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
    if (!remaining)
        return true;
    if (uint32_t(anchor) >= cfg_.vocab_size || history_.size() >= max_ctx()) {
        err = "invalid speculative anchor or context exceeded";
        return false;
    }
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    const uint32_t room = std::min(remaining, max_ctx() - uint32_t(history_.size())) - 1;
    const bool draft = has_drafter() && room && !history_.empty() && !grammar && !tc;
    std::array<int32_t, kMaxWindow> window{anchor};
    if (draft && suffix_enabled_ && gpu_route_) {
        const auto slots = std::span(window).subspan(1, std::min(room, window_rows() - 1));
        if (const uint32_t copied = lookup_drafter_.draft(history_, anchor, slots)) {
            if (!verify(std::span(window).first(copied + 1), p, recent, out, err, false, /*used_suffix=*/true))
                return false;
            lookup_drafter_.report(copied, out.size() - 1);
            record_suffix_tokens(anchor, out);
            return true;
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
                const bool take_prop = mtp_active()
                                           ? (prop.count >= 2u && (prop.match_len >= 8u || prop.expected_accepted >= 1.5f))
                                           : (prop.count >= 1u);
                if (take_prop) {
                    if (!verify(std::span(window).first(prop.count + 1u), p, recent, out, err, false,
                                /*used_suffix=*/true))
                        return false;
                    suffix_cache_.observe(out.data(), static_cast<uint32_t>(out.size()));
                    record_suffix_tokens(anchor, out);
                    return true;
                }
            }
        }
    }
    if (!draft || !mtp_active() || (automatic_ && adaptive_.consume_cooldown_step())) {
        int32_t next;
        if (!forward_token_and_sample(anchor, p, recent, next, err, grammar, tc))
            return false;
        out.push_back(next);
        return true;
    }
    const uint32_t k = std::min(room, drafter_.max_depth());
    uint32_t n = 0;
    float cum_prob = 1.0f;
    while (n < k) {
        if (!mtp_step(window[n], history_.size() - 1 + n, n ? draft_hidden_ : last_hidden_, MtpStepMode::FullDraft,
                      err))
            return false;
        float prob = 0;
        if (!draft_token(window[n + 1], prob, err))
            return false;
        cum_prob *= prob;
        if (automatic_) {
            if (!adaptive_.should_keep_draft(n, prob, cum_prob))
                break;
            ++n;
            if (n < k && !adaptive_.should_chain_next(n, cum_prob))
                break;
        } else {
            if (!drafter_.should_continue(prob))
                break;
            ++n;
        }
    }
    if (!n) {
        // Nothing worth verifying. mtp_step(FullDraft) already wrote the MTP KV/indexer row
        // for anchor at history_.size() - 1, so skip the duplicate KeysOnly step in catchup().
        out.resize(1);
        mtp_anchor_cached_ = true;
        RouteGuard clear_cached{[this] { mtp_anchor_cached_ = false; }};
        if (!forward_token_and_sample(anchor, p, recent, out[0], err))
            return false;
        clear_cached.armed = false;
    } else {
        if (!verify(std::span(window).first(n + 1), p, recent, out, err, true, /*used_suffix=*/false))
            return false;
        record_suffix_tokens(anchor, out);
        if (automatic_) {
            const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            adaptive_.report_round(n, static_cast<uint32_t>(out.size() - 1), elapsed);
        }
    }
    return true;
}
} // namespace extensa::models::mistral5
