#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace extensa::models::mistral5 {
using namespace kernels;
namespace gpu = extensa::ops;

bool Mistral5Engine::linear(const Matrix& w, const float* x, float* y, uint32_t n, std::string& err) {
    if (n == 1) {
        if (w.bf)
            return gpu::gemv_bf16(w.bf, x, y, w.rows, w.cols, stream_, err);
        if (w.mx.data)
            return gpu::gemv_mxfp8(w.mx, x, y, stream_, err);
        return gpu::gemv_q6(w.q6, x, y, stream_, err);
    }
    if (w.bf)
        return blas_.gemm_bf16_batch(w.bf, x, y, n, w.rows, w.cols, ws_x_, stream_, err);
    if (w.mx.data)
        return blas_.gemm_mxfp8_batch(w.mx, x, y, n, ws_w_, ws_x_, stream_, err);
    return blas_.gemm_q6_batch(w.q6, x, y, n, ws_w_, ws_x_, stream_, err);
}

bool Mistral5Engine::mix_gdp(const Block& b, uint32_t n, std::string& err) {
    auto stride = b.qkv_gate.rows, ab = b.decay_beta.rows;
    auto beta = ab_ + g_.h_v, z = q_ + g_.qkv_channels();
    if (!linear(b.qkv_gate, x_, q_, n, err) || !linear(b.decay_beta, x_, ab_, n, err))
        return false;
    if (n == 1) {
        if (!gdp_decode_fused(b.state, b.ring, b.conv, q_, ab_, beta, b.alog, b.dt, z, b.onorm, out_, g_, n, stride, ab,
                              ab, stride, g_.z_dim(), true, stream_, err))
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

bool Mistral5Engine::mix_dsa(const Block& b, uint32_t n, std::string& err) {
    const auto& d = cfg_.dsa;
    uint32_t pos = current_pos();
    auto s = stream_;
    if (!linear(b.wq, x_, q_, n, err) || !linear(b.wk, x_, k_, n, err) || !linear(b.wv, x_, v_, n, err) ||
        !dsa_kv_append(k_, v_, false, b.kv, pos, n, s, err) || !linear(b.ik, x_, ik_, n, err) ||
        !dsa_indexer_append_k(ik_, false, b.kgamma, b.kbias, b.index, pos, n, d.indexer_eps, s, err))
        return false;
    const int32_t* selection = nullptr;
    if (pos + n > d.topk) {
        if (!dsa_layernorm(x_, false, b.qgamma, b.qbias, nullptr, norm_, cfg_.dim, n, d.indexer_eps, s, err) ||
            !linear(b.iq, norm_, iq_, n, err) ||
            !dsa_indexer_weights_proj_f32(x_, false, b.idx_weights, raw_, cfg_.dim, d.indexer_heads, n, s, err) ||
            !dsa_indexer_prep_q(iq_, false, raw_, fp8_, scaled_, d.indexer_heads, n, s, err) ||
            !dsa_indexer_score_fp8(fp8_, scaled_, b.index, scores_, max_ctx(), pos, n, d.indexer_heads, d.topk, s,
                                   err) ||
            !dsa_indexer_topk_select(scores_, max_ctx(), selected_, pos, n, d.topk, s, err))
            return false;
        selection = selected_;
    }
    if (n == 1) {
        if (!dsa_mqa_decode(q_, false, b.kv, selection, out_, false, pos, n, d.n_heads, d.topk, kDsaDefaultSoftmaxScale,
                            nullptr, 1, s, err))
            return false;
    } else if (!dsa_mqa_prefill(q_, false, b.kv, selection, out_, false, pos, n, d.n_heads, d.topk,
                                kDsaDefaultSoftmaxScale, nullptr, s, err))
        return false;
    return linear(b.wo, out_, delta_, n, err);
}

bool Mistral5Engine::route(const Block& b, uint32_t layer, uint32_t n, std::string& err) {
    auto& m = cfg_.moe;
    auto space =
        m.router_bias_space == RouterBiasSpace::Score ? ops::RouterBiasSpace::Score : ops::RouterBiasSpace::Logit;
    if (!wide_res_read_rmsnorm(h_, b.shortcut, b.pre_norm, nullptr, x_, cfg_.dim, n, cfg_.norm_eps, stream_, err) ||
        !ops::router_gemv_topk_m5(b.gate, b.bias, x_, router_, routes_, route_w_, n, m.num_experts, m.top_k, cfg_.dim,
                                  space, m.routed_scale, stream_, err) ||
        !linear(b.down, x_, latent_, n, err) ||
        !cuda_copy_d2h_async(ids_.data(), routes_, 4 * n * m.top_k, stream_, err))
        return false;
    if (n == 1 && (!cuda_copy_d2h_async(weights_.data(), route_w_, 4 * m.top_k, stream_, err) ||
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
    uint64_t stride = plan_.host_experts_bytes / plan_.total_expert_slots;
    uint32_t reads = 0;
    for (uint32_t j = 0; j < count; j++) {
        uint64_t offset = cold_[j] * stride;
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
            auto dst = stage_ + j * layout_.slot_bytes;
            if (io_base_) {
                if (!cuda_copy_h2d_async(dst, misses_[j], layout_.slot_bytes, stream, err))
                    return false;
            } else if (!host_.copy_h2d_async(dst, cold_[j] * stride, layout_.slot_bytes, stream, err))
                return false;
        }
    return true;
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
               gpu::mxfp4_experts_topk_decode(slot_table_, route_w_, latent_, experts_, gpu_, count, layout_,
                                              cfg_.squared_relu_tanh_clamp_scale, s, err, gpu::MxFp4Path::PortableW4A16,
                                              clear);
    };
    if (hits && !launch(hits, weights_.data(), true))
        return false;
    if (miss) {
        if (!stage_slots(miss, dma_ ? copy_stream_ : nullptr, err))
            return false;
        if (dma_) {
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
    if (n == 1 && !cuda_stream_wait_event(stream_, done_, err))
        return false;
    // The epilogue consumes BF16 weights. Expand only this layer's packed up projection.
    auto up = b.up.bf;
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
    if (!cuda_copy_h2d_async(emb_, input_.data(), 2ull * n * d, stream_, err) ||
        !wide_res_init(emb_, h_, d, n, stream_, err))
        return false;
    auto read = [&](const Connection& c) {
        return wide_res_read_rmsnorm(h_, c.read, c.norm, nullptr, x_, d, n, cfg_.norm_eps, stream_, err);
    };
    auto write = [&](const Connection& c, float* delta) {
        return wide_res_write(h_, delta, nullptr, false, c.write, c.retention, d, n,
                              cfg_.wide_residual.retention_max_forget, stream_, err);
    };
    for (uint32_t j = 0; j < blocks_.size(); j++) {
        auto& b = blocks_[j];
        auto& desc = cfg_.blocks[j];
        bool moe = desc.ffn == FfnKind::Moe;
        if (moe && !route(b, desc.moe_index, n, err))
            return false;
        if (!read(b.mix) || !(b.state ? mix_gdp(b, n, err) : mix_dsa(b, n, err)) || !write(b.mix, delta_))
            return false;
        if (desc.ffn == FfnKind::None)
            continue;
        if (!read(b.ffn) || !linear(b.w1, x_, hidden_, n, err) ||
            !ops::clamped_relu2_f32(hidden_, hidden_, size_t(n) * b.w1.rows, cfg_.squared_relu_tanh_clamp_scale,
                                    stream_, err) ||
            !linear(b.w2, hidden_, delta_, n, err) || (moe && !finish_moe(b, n, err)) ||
            !write(b.ffn, moe ? x_ : delta_))
            return false;
    }
    if (logits && (!wide_res_read_rmsnorm(h_ + 3ull * (n - 1) * d, readout_, final_norm_, nullptr, x_, d, 1,
                                          cfg_.norm_eps, stream_, err) ||
                   !linear(head_, x_, device_logits_, 1, err)))
        return false;
    history_.insert(history_.end(), tokens.begin(), tokens.end());
    stats_.tokens_processed += n;
    logits_valid_ = logits;
    return true;
}

bool Mistral5Engine::forward_token(int32_t id, bool logits, std::string& err) {
    return run({&id, 1}, logits, err);
}
bool Mistral5Engine::copy_logits_to_host(std::vector<float>& row, std::string& err) {
    if (!logits_valid_) {
        err = "no current logits";
        return false;
    }
    row.resize(cfg_.vocab_size);
    return cuda_copy_d2h_async(row.data(), device_logits_, row.size() * sizeof(float), stream_, err) &&
           cuda_stream_sync(stream_, err);
}

bool Mistral5Engine::forward_token_and_sample(int32_t id, const SamplingParams& p, const std::vector<int32_t>& recent,
                                              int32_t& result, std::string& err,
                                              const server::JsonGrammarRunner* grammar, server::ToolChoiceRunner* tc) {
    if (screen_ && gpu::q6_is_bitplane(head_.q6) && p.temperature <= 0 && p.repetition_penalty == 1 && !grammar &&
        !tc) {
        return forward_token(id, false, err) &&
               wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, x_, cfg_.dim, 1, cfg_.norm_eps, stream_,
                                     err) &&
               gpu::gemv_q6_lmhead_screened_argmax_batch(head_.q6, x_, 1, screen_, routes_, stream_, err) &&
               cuda_copy_d2h_async(&result, routes_, 4, stream_, err) && cuda_stream_sync(stream_, err);
    }
    return forward_token(id, true, err) && sample_next(p, recent, result, err, grammar, tc);
}

bool Mistral5Engine::sample_next(const SamplingParams& p, const std::vector<int32_t>& recent, int32_t& result,
                                 std::string& err, const server::JsonGrammarRunner* grammar,
                                 server::ToolChoiceRunner* tc) {
    if (!copy_logits_to_host(logits_, err))
        return false;
    if (p.repetition_penalty > 0 && p.repetition_penalty != 1)
        for (auto token : recent)
            if (uint32_t(token) < cfg_.vocab_size) {
                auto& value = logits_[token];
                value *= value < 0 ? p.repetition_penalty : 1 / p.repetition_penalty;
            }
    size_t count = 0;
    for (int32_t id = 0; id < int32_t(cfg_.vocab_size); id++) {
        if (!std::isfinite(logits_[id]))
            continue;
        if (grammar && grammar->is_active() && !grammar->is_token_allowed(grammar->state(), id))
            continue;
        if (tc && tc->is_active() && tc->is_constraining() && !tc->is_token_allowed(tc->state(), id))
            continue;
        order_[count++] = id;
    }
    if (!count) {
        err = "no allowed finite logits";
        return false;
    }
    auto cmp = [&](int a, int b) { return logits_[a] == logits_[b] ? a < b : logits_[a] > logits_[b]; };
    auto first = order_.begin();
    if (p.temperature <= 0) {
        result = *std::min_element(first, first + count, cmp);
        return true;
    }
    auto k = p.top_k > 0 ? std::min<size_t>(count, p.top_k) : count;
    std::partial_sort(first, first + k, first + count, cmp);
    float peak = logits_[order_[0]];
    double sum = 0;
    for (size_t j = 0; j < k; j++) {
        float& v = logits_[order_[j]];
        v = std::exp((v - peak) / p.temperature);
        if (v < min_p_ && j) {
            k = j;
            break;
        }
        sum += v;
    }
    double mass = 0;
    size_t keep = 0;
    do {
        mass += logits_[order_[keep++]];
    } while (keep < k && mass < p.top_p * sum);
    std::mt19937_64 rng(p.seed + history_.size());
    double draw = std::generate_canonical<double, 53>(rng) * mass;
    for (size_t j = 0; j < keep; j++) {
        result = order_[j];
        draw -= logits_[result];
        if (draw <= 0)
            break;
    }
    return true;
}
} // namespace extensa::models::mistral5
