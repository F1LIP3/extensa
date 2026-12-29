#include "extensa/models/qwen4_moe/engine.hpp"
#include "engine_internal.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/tool_choice.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace extensa::models::qwen4_moe {

bool Qwen4Engine::copy_logits_to_host(std::vector<float>& out_logits, std::string& err) {
    out_logits.resize(Qwen4A3BShape::kVocabSize);
    if (!cuda_copy_d2h_async(out_logits.data(), d_logits_, out_logits.size() * sizeof(float), dev_.stream, err)) return false;
    return cuda_stream_sync(dev_.stream, err);
}

bool Qwen4Engine::sample_next(const SamplingParams& params,
                              const std::vector<int32_t>& recent_tokens,
                              int32_t& out_token,
                              std::string& err,
                              const server::JsonGrammarRunner* grammar,
                              server::ToolChoiceRunner* tool_choice) {
    using S = Qwen4A3BShape;
    const bool grammar_active = (grammar != nullptr && grammar->is_active());
    const bool tc_active = (!grammar_active && tool_choice != nullptr &&
                            tool_choice->is_active() && tool_choice->is_constraining());
    if (grammar_active && grammar->is_complete()) {
        out_token = S::kEosTokenId;
        return true;
    }
    if (tc_active) {
        const auto forced = tool_choice->forced_draft_tokens(1u);
        if (!forced.empty()) {
            out_token = forced[0];
            ++stats_.grammar_forced_tokens;
            tool_choice->add_forced_tokens_emitted(1u);
            return true;
        }
    }
    const bool has_rep_pen = (params.repetition_penalty != 1.0f);
    bool gpu_rep_pen_applied = false;
    if (has_rep_pen) {
        std::vector<int32_t> sorted_rec;
        sorted_rec.reserve(recent_tokens.size());
        for (int32_t t : recent_tokens) {
            if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) sorted_rec.push_back(t);
        }
        std::sort(sorted_rec.begin(), sorted_rec.end());
        std::vector<int32_t> pen_ids;
        std::vector<uint32_t> pen_counts;
        pen_ids.reserve(sorted_rec.size());
        pen_counts.reserve(sorted_rec.size());
        for (size_t i = 0; i < sorted_rec.size();) {
            const int32_t tok = sorted_rec[i];
            uint32_t cnt = 1u;
            while (i + cnt < sorted_rec.size() && sorted_rec[i + cnt] == tok) ++cnt;
            pen_ids.push_back(tok);
            pen_counts.push_back(cnt);
            i += cnt;
        }
        if (pen_ids.size() <= kMaxGpuPenUnique) {
            if (!pen_ids.empty()) {
                // Phase 13A: Use d_b_tmp8192_ (262,144 floats = 1 MiB, free before topk/argmax!) for up to 65,536 unique tokens.
                auto* d_pen_ids = reinterpret_cast<int32_t*>(d_b_tmp8192_);
                auto* d_pen_cnt = reinterpret_cast<uint32_t*>(d_b_tmp8192_ + kMaxGpuPenUnique);
                if (!cuda_copy_h2d_async(d_pen_ids, pen_ids.data(), pen_ids.size() * sizeof(int32_t), dev_.stream, err))
                    return false;
                if (!cuda_copy_h2d_async(d_pen_cnt, pen_counts.data(), pen_counts.size() * sizeof(uint32_t), dev_.stream, err))
                    return false;
                if (!kernels::apply_repetition_penalty_batch(
                        d_logits_, 1u, S::kVocabSize, d_pen_ids, d_pen_cnt, static_cast<uint32_t>(pen_ids.size()),
                        nullptr, 0u, params.repetition_penalty, dev_.stream, err)) {
                    return false;
                }
            }
            gpu_rep_pen_applied = true;
        }
    }

    if (grammar_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         dev_.stream, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), dev_.stream, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), dev_.stream, err)) return false;
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (grammar->is_token_allowed(grammar->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = grammar->select_best_allowed_full_vocab(h_logits_.data(), S::kVocabSize);
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(seq_.pos), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (tc_active) {
        constexpr uint32_t kGramTopK = 64u;
        const uint32_t eff_k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                                   ? std::min<uint32_t>(static_cast<uint32_t>(params.top_k), kGramTopK)
                                   : kGramTopK;
        std::vector<std::pair<float, int32_t>> allowed;
        if (!has_rep_pen || gpu_rep_pen_applied) {
            auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
            auto* d_tk_vals = d_b_tmp4096_ + kGramTopK;
            if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, kGramTopK, d_b_tmp8192_, d_tk_ids, d_tk_vals,
                                         dev_.stream, err)) {
                return false;
            }
            int32_t h_ids[kGramTopK]{};
            float h_vals[kGramTopK]{};
            if (!cuda_copy_d2h_async(h_ids, d_tk_ids, kGramTopK * sizeof(int32_t), dev_.stream, err)) return false;
            if (!cuda_copy_d2h_async(h_vals, d_tk_vals, kGramTopK * sizeof(float), dev_.stream, err)) return false;
            if (!cuda_stream_sync(dev_.stream, err)) return false;
            for (uint32_t i = 0u; i < kGramTopK; ++i) {
                if (tool_choice->is_token_allowed(tool_choice->state(), h_ids[i])) {
                    allowed.emplace_back(h_vals[i], h_ids[i]);
                    if (params.temperature <= 0.0f) {
                        out_token = h_ids[i];
                        return true;
                    }
                }
            }
        }
        if (allowed.empty()) {
            if (!copy_logits_to_host(h_logits_, err)) return false;
            if (has_rep_pen && !gpu_rep_pen_applied) {
                const float rp = params.repetition_penalty;
                for (int32_t t : recent_tokens) {
                    if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                        float& v = h_logits_[t];
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                }
            }
            out_token = tool_choice->select_best_allowed_full_vocab_state(
                tool_choice->state(), h_logits_.data(), S::kVocabSize);
            if (out_token < 0) out_token = S::kEosTokenId;
            return true;
        }
        const uint32_t lim = std::min<uint32_t>(static_cast<uint32_t>(allowed.size()), eff_k);
        const float inv_t = 1.0f / params.temperature;
        const float max_l = allowed[0].first;
        float probs[kGramTopK]{};
        float sum = 0.0f;
        for (uint32_t i = 0u; i < lim; ++i) {
            probs[i] = std::exp((allowed[i].first - max_l) * inv_t);
            sum += probs[i];
        }
        for (uint32_t i = 0u; i < lim; ++i) probs[i] /= sum;
        uint32_t cut = lim;
        if (params.top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < lim; ++i) {
                cum += probs[i];
                if (cum >= params.top_p) { cut = i + 1u; break; }
            }
        }
        float norm_sum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) norm_sum += probs[i];
        float r = ops::philox_u01(params.seed, static_cast<uint32_t>(seq_.pos), ops::kPhiloxSample) * norm_sum;
        for (uint32_t i = 0u; i < cut; ++i) {
            r -= probs[i];
            if (r <= 0.0f) {
                out_token = allowed[i].second;
                return true;
            }
        }
        out_token = allowed[cut - 1u].second;
        return true;
    }

    if (params.temperature <= 0.0f && (!has_rep_pen || gpu_rep_pen_applied)) {
        if (!kernels::argmax_batch_f32(d_logits_, 1u, S::kVocabSize, d_b_tmp8192_, d_argmax_id_, dev_.stream, err)) return false;
        if (!cuda_copy_d2h_async(h_argmax_id_, d_argmax_id_, sizeof(int32_t), dev_.stream, err)) return false;
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        out_token = *h_argmax_id_;
        return true;
    }

    const uint32_t k = (params.top_k > 0 && static_cast<uint32_t>(params.top_k) < S::kVocabSize)
                           ? static_cast<uint32_t>(params.top_k)
                           : 64u;
    std::vector<std::pair<float, int32_t>> top;
    if (params.temperature > 0.0f && (!has_rep_pen || gpu_rep_pen_applied) && k <= 64u) {
        auto* d_tk_ids = reinterpret_cast<int32_t*>(d_b_tmp4096_);
        auto* d_tk_vals = d_b_tmp4096_ + k;
        if (!kernels::topk_batch_f32(d_logits_, 1u, S::kVocabSize, k, d_b_tmp8192_, d_tk_ids, d_tk_vals, dev_.stream, err))
            return false;
        std::vector<int32_t> h_ids(k);
        std::vector<float> h_vals(k);
        if (!cuda_copy_d2h_async(h_ids.data(), d_tk_ids, k * sizeof(int32_t), dev_.stream, err)) return false;
        if (!cuda_copy_d2h_async(h_vals.data(), d_tk_vals, k * sizeof(float), dev_.stream, err)) return false;
        if (!cuda_stream_sync(dev_.stream, err)) return false;
        top.resize(k);
        for (uint32_t i = 0; i < k; ++i) top[i] = {h_vals[i], h_ids[i]};
    } else {
        if (!copy_logits_to_host(h_logits_, err)) return false;

        if (has_rep_pen && !gpu_rep_pen_applied) {
            const float rp = params.repetition_penalty;
            for (int32_t t : recent_tokens) {
                if (t >= 0 && static_cast<uint32_t>(t) < S::kVocabSize) {
                    float& v = h_logits_[t];
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
            }
        }

        if (params.temperature <= 0.0f) {
            out_token = static_cast<int32_t>(
                std::max_element(h_logits_.begin(), h_logits_.end()) - h_logits_.begin());
            return true;
        }

        top.reserve(S::kVocabSize);
        for (uint32_t i = 0; i < S::kVocabSize; ++i) top.emplace_back(h_logits_[i], static_cast<int32_t>(i));
        std::nth_element(top.begin(), top.begin() + k, top.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        top.resize(k);
        std::sort(top.begin(), top.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    const float inv_t = 1.0f / params.temperature;
    const float max_l = top[0].first;
    std::vector<float> probs(k);
    float sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((top[i].first - max_l) * inv_t);
        sum += probs[i];
    }
    for (float& p : probs) p /= sum;

    // Top-p nucleus cutoff
    uint32_t cut = k;
    if (params.top_p < 1.0f) {
        float cum = 0.0f;
        for (uint32_t i = 0; i < k; ++i) {
            cum += probs[i];
            if (cum >= params.top_p) {
                cut = i + 1;
                break;
            }
        }
    }

    float norm_sum = 0.0f;
    for (uint32_t i = 0; i < cut; ++i) norm_sum += probs[i];
    float r = ops::philox_u01(params.seed, static_cast<uint32_t>(seq_.pos), ops::kPhiloxSample) * norm_sum;
    for (uint32_t i = 0; i < cut; ++i) {
        r -= probs[i];
        if (r <= 0.0f) {
            out_token = top[i].second;
            return true;
        }
    }
    out_token = top[cut - 1].second;
    return true;
}


}  // namespace extensa::models::qwen4_moe
