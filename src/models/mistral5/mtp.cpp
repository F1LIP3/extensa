#include "extensa/models/mistral5/mtp.hpp"

#include "extensa/models/mistral5/weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace extensa::models::mistral5 {
namespace {

bool valid_projection(std::span<const float> weight, size_t rows, size_t cols) {
    return rows == 0 || (cols <= std::numeric_limits<size_t>::max() / rows && weight.size() == rows * cols);
}

uint16_t f32_to_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if ((bits & 0x007fffffu) != 0u) bits |= 0x00400000u;
        return static_cast<uint16_t>(bits >> 16);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

bool rms_norm(std::span<const float> input,
              std::span<const float> weight,
              float eps,
              std::vector<float>& output,
              std::string& err) {
    if (input.empty() || input.size() != weight.size() || !(eps > 0.0f) || !std::isfinite(eps)) {
        err = "MTP RMSNorm has invalid dimensions or epsilon";
        return false;
    }
    double squares = 0.0;
    for (float value : input) {
        if (!std::isfinite(value)) {
            err = "MTP RMSNorm input contains a non-finite value";
            return false;
        }
        squares += static_cast<double>(value) * value;
    }
    const double scale = 1.0 / std::sqrt(squares / input.size() + static_cast<double>(eps));
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = static_cast<float>(static_cast<double>(input[i]) * scale * weight[i]);
    }
    return true;
}

void linear_f32(std::span<const float> weight,
                std::span<const float> input,
                size_t rows,
                std::vector<float>& output) {
    output.resize(rows);
    for (size_t row = 0; row < rows; ++row) {
        double sum = 0.0;
        const float* w = weight.data() + row * input.size();
        for (size_t col = 0; col < input.size(); ++col) sum += static_cast<double>(w[col]) * input[col];
        output[row] = static_cast<float>(sum);
    }
}

float upward_pow2_scale(float amax, float floor) {
    const float ratio = std::max(amax, floor) * (1.0f / 448.0f);
    const uint32_t bits = std::bit_cast<uint32_t>(ratio);
    const uint32_t exponent = std::clamp((bits + 0x007fffffu) >> 23, 1u, 253u);
    return std::bit_cast<float>((exponent << 23));
}

bool layer_norm(std::span<const float> input,
                std::span<const float> weight,
                std::span<const float> bias,
                float eps,
                std::vector<float>& output,
                std::string& err) {
    if (input.empty() || input.size() != weight.size() || input.size() != bias.size() ||
        !(eps > 0.0f) || !std::isfinite(eps)) {
        err = "MTP indexer LayerNorm has invalid dimensions or epsilon";
        return false;
    }
    double mean = 0.0;
    for (float value : input) {
        if (!std::isfinite(value)) {
            err = "MTP indexer LayerNorm input contains a non-finite value";
            return false;
        }
        mean += value;
    }
    mean /= input.size();
    double variance = 0.0;
    for (float value : input) {
        const double centered = value - mean;
        variance += centered * centered;
    }
    variance /= input.size();
    const double scale = 1.0 / std::sqrt(variance + static_cast<double>(eps));
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        output[i] = static_cast<float>((input[i] - mean) * scale * weight[i] + bias[i]);
    }
    return true;
}

}  // namespace

bool mtp_concat_norm_cpu(std::span<const float> embed,
                        std::span<const float> hidden,
                        std::span<const float> norm_e,
                        std::span<const float> norm_h,
                        float eps,
                        std::vector<float>& concat,
                        std::string& err) {
    if (embed.empty() || embed.size() != hidden.size() || embed.size() != norm_e.size() ||
        embed.size() != norm_h.size()) {
        err = "MTP concat inputs and norm weights must have the same non-zero dimension";
        return false;
    }
    std::vector<float> normalized_embed;
    std::vector<float> normalized_hidden;
    if (!rms_norm(embed, norm_e, eps, normalized_embed, err) ||
        !rms_norm(hidden, norm_h, eps, normalized_hidden, err)) {
        return false;
    }
    concat.clear();
    concat.reserve(embed.size() * 2);
    concat.insert(concat.end(), normalized_embed.begin(), normalized_embed.end());
    concat.insert(concat.end(), normalized_hidden.begin(), normalized_hidden.end());
    return true;
}

uint32_t Mistral5MtpDrafter::default_depth_for_vram(uint64_t vram_bytes) {
    constexpr uint64_t kTwelveGiB = 12ull << 30;
    constexpr uint64_t kTwentyFourGiB = 24ull << 30;
    if (vram_bytes <= kTwelveGiB) return 0u;
    return vram_bytes >= kTwentyFourGiB ? 3u : 2u;
}

bool Mistral5MtpDrafter::set_max_depth(uint32_t depth, std::string& err) {
    if (depth < 1 || depth > 3) {
        err = "MTP draft depth must be in [1, 3]";
        return false;
    }
    max_depth_ = depth;
    return true;
}

bool Mistral5MtpDrafter::set_min_draft_prob(float probability, std::string& err) {
    if (!std::isfinite(probability) || probability < 0.0f || probability > 1.0f) {
        err = "MTP minimum draft probability must be finite and in [0, 1]";
        return false;
    }
    min_draft_prob_ = probability;
    return true;
}

bool Mistral5MtpDrafter::should_continue(float max_prob) const {
    return std::isfinite(max_prob) && max_prob >= min_draft_prob_;
}

uint32_t Mistral5MtpDrafter::accepted_confident_drafts(std::span<const float> max_probs) const {
    const size_t limit = std::min(max_probs.size(), static_cast<size_t>(max_depth_));
    size_t count = 0;
    while (count < limit && should_continue(max_probs[count])) ++count;
    return static_cast<uint32_t>(count);
}

bool Mistral5MtpDrafter::append_kv(uint64_t position, const MtpKvRow& row, std::string& err) {
    if (position != kv_rows_.size()) {
        err = "MTP KV append position must equal the current contiguous cache length";
        return false;
    }
    kv_rows_.push_back(row);
    return true;
}

bool Mistral5MtpDrafter::rollback_kv(uint64_t new_len, std::string& err) {
    if (new_len > kv_rows_.size()) {
        err = "MTP KV rollback length exceeds the current cache length";
        return false;
    }
    kv_rows_.resize(static_cast<size_t>(new_len));
    return true;
}

bool Mistral5MtpDrafter::single_step_reference(const MtpReferenceInput& in,
                                               MtpStepMode mode,
                                               MtpReferenceResult& result,
                                               std::string& err,
                                               const MtpPostOps& post_ops) {
    const size_t dim = in.embed.size();
    if (dim == 0 || in.hidden.size() != dim || in.norm_e.size() != dim || in.norm_h.size() != dim ||
        in.attention_norm.size() != dim || !valid_projection(in.mtp_linear, dim, 2 * dim) ||
        !valid_projection(in.dsa_wk, 256, dim) || !valid_projection(in.dsa_wv, 256, dim) ||
        !valid_projection(in.indexer_wk, 128, dim) || in.indexer_norm_weight.size() != 128 ||
        in.indexer_norm_bias.size() != 128) {
        err = "MTP reference input has inconsistent projection dimensions";
        return false;
    }
    if (in.position != kv_rows_.size()) {
        err = "MTP reference step position does not match the KV cursor";
        return false;
    }

    std::vector<float> concat;
    if (!mtp_concat_norm_cpu(in.embed, in.hidden, in.norm_e, in.norm_h, in.norm_eps, concat, err)) return false;
    MtpReferenceResult next;
    linear_f32(in.mtp_linear, concat, dim, next.x_mtp);

    std::vector<float> normalized;
    if (!rms_norm(next.x_mtp, in.attention_norm, in.norm_eps, normalized, err)) return false;
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> idx_raw;
    linear_f32(in.dsa_wk, normalized, 256, k);
    linear_f32(in.dsa_wv, normalized, 256, v);
    linear_f32(in.indexer_wk, normalized, 128, idx_raw);

    for (size_t i = 0; i < 256; ++i) {
        next.kv_row.kv.k[i] = f32_to_bf16(k[i]);
        next.kv_row.kv.v[i] = f32_to_bf16(v[i]);
    }
    std::vector<float> normalized_indexer;
    if (!layer_norm(idx_raw, in.indexer_norm_weight, in.indexer_norm_bias,
                    in.indexer_eps, normalized_indexer, err)) {
        return false;
    }
    float amax = 0.0f;
    for (float value : normalized_indexer) amax = std::max(amax, std::fabs(value));
    next.kv_row.indexer_k.scale = upward_pow2_scale(amax, 1e-10f);
    for (size_t i = 0; i < 128; ++i) {
        next.kv_row.indexer_k.k_e4m3[i] =
            f32_to_e4m3(normalized_indexer[i] / next.kv_row.indexer_k.scale);
    }

    if (mode == MtpStepMode::FullDraft) {
        if (!post_ops.attention_and_wo || !post_ops.moe || !post_ops.lm_head) {
            err = "FullDraft requires attention/wo, MoE and lm_head callbacks";
            return false;
        }
        if (!post_ops.attention_and_wo(next.x_mtp, err)) return false;
        next.attention_and_wo_ran = true;
        if (!post_ops.moe(next.x_mtp, err)) return false;
        next.moe_ran = true;
        if (!post_ops.lm_head(next.x_mtp, err)) return false;
        next.lm_head_ran = true;
    }
    if (!append_kv(in.position, next.kv_row, err)) return false;
    result = std::move(next);
    return true;
}

namespace {
uint64_t gram_key(const int32_t* last) {
    uint64_t h = 0;
    for (uint32_t j = 0; j < SuffixDrafter::kGram; ++j) h = (h ^ uint32_t(last[-int(j)])) * 0x9e3779b97f4a7c15ull;
    return h ^ (h >> 32);
}
}  // namespace

void SuffixDrafter::clear() {
    next_.clear();
    indexed_ = 0;
    min_match_ = kGram;
}

uint32_t SuffixDrafter::draft(std::span<const int32_t> history, int32_t anchor, std::span<int32_t> out) {
    const size_t n = history.size();
    // Index every gram that already has a successor, which may be the anchor.
    for (indexed_ = std::max<size_t>(indexed_, kGram - 1); indexed_ < n; ++indexed_)
        next_[gram_key(&history[indexed_])] = uint32_t(indexed_ + 1);
    if (n + 1 < kGram || out.empty()) return 0;
    auto at = [&](size_t j) { return j < n ? history[j] : anchor; };
    int32_t tail[kGram];
    for (uint32_t j = 0; j < kGram; ++j) tail[j] = at(n + 1 - kGram + j);
    const auto it = next_.find(gram_key(tail + kGram - 1));
    if (it == next_.end()) return 0;
    const size_t next = it->second;
    // The key is a hash, so count the real match.
    uint32_t match = 0;
    while (match < 32 && match < next && at(next - 1 - match) == at(n - match)) ++match;
    if (match < min_match_) return 0;
    const size_t count = std::min<size_t>(out.size(), n + 1 - next);
    for (size_t j = 0; j < count; ++j) out[j] = at(next + j);
    return uint32_t(count);
}

void SuffixDrafter::report(uint32_t drafted, uint32_t accepted) {
    if (accepted == drafted)
        min_match_ = kGram;
    else if (2 * accepted < drafted)
        min_match_ = std::min(2 * min_match_, 16u);
    else if (min_match_ > kGram)
        min_match_ = std::max(kGram, min_match_ - 2u);
}

uint64_t MtpSpecCostModel::cold_expert_union(uint32_t depth,
                                             uint32_t experts,
                                             uint32_t top_k,
                                             uint32_t moe_layers) {
    const uint64_t touched = std::min<uint64_t>(experts, static_cast<uint64_t>(top_k) * depth);
    return static_cast<uint64_t>(moe_layers) * touched;
}

double MtpSpecCostModel::expected_speedup(uint32_t depth,
                                          double expected_accepted_tokens,
                                          const MtpSpecCost& cost) {
    if (depth == 0 || !std::isfinite(expected_accepted_tokens) || expected_accepted_tokens <= 0.0 ||
        !std::isfinite(cost.target_token_ms) || !std::isfinite(cost.draft_token_ms) ||
        !std::isfinite(cost.verify_ms) || !std::isfinite(cost.miss_per_expert_ms) ||
        !std::isfinite(cost.commit_ms) || cost.target_token_ms <= 0.0 || cost.draft_token_ms < 0.0 ||
        cost.verify_ms < 0.0 || cost.miss_per_expert_ms < 0.0 || cost.commit_ms < 0.0) {
        return 0.0;
    }
    const double saved_ms = expected_accepted_tokens * cost.target_token_ms;
    const double overhead_ms = depth * cost.draft_token_ms + cost.verify_ms +
                               cold_expert_union(depth, cost.experts, cost.top_k, cost.moe_layers) *
                                   cost.miss_per_expert_ms +
                               cost.commit_ms;
    if (!(overhead_ms > 0.0)) return 0.0;
    return saved_ms / overhead_ms;
}

uint32_t MtpSpecCostModel::recommend_depth(uint32_t max_depth,
                                           std::span<const double> expected_accepted_tokens_by_depth,
                                           const MtpSpecCost& cost) {
    max_depth = std::min<uint32_t>(max_depth, 3);
    max_depth = std::min<uint32_t>(max_depth,
                                   expected_accepted_tokens_by_depth.empty()
                                       ? 0u
                                       : static_cast<uint32_t>(expected_accepted_tokens_by_depth.size() - 1));
    for (uint32_t depth = max_depth; depth > 0; --depth) {
        if (expected_speedup(depth, expected_accepted_tokens_by_depth[depth], cost) >= 1.0) return depth;
    }
    return 0;
}

}  // namespace extensa::models::mistral5
