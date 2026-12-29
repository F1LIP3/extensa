#pragma once

#include "extensa/kit/spec_cost.hpp"
#include "extensa/kit/spec_lookup.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace extensa::models::mistral5 {

enum class MtpStepMode : uint8_t { KeysOnly, FullDraft };

struct MtpBf16KvRow {
    std::array<uint16_t, 256> k{};
    std::array<uint16_t, 256> v{};
};

struct MtpIndexerKRow {
    std::array<uint8_t, 128> k_e4m3{};
    float scale{1.0f};
};

struct MtpKvRow {
    MtpBf16KvRow kv;
    MtpIndexerKRow indexer_k;
};
static_assert(sizeof(MtpBf16KvRow) == 1024);
static_assert(sizeof(MtpIndexerKRow) == 132);

// RMSNorm and the input projection use FP64 accumulation as a CPU reference.
bool mtp_concat_norm_cpu(std::span<const float> embed,
                         std::span<const float> hidden,
                         std::span<const float> norm_e,
                         std::span<const float> norm_h,
                         float eps,
                         std::vector<float>& concat,
                         std::string& err);

struct MtpReferenceInput {
    std::span<const float> embed;
    std::span<const float> hidden;
    std::span<const float> norm_e;
    std::span<const float> norm_h;
    std::span<const float> mtp_linear;  // [dim, 2 * dim], row-major
    std::span<const float> attention_norm;
    std::span<const float> dsa_wk;      // [256, dim], row-major
    std::span<const float> dsa_wv;      // [256, dim], row-major
    std::span<const float> indexer_wk;  // [128, dim], row-major
    std::span<const float> indexer_norm_weight;
    std::span<const float> indexer_norm_bias;
    float norm_eps{1e-5f};
    float indexer_eps{1e-6f};
    uint64_t position{0};
};

struct MtpPostOps {
    std::function<bool(std::span<const float>, std::string&)> attention_and_wo;
    std::function<bool(std::span<const float>, std::string&)> moe;
    std::function<bool(std::span<const float>, std::string&)> lm_head;
};

struct MtpReferenceResult {
    std::vector<float> x_mtp;
    MtpKvRow kv_row;
    bool attention_and_wo_ran{false};
    bool moe_ran{false};
    bool lm_head_ran{false};
};

class Mistral5MtpDrafter {
public:
    static uint32_t default_depth_for_vram(uint64_t vram_bytes);

    bool set_max_depth(uint32_t depth, std::string& err);
    uint32_t max_depth() const { return max_depth_; }
    bool set_min_draft_prob(float probability, std::string& err);
    float min_draft_prob() const { return min_draft_prob_; }
    bool should_continue(float max_prob) const;
    uint32_t accepted_confident_drafts(std::span<const float> max_probs) const;

    uint64_t kv_len() const { return kv_rows_.size(); }
    const std::vector<MtpKvRow>& kv_rows() const { return kv_rows_; }
    bool append_kv(uint64_t position, const MtpKvRow& row, std::string& err);
    bool rollback_kv(uint64_t new_len, std::string& err);
    void clear_kv() { kv_rows_.clear(); }

    // Both modes execute mtp_linear and append DSA K/V plus indexer K. FullDraft then invokes
    // attention/wo, MoE and lm_head hooks; KeysOnly deliberately never invokes those consumers.
    bool single_step_reference(const MtpReferenceInput& input,
                               MtpStepMode mode,
                               MtpReferenceResult& result,
                               std::string& err,
                               const MtpPostOps& post_ops = {});

private:
    uint32_t max_depth_{2};
    float min_draft_prob_{0.0f};
    std::vector<MtpKvRow> kv_rows_;
};

using ::extensa::kit::MtpSpecCost;
using ::extensa::kit::MtpSpecCostModel;
using ::extensa::kit::SuffixDrafter;

}  // namespace extensa::models::mistral5
