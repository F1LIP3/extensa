#pragma once

#include <cstdint>

namespace extensa::models::qwen4_moe {

struct DraftPosDist {
    static constexpr uint32_t kMaxK = 64u;
    int32_t ids[kMaxK]{};
    float probs[kMaxK]{};
    int32_t raw_ids[kMaxK]{};
    float raw_scores[kMaxK]{};
    uint32_t count{0};
    uint32_t raw_count{0};
    float entropy{0.0f};
    uint32_t pad{0};
};

struct alignas(16) DraftStochParams {
    uint64_t seed{42ull};
    int32_t base_pos{0};
    float target_temp{0.7f};
    float top_p{0.95f};
    uint32_t eff_k{40u};
    float rep_penalty{1.0f};
    uint32_t n_pen{0u};
    float beta_low_h{0.75f};
    float beta_high_h{0.85f};
    float fixed_mult{0.0f};       // > 0 overrides adaptive beta_low_h/beta_high_h
    float beta_low_h_p1{0.75f};   // B1: separate p >= 1 low-entropy multiplier
    float beta_high_h_p1{0.85f};  // B1: separate p >= 1 high-entropy multiplier
    uint32_t flags{0u};           // bit 0: kcand32 (retired), bit 1: tree_mode, bit 2: legacy_noncausal_out_probs,
                                  // bits 3..5: retired (p0_kcand40, slot_shaping, online_spec_bias); keep 64B layout
    float top_p_p0_high_h{0.0f};  // > 0 overrides top_p specifically on p=0 high-entropy (H >= 1.2)
    uint32_t eff_k_p0{0u};        // reserved (formerly p0_kcand40 support); keeps 64B layout
};
static_assert(sizeof(DraftStochParams) == 64u, "DraftStochParams must remain 64 bytes");

// Device metadata for graph-fused commit+draft (zero loose commit launches).
struct alignas(16) DFlashCommitMeta {
    uint32_t count{0u};
    int32_t pos0{0};
    uint64_t path_packed{0ull};
    uint32_t branch_b_start{0u};
    uint32_t pad[3]{};
};

}  // namespace extensa::models::qwen4_moe
