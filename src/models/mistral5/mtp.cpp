#include "extensa/models/mistral5/mtp.hpp"

#include "extensa/core/runtime_config.hpp"
#include "extensa/models/mistral5/weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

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

uint32_t Mistral5MtpDrafter::default_depth_for_vram_hot_k(uint64_t vram_bytes, bool hot_k_quantized) {
    if (!hot_k_quantized) return default_depth_for_vram(vram_bytes);
    constexpr uint64_t kTenGiB = 10ull << 30;
    constexpr uint64_t kTwentyFourGiB = 24ull << 30;
    if (vram_bytes == 0ull) return 0u;
    if (vram_bytes <= kTenGiB) return 1u;       // 8 GB: Q2-64/128 (190-298 MiB), B=2 default
    if (vram_bytes < kTwentyFourGiB) return 2u; // 12-16 GB: Q2-128/192 (298-406 MiB), K=2
    return 3u;                                  // 24-32 GB: Q2-192 (406 MiB), K=3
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

// ---------------------------------------------------------------------------
// Quantized Hot-K MTP Experts (Q2_32 / Q3_32) & Bounded 32K FP8 MTP KV Ring
// ---------------------------------------------------------------------------

namespace {

constexpr uint32_t kMtpScaleBase = (127u - 23u) << 3;  // byte 0 = 2^-23, 255 = 1.875 * 2^8

inline float decode_mtp_e5m3_scale(uint8_t q) {
    const uint32_t bits = (static_cast<uint32_t>(q) + kMtpScaleBase) << 20;
    return std::bit_cast<float>(bits);
}

inline uint64_t align_up_256(uint64_t bytes) {
    return (bytes + 255ull) & ~255ull;
}

constexpr float kE2m1Table[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float clamped_relu2_host(float v, float clamp_scale) {
    if (!(v > 0.0f)) return 0.0f;
    const float c = (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(v / clamp_scale)) : v;
    return (c > 0.0f) ? (c * c) : 0.0f;
}

void unpack_mxfp4_matrix_f32(const uint8_t* data,
                             const uint8_t* scales,
                             uint32_t rows,
                             uint32_t cols,
                             std::vector<float>& out) {
    out.resize(static_cast<size_t>(rows) * cols);
    const uint32_t groups_per_row = cols >> 5;
    const uint32_t bytes_per_row = cols >> 1;
    for (uint32_t r = 0u; r < rows; ++r) {
        const uint8_t* drow = data + static_cast<size_t>(r) * bytes_per_row;
        const uint8_t* srow = scales + static_cast<size_t>(r) * groups_per_row;
        float* orow = out.data() + static_cast<size_t>(r) * cols;
        for (uint32_t g = 0u; g < groups_per_row; ++g) {
            const float sc = ue8m0_to_f32(srow[g]);
            const uint8_t* gp = drow + static_cast<size_t>(g) * 16u;
            float* op = orow + static_cast<size_t>(g) * 32u;
            for (uint32_t i = 0u; i < 16u; ++i) {
                const uint8_t b = gp[i];
                op[2u * i] = kE2m1Table[b & 0xFu] * sc;
                op[2u * i + 1u] = kE2m1Table[b >> 4] * sc;
            }
        }
    }
}

}  // namespace

const std::array<uint16_t, 512> kMtpHotExpertOrder = {
    438, 224, 288, 271, 482, 358, 213, 353, 443, 110, 141,   4, 275, 172, 287, 102,
    365, 474, 266,  66, 461, 436,  44, 458, 221, 183, 405, 187, 137, 209, 423, 217,
    152, 442, 311, 459, 478, 100, 106, 490, 504, 234, 122, 470, 483,  86, 246,  73,
    210, 500, 456, 473, 416,  36, 325, 233, 204, 354, 489, 310, 382, 326, 111, 393,
     18,  60,  13, 151, 296, 272,  12,  43, 492, 252, 274, 481, 496, 323,   9,   5,
    429, 370, 131, 263,  70, 337, 145, 218, 426, 411, 247, 254, 329, 215, 445, 333,
    180, 133,  83, 269, 132,  63, 289, 488, 202, 453, 340, 130, 295, 140, 313, 175,
    182, 195,  57, 113, 366,  72, 179, 510, 348,  98, 447, 336, 268, 267, 261,  87,
    509, 114, 129,  74, 181, 434, 464,  45, 425, 297, 403, 107, 101, 317, 356, 439,
    173, 506, 371, 298, 412, 331, 241, 367,  23, 154, 294, 198,  30, 245, 239, 400,
    372,  77, 121,  54, 307,   7, 379, 495, 498,  17, 467, 253, 332, 199,  26, 324,
    330, 259, 385, 339, 150, 251, 361, 177, 299, 165, 231, 346, 463, 511, 377, 216,
     48, 192, 126, 355,  82, 211, 143, 157, 194,   2, 368,  80,  51,  62, 502,  67,
    444, 117, 167,  24, 112, 148, 381,  47, 301,  15,  46,  84, 320, 363,  79, 116,
    264, 327, 302, 155,   1,  20, 450, 258, 283,  89, 457, 104, 472, 350, 413, 161,
    448, 178,  94,  34, 278,  32, 404, 460,  50,  69,  99, 184, 270, 300, 466,  42,
    207, 352,  35, 419,  37, 383, 312, 494, 394, 305, 118, 373, 108, 282, 134, 319,
    142, 359, 291, 428, 406, 189,   0, 389, 260, 399,  16, 321, 343, 335, 391, 454,
    206,  49, 123, 475, 303, 503, 345, 201,  19, 427,  65, 292,  14,  92, 499, 219,
    375, 424, 387, 135, 455, 431,  81, 171, 314, 193, 146,   6, 395, 244, 357, 421,
    285, 191, 430,  31, 158,  38,  96,  95, 486, 229, 477, 286, 380, 304,  40, 170,
    214, 415, 410, 468, 465, 309, 168, 225,  55, 237, 124, 306, 440, 402, 469, 290,
     90, 256, 328, 109, 276, 220, 174, 401, 125, 398, 138, 190, 223, 128,  29, 479,
    338,  93, 476,  10, 408, 378, 160,  78,  27,  56, 156, 334, 284, 449, 115, 396,
     25, 205, 497, 273, 255, 505, 407,  41, 501, 417, 188,  76, 349, 351, 159,  11,
    149, 507,  59, 342, 322,  22, 318, 153, 308, 384, 435, 103, 197, 484,  68, 200,
    265, 277, 487,  85,  91, 491, 250, 147, 485, 162, 471, 127, 240, 293, 228, 409,
    508, 236, 169, 230, 166, 119,  61, 422, 105, 437, 249,  75, 232, 235,  88, 185,
     21, 281, 248, 364, 480, 257, 315, 451, 344,  58, 242, 243, 360, 392, 390, 222,
    203, 452, 433,  39,  64, 347, 196, 120, 462, 446, 374, 238, 376,  53, 388,  71,
    136, 493,  52,  28, 369, 208, 279, 397, 226, 414, 418, 186, 441, 144, 280, 432,
    164, 420, 176, 163,   3,   8,  33,  97, 139, 212, 227, 262, 316, 341, 362, 386,
};

MtpFp8KvRingPlan MtpFp8KvRingPlan::for_context(uint32_t max_ctx_tokens) {
    MtpFp8KvRingPlan p{};
    p.capacity_tokens = std::min<uint32_t>(max_ctx_tokens, kMaxRingTokens);
    p.kv_bytes = static_cast<uint64_t>(p.capacity_tokens) * kFp8KvRowBytes;
    p.indexer_bytes = static_cast<uint64_t>(p.capacity_tokens) * kIndexerKRowBytes;
    p.total_bytes = p.kv_bytes + p.indexer_bytes;
    return p;
}

uint64_t MtpHotExpertPolicy::q2_matrix_bytes(uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u) return 0ull;
    const uint64_t nb = static_cast<uint64_t>(rows) * (cols >> 5);
    return nb * 9ull;  // 8 B (sign + mag) + 1 B (E5M3 scale) per 32 weights
}

uint64_t MtpHotExpertPolicy::q3_matrix_bytes(uint32_t rows, uint32_t cols) {
    if (rows == 0u || cols == 0u || (cols & 31u) != 0u) return 0ull;
    const uint64_t nb = static_cast<uint64_t>(rows) * (cols >> 5);
    return nb * 13ull;  // 12 B (sign + mag_lo + mag_hi) + 1 B (E5M3 scale) per 32 weights
}

uint64_t MtpHotExpertPolicy::expert_record_bytes(MtpExpertQuantFormat fmt, uint32_t latent_dim, uint32_t inter_dim) {
    if (fmt == MtpExpertQuantFormat::Q2_32) {
        return align_up_256(q2_matrix_bytes(inter_dim, latent_dim) + q2_matrix_bytes(latent_dim, inter_dim));
    }
    if (fmt == MtpExpertQuantFormat::Q3_32) {
        return align_up_256(q3_matrix_bytes(inter_dim, latent_dim) + q3_matrix_bytes(latent_dim, inter_dim));
    }
    return ::extensa::ops::MxFp4ExpertLayout::packed(latent_dim, inter_dim).slot_bytes;
}

MtpHotExpertPlan MtpHotExpertPolicy::plan_for(uint64_t vram_bytes,
                                              uint32_t max_ctx_tokens,
                                              MtpExpertQuantFormat fmt,
                                              uint32_t hot_k_override,
                                              uint32_t num_experts,
                                              uint32_t latent_dim,
                                              uint32_t inter_dim) {
    MtpHotExpertPlan plan{};
    plan.format = fmt;
    plan.num_experts = num_experts;
    plan.kv_ring = MtpFp8KvRingPlan::for_context(max_ctx_tokens);
    plan.dense_vram_bytes = kNanoMtpDenseBytes;

    constexpr uint64_t kTenGiB = 10ull << 30;
    constexpr uint64_t kFourteenGiB = 14ull << 30;
    if (hot_k_override > 0u) {
        plan.hot_k = std::min<uint32_t>(hot_k_override, num_experts);
    } else if (fmt == MtpExpertQuantFormat::MxFp4) {
        plan.hot_k = num_experts;
    } else if (vram_bytes <= kTenGiB) {
        plan.hot_k = std::min<uint32_t>((fmt == MtpExpertQuantFormat::Q3_32) ? 64u : 64u, num_experts);
    } else if (vram_bytes <= kFourteenGiB) {
        plan.hot_k = std::min<uint32_t>((fmt == MtpExpertQuantFormat::Q3_32) ? 96u : 128u, num_experts);
    } else {
        plan.hot_k = std::min<uint32_t>((fmt == MtpExpertQuantFormat::Q3_32) ? 128u : 192u, num_experts);
    }

    const bool is_quant = (fmt != MtpExpertQuantFormat::MxFp4);
    plan.default_depth = Mistral5MtpDrafter::default_depth_for_vram_hot_k(vram_bytes, is_quant);
    plan.expert_record_bytes = expert_record_bytes(fmt, latent_dim, inter_dim);
    plan.experts_vram_bytes = plan.expert_record_bytes * static_cast<uint64_t>(plan.hot_k);
    plan.total_mtp_vram_bytes = plan.dense_vram_bytes + plan.experts_vram_bytes + plan.kv_ring.total_bytes;

    const uint64_t trunk_slot_bytes = ::extensa::ops::MxFp4ExpertLayout::packed(latent_dim, inter_dim).slot_bytes;
    const uint64_t legacy_bf16_kv_bytes =
        static_cast<uint64_t>(max_ctx_tokens) * (sizeof(MtpBf16KvRow) + sizeof(MtpIndexerKRow));
    const uint64_t legacy_total =
        plan.dense_vram_bytes + trunk_slot_bytes * static_cast<uint64_t>(num_experts) + legacy_bf16_kv_bytes;
    if (legacy_total > plan.total_mtp_vram_bytes) {
        plan.freed_bytes_vs_full_mxfp4 = legacy_total - plan.total_mtp_vram_bytes;
        plan.freed_trunk_slots = trunk_slot_bytes > 0ull
            ? static_cast<uint32_t>(plan.freed_bytes_vs_full_mxfp4 / trunk_slot_bytes)
            : 0u;
    }
    return plan;
}

MtpHotExpertPlan MtpHotExpertPolicy::resolve_from_env(uint64_t vram_bytes,
                                                      uint32_t max_ctx_tokens,
                                                      uint32_t num_experts,
                                                      uint32_t latent_dim,
                                                      uint32_t inter_dim) {
    const int64_t bits = extensa::env::parse_env_i64("EXTENSA_M5_MTP_EXPERT_BITS", 2, 2, 4, /*clamp=*/false);
    MtpExpertQuantFormat fmt = MtpExpertQuantFormat::Q2_32;
    if (bits == 3) fmt = MtpExpertQuantFormat::Q3_32;
    else if (bits == 4) fmt = MtpExpertQuantFormat::MxFp4;
    const uint32_t hot_k = static_cast<uint32_t>(
        extensa::env::parse_env_i64("EXTENSA_M5_MTP_HOT_K", 0, 0, static_cast<int64_t>(num_experts), /*clamp=*/true));
    return plan_for(vram_bytes, max_ctx_tokens, fmt, hot_k, num_experts, latent_dim, inter_dim);
}

std::vector<uint16_t> MtpHotExpertPolicy::select_hot_experts(uint32_t hot_k,
                                                             uint32_t num_experts,
                                                             std::span<const uint64_t> warm_counts) {
    const uint32_t k = std::min<uint32_t>(hot_k, num_experts);
    std::vector<uint16_t> order(num_experts);
    if (num_experts == kMtpHotExpertOrder.size()) {
        for (uint32_t i = 0u; i < num_experts; ++i) order[i] = kMtpHotExpertOrder[i];
    } else {
        std::iota(order.begin(), order.end(), static_cast<uint16_t>(0u));
    }
    if (!warm_counts.empty()) {
        std::vector<uint16_t> priority(num_experts, static_cast<uint16_t>(num_experts));
        for (uint32_t i = 0u; i < num_experts; ++i) {
            if (order[i] < num_experts) priority[order[i]] = static_cast<uint16_t>(i);
        }
        std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
            const uint64_t ca = (a < warm_counts.size()) ? warm_counts[a] : 0ull;
            const uint64_t cb = (b < warm_counts.size()) ? warm_counts[b] : 0ull;
            if (ca != cb) return ca > cb;
            return priority[a] < priority[b];
        });
    }
    order.resize(k);
    return order;
}

bool encode_mtp_q2_32(const float* weights, uint32_t rows, uint32_t cols, uint8_t* out, std::string& err) {
    if (!weights || !out || rows == 0u || cols < 32u || (cols & 31u) != 0u) {
        err = "encode_mtp_q2_32: invalid dimensions (cols must be a positive multiple of 32)";
        return false;
    }
    const size_t nb = static_cast<size_t>(rows) * (cols >> 5);
    uint8_t* scales = out + 8u * nb;
    const float* w = weights;
    for (size_t b = 0u; b < nb; ++b, w += 32u) {
        float a[32];
        float ss = 0.0f;
        for (int i = 0; i < 32; ++i) {
            a[i] = std::fabs(w[i]);
            ss += a[i] * a[i];
        }
        uint32_t sign_bits = 0u;
        uint32_t mag_bits = 0u;
        uint8_t q = 0u;
        if (ss > 0.0f) {
            const float lo = 0.27f * std::sqrt(ss * (1.0f / 32.0f));
            const uint32_t v = std::bit_cast<uint32_t>(lo);
            const int q0 = static_cast<int>(v >> 20) - static_cast<int>(kMtpScaleBase);
            float best_err = std::numeric_limits<float>::infinity();
            float best_unit = 0.0f;
            for (int step = 0; step < 12; ++step) {
                const int cand = std::clamp(q0 + step, 0, 255);
                const float d = decode_mtp_e5m3_scale(static_cast<uint8_t>(cand));
                float mse = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float e1 = a[i] - d;
                    const float e3 = a[i] - 3.0f * d;
                    mse += std::min(e1 * e1, e3 * e3);
                }
                if (mse < best_err) {
                    best_err = mse;
                    best_unit = d;
                    q = static_cast<uint8_t>(cand);
                }
            }
            for (int i = 0; i < 32; ++i) {
                if (std::signbit(w[i])) sign_bits |= (1u << i);
                if (a[i] > 2.0f * best_unit) mag_bits |= (1u << i);
            }
        }
        std::memcpy(out + 8u * b, &sign_bits, 4u);
        std::memcpy(out + 8u * b + 4u, &mag_bits, 4u);
        scales[b] = q;
    }
    return true;
}

bool decode_mtp_q2_32(const uint8_t* packed, uint32_t rows, uint32_t cols, float* out, std::string& err) {
    if (!packed || !out || rows == 0u || cols < 32u || (cols & 31u) != 0u) {
        err = "decode_mtp_q2_32: invalid dimensions";
        return false;
    }
    const size_t nb = static_cast<size_t>(rows) * (cols >> 5);
    const uint8_t* scales = packed + 8u * nb;
    for (size_t b = 0u; b < nb; ++b) {
        uint32_t sign_bits = 0u, mag_bits = 0u;
        std::memcpy(&sign_bits, packed + 8u * b, 4u);
        std::memcpy(&mag_bits, packed + 8u * b + 4u, 4u);
        const float sc = decode_mtp_e5m3_scale(scales[b]);
        float* dst = out + 32u * b;
        for (int i = 0; i < 32; ++i) {
            const float mag = ((mag_bits >> i) & 1u) ? 3.0f : 1.0f;
            const float sgn = ((sign_bits >> i) & 1u) ? -1.0f : 1.0f;
            dst[i] = (scales[b] == 0u && sign_bits == 0u && mag_bits == 0u) ? 0.0f : (sgn * mag * sc);
        }
    }
    return true;
}

bool encode_mtp_q3_32(const float* weights, uint32_t rows, uint32_t cols, uint8_t* out, std::string& err) {
    if (!weights || !out || rows == 0u || cols < 32u || (cols & 31u) != 0u) {
        err = "encode_mtp_q3_32: invalid dimensions (cols must be a positive multiple of 32)";
        return false;
    }
    const size_t nb = static_cast<size_t>(rows) * (cols >> 5);
    uint8_t* scales = out + 12u * nb;
    const float* w = weights;
    for (size_t b = 0u; b < nb; ++b, w += 32u) {
        float a[32];
        float ss = 0.0f;
        for (int i = 0; i < 32; ++i) {
            a[i] = std::fabs(w[i]);
            ss += a[i] * a[i];
        }
        uint32_t sign_bits = 0u;
        uint32_t m0_bits = 0u;
        uint32_t m1_bits = 0u;
        uint8_t q = 0u;
        if (ss > 0.0f) {
            // Symmetric 8-level uniform odd grid: {+-1, +-3, +-5, +-7} * unit
            const float lo = 0.14f * std::sqrt(ss * (1.0f / 32.0f));
            const uint32_t v = std::bit_cast<uint32_t>(lo);
            const int q0 = static_cast<int>(v >> 20) - static_cast<int>(kMtpScaleBase);
            float best_err = std::numeric_limits<float>::infinity();
            float best_unit = 0.0f;
            for (int step = 0; step < 12; ++step) {
                const int cand = std::clamp(q0 + step, 0, 255);
                const float d = decode_mtp_e5m3_scale(static_cast<uint8_t>(cand));
                float mse = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    const float r = a[i] / d;
                    const float qlevel = (r < 2.0f) ? 1.0f : ((r < 4.0f) ? 3.0f : ((r < 6.0f) ? 5.0f : 7.0f));
                    const float diff = a[i] - qlevel * d;
                    mse += diff * diff;
                }
                if (mse < best_err) {
                    best_err = mse;
                    best_unit = d;
                    q = static_cast<uint8_t>(cand);
                }
            }
            const float inv_u = (best_unit > 0.0f) ? (1.0f / best_unit) : 0.0f;
            for (int i = 0; i < 32; ++i) {
                if (std::signbit(w[i])) sign_bits |= (1u << i);
                const float r = a[i] * inv_u;
                const uint32_t code = (r < 2.0f) ? 0u : ((r < 4.0f) ? 1u : ((r < 6.0f) ? 2u : 3u));
                if (code & 1u) m0_bits |= (1u << i);
                if (code & 2u) m1_bits |= (1u << i);
            }
        }
        std::memcpy(out + 12u * b, &sign_bits, 4u);
        std::memcpy(out + 12u * b + 4u, &m0_bits, 4u);
        std::memcpy(out + 12u * b + 8u, &m1_bits, 4u);
        scales[b] = q;
    }
    return true;
}

bool decode_mtp_q3_32(const uint8_t* packed, uint32_t rows, uint32_t cols, float* out, std::string& err) {
    if (!packed || !out || rows == 0u || cols < 32u || (cols & 31u) != 0u) {
        err = "decode_mtp_q3_32: invalid dimensions";
        return false;
    }
    const size_t nb = static_cast<size_t>(rows) * (cols >> 5);
    const uint8_t* scales = packed + 12u * nb;
    for (size_t b = 0u; b < nb; ++b) {
        uint32_t sign_bits = 0u, m0_bits = 0u, m1_bits = 0u;
        std::memcpy(&sign_bits, packed + 12u * b, 4u);
        std::memcpy(&m0_bits, packed + 12u * b + 4u, 4u);
        std::memcpy(&m1_bits, packed + 12u * b + 8u, 4u);
        const float sc = decode_mtp_e5m3_scale(scales[b]);
        float* dst = out + 32u * b;
        const bool all_zero = (scales[b] == 0u && sign_bits == 0u && m0_bits == 0u && m1_bits == 0u);
        for (int i = 0; i < 32; ++i) {
            const uint32_t code = ((m0_bits >> i) & 1u) | (((m1_bits >> i) & 1u) << 1);
            const float mag = static_cast<float>(2u * code + 1u);
            const float sgn = ((sign_bits >> i) & 1u) ? -1.0f : 1.0f;
            dst[i] = all_zero ? 0.0f : (sgn * mag * sc);
        }
    }
    return true;
}

bool pack_mxfp4_expert_to_mtp_quant(const uint8_t* mxfp4_slot,
                                    const ::extensa::ops::MxFp4ExpertLayout& layout,
                                    MtpExpertQuantFormat fmt,
                                    uint8_t* dst_record,
                                    std::string& err) {
    if (!mxfp4_slot || !dst_record || layout.latent_dim < 32u || layout.expert_hidden_dim < 32u ||
        (layout.latent_dim & 31u) != 0u || (layout.expert_hidden_dim & 31u) != 0u) {
        err = "pack_mxfp4_expert_to_mtp_quant: invalid layout or null buffer";
        return false;
    }
    if (fmt == MtpExpertQuantFormat::MxFp4) {
        std::memcpy(dst_record, mxfp4_slot, layout.slot_bytes);
        return true;
    }
    std::vector<float> tmp;
    unpack_mxfp4_matrix_f32(mxfp4_slot + layout.w1_data_off, mxfp4_slot + layout.w1_scale_off,
                            layout.expert_hidden_dim, layout.latent_dim, tmp);
    const uint64_t w1_bytes = (fmt == MtpExpertQuantFormat::Q2_32)
        ? MtpHotExpertPolicy::q2_matrix_bytes(layout.expert_hidden_dim, layout.latent_dim)
        : MtpHotExpertPolicy::q3_matrix_bytes(layout.expert_hidden_dim, layout.latent_dim);
    const bool ok1 = (fmt == MtpExpertQuantFormat::Q2_32)
        ? encode_mtp_q2_32(tmp.data(), layout.expert_hidden_dim, layout.latent_dim, dst_record, err)
        : encode_mtp_q3_32(tmp.data(), layout.expert_hidden_dim, layout.latent_dim, dst_record, err);
    if (!ok1) return false;

    unpack_mxfp4_matrix_f32(mxfp4_slot + layout.w2_data_off, mxfp4_slot + layout.w2_scale_off,
                            layout.latent_dim, layout.expert_hidden_dim, tmp);
    return (fmt == MtpExpertQuantFormat::Q2_32)
        ? encode_mtp_q2_32(tmp.data(), layout.latent_dim, layout.expert_hidden_dim, dst_record + w1_bytes, err)
        : encode_mtp_q3_32(tmp.data(), layout.latent_dim, layout.expert_hidden_dim, dst_record + w1_bytes, err);
}

bool eval_mtp_hot_experts_cpu(const uint8_t* const* slot_ptrs,
                              const float* route_weights,
                              uint32_t top_k,
                              const float* x_latent,
                              float* out_latent,
                              uint32_t latent_dim,
                              uint32_t inter_dim,
                              float clamp_scale,
                              MtpExpertQuantFormat fmt,
                              std::string& err) {
    if (!slot_ptrs || !route_weights || !x_latent || !out_latent || latent_dim < 32u || inter_dim < 32u ||
        (latent_dim & 31u) != 0u || (inter_dim & 31u) != 0u) {
        err = "eval_mtp_hot_experts_cpu: invalid arguments";
        return false;
    }
    if (!(clamp_scale > 0.0f) || !std::isfinite(clamp_scale)) {
        err = "eval_mtp_hot_experts_cpu: requires finite clamp_scale > 0";
        return false;
    }
    if (fmt != MtpExpertQuantFormat::Q2_32 && fmt != MtpExpertQuantFormat::Q3_32) {
        err = "eval_mtp_hot_experts_cpu: only Q2_32 and Q3_32 are supported";
        return false;
    }
    std::fill(out_latent, out_latent + latent_dim, 0.0f);
    std::vector<float> w1(static_cast<size_t>(inter_dim) * latent_dim);
    std::vector<float> w2(static_cast<size_t>(latent_dim) * inter_dim);
    std::vector<float> inter(inter_dim);
    const uint64_t w1_bytes = (fmt == MtpExpertQuantFormat::Q2_32)
        ? MtpHotExpertPolicy::q2_matrix_bytes(inter_dim, latent_dim)
        : MtpHotExpertPolicy::q3_matrix_bytes(inter_dim, latent_dim);

    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint8_t* rec = slot_ptrs[k];
        if (rec == nullptr) continue;  // Cold unpinned MTP expert -> skipped cleanly!
        const bool ok1 = (fmt == MtpExpertQuantFormat::Q2_32)
            ? decode_mtp_q2_32(rec, inter_dim, latent_dim, w1.data(), err)
            : decode_mtp_q3_32(rec, inter_dim, latent_dim, w1.data(), err);
        const bool ok2 = ok1 && ((fmt == MtpExpertQuantFormat::Q2_32)
            ? decode_mtp_q2_32(rec + w1_bytes, latent_dim, inter_dim, w2.data(), err)
            : decode_mtp_q3_32(rec + w1_bytes, latent_dim, inter_dim, w2.data(), err));
        if (!ok2) return false;

        for (uint32_t r = 0u; r < inter_dim; ++r) {
            const float* wr = w1.data() + static_cast<size_t>(r) * latent_dim;
            double sum = 0.0;
            for (uint32_t c = 0u; c < latent_dim; ++c) sum += static_cast<double>(wr[c]) * x_latent[c];
            inter[r] = clamped_relu2_host(static_cast<float>(sum), clamp_scale);
        }
        const float rw = route_weights[k];
        for (uint32_t r = 0u; r < latent_dim; ++r) {
            const float* wr = w2.data() + static_cast<size_t>(r) * inter_dim;
            double sum = 0.0;
            for (uint32_t c = 0u; c < inter_dim; ++c) {
                if (inter[c] != 0.0f) sum += static_cast<double>(wr[c]) * inter[c];
            }
            out_latent[r] += rw * static_cast<float>(sum);
        }
    }
    return true;
}

}  // namespace extensa::models::mistral5
