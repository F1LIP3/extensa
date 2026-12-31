#pragma once

#include "extensa/kit/spec_cost.hpp"
#include "extensa/kit/spec_lookup.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"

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
    // Depth default when hot-K quantized MTP experts (Q2_32 / Q3_32) and bounded 32K FP8 MTP KV
    // are active: enables zero-download native MTP even on 8 GB and 12 GB GPUs.
    static uint32_t default_depth_for_vram_hot_k(uint64_t vram_bytes, bool hot_k_quantized);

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

// ---------------------------------------------------------------------------
// Quantized Hot-K MTP Routed Experts (Q2_32 / opt-in Q3_32) & Bounded 32K FP8 MTP KV Ring
//
// Target trunk experts remain untouched native MXFP4; MTP is strictly a speculative drafter
// verified losslessly by Mistral5Engine::verify(), so KLD == 0.000000 by construction.
// ---------------------------------------------------------------------------

enum class MtpExpertQuantFormat : uint8_t {
    Q2_32 = 2,   // 2.25 bpw: {+-1, +-3} * E5M3 scale per 32 weights (9 B / 32 w -> 1.6875 MiB/expert on Nano)
    Q3_32 = 3,   // 3.25 bpw: {+-1, +-3, +-5, +-7} * E5M3 scale per 32 weights (13 B / 32 w -> 2.4375 MiB/expert)
    MxFp4 = 4,   // Legacy full-precision native 4.25 bpw MXFP4 (3.1875 MiB/expert)
};

// Bounded sliding-window FP8 MTP KV cache plan:
// 528 B FP8 KV row + 132 B E4M3 indexer K row = 660 B/tok, capped at 32,768 tokens (20.625 MiB max
// even at 512K-1M context, replacing up to 578 MiB of unbounded BF16 MTP KV!).
struct MtpFp8KvRingPlan {
    static constexpr uint32_t kMaxRingTokens = 32768u;
    static constexpr uint32_t kFp8KvRowBytes = 528u;
    static constexpr uint32_t kIndexerKRowBytes = 132u;
    static constexpr uint32_t kTotalRowBytes = kFp8KvRowBytes + kIndexerKRowBytes;  // 660 B/tok

    uint32_t capacity_tokens{0u};
    uint64_t kv_bytes{0ull};
    uint64_t indexer_bytes{0ull};
    uint64_t total_bytes{0ull};

    static MtpFp8KvRingPlan for_context(uint32_t max_ctx_tokens);
    bool needs_slide(uint32_t current_len) const { return capacity_tokens > 0u && current_len >= capacity_tokens; }
    uint32_t slide_keep_count() const { return capacity_tokens >> 1; }
    uint32_t slide_drop_count() const { return capacity_tokens - slide_keep_count(); }
};

struct MtpHotExpertPlan {
    MtpExpertQuantFormat format{MtpExpertQuantFormat::Q2_32};
    uint32_t hot_k{0u};               // number of hot MTP experts resident in VRAM (cold experts skipped)
    uint32_t num_experts{512u};
    uint32_t default_depth{0u};
    uint64_t expert_record_bytes{0ull};
    uint64_t experts_vram_bytes{0ull};
    uint64_t dense_vram_bytes{0ull};  // ~61.5 MiB for Nano MTP dense/shared/router weights
    MtpFp8KvRingPlan kv_ring{};
    uint64_t total_mtp_vram_bytes{0ull};
    uint64_t freed_bytes_vs_full_mxfp4{0ull};
    uint32_t freed_trunk_slots{0u};
};

// Static default priority permutation of Mistral 5 Nano's 512 MTP experts (hot-first).
extern const std::array<uint16_t, 512> kMtpHotExpertOrder;

class MtpHotExpertPolicy {
public:
    static constexpr uint64_t kNanoMtpDenseBytes = 64487424ull;  // ~61.5 MiB

    // Matrix bytes (group=32): Q2_32 = 9 B/group, Q3_32 = 13 B/group.
    static uint64_t q2_matrix_bytes(uint32_t rows, uint32_t cols);
    static uint64_t q3_matrix_bytes(uint32_t rows, uint32_t cols);
    // 256-byte-aligned single-expert record size (W1 [inter, latent] + W2 [latent, inter]).
    static uint64_t expert_record_bytes(MtpExpertQuantFormat fmt, uint32_t latent_dim, uint32_t inter_dim);

    // Pure policy computation (no env reads, ideal for deterministic testing).
    static MtpHotExpertPlan plan_for(uint64_t vram_bytes,
                                     uint32_t max_ctx_tokens,
                                     MtpExpertQuantFormat fmt = MtpExpertQuantFormat::Q2_32,
                                     uint32_t hot_k_override = 0u,
                                     uint32_t num_experts = 512u,
                                     uint32_t latent_dim = 768u,
                                     uint32_t inter_dim = 4096u);

    // Init-time resolver reading EXTENSA_M5_MTP_EXPERT_BITS (2/3/4) and EXTENSA_M5_MTP_HOT_K (0..512).
    static MtpHotExpertPlan resolve_from_env(uint64_t vram_bytes,
                                             uint32_t max_ctx_tokens,
                                             uint32_t num_experts = 512u,
                                             uint32_t latent_dim = 768u,
                                             uint32_t inter_dim = 4096u);

    // Choose `hot_k` distinct expert IDs in [0, num_experts): uses `warm_counts` descending when
    // non-empty (ties broken by kMtpHotExpertOrder), otherwise uses kMtpHotExpertOrder directly.
    static std::vector<uint16_t> select_hot_experts(uint32_t hot_k,
                                                    uint32_t num_experts = 512u,
                                                    std::span<const uint64_t> warm_counts = {});
};

// On-load CPU encoders/decoders for Q2_32 (2.25 bpw) and Q3_32 (3.25 bpw) MTP experts (cols % 32 == 0).
bool encode_mtp_q2_32(const float* weights, uint32_t rows, uint32_t cols, uint8_t* out, std::string& err);
bool decode_mtp_q2_32(const uint8_t* packed, uint32_t rows, uint32_t cols, float* out, std::string& err);
bool encode_mtp_q3_32(const float* weights, uint32_t rows, uint32_t cols, uint8_t* out, std::string& err);
bool decode_mtp_q3_32(const uint8_t* packed, uint32_t rows, uint32_t cols, float* out, std::string& err);

// Pack a single native MXFP4 expert slot directly into a Q2_32 or Q3_32 MTP record on CPU (zero disk repack).
bool pack_mxfp4_expert_to_mtp_quant(const uint8_t* mxfp4_slot,
                                    const ::extensa::ops::MxFp4ExpertLayout& layout,
                                    MtpExpertQuantFormat fmt,
                                    uint8_t* dst_record,
                                    std::string& err);

// CPU reference evaluator for routed Hot-K MTP experts (skips nullptr cold slots, Clamped ReLU^2).
bool eval_mtp_hot_experts_cpu(const uint8_t* const* slot_ptrs,
                              const float* route_weights,
                              uint32_t top_k,
                              const float* x_latent,
                              float* out_latent,
                              uint32_t latent_dim,
                              uint32_t inter_dim,
                              float clamp_scale,
                              MtpExpertQuantFormat fmt,
                              std::string& err);

// GPU evaluators for routed Hot-K Q2_32 / Q3_32 MTP experts (src/models/mistral5/ops_mtp_q2.cu).
// `slot_ptrs_dev[k]` is nullptr for unpinned cold MTP experts (skipped with zero host mailbox traffic).
// `inter_scratch_dev` needs >= batch * top_k * inter_dim floats.
bool mtp_hot_experts_q2_gpu(const uint8_t* const* slot_ptrs_dev,
                            const float* route_weights_dev,
                            const float* x_latent_dev,
                            float* inter_scratch_dev,
                            float* out_latent_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            float clamp_scale,
                            void* stream,
                            std::string& err);

bool mtp_hot_experts_q3_gpu(const uint8_t* const* slot_ptrs_dev,
                            const float* route_weights_dev,
                            const float* x_latent_dev,
                            float* inter_scratch_dev,
                            float* out_latent_dev,
                            uint32_t batch,
                            uint32_t top_k,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            float clamp_scale,
                            void* stream,
                            std::string& err);

// ---------------------------------------------------------------------------
// Batched Hybrid Verify Route Planner / Deduplicator (for B=1..32 on 3-tier / CPU-miss GPUs)
//
// Replaces serial per-row verify (`by_row`) with one deduplicated partition per MoE layer:
//   - Unique VRAM-resident hits   -> single grouped GPU launch (`mxfp4_experts_grouped_decode_tc`)
//   - Unique CPU/RAM cold misses  -> single deduplicated multi-token CPU launch (`submit_grouped`)
//   - Unique NVMe cold misses     -> single deduplicated batched `io_uring` read
// Canonical ascending expert-ID ordering guarantees bit-exact determinism across runs.
// ---------------------------------------------------------------------------
struct HybridVerifyRoutePlan {
    // Unique GPU-resident hits (layout matches mxfp4_experts_grouped_decode_tc directly).
    std::vector<const uint8_t*> gpu_unique_slots;
    std::vector<uint32_t> gpu_unique_experts;
    std::vector<uint32_t> gpu_unique_off;
    std::vector<uint32_t> gpu_unique_cnt;
    std::vector<uint32_t> gpu_pair_tok;
    std::vector<uint32_t> gpu_pair_pos;
    std::vector<float> gpu_pair_w;

    // Unique CPU-evaluated cold misses (read ONCE from DDR5 across all routed rows!).
    std::vector<uint32_t> cpu_unique_experts;
    std::vector<uint32_t> cpu_unique_off;
    std::vector<uint32_t> cpu_unique_cnt;
    std::vector<uint32_t> cpu_pair_tok;
    std::vector<float> cpu_pair_w;

    // Subset of cpu_unique_experts absent from RAM arena (read ONCE from NVMe per layer!).
    std::vector<uint32_t> nvme_unique_experts;

    // Reusable internal scratch (zero hot-path allocations after reserve()).
    std::vector<int32_t> expert_to_group;
    std::vector<uint32_t> group_counts;
    std::vector<uint32_t> group_cursor;
    std::vector<uint32_t> touched_gpu;
    std::vector<uint32_t> touched_cpu;

    // Telemetry counters.
    uint32_t batch{0u};
    uint32_t top_k{0u};
    uint32_t total_pairs{0u};
    uint32_t gpu_hit_pairs{0u};
    uint32_t cpu_miss_pairs{0u};
    uint32_t dedup_saved_gpu_evals{0u};
    uint32_t dedup_saved_cpu_evals{0u};

    void reserve(uint32_t max_batch, uint32_t max_top_k, uint32_t num_experts);
    void clear();
};

// Partition `batch * top_k` routed (expert_id, weight) pairs into canonical ascending GPU-hit,
// CPU-cold, and NVMe-cold unique expert groups.
// `gpu_layer_slots[e]` is non-null iff expert `e` of this layer is resident in VRAM.
// `ram_resident_mask` is optional: if non-null, expert `e` is RAM-resident iff `ram_resident_mask[e] != 0`;
// if null, all CPU cold experts are assumed RAM-resident (nvme_unique_experts stays empty).
bool plan_hybrid_verify_routes(uint32_t batch,
                               uint32_t top_k,
                               uint32_t num_experts,
                               const int32_t* route_ids,
                               const float* route_weights,
                               const uint8_t* const* gpu_layer_slots,
                               const uint8_t* ram_resident_mask,
                               HybridVerifyRoutePlan& out,
                               std::string& err);

}  // namespace extensa::models::mistral5
