#pragma once

// Doorbell-gated hybrid CUDA graph primitives (`moeg` + `AheadArg`) and bounded graph pool
// policy for Mistral 5 3-tier / hybrid decode & verification.
//
// Strictly CUDA-header-free public header (standalone -Werror clean under check_headers.py).

#include "extensa/core/memory.hpp"
#include "extensa/kit/expert_tier_manager.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::kernels {

inline constexpr uint32_t kDoorbellMaxExperts = 1024u;
inline constexpr uint32_t kDoorbellMaxBatch = 32u;
inline constexpr uint32_t kDoorbellMaxTopK = 32u;
inline constexpr uint32_t kDoorbellMaxPairs = 512u;
inline constexpr uint32_t kDoorbellMaxAheadBytes = 4u << 20;  // 4 MiB hard cap
inline constexpr uint32_t kDoorbellDefaultAheadKb = 1536u;    // 1.5 MiB default L2 prefetch
inline constexpr uint64_t kDoorbellDefaultTimeoutUs = 500000ull;  // 500 ms (safe for enc-btrfs cold NVMe bursts)
inline constexpr uint32_t kDoorbellPromoMaxMoves = 4u;

// Next-layer VRAM-only L2 prefetch hint executed once during an active doorbell wait bubble.
// Never touches host RAM / PCIe (respects DEAD_ENDS #2 and #1).
struct DoorbellAheadArg {
    const uint8_t* ptr{nullptr};
    uint32_t bytes{0u};
};

// Cache-line-isolated shared control block in pinned host-mapped memory.
struct alignas(64) DoorbellControl {
    uint32_t host_abort{0u};        // Host release-stores 1 on abort/dtor; GPU acquire-loads in spin loop
    uint32_t gpu_timeout{0u};       // GPU release-stores 1 on timeout; later layers fast-exit
    uint32_t timeout_layer{0xFFFFFFFFu};
    uint32_t reserved[13]{};
};
static_assert(sizeof(DoorbellControl) == 64u, "DoorbellControl must occupy one 64B cache line");

// Cache-line 0 of each per-layer mapped doorbell slot (GPU -> Host).
struct alignas(64) DoorbellRouteHeader {
    uint32_t route_seq{0u};        // GPU release-stores step_gen after ids/weights/latent_in are written
    uint32_t batch_rows{0u};       // Active rows n
    uint32_t miss_pair_count{0u};  // Total missed (tok, k) pairs (0 => GPU skips doorbell wait)
    uint32_t gpu_unique_count{0u}; // Number of unique VRAM-hit experts scheduled on GPU
    uint32_t reserved[12]{};
};
static_assert(sizeof(DoorbellRouteHeader) == 64u, "DoorbellRouteHeader must occupy one 64B cache line");

// Cache-line 1 of each per-layer mapped doorbell slot (Host -> GPU, isolated from route_seq).
struct alignas(64) DoorbellBellHeader {
    uint32_t bell_seq{0u};  // Host release-stores step_gen after y_cpu_out is written
    uint32_t reserved[15]{};
};
static_assert(sizeof(DoorbellBellHeader) == 64u, "DoorbellBellHeader must occupy one 64B cache line");

// Byte offsets inside a single layer's pinned host-mapped doorbell slot.
struct DoorbellSlotLayout {
    uint32_t max_batch{0u};
    uint32_t top_k{0u};
    uint32_t latent_dim{0u};
    uint32_t off_route_hdr{0u};   // 0
    uint32_t off_bell_hdr{64u};   // 64 (separate cache line)
    uint32_t off_ids{128u};       // int32_t[max_batch * top_k]
    uint32_t off_weights{0u};     // float[max_batch * top_k]
    uint32_t off_latent_in{0u};   // float[max_batch * latent_dim]
    uint32_t off_y_cpu_out{0u};   // float[max_batch * latent_dim]
    uint32_t slot_stride_bytes{0u};

    static constexpr uint32_t align64(uint32_t v) noexcept { return (v + 63u) & ~63u; }

    static DoorbellSlotLayout compute(uint32_t max_b, uint32_t k, uint32_t ldim) noexcept {
        DoorbellSlotLayout lay{};
        lay.max_batch = max_b;
        lay.top_k = k;
        lay.latent_dim = ldim;
        lay.off_route_hdr = 0u;
        lay.off_bell_hdr = 64u;
        lay.off_ids = 128u;
        const uint32_t pairs_bytes = align64(max_b * k * static_cast<uint32_t>(sizeof(int32_t)));
        lay.off_weights = lay.off_ids + pairs_bytes;
        lay.off_latent_in = lay.off_weights + pairs_bytes;
        const uint32_t lat_bytes = align64(max_b * ldim * static_cast<uint32_t>(sizeof(float)));
        lay.off_y_cpu_out = lay.off_latent_in + lat_bytes;
        lay.slot_stride_bytes = lay.off_y_cpu_out + lat_bytes;
        return lay;
    }

    bool valid() const noexcept {
        return max_batch > 0u && top_k > 0u && latent_dim > 0u && slot_stride_bytes > off_y_cpu_out;
    }
};

// Resolved runtime policy for Mistral 5 doorbell hybrid graphs, bounded graph pool, and V=16/32 buckets.
struct DoorbellGraphPolicy {
    bool doorbell_enabled{false};      // 3-tier hybrid doorbell-gated CUDA graphs (`moeg`)
    bool decode_graph_enabled{false};  // B=1 decode CUDA graphs enabled
    bool verify_graph_enabled{false};  // B>=2 verify CUDA graphs enabled
    uint32_t verify_graph_max_batch{8u};
    uint64_t graph_pool_cap_bytes{48ull << 20};
    uint64_t timeout_us{kDoorbellDefaultTimeoutUs};
    uint32_t ahead_prefetch_bytes{kDoorbellDefaultAheadKb << 10};
};

// Pure policy resolver (100% CPU-testable):
// - Enforces DEAD_ENDS #8: doorbell/decode graphs default OFF on <= 12 GiB (opt-in via env, capped <= 48 MiB),
//   default ON on >= 14 GiB (capped <= 64 MiB on 16 GB, <= 128 MiB on >= 23 GB).
// - Enforces DEAD_ENDS #39: V=16/32 verify graph buckets enabled on >= 15 GiB VRAM; capped at V<=8 below.
// - Rejects doorbell graphs when CUDA_MODULE_LOADING=LAZY, serial mode, or Legacy MoE mode is active.
inline DoorbellGraphPolicy resolve_doorbell_graph_policy(uint64_t vram_total_bytes,
                                                         bool three_tier_compact,
                                                         bool gpu_route_2tier,
                                                         bool serial,
                                                         bool legacy_moe_mode,
                                                         bool module_loading_lazy,
                                                         uint32_t num_experts,
                                                         int env_doorbell_graph,      // <0 unset, 0 off, >0 on
                                                         int env_decode_graph,        // <0 unset, 0 off, >0 on
                                                         int env_pool_mib,            // <=0 auto
                                                         int64_t env_timeout_us,      // <=0 auto
                                                         int env_ahead_kb,            // <0 auto, 0 off
                                                         int env_verify_max_batch) {  // <=0 auto
    DoorbellGraphPolicy pol{};

    const bool tier_8_12g = (vram_total_bytes <= (12ull << 30) + (512ull << 20));
    const bool tier_16g_plus = (vram_total_bytes >= (14ull << 30));
    const bool tier_verify_32 = (vram_total_bytes >= (15ull << 30));
    const bool tier_24g_plus = (vram_total_bytes >= (23ull << 30));

    // Bounded graph pool VRAM cap (DEAD_ENDS #8).
    uint64_t default_cap_mib = tier_24g_plus ? 128ull : (tier_16g_plus ? 64ull : 48ull);
    if (env_pool_mib > 0) {
        const uint64_t req = static_cast<uint64_t>(std::clamp(env_pool_mib, 8, 512));
        // On <= 12 GiB tiers, still keep hard ceiling at 48 MiB unless explicitly overridden up to 512.
        default_cap_mib = req;
    }
    pol.graph_pool_cap_bytes = default_cap_mib << 20;

    // Timeout guard (us).
    if (env_timeout_us > 0) {
        pol.timeout_us = static_cast<uint64_t>(std::clamp<int64_t>(env_timeout_us, 1000, 10000000));
    } else {
        pol.timeout_us = kDoorbellDefaultTimeoutUs;
    }

    // AheadArg next-layer VRAM L2 prefetch budget.
    if (env_ahead_kb >= 0) {
        const uint32_t kb = static_cast<uint32_t>(std::clamp(env_ahead_kb, 0, 4096));
        pol.ahead_prefetch_bytes = std::min<uint32_t>(kb << 10, kDoorbellMaxAheadBytes);
    } else {
        pol.ahead_prefetch_bytes = kDoorbellDefaultAheadKb << 10;
    }

    // Verify graph max batch (DEAD_ENDS #39: V=16/32 on >= 16 GB).
    if (env_verify_max_batch > 0) {
        pol.verify_graph_max_batch = static_cast<uint32_t>(std::clamp(env_verify_max_batch, 2, 32));
    } else {
        pol.verify_graph_max_batch = tier_verify_32 ? 32u : 8u;
    }

    if (serial) {
        return pol;
    }

    // 3-tier hybrid doorbell CUDA graphs.
    if (three_tier_compact) {
        const bool hw_ok = !legacy_moe_mode && !module_loading_lazy && num_experts > 0u &&
                           num_experts <= kDoorbellMaxExperts;
        if (hw_ok) {
            bool want_db = false;
            if (env_doorbell_graph >= 0) {
                want_db = (env_doorbell_graph != 0);
            } else if (env_decode_graph >= 0) {
                want_db = (env_decode_graph != 0);
            } else {
                // Default OFF on <= 12 GiB (DEAD_ENDS #8), ON on >= 14 GiB (16 GB+).
                want_db = tier_16g_plus && !tier_8_12g;
            }
            if (want_db) {
                pol.doorbell_enabled = true;
                pol.decode_graph_enabled = true;
                pol.verify_graph_enabled = true;
            }
        }
        return pol;
    }

    // 2-tier GPU-routed or all-VRAM path: decouple 16 GB graphs (<= 64 MiB) + V=16/32 buckets.
    if (gpu_route_2tier) {
        bool want_g = false;
        if (env_decode_graph >= 0) {
            want_g = (env_decode_graph != 0) && !tier_8_12g;
        } else {
            want_g = tier_16g_plus;
        }
        pol.decode_graph_enabled = want_g;
        pol.verify_graph_enabled = want_g;
    }
    return pol;
}

// Restrict captured verify graph buckets to {2..8, 16, 32} (within max_batch) so odd lookup
// lengths never bloat the bounded CUDA graph pool (DEAD_ENDS #8 / #39).
inline constexpr bool is_verify_graph_bucket_batch(uint32_t batch, uint32_t max_batch) noexcept {
    if (batch < 2u || batch > max_batch) return false;
    if (batch <= 8u) return true;
    if (batch == 16u && max_batch >= 16u) return true;
    if (batch == 32u && max_batch >= 32u) return true;
    return false;
}

// Align LookupDrafter draft length so level_=1 (kBudget=16 -> V=17) snaps cleanly to V=16
// (copied=15) and V=9 snaps to V=8 (copied=7) when V=16/32 verify buckets are enabled.
inline constexpr uint32_t align_lookup_draft_for_verify_bucket(uint32_t copied,
                                                               uint32_t verify_graph_max_batch) noexcept {
    if (copied + 1u == 9u) return 7u;
    if (verify_graph_max_batch >= 16u && copied == 16u) return 15u;
    return copied;
}

// Live VRAM budget tracker for bounded CUDA graph pools (DEAD_ENDS #8).
class BoundedGraphPoolBudget {
public:
    void configure(uint64_t cap_bytes, uint64_t min_free_floor_bytes) noexcept {
        cap_bytes_ = cap_bytes;
        min_free_floor_bytes_ = min_free_floor_bytes;
        used_bytes_ = 0ull;
        exhausted_ = false;
    }

    bool can_capture(uint64_t live_free_vram_bytes) const noexcept {
        if (exhausted_ || cap_bytes_ == 0ull) return false;
        if (used_bytes_ >= cap_bytes_) return false;
        if (live_free_vram_bytes <= min_free_floor_bytes_) return false;
        return true;
    }

    void record_capture(uint64_t free_before, uint64_t free_after) noexcept {
        const uint64_t delta = (free_before > free_after) ? (free_before - free_after) : 0ull;
        used_bytes_ += delta;
        if (used_bytes_ >= cap_bytes_ || free_after <= min_free_floor_bytes_) {
            exhausted_ = true;
        }
    }

    void reset_usage() noexcept {
        used_bytes_ = 0ull;
        exhausted_ = false;
    }

    uint64_t used_bytes() const noexcept { return used_bytes_; }
    uint64_t cap_bytes() const noexcept { return cap_bytes_; }
    bool exhausted() const noexcept { return exhausted_; }

private:
    uint64_t cap_bytes_{0ull};
    uint64_t min_free_floor_bytes_{0ull};
    uint64_t used_bytes_{0ull};
    bool exhausted_{false};
};

// Returns true iff `stream` is actively recording into a CUDA graph (prevents eager doorbell deadlock).
bool doorbell_stream_is_capturing(void* stream) noexcept;

// Non-blocking driver queue flush (`cudaStreamQuery`, ignoring NotReady) for WDDM & Linux before host poll.
bool doorbell_flush_stream(void* stream, std::string& err);

// One-time 0-wait eager warmup launch of both doorbell kernels (enforces module residency under EAGER).
bool doorbell_warmup_kernels(void* stream, std::string& err);

// Fused Mistral 5 E<=1024 normalized-sigmoid top-K router + VRAM GPU-hit plan builder +
// host-mapped doorbell publisher (`latent_in` copied ONLY when miss_pair_count > 0).
// Bit-identical to router_topk_sigmoid_bias_kernel + plan_hybrid_verify_routes.
bool moe_router_and_plan_e512(const float* logits_f32_dev,
                              const float* bias_f32_dev,
                              const uint8_t* const* expert_slots_layer_dev,
                              const float* latent_dev,
                              const uint32_t* step_gen_dev,
                              uint8_t* mail_slot_mapped_dev,
                              const DoorbellSlotLayout& slot_layout,
                              uint32_t batch,
                              uint32_t num_experts,
                              uint32_t top_k,
                              uint32_t latent_dim,
                              bool score_space,
                              float routed_scale,
                              int32_t* topk_ids_dev,
                              float* topk_weights_dev,
                              const uint8_t** out_unique_slots_dev,
                              uint32_t* out_unique_off_dev,
                              uint32_t* out_unique_cnt_dev,
                              uint32_t* out_pair_tok_dev,
                              uint32_t* out_pair_pos_dev,
                              float* out_hit_weights_dev,
                              uint32_t* out_num_unique_hits_dev,
                              uint32_t* out_has_miss_dev,
                              uint32_t* out_has_gpu_hits_dev,
                              void* stream,
                              std::string& err);

// Doorbell-gated GPU+CPU latent sum + RMSNorm with %globaltimer timeout guard,
// ld.acquire.sys host synchronization, NaN-safe has_gpu_hits==0 handling, and single-pass
// sharded VRAM-only AheadArg L2 prefetch during wait bubbles.
bool moe_sum_rmsnorm_doorbell(const float* gpu_latent_dev,
                              const float* cpu_latent_mapped_dev,
                              const float* norm_weight_f32_dev,
                              const uint16_t* norm_weight_bf16_dev,
                              float* y_norm_dev,
                              const uint32_t* bell_mapped_dev,
                              DoorbellControl* ctrl_mapped_dev,
                              const uint32_t* step_gen_dev,
                              const uint32_t* has_miss_dev,
                              const uint32_t* has_gpu_hits_dev,
                              DoorbellAheadArg ahead,
                              uint32_t layer_idx,
                              uint32_t batch,
                              uint32_t latent_dim,
                              float eps,
                              uint64_t timeout_us,
                              void* stream,
                              std::string& err);

// Pending async promotion move tracked on the dedicated idle-tail `promote_stream`.
struct PendingPromoteMove {
    extensa::kit::PromotionMove mv{};
    uint32_t live_handle{extensa::kit::CompactRamArena::kInvalidSlot};
    uint8_t expanded{0u};
};

// Self-contained RAII state for doorbell hybrid CUDA graphs + dedicated idle-tail promote_stream.
// Owned as a value member on Mistral5Engine so ~Mistral5Engine() releases it with zero edits to engine_init.cpp.
class DoorbellGraphState {
public:
    static constexpr size_t kGenRingSlots = 4u;

    DoorbellGraphState() = default;
    ~DoorbellGraphState() { release(); }

    DoorbellGraphState(const DoorbellGraphState&) = delete;
    DoorbellGraphState& operator=(const DoorbellGraphState&) = delete;

    bool init_doorbell(uint32_t num_layers,
                       uint32_t max_batch,
                       uint32_t top_k,
                       uint32_t latent_dim,
                       void* warmup_stream,
                       std::string& err);
    bool init_promote_stream(uint64_t slot_bytes, std::string& err);
    void release();

    // Advance step generation (skipping 0) and asynchronously update d_step_gen via 4-slot pinned ring.
    bool advance_step_gen(void* stream, uint32_t& out_gen, std::string& err);

    // Signal host_abort, sync streams, and reset control flags so subsequent steps recover cleanly.
    void abort_and_reset(void* main_stream, void* aux_stream);
    void reset_control_flags() noexcept;

    bool is_doorbell_ready() const noexcept { return h_ctrl_ != nullptr && h_slots_ != nullptr && d_step_gen_ != nullptr; }
    bool is_promote_ready() const noexcept { return promote_stream_ != nullptr && promote_ready_ev_ != nullptr && promote_done_ev_ != nullptr; }

    DoorbellControl* host_ctrl() const noexcept { return h_ctrl_; }
    DoorbellControl* dev_ctrl() const noexcept { return d_ctrl_; }
    const DoorbellSlotLayout& slot_layout() const noexcept { return layout_; }
    uint32_t num_layers() const noexcept { return num_layers_; }

    uint8_t* host_slot_base(uint32_t layer) const noexcept {
        return h_slots_ + static_cast<size_t>(layer) * layout_.slot_stride_bytes;
    }
    uint8_t* dev_slot_base(uint32_t layer) const noexcept {
        return d_slots_ + static_cast<size_t>(layer) * layout_.slot_stride_bytes;
    }
    DoorbellRouteHeader* host_route_hdr(uint32_t layer) const noexcept {
        return reinterpret_cast<DoorbellRouteHeader*>(host_slot_base(layer) + layout_.off_route_hdr);
    }
    DoorbellBellHeader* host_bell_hdr(uint32_t layer) const noexcept {
        return reinterpret_cast<DoorbellBellHeader*>(host_slot_base(layer) + layout_.off_bell_hdr);
    }
    const uint32_t* dev_bell_ptr(uint32_t layer) const noexcept {
        return reinterpret_cast<const uint32_t*>(dev_slot_base(layer) + layout_.off_bell_hdr);
    }
    const int32_t* host_ids(uint32_t layer) const noexcept {
        return reinterpret_cast<const int32_t*>(host_slot_base(layer) + layout_.off_ids);
    }
    const float* host_weights(uint32_t layer) const noexcept {
        return reinterpret_cast<const float*>(host_slot_base(layer) + layout_.off_weights);
    }
    const float* host_latent_in(uint32_t layer) const noexcept {
        return reinterpret_cast<const float*>(host_slot_base(layer) + layout_.off_latent_in);
    }
    float* host_y_cpu_out(uint32_t layer) const noexcept {
        return reinterpret_cast<float*>(host_slot_base(layer) + layout_.off_y_cpu_out);
    }
    const float* dev_y_cpu_out(uint32_t layer) const noexcept {
        return reinterpret_cast<const float*>(dev_slot_base(layer) + layout_.off_y_cpu_out);
    }

    const uint32_t* dev_step_gen() const noexcept { return d_step_gen_; }
    uint32_t* dev_has_miss(uint32_t layer) const noexcept { return d_has_miss_ + layer; }
    uint32_t* dev_has_gpu_hits(uint32_t layer) const noexcept { return d_has_gpu_hits_ + layer; }
    float* dev_hit_weights() const noexcept { return d_hit_weights_; }

    // Promote stream accessors.
    void* promote_stream() const noexcept { return promote_stream_; }
    void* promote_ready_event() const noexcept { return promote_ready_ev_; }
    void* promote_done_event() const noexcept { return promote_done_ev_; }
    uint8_t* promote_stage_host() const noexcept { return promote_stage_.host_base(); }
    uint64_t promote_stage_capacity() const noexcept { return promote_stage_.capacity(); }

    bool init_attempted{false};
    DoorbellGraphPolicy policy{};
    BoundedGraphPoolBudget pool_budget{};
    uint32_t last_moe_block_idx{UINT32_MAX};

    // Pending async promotion state (always drained before run()/verify()/forward_token() exits).
    bool promote_in_flight{false};
    uint32_t promote_pending_cnt{0u};
    std::array<PendingPromoteMove, kDoorbellPromoMaxMoves> promote_pending{};

private:
    DoorbellControl* h_ctrl_{nullptr};
    DoorbellControl* d_ctrl_{nullptr};
    uint8_t* h_slots_{nullptr};
    uint8_t* d_slots_{nullptr};
    DoorbellSlotLayout layout_{};
    uint32_t num_layers_{0u};

    VramArena dev_arena_;
    uint32_t* d_step_gen_{nullptr};
    uint32_t* d_has_miss_{nullptr};
    uint32_t* d_has_gpu_hits_{nullptr};
    float* d_hit_weights_{nullptr};

    uint32_t* h_gen_ring_{nullptr};
    std::array<void*, kGenRingSlots> gen_events_{};
    std::array<bool, kGenRingSlots> gen_recorded_{};
    uint32_t gen_ring_idx_{0u};
    uint32_t next_gen_{1u};

    void* promote_stream_{nullptr};
    void* promote_ready_ev_{nullptr};
    void* promote_done_ev_{nullptr};
    PinnedArena promote_stage_;
};

}  // namespace extensa::models::mistral5::kernels
