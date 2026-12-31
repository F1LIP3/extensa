#pragma once

// Unified Multi-Model Radix + Lazy v3 NVMe Prefix Cache Coordinator (Qwen4 + Mistral 5).
// - Zero virtual dispatch: interacts with engine KV/recurrent state via plain function pointers.
// - Supports lightweight recurrent-state-only live-KV turn anchors (e.g. 30.19 MiB FP32 GDP state,
//   0 B KV duplicated) for ~4 ms 1..8-turn rewinds without duplicating KV pages in RAM.
// - Supports deduplicated 1,024-token multi-branch RAM checkpoints + lazy v3 content-addressed
//   .kvpg NVMe persistence (0 B SSD writes during active turns; flushes on idle-sleep / shutdown /
//   RAM eviction).

#include "extensa/core/disk_prefix_cache.hpp"
#include "extensa/core/radix_prefix_cache.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace extensa::kit {

enum class PrefixCacheHitMode : uint8_t {
    Cold = 0,
    ExactLive,
    TurnAnchorRewind,
    RadixRam,
    RadixNvme,
};

const char* prefix_cache_hit_mode_name(PrefixCacheHitMode mode) noexcept;

struct PrefixCacheCoordinatorConfig {
    uint64_t ram_budget_bytes{512ull << 20};
    uint32_t max_ram_checkpoints{32u};
    uint32_t max_turn_anchors{8u};
    uint32_t kv_page_tokens{1024u};
    uint64_t kv_page_bytes{0};
    uint64_t state_bytes{0};
    uint64_t dflash_ring_bytes{0};
    uint32_t min_materialize_tokens{256u};
};

// Plain function-pointer callbacks binding an engine (Qwen4 or Mistral 5) at request boundaries.
struct PrefixCacheOps {
    void* ctx{nullptr};

    // Capture current recurrent state (GDP / GDN) into `out_state` (and optional `out_dflash`).
    bool (*capture_state)(void* ctx,
                          std::vector<uint8_t>& out_state,
                          std::vector<uint8_t>& out_dflash,
                          std::string& err){nullptr};

    // Restore recurrent state from checkpoint into live engine state.
    bool (*restore_state)(void* ctx,
                          const uint8_t* state_data,
                          uint64_t state_bytes,
                          const uint8_t* dflash_data,
                          uint64_t dflash_bytes,
                          int32_t pos,
                          std::string& err){nullptr};

    // Export one 1,024-token KV page (main KV + indexer + optional MTP) into `dst` (size `page_bytes`).
    bool (*export_kv_page)(void* ctx,
                           uint32_t page_idx,
                           uint8_t* dst,
                           uint64_t page_bytes,
                           std::string& err){nullptr};

    // Prepare engine KV storage for `num_pages` pages before streaming/restoring pages.
    bool (*prepare_kv_pages)(void* ctx, uint32_t num_pages, std::string& err){nullptr};

    // Import one 1,024-token KV page from `src` (size `page_bytes`) into engine KV storage.
    bool (*import_kv_page)(void* ctx,
                           uint32_t page_idx,
                           const uint8_t* src,
                           uint64_t page_bytes,
                           std::string& err){nullptr};

    // Reset live engine state (called on cold miss or before switching branches).
    bool (*reset_live)(void* ctx, std::string& err){nullptr};
};

struct PrefixLookupResult {
    PrefixCacheHitMode mode{PrefixCacheHitMode::Cold};
    uint32_t matched_tokens{0};
    bool restored_state{false};
    bool restored_kv{false};
    std::string miss_reason;
};

struct PrefixCoordinatorDiagnostics {
    PrefixCacheHitMode last_mode{PrefixCacheHitMode::Cold};
    std::string last_miss_reason{"none"};
    uint64_t turn_rewind_hits{0};
    uint64_t live_exact_hits{0};
    uint64_t ram_hits{0};
    uint64_t nvme_hits{0};
    uint64_t cold_misses{0};
    uint64_t idle_sleep_flushes{0};
    uint64_t active_turn_disk_writes{0};
    uint32_t gdp_only_anchors{0};
    uint64_t live_kv_epoch{1};
};

class PrefixCacheCoordinator {
public:
    PrefixCacheCoordinator() = default;
    ~PrefixCacheCoordinator() { close(); }

    PrefixCacheCoordinator(const PrefixCacheCoordinator&) = delete;
    PrefixCacheCoordinator& operator=(const PrefixCacheCoordinator&) = delete;

    bool configure(const PrefixCacheCoordinatorConfig& cfg,
                   const DiskPrefixCacheOptions& disk_opts,
                   const DiskPrefixCacheContext& disk_ctx,
                   std::string& err,
                   DiskPrefixCache::FreeSpaceFn free_space_fn = {});

    void close();
    bool clear(bool clear_disk = false, std::string* err = nullptr);

    // Advance live KV epoch and drop stale `state_only_live_kv` anchors (call on reset or branch switch).
    void invalidate_live_kv();

    // Update live history tracking (e.g. after prefill / decode appends tokens monotonically on current epoch).
    void note_live_history(const std::vector<int32_t>& live_tokens);

    // Capture a lightweight recurrent-state-only turn anchor (e.g. 30.19 MiB FP32 GDP state, 0 B KV duped)
    // bound to the current `live_kv_epoch_`. Evicts oldest anchor beyond `max_turn_anchors` if needed.
    bool capture_turn_anchor(const std::vector<int32_t>& tokens,
                             const PrefixCacheOps& ops,
                             std::string& err,
                             const std::vector<ImageSpanKey>& image_spans = {});

    // Materialize a full deduplicated RAM checkpoint (reusing immutable ancestor KV pages via shared_ptr).
    // Never writes to SSD in Lazy mode unless a RAM eviction spills a cold leaf.
    bool capture_checkpoint(const std::vector<int32_t>& tokens,
                            const PrefixCacheOps& ops,
                            CheckpointPinRole role,
                            std::string& err,
                            const std::vector<ImageSpanKey>& image_spans = {});

    // Lookup longest usable prefix across:
    //   1. ExactLive (`live_tokens_` prefix of `prompt`)
    //   2. TurnAnchorRewind (`state_only_live_kv` anchor matching `live_kv_epoch_`)
    //   3. RadixRam (materialized multi-branch checkpoint with matching `image_spans`)
    //   4. RadixNvme (lazy v3 `.kvpg` streaming restore)
    //   5. Cold reset
    // Before overwriting live KV with a diverging branch, optionally materializes the outgoing active leaf.
    bool lookup_and_restore(const std::vector<int32_t>& prompt,
                            bool allow_exact,
                            const PrefixCacheOps& ops,
                            PrefixLookupResult& out,
                            std::string& err,
                            const std::vector<ImageSpanKey>& prompt_image_spans = {},
                            bool materialize_outgoing_on_diverge = true);

    // Flush active live leaf (if materialized/eligible) + all dirty RAM leaves to v3 NVMe `.kvpg` on
    // `--idle-sleep` or shutdown, pruning superseded linear ancestors.
    bool flush_for_idle_sleep(const PrefixCacheOps* live_ops,
                              std::string& err,
                              uint32_t* out_flushed_ckpts = nullptr);

    RadixCacheStats stats() const;
    PrefixCoordinatorDiagnostics diagnostics() const;
    uint64_t live_kv_epoch() const { return live_kv_epoch_; }
    const RadixPrefixCache& radix() const { return radix_; }
    RadixPrefixCache& radix() { return radix_; }
    const DiskPrefixCache& disk() const { return disk_; }
    DiskPrefixCache& disk() { return disk_; }

private:
    uint32_t pages_for_tokens(uint32_t token_count) const;
    void evict_excess_turn_anchors(uint32_t max_keep);
    bool capture_checkpoint_impl(const std::vector<int32_t>& tokens,
                                 const PrefixCacheOps& ops,
                                 CheckpointPinRole role,
                                 std::string& err,
                                 const std::vector<ImageSpanKey>& image_spans,
                                 const PrefixCheckpoint* protect_ckpt);
    bool spill_evicted_leaf(const PrefixCheckpoint& victim, bool is_leaf, const std::vector<int32_t>& pending_tokens);

    PrefixCacheCoordinatorConfig cfg_{};
    RadixPrefixCache radix_;
    DiskPrefixCache disk_;
    std::vector<int32_t> live_tokens_;
    std::vector<ImageSpanKey> live_image_spans_;
    uint64_t live_kv_epoch_{1u};
    PrefixCoordinatorDiagnostics diag_{};
};

}  // namespace extensa::kit
