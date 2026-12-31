#pragma once

// Mistral 5 Radix + Lazy v3 NVMe Prefix Cache Adapter.
// Wraps kit::PrefixCacheCoordinator + Mistral5KvPager with exact Mistral 5 Nano geometry:
// - 32 FP32 GDP recurrent states (32 * 989,184 B = 31,653,888 B = 30.1875 MiB)
// - 8 DSA layers paged FP8 KV + Indexer K (5.15625 MiB / 1K page) + optional MTP DSA layer
// - Implements real radix_cache_stats() (replacing Mistral5Engine's {} stub in Stage 2).

#include "extensa/kit/prefix_cache_coordinator.hpp"
#include "extensa/models/mistral5/kv_pager.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace extensa::models::mistral5 {

inline constexpr uint32_t kMistral5GdpLayers = 32u;
inline constexpr uint64_t kMistral5GdpLayerStateBytesFp32 = 989184ull;    // 786,432 B S + 202,752 B ring
inline constexpr uint64_t kMistral5GdpTotalStateBytesFp32 = 31653888ull;  // 32 * 989,184 B = 30.1875 MiB
inline constexpr uint64_t kMistral5MtpLastHiddenBytes = 12288ull;         // 3,072 * 4 B FP32

// Encode model-namespaced kv_mode bitmask for DiskPrefixCacheContext (v3 .kvpg format, non-overlapping w/ Qwen4 0/1).
inline constexpr uint32_t encode_mistral5_kv_mode(KvPageLayout layout,
                                                  bool include_mtp,
                                                  bool mtp_fp8_kv = false,
                                                  bool gdp_fp16 = false) noexcept {
    uint32_t mode = 0x10u;
    switch (layout) {
        case KvPageLayout::Fp8Interleaved528: mode = 0x10u; break;
        case KvPageLayout::Fp8Split512_16: mode = 0x11u; break;
        case KvPageLayout::Bf16Interleaved1024: mode = 0x12u; break;
    }
    if (include_mtp) mode |= 0x100u;
    if (include_mtp && mtp_fp8_kv) mode |= 0x400u;
    if (gdp_fp16) mode |= 0x200u;
    return mode;
}

// Engine state callbacks for Mistral 5's 32 GDP recurrent states (+ optional DFlash2 ring) and reset hook.
struct Mistral5StateOps {
    void* ctx{nullptr};
    bool (*capture_gdp_state)(void* ctx, std::vector<uint8_t>& out_state, std::string& err){nullptr};
    bool (*restore_gdp_state)(void* ctx, const uint8_t* state, uint64_t bytes, int32_t pos, std::string& err){nullptr};
    bool (*capture_dflash_ring)(void* ctx, std::vector<uint8_t>& out_dflash, std::string& err){nullptr};
    bool (*restore_dflash_ring)(void* ctx, const uint8_t* data, uint64_t bytes, std::string& err){nullptr};
    bool (*reset_live_state)(void* ctx, std::string& err){nullptr};
};

struct Mistral5CacheConfig {
    uint64_t ram_budget_bytes{512ull << 20};
    uint32_t max_ram_checkpoints{24u};
    uint32_t max_turn_anchors{8u};
    uint64_t model_fingerprint{0};
    uint64_t gdp_state_bytes{kMistral5GdpTotalStateBytesFp32};
    uint64_t dflash_ring_bytes{0};
    bool gdp_state_fp16{false};
    bool include_mtp_in_pages{false};
    uint32_t min_materialize_tokens{256u};
    DiskPrefixCacheOptions disk_opts{};
};

class Mistral5CacheAdapter {
public:
    Mistral5CacheAdapter() = default;
    ~Mistral5CacheAdapter() { close(); }

    Mistral5CacheAdapter(const Mistral5CacheAdapter&) = delete;
    Mistral5CacheAdapter& operator=(const Mistral5CacheAdapter&) = delete;

    bool configure(const Mistral5CacheConfig& cfg,
                   Mistral5KvPager* pager,
                   const Mistral5StateOps& state_ops,
                   std::string& err,
                   DiskPrefixCache::FreeSpaceFn free_space_fn = {});

    void close();
    bool clear(bool clear_disk = false, std::string* err = nullptr);
    void invalidate_live_kv();
    void note_live_history(const std::vector<int32_t>& history);

    // Capture a lightweight 30.19 MiB FP32 GDP-only turn anchor (0 B KV pages duplicated!).
    bool capture_turn_anchor(const std::vector<int32_t>& tokens,
                             std::string& err,
                             const std::vector<ImageSpanKey>& image_spans = {});

    // Capture a full deduplicated RAM checkpoint (shared_ptr 1K pages; 0 B active SSD writes in Lazy mode).
    bool capture_checkpoint(const std::vector<int32_t>& tokens,
                            CheckpointPinRole role,
                            std::string& err,
                            const std::vector<ImageSpanKey>& image_spans = {});

    // Lookup longest matching prefix (ExactLive -> TurnAnchorRewind -> RadixRam -> RadixNvme -> Cold) and restore.
    bool lookup_and_restore(const std::vector<int32_t>& prompt,
                            bool allow_exact,
                            kit::PrefixLookupResult& out,
                            std::string& err,
                            const std::vector<ImageSpanKey>& prompt_image_spans = {},
                            bool materialize_outgoing_on_diverge = true);

    // Flush active live leaf + dirty materialized RAM leaves to v3 NVMe `.kvpg` on `--idle-sleep` / shutdown.
    bool flush_for_idle_sleep(std::string& err, uint32_t* out_flushed_ckpts = nullptr);

    // Real RadixCacheStats implementation for Mistral5Engine::radix_cache_stats() & /metrics.
    RadixCacheStats radix_cache_stats() const;
    kit::PrefixCoordinatorDiagnostics diagnostics() const;
    uint32_t kv_mode() const noexcept { return kv_mode_; }
    uint64_t live_kv_epoch() const noexcept { return coord_.live_kv_epoch(); }

private:
    kit::PrefixCacheOps make_ops();

    Mistral5CacheConfig cfg_{};
    Mistral5KvPager* pager_{nullptr};
    Mistral5StateOps state_ops_{};
    uint32_t kv_mode_{0u};
    bool mtp_in_pages_{false};
    kit::PrefixCacheCoordinator coord_;
};

}  // namespace extensa::models::mistral5
