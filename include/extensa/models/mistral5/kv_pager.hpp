#pragma once

// Elastic Demand-Paged KV + Sliding Hot VRAM Window + Zero-Copy Host-Mapped FP8 Overflow
// for Mistral 5 Nano (8 DSA layers + optional 1 MTP DSA layer).
//
// Invariants:
// - 0 MiB static KV/Indexer allocation at init() — allocates only device pointer tables (<= 32 KiB @ 1M ctx).
// - Indexer K (1.03125 MiB/page main, 0.1289 MiB/page MTP) stays ALWAYS VRAM-resident, carved from tail
//   unpinned expert slots at exact 3 main pages/slot (97.1% packing) and 24 MTP pages/slot.
// - Main FP8 KV (4.125 MiB/page) keeps sink page 0 + newest (W_hot - 1) pages in VRAM (8/16/32/64 pages on
//   8/12/16/32 GB tiers) and spills older middle pages transparently to cudaHostAllocMapped UVA host RAM.
// - Supports both interleaved DsaFp8KvRow (528 B/tok) and aligned 512 B codes + 16 B scales sub-page layout
//   (identical 528 KiB/layer/page, 0 KLD, eliminates 128B PCIe sector overfetch on random top-2048 gathers).
// - CUDA-Graph-safe: device base pointers (d_kv_pages_, d_idx_pages_) never change after init(), and
//   d_kv_pages_[pg] updates are strictly gated to step/chunk boundaries (never mid-graph!).

#include "extensa/models/mistral5/ops_dsa.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace extensa::models::mistral5 {

enum class KvPageLayout : uint8_t {
    Fp8Interleaved528 = 0,  // DsaFp8KvRow[1024] per layer (528 B/tok)
    Fp8Split512_16 = 1,     // codes[1024 * 512 B] (128B-aligned) + scales[1024 * 16 B] per layer (528 B/tok)
    Bf16Interleaved1024 = 2,
};

enum class KvPageResidence : uint8_t {
    Unallocated = 0,
    Vram = 1,
    HostMapped = 2,
};

// Recommended sliding hot VRAM KV window W_hot (in 1,024-token pages) per GPU tier:
//   <= 10 GiB (8 GB RTX 5060)  ->  8 pages (33 MiB)
//   <= 14 GiB (12 GB RTX 5070) -> 16 pages (66 MiB)
//   <= 20 GiB (16 GB 5070 Ti)  -> 32 pages (132 MiB)
//   >  20 GiB (32 GB RTX 5090) -> 64 pages (264 MiB)
inline constexpr uint32_t default_hot_vram_window_pages(uint64_t vram_total_bytes) noexcept {
    if (vram_total_bytes <= (10ull << 30)) return 8u;
    if (vram_total_bytes <= (14ull << 30)) return 16u;
    if (vram_total_bytes <= (20ull << 30)) return 32u;
    return 64u;
}

// Injectable low-level memory backend (defaults to CUDA runtime; CPU tests inject a pure host-RAM backend).
struct KvPagerMemoryOps {
    void* ctx{nullptr};

    // Allocate/free device pointer tables (tiny: max_pages * sizeof(uint8_t*)).
    bool (*alloc_dev)(void* ctx, void*& out_ptr, uint64_t bytes, std::string& err){nullptr};
    void (*free_dev)(void* ctx, void* ptr){nullptr};

    // Allocate/free zero-copy UVA host-mapped pinned memory (`cudaHostAllocMapped`).
    bool (*alloc_host_mapped)(void* ctx,
                              void*& out_host,
                              void*& out_dev,
                              uint64_t bytes,
                              std::string& err,
                              bool* out_oom){nullptr};
    void (*free_host_mapped)(void* ctx, void* host_ptr){nullptr};

    // Carve `num_slots` contiguous tail unpinned expert slots from the MoE VRAM cache; returns base device ptr.
    // Returns nullptr when fewer than `num_slots` unpinned slots can be carved above the expert floor.
    uint8_t* (*carve_expert_slots)(void* ctx, uint32_t num_slots){nullptr};

    // Reclaim all carved tail expert slots on reset() / release().
    void (*reclaim_all_expert_slots)(void* ctx){nullptr};

    // Copies between host and device memory (used strictly at step/chunk boundaries).
    bool (*copy_h2d)(void* ctx, void* dst_dev, const void* src_host, uint64_t bytes, std::string& err){nullptr};
    bool (*copy_d2h)(void* ctx, void* dst_host, const void* src_dev, uint64_t bytes, std::string& err){nullptr};
    bool (*copy_d2d)(void* ctx, void* dst_dev, const void* src_dev, uint64_t bytes, std::string& err){nullptr};
};

// Default CUDA memory backend (uses cuda_alloc_pinned_mapped / cuda_copy_h2d / cuda_copy_d2h).
// Caller supplies `carve_expert_slots` and `reclaim_all_expert_slots` wired to Mistral5Engine's cache_.
KvPagerMemoryOps make_cuda_kv_pager_ops(void* slot_ctx,
                                        uint8_t* (*carve_fn)(void*, uint32_t),
                                        void (*reclaim_fn)(void*));

struct Mistral5KvPagerConfig {
    uint32_t max_ctx_tokens{131072u};
    uint32_t num_dsa_layers{8u};
    bool mtp_enabled{false};
    bool mtp_fp8_kv{false};
    KvPageLayout main_layout{KvPageLayout::Fp8Split512_16};
    uint64_t expert_slot_bytes{3342336ull};  // exact Mistral 5 routed slot = 3.1875 MiB
    uint32_t hot_vram_window_pages{8u};      // W_hot (0 = pure host-mapped KV, 100% Indexer K in VRAM)
    bool allow_host_mapped_kv{true};
    bool allow_host_mapped_mtp_kv{true};
    uint32_t max_host_kv_pages{0u};          // 0 = unbounded up to max_pages
    uint32_t host_pool_keep_pages{16u};      // recycled host-mapped pages retained across reset()
};

struct Mistral5KvPagerStats {
    uint32_t max_pages{0};
    uint32_t allocated_pages{0};
    uint32_t vram_kv_pages{0};
    uint32_t host_kv_pages{0};
    uint32_t vram_idx_pages{0};
    uint32_t vram_mtp_kv_pages{0};
    uint32_t host_mtp_kv_pages{0};
    uint32_t vram_mtp_idx_pages{0};
    uint32_t carved_expert_slots{0};
    uint64_t vram_kv_bytes{0};
    uint64_t host_kv_bytes{0};
    uint64_t vram_idx_bytes{0};
    uint64_t host_evictions{0};
    bool any_host_kv_page{false};
};

class Mistral5KvPager {
public:
    static constexpr uint32_t kPageTokens = 1024u;
    static constexpr uint32_t kPageShift = 10u;
    static constexpr uint32_t kPageMask = kPageTokens - 1u;
    static constexpr uint64_t kFp8RowBytes = 528ull;
    static constexpr uint64_t kFp8SplitCodesBytes = 512ull * kPageTokens;   // 512 KiB (exact 128B/512B aligned)
    static constexpr uint64_t kFp8SplitScalesBytes = 16ull * kPageTokens;   // 16 KiB
    static constexpr uint64_t kBf16RowBytes = 1024ull;
    static constexpr uint64_t kIdxRowBytes = 132ull;

    Mistral5KvPager() = default;
    ~Mistral5KvPager() { release(); }

    Mistral5KvPager(const Mistral5KvPager&) = delete;
    Mistral5KvPager& operator=(const Mistral5KvPager&) = delete;

    // Initialize pointer tables only (0 MiB static KV/Indexer allocation).
    bool init(const Mistral5KvPagerConfig& cfg, const KvPagerMemoryOps& ops, std::string& err);

    // Release all host-mapped pages, device pointer tables, and reclaim carved expert slots.
    void release();

    // Reset active context back to 0 tokens, reclaiming 100% of carved VRAM expert slots.
    bool reset(std::string& err);

    // CUDA Graph boundary guards: calling ensure_pages() or evict_hot_page_to_host() inside an
    // active graph/decode step fails fast so d_kv_pages_ is NEVER mutated mid-replay.
    void begin_graph_step() noexcept { in_graph_step_ = true; }
    void end_graph_step() noexcept { in_graph_step_ = false; }
    bool in_graph_step() const noexcept { return in_graph_step_; }

    // Demand-allocate pages [0 .. needed_pages - 1] strictly at a step/chunk boundary.
    // - Indexer K pages are carved from tail expert slots (3 main pages/slot, 24 MTP pages/slot).
    // - Main KV pages use VRAM up to W_hot (preserving sink page 0 + newest W_hot - 1 pages) and
    //   transparently evict older middle pages to cudaHostAllocMapped UVA host RAM.
    bool ensure_pages_for_tokens(uint32_t needed_tokens, std::string& err);
    bool ensure_pages(uint32_t needed_pages, std::string& err);

    // Explicitly shed one non-sink VRAM KV page to host-mapped RAM (e.g. under NVML VRAM floor pressure).
    // Returns false with `err` on error; sets `out_evicted = false` if no non-sink VRAM page exists.
    bool shed_one_vram_kv_page_to_host(bool& out_evicted, std::string& err);

    // Packed 1,024-token page export/import for RadixPrefixCache & DiskPrefixCache v3 (.kvpg):
    // Layout: [main_kv (8 * main_kv_layer_stride)] [main_idx (8 * idx_layer_stride)]
    //         [optional mtp_kv (mtp_kv_layer_stride)] [optional mtp_idx (idx_layer_stride)]
    // Set `include_mtp = false` to pack/restore main KV + Indexer K only even when `mtp_enabled()` is true.
    uint64_t packed_page_bytes(bool include_mtp = true) const noexcept;
    bool export_packed_page(uint32_t page_idx,
                            uint8_t* dst_host,
                            uint64_t expected_bytes,
                            std::string& err,
                            bool include_mtp = true) const;
    bool import_packed_page(uint32_t page_idx,
                            const uint8_t* src_host,
                            uint64_t bytes,
                            std::string& err,
                            bool include_mtp = true);

    // Kernel views ready to pass directly to ops_dsa.cu (stable base pointers -> 0 graph recapture!).
    kernels::DsaKvView main_kv_view(uint32_t dsa_layer) const noexcept;
    kernels::DsaIdxKvView main_idx_view(uint32_t dsa_layer) const noexcept;
    kernels::DsaKvView mtp_kv_view() const noexcept;
    kernels::DsaIdxKvView mtp_idx_view() const noexcept;

    uint32_t max_pages() const noexcept { return max_pages_; }
    uint32_t allocated_pages() const noexcept { return allocated_pages_; }
    uint32_t hot_vram_window() const noexcept { return active_hot_vram_window_pages_; }
    KvPageLayout main_layout() const noexcept { return cfg_.main_layout; }
    bool mtp_enabled() const noexcept { return cfg_.mtp_enabled; }
    bool mtp_fp8_kv() const noexcept { return cfg_.mtp_fp8_kv; }
    bool any_host_kv_page() const noexcept { return host_kv_pages_ > 0u || host_mtp_kv_pages_ > 0u; }
    KvPageResidence main_kv_residence(uint32_t page_idx) const noexcept;
    KvPageResidence main_idx_residence(uint32_t page_idx) const noexcept;
    KvPageResidence mtp_kv_residence(uint32_t page_idx) const noexcept;
    uint8_t* const* device_kv_page_table() const noexcept { return d_kv_pages_; }
    uint8_t* const* device_idx_page_table() const noexcept { return d_idx_pages_; }

    uint64_t main_kv_page_bytes() const noexcept { return main_kv_layer_stride_ * cfg_.num_dsa_layers; }
    uint64_t main_idx_page_bytes() const noexcept { return idx_layer_stride_ * cfg_.num_dsa_layers; }
    uint64_t mtp_kv_page_bytes() const noexcept { return cfg_.mtp_enabled ? mtp_kv_layer_stride_ : 0ull; }
    uint64_t mtp_idx_page_bytes() const noexcept { return cfg_.mtp_enabled ? idx_layer_stride_ : 0ull; }

    // Packing constants derived from expert_slot_bytes.
    uint32_t main_idx_pages_per_slot() const noexcept;
    uint32_t mtp_idx_pages_per_slot() const noexcept;

    Mistral5KvPagerStats stats() const noexcept;

private:
    struct HostMappedBuf {
        void* host{nullptr};
        void* dev{nullptr};
    };

    struct PageEntry {
        KvPageResidence kv_res{KvPageResidence::Unallocated};
        uint8_t* kv_dev{nullptr};
        void* kv_host{nullptr};  // non-null iff kv_res == HostMapped

        KvPageResidence idx_res{KvPageResidence::Unallocated};
        uint8_t* idx_dev{nullptr};

        KvPageResidence mtp_kv_res{KvPageResidence::Unallocated};
        uint8_t* mtp_kv_dev{nullptr};
        void* mtp_kv_host{nullptr};

        KvPageResidence mtp_idx_res{KvPageResidence::Unallocated};
        uint8_t* mtp_idx_dev{nullptr};

        uint64_t touch_seq{0};
    };

    bool alloc_main_idx_vram_page(uint8_t*& out_dev, std::string& err);
    bool alloc_mtp_idx_vram_page(uint8_t*& out_dev, std::string& err);
    bool alloc_main_kv_vram_page(uint8_t*& out_dev);
    bool alloc_mtp_kv_vram_page(uint8_t*& out_dev);
    bool acquire_host_mapped(std::vector<HostMappedBuf>& pool, uint64_t bytes, HostMappedBuf& out, std::string& err);
    void recycle_host_mapped(std::vector<HostMappedBuf>& pool, HostMappedBuf buf);
    bool update_device_table_entry(uint8_t** dev_table, uint32_t page_idx, uint8_t* ptr, std::string& err);
    bool evict_victim_vram_kv_page(uint32_t exclude_page, uint8_t*& out_reusable_vram_ptr, std::string& err);
    bool evict_victim_vram_mtp_kv_page(uint32_t exclude_page, uint8_t*& out_reusable_vram_ptr, std::string& err);
    bool allocate_one_page(uint32_t page_idx, bool outside_hot_window, std::string& err);

    Mistral5KvPagerConfig cfg_{};
    KvPagerMemoryOps ops_{};
    bool initialized_{false};
    bool in_graph_step_{false};

    uint32_t max_pages_{0};
    uint32_t allocated_pages_{0};
    uint32_t active_hot_vram_window_pages_{0};
    uint64_t main_kv_layer_stride_{0};
    uint64_t idx_layer_stride_{0};
    uint64_t mtp_kv_layer_stride_{0};

    uint8_t** d_kv_pages_{nullptr};
    uint8_t** d_idx_pages_{nullptr};
    uint8_t** d_mtp_kv_pages_{nullptr};
    uint8_t** d_mtp_idx_pages_{nullptr};

    std::vector<PageEntry> pages_;
    std::vector<uint8_t*> free_main_kv_vram_;
    std::vector<uint8_t*> free_main_idx_vram_;
    std::vector<uint8_t*> free_mtp_kv_vram_;
    std::vector<uint8_t*> free_mtp_idx_vram_;
    std::vector<HostMappedBuf> free_main_kv_host_;
    std::vector<HostMappedBuf> free_mtp_kv_host_;

    uint32_t vram_kv_pages_{0};
    uint32_t host_kv_pages_{0};
    uint32_t vram_idx_pages_{0};
    uint32_t vram_mtp_kv_pages_{0};
    uint32_t host_mtp_kv_pages_{0};
    uint32_t vram_mtp_idx_pages_{0};
    uint32_t carved_expert_slots_{0};
    uint64_t host_evictions_{0};
    uint64_t touch_seq_{0};
};

}  // namespace extensa::models::mistral5
