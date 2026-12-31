#pragma once

// Unified Zero-Virtual Exclusive 3-Tier Expert Manager (`VRAM ∩ Compact-RAM ∩ NVMe = ∅`):
//   1. CompactRamArena: 16-size-class lossless MXC2 compact RAM arena (~3.00 MiB/exp avg,
//      built on-the-fly straight from raw HF safetensors — 0 B written to SSD!).
//   2. SafetensorsColdReader: 4-SQE Linux io_uring O_DIRECT / Windows IOCP batched cold reader
//      supporting arbitrary unaligned safetensors tensor offsets via 4 KiB-aligned scratch spans.
//   3. HotEmbeddingCache: 192 MiB (32K-row) pread + POSIX_FADV_DONTNEED tok_embeddings cache
//      recovering +1.31 GiB RAM on <=32 GB hosts.
//   4. ExpertTierManager: Exclusive VRAM/RAM/SSD state machine with B7 LRFU (4-round victim lock),
//      demote-to-SSD policy, idle-tail promotion planner, and SlotLender(vacate_drop=true)
//      3-tier bulk-prefill vacation & post-ingest refill.

#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/kit/moe_cache.hpp"
#include "extensa/ops/cpu_mxfp4.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace extensa::kit {

enum class ExpertTier : uint8_t {
    Ssd = 0,
    Ram = 1,
    Vram = 2,
};

struct TensorSpan {
    uint32_t shard_index{0u};
    uint64_t file_offset{0ull};
    uint32_t nbytes{0u};
};

// Raw HF safetensors locations for one routed MXFP4 expert (4 independent tensors).
struct ExpertShardLoc {
    TensorSpan w1_nib{};
    TensorSpan w1_scale{};
    TensorSpan w2_nib{};
    TensorSpan w2_scale{};

    bool valid() const noexcept {
        return w1_nib.nbytes > 0u && w1_scale.nbytes > 0u &&
               w2_nib.nbytes > 0u && w2_scale.nbytes > 0u;
    }
};

// ---------------------------------------------------------------------------
// 1. 16-Size-Class Lossless MXC2 Compact RAM Arena
// ---------------------------------------------------------------------------
class CompactRamArena {
public:
    static constexpr uint32_t kNumClasses = 16u;
    static constexpr uint32_t kInvalidSlot = UINT32_MAX;

    CompactRamArena() = default;
    ~CompactRamArena();

    CompactRamArena(const CompactRamArena&) = delete;
    CompactRamArena& operator=(const CompactRamArena&) = delete;

    // Initialize 16 size classes calibrated to `(latent_dim, inter_dim)` up to `budget_bytes`.
    // Backing memory is allocated lazily in aligned chunks (hugepage-advised on Linux).
    bool init(uint32_t latent_dim,
              uint32_t inter_dim,
              uint64_t budget_bytes,
              std::string& err,
              uint64_t chunk_bytes = (64ull << 20));
    void release();

    // Allocate a slot in the smallest class `c` with `class_bytes[c] >= record_bytes`,
    // copy `record_bytes` from `src_compact`, and record `owner_gid`.
    // Returns encoded handle `(class_idx << 28) | (chunk_idx << 14) | slot_idx`, or `kInvalidSlot` if full.
    uint32_t allocate_and_copy(const uint8_t* src_compact,
                               size_t record_bytes,
                               uint32_t owner_gid,
                               bool allow_larger_class_borrow = true);

    // Reserve a slot without copying payload bytes so startup preload can fault THP pages and
    // memcpy records in parallel across worker threads. Caller MUST write `record_bytes` to `*out_dst`.
    uint32_t allocate_slot_uninitialized(size_t record_bytes,
                                         uint32_t owner_gid,
                                         uint8_t** out_dst,
                                         bool allow_larger_class_borrow = true);

    // Free a previously allocated handle so its slot can be reused in O(1).
    void free_slot(uint32_t handle) noexcept;

    // Pointer to compact MXC2 record bytes for a live handle (nullptr if invalid).
    const uint8_t* record_ptr(uint32_t handle) const noexcept;
    uint8_t* record_ptr_mut(uint32_t handle) noexcept;
    uint32_t record_owner(uint32_t handle) const noexcept;
    size_t record_payload_bytes(uint32_t handle) const noexcept;
    size_t slot_capacity_bytes(uint32_t handle) const noexcept;

    // Decode a resident compact handle back into a canonical GPU slot buffer.
    bool expand_to_canonical(uint32_t handle, uint8_t* dst_canonical, size_t dst_capacity) const;

    // Estimate how many average compact records fit in `budget_bytes` (for capacity planning).
    static uint32_t estimate_slot_capacity(uint32_t latent_dim, uint32_t inter_dim, uint64_t budget_bytes) noexcept;

    uint32_t latent_dim() const noexcept { return latent_dim_; }
    uint32_t inter_dim() const noexcept { return inter_dim_; }
    uint64_t budget_bytes() const noexcept { return budget_bytes_; }
    uint64_t chunk_bytes() const noexcept { return chunk_bytes_; }
    uint64_t allocated_bytes() const noexcept { return allocated_bytes_; }
    uint64_t live_payload_bytes() const noexcept { return live_payload_bytes_; }
    uint32_t live_count() const noexcept { return live_count_; }
    size_t class_slot_bytes(uint32_t cls) const noexcept {
        return (cls < kNumClasses) ? class_bytes_[cls] : 0u;
    }
    uint32_t class_for_bytes(size_t record_bytes) const noexcept { return choose_class(record_bytes); }
    static uint32_t handle_size_class(uint32_t h) noexcept {
        return (h == kInvalidSlot) ? kNumClasses : handle_class(h);
    }
    size_t min_chunk_bytes_for_class(uint32_t cls) const noexcept;
    bool has_capacity_in_or_above(uint32_t min_cls) const noexcept;
    bool has_free_capacity() const noexcept;
    uint64_t reclaim_empty_chunks(uint64_t min_bytes_needed = UINT64_MAX) noexcept;
    struct WarmReclaimPlan {
        uint32_t src_cls{kNumClasses};
        uint32_t src_chunk{0u};
        bool same_class_relocate{false};
        std::vector<uint32_t> evict_gids;
        std::vector<uint32_t> keep_gids;
    };

    bool plan_warm_preserving_reclaim(uint32_t base_cls,
                                      float cand_lrfu,
                                      std::span<const float> expert_lrfu,
                                      std::span<const uint32_t> gid_last_hit_round,
                                      uint32_t current_round,
                                      uint32_t lock_rounds,
                                      std::span<const uint32_t> protected_gids,
                                      WarmReclaimPlan& out) const;
    uint32_t relocate_slot_within_class(uint32_t old_handle, uint32_t exclude_chunk) noexcept;

    bool pick_drain_chunk(uint32_t max_cls_exclusive,
                          std::vector<uint32_t>& out_resident_gids,
                          std::span<const uint32_t> gid_last_hit_round = {},
                          uint32_t current_round = 0u,
                          uint32_t lock_rounds = 0u,
                          std::span<const uint32_t> protected_gids = {},
                          bool only_cold_chunks = false) const;

private:
    static constexpr uint32_t kMaxChunksPerClass = 16382u;
    static constexpr uint32_t kMaxSlotsPerChunk = 16383u;

    struct Chunk {
        uint8_t* base{nullptr};
        size_t bytes{0u};
        uint32_t slots{0u};
        uint32_t live_slots{0u};
        std::vector<uint32_t> free_slots;
        std::vector<uint32_t> owners;
        std::vector<uint32_t> payload_bytes;
    };

    struct SizeClass {
        std::vector<Chunk> chunks;
    };

    static constexpr uint32_t pack_handle(uint32_t cls, uint32_t chunk_idx, uint32_t slot) noexcept {
        return ((cls & 0xFu) << 28) | ((chunk_idx & 0x3FFFu) << 14) | (slot & 0x3FFFu);
    }
    static constexpr uint32_t handle_class(uint32_t h) noexcept { return h >> 28; }
    static constexpr uint32_t handle_chunk(uint32_t h) noexcept { return (h >> 14) & 0x3FFFu; }
    static constexpr uint32_t handle_slot(uint32_t h) noexcept { return h & 0x3FFFu; }

    uint32_t choose_class(size_t record_bytes) const noexcept;
    bool grow_class(uint32_t cls);

    uint32_t latent_dim_{0u};
    uint32_t inter_dim_{0u};
    uint64_t budget_bytes_{0ull};
    uint64_t chunk_bytes_{64ull << 20};
    uint64_t allocated_bytes_{0ull};
    uint64_t live_payload_bytes_{0ull};
    uint32_t live_count_{0u};
    std::array<size_t, kNumClasses> class_bytes_{};
    std::array<SizeClass, kNumClasses> classes_{};
};

// ---------------------------------------------------------------------------
// 2. Zero-Repack 4-SQE Safetensors Cold Reader (Linux io_uring O_DIRECT / Win IOCP)
// ---------------------------------------------------------------------------
class SafetensorsColdReader {
public:
    SafetensorsColdReader();
    ~SafetensorsColdReader();

    SafetensorsColdReader(const SafetensorsColdReader&) = delete;
    SafetensorsColdReader& operator=(const SafetensorsColdReader&) = delete;

    // Open shard files for direct batched async reads (O_DIRECT on Linux / FILE_FLAG_NO_BUFFERING
    // on Windows; automatically falls back to buffered pread if filesystem rejects O_DIRECT).
    bool init(const std::vector<std::string>& shard_paths,
              uint32_t total_experts,
              uint32_t latent_dim,
              uint32_t inter_dim,
              uint32_t max_batch_experts,
              bool use_direct_io,
              std::string& err,
              uint32_t codec_threads = 0u);
    void close();

    // Register an individual expert's 4 tensor spans.
    void register_expert(uint32_t gid, const ExpertShardLoc& loc);

    // Populate all Mistral 5 Nano trunk (+ optional MTP) routed expert locations directly from an
    // opened SafeTensorsArchive. Returns number of experts indexed.
    uint32_t index_mistral5_archive(const SafeTensorsArchive& archive,
                                    uint32_t num_moe_layers,
                                    uint32_t experts_per_layer,
                                    const std::vector<uint32_t>& moe_layer_indices,
                                    bool include_mtp,
                                    std::string& err);

    // Fetch up to `max_batch_experts` cold experts in a SINGLE batched 4-SQE-per-expert I/O call
    // and losslessly compact-encode each expert directly into `out_compact_ptrs[i]`
    // (each buffer must have capacity >= `compact_mxfp4_max_bytes(latent, inter)`).
    // Writes exact encoded byte lengths to `out_encoded_bytes[i]`.
    bool fetch_and_compact_batch(const uint32_t* gids,
                                 uint32_t count,
                                 uint8_t* const* out_compact_ptrs,
                                 size_t out_buf_capacity,
                                 size_t* out_encoded_bytes,
                                 std::string& err);

    // Fetch up to `count` cold experts in batched 4-SQE-per-expert I/O calls directly into
    // contiguous canonical GPU slot buffers (`dst_canon_slab + i * slot_bytes`) with ZERO
    // compact encode/decode round-trip (used by 3-tier bulk prefill and post-ingest refill).
    bool fetch_raw_canonical_batch(const uint32_t* gids,
                                   uint32_t count,
                                   uint8_t* dst_canon_slab,
                                   size_t slot_bytes,
                                   std::string& err);

    // Same zero-round-trip raw canonical fetch into caller-specified per-expert destination pointers.
    bool fetch_raw_canonical_ptrs(const uint32_t* gids,
                                  uint32_t count,
                                  uint8_t* const* dst_canon_ptrs,
                                  size_t slot_bytes,
                                  std::string& err,
                                  bool use_parallel_copy = true);

    // Multi-thread parallel O_DIRECT read of `count` cold experts directly into caller-provided
    // canonical GPU slot buffers (`dst_canon_ptrs[i]`, each >= `slot_bytes`). Uses its own
    // persistent aligned bounce pool + worker threads (independent of `pool_` and `store_` so
    // callers can run RAM `expand_to_canonical` concurrently on `pool_`), unlocking parallel
    // kernel dm-crypt (LUKS) decryption above the single-ring io_uring ceiling. 100% CUDA-free
    // and Windows-portable (0 B written to SSD).
    bool fetch_raw_canonical_parallel(const uint32_t* gids,
                                      uint32_t count,
                                      uint8_t* const* dst_canon_ptrs,
                                      size_t slot_bytes,
                                      uint32_t num_threads,
                                      std::string& err,
                                      const std::atomic<bool>* cancel_flag = nullptr) const;

    // Read up to `max_batch()` experts via coalesced O_DIRECT (or Windows IOCP) into a caller-owned
    // 4 KiB-aligned scratch bank (`bank_bytes >= scratch_bank_bytes()`), populating `out_part_ptrs`
    // with `4 * chunk` pointers `[w1, w1_scale, w2, w2_scale]` per expert. Used by double-buffered
    // parallel startup preload to overlap NVMe reads with CodecPool MXC2 encoding and async H2D.
    bool read_raw_chunk_into_bank(const uint32_t* gids,
                                  uint32_t chunk,
                                  uint8_t* bank_base,
                                  size_t bank_bytes,
                                  std::vector<const uint8_t*>& out_part_ptrs,
                                  std::string& err);

    // Execute `fn(0..count-1)` across the persistent worker pool (0% idle CPU burn via CV sleep).
    template <class Fn>
    void parallel_for(uint32_t count, Fn&& fn) {
        if (count == 0u) return;
        if (count == 1u) {
            fn(0u);
            return;
        }
        using FnT = std::remove_reference_t<Fn>;
        auto thunk = [](uint32_t idx, void* ctx) { (*static_cast<FnT*>(ctx))(idx); };
        run_parallel(count, thunk, static_cast<void*>(&fn));
    }

    // Launch `fn(0..count-1)` asynchronously on background workers so caller can overlap NVMe I/O;
    // MUST be paired with `wait_parallel_async()` before `fn` goes out of scope or another pool call runs.
    template <class Fn>
    void launch_parallel_async(uint32_t count, Fn& fn) {
        if (count == 0u) return;
        using FnT = std::remove_reference_t<Fn>;
        auto thunk = [](uint32_t idx, void* ctx) { (*static_cast<FnT*>(ctx))(idx); };
        start_parallel_async(count, thunk, static_cast<void*>(&fn));
    }
    void wait_parallel_async();

    bool is_open() const noexcept { return open_; }
    bool direct_io() const noexcept { return store_.direct_io(); }
    uint64_t total_bytes_read() const noexcept {
        return bytes_read_ + parallel_bytes_read_.load(std::memory_order_relaxed);
    }
    uint64_t total_experts_read() const noexcept {
        return experts_read_ + parallel_experts_read_.load(std::memory_order_relaxed);
    }
    uint64_t coalesced_io_reqs() const noexcept { return coalesced_io_reqs_; }
    uint64_t uncoalesced_io_spans() const noexcept { return uncoalesced_io_spans_; }
    uint32_t max_batch() const noexcept { return max_batch_; }
    uint32_t latent_dim() const noexcept { return latent_dim_; }
    uint32_t inter_dim() const noexcept { return inter_dim_; }
    size_t scratch_per_expert_bytes() const noexcept { return scratch_per_expert_; }
    size_t scratch_bank_bytes() const noexcept { return scratch_per_expert_ * static_cast<size_t>(max_batch_); }
    const std::vector<std::string>& shard_paths() const noexcept { return shard_paths_; }
    const std::vector<ExpertShardLoc>& locations() const noexcept { return locs_; }
    const ExpertShardLoc& location(uint32_t gid) const noexcept { return locs_[gid]; }

private:
    struct CodecPool;
    struct ParallelIoPool;
    static constexpr size_t kAlign = 4096u;
    static constexpr uint64_t kCoalesceMaxGap = 4096ull;
    static constexpr uint64_t kCoalesceMaxReadBytes = 8ull << 20;
    struct EofReadReq {
        uint32_t shard_index;
        uint64_t offset;
        uint32_t nbytes;
        uint8_t* dst;
    };
    struct AlignedSpan {
        uint32_t expert_idx;
        uint32_t part_idx;
        uint32_t shard_idx;
        uint64_t raw_off;
        uint64_t aligned_off;
        uint64_t aligned_end;
        uint32_t nbytes;
    };
    bool read_eof_span_buffered(uint32_t shard_idx, uint64_t offset, uint32_t nbytes,
                                uint8_t* dst, std::string& err);
    bool read_raw_chunk_to_scratch(const uint32_t* gids, uint32_t chunk, std::string& err);
    void run_parallel(uint32_t count, void (*fn)(uint32_t, void*), void* ctx);
    void start_parallel_async(uint32_t count, void (*fn)(uint32_t, void*), void* ctx);

    IoUringStore store_;
    std::vector<std::string> shard_paths_;
    std::vector<uint64_t> shard_sizes_;
#ifdef _WIN32
    std::vector<void*> buffered_handles_;
#else
    std::vector<int> buffered_fds_;
    std::vector<int> direct_fds_;
#endif
    std::vector<ExpertShardLoc> locs_;
    uint32_t latent_dim_{0u};
    uint32_t inter_dim_{0u};
    uint32_t max_batch_{0u};
    uint8_t* aligned_scratch_{nullptr};
    size_t scratch_per_expert_{0u};
    size_t part_stride_[4]{};
    size_t part_expected_bytes_[4]{};
    std::vector<IoReadReq> io_reqs_;
    std::vector<EofReadReq> eof_reqs_;
    std::vector<AlignedSpan> aligned_spans_;
    std::vector<const uint8_t*> part_ptrs_;
    std::vector<uint8_t*> raw_dst_ptrs_scratch_;
    std::unique_ptr<CodecPool> pool_;
    mutable std::mutex par_io_mu_;
    mutable std::unique_ptr<ParallelIoPool> par_io_pool_;
    bool open_{false};
    uint64_t bytes_read_{0ull};
    uint64_t experts_read_{0ull};
    mutable std::atomic<uint64_t> parallel_bytes_read_{0ull};
    mutable std::atomic<uint64_t> parallel_experts_read_{0ull};
    uint64_t coalesced_io_reqs_{0ull};
    uint64_t uncoalesced_io_spans_{0ull};
};

// ---------------------------------------------------------------------------
// 3. Hot-32K `tok_embeddings` Cache (192 MiB on <=32 GB RAM hosts)
// ---------------------------------------------------------------------------
class HotEmbeddingCache {
public:
    struct Stats {
        uint64_t hits{0ull};
        uint64_t misses{0ull};
        uint64_t evictions{0ull};
        uint64_t bytes_read{0ull};
    };

    HotEmbeddingCache() = default;
    ~HotEmbeddingCache();

    HotEmbeddingCache(const HotEmbeddingCache&) = delete;
    HotEmbeddingCache& operator=(const HotEmbeddingCache&) = delete;

    // Open shard containing BF16 `tok_embeddings.weight` `[vocab_size, dim]` at `file_offset`.
    // Default `max_cached_rows = 32768` -> 32768 * 3072 * 2 B = 192 MiB (saves +1.31 GiB RAM!).
    bool init(const std::string& shard_path,
              uint64_t file_offset,
              uint32_t vocab_size,
              uint32_t dim,
              uint32_t max_cached_rows,
              std::string& err);
    void close();

    // Lookup one BF16 embedding row (returns pointer valid until next eviction, or copies into dst).
    bool lookup_bf16(uint32_t token_id, uint16_t* dst_bf16, std::string& err);
    bool lookup_f32(uint32_t token_id, float* dst_f32, std::string& err);
    bool lookup_batch_f32(const uint32_t* token_ids, uint32_t count, float* dst_f32, std::string& err);

    // Pre-populate hot rows (e.g. ASCII + common tokens) at startup.
    bool prefetch_rows(const uint32_t* token_ids, uint32_t count, std::string& err);

    uint32_t vocab_size() const noexcept { return vocab_size_; }
    uint32_t dim() const noexcept { return dim_; }
    uint32_t max_cached_rows() const noexcept { return max_rows_; }
    uint32_t cached_rows() const noexcept { return used_rows_; }
    size_t cache_bytes() const noexcept { return static_cast<size_t>(max_rows_) * dim_ * sizeof(uint16_t); }
    const Stats& stats() const noexcept { return stats_; }

private:
    bool read_row_from_disk(uint32_t token_id, uint16_t* dst_bf16, std::string& err);
    uint32_t select_victim_slot() noexcept;

#ifdef _WIN32
    void* file_handle_{nullptr};
#else
    int fd_{-1};
#endif
    uint64_t file_offset_{0ull};
    uint32_t vocab_size_{0u};
    uint32_t dim_{0u};
    uint32_t max_rows_{0u};
    uint32_t used_rows_{0u};
    uint32_t clock_hand_{0u};

    uint16_t* row_storage_{nullptr};
    std::vector<int32_t> token_to_slot_;
    std::vector<int32_t> slot_to_token_;
    std::vector<uint8_t> ref_bits_;
    Stats stats_{};
};

// ---------------------------------------------------------------------------
// 4. Unified Exclusive 3-Tier ExpertTierManager (`VRAM ∩ Compact-RAM ∩ NVMe = ∅`)
// ---------------------------------------------------------------------------
struct TierManagerConfig {
    MoeCacheGeometry geom{};
    uint32_t latent_dim{768u};
    uint32_t inter_dim{4096u};
    uint32_t vram_slots{0u};          // Unpinned + pinned GPU VRAM expert capacity
    uint64_t ram_budget_bytes{0ull};  // Exact CompactRamArena byte cap (0 -> auto from host RAM - headroom)
    uint64_t ram_headroom_bytes{3584ull << 20};  // 3.5 GiB OS floor (kills the 62.2 GiB cliff!)
    uint64_t ram_chunk_bytes{64ull << 20};
    float lrfu_half_life_tokens{173.0f};  // B7 proven LRFU half-life (guards DEAD_ENDS #41)
    uint32_t victim_lock_rounds{4u};
    float promote_hysteresis{1.15f};
    uint32_t steady_promote_moves{2u};
    uint32_t burst_promote_moves{4u};
    uint32_t burst_ssd_threshold{20u};
};

struct PromotionMove {
    uint32_t promote_gid{0u};
    uint32_t vram_slot{0u};
    int32_t evict_gid{-1};     // -1 if vram_slot was empty
    uint32_t ram_handle{CompactRamArena::kInvalidSlot};
    bool demote_evicted_to_ram{false};
};

struct PostIngestRefillItem {
    uint32_t gid{0u};
    uint32_t vram_slot{0u};
    bool from_ram{false};
    uint32_t ram_handle{CompactRamArena::kInvalidSlot};
};

struct TierStats {
    uint64_t vram_hits{0ull};
    uint64_t ram_hits{0ull};
    uint64_t ssd_misses{0ull};
    uint64_t ram_evictions{0ull};
    uint64_t vram_promotions{0ull};
    uint64_t vram_demotions_ssd{0ull};
    uint64_t vram_demotions_ram{0ull};
    uint64_t ssd_bytes_read{0ull};
    uint64_t ssd_bytes_written{0ull};  // Strictly 0 in zero-repack mode!
};

// Demand-gated Script A lookahead configuration (L-3 NVMe->RAM prefetch + L-1 CPU L3 WarmList).
enum class LookaheadMode : uint8_t {
    Off = 0,
    Auto = 1,     // Demand-gated: ON when SSD misses > 5.0/tok, OFF when < 3.0/tok
    ForceOn = 2,  // Always active (for testing/benchmarking)
};

struct LookaheadConfig {
    LookaheadMode mode{LookaheadMode::Off};
    float on_ssd_misses_per_tok{5.0f};
    float off_ssd_misses_per_tok{3.0f};
    float ema_alpha{0.25f};
    uint32_t max_l3_candidates{16u};  // Script A L-3 Miss@16 (69.13%)
    uint32_t max_l3_batch{8u};        // Bounded per-submit NVMe->RAM batch size
    uint32_t max_l1_warm{10u};        // Script A L-1 Miss@10 (75.93%)
    uint32_t max_l1_batch{2u};        // Strict B <= 2 L3 working-set cutoff
    bool l1_warmlist_enabled{true};
};

struct LookaheadStats {
    uint64_t l3_submits{0ull};
    uint64_t l3_candidates_ssd{0ull};
    uint64_t l3_admitted_ram{0ull};
    uint64_t l3_skipped_busy{0ull};
    uint64_t l3_activations{0ull};
    uint64_t l3_deactivations{0ull};
    uint64_t l1_warm_calls{0ull};
    uint64_t l1_warm_records{0ull};
};

// Strictly sanitize a domain tag to lowercase ASCII [a-z0-9_-] (rejects '/', '\\', '.', "..", NUL, >48 chars).
// Returns empty string on empty or invalid input (fail-closed).
std::string sanitize_warm_domain(std::string_view domain);

// Resolve a domain-scoped warm-profile path from an auto-resolved `warm-cache/...bin` base path.
// Explicit user `--expert-profile` paths outside `warm-cache/` are returned unchanged.
std::string resolve_domain_warm_profile_path(const std::string& base_path, std::string_view domain);

// Parse `EXTENSA_M5_NVME_LOOKAHEAD` / `EXTENSA_M5_L1_WARMLIST` env toggles into a LookaheadConfig.
LookaheadConfig read_lookahead_config_from_env();

class ExpertTierManager {
public:
    using WarmQuiesceFn = void (*)(void*);

    ExpertTierManager();
    ~ExpertTierManager();

    ExpertTierManager(const ExpertTierManager&) = delete;
    ExpertTierManager& operator=(const ExpertTierManager&) = delete;

    // Initialize exclusive 3-tier manager (metadata + CompactRamArena).
    bool init(const TierManagerConfig& cfg, std::string& err);
    void reset();

    // Compute a safe CompactRamArena byte budget given live available host RAM (no 62 GiB cliff!).
    static uint64_t compute_ram_arena_budget(uint32_t total_experts,
                                             uint32_t vram_slots,
                                             uint32_t latent_dim,
                                             uint32_t inter_dim,
                                             uint64_t mem_avail_bytes,
                                             uint64_t ram_headroom_bytes) noexcept;

    // Startup placement helpers:
    // Seed a tiny initial LRFU prior score (e.g. from a warm profile) before/after binding.
    void seed_initial_lrfu(uint32_t gid, float score) noexcept;

    // Mark `gid` as loaded directly into VRAM slot `vram_slot` (must not already be in RAM).
    bool bind_initial_vram(uint32_t gid, uint32_t vram_slot, bool pinned = false);

    // Admit an already-encoded compact record during startup preload WITHOUT evicting existing
    // RAM residents. Returns false once CompactRamArena has genuinely reached its byte budget.
    bool try_admit_initial_ram(uint32_t gid, const uint8_t* compact_rec, size_t compact_bytes);

    // Reserve a CompactRamArena slot during startup preload without copying payload bytes so
    // callers can parallelize THP page-faulting and memcpy across worker threads.
    bool reserve_initial_ram_slot(uint32_t gid, size_t compact_bytes, uint8_t** out_dst);

    // Export all VRAM + RAM resident experts sorted ascending by LRFU score (coldest RAM first,
    // hottest VRAM last — matching WarmProfileV2 / M5LW ordering for warm reload).
    void export_warm_ranking(std::vector<uint32_t>& out_asc_gids, bool include_pinned = false) const;

    // Session hit accumulation for WarmProfileV2 (`EXWP0002`) persistence across sessions.
    void record_prefill_hits(std::span<const uint32_t> prompt_hits, double weight = 0.25) noexcept;
    std::span<const double> session_hits() const noexcept { return session_hits_; }
    double session_hits_sum() const noexcept { return session_hits_sum_; }

    // Rank experts descending (hottest first) from a loaded WarmProfileV2 (using decayed `scores`
    // for EXWP0002/EXWP0001 and falling back to reversed `lru_order` for legacy M5LW).
    static void rank_warm_profile_experts(const WarmProfileV2::Loaded& loaded,
                                          uint32_t num_slots,
                                          std::vector<uint32_t>& out_desc_gids);

    // Double-buffered parallel O_DIRECT preload helper for CompactRamArena (0 B SSD writes).
    // Streams `ram_gids[0..count)` via `cold_reader` using coalesced O_DIRECT reads overlapped
    // with `CodecPool` parallel MXC2 encoding until all experts are admitted or the arena fills.
    bool preload_compact_ram_parallel(SafetensorsColdReader& cold_reader,
                                      const uint32_t* ram_gids,
                                      uint32_t count,
                                      uint32_t& out_admitted,
                                      std::string& err);

    // Compact-encode `gid` directly from raw safetensors parts and place into CompactRamArena.
    bool load_initial_ram_from_parts(uint32_t gid,
                                     const uint8_t* w1_nib,
                                     const uint8_t* w1_scale,
                                     const uint8_t* w2_nib,
                                     const uint8_t* w2_scale,
                                     std::string& err);

    // Compact-encode `gid` from canonical slot and place into CompactRamArena.
    bool load_initial_ram_from_raw(uint32_t gid, const uint8_t* raw_canonical, std::string& err);

    // Advance LRFU decay clock once per decode token / verification round.
    void begin_round(uint32_t round_id) noexcept;

    // Record routing picks for one MoE layer and classify each pick into VRAM / RAM / SSD.
    // Deduplicates cold SSD misses into `out_ssd_misses` and RAM hits into `out_ram_hits`.
    struct RouteHit {
        uint32_t gid{0u};
        uint32_t slot_or_handle{0u};
        uint32_t pick_index{0u};
    };
    void classify_layer_picks(uint32_t layer,
                              const int32_t* expert_ids,
                              uint32_t num_picks,
                              std::vector<RouteHit>& out_vram_hits,
                              std::vector<RouteHit>& out_ram_hits,
                              std::vector<RouteHit>& out_ssd_misses);

    // Fetch all missed `gids` from `cold_reader` in one batched 4-SQE read, compact-encode them,
    // and admit them exclusively into CompactRamArena (evicting lowest-LRFU unlocked RAM slots
    // when the arena reaches capacity). Fixes O_DIRECT + mincore() 0% RAM caching permanently!
    bool fetch_and_admit_cold_misses(SafetensorsColdReader& cold_reader,
                                     const uint32_t* miss_gids,
                                     uint32_t count,
                                     std::vector<uint32_t>& out_ram_handles,
                                     std::string& err);

    // Admit an already-encoded compact record into RAM tier (used by prefill retain or tests).
    uint32_t admit_compact_to_ram(uint32_t gid,
                                  const uint8_t* compact_rec,
                                  size_t compact_bytes,
                                  std::span<const uint32_t> protected_gids = {});

    // Idle-tail VRAM promotion planner (`promote_tail`): picks hottest RAM experts whose LRFU
    // score beats the coldest unlocked VRAM victim by `promote_hysteresis`.
    // Never moves more than `steady_promote_moves` (2) or `burst_promote_moves` (4 when SSD > 20).
    void plan_tail_promotions(uint32_t ssd_loads_this_round, std::vector<PromotionMove>& out_moves);

    // Commit a completed H2D promotion move, strictly preserving `VRAM ∩ RAM ∩ SSD = ∅`:
    //   - Frees `move.promote_gid`'s RAM slot and binds it to `move.vram_slot`.
    //   - If `move.evict_gid >= 0`: drops it to `Ssd` when `demote_to_ssd()`, or admits
    //     `evicted_compact_rec` into RAM when `!demote_to_ssd()`.
    bool commit_promotion(const PromotionMove& move,
                          const uint8_t* evicted_compact_rec = nullptr,
                          size_t evicted_compact_bytes = 0u,
                          std::span<const uint32_t> protected_gids = {});

    // 3-Tier Layer-Major Prefill `SlotLender(vacate_drop=true)`:
    // Temporarily vacate `count` unpinned VRAM slots [0..count) for single-segment bulk prefill.
    // With `vacate_drop=true`, displaced VRAM experts drop to `Ssd` (0 D2H traffic!) while
    // saving their pre-vacate LRFU ranking for post-ingest refill.
    uint32_t vacate_vram_prefix(uint32_t count, bool vacate_drop = true);

    // Expand an already-parked vacated VRAM prefix to cover at least `count` unpinned slots,
    // dropping ONLY the delta [vacated_vram_count_ .. count) while preserving existing vacated
    // slots and `vacated_prior_gids_` (eliminates per-request RAM->VRAM->SSD drain!).
    uint32_t expand_vacated_vram_prefix(uint32_t count, bool vacate_drop = true);

    // Plan post-ingest VRAM refill (`IngestRefill::after` after token 2):
    // Picks up to `vacated_count` hottest experts combining `prompt_hit_counts` and pre-vacate
    // LRFU scores, preferring RAM-resident experts first and capping SSD reads at `max_ssd_reads`
    // (default `vacated_count / 3`) so TTFT is never stalled.
    void plan_post_ingest_refill(std::span<const uint32_t> prompt_hit_counts,
                                 uint32_t max_ssd_reads,
                                 std::vector<PostIngestRefillItem>& out_plan);

    // Commit one completed post-ingest refill item into its VRAM slot (releasing its RAM handle if from_ram).
    bool commit_post_ingest_refill(const PostIngestRefillItem& item);

    // Explicitly conclude the post-ingest refill phase (clears vacated_vram_count_ even on partial
    // refill so idle-tail promotions immediately resume to populate any remaining empty VRAM slots).
    void finish_post_ingest_refill() noexcept;

    // Override the SSD read cap for the next `finish_3tier_bulk_refill` call (e.g. `0` for fast
    // RAM-only restore on cancellation or Vision borrowed-VRAM return). Automatically resets on
    // `finish_post_ingest_refill()`.
    void set_refill_ssd_cap_override(uint32_t max_ssd) noexcept { refill_ssd_cap_override_ = max_ssd; }
    uint32_t refill_ssd_cap_override() const noexcept { return refill_ssd_cap_override_; }

    // Register a quiesce hook (e.g. `CpuMxfp4Pool::clear_warm_list`) invoked automatically before
    // any CompactRamArena slot eviction/reclamation while WarmList pointers are live (prevents UAF).
    void set_warm_quiesce_hook(WarmQuiesceFn fn, void* ctx) noexcept {
        warm_quiesce_fn_ = fn;
        warm_quiesce_ctx_ = ctx;
    }

    // Script A demand-gated L-3 NVMe->RAM lookahead & L-1 CPU L3 WarmList controller:
    // Strictly NVMe -> Compact RAM ONLY (ZERO mid-layer PCIe H2D DMA per DEAD_ENDS #2).
    void configure_lookahead(const LookaheadConfig& lcfg) noexcept;
    bool init_l3_lookahead_prefetcher(const SafetensorsColdReader& cold_reader, std::string& err);
    void stop_l3_lookahead_prefetcher() noexcept;
    void observe_round_ssd_misses(uint32_t ssd_misses, uint32_t tokens) noexcept;
    bool l3_lookahead_active() const noexcept { return l3_active_; }
    float ssd_misses_per_tok_ema() const noexcept { return ssd_miss_ema_; }

    // Non-blocking L-3 NVMe->RAM lookahead submit (returns number of unique SSD experts queued).
    // Returns 0 immediately if L-3 lookahead is OFF or the background prefetcher is busy.
    uint32_t submit_l3_lookahead(uint32_t target_layer, const int32_t* pred_ids, uint32_t count);

    // Non-blocking drain of completed L-3 NVMe->RAM prefetches into CompactRamArena on main thread
    // (1 atomic acquire load when nothing is ready). Returns number of experts admitted to RAM.
    uint32_t drain_ready_l3_lookahead();

    // Synchronous drain of any in-flight L-3 prefetch (called on vacate/reset/shutdown).
    void cancel_and_drain_l3_lookahead() noexcept;

    // Script A L-1 WarmList collector (strictly B <= max_l1_batch, default B <= 2):
    // Filters predicted next-layer expert IDs to RAM-resident compact pointers for CPU L3 pre-warm.
    uint32_t collect_l1_warm_records(uint32_t next_layer,
                                     const int32_t* predicted_expert_ids,
                                     uint32_t count,
                                     uint32_t batch_size,
                                     const uint8_t** out_records,
                                     uint32_t max_out) noexcept;

    const LookaheadConfig& lookahead_config() const noexcept { return lookahead_cfg_; }
    const LookaheadStats& lookahead_stats() const noexcept { return lookahead_stats_; }

    // Carve `num_slots` contiguous unpinned tail VRAM slots for elastic KV/Indexer paging while
    // keeping at least `min_floor_slots` slots available for routed experts. Displaced VRAM
    // experts drop to `Ssd` (0 D2H), preserving `VRAM ∩ RAM ∩ SSD = ∅`.
    bool carve_vram_tail(uint32_t num_slots,
                         uint32_t min_floor_slots,
                         uint32_t& out_first_slot,
                         std::vector<uint32_t>* out_evicted_gids = nullptr);

    // Reclaim all previously carved tail VRAM slots back to the unpinned expert pool.
    uint32_t reclaim_vram_tail() noexcept;

    // Accessors & strict invariant checker.
    ExpertTier tier_of(uint32_t gid) const noexcept { return tier_[gid]; }
    int32_t vram_slot_of(uint32_t gid) const noexcept { return vram_slot_[gid]; }
    uint32_t ram_handle_of(uint32_t gid) const noexcept { return ram_handle_[gid]; }
    const uint8_t* ram_record_ptr(uint32_t gid) const noexcept {
        return (tier_[gid] == ExpertTier::Ram) ? ram_arena_.record_ptr(ram_handle_[gid]) : nullptr;
    }
    bool demote_to_ssd() const noexcept { return demote_to_ssd_; }
    uint32_t vram_resident_count() const noexcept { return vram_resident_; }
    uint32_t active_vram_slots() const noexcept {
        return cfg_.vram_slots > carved_tail_slots_ ? (cfg_.vram_slots - carved_tail_slots_) : 0u;
    }
    uint32_t carved_tail_slots() const noexcept { return carved_tail_slots_; }
    uint32_t ram_resident_count() const noexcept { return ram_arena_.live_count(); }
    uint32_t vacated_vram_start() const noexcept { return vacated_vram_start_; }
    uint32_t vacated_vram_count() const noexcept { return vacated_vram_count_; }
    const CompactRamArena& ram_arena() const noexcept { return ram_arena_; }
    const TierStats& stats() const noexcept { return stats_; }
    const TierManagerConfig& config() const noexcept { return cfg_; }

    // Exhaustive O(total_experts) consistency check asserting `VRAM ∩ RAM ∩ SSD = ∅` and heap integrity.
    bool verify_invariants(std::string& err) const;

private:
    struct AsyncLookaheadWorker;

    size_t find_ram_victim_pos(uint32_t min_class,
                               bool allow_locked_fallback,
                               std::span<const uint32_t> protected_gids) const;
    bool evict_one_ram_victim(uint32_t min_class = 0u,
                              bool allow_locked_fallback = true,
                              std::span<const uint32_t> protected_gids = {});
    bool evict_specific_ram_gid(uint32_t victim_gid);
    void bump_lrfu(uint32_t gid) noexcept;
    void quiesce_warm_list() noexcept;

    TierManagerConfig cfg_{};
    uint32_t total_experts_{0u};
    uint32_t ram_est_capacity_{0u};
    bool demote_to_ssd_{true};
    uint32_t current_round_{0u};
    double decay_step_{1.0};

    CompactRamArena ram_arena_;
    std::vector<ExpertTier> tier_;
    std::vector<int32_t> vram_slot_;
    std::vector<uint32_t> ram_handle_;
    std::vector<int32_t> vram_slot_to_gid_;
    std::vector<uint8_t> vram_pinned_;
    std::vector<uint32_t> conv_hits_;
    std::vector<uint8_t> conv_seen_;
    std::vector<double> session_hits_;
    double session_hits_sum_{0.0};
    uint32_t vram_resident_{0u};

    // B7 LRFU policies (shared score array in vram_policy_.expert_lrfu; separate VRAM & RAM heaps).
    LrfuMinHeapPolicy vram_policy_;
    // Compact RAM victim tracking: slot_idx in [0..ram_slots_tracked) -> (gid, last_hit_round).
    std::vector<uint32_t> ram_resident_gids_;
    std::vector<int32_t> gid_to_ram_pos_;
    std::vector<uint32_t> gid_last_hit_round_;
    mutable size_t ram_victim_cursor_{0u};

    // Reusable scratch for on-the-fly compact encoding, cold fetch, drain & promotions (zero hot-path malloc!).
    struct PromoCand {
        uint32_t gid;
        float score;
    };
    std::vector<uint8_t> encode_buf_;
    std::vector<std::vector<uint8_t>> batch_encode_bufs_;
    std::vector<uint32_t> drain_gids_;
    CompactRamArena::WarmReclaimPlan warm_reclaim_plan_;
    std::vector<std::vector<uint8_t>> migrate_bufs_;
    std::vector<uint32_t> miss_unique_gids_;
    std::vector<uint32_t> miss_map_idx_;
    std::vector<uint8_t*> miss_dst_ptrs_;
    std::vector<size_t> miss_enc_bytes_;
    std::vector<PromoCand> promo_cands_;
    std::vector<uint32_t> promo_empty_slots_;
    std::vector<uint32_t> promo_popped_victims_;

    // 3-Tier prefill vacation state (`SlotLender(vacate_drop=true)`) and KV tail carving state.
    uint32_t vacated_vram_start_{0u};
    uint32_t vacated_vram_count_{0u};
    uint32_t carved_tail_slots_{0u};
    uint32_t refill_ssd_cap_override_{UINT32_MAX};
    std::vector<uint32_t> vacated_prior_gids_;

    // Script A L-3 NVMe->RAM lookahead & L-1 WarmList state (strictly zero PCIe H2D DMA).
    LookaheadConfig lookahead_cfg_{};
    LookaheadStats lookahead_stats_{};
    bool l3_active_{false};
    float ssd_miss_ema_{0.0f};
    uint32_t lookahead_rounds_observed_{0u};
    std::unique_ptr<AsyncLookaheadWorker> l3_worker_;
    WarmQuiesceFn warm_quiesce_fn_{nullptr};
    void* warm_quiesce_ctx_{nullptr};
    bool warm_list_dirty_{false};

    TierStats stats_{};
};

}  // namespace extensa::kit
