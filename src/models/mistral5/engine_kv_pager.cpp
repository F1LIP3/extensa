#include "extensa/models/mistral5/kv_pager.hpp"

#include "extensa/core/memory.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/win_compat.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>

namespace extensa::models::mistral5 {

namespace {

bool cuda_alloc_dev_fn(void*, void*& out_ptr, uint64_t bytes, std::string& err) {
    out_ptr = nullptr;
    if (bytes == 0u) return true;
    const cudaError_t ce = cudaMalloc(&out_ptr, static_cast<size_t>(bytes));
    if (ce != cudaSuccess) {
        err = std::string("kv_pager cudaMalloc failed: ") + cudaGetErrorString(ce);
        out_ptr = nullptr;
        return false;
    }
    return true;
}

void cuda_free_dev_fn(void*, void* ptr) {
    if (ptr) (void)cudaFree(ptr);
}

bool cuda_alloc_host_mapped_fn(void*, void*& out_host, void*& out_dev, uint64_t bytes, std::string& err, bool* out_oom) {
    return cuda_alloc_pinned_mapped(out_host, out_dev, bytes, err, out_oom);
}

void cuda_free_host_mapped_fn(void*, void* host_ptr) {
    if (host_ptr) cuda_free_pinned_small(host_ptr);
}

bool cuda_copy_h2d_fn(void*, void* dst_dev, const void* src_host, uint64_t bytes, std::string& err) {
    return cuda_copy_h2d(dst_dev, src_host, bytes, err);
}

bool cuda_copy_d2h_fn(void*, void* dst_host, const void* src_dev, uint64_t bytes, std::string& err) {
    return cuda_copy_d2h(dst_host, src_dev, bytes, err);
}

bool cuda_copy_d2d_fn(void*, void* dst_dev, const void* src_dev, uint64_t bytes, std::string& err) {
    if (bytes == 0u) return true;
    const cudaError_t ce = cudaMemcpy(dst_dev, src_dev, static_cast<size_t>(bytes), cudaMemcpyDeviceToDevice);
    if (ce != cudaSuccess) {
        err = std::string("kv_pager cudaMemcpy D2D failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool cuda_copy_h2d_async_fn(void*,
                            void* dst_dev,
                            const void* src_host,
                            uint64_t bytes,
                            void* stream,
                            std::string& err) {
    return cuda_copy_h2d_async(dst_dev, src_host, bytes, stream, err);
}

bool cuda_copy_d2h_async_fn(void*,
                            void* dst_host,
                            const void* src_dev,
                            uint64_t bytes,
                            void* stream,
                            std::string& err) {
    return cuda_copy_d2h_async(dst_host, src_dev, bytes, stream, err);
}

bool cuda_stream_sync_fn(void*, void* stream, std::string& err) {
    if (stream == nullptr) return cuda_sync(err);
    return cuda_stream_sync(stream, err);
}

}  // namespace

uint32_t resolve_mistral5_kv_ram_cap_pages(uint32_t max_pages,
                                           uint64_t page_bytes,
                                           uint32_t configured_cap,
                                           uint64_t mem_avail_bytes) {
    if (max_pages == 0u) return 0u;
    if (configured_cap != std::numeric_limits<uint32_t>::max()) {
        return std::min<uint32_t>(configured_cap, max_pages);
    }
    if (const char* raw = env::get_nonempty_env("EXTENSA_M5_KV_RAM_CAP_PAGES")) {
        const auto parsed = env::parse_u64_value(raw);
        if (parsed.has_value()) {
            return static_cast<uint32_t>(std::min<uint64_t>(*parsed, static_cast<uint64_t>(max_pages)));
        }
    }
    return compute_nvme_kv_ram_cap_pages(max_pages, page_bytes, mem_avail_bytes);
}

KvPagerMemoryOps make_cuda_kv_pager_ops(void* slot_ctx,
                                        uint8_t* (*carve_fn)(void*, uint32_t),
                                        void (*reclaim_fn)(void*)) {
    KvPagerMemoryOps ops{};
    ops.ctx = slot_ctx;
    ops.alloc_dev = cuda_alloc_dev_fn;
    ops.free_dev = cuda_free_dev_fn;
    ops.alloc_host_mapped = cuda_alloc_host_mapped_fn;
    ops.free_host_mapped = cuda_free_host_mapped_fn;
    ops.carve_expert_slots = carve_fn;
    ops.reclaim_all_expert_slots = reclaim_fn;
    ops.copy_h2d = cuda_copy_h2d_fn;
    ops.copy_d2h = cuda_copy_d2h_fn;
    ops.copy_d2d = cuda_copy_d2d_fn;
    ops.copy_h2d_async = cuda_copy_h2d_async_fn;
    ops.copy_d2h_async = cuda_copy_d2h_async_fn;
    ops.stream_sync = cuda_stream_sync_fn;
    return ops;
}

uint32_t Mistral5KvPager::main_idx_pages_per_slot() const noexcept {
    const uint64_t pbytes = main_idx_page_bytes();
    if (pbytes == 0u || cfg_.expert_slot_bytes < pbytes) return 1u;
    return static_cast<uint32_t>(cfg_.expert_slot_bytes / pbytes);
}

uint32_t Mistral5KvPager::mtp_idx_pages_per_slot() const noexcept {
    const uint64_t pbytes = idx_layer_stride_;
    if (pbytes == 0u || cfg_.expert_slot_bytes < pbytes) return 1u;
    return static_cast<uint32_t>(cfg_.expert_slot_bytes / pbytes);
}

uint64_t Mistral5KvPager::packed_page_bytes(bool include_mtp) const noexcept {
    const uint64_t mtp_bytes = (include_mtp && cfg_.mtp_enabled) ? (mtp_kv_page_bytes() + mtp_idx_page_bytes()) : 0ull;
    return main_kv_page_bytes() + main_idx_page_bytes() + mtp_bytes;
}

bool Mistral5KvPager::init(const Mistral5KvPagerConfig& cfg, const KvPagerMemoryOps& ops, std::string& err) {
    release();
    if (cfg.max_ctx_tokens == 0u || cfg.num_dsa_layers == 0u || cfg.expert_slot_bytes == 0u) {
        err = "Mistral5KvPager::init: invalid configuration dimensions";
        return false;
    }
    if (!ops.alloc_dev || !ops.free_dev || !ops.copy_h2d || !ops.copy_d2h) {
        err = "Mistral5KvPager::init: incomplete memory operations";
        return false;
    }
    cfg_ = cfg;
    ops_ = ops;

    max_pages_ = std::max<uint32_t>(1u, (cfg_.max_ctx_tokens + kPageTokens - 1u) / kPageTokens);
    const uint64_t main_row = (cfg_.main_layout == KvPageLayout::Bf16Interleaved1024) ? kBf16RowBytes : kFp8RowBytes;
    main_kv_layer_stride_ = kPageTokens * main_row;
    idx_layer_stride_ = kPageTokens * kIdxRowBytes;
    mtp_kv_layer_stride_ = kPageTokens * (cfg_.mtp_fp8_kv ? kFp8RowBytes : kBf16RowBytes);

    const uint64_t tbl_bytes = static_cast<uint64_t>(max_pages_) * sizeof(uint8_t*);
    auto alloc_tbl = [&](uint8_t**& dst) -> bool {
        void* raw = nullptr;
        if (!ops_.alloc_dev(ops_.ctx, raw, tbl_bytes, err)) return false;
        dst = static_cast<uint8_t**>(raw);
        std::vector<uint8_t*> zeros(max_pages_, nullptr);
        if (!ops_.copy_h2d(ops_.ctx, dst, zeros.data(), tbl_bytes, err)) return false;
        return true;
    };

    // Zero static KV/Indexer slabs allocated here — ONLY device pointer tables (<= 32 KiB @ 1M ctx)!
    if (!alloc_tbl(d_kv_pages_) || !alloc_tbl(d_idx_pages_)) {
        release();
        return false;
    }
    if (cfg_.mtp_enabled) {
        if (!alloc_tbl(d_mtp_kv_pages_) || !alloc_tbl(d_mtp_idx_pages_)) {
            release();
            return false;
        }
    }

    active_hot_vram_window_pages_ = cfg_.hot_vram_window_pages;
    nvme_spill_enabled_ = cfg_.allow_nvme_spill && env::parse_env_bool("EXTENSA_KV_NVME_SPILL", true);
    uint64_t host_total = 0u, host_avail = 0u, host_swap = 0u;
    compat::query_host_mem_bytes(host_total, host_avail, host_swap);
    effective_kv_ram_cap_pages_ =
        resolve_mistral5_kv_ram_cap_pages(max_pages_, main_kv_page_bytes(), cfg_.kv_ram_cap_pages, host_avail);

    pages_.assign(max_pages_, PageEntry{});
    h_kv_page_ptrs_.assign(max_pages_, nullptr);
    const size_t mask_words = (static_cast<size_t>(max_pages_) + 63u) / 64u;
    nvme_page_mask_.assign(mask_words, 0ull);
    stage_needed_mask_.assign(mask_words, 0ull);
    stage_needed_pages_.reserve(max_pages_);
    stage_miss_pages_.reserve(max_pages_);
    stage_pending_.reserve(max_pages_);
    stage_slices_.reserve(max_pages_);
    initialized_ = true;
    return true;
}

void Mistral5KvPager::release_nvme_stage_chunks() {
    if (!nvme_stage_quarantined_ && ops_.free_host_mapped) {
        for (auto& ch : nvme_stage_chunks_) {
            if (ch.host_ptr != nullptr) {
                ops_.free_host_mapped(ops_.ctx, ch.host_ptr);
                ch.host_ptr = nullptr;
            }
        }
    }
    nvme_stage_chunks_.clear();
    nvme_stage_slots_.clear();
    std::fill(nvme_page_layer_to_slot_.begin(), nvme_page_layer_to_slot_.end(), -1);
    nvme_lru_tick_ = 0u;
    nvme_stage_gen_ = 0u;
    nvme_stage_quarantined_ = false;
}

void Mistral5KvPager::invalidate_nvme_stage_for_page(uint32_t page_idx) noexcept {
    if (nvme_page_layer_to_slot_.size() != static_cast<size_t>(max_pages_) * cfg_.num_dsa_layers) return;
    for (uint32_t l = 0u; l < cfg_.num_dsa_layers; ++l) {
        const size_t key = static_cast<size_t>(page_idx) * cfg_.num_dsa_layers + l;
        const int32_t s = nvme_page_layer_to_slot_[key];
        if (s >= 0 && static_cast<size_t>(s) < nvme_stage_slots_.size()) {
            nvme_stage_slots_[static_cast<size_t>(s)].page_id = -1;
            nvme_stage_slots_[static_cast<size_t>(s)].layer_idx = -1;
            nvme_stage_slots_[static_cast<size_t>(s)].pinned_gen = 0u;
        }
        nvme_page_layer_to_slot_[key] = -1;
    }
}

void Mistral5KvPager::release() {
    // Close spill file (and drain/exit io_uring) BEFORE freeing staging chunks so kernel io-wq
    // can never touch freed memory.
    if (nvme_file_.drain_failed()) {
        nvme_stage_quarantined_ = true;
    }
    nvme_file_.close();
    release_nvme_stage_chunks();

    if (h_nvme_spill_bounce_ != nullptr) {
        compat::aligned_free_bytes(h_nvme_spill_bounce_);
        h_nvme_spill_bounce_ = nullptr;
        h_nvme_spill_bounce_bytes_ = 0u;
    }

    if (ops_.free_host_mapped) {
        for (auto& pe : pages_) {
            if (pe.kv_res == KvPageResidence::HostMapped && pe.kv_host) {
                ops_.free_host_mapped(ops_.ctx, pe.kv_host);
            }
            if (pe.mtp_kv_res == KvPageResidence::HostMapped && pe.mtp_kv_host) {
                ops_.free_host_mapped(ops_.ctx, pe.mtp_kv_host);
            }
        }
        for (auto& hb : free_main_kv_host_) {
            if (hb.host) ops_.free_host_mapped(ops_.ctx, hb.host);
        }
        for (auto& hb : free_mtp_kv_host_) {
            if (hb.host) ops_.free_host_mapped(ops_.ctx, hb.host);
        }
    }
    free_main_kv_host_.clear();
    free_mtp_kv_host_.clear();
    free_main_kv_vram_.clear();
    free_main_idx_vram_.clear();
    free_mtp_kv_vram_.clear();
    free_mtp_idx_vram_.clear();
    pages_.clear();
    h_kv_page_ptrs_.clear();
    nvme_page_mask_.clear();
    nvme_page_layer_to_slot_.clear();
    h_selected_buf_.clear();
    stage_needed_mask_.clear();
    stage_needed_pages_.clear();
    stage_miss_pages_.clear();
    stage_pending_.clear();
    stage_slices_.clear();

    if (carved_expert_slots_ > 0u && ops_.reclaim_all_expert_slots) {
        ops_.reclaim_all_expert_slots(ops_.ctx);
    }
    carved_expert_slots_ = 0u;

    if (ops_.free_dev) {
        if (d_kv_pages_) ops_.free_dev(ops_.ctx, d_kv_pages_);
        if (d_idx_pages_) ops_.free_dev(ops_.ctx, d_idx_pages_);
        if (d_mtp_kv_pages_) ops_.free_dev(ops_.ctx, d_mtp_kv_pages_);
        if (d_mtp_idx_pages_) ops_.free_dev(ops_.ctx, d_mtp_idx_pages_);
    }
    d_kv_pages_ = nullptr;
    d_idx_pages_ = nullptr;
    d_mtp_kv_pages_ = nullptr;
    d_mtp_idx_pages_ = nullptr;

    allocated_pages_ = 0u;
    active_hot_vram_window_pages_ = 0u;
    nvme_spill_enabled_ = false;
    effective_kv_ram_cap_pages_ = 0u;
    nvme_next_slot_ = 0u;
    vram_kv_pages_ = 0u;
    host_kv_pages_ = 0u;
    nvme_kv_pages_ = 0u;
    vram_idx_pages_ = 0u;
    vram_mtp_kv_pages_ = 0u;
    host_mtp_kv_pages_ = 0u;
    vram_mtp_idx_pages_ = 0u;
    host_evictions_ = 0u;
    nvme_page_spills_ = 0u;
    nvme_page_reads_ = 0u;
    nvme_stage_calls_ = 0u;
    nvme_stage_hits_ = 0u;
    nvme_stage_ms_ = 0.0;
    touch_seq_ = 0u;
    in_graph_step_ = false;
    initialized_ = false;
}

bool Mistral5KvPager::reset(std::string& err) {
    if (!initialized_) return true;
    if (in_graph_step_) {
        err = "Mistral5KvPager::reset refused inside active CUDA graph step";
        return false;
    }

    const bool had_nvme_spill = (nvme_kv_pages_ > 0u) || nvme_file_.is_open() || !nvme_stage_chunks_.empty();
    if (nvme_file_.drain_failed()) {
        nvme_stage_quarantined_ = true;
    }
    nvme_file_.close();
    release_nvme_stage_chunks();
    if (h_nvme_spill_bounce_ != nullptr) {
        compat::aligned_free_bytes(h_nvme_spill_bounce_);
        h_nvme_spill_bounce_ = nullptr;
        h_nvme_spill_bounce_bytes_ = 0u;
    }

    for (auto& pe : pages_) {
        if (pe.kv_res == KvPageResidence::HostMapped && pe.kv_host) {
            recycle_host_mapped(free_main_kv_host_, HostMappedBuf{pe.kv_host, pe.kv_dev});
        }
        if (pe.mtp_kv_res == KvPageResidence::HostMapped && pe.mtp_kv_host) {
            recycle_host_mapped(free_mtp_kv_host_, HostMappedBuf{pe.mtp_kv_host, pe.mtp_kv_dev});
        }
        pe = PageEntry{};
    }

    // Trim recycled host-mapped pools down to keep cap (reclaim to 0 after a long NVMe-spilled job).
    const uint32_t keep_pages = had_nvme_spill ? 0u : cfg_.host_pool_keep_pages;
    while (free_main_kv_host_.size() > keep_pages) {
        if (ops_.free_host_mapped && free_main_kv_host_.back().host) {
            ops_.free_host_mapped(ops_.ctx, free_main_kv_host_.back().host);
        }
        free_main_kv_host_.pop_back();
    }
    while (free_mtp_kv_host_.size() > keep_pages) {
        if (ops_.free_host_mapped && free_mtp_kv_host_.back().host) {
            ops_.free_host_mapped(ops_.ctx, free_mtp_kv_host_.back().host);
        }
        free_mtp_kv_host_.pop_back();
    }

    free_main_kv_vram_.clear();
    free_main_idx_vram_.clear();
    free_mtp_kv_vram_.clear();
    free_mtp_idx_vram_.clear();
    std::fill(h_kv_page_ptrs_.begin(), h_kv_page_ptrs_.end(), nullptr);
    std::fill(nvme_page_mask_.begin(), nvme_page_mask_.end(), 0ull);
    nvme_page_layer_to_slot_.clear();

    // Return 100% of carved VRAM expert slots back to the MoE cache!
    if (carved_expert_slots_ > 0u && ops_.reclaim_all_expert_slots) {
        ops_.reclaim_all_expert_slots(ops_.ctx);
    }
    carved_expert_slots_ = 0u;
    allocated_pages_ = 0u;
    active_hot_vram_window_pages_ = cfg_.hot_vram_window_pages;
    nvme_next_slot_ = 0u;
    vram_kv_pages_ = 0u;
    host_kv_pages_ = 0u;
    nvme_kv_pages_ = 0u;
    vram_idx_pages_ = 0u;
    vram_mtp_kv_pages_ = 0u;
    host_mtp_kv_pages_ = 0u;
    vram_mtp_idx_pages_ = 0u;

    const uint64_t tbl_bytes = static_cast<uint64_t>(max_pages_) * sizeof(uint8_t*);
    std::vector<uint8_t*> zeros(max_pages_, nullptr);
    if (!ops_.copy_h2d(ops_.ctx, d_kv_pages_, zeros.data(), tbl_bytes, err)) return false;
    if (!ops_.copy_h2d(ops_.ctx, d_idx_pages_, zeros.data(), tbl_bytes, err)) return false;
    if (cfg_.mtp_enabled) {
        if (!ops_.copy_h2d(ops_.ctx, d_mtp_kv_pages_, zeros.data(), tbl_bytes, err)) return false;
        if (!ops_.copy_h2d(ops_.ctx, d_mtp_idx_pages_, zeros.data(), tbl_bytes, err)) return false;
    }
    return true;
}

bool Mistral5KvPager::sync_stream_if_present(void* stream, std::string& err) const {
    if (ops_.stream_sync != nullptr) {
        return ops_.stream_sync(ops_.ctx, stream, err);
    }
    return true;
}

bool Mistral5KvPager::update_device_table_entry(uint8_t** dev_table,
                                                uint32_t page_idx,
                                                uint8_t* ptr,
                                                std::string& err) {
    if (!dev_table || page_idx >= max_pages_) {
        err = "Mistral5KvPager: page table index out of range";
        return false;
    }
    if (!ops_.copy_h2d(ops_.ctx, dev_table + page_idx, &ptr, sizeof(uint8_t*), err)) {
        return false;
    }
    if (dev_table == d_kv_pages_ && page_idx < h_kv_page_ptrs_.size()) {
        h_kv_page_ptrs_[page_idx] = ptr;
    }
    return true;
}

bool Mistral5KvPager::acquire_host_mapped(std::vector<HostMappedBuf>& pool,
                                          uint64_t bytes,
                                          HostMappedBuf& out,
                                          std::string& err,
                                          bool* out_oom) {
    if (out_oom) *out_oom = false;
    if (!pool.empty()) {
        out = pool.back();
        pool.pop_back();
        return true;
    }
    if (!ops_.alloc_host_mapped) {
        err = "Mistral5KvPager: host-mapped allocation backend unavailable";
        return false;
    }
    bool oom = false;
    if (!ops_.alloc_host_mapped(ops_.ctx, out.host, out.dev, bytes, err, &oom)) {
        if (out_oom) *out_oom = oom;
        if (err.empty()) err = oom ? "host-mapped KV OOM" : "host-mapped KV allocation failed";
        return false;
    }
    return true;
}

void Mistral5KvPager::recycle_host_mapped(std::vector<HostMappedBuf>& pool, HostMappedBuf buf) {
    if (!buf.host) return;
    if (pool.size() < cfg_.host_pool_keep_pages) {
        pool.push_back(buf);
    } else if (ops_.free_host_mapped) {
        ops_.free_host_mapped(ops_.ctx, buf.host);
    }
}

bool Mistral5KvPager::ensure_nvme_file_open(std::string& err) {
    if (nvme_file_.is_open()) return true;
    NvmeSpillFileOptions fopts{};
    fopts.dir = cfg_.nvme_spill_dir;
    fopts.min_free_disk_bytes = cfg_.nvme_min_free_disk_bytes;
    fopts.initial_headroom_bytes = main_kv_page_bytes();
    fopts.prefer_direct_io = cfg_.nvme_prefer_direct_io;
    return nvme_file_.open(fopts, err);
}

bool Mistral5KvPager::alloc_nvme_stage_chunk(std::string& err) {
    if (!ops_.alloc_host_mapped) {
        err = "Mistral5KvPager: host-mapped allocation backend unavailable for NVMe staging";
        return false;
    }
    const uint64_t layer_stride = main_kv_layer_stride_;
    const uint32_t pad_layers = cfg_.num_dsa_layers - 1u;
    const uint64_t chunk_bytes = static_cast<uint64_t>(pad_layers + kNvmeKvStageChunkSlots) * layer_stride;
    void* hp = nullptr;
    void* dp = nullptr;
    bool oom = false;
    if (!ops_.alloc_host_mapped(ops_.ctx, hp, dp, chunk_bytes, err, &oom)) {
        if (err.empty()) err = oom ? "NVMe staging chunk OOM" : "NVMe staging chunk allocation failed";
        return false;
    }
    auto* h_base = static_cast<uint8_t*>(hp);
    auto* d_base = static_cast<uint8_t*>(dp);
    nvme_stage_chunks_.push_back(NvmeStageChunk{hp, d_base, layer_stride});
    nvme_stage_slots_.reserve(nvme_stage_slots_.size() + kNvmeKvStageChunkSlots);
    for (uint32_t i = 0u; i < kNvmeKvStageChunkSlots; ++i) {
        NvmeStageSlot sl;
        sl.host_ptr = h_base + static_cast<size_t>(pad_layers + i) * layer_stride;
        sl.chunk_dev_base = d_base;
        sl.local_idx = i;
        nvme_stage_slots_.push_back(sl);
    }
    return true;
}

bool Mistral5KvPager::alloc_main_idx_vram_page(uint8_t*& out_dev, std::string& err) {
    if (!free_main_idx_vram_.empty()) {
        out_dev = free_main_idx_vram_.back();
        free_main_idx_vram_.pop_back();
        return true;
    }
    if (!ops_.carve_expert_slots) {
        err = "Mistral5KvPager: cannot carve VRAM for Indexer K (no slot carver)";
        return false;
    }
    const uint64_t pbytes = main_idx_page_bytes();
    const uint32_t slots_needed =
        (cfg_.expert_slot_bytes >= pbytes)
            ? 1u
            : static_cast<uint32_t>((pbytes + cfg_.expert_slot_bytes - 1ull) / cfg_.expert_slot_bytes);
    uint8_t* slab = ops_.carve_expert_slots(ops_.ctx, slots_needed);
    if (!slab) {
        err = "Mistral5KvPager: insufficient unpinned VRAM expert slots for Indexer K page";
        return false;
    }
    carved_expert_slots_ += slots_needed;
    const uint32_t pages_in_slab =
        static_cast<uint32_t>((static_cast<uint64_t>(slots_needed) * cfg_.expert_slot_bytes) / pbytes);
    for (uint32_t k = pages_in_slab; k > 1u; --k) {
        free_main_idx_vram_.push_back(slab + static_cast<uint64_t>(k - 1u) * pbytes);
    }
    out_dev = slab;
    return true;
}

bool Mistral5KvPager::alloc_mtp_idx_vram_page(uint8_t*& out_dev, std::string& err) {
    if (!free_mtp_idx_vram_.empty()) {
        out_dev = free_mtp_idx_vram_.back();
        free_mtp_idx_vram_.pop_back();
        return true;
    }
    if (!ops_.carve_expert_slots) {
        err = "Mistral5KvPager: cannot carve VRAM for MTP Indexer K (no slot carver)";
        return false;
    }
    const uint64_t pbytes = idx_layer_stride_;
    const uint32_t slots_needed =
        (cfg_.expert_slot_bytes >= pbytes)
            ? 1u
            : static_cast<uint32_t>((pbytes + cfg_.expert_slot_bytes - 1ull) / cfg_.expert_slot_bytes);
    uint8_t* slab = ops_.carve_expert_slots(ops_.ctx, slots_needed);
    if (!slab) {
        err = "Mistral5KvPager: insufficient unpinned VRAM expert slots for MTP Indexer K page";
        return false;
    }
    carved_expert_slots_ += slots_needed;
    const uint32_t pages_in_slab =
        static_cast<uint32_t>((static_cast<uint64_t>(slots_needed) * cfg_.expert_slot_bytes) / pbytes);
    for (uint32_t k = pages_in_slab; k > 1u; --k) {
        free_mtp_idx_vram_.push_back(slab + static_cast<uint64_t>(k - 1u) * pbytes);
    }
    out_dev = slab;
    return true;
}

bool Mistral5KvPager::alloc_main_kv_vram_page(uint8_t*& out_dev) {
    if (!free_main_kv_vram_.empty()) {
        out_dev = free_main_kv_vram_.back();
        free_main_kv_vram_.pop_back();
        return true;
    }
    if (!ops_.carve_expert_slots) return false;
    const uint64_t pbytes = main_kv_page_bytes();
    // Carve 2 main FP8 KV pages from 3 contiguous slots when 2*pbytes <= 3*slot_bytes (1.5 slots/page vs 2!).
    uint32_t slots_to_carve = static_cast<uint32_t>((pbytes + cfg_.expert_slot_bytes - 1ull) / cfg_.expert_slot_bytes);
    uint32_t pages_in_slab = 1u;
    if (active_hot_vram_window_pages_ >= vram_kv_pages_ + 2u &&
        2ull * pbytes <= 3ull * cfg_.expert_slot_bytes &&
        slots_to_carve == 2u) {
        uint8_t* pair_slab = ops_.carve_expert_slots(ops_.ctx, 3u);
        if (pair_slab != nullptr) {
            carved_expert_slots_ += 3u;
            free_main_kv_vram_.push_back(pair_slab + pbytes);
            out_dev = pair_slab;
            return true;
        }
    }
    uint8_t* slab = ops_.carve_expert_slots(ops_.ctx, slots_to_carve);
    if (!slab) return false;
    carved_expert_slots_ += slots_to_carve;
    pages_in_slab =
        static_cast<uint32_t>((static_cast<uint64_t>(slots_to_carve) * cfg_.expert_slot_bytes) / pbytes);
    for (uint32_t k = pages_in_slab; k > 1u; --k) {
        free_main_kv_vram_.push_back(slab + static_cast<uint64_t>(k - 1u) * pbytes);
    }
    out_dev = slab;
    return true;
}

bool Mistral5KvPager::alloc_mtp_kv_vram_page(uint8_t*& out_dev) {
    if (!free_mtp_kv_vram_.empty()) {
        out_dev = free_mtp_kv_vram_.back();
        free_mtp_kv_vram_.pop_back();
        return true;
    }
    if (!ops_.carve_expert_slots) return false;
    const uint64_t pbytes = mtp_kv_layer_stride_;
    const uint32_t slots_needed =
        (cfg_.expert_slot_bytes >= pbytes)
            ? 1u
            : static_cast<uint32_t>((pbytes + cfg_.expert_slot_bytes - 1ull) / cfg_.expert_slot_bytes);
    uint8_t* slab = ops_.carve_expert_slots(ops_.ctx, slots_needed);
    if (!slab) return false;
    carved_expert_slots_ += slots_needed;
    const uint32_t pages_in_slab =
        static_cast<uint32_t>((static_cast<uint64_t>(slots_needed) * cfg_.expert_slot_bytes) / pbytes);
    for (uint32_t k = pages_in_slab; k > 1u; --k) {
        free_mtp_kv_vram_.push_back(slab + static_cast<uint64_t>(k - 1u) * pbytes);
    }
    out_dev = slab;
    return true;
}

uint32_t Mistral5KvPager::find_oldest_host_victim(uint32_t exclude_page, uint32_t spill_limit) const noexcept {
    const uint32_t lim = std::min<uint32_t>(allocated_pages_, spill_limit);
    uint32_t victim = max_pages_;
    uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
    // Preserve sink page 0 when W_hot > 0; check pages [1 .. lim) first.
    const uint32_t start = (active_hot_vram_window_pages_ > 0u) ? 1u : 0u;
    for (uint32_t p = start; p < lim; ++p) {
        if (p == exclude_page) continue;
        if (pages_[p].kv_res == KvPageResidence::HostMapped && pages_[p].kv_host != nullptr &&
            pages_[p].touch_seq < oldest_seq) {
            oldest_seq = pages_[p].touch_seq;
            victim = p;
        }
    }
    return victim;
}

uint32_t Mistral5KvPager::find_oldest_vram_victim(uint32_t exclude_page, uint32_t spill_limit) const noexcept {
    const uint32_t lim = std::min<uint32_t>(allocated_pages_, spill_limit);
    uint32_t victim = max_pages_;
    uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
    // Never evict sink page 0 (preserves attention sinks in GDDR7); pick oldest non-sink VRAM page.
    for (uint32_t p = 1u; p < lim; ++p) {
        if (p == exclude_page) continue;
        if (pages_[p].kv_res == KvPageResidence::Vram && pages_[p].touch_seq < oldest_seq) {
            oldest_seq = pages_[p].touch_seq;
            victim = p;
        }
    }
    return victim;
}

bool Mistral5KvPager::spill_host_page_to_nvme(uint32_t victim,
                                              bool skip_write,
                                              HostMappedBuf& out_reused_buf,
                                              std::string& err) {
    out_reused_buf = {};
    if (victim >= allocated_pages_ || pages_[victim].kv_res != KvPageResidence::HostMapped ||
        pages_[victim].kv_host == nullptr) {
        err = "Mistral5KvPager::spill_host_page_to_nvme: invalid host victim page";
        return false;
    }
    if (!ensure_nvme_file_open(err)) return false;
    const uint64_t kv_bytes = main_kv_page_bytes();
    if ((nvme_next_slot_ & 15u) == 0u && !nvme_file_.check_disk_headroom(kv_bytes, err)) {
        return false;
    }
    const uint32_t slot = nvme_next_slot_;
    if (!skip_write) {
        if (!nvme_file_.write_bytes(static_cast<uint64_t>(slot) * kv_bytes, pages_[victim].kv_host, kv_bytes, err)) {
            return false;
        }
    }
    if (!update_device_table_entry(d_kv_pages_, victim, nullptr, err)) {
        return false;
    }
    out_reused_buf = HostMappedBuf{pages_[victim].kv_host, pages_[victim].kv_dev};
    pages_[victim].kv_res = KvPageResidence::NvmeSpilled;
    pages_[victim].kv_host = nullptr;
    pages_[victim].kv_dev = nullptr;
    pages_[victim].nvme_slot = static_cast<int32_t>(slot);
    ++nvme_next_slot_;
    if (host_kv_pages_ > 0u) --host_kv_pages_;
    ++nvme_kv_pages_;
    ++nvme_page_spills_;
    nvme_page_mask_[victim >> 6] |= (1ull << (victim & 63u));
    return true;
}

bool Mistral5KvPager::spill_vram_page_to_nvme(uint32_t victim,
                                              bool skip_write,
                                              uint8_t*& out_reusable_vram_ptr,
                                              std::string& err) {
    out_reusable_vram_ptr = nullptr;
    if (victim >= allocated_pages_ || pages_[victim].kv_res != KvPageResidence::Vram ||
        pages_[victim].kv_dev == nullptr) {
        err = "Mistral5KvPager::spill_vram_page_to_nvme: invalid VRAM victim page";
        return false;
    }
    if (!ensure_nvme_file_open(err)) return false;
    const uint64_t kv_bytes = main_kv_page_bytes();
    if ((nvme_next_slot_ & 15u) == 0u && !nvme_file_.check_disk_headroom(kv_bytes, err)) {
        return false;
    }
    const uint32_t slot = nvme_next_slot_;
    if (!skip_write) {
        if (h_nvme_spill_bounce_ == nullptr || h_nvme_spill_bounce_bytes_ < kv_bytes) {
            if (h_nvme_spill_bounce_ != nullptr) {
                compat::aligned_free_bytes(h_nvme_spill_bounce_);
                h_nvme_spill_bounce_ = nullptr;
                h_nvme_spill_bounce_bytes_ = 0u;
            }
            const size_t alloc_sz = static_cast<size_t>(
                (kv_bytes + (kNvmeKvPageAlign - 1ull)) & ~(kNvmeKvPageAlign - 1ull));
            auto* b = static_cast<uint8_t*>(compat::aligned_alloc_bytes(kNvmeKvPageAlign, alloc_sz));
            if (b == nullptr) {
                err = "Mistral5KvPager: failed to allocate 4 KiB-aligned VRAM->NVMe spill bounce buffer";
                return false;
            }
            h_nvme_spill_bounce_ = b;
            h_nvme_spill_bounce_bytes_ = static_cast<uint64_t>(alloc_sz);
        }
        if (!ops_.copy_d2h(ops_.ctx, h_nvme_spill_bounce_, pages_[victim].kv_dev, kv_bytes, err)) {
            return false;
        }
        if (!nvme_file_.write_bytes(static_cast<uint64_t>(slot) * kv_bytes, h_nvme_spill_bounce_, kv_bytes, err)) {
            return false;
        }
    }
    if (!update_device_table_entry(d_kv_pages_, victim, nullptr, err)) {
        return false;
    }
    out_reusable_vram_ptr = pages_[victim].kv_dev;
    pages_[victim].kv_res = KvPageResidence::NvmeSpilled;
    pages_[victim].kv_host = nullptr;
    pages_[victim].kv_dev = nullptr;
    pages_[victim].nvme_slot = static_cast<int32_t>(slot);
    ++nvme_next_slot_;
    if (vram_kv_pages_ > 0u) --vram_kv_pages_;
    ++nvme_kv_pages_;
    ++nvme_page_spills_;
    nvme_page_mask_[victim >> 6] |= (1ull << (victim & 63u));
    return true;
}

bool Mistral5KvPager::evict_victim_vram_kv_page(uint32_t exclude_page,
                                                uint32_t spill_limit,
                                                bool can_nvme_spill,
                                                bool skip_nvme_write,
                                                uint8_t*& out_reusable_vram_ptr,
                                                std::string& err) {
    out_reusable_vram_ptr = nullptr;
    if (!cfg_.allow_host_mapped_kv && !(can_nvme_spill && effective_kv_ram_cap_pages_ == 0u)) return false;

    const uint32_t victim = find_oldest_vram_victim(exclude_page, allocated_pages_);
    if (victim >= max_pages_) return false;

    // Direct VRAM -> NVMe spill when kv_ram_cap_pages == 0 and victim is immutable (< spill_limit).
    if (can_nvme_spill && effective_kv_ram_cap_pages_ == 0u && victim < spill_limit) {
        return spill_vram_page_to_nvme(victim, skip_nvme_write, out_reusable_vram_ptr, err);
    }

    if (!cfg_.allow_host_mapped_kv) return false;
    if (cfg_.max_host_kv_pages > 0u && host_kv_pages_ >= cfg_.max_host_kv_pages) {
        err = "Mistral5KvPager: host-mapped KV page cap exceeded";
        return false;
    }

    const uint64_t kv_bytes = main_kv_page_bytes();
    HostMappedBuf hb{};
    bool have_hb = false;

    // If host RAM KV hit kv_ram_cap_pages, spill an immutable cold host page to NVMe and reuse its buffer.
    if (can_nvme_spill && host_kv_pages_ >= effective_kv_ram_cap_pages_) {
        const uint32_t host_victim = find_oldest_host_victim(exclude_page, spill_limit);
        if (host_victim < max_pages_) {
            if (!spill_host_page_to_nvme(host_victim, skip_nvme_write, hb, err)) return false;
            have_hb = true;
        }
    }

    if (!have_hb) {
        bool oom = false;
        if (!acquire_host_mapped(free_main_kv_host_, kv_bytes, hb, err, &oom)) {
            if (oom && can_nvme_spill) {
                const uint32_t host_victim = find_oldest_host_victim(exclude_page, spill_limit);
                if (host_victim < max_pages_) {
                    err.clear();
                    if (!spill_host_page_to_nvme(host_victim, skip_nvme_write, hb, err)) return false;
                    have_hb = true;
                } else if (victim < spill_limit) {
                    err.clear();
                    return spill_vram_page_to_nvme(victim, skip_nvme_write, out_reusable_vram_ptr, err);
                }
            }
            if (!have_hb) return false;
        }
    }

    uint8_t* old_vram = pages_[victim].kv_dev;
    if (!ops_.copy_d2h(ops_.ctx, hb.host, old_vram, kv_bytes, err)) {
        recycle_host_mapped(free_main_kv_host_, hb);
        return false;
    }
    if (!update_device_table_entry(d_kv_pages_, victim, static_cast<uint8_t*>(hb.dev), err)) {
        recycle_host_mapped(free_main_kv_host_, hb);
        return false;
    }

    pages_[victim].kv_res = KvPageResidence::HostMapped;
    pages_[victim].kv_dev = static_cast<uint8_t*>(hb.dev);
    pages_[victim].kv_host = hb.host;
    pages_[victim].nvme_slot = -1;
    --vram_kv_pages_;
    ++host_kv_pages_;
    ++host_evictions_;
    out_reusable_vram_ptr = old_vram;
    return true;
}

bool Mistral5KvPager::evict_victim_vram_mtp_kv_page(uint32_t exclude_page,
                                                    uint8_t*& out_reusable_vram_ptr,
                                                    std::string& err) {
    out_reusable_vram_ptr = nullptr;
    if (!cfg_.allow_host_mapped_mtp_kv) return false;
    if (cfg_.max_host_kv_pages > 0u && host_mtp_kv_pages_ >= cfg_.max_host_kv_pages) {
        err = "Mistral5KvPager: host-mapped MTP KV page cap exceeded";
        return false;
    }

    // Preserve sink page 0 in VRAM; evict oldest non-sink VRAM MTP KV page (sliding hot window).
    uint32_t victim = max_pages_;
    uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
    for (uint32_t p = 1u; p < allocated_pages_; ++p) {
        if (p == exclude_page) continue;
        if (pages_[p].mtp_kv_res == KvPageResidence::Vram && pages_[p].touch_seq < oldest_seq) {
            oldest_seq = pages_[p].touch_seq;
            victim = p;
        }
    }
    if (victim >= max_pages_) return false;

    const uint64_t mtp_bytes = mtp_kv_layer_stride_;
    HostMappedBuf hb{};
    if (!acquire_host_mapped(free_mtp_kv_host_, mtp_bytes, hb, err)) return false;

    uint8_t* old_vram = pages_[victim].mtp_kv_dev;
    if (!ops_.copy_d2h(ops_.ctx, hb.host, old_vram, mtp_bytes, err)) {
        recycle_host_mapped(free_mtp_kv_host_, hb);
        return false;
    }
    if (!update_device_table_entry(d_mtp_kv_pages_, victim, static_cast<uint8_t*>(hb.dev), err)) {
        recycle_host_mapped(free_mtp_kv_host_, hb);
        return false;
    }

    pages_[victim].mtp_kv_res = KvPageResidence::HostMapped;
    pages_[victim].mtp_kv_dev = static_cast<uint8_t*>(hb.dev);
    pages_[victim].mtp_kv_host = hb.host;
    --vram_mtp_kv_pages_;
    ++host_mtp_kv_pages_;
    out_reusable_vram_ptr = old_vram;
    return true;
}

bool Mistral5KvPager::shed_one_vram_kv_page_to_host(bool& out_evicted, std::string& err) {
    out_evicted = false;
    if (!initialized_) return true;
    if (in_graph_step_) {
        err = "Mistral5KvPager::shed_one_vram_kv_page_to_host refused inside active CUDA graph step";
        return false;
    }
    uint8_t* freed_vram = nullptr;
    if (!evict_victim_vram_kv_page(max_pages_, /*spill_limit=*/0u, /*can_nvme_spill=*/false,
                                   /*skip_nvme_write=*/false, freed_vram, err)) {
        return err.empty();
    }
    if (freed_vram != nullptr) {
        free_main_kv_vram_.push_back(freed_vram);
        // Shrink active hot window so subsequent ensure_pages() honors the shed until reset().
        if (active_hot_vram_window_pages_ > vram_kv_pages_) {
            active_hot_vram_window_pages_ = vram_kv_pages_;
        }
        out_evicted = true;
    }
    return true;
}

bool Mistral5KvPager::shed_one_host_kv_page_to_nvme(uint32_t written_pages,
                                                    bool& out_spilled,
                                                    std::string& err,
                                                    bool allow_spill_unwritten) {
    out_spilled = false;
    if (!initialized_ || !nvme_spill_enabled_) return true;
    if (in_graph_step_) {
        err = "Mistral5KvPager::shed_one_host_kv_page_to_nvme refused inside active CUDA graph step";
        return false;
    }
    const uint32_t spill_limit =
        allow_spill_unwritten ? allocated_pages_ : std::min<uint32_t>(allocated_pages_, written_pages);
    const uint32_t victim = find_oldest_host_victim(max_pages_, spill_limit);
    if (victim >= max_pages_) return true;

    HostMappedBuf freed{};
    if (!spill_host_page_to_nvme(victim, /*skip_write=*/false, freed, err)) {
        return false;
    }
    if (freed.host != nullptr && ops_.free_host_mapped) {
        ops_.free_host_mapped(ops_.ctx, freed.host);
    }
    out_spilled = true;
    return true;
}

bool Mistral5KvPager::allocate_one_page(uint32_t page_idx,
                                        bool outside_hot_window,
                                        uint32_t spill_limit,
                                        bool can_nvme_spill,
                                        bool allow_spill_unwritten,
                                        std::string& err) {
    auto& pe = pages_[page_idx];
    const PageEntry saved_pe = pe;
    bool committed = false;

    auto rollback = [&]() {
        if (committed) return;
        std::string ignore_err;
        if (saved_pe.mtp_kv_res == KvPageResidence::Unallocated && pe.mtp_kv_res != KvPageResidence::Unallocated) {
            if (pe.mtp_kv_res == KvPageResidence::Vram && pe.mtp_kv_dev) {
                free_mtp_kv_vram_.push_back(pe.mtp_kv_dev);
                --vram_mtp_kv_pages_;
            } else if (pe.mtp_kv_res == KvPageResidence::HostMapped && pe.mtp_kv_host) {
                recycle_host_mapped(free_mtp_kv_host_, HostMappedBuf{pe.mtp_kv_host, pe.mtp_kv_dev});
                --host_mtp_kv_pages_;
            }
            if (d_mtp_kv_pages_) (void)update_device_table_entry(d_mtp_kv_pages_, page_idx, nullptr, ignore_err);
            pe.mtp_kv_res = KvPageResidence::Unallocated;
            pe.mtp_kv_dev = nullptr;
            pe.mtp_kv_host = nullptr;
        }
        if (saved_pe.mtp_idx_res == KvPageResidence::Unallocated && pe.mtp_idx_res != KvPageResidence::Unallocated) {
            if (pe.mtp_idx_dev) free_mtp_idx_vram_.push_back(pe.mtp_idx_dev);
            --vram_mtp_idx_pages_;
            if (d_mtp_idx_pages_) (void)update_device_table_entry(d_mtp_idx_pages_, page_idx, nullptr, ignore_err);
            pe.mtp_idx_res = KvPageResidence::Unallocated;
            pe.mtp_idx_dev = nullptr;
        }
        if (saved_pe.kv_res == KvPageResidence::Unallocated && pe.kv_res != KvPageResidence::Unallocated) {
            if (pe.kv_res == KvPageResidence::Vram && pe.kv_dev) {
                free_main_kv_vram_.push_back(pe.kv_dev);
                --vram_kv_pages_;
            } else if (pe.kv_res == KvPageResidence::HostMapped && pe.kv_host) {
                recycle_host_mapped(free_main_kv_host_, HostMappedBuf{pe.kv_host, pe.kv_dev});
                --host_kv_pages_;
            } else if (pe.kv_res == KvPageResidence::NvmeSpilled) {
                nvme_page_mask_[page_idx >> 6] &= ~(1ull << (page_idx & 63u));
                if (nvme_kv_pages_ > 0u) --nvme_kv_pages_;
            }
            if (d_kv_pages_) (void)update_device_table_entry(d_kv_pages_, page_idx, nullptr, ignore_err);
            pe.kv_res = KvPageResidence::Unallocated;
            pe.kv_dev = nullptr;
            pe.kv_host = nullptr;
            pe.nvme_slot = -1;
        }
        if (saved_pe.idx_res == KvPageResidence::Unallocated && pe.idx_res != KvPageResidence::Unallocated) {
            if (pe.idx_dev) free_main_idx_vram_.push_back(pe.idx_dev);
            --vram_idx_pages_;
            if (d_idx_pages_) (void)update_device_table_entry(d_idx_pages_, page_idx, nullptr, ignore_err);
            pe.idx_res = KvPageResidence::Unallocated;
            pe.idx_dev = nullptr;
        }
        pe.touch_seq = saved_pe.touch_seq;
    };
    struct ScopeGuard {
        decltype(rollback)& fn;
        ~ScopeGuard() { fn(); }
    } guard{rollback};

    pe.touch_seq = ++touch_seq_;

    // 1. Main Indexer K: ALWAYS VRAM-resident!
    if (pe.idx_res == KvPageResidence::Unallocated) {
        uint8_t* idx_ptr = nullptr;
        if (!alloc_main_idx_vram_page(idx_ptr, err)) return false;
        if (!update_device_table_entry(d_idx_pages_, page_idx, idx_ptr, err)) {
            free_main_idx_vram_.push_back(idx_ptr);
            return false;
        }
        pe.idx_res = KvPageResidence::Vram;
        pe.idx_dev = idx_ptr;
        ++vram_idx_pages_;
    }

    // 2. Main FP8/BF16 KV: keep sink page 0 + newest (W_hot - 1) pages in VRAM; evict older middle pages
    //    to host-mapped RAM; past kv_ram_cap_pages, spill completed cold pages (< spill_limit) to NVMe.
    if (pe.kv_res == KvPageResidence::Unallocated) {
        uint8_t* vram_ptr = nullptr;
        const bool prefer_cold_main =
            outside_hot_window && (cfg_.allow_host_mapped_kv || (can_nvme_spill && allow_spill_unwritten));
        if (!prefer_cold_main && active_hot_vram_window_pages_ > 0u) {
            if (vram_kv_pages_ < active_hot_vram_window_pages_) {
                (void)alloc_main_kv_vram_page(vram_ptr);
            } else if (cfg_.allow_host_mapped_kv || (can_nvme_spill && effective_kv_ram_cap_pages_ == 0u)) {
                // Sliding hot window full: evict oldest non-sink VRAM page (to host RAM or directly to NVMe)
                // and reuse its VRAM slab -> zero extra expert slots carved!
                std::string ev_err;
                if (evict_victim_vram_kv_page(page_idx, spill_limit, can_nvme_spill, /*skip_nvme_write=*/false,
                                              vram_ptr, ev_err)) {
                    // vram_ptr now points to the recycled VRAM page.
                } else if (!ev_err.empty()) {
                    err = ev_err;
                    return false;
                }
            }
        }
        if (vram_ptr != nullptr) {
            if (!update_device_table_entry(d_kv_pages_, page_idx, vram_ptr, err)) {
                free_main_kv_vram_.push_back(vram_ptr);
                return false;
            }
            pe.kv_res = KvPageResidence::Vram;
            pe.kv_dev = vram_ptr;
            pe.kv_host = nullptr;
            pe.nvme_slot = -1;
            ++vram_kv_pages_;
        } else if (can_nvme_spill && allow_spill_unwritten && host_kv_pages_ >= effective_kv_ram_cap_pages_) {
            // Bulk restore / unwritten pre-allocation past RAM cap: assign NVMe slot directly (0 garbage I/O).
            if (!ensure_nvme_file_open(err)) return false;
            const uint64_t kv_bytes = main_kv_page_bytes();
            if ((nvme_next_slot_ & 15u) == 0u && !nvme_file_.check_disk_headroom(kv_bytes, err)) return false;
            if (!update_device_table_entry(d_kv_pages_, page_idx, nullptr, err)) return false;
            pe.kv_res = KvPageResidence::NvmeSpilled;
            pe.kv_dev = nullptr;
            pe.kv_host = nullptr;
            pe.nvme_slot = static_cast<int32_t>(nvme_next_slot_++);
            ++nvme_kv_pages_;
            ++nvme_page_spills_;
            nvme_page_mask_[page_idx >> 6] |= (1ull << (page_idx & 63u));
        } else if (cfg_.allow_host_mapped_kv) {
            if (cfg_.max_host_kv_pages > 0u && host_kv_pages_ >= cfg_.max_host_kv_pages) {
                err = "Mistral5KvPager: host-mapped KV page cap exceeded";
                return false;
            }
            HostMappedBuf hb{};
            bool have_hb = false;
            if (can_nvme_spill && host_kv_pages_ >= effective_kv_ram_cap_pages_) {
                const uint32_t host_victim = find_oldest_host_victim(page_idx, spill_limit);
                if (host_victim < max_pages_) {
                    if (!spill_host_page_to_nvme(host_victim, /*skip_write=*/false, hb, err)) return false;
                    have_hb = true;
                }
            }
            if (!have_hb) {
                bool oom = false;
                if (!acquire_host_mapped(free_main_kv_host_, main_kv_page_bytes(), hb, err, &oom)) {
                    if (oom && can_nvme_spill) {
                        const uint32_t host_victim = find_oldest_host_victim(page_idx, spill_limit);
                        if (host_victim < max_pages_) {
                            err.clear();
                            if (!spill_host_page_to_nvme(host_victim, /*skip_write=*/false, hb, err)) return false;
                            have_hb = true;
                        }
                    }
                    if (!have_hb) return false;
                }
            }
            if (!update_device_table_entry(d_kv_pages_, page_idx, static_cast<uint8_t*>(hb.dev), err)) {
                recycle_host_mapped(free_main_kv_host_, hb);
                return false;
            }
            pe.kv_res = KvPageResidence::HostMapped;
            pe.kv_dev = static_cast<uint8_t*>(hb.dev);
            pe.kv_host = hb.host;
            pe.nvme_slot = -1;
            ++host_kv_pages_;
        } else {
            err = "Mistral5KvPager: out of VRAM KV slots and host-mapped KV is disabled";
            return false;
        }
    }

    // 3. Optional MTP paged Indexer K (VRAM) + MTP KV (sliding hot VRAM window matching W_hot, host-mapped overflow).
    if (cfg_.mtp_enabled) {
        if (pe.mtp_idx_res == KvPageResidence::Unallocated) {
            uint8_t* midx = nullptr;
            if (!alloc_mtp_idx_vram_page(midx, err)) return false;
            if (!update_device_table_entry(d_mtp_idx_pages_, page_idx, midx, err)) {
                free_mtp_idx_vram_.push_back(midx);
                return false;
            }
            pe.mtp_idx_res = KvPageResidence::Vram;
            pe.mtp_idx_dev = midx;
            ++vram_mtp_idx_pages_;
        }
        if (pe.mtp_kv_res == KvPageResidence::Unallocated) {
            uint8_t* mkv = nullptr;
            const bool prefer_host_mtp = outside_hot_window && cfg_.allow_host_mapped_mtp_kv;
            if (!prefer_host_mtp && active_hot_vram_window_pages_ > 0u) {
                if (vram_mtp_kv_pages_ < active_hot_vram_window_pages_) {
                    (void)alloc_mtp_kv_vram_page(mkv);
                } else if (cfg_.allow_host_mapped_mtp_kv) {
                    std::string ev_err;
                    if (evict_victim_vram_mtp_kv_page(page_idx, mkv, ev_err)) {
                        // mkv now points to the recycled VRAM MTP slab.
                    } else if (!ev_err.empty()) {
                        err = ev_err;
                        return false;
                    }
                }
            }
            if (mkv != nullptr) {
                if (!update_device_table_entry(d_mtp_kv_pages_, page_idx, mkv, err)) {
                    free_mtp_kv_vram_.push_back(mkv);
                    return false;
                }
                pe.mtp_kv_res = KvPageResidence::Vram;
                pe.mtp_kv_dev = mkv;
                pe.mtp_kv_host = nullptr;
                ++vram_mtp_kv_pages_;
            } else if (cfg_.allow_host_mapped_mtp_kv) {
                if (cfg_.max_host_kv_pages > 0u && host_mtp_kv_pages_ >= cfg_.max_host_kv_pages) {
                    err = "Mistral5KvPager: host-mapped MTP KV page cap exceeded";
                    return false;
                }
                HostMappedBuf hb{};
                if (!acquire_host_mapped(free_mtp_kv_host_, mtp_kv_layer_stride_, hb, err)) return false;
                if (!update_device_table_entry(d_mtp_kv_pages_, page_idx, static_cast<uint8_t*>(hb.dev), err)) {
                    recycle_host_mapped(free_mtp_kv_host_, hb);
                    return false;
                }
                pe.mtp_kv_res = KvPageResidence::HostMapped;
                pe.mtp_kv_dev = static_cast<uint8_t*>(hb.dev);
                pe.mtp_kv_host = hb.host;
                ++host_mtp_kv_pages_;
            } else {
                err = "Mistral5KvPager: out of VRAM slots for MTP KV and host-mapped MTP KV is disabled";
                return false;
            }
        }
    }

    committed = true;
    return true;
}

bool Mistral5KvPager::ensure_pages_for_tokens(uint32_t needed_tokens, std::string& err) {
    return ensure_pages_for_tokens(needed_tokens, /*written_tokens=*/0u, err, /*allow_spill_unwritten=*/false);
}

bool Mistral5KvPager::ensure_pages_for_tokens(uint32_t needed_tokens,
                                              uint32_t written_tokens,
                                              std::string& err,
                                              bool allow_spill_unwritten) {
    if (needed_tokens == 0u) return true;
    const uint32_t needed_pages = (needed_tokens + kPageTokens - 1u) / kPageTokens;
    // Active-write-page exclusion: ONLY fully completed pages strictly below `written_tokens >> 10`
    // are eligible for NVMe spill during live prefill/decode.
    const uint32_t written_pages = written_tokens >> kPageShift;
    return ensure_pages(needed_pages, written_pages, err, allow_spill_unwritten);
}

bool Mistral5KvPager::ensure_pages(uint32_t needed_pages, std::string& err) {
    return ensure_pages(needed_pages, /*written_pages=*/0u, err, /*allow_spill_unwritten=*/false);
}

bool Mistral5KvPager::ensure_pages(uint32_t needed_pages,
                                   uint32_t written_pages,
                                   std::string& err,
                                   bool allow_spill_unwritten) {
    if (!initialized_) {
        err = "Mistral5KvPager::ensure_pages called before init()";
        return false;
    }
    if (in_graph_step_) {
        err = "Mistral5KvPager::ensure_pages refused inside active CUDA graph step (must run at step boundary)";
        return false;
    }
    if (needed_pages > max_pages_) {
        err = "Mistral5KvPager: requested pages exceed max_ctx capacity";
        return false;
    }
    const bool can_nvme_spill = nvme_spill_enabled_ && (allow_spill_unwritten || written_pages > 0u);
    const uint32_t hot_tail =
        (active_hot_vram_window_pages_ > 1u) ? (active_hot_vram_window_pages_ - 1u) : 0u;
    const uint32_t hot_start = (needed_pages > hot_tail) ? (needed_pages - hot_tail) : 1u;
    for (uint32_t p = allocated_pages_; p < needed_pages; ++p) {
        const uint32_t spill_limit =
            allow_spill_unwritten ? allocated_pages_ : std::min<uint32_t>(allocated_pages_, written_pages);
        const bool outside_hot_window =
            (active_hot_vram_window_pages_ == 0u) || (p > 0u && p < hot_start);
        if (!allocate_one_page(p, outside_hot_window, spill_limit, can_nvme_spill, allow_spill_unwritten, err)) {
            return false;
        }
        allocated_pages_ = p + 1u;
    }
    return true;
}

bool Mistral5KvPager::stage_nvme_pages(uint32_t dsa_layer,
                                       const int32_t* d_selected_tokens,
                                       uint32_t count,
                                       uint32_t max_token_pos,
                                       void* stream,
                                       std::string& err,
                                       uint32_t local_window_tokens) {
    if (nvme_kv_pages_ == 0u) return true;
    if (!initialized_) {
        err = "Mistral5KvPager::stage_nvme_pages called before init()";
        return false;
    }
    if (in_graph_step_) {
        err = "Mistral5KvPager::stage_nvme_pages refused inside active CUDA graph step";
        return false;
    }
    if (dsa_layer >= cfg_.num_dsa_layers) {
        err = "Mistral5KvPager::stage_nvme_pages: dsa_layer out of range";
        return false;
    }
    if (nvme_stage_quarantined_) {
        err = "Mistral5KvPager::stage_nvme_pages: NVMe staging pool quarantined after io_uring drain failure; reset() required";
        return false;
    }

    const size_t mask_words = nvme_page_mask_.size();
    stage_needed_mask_.assign(mask_words, 0ull);

    // P0 stream ordering: ALWAYS sync `stream` before touching staging slots or `d_kv_pages_`
    // so any prior DSA/DFly2 layer kernel on `stream` has finished reading old page pointers and slots.
    if (d_selected_tokens != nullptr && count > 0u) {
        if (h_selected_buf_.size() < count) h_selected_buf_.resize(count);
        const uint64_t bytes = static_cast<uint64_t>(count) * sizeof(int32_t);
        if (ops_.copy_d2h_async != nullptr) {
            if (!ops_.copy_d2h_async(ops_.ctx, h_selected_buf_.data(), d_selected_tokens, bytes, stream, err)) {
                return false;
            }
            if (!sync_stream_if_present(stream, err)) return false;
        } else {
            if (!sync_stream_if_present(stream, err)) return false;
            if (!ops_.copy_d2h(ops_.ctx, h_selected_buf_.data(), d_selected_tokens, bytes, err)) return false;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            const int32_t cell = h_selected_buf_[i];
            if (cell < 0) continue;
            const uint32_t tok = static_cast<uint32_t>(cell);
            if (tok > max_token_pos) continue;
            const uint32_t pid = tok >> kPageShift;
            if (pid < allocated_pages_) {
                stage_needed_mask_[pid >> 6] |= (1ull << (pid & 63u));
            }
        }
        // Always include the causal tail page (plus any local-window trailing pages for DFly2).
        const uint32_t tail_start = (local_window_tokens > 0u && max_token_pos >= local_window_tokens)
                                        ? (max_token_pos + 1u - local_window_tokens)
                                        : ((local_window_tokens > 0u) ? 0u : max_token_pos);
        const uint32_t tail_pid0 = tail_start >> kPageShift;
        const uint32_t tail_pid1 = max_token_pos >> kPageShift;
        for (uint32_t tp = tail_pid0; tp <= tail_pid1 && tp < allocated_pages_; ++tp) {
            stage_needed_mask_[tp >> 6] |= (1ull << (tp & 63u));
        }
    } else {
        if (!sync_stream_if_present(stream, err)) return false;
        const uint32_t max_pid = std::min<uint32_t>(allocated_pages_, (max_token_pos >> kPageShift) + 1u);
        for (uint32_t pid = 0u; pid < max_pid; ++pid) {
            stage_needed_mask_[pid >> 6] |= (1ull << (pid & 63u));
        }
    }

    stage_needed_pages_.clear();
    for (size_t w = 0u; w < mask_words; ++w) {
        uint64_t m = stage_needed_mask_[w] & nvme_page_mask_[w];
        while (m != 0ull) {
            const uint32_t bit = static_cast<uint32_t>(std::countr_zero(m));
            const uint32_t pid = static_cast<uint32_t>((w << 6) + bit);
            if (pid < allocated_pages_) {
                stage_needed_pages_.push_back(pid);
            }
            m &= (m - 1ull);
        }
    }
    const uint32_t n_needed = static_cast<uint32_t>(stage_needed_pages_.size());
    if (n_needed == 0u) return true;

    const auto t_stage0 = std::chrono::steady_clock::now();
    const uint64_t page_bytes = main_kv_page_bytes();
    const uint64_t layer_stride = main_kv_layer_stride_;
    const uint32_t num_layers = cfg_.num_dsa_layers;
    const uint32_t pad_layers = num_layers - 1u;

    const size_t map_size = static_cast<size_t>(max_pages_) * num_layers;
    if (nvme_page_layer_to_slot_.size() != map_size) {
        nvme_page_layer_to_slot_.assign(map_size, -1);
    }

    ++nvme_stage_gen_;
    stage_miss_pages_.clear();
    for (uint32_t i = 0u; i < n_needed; ++i) {
        const uint32_t pid = stage_needed_pages_[i];
        const size_t key = static_cast<size_t>(pid) * num_layers + dsa_layer;
        const int32_t s_idx = nvme_page_layer_to_slot_[key];
        if (s_idx >= 0) {
            auto& sl = nvme_stage_slots_[static_cast<size_t>(s_idx)];
            sl.pinned_gen = nvme_stage_gen_;
            sl.last_used = ++nvme_lru_tick_;
            h_kv_page_ptrs_[pid] =
                sl.chunk_dev_base + static_cast<size_t>(pad_layers + sl.local_idx - dsa_layer) * layer_stride;
        } else {
            stage_miss_pages_.push_back(pid);
        }
    }
    const uint32_t n_miss = static_cast<uint32_t>(stage_miss_pages_.size());
    ++nvme_stage_calls_;
    nvme_stage_hits_ += static_cast<uint64_t>(n_needed - n_miss);

    // Mandatory correctness floor: a single layer must always fit all `n_needed` pages simultaneously.
    while (nvme_stage_slots_.size() < n_needed) {
        if (!alloc_nvme_stage_chunk(err)) return false;
    }

    // Proactive cross-layer pool growth prevents LRU thrashing across all `num_dsa_layers`.
    const uint64_t desired_cross_layer =
        static_cast<uint64_t>(std::min<uint32_t>(n_needed, nvme_kv_pages_)) * num_layers;
    const uint32_t proactive_ceiling = static_cast<uint32_t>(
        std::min<uint64_t>(desired_cross_layer, kNvmeKvMaxProactiveStageSlots));
    if (nvme_stage_slots_.size() < proactive_ceiling) {
        uint64_t host_total = 0u, host_avail = 0u, host_swap = 0u;
        compat::query_host_mem_bytes(host_total, host_avail, host_swap);
        const uint32_t target_slots = compute_nvme_stage_target_slots(
            n_needed, nvme_kv_pages_, static_cast<uint32_t>(nvme_stage_slots_.size()),
            layer_stride, host_avail, num_layers, kNvmeKvStageChunkSlots,
            kNvmeKvMaxProactiveStageSlots, kNvmeKvMinFreeRamBytes);
        while (nvme_stage_slots_.size() < target_slots) {
            std::string grow_err;
            if (!alloc_nvme_stage_chunk(grow_err)) break;
        }
    }

    if (n_miss > 0u) {
        auto get_slot_fn = [](const void* ctx, uint32_t pid) -> int32_t {
            return static_cast<const PageEntry*>(ctx)[pid].nvme_slot;
        };
        stage_pending_.resize(n_miss);
        // Phase A: reserve distinct unpinned victims and detach old mappings only.
        const uint32_t n_read_miss = nvme_stage_phase_a_reserve(
            stage_miss_pages_.data(), n_miss, dsa_layer, num_layers, page_bytes, layer_stride,
            nvme_stage_gen_, allocated_pages_, pages_.data(), +get_slot_fn,
            nvme_stage_slots_, nvme_page_layer_to_slot_, h_kv_page_ptrs_.data(), stage_pending_.data());

        // Phase B: batched NVMe read into 4 KiB-aligned pinned-mapped staging buffers.
        stage_slices_.resize(n_read_miss);
        for (uint32_t i = 0u; i < n_read_miss; ++i) {
            stage_slices_[i] = NvmeReadSlice{stage_pending_[i].file_off, stage_pending_[i].dst_ptr, layer_stride};
        }
        if (!nvme_file_.read_batch(stage_slices_.data(), n_read_miss, err)) {
            nvme_stage_phase_b_rollback(stage_pending_.data(), n_read_miss, nvme_stage_slots_);
            if (nvme_file_.drain_failed()) {
                nvme_stage_quarantined_ = true;
            }
            // Push any Phase-A victim nullifications in h_kv_page_ptrs_ to d_kv_pages_ so the GPU
            // never holds a stale pointer to an evicted/partially overwritten staging slot.
            std::string sync_err;
            const uint64_t rb_ptr_bytes = static_cast<uint64_t>(allocated_pages_) * sizeof(uint8_t*);
            if (ops_.copy_h2d_async != nullptr) {
                if (ops_.copy_h2d_async(ops_.ctx, d_kv_pages_, h_kv_page_ptrs_.data(), rb_ptr_bytes, stream, sync_err)) {
                    (void)sync_stream_if_present(stream, sync_err);
                }
            } else {
                (void)ops_.copy_h2d(ops_.ctx, d_kv_pages_, h_kv_page_ptrs_.data(), rb_ptr_bytes, sync_err);
            }
            return false;
        }

        // Phase C: atomically publish verified staging slots and shifted device base pointers.
        nvme_stage_phase_c_commit(stage_pending_.data(), n_read_miss, dsa_layer, num_layers, layer_stride,
                                  nvme_stage_gen_, nvme_lru_tick_, nvme_page_reads_,
                                  nvme_stage_slots_, nvme_page_layer_to_slot_, h_kv_page_ptrs_.data());
    }

    // P0 stream ordering: upload updated `d_kv_pages_[0..allocated_pages_-1]` on `stream` and sync
    // before returning so host mirror is never clobbered mid-H2D and every subsequent kernel sees valid pointers.
    const uint64_t ptr_bytes = static_cast<uint64_t>(allocated_pages_) * sizeof(uint8_t*);
    bool ok = false;
    if (ops_.copy_h2d_async != nullptr) {
        ok = ops_.copy_h2d_async(ops_.ctx, d_kv_pages_, h_kv_page_ptrs_.data(), ptr_bytes, stream, err) &&
             sync_stream_if_present(stream, err);
    } else {
        ok = ops_.copy_h2d(ops_.ctx, d_kv_pages_, h_kv_page_ptrs_.data(), ptr_bytes, err);
    }
    nvme_stage_ms_ +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_stage0).count();
    return ok;
}

bool Mistral5KvPager::export_packed_page(uint32_t page_idx,
                                         uint8_t* dst_host,
                                         uint64_t expected_bytes,
                                         std::string& err,
                                         bool include_mtp) const {
    if (!initialized_ || page_idx >= allocated_pages_ || dst_host == nullptr) {
        err = "Mistral5KvPager::export_packed_page: invalid page index or buffer";
        return false;
    }
    if (expected_bytes != packed_page_bytes(include_mtp)) {
        err = "Mistral5KvPager::export_packed_page: page byte size mismatch";
        return false;
    }
    const auto& pe = pages_[page_idx];
    uint64_t off = 0u;

    const uint64_t mkv_b = main_kv_page_bytes();
    if (pe.kv_res == KvPageResidence::HostMapped && pe.kv_host != nullptr) {
        std::memcpy(dst_host + off, pe.kv_host, static_cast<size_t>(mkv_b));
    } else if (pe.kv_res == KvPageResidence::Vram && pe.kv_dev != nullptr) {
        if (!ops_.copy_d2h(ops_.ctx, dst_host + off, pe.kv_dev, mkv_b, err)) return false;
    } else if (pe.kv_res == KvPageResidence::NvmeSpilled && pe.nvme_slot >= 0) {
        if (!nvme_file_.read_bytes(static_cast<uint64_t>(pe.nvme_slot) * mkv_b, dst_host + off, mkv_b, err)) {
            return false;
        }
    } else {
        err = "Mistral5KvPager::export_packed_page: main KV page unallocated";
        return false;
    }
    off += mkv_b;

    const uint64_t midx_b = main_idx_page_bytes();
    if (pe.idx_res != KvPageResidence::Vram || pe.idx_dev == nullptr) {
        err = "Mistral5KvPager::export_packed_page: main Indexer page unallocated";
        return false;
    }
    if (!ops_.copy_d2h(ops_.ctx, dst_host + off, pe.idx_dev, midx_b, err)) return false;
    off += midx_b;

    if (include_mtp && cfg_.mtp_enabled) {
        const uint64_t mtp_kv_b = mtp_kv_page_bytes();
        if (pe.mtp_kv_res == KvPageResidence::HostMapped && pe.mtp_kv_host != nullptr) {
            std::memcpy(dst_host + off, pe.mtp_kv_host, static_cast<size_t>(mtp_kv_b));
        } else if (pe.mtp_kv_res == KvPageResidence::Vram && pe.mtp_kv_dev != nullptr) {
            if (!ops_.copy_d2h(ops_.ctx, dst_host + off, pe.mtp_kv_dev, mtp_kv_b, err)) return false;
        } else {
            err = "Mistral5KvPager::export_packed_page: MTP KV page unallocated";
            return false;
        }
        off += mtp_kv_b;

        const uint64_t mtp_idx_b = mtp_idx_page_bytes();
        if (pe.mtp_idx_res != KvPageResidence::Vram || pe.mtp_idx_dev == nullptr) {
            err = "Mistral5KvPager::export_packed_page: MTP Indexer page unallocated";
            return false;
        }
        if (!ops_.copy_d2h(ops_.ctx, dst_host + off, pe.mtp_idx_dev, mtp_idx_b, err)) return false;
    }
    return true;
}

bool Mistral5KvPager::import_packed_page(uint32_t page_idx,
                                         const uint8_t* src_host,
                                         uint64_t bytes,
                                         std::string& err,
                                         bool include_mtp) {
    if (!initialized_ || src_host == nullptr) {
        err = "Mistral5KvPager::import_packed_page: pager not initialized";
        return false;
    }
    if (bytes != packed_page_bytes(include_mtp)) {
        err = "Mistral5KvPager::import_packed_page: page byte size mismatch";
        return false;
    }
    if (page_idx >= allocated_pages_) {
        if (!ensure_pages(page_idx + 1u, err)) return false;
    }
    const auto& pe = pages_[page_idx];
    uint64_t off = 0u;

    const uint64_t mkv_b = main_kv_page_bytes();
    if (pe.kv_res == KvPageResidence::HostMapped && pe.kv_host != nullptr) {
        // Direct RAM copy — zero PCIe H2D traffic for cold pages!
        std::memcpy(pe.kv_host, src_host + off, static_cast<size_t>(mkv_b));
    } else if (pe.kv_res == KvPageResidence::Vram && pe.kv_dev != nullptr) {
        if (!ops_.copy_h2d(ops_.ctx, pe.kv_dev, src_host + off, mkv_b, err)) return false;
    } else if (pe.kv_res == KvPageResidence::NvmeSpilled && pe.nvme_slot >= 0) {
        if (!nvme_file_.check_disk_headroom(mkv_b, err)) return false;
        if (!nvme_file_.write_bytes(static_cast<uint64_t>(pe.nvme_slot) * mkv_b, src_host + off, mkv_b, err)) {
            return false;
        }
        // Invalidate any cached staging slices for this page and clear device pointer until next stage.
        invalidate_nvme_stage_for_page(page_idx);
        if (!update_device_table_entry(d_kv_pages_, page_idx, nullptr, err)) return false;
    } else {
        err = "Mistral5KvPager::import_packed_page: main KV page unallocated";
        return false;
    }
    off += mkv_b;

    const uint64_t midx_b = main_idx_page_bytes();
    if (!ops_.copy_h2d(ops_.ctx, pe.idx_dev, src_host + off, midx_b, err)) return false;
    off += midx_b;

    if (include_mtp && cfg_.mtp_enabled) {
        const uint64_t mtp_kv_b = mtp_kv_page_bytes();
        if (pe.mtp_kv_res == KvPageResidence::HostMapped && pe.mtp_kv_host != nullptr) {
            std::memcpy(pe.mtp_kv_host, src_host + off, static_cast<size_t>(mtp_kv_b));
        } else if (pe.mtp_kv_res == KvPageResidence::Vram && pe.mtp_kv_dev != nullptr) {
            if (!ops_.copy_h2d(ops_.ctx, pe.mtp_kv_dev, src_host + off, mtp_kv_b, err)) return false;
        }
        off += mtp_kv_b;

        const uint64_t mtp_idx_b = mtp_idx_page_bytes();
        if (!ops_.copy_h2d(ops_.ctx, pe.mtp_idx_dev, src_host + off, mtp_idx_b, err)) return false;
    }
    return true;
}

kernels::DsaKvView Mistral5KvPager::main_kv_view(uint32_t dsa_layer) const noexcept {
    kernels::DsaKvView v{};
    v.pages = d_kv_pages_;
    v.layer_stride_bytes = main_kv_layer_stride_;
    v.layer_idx = dsa_layer;
    v.page_shift = kPageShift;
    v.page_mask = kPageMask;
    switch (cfg_.main_layout) {
        case KvPageLayout::Bf16Interleaved1024:
            v.format = kernels::DsaKvFormat::Bf16_1024;
            break;
        case KvPageLayout::Fp8Split512_16:
            v.format = kernels::DsaKvFormat::Fp8_528_Split;
            v.split_scale_offset_bytes = kFp8SplitCodesBytes;
            break;
        case KvPageLayout::Fp8Interleaved528:
        default:
            v.format = kernels::DsaKvFormat::Fp8_528;
            break;
    }
    v.has_host_pages = (host_kv_pages_ > 0u) || (nvme_kv_pages_ > 0u);
    return v;
}

kernels::DsaIdxKvView Mistral5KvPager::main_idx_view(uint32_t dsa_layer) const noexcept {
    kernels::DsaIdxKvView v{};
    v.pages = d_idx_pages_;
    v.layer_stride_bytes = idx_layer_stride_;
    v.layer_idx = dsa_layer;
    v.page_shift = kPageShift;
    v.page_mask = kPageMask;
    return v;
}

kernels::DsaKvView Mistral5KvPager::mtp_kv_view() const noexcept {
    kernels::DsaKvView v{};
    v.pages = d_mtp_kv_pages_;
    v.layer_stride_bytes = mtp_kv_layer_stride_;
    v.layer_idx = 0u;
    v.page_shift = kPageShift;
    v.page_mask = kPageMask;
    v.format = cfg_.mtp_fp8_kv ? kernels::DsaKvFormat::Fp8_528 : kernels::DsaKvFormat::Bf16_1024;
    v.has_host_pages = (host_mtp_kv_pages_ > 0u);
    return v;
}

kernels::DsaIdxKvView Mistral5KvPager::mtp_idx_view() const noexcept {
    kernels::DsaIdxKvView v{};
    v.pages = d_mtp_idx_pages_;
    v.layer_stride_bytes = idx_layer_stride_;
    v.layer_idx = 0u;
    v.page_shift = kPageShift;
    v.page_mask = kPageMask;
    return v;
}

KvPageResidence Mistral5KvPager::main_kv_residence(uint32_t page_idx) const noexcept {
    return (page_idx < pages_.size()) ? pages_[page_idx].kv_res : KvPageResidence::Unallocated;
}

KvPageResidence Mistral5KvPager::main_idx_residence(uint32_t page_idx) const noexcept {
    return (page_idx < pages_.size()) ? pages_[page_idx].idx_res : KvPageResidence::Unallocated;
}

KvPageResidence Mistral5KvPager::mtp_kv_residence(uint32_t page_idx) const noexcept {
    return (page_idx < pages_.size()) ? pages_[page_idx].mtp_kv_res : KvPageResidence::Unallocated;
}

Mistral5KvPagerStats Mistral5KvPager::stats() const noexcept {
    Mistral5KvPagerStats s{};
    s.max_pages = max_pages_;
    s.allocated_pages = allocated_pages_;
    s.vram_kv_pages = vram_kv_pages_;
    s.host_kv_pages = host_kv_pages_;
    s.nvme_kv_pages = nvme_kv_pages_;
    s.kv_ram_cap_pages = effective_kv_ram_cap_pages_;
    s.nvme_stage_slots = static_cast<uint32_t>(nvme_stage_slots_.size());
    s.vram_idx_pages = vram_idx_pages_;
    s.vram_mtp_kv_pages = vram_mtp_kv_pages_;
    s.host_mtp_kv_pages = host_mtp_kv_pages_;
    s.vram_mtp_idx_pages = vram_mtp_idx_pages_;
    s.carved_expert_slots = carved_expert_slots_;
    s.vram_kv_bytes = static_cast<uint64_t>(vram_kv_pages_) * main_kv_page_bytes() +
                      static_cast<uint64_t>(vram_mtp_kv_pages_) * mtp_kv_page_bytes();
    s.host_kv_bytes = static_cast<uint64_t>(host_kv_pages_) * main_kv_page_bytes() +
                      static_cast<uint64_t>(host_mtp_kv_pages_) * mtp_kv_page_bytes();
    s.nvme_kv_bytes = static_cast<uint64_t>(nvme_kv_pages_) * main_kv_page_bytes();
    s.vram_idx_bytes = static_cast<uint64_t>(vram_idx_pages_) * main_idx_page_bytes() +
                       static_cast<uint64_t>(vram_mtp_idx_pages_) * mtp_idx_page_bytes();
    s.host_evictions = host_evictions_;
    s.nvme_page_spills = nvme_page_spills_;
    s.nvme_page_reads = nvme_page_reads_;
    s.nvme_stage_calls = nvme_stage_calls_;
    s.nvme_stage_hits = nvme_stage_hits_;
    s.nvme_stage_ms = nvme_stage_ms_;
    s.any_host_kv_page = any_host_kv_page();
    s.nvme_direct_io = nvme_file_.direct_io();
    return s;
}

}  // namespace extensa::models::mistral5
