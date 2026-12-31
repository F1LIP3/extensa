#include "extensa/models/mistral5/kv_pager.hpp"

#include "extensa/core/memory.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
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

}  // namespace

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
    pages_.assign(max_pages_, PageEntry{});
    initialized_ = true;
    return true;
}

void Mistral5KvPager::release() {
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
    vram_kv_pages_ = 0u;
    host_kv_pages_ = 0u;
    vram_idx_pages_ = 0u;
    vram_mtp_kv_pages_ = 0u;
    host_mtp_kv_pages_ = 0u;
    vram_mtp_idx_pages_ = 0u;
    host_evictions_ = 0u;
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

    for (auto& pe : pages_) {
        if (pe.kv_res == KvPageResidence::HostMapped && pe.kv_host) {
            recycle_host_mapped(free_main_kv_host_, HostMappedBuf{pe.kv_host, pe.kv_dev});
        }
        if (pe.mtp_kv_res == KvPageResidence::HostMapped && pe.mtp_kv_host) {
            recycle_host_mapped(free_mtp_kv_host_, HostMappedBuf{pe.mtp_kv_host, pe.mtp_kv_dev});
        }
        pe = PageEntry{};
    }

    // Trim recycled host-mapped pools down to keep cap.
    while (free_main_kv_host_.size() > cfg_.host_pool_keep_pages) {
        if (ops_.free_host_mapped && free_main_kv_host_.back().host) {
            ops_.free_host_mapped(ops_.ctx, free_main_kv_host_.back().host);
        }
        free_main_kv_host_.pop_back();
    }
    while (free_mtp_kv_host_.size() > cfg_.host_pool_keep_pages) {
        if (ops_.free_host_mapped && free_mtp_kv_host_.back().host) {
            ops_.free_host_mapped(ops_.ctx, free_mtp_kv_host_.back().host);
        }
        free_mtp_kv_host_.pop_back();
    }

    free_main_kv_vram_.clear();
    free_main_idx_vram_.clear();
    free_mtp_kv_vram_.clear();
    free_mtp_idx_vram_.clear();

    // Return 100% of carved VRAM expert slots back to the MoE cache!
    if (carved_expert_slots_ > 0u && ops_.reclaim_all_expert_slots) {
        ops_.reclaim_all_expert_slots(ops_.ctx);
    }
    carved_expert_slots_ = 0u;
    allocated_pages_ = 0u;
    active_hot_vram_window_pages_ = cfg_.hot_vram_window_pages;
    vram_kv_pages_ = 0u;
    host_kv_pages_ = 0u;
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

bool Mistral5KvPager::update_device_table_entry(uint8_t** dev_table,
                                                uint32_t page_idx,
                                                uint8_t* ptr,
                                                std::string& err) {
    if (!dev_table || page_idx >= max_pages_) {
        err = "Mistral5KvPager: page table index out of range";
        return false;
    }
    return ops_.copy_h2d(ops_.ctx, dev_table + page_idx, &ptr, sizeof(uint8_t*), err);
}

bool Mistral5KvPager::acquire_host_mapped(std::vector<HostMappedBuf>& pool,
                                          uint64_t bytes,
                                          HostMappedBuf& out,
                                          std::string& err) {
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

bool Mistral5KvPager::evict_victim_vram_kv_page(uint32_t exclude_page,
                                                uint8_t*& out_reusable_vram_ptr,
                                                std::string& err) {
    out_reusable_vram_ptr = nullptr;
    if (!cfg_.allow_host_mapped_kv) return false;
    if (cfg_.max_host_kv_pages > 0u && host_kv_pages_ >= cfg_.max_host_kv_pages) {
        err = "Mistral5KvPager: host-mapped KV page cap exceeded";
        return false;
    }

    // Never evict sink page 0 (preserves attention sinks in GDDR7); pick oldest non-sink VRAM page.
    uint32_t victim = max_pages_;
    uint64_t oldest_seq = std::numeric_limits<uint64_t>::max();
    for (uint32_t p = 1u; p < allocated_pages_; ++p) {
        if (p == exclude_page) continue;
        if (pages_[p].kv_res == KvPageResidence::Vram && pages_[p].touch_seq < oldest_seq) {
            oldest_seq = pages_[p].touch_seq;
            victim = p;
        }
    }
    if (victim >= max_pages_) return false;

    const uint64_t kv_bytes = main_kv_page_bytes();
    HostMappedBuf hb{};
    if (!acquire_host_mapped(free_main_kv_host_, kv_bytes, hb, err)) return false;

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
    if (!evict_victim_vram_kv_page(max_pages_, freed_vram, err)) {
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

bool Mistral5KvPager::allocate_one_page(uint32_t page_idx, bool outside_hot_window, std::string& err) {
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
            }
            if (d_kv_pages_) (void)update_device_table_entry(d_kv_pages_, page_idx, nullptr, ignore_err);
            pe.kv_res = KvPageResidence::Unallocated;
            pe.kv_dev = nullptr;
            pe.kv_host = nullptr;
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

    // 2. Main FP8 KV: keep sink page 0 + newest (W_hot - 1) pages in VRAM; evict oldest middle page to host-mapped RAM.
    //    When `outside_hot_window` is true during a multi-page bulk ensure_pages(N), place directly in HostMapped
    //    to avoid allocating & D2H-copying uninitialized VRAM pages that will immediately be evicted/overwritten.
    if (pe.kv_res == KvPageResidence::Unallocated) {
        uint8_t* vram_ptr = nullptr;
        const bool prefer_host_main = outside_hot_window && cfg_.allow_host_mapped_kv;
        if (!prefer_host_main && active_hot_vram_window_pages_ > 0u) {
            if (vram_kv_pages_ < active_hot_vram_window_pages_) {
                (void)alloc_main_kv_vram_page(vram_ptr);
            } else if (cfg_.allow_host_mapped_kv) {
                // Sliding hot window full: evict oldest non-sink VRAM page to host-mapped RAM and reuse its VRAM slab!
                std::string ev_err;
                if (evict_victim_vram_kv_page(page_idx, vram_ptr, ev_err)) {
                    // vram_ptr now points to the recycled VRAM page; zero extra slots carved!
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
            ++vram_kv_pages_;
        } else if (cfg_.allow_host_mapped_kv) {
            if (cfg_.max_host_kv_pages > 0u && host_kv_pages_ >= cfg_.max_host_kv_pages) {
                err = "Mistral5KvPager: host-mapped KV page cap exceeded";
                return false;
            }
            HostMappedBuf hb{};
            if (!acquire_host_mapped(free_main_kv_host_, main_kv_page_bytes(), hb, err)) return false;
            if (!update_device_table_entry(d_kv_pages_, page_idx, static_cast<uint8_t*>(hb.dev), err)) {
                recycle_host_mapped(free_main_kv_host_, hb);
                return false;
            }
            pe.kv_res = KvPageResidence::HostMapped;
            pe.kv_dev = static_cast<uint8_t*>(hb.dev);
            pe.kv_host = hb.host;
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
    if (needed_tokens == 0u) return true;
    const uint32_t needed_pages = (needed_tokens + kPageTokens - 1u) / kPageTokens;
    return ensure_pages(needed_pages, err);
}

bool Mistral5KvPager::ensure_pages(uint32_t needed_pages, std::string& err) {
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
    const uint32_t hot_tail =
        (active_hot_vram_window_pages_ > 1u) ? (active_hot_vram_window_pages_ - 1u) : 0u;
    const uint32_t hot_start = (needed_pages > hot_tail) ? (needed_pages - hot_tail) : 1u;
    for (uint32_t p = allocated_pages_; p < needed_pages; ++p) {
        const bool outside_hot_window =
            (active_hot_vram_window_pages_ == 0u) || (p > 0u && p < hot_start);
        if (!allocate_one_page(p, outside_hot_window, err)) return false;
        allocated_pages_ = p + 1u;
    }
    return true;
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
    // STEP 2A MERGE HOOK (phase1/gpu-quant adds DsaKvFormat::Fp8_528_Split & DsaKvView::{split_scale_offset_bytes,has_host_pages}):
    //   1. Map KvPageLayout::Fp8Split512_16 -> kernels::DsaKvFormat::Fp8_528_Split (v.split_scale_offset_bytes = kFp8SplitCodesBytes).
    //   2. Set v.has_host_pages = (host_kv_pages_ > 0u).
    v.format = (cfg_.main_layout == KvPageLayout::Bf16Interleaved1024)
                   ? kernels::DsaKvFormat::Bf16_1024
                   : kernels::DsaKvFormat::Fp8_528;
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
    // STEP 2A MERGE HOOK (phase1/gpu-quant): set v.has_host_pages = (host_mtp_kv_pages_ > 0u).
    v.format = cfg_.mtp_fp8_kv ? kernels::DsaKvFormat::Fp8_528 : kernels::DsaKvFormat::Bf16_1024;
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
    s.vram_idx_pages = vram_idx_pages_;
    s.vram_mtp_kv_pages = vram_mtp_kv_pages_;
    s.host_mtp_kv_pages = host_mtp_kv_pages_;
    s.vram_mtp_idx_pages = vram_mtp_idx_pages_;
    s.carved_expert_slots = carved_expert_slots_;
    s.vram_kv_bytes = static_cast<uint64_t>(vram_kv_pages_) * main_kv_page_bytes() +
                      static_cast<uint64_t>(vram_mtp_kv_pages_) * mtp_kv_page_bytes();
    s.host_kv_bytes = static_cast<uint64_t>(host_kv_pages_) * main_kv_page_bytes() +
                      static_cast<uint64_t>(host_mtp_kv_pages_) * mtp_kv_page_bytes();
    s.vram_idx_bytes = static_cast<uint64_t>(vram_idx_pages_) * main_idx_page_bytes() +
                       static_cast<uint64_t>(vram_mtp_idx_pages_) * mtp_idx_page_bytes();
    s.host_evictions = host_evictions_;
    s.any_host_kv_page = any_host_kv_page();
    return s;
}

}  // namespace extensa::models::mistral5
