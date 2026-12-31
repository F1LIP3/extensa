// CPU-only unit tests for Mistral 5 NVMe Cold-KV Spill in Mistral5KvPager
// (include/extensa/models/mistral5/kv_pager.hpp + src/models/mistral5/engine_kv_pager.cpp).
// Zero CUDA/GPU usage; verifies 4 KiB-aligned O_DIRECT spill, split 512B+16B & interleaved layouts,
// active-write-page exclusion, Indexer K VRAM residency, 0 extra VRAM expert slots lost,
// 3-phase single-layer LRU staging, export/import cache invalidation, and 100% reset/release reclaim.

#include "../support/temp_dir.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/detail/cache_paths.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/mistral5/kv_pager.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::models::mistral5;

struct ScopedEnvVar {
    std::string key;
    bool had_old{false};
    std::string old_val;

    ScopedEnvVar(std::string k, const char* new_val) : key(std::move(k)) {
        if (const char* prev = std::getenv(key.c_str())) {
            had_old = true;
            old_val = prev;
        }
        if (new_val != nullptr) {
            compat::set_env(key.c_str(), new_val);
        } else {
            compat::unset_env(key.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_old) {
            compat::set_env(key.c_str(), old_val.c_str());
        } else {
            compat::unset_env(key.c_str());
        }
    }

    ScopedEnvVar(const ScopedEnvVar&) = delete;
    ScopedEnvVar& operator=(const ScopedEnvVar&) = delete;
};

struct MockPagerMemory {
    std::vector<uint8_t> vram_arena;
    uint64_t slot_bytes{3342336ull};
    uint32_t total_slots{64u};
    uint32_t carved_slots{0u};
    uint64_t host_allocs{0u};
    uint64_t host_frees{0u};
    uint64_t async_h2d_calls{0u};
    uint64_t async_d2h_calls{0u};
    uint64_t stream_sync_calls{0u};
    uint64_t oom_after_host_allocs{0u};  // 0 = disabled

    void init(uint32_t slots, uint64_t sbytes) {
        total_slots = slots;
        slot_bytes = sbytes;
        carved_slots = 0u;
        host_allocs = 0u;
        host_frees = 0u;
        async_h2d_calls = 0u;
        async_d2h_calls = 0u;
        stream_sync_calls = 0u;
        oom_after_host_allocs = 0u;
        vram_arena.assign(static_cast<size_t>(slots) * static_cast<size_t>(sbytes), 0u);
    }

    KvPagerMemoryOps ops() {
        KvPagerMemoryOps m{};
        m.ctx = this;
        m.alloc_dev = [](void*, void*& out_ptr, uint64_t bytes, std::string&) -> bool {
            out_ptr = std::calloc(1u, static_cast<size_t>(std::max<uint64_t>(bytes, 1ull)));
            return out_ptr != nullptr;
        };
        m.free_dev = [](void*, void* ptr) { std::free(ptr); };
        m.alloc_host_mapped = [](void* ctx, void*& out_host, void*& out_dev, uint64_t bytes,
                                 std::string& err, bool* out_oom) -> bool {
            auto* self = static_cast<MockPagerMemory*>(ctx);
            if (out_oom) *out_oom = false;
            if (self->oom_after_host_allocs > 0u && self->host_allocs >= self->oom_after_host_allocs) {
                if (out_oom) *out_oom = true;
                err = "injected mock host OOM";
                return false;
            }
            // 4 KiB-aligned like cudaHostAllocMapped so O_DIRECT works zero-copy.
            const size_t sz = static_cast<size_t>((std::max<uint64_t>(bytes, 1ull) + (kNvmeKvPageAlign - 1ull)) &
                                                  ~(kNvmeKvPageAlign - 1ull));
            void* p = compat::aligned_alloc_bytes(kNvmeKvPageAlign, sz);
            if (!p) {
                if (out_oom) *out_oom = true;
                err = "aligned_alloc_bytes failed";
                return false;
            }
            std::memset(p, 0, sz);
            out_host = p;
            out_dev = p;
            ++self->host_allocs;
            return true;
        };
        m.free_host_mapped = [](void* ctx, void* host_ptr) {
            if (!host_ptr) return;
            auto* self = static_cast<MockPagerMemory*>(ctx);
            ++self->host_frees;
            compat::aligned_free_bytes(host_ptr);
        };
        m.carve_expert_slots = [](void* ctx, uint32_t num_slots) -> uint8_t* {
            auto* self = static_cast<MockPagerMemory*>(ctx);
            if (self->carved_slots + num_slots > self->total_slots) return nullptr;
            const uint32_t base_slot = self->total_slots - self->carved_slots - num_slots;
            self->carved_slots += num_slots;
            return self->vram_arena.data() + static_cast<size_t>(base_slot) * static_cast<size_t>(self->slot_bytes);
        };
        m.reclaim_all_expert_slots = [](void* ctx) {
            auto* self = static_cast<MockPagerMemory*>(ctx);
            self->carved_slots = 0u;
        };
        m.copy_h2d = [](void*, void* dst, const void* src, uint64_t bytes, std::string&) -> bool {
            if (bytes > 0u) std::memcpy(dst, src, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_d2h = [](void*, void* dst, const void* src, uint64_t bytes, std::string&) -> bool {
            if (bytes > 0u) std::memcpy(dst, src, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_d2d = [](void*, void* dst, const void* src, uint64_t bytes, std::string&) -> bool {
            if (bytes > 0u) std::memcpy(dst, src, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_h2d_async = [](void* ctx, void* dst, const void* src, uint64_t bytes, void*, std::string&) -> bool {
            auto* self = static_cast<MockPagerMemory*>(ctx);
            ++self->async_h2d_calls;
            if (bytes > 0u) std::memcpy(dst, src, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_d2h_async = [](void* ctx, void* dst, const void* src, uint64_t bytes, void*, std::string&) -> bool {
            auto* self = static_cast<MockPagerMemory*>(ctx);
            ++self->async_d2h_calls;
            if (bytes > 0u) std::memcpy(dst, src, static_cast<size_t>(bytes));
            return true;
        };
        m.stream_sync = [](void* ctx, void*, std::string&) -> bool {
            auto* self = static_cast<MockPagerMemory*>(ctx);
            ++self->stream_sync_calls;
            return true;
        };
        return m;
    }
};

void fill_page_pattern(uint8_t* dst, uint64_t page_bytes, uint32_t page_idx, uint32_t salt) {
    for (uint64_t i = 0; i < page_bytes; ++i) {
        const uint64_t h = (static_cast<uint64_t>(page_idx + 1u) * 0x9E3779B97F4A7C15ull) ^
                           (static_cast<uint64_t>(salt) * 0xBF58476D1CE4E5B9ull) ^
                           (i * 0x94D049BB133111EBull);
        dst[i] = static_cast<uint8_t>((h ^ (h >> 11) ^ (h >> 23)) & 0xFFu);
    }
}

void test_env_ram_cap_resolution() {
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kM5PageBytes = 8ull * 1024ull * 528ull;

    // Explicit configured_cap wins over env.
    {
        ScopedEnvVar env("EXTENSA_M5_KV_RAM_CAP_PAGES", "3");
        EXTENSA_ASSERT(resolve_mistral5_kv_ram_cap_pages(512u, kM5PageBytes, 12u, 32ull * kGiB) == 12u);
        EXTENSA_ASSERT(resolve_mistral5_kv_ram_cap_pages(8u, kM5PageBytes, 12u, 32ull * kGiB) == 8u);
        // Auto sentinel UINT32_MAX reads EXTENSA_M5_KV_RAM_CAP_PAGES.
        EXTENSA_ASSERT(resolve_mistral5_kv_ram_cap_pages(512u, kM5PageBytes, UINT32_MAX, 32ull * kGiB) == 3u);
    }
    // EXTENSA_M5_KV_RAM_CAP_PAGES=0 forces direct VRAM->NVMe spill.
    {
        ScopedEnvVar env("EXTENSA_M5_KV_RAM_CAP_PAGES", "0");
        EXTENSA_ASSERT(resolve_mistral5_kv_ram_cap_pages(512u, kM5PageBytes, UINT32_MAX, 32ull * kGiB) == 0u);
    }
    // Large env value clamps to max_pages.
    {
        ScopedEnvVar env("EXTENSA_M5_KV_RAM_CAP_PAGES", "999999");
        EXTENSA_ASSERT(resolve_mistral5_kv_ram_cap_pages(128u, kM5PageBytes, UINT32_MAX, 32ull * kGiB) == 128u);
    }
    // Invalid env string falls back cleanly to auto-sizing.
    {
        ScopedEnvVar env("EXTENSA_M5_KV_RAM_CAP_PAGES", "not-a-number");
        const uint32_t auto_cap = resolve_mistral5_kv_ram_cap_pages(512u, kM5PageBytes, UINT32_MAX, 5ull * kGiB);
        EXTENSA_ASSERT(auto_cap >= 240u && auto_cap <= 260u);
    }
}

void run_layout_spill_and_stage_test(KvPageLayout layout,
                                     uint32_t ram_cap_pages,
                                     const std::string& spill_dir,
                                     uint32_t ref_carved_slots) {
    constexpr uint32_t kNumPages = 10u;
    constexpr uint32_t kHotWindow = 2u;

    std::string cap_str = std::to_string(ram_cap_pages);
    ScopedEnvVar env_cap("EXTENSA_M5_KV_RAM_CAP_PAGES", cap_str.c_str());
    ScopedEnvVar env_en("EXTENSA_KV_NVME_SPILL", "1");

    MockPagerMemory mem;
    mem.init(64u, 3342336ull);

    Mistral5KvPagerConfig cfg{};
    cfg.max_ctx_tokens = kNumPages * Mistral5KvPager::kPageTokens;
    cfg.num_dsa_layers = 8u;
    cfg.main_layout = layout;
    cfg.hot_vram_window_pages = kHotWindow;
    cfg.nvme_spill_dir = spill_dir;
    cfg.nvme_min_free_disk_bytes = 0u;

    Mistral5KvPager pager;
    std::string err;
    EXTENSA_ASSERT(pager.init(cfg, mem.ops(), err));
    EXTENSA_ASSERT(pager.kv_ram_cap_pages() == ram_cap_pages);

    const uint64_t kv_bytes = pager.main_kv_page_bytes();
    const uint64_t layer_stride = kv_bytes / 8u;
    const uint64_t idx_bytes = pager.main_idx_page_bytes();

    // Expected ground truth bytes per page.
    std::vector<std::vector<uint8_t>> expected_kv(kNumPages);
    std::vector<std::vector<uint8_t>> expected_idx(kNumPages);

    // Incrementally grow 1 page at a time (writing page p while it is active in VRAM/Host, then advancing written_pages).
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        EXTENSA_ASSERT(pager.ensure_pages_for_tokens((p + 1u) * Mistral5KvPager::kPageTokens,
                                                     p * Mistral5KvPager::kPageTokens, err));
        // Active write page p MUST be writable (never NvmeSpilled!).
        EXTENSA_ASSERT(pager.main_kv_residence(p) == KvPageResidence::Vram ||
                       pager.main_kv_residence(p) == KvPageResidence::HostMapped);
        EXTENSA_ASSERT(pager.main_idx_residence(p) == KvPageResidence::Vram);

        uint8_t* kv_ptr = pager.device_kv_page_table()[p];
        uint8_t* idx_ptr = pager.device_idx_page_table()[p];
        EXTENSA_ASSERT(kv_ptr != nullptr && idx_ptr != nullptr);

        expected_kv[p].resize(static_cast<size_t>(kv_bytes));
        expected_idx[p].resize(static_cast<size_t>(idx_bytes));
        fill_page_pattern(expected_kv[p].data(), kv_bytes, p, 1u);
        fill_page_pattern(expected_idx[p].data(), idx_bytes, p, 2u);
        std::memcpy(kv_ptr, expected_kv[p].data(), static_cast<size_t>(kv_bytes));
        std::memcpy(idx_ptr, expected_idx[p].data(), static_cast<size_t>(idx_bytes));
    }

    const auto st = pager.stats();
    // Sink page 0 + newest page 9 stay in VRAM; Indexer K 100% VRAM-resident!
    EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
    EXTENSA_ASSERT(pager.main_kv_residence(kNumPages - 1u) == KvPageResidence::Vram);
    EXTENSA_ASSERT(st.vram_kv_pages == kHotWindow);
    EXTENSA_ASSERT(st.vram_idx_pages == kNumPages);
    EXTENSA_ASSERT(st.host_kv_pages == ram_cap_pages);
    EXTENSA_ASSERT(st.nvme_kv_pages == kNumPages - kHotWindow - ram_cap_pages);
    EXTENSA_ASSERT(pager.has_nvme_spilled_pages());
    EXTENSA_ASSERT(pager.any_host_kv_page());
    EXTENSA_ASSERT(pager.main_kv_view(0u).has_host_pages);
    // ZERO extra VRAM expert slots lost vs host-RAM reference!
    if (ref_carved_slots > 0u) {
        EXTENSA_ASSERT(st.carved_expert_slots == ref_carved_slots);
    }

    // Verify sparse staging across all 8 DSA layers with sentinels (-1) and out-of-range tokens.
    std::vector<int32_t> sel_tokens;
    sel_tokens.push_back(-1);
    sel_tokens.push_back(999999);
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        sel_tokens.push_back(static_cast<int32_t>(p * Mistral5KvPager::kPageTokens + 17u));
        sel_tokens.push_back(static_cast<int32_t>(p * Mistral5KvPager::kPageTokens + 1023u));
    }
    int dummy_stream = 0;
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        for (uint32_t l = 0u; l < 8u; ++l) {
            EXTENSA_ASSERT(pager.stage_nvme_pages(l, sel_tokens.data(),
                                                  static_cast<uint32_t>(sel_tokens.size()),
                                                  kNumPages * Mistral5KvPager::kPageTokens - 1u,
                                                  &dummy_stream, err));
            const auto view = pager.main_kv_view(l);
            for (uint32_t p = 0u; p < kNumPages; ++p) {
                uint8_t* base = view.pages[p];
                EXTENSA_ASSERT(base != nullptr);
                const uint8_t* slice = base + static_cast<size_t>(l) * layer_stride;
                EXTENSA_ASSERT(std::memcmp(slice, expected_kv[p].data() + static_cast<size_t>(l) * layer_stride,
                                           static_cast<size_t>(layer_stride)) == 0);
                // Specifically verify Split 512B codes + 16B scales sub-page offsets!
                if (layout == KvPageLayout::Fp8Split512_16) {
                    EXTENSA_ASSERT(view.format == kernels::DsaKvFormat::Fp8_528_Split);
                    EXTENSA_ASSERT(view.split_scale_offset_bytes == Mistral5KvPager::kFp8SplitCodesBytes);
                    const uint8_t* exp_slice = expected_kv[p].data() + static_cast<size_t>(l) * layer_stride;
                    EXTENSA_ASSERT(std::memcmp(slice + 17u * 512u, exp_slice + 17u * 512u, 512u) == 0);
                    EXTENSA_ASSERT(std::memcmp(slice + view.split_scale_offset_bytes + 17u * 16u,
                                               exp_slice + view.split_scale_offset_bytes + 17u * 16u, 16u) == 0);
                }
            }
        }
    }
    // Second pass across all 8 layers should achieve 100% staging LRU hits!
    const auto st_after_stage = pager.stats();
    EXTENSA_ASSERT(st_after_stage.nvme_stage_hits >= static_cast<uint64_t>(st.nvme_kv_pages) * 8u);
    EXTENSA_ASSERT(mem.stream_sync_calls >= 32u);
    EXTENSA_ASSERT(mem.async_h2d_calls >= 16u);
    EXTENSA_ASSERT(mem.async_d2h_calls >= 16u);

    // Dense mode staging (d_selected_tokens == nullptr) also works bit-exact.
    EXTENSA_ASSERT(pager.stage_nvme_pages(3u, nullptr, 0u,
                                          kNumPages * Mistral5KvPager::kPageTokens - 1u,
                                          &dummy_stream, err));
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        const uint8_t* slice = pager.main_kv_view(3u).pages[p] + 3u * layer_stride;
        EXTENSA_ASSERT(std::memcmp(slice, expected_kv[p].data() + 3u * layer_stride,
                                   static_cast<size_t>(layer_stride)) == 0);
    }

    // Export & Import packed page on an NvmeSpilled page MUST invalidate cached staging slots!
    uint32_t spilled_pid = kNumPages;
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        if (pager.main_kv_residence(p) == KvPageResidence::NvmeSpilled) {
            spilled_pid = p;
            break;
        }
    }
    EXTENSA_ASSERT(spilled_pid < kNumPages);
    const uint64_t packed_sz = pager.packed_page_bytes(/*include_mtp=*/false);
    std::vector<uint8_t> exported(static_cast<size_t>(packed_sz), 0u);
    EXTENSA_ASSERT(pager.export_packed_page(spilled_pid, exported.data(), packed_sz, err, /*include_mtp=*/false));
    EXTENSA_ASSERT(std::memcmp(exported.data(), expected_kv[spilled_pid].data(), static_cast<size_t>(kv_bytes)) == 0);
    EXTENSA_ASSERT(std::memcmp(exported.data() + kv_bytes, expected_idx[spilled_pid].data(),
                               static_cast<size_t>(idx_bytes)) == 0);

    // Overwrite spilled_pid with fresh bytes while layer 3 is currently cached in staging pool.
    std::vector<uint8_t> fresh_packed(static_cast<size_t>(packed_sz), 0u);
    fill_page_pattern(fresh_packed.data(), kv_bytes, spilled_pid, 777u);
    fill_page_pattern(fresh_packed.data() + kv_bytes, idx_bytes, spilled_pid, 888u);
    EXTENSA_ASSERT(pager.import_packed_page(spilled_pid, fresh_packed.data(), packed_sz, err, /*include_mtp=*/false));
    // Staging cache for spilled_pid MUST have been invalidated: re-staging layer 3 reads NEW bytes!
    EXTENSA_ASSERT(pager.stage_nvme_pages(3u, nullptr, 0u,
                                          kNumPages * Mistral5KvPager::kPageTokens - 1u,
                                          &dummy_stream, err));
    const uint8_t* re_slice = pager.main_kv_view(3u).pages[spilled_pid] + 3u * layer_stride;
    EXTENSA_ASSERT(std::memcmp(re_slice, fresh_packed.data() + 3u * layer_stride,
                               static_cast<size_t>(layer_stride)) == 0);

    // CUDA graph step guard refuses stage_nvme_pages() and shed_one_host_kv_page_to_nvme().
    pager.begin_graph_step();
    err.clear();
    EXTENSA_ASSERT(!pager.stage_nvme_pages(0u, nullptr, 0u, 1024u, &dummy_stream, err));
    EXTENSA_ASSERT(!err.empty());
    bool shed = false;
    err.clear();
    EXTENSA_ASSERT(!pager.shed_one_host_kv_page_to_nvme(kNumPages, shed, err));
    EXTENSA_ASSERT(!err.empty());
    pager.end_graph_step();

    // Explicit host -> NVMe shed when host_kv_pages > 0.
    if (ram_cap_pages > 0u) {
        shed = false;
        EXTENSA_ASSERT(pager.shed_one_host_kv_page_to_nvme(kNumPages, shed, err));
        EXTENSA_ASSERT(shed);
        EXTENSA_ASSERT(pager.stats().host_kv_pages == ram_cap_pages - 1u);
        EXTENSA_ASSERT(pager.stats().nvme_kv_pages == kNumPages - kHotWindow - ram_cap_pages + 1u);
    }

    // Reset reclaims 100% of carved VRAM slots, staging buffers, and NVMe spill state!
    EXTENSA_ASSERT(pager.reset(err));
    EXTENSA_ASSERT(mem.carved_slots == 0u);
    EXTENSA_ASSERT(pager.allocated_pages() == 0u);
    EXTENSA_ASSERT(pager.nvme_spilled_pages() == 0u);
    EXTENSA_ASSERT(pager.nvme_stage_slot_count() == 0u);
    EXTENSA_ASSERT(!pager.any_host_kv_page());

    pager.release();
    EXTENSA_ASSERT(mem.host_allocs == mem.host_frees);
    EXTENSA_ASSERT(mem.carved_slots == 0u);
}

void test_active_write_exclusion_and_bulk_restore() {
    extensa::tests::TempDir tmp("extensa-m5-nvme-excl");
    ScopedEnvVar env_cap("EXTENSA_M5_KV_RAM_CAP_PAGES", "1");
    ScopedEnvVar env_en("EXTENSA_KV_NVME_SPILL", "1");

    MockPagerMemory mem;
    mem.init(64u, 3342336ull);
    Mistral5KvPagerConfig cfg{};
    cfg.max_ctx_tokens = 12u * Mistral5KvPager::kPageTokens;
    cfg.num_dsa_layers = 8u;
    cfg.main_layout = KvPageLayout::Fp8Split512_16;
    cfg.hot_vram_window_pages = 2u;
    cfg.nvme_spill_dir = tmp.path().string();
    cfg.nvme_min_free_disk_bytes = 0u;

    Mistral5KvPager pager;
    std::string err;
    EXTENSA_ASSERT(pager.init(cfg, mem.ops(), err));

    // 1. Legacy 2-arg ensure_pages (written_pages=0, allow_spill_unwritten=false) MUST NEVER spill!
    EXTENSA_ASSERT(pager.ensure_pages(8u, err));
    EXTENSA_ASSERT(pager.nvme_spilled_pages() == 0u);
    EXTENSA_ASSERT(pager.stats().host_kv_pages == 6u);
    for (uint32_t p = 0u; p < 8u; ++p) {
        EXTENSA_ASSERT(pager.device_kv_page_table()[p] != nullptr);
    }
    EXTENSA_ASSERT(pager.reset(err));

    // 2. Bulk restore (allow_spill_unwritten=true) allocates cold pages past RAM cap straight into NVMe slots
    //    with zero garbage I/O, then import_packed_page + stage_nvme_pages verifies bit-exact data!
    EXTENSA_ASSERT(pager.ensure_pages(8u, /*written_pages=*/0u, err, /*allow_spill_unwritten=*/true));
    EXTENSA_ASSERT(pager.stats().vram_kv_pages == 2u);
    EXTENSA_ASSERT(pager.stats().host_kv_pages == 1u);
    EXTENSA_ASSERT(pager.stats().nvme_kv_pages == 5u);

    const uint64_t packed_sz = pager.packed_page_bytes(false);
    const uint64_t kv_bytes = pager.main_kv_page_bytes();
    const uint64_t layer_stride = kv_bytes / 8u;
    std::vector<std::vector<uint8_t>> imported(8u);
    for (uint32_t p = 0u; p < 8u; ++p) {
        imported[p].resize(static_cast<size_t>(packed_sz));
        fill_page_pattern(imported[p].data(), packed_sz, p, 321u);
        EXTENSA_ASSERT(pager.import_packed_page(p, imported[p].data(), packed_sz, err, false));
    }
    int stream = 0;
    for (uint32_t l = 0u; l < 8u; ++l) {
        EXTENSA_ASSERT(pager.stage_nvme_pages(l, nullptr, 0u, 8u * 1024u - 1u, &stream, err));
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint8_t* slice = pager.main_kv_view(l).pages[p] + static_cast<size_t>(l) * layer_stride;
            EXTENSA_ASSERT(std::memcmp(slice, imported[p].data() + static_cast<size_t>(l) * layer_stride,
                                       static_cast<size_t>(layer_stride)) == 0);
        }
    }

    // 3. EXTENSA_KV_NVME_SPILL=0 completely disables NVMe spill even when RAM cap is 0.
    {
        ScopedEnvVar env_off("EXTENSA_KV_NVME_SPILL", "0");
        ScopedEnvVar env_zero("EXTENSA_M5_KV_RAM_CAP_PAGES", "0");
        Mistral5KvPager p_off;
        EXTENSA_ASSERT(p_off.init(cfg, mem.ops(), err));
        EXTENSA_ASSERT(!p_off.nvme_spill_enabled());
        EXTENSA_ASSERT(p_off.ensure_pages(6u, 5u, err));
        EXTENSA_ASSERT(p_off.nvme_spilled_pages() == 0u);
        p_off.release();
    }

    pager.release();
    EXTENSA_ASSERT(mem.host_allocs == mem.host_frees);
}

}  // namespace

void test_mistral5_nvme_kv_spill_cpu() {
    test_env_ram_cap_resolution();

    // Compute host-RAM reference carved VRAM expert slots (to verify 0 extra VRAM slots lost under spill).
    uint32_t ref_carved_fp8 = 0u;
    uint32_t ref_carved_bf16 = 0u;
    {
        ScopedEnvVar env_off("EXTENSA_KV_NVME_SPILL", "0");
        for (auto layout : {KvPageLayout::Fp8Split512_16, KvPageLayout::Bf16Interleaved1024}) {
            MockPagerMemory mem;
            mem.init(64u, 3342336ull);
            Mistral5KvPagerConfig cfg{};
            cfg.max_ctx_tokens = 10u * Mistral5KvPager::kPageTokens;
            cfg.num_dsa_layers = 8u;
            cfg.main_layout = layout;
            cfg.hot_vram_window_pages = 2u;
            Mistral5KvPager p;
            std::string err;
            EXTENSA_ASSERT(p.init(cfg, mem.ops(), err));
            EXTENSA_ASSERT(p.ensure_pages(10u, err));
            if (layout == KvPageLayout::Fp8Split512_16) ref_carved_fp8 = p.stats().carved_expert_slots;
            else ref_carved_bf16 = p.stats().carved_expert_slots;
            p.release();
        }
    }

    // Exercise both tmpfs TempDir and real filesystem cache dir (true O_DIRECT when supported).
    extensa::tests::TempDir tmp("extensa-m5-nvme-cpu");
    run_layout_spill_and_stage_test(KvPageLayout::Fp8Split512_16, 2u, tmp.path().string(), ref_carved_fp8);
    run_layout_spill_and_stage_test(KvPageLayout::Fp8Split512_16, 0u, tmp.path().string(), ref_carved_fp8);
    run_layout_spill_and_stage_test(KvPageLayout::Fp8Interleaved528, 2u, tmp.path().string(), ref_carved_fp8);
    run_layout_spill_and_stage_test(KvPageLayout::Bf16Interleaved1024, 2u, tmp.path().string(), ref_carved_bf16);

    const auto root = extensa::extensa_cache_root();
    if (!root.empty()) {
        const auto disk_dir =
            root / "extensa" / ("test-m5-nvme-" + std::to_string(compat::current_pid()));
        std::error_code ec;
        std::filesystem::create_directories(disk_dir, ec);
        if (!ec) {
            run_layout_spill_and_stage_test(KvPageLayout::Fp8Split512_16, 2u, disk_dir.string(), ref_carved_fp8);
            std::filesystem::remove_all(disk_dir, ec);
        }
    }

    test_active_write_exclusion_and_bulk_restore();
    std::printf("[PASS] test_mistral5_nvme_kv_spill_cpu\n");
}
