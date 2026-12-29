#include "extensa/core/win_compat.hpp"
#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "extensa/core/detail/cache_paths.hpp"
#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <sys/stat.h>
#endif

using extensa::tests::ScopedEnv;
using extensa::tests::TempDir;


void test_elastic_nvme_kv_spill() {
    using namespace extensa;
    std::string err;
// 2. Native 1M elastic KV page table, 0 VRAM slot delta (128K vs 512K vs 1M), NVMe cold-KV spill parity & full reclamation
{
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;
    using KV = kernels::QsaKvView;

    // 2a. Policy unit checks for should_spill_kv_page_to_nvme (2.5 GiB headroom matching PinnedArena)
    constexpr uint64_t kQ4Page = KV::kQ4PageBytes;
    EXTENSA_ASSERT(!should_spill_kv_page_to_nvme(433u, UINT32_MAX, 3500ull << 20, kQ4Page, true));  // 512K INT4 on 30GB: NO spill
    EXTENSA_ASSERT(should_spill_kv_page_to_nvme(700u, UINT32_MAX, 2048ull << 20, kQ4Page, true));   // < 2.5GiB avail: SPILL
    EXTENSA_ASSERT(!should_spill_kv_page_to_nvme(700u, UINT32_MAX, 2048ull << 20, kQ4Page, false)); // disabled toggle: NO spill
    EXTENSA_ASSERT(!should_spill_kv_page_to_nvme(3u, 4u, 20ull << 30, kQ4Page, true));
    EXTENSA_ASSERT(should_spill_kv_page_to_nvme(4u, 4u, 20ull << 30, kQ4Page, true));
    EXTENSA_ASSERT(should_spill_kv_page_to_nvme(0u, 0u, 20ull << 30, kQ4Page, true));

    // 2b. Zero static VRAM slot delta: 128K vs 512K vs 1M (exact same runtime_vram_bytes & active_expert_slots!)
    Qwen4Weights synth_w;
    constexpr uint32_t kTestSlots = 96u;
    EXTENSA_ASSERT_MSG(synth_w.expert_cache_vram.init(static_cast<uint64_t>(kTestSlots) * S::kExpertSlotBytes, err),
                       err.c_str());
    synth_w.expert_cache_slots = kTestSlots;
    synth_w.q4_kv = true;

    uint64_t vram_128k = 0, vram_512k = 0, vram_1m = 0;
    uint32_t slots_128k = 0, slots_512k = 0, slots_1m = 0;
    uint64_t cap_128k = 0, cap_1m = 0;
    {
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&synth_w, 131072u, err, nullptr, 64, 1, /*q4_kv=*/true), err.c_str());
        vram_128k = eng.runtime_vram_bytes();
        slots_128k = eng.active_expert_slots();
        cap_128k = eng.idx_scores_cap_blocks();
        EXTENSA_ASSERT(eng.max_kv_pages() == 128u);
    }
    {
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&synth_w, 524288u, err, nullptr, 64, 1, /*q4_kv=*/true), err.c_str());
        vram_512k = eng.runtime_vram_bytes();
        slots_512k = eng.active_expert_slots();
        EXTENSA_ASSERT(eng.max_kv_pages() == 512u);
    }
    {
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&synth_w, 1048576u, err, nullptr, 64, 1, /*q4_kv=*/true), err.c_str());
        vram_1m = eng.runtime_vram_bytes();
        slots_1m = eng.active_expert_slots();
        cap_1m = eng.idx_scores_cap_blocks();
        EXTENSA_ASSERT(eng.max_kv_pages() == 1024u);
        // > 1M must fail cleanly
        Qwen4Engine eng_over;
        std::string over_err;
        EXTENSA_ASSERT(!eng_over.init(&synth_w, 1048577u, over_err, nullptr, 64, 1, /*q4_kv=*/true));
    }
    EXTENSA_ASSERT(vram_128k == vram_512k && vram_128k == vram_1m);
    EXTENSA_ASSERT(slots_128k == slots_512k && slots_128k == slots_1m && slots_1m == kTestSlots);
    EXTENSA_ASSERT(cap_128k == cap_1m);

    // 2c. NVMe cold-KV spill + demand single-layer LRU page-in bit-exactness + lazy d_idx_scores_ growth + 100% reset reclamation
    const TempDir temp("extensa-p13a-nvme-spill");
    const auto& spill_dir = temp.path();
    const ScopedEnv spill_path("EXTENSA_KV_SPILL_DIR", spill_dir.string().c_str());
    const ScopedEnv vram_pages("EXTENSA_VRAM_KV_PAGES", "4");
    const ScopedEnv host_cap("EXTENSA_KV_HOST_CAP_PAGES", "2");
    const ScopedEnv nvme_spill("EXTENSA_KV_NVME_SPILL", "1");

    {
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&synth_w, 1048576u, err, nullptr, 64, 1, /*q4_kv=*/true), err.c_str());
        const uint64_t page_bytes = eng.kv_page_bytes();
        const uint64_t layer_stride = eng.kv_layer_stride();
        EXTENSA_ASSERT(page_bytes == KV::kQ4PageBytes && layer_stride == KV::kQ4LayerStride);

        // Grow pages 0..9 one by one; write deterministic pattern into each newly allocated VRAM page before it spills!
        constexpr uint32_t kPagesToWrite = 10u;
        std::vector<uint8_t> page_pat(static_cast<size_t>(page_bytes));
        auto fill_pattern = [&](uint32_t pid, uint32_t ql, std::vector<uint8_t>& out, size_t len) {
            out.resize(len);
            for (size_t i = 0; i < len; ++i) {
                out[i] = static_cast<uint8_t>(((pid * 73u + ql * 29u) ^ (i * 131u + (i >> 8))) & 0xFFu);
            }
        };
        for (uint32_t p = 0; p < kPagesToWrite; ++p) {
            EXTENSA_ASSERT_MSG(eng.ensure_kv_pages((p + 1u) * KV::kPageTokens, err, /*allow_spill_unwritten=*/true), err.c_str());
            uint8_t* dev_p = nullptr;
            const auto kv = eng.kv_view(0u);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&dev_p, kv.pages + p, sizeof(uint8_t*), err), err.c_str());
            EXTENSA_ASSERT(dev_p != nullptr);
            std::vector<uint8_t> layer_buf;
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                fill_pattern(p, ql, layer_buf, static_cast<size_t>(layer_stride));
                std::memcpy(page_pat.data() + static_cast<size_t>(ql) * layer_stride,
                            layer_buf.data(), static_cast<size_t>(layer_stride));
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(dev_p, page_pat.data(), page_bytes, err), err.c_str());
        }
        EXTENSA_ASSERT(eng.allocated_kv_pages() == kPagesToWrite);
        EXTENSA_ASSERT(eng.vram_kv_pages() == 4u);
        EXTENSA_ASSERT(eng.host_kv_pages() == 2u);
        EXTENSA_ASSERT(eng.nvme_spilled_pages() == 4u);  // pages 2,3,4,5 spilled to NVMe!
        EXTENSA_ASSERT(eng.has_nvme_spilled_kv());
        EXTENSA_ASSERT(eng.idx_scores_cap_blocks() == cap_1m);  // still <= 128K -> static cap!

        // Demand stage all NVMe-spilled pages across all 10 QSA layers via GPU d_cells (including sentinel -1 & out-of-range!)
        VramArena cell_arena;
        EXTENSA_ASSERT_MSG(cell_arena.init(4096u, err), err.c_str());
        auto* d_cells = static_cast<int32_t*>(cell_arena.alloc(64u * sizeof(int32_t), 256));
        const int32_t h_cells[10] = {
            -1,
            2 * 1024 + 12,
            3 * 1024 + 512,
            4 * 1024 + 4,
            5 * 1024 + 1020,
            999999,  // out-of-range > max_token_pos must be ignored safely
            0 * 1024 + 8,
            9 * 1024 + 4,
            -7,
            3 * 1024 + 20,
        };
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_cells, h_cells, sizeof(h_cells), err), err.c_str());

        std::vector<uint8_t> got_layer(static_cast<size_t>(layer_stride));
        std::vector<uint8_t> ref_layer;
        for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
            const bool compact = (ql & 1u) != 0u;
            EXTENSA_ASSERT_MSG(
                eng.stage_nvme_kv_pages(ql, d_cells, 10u, compact, kPagesToWrite * KV::kPageTokens - 1u, err),
                err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            const auto kv = eng.kv_view(ql);
            for (uint32_t pid = 2u; pid <= 5u; ++pid) {
                uint8_t* page_ptr = nullptr;
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(&page_ptr, kv.pages + pid, sizeof(uint8_t*), err), err.c_str());
                EXTENSA_ASSERT(page_ptr != nullptr);
                const uint8_t* layer_dev_ptr = page_ptr + static_cast<size_t>(ql) * layer_stride;
                EXTENSA_ASSERT_MSG(cuda_copy_d2h(got_layer.data(), layer_dev_ptr, layer_stride, err), err.c_str());
                fill_pattern(pid, ql, ref_layer, static_cast<size_t>(layer_stride));
                EXTENSA_ASSERT(got_layer == ref_layer);
            }
        }
        EXTENSA_ASSERT(eng.nvme_stage_slot_count() >= Qwen4Engine::kNvmeStageChunkSlots);
        EXTENSA_ASSERT(eng.stats().nvme_kv_page_spills == 4u);
        EXTENSA_ASSERT(eng.stats().nvme_kv_page_reads == 4u * S::kNumQsaLayers);

        // Cross 128K (129 pages) -> d_idx_scores_ grows dynamically to full 1M capacity!
        EXTENSA_ASSERT_MSG(eng.ensure_kv_pages(132096u, err, /*allow_spill_unwritten=*/true), err.c_str());
        EXTENSA_ASSERT(eng.allocated_kv_pages() == 129u);
        EXTENSA_ASSERT(eng.idx_scores_cap_blocks() > cap_1m);
        EXTENSA_ASSERT(eng.host_kv_pages() == 2u);
        EXTENSA_ASSERT(eng.nvme_spilled_pages() == 123u);  // 4 VRAM + 2 host + 123 NVMe = 129!

        // Strict post-long-job reclamation on reset(): 0 leaked pinned RAM, 0 leaked NVMe/staging, 0 leaked VRAM slots!
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT(eng.allocated_kv_pages() == 0u);
        EXTENSA_ASSERT(eng.vram_kv_pages() == 0u);
        EXTENSA_ASSERT(eng.host_kv_pages() == 0u);
        EXTENSA_ASSERT(eng.free_host_kv_pool_pages() == 0u);
        EXTENSA_ASSERT(eng.nvme_spilled_pages() == 0u);

        // Full-restore fast path (for_full_restore=true): allocate all 10 pages up front (4 VRAM + 2 host + 4 NVMe),
        // overwrite every page via write_live_kv_page, and verify bit-exact readback across all tiers & QSA layers.
        EXTENSA_ASSERT_MSG(eng.ensure_kv_pages(kPagesToWrite * KV::kPageTokens, err,
                                               /*allow_spill_unwritten=*/true, /*for_full_restore=*/true),
                           err.c_str());
        EXTENSA_ASSERT(eng.allocated_kv_pages() == kPagesToWrite);
        EXTENSA_ASSERT(eng.vram_kv_pages() == 4u);
        EXTENSA_ASSERT(eng.host_kv_pages() == 2u);
        EXTENSA_ASSERT(eng.nvme_spilled_pages() == 4u);
        for (uint32_t p = 0u; p < kPagesToWrite; ++p) {
            std::vector<uint8_t> layer_buf;
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                fill_pattern(p + 100u, ql, layer_buf, static_cast<size_t>(layer_stride));
                std::memcpy(page_pat.data() + static_cast<size_t>(ql) * layer_stride,
                            layer_buf.data(), static_cast<size_t>(layer_stride));
            }
            EXTENSA_ASSERT_MSG(eng.write_live_kv_page(p, page_pat.data(), err), err.c_str());
        }
        std::vector<uint8_t> read_back(static_cast<size_t>(page_bytes));
        for (uint32_t p = 0u; p < kPagesToWrite; ++p) {
            EXTENSA_ASSERT_MSG(eng.read_live_kv_page(p, read_back.data(), err), err.c_str());
            std::vector<uint8_t> layer_buf;
            for (uint32_t ql = 0u; ql < S::kNumQsaLayers; ++ql) {
                fill_pattern(p + 100u, ql, layer_buf, static_cast<size_t>(layer_stride));
                std::memcpy(page_pat.data() + static_cast<size_t>(ql) * layer_stride,
                            layer_buf.data(), static_cast<size_t>(layer_stride));
            }
            EXTENSA_ASSERT(read_back == page_pat);
        }
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT(eng.nvme_stage_slot_count() == 0u);
        EXTENSA_ASSERT(eng.idx_scores_cap_blocks() == cap_1m);
        EXTENSA_ASSERT(eng.active_expert_slots() == kTestSlots);
    }

    // 2d. Also verify direct VRAM -> NVMe spill when EXTENSA_KV_HOST_CAP_PAGES=0 (restore/written mode)
    host_cap.set("0");
    {
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&synth_w, 1048576u, err, nullptr, 64, 1, /*q4_kv=*/true), err.c_str());
        EXTENSA_ASSERT_MSG(eng.ensure_kv_pages(7u * KV::kPageTokens, err, /*allow_spill_unwritten=*/true), err.c_str());
        EXTENSA_ASSERT(eng.vram_kv_pages() == 4u && eng.host_kv_pages() == 0u && eng.nvme_spilled_pages() == 3u);
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT(eng.nvme_spilled_pages() == 0u && eng.free_host_kv_pool_pages() == 0u &&
                       eng.active_expert_slots() == kTestSlots);
    }

    // 2e. Defense-in-depth write-page guard: live prefill/decode (allow_spill_unwritten=false, pos_=0)
    // MUST NEVER spill any page >= pos_/1024 to NVMe or leave d_kv_page_ptrs_[p] == nullptr, even with cap=0 or 2!
    for (const char* cap_str : {"2", "0"}) {
        host_cap.set(cap_str);
        Qwen4Engine eng;
        EXTENSA_ASSERT_MSG(eng.init(&synth_w, 1048576u, err, nullptr, 64, 1, /*q4_kv=*/true), err.c_str());
        constexpr uint32_t kChunkPages = 16u;
        EXTENSA_ASSERT_MSG(eng.ensure_kv_pages(kChunkPages * KV::kPageTokens, err), err.c_str());
        EXTENSA_ASSERT(eng.allocated_kv_pages() == kChunkPages);
        EXTENSA_ASSERT(eng.nvme_spilled_pages() == 0u);
        EXTENSA_ASSERT(!eng.has_nvme_spilled_kv());
        std::vector<uint8_t*> dev_ptrs(kChunkPages, nullptr);
        const auto kv = eng.kv_view(0u);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(dev_ptrs.data(), kv.pages, kChunkPages * sizeof(uint8_t*), err), err.c_str());
        for (uint32_t p = 0u; p < kChunkPages; ++p) {
            EXTENSA_ASSERT(dev_ptrs[p] != nullptr);
        }
        EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
        EXTENSA_ASSERT(eng.free_host_kv_pool_pages() == 0u && eng.active_expert_slots() == kTestSlots);
    }

    std::printf("[PASS] phase13a_elastic_1m_memory (1024-page table, 0 VRAM slot delta 128K vs 1M, NVMe spill/reload bit-exact, 100%% reset reclaim)\n");
}
}
