#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/kv_prefetch.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace extensa::tests {

inline void test_kv_prefetch_3l_cpu() {
    using namespace extensa::models::qwen4_moe;
    using S = Qwen4A3BShape;

    // 1. Verify exact 3-layer-ahead schedule across all 40 Qwen4 layers:
    //    GDN layers 0,4,8,...,36 trigger prefetch for QSA layers 3,7,11,...,39 (qsa_idx 0..9).
    uint32_t trigger_count = 0u;
    for (uint32_t l = 0u; l < S::kNumLayers; ++l) {
        const int32_t target = kv_prefetch_target_qsa_for_layer(l);
        if ((l % S::kFullAttnInterval) == 0u && l + 3u < S::kNumLayers) {
            EXTENSA_ASSERT(target == static_cast<int32_t>(l / S::kFullAttnInterval));
            EXTENSA_ASSERT(S::is_qsa_layer(l + 3u));
            ++trigger_count;
        } else {
            EXTENSA_ASSERT(target == -1);
        }
    }
    EXTENSA_ASSERT(trigger_count == S::kNumQsaLayers);

    // 2. Verify cold host-RAM page ranking, immutability guard (< write_start_page),
    //    skipping VRAM/NVMe pages, tie-breaking by recency, seed carry-over, and recency backfill.
    {
        // Pages: 0,1 = VRAM sinks; 2..7 = cold host; 8 = NVMe; 9 = VRAM active write page (write_start_page=9).
        auto is_cold_host = [](uint32_t pid) {
            return pid >= 2u && pid <= 7u;
        };
        std::vector<int32_t> cells;
        // Page 3 hit 12x, page 5 hit 12x (tie -> 5 wins over 3), page 6 hit 20x, page 0 (VRAM) hit 50x,
        // page 8 (NVMe) hit 30x, page 9 (>= write_start_page) hit 40x.
        for (int i = 0; i < 50; ++i) cells.push_back(i);               // page 0 (VRAM -> ignored)
        for (int i = 0; i < 12; ++i) cells.push_back(3 * 1024 + i);    // page 3
        for (int i = 0; i < 12; ++i) cells.push_back(5 * 1024 + i);    // page 5
        for (int i = 0; i < 20; ++i) cells.push_back(6 * 1024 + i);    // page 6
        for (int i = 0; i < 30; ++i) cells.push_back(8 * 1024 + i);    // page 8 (NVMe -> ignored)
        for (int i = 0; i < 40; ++i) cells.push_back(9 * 1024 + i);    // page 9 (active write page -> ignored)
        cells.push_back(-1);                                           // negative sentinel -> ignored

        const uint32_t seed[2] = {2u, 6u};
        uint32_t out[5]{};
        const uint32_t n = select_kv_prefetch_pages<1024u>(
            cells.data(), static_cast<uint32_t>(cells.size()),
            seed, 2u, /*write_start_page=*/9u, /*max_slots=*/5u, is_cold_host, out);
        EXTENSA_ASSERT(n == 5u);
        // Ranked by count: 6 (20), 5 (12, newer tie-break), 3 (12), then seed 2, then recency backfill 7!
        EXTENSA_ASSERT(out[0] == 6u);
        EXTENSA_ASSERT(out[1] == 5u);
        EXTENSA_ASSERT(out[2] == 3u);
        EXTENSA_ASSERT(out[3] == 2u);
        EXTENSA_ASSERT(out[4] == 7u);

        // First-step (no cells, no seed): picks most-recent cold host pages descending (7, 6, 5).
        uint32_t out_cold[3]{};
        const uint32_t n_cold = select_kv_prefetch_pages<1024u>(
            nullptr, 0u, nullptr, 0u, /*write_start_page=*/9u, /*max_slots=*/3u, is_cold_host, out_cold);
        EXTENSA_ASSERT(n_cold == 3u && out_cold[0] == 7u && out_cold[1] == 6u && out_cold[2] == 5u);

        // Zero write_start_page -> returns 0 cleanly.
        EXTENSA_ASSERT(select_kv_prefetch_pages<1024u>(
            cells.data(), static_cast<uint32_t>(cells.size()),
            seed, 2u, /*write_start_page=*/0u, /*max_slots=*/4u, is_cold_host, out) == 0u);
    }

    // 3. Verify staging VRAM planner for INT4 & INT8 KV and tight-VRAM downscaling / floor protection.
    {
        using KV = kernels::QsaKvView;
        // 8 GB RTX 5060 typical INT4 KV: 2600 active slots, 623,104 B/slice -> 8 slots/buf = 6 expert slots.
        const auto p_q4 = plan_kv_prefetch_slots_per_buf(
            KV::kQ4LayerStride, 1024u, S::kExpertSlotBytes, 2600u, 0u, 2400u, 8u);
        EXTENSA_ASSERT(p_q4.slots_per_buf == 8u);
        EXTENSA_ASSERT(p_q4.borrowed_expert_slots == 6u);
        EXTENSA_ASSERT(p_q4.total_vram_bytes <= static_cast<uint64_t>(p_q4.borrowed_expert_slots) * S::kExpertSlotBytes);

        // INT8 KV: 1,114,624 B/slice -> 8 slots/buf = 11 expert slots.
        const auto p_i8 = plan_kv_prefetch_slots_per_buf(
            KV::kI8Fp8LayerStride, 1024u, S::kExpertSlotBytes, 2600u, 0u, 2400u, 8u);
        EXTENSA_ASSERT(p_i8.slots_per_buf == 8u);
        EXTENSA_ASSERT(p_i8.borrowed_expert_slots == 11u);

        // Tight headroom (only 3 slots above floor): scales down cleanly to 4 slots/buf (INT4: 3 expert slots).
        const auto p_tight = plan_kv_prefetch_slots_per_buf(
            KV::kQ4LayerStride, 1024u, S::kExpertSlotBytes, 2403u, 0u, 2400u, 8u);
        EXTENSA_ASSERT(p_tight.slots_per_buf == 4u && p_tight.borrowed_expert_slots == 3u);

        // Hostless all-VRAM floor protected: active == floor -> returns 0 slots (never carves resident experts).
        const auto p_floor = plan_kv_prefetch_slots_per_buf(
            KV::kQ4LayerStride, 1024u, S::kExpertSlotBytes, 11264u, 11264u, 2400u, 8u);
        EXTENSA_ASSERT(p_floor.slots_per_buf == 0u && p_floor.borrowed_expert_slots == 0u);
    }

    // 4. Verify EXTENSA_KV_PREFETCH_3L env parser on both POSIX and Windows MSVC (restore previous env cleanly).
    {
        auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        const char* prev = std::getenv("EXTENSA_KV_PREFETCH_3L");
        const std::string saved = prev ? std::string(prev) : std::string();
        const bool had_prev = (prev != nullptr);
        set_env_var("EXTENSA_KV_PREFETCH_3L", nullptr);
        EXTENSA_ASSERT(read_kv_prefetch_3l_env());
        set_env_var("EXTENSA_KV_PREFETCH_3L", "");
        EXTENSA_ASSERT(read_kv_prefetch_3l_env());
        set_env_var("EXTENSA_KV_PREFETCH_3L", "0");
        EXTENSA_ASSERT(!read_kv_prefetch_3l_env());
        set_env_var("EXTENSA_KV_PREFETCH_3L", "1");
        EXTENSA_ASSERT(read_kv_prefetch_3l_env());
        set_env_var("EXTENSA_KV_PREFETCH_3L", had_prev ? saved.c_str() : nullptr);
    }

    std::printf("[PASS] kv_prefetch_3l_cpu (schedule=10 QSA layers, ranking/immutability, staging planner, env gate)\n");
}

// Fast GPU bit-exact parity test: verifies that 3-layer-ahead async double-buffered KV prefetch on a dedicated
// non-blocking CUDA copy stream (`kv_prefetch_stream`) synced via `cudaStreamWaitEvent` produces 100% bit-identical
// QSA decode outputs (both single-token and batched window, both full-hit and partial-hit fallback) for both
// INT8 KV and INT4 KV across 4 QSA layers and 6,144+ tokens (2 VRAM pages + 4 cold pinned-mapped host pages).
inline void test_kv_prefetch_3l_gpu_parity() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using KV = kernels::QsaKvView;

    std::string err;
    void* compute_stream = nullptr;
    void* prefetch_stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(compute_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(prefetch_stream, err), err.c_str());
    void* ev_ready[2]{nullptr, nullptr};
    void* ev_consumed[2]{nullptr, nullptr};
    for (int b = 0; b < 2; ++b) {
        EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_ready[b], err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_consumed[b], err), err.c_str());
    }

    auto run_mode = [&](bool q4_kv) {
        constexpr uint32_t kPages = 6u;          // pages 0, 5 in VRAM; pages 1, 2, 3, 4 in pinned-mapped host RAM
        constexpr uint32_t kTotalToks = 5200u;   // spans all 6 pages (pages 0..4 full + page 5 active write page)
        constexpr uint32_t kTestQsaLayers = 4u;  // exercises ping-pong double buffering twice (buf 0, 1, 0, 1)
        constexpr uint32_t h_q = 16u, h_kv = 2u, head_dim = 256u, n_rot = 64u;
        constexpr uint32_t idx_h = 4u, idx_d = 128u, idx_proj = (idx_h + 1u) * idx_d;
        constexpr int32_t budget = 2048;
        constexpr uint32_t W = 4u;

        const KV layout{nullptr, 0u, nullptr, q4_kv, /*idx_fp8=*/true};
        const uint64_t page_bytes = layout.page_bytes();
        const uint64_t layer_stride = layout.layer_stride();
        const uint64_t idx_page_bytes = layout.idx_page_bytes();

        // Compact VRAM arena: 2 VRAM KV pages + 4 VRAM idx pages + double-buffered staging (2 x 4 slices) + scratch.
        VramArena arena;
        EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());

        std::array<void*, kPages> h_host_pages{};
        std::array<uint8_t*, kPages> h_dev_ptrs{};
        std::array<uint8_t*, kPages> h_idx_ptrs{};
        for (uint32_t p = 0u; p < kPages; ++p) {
            if (p == 0u || p == kPages - 1u) {
                h_dev_ptrs[p] = static_cast<uint8_t*>(arena.alloc(page_bytes, 256));
                h_idx_ptrs[p] = nullptr;
            } else {
                void* hp = nullptr;
                void* dp = nullptr;
                EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(hp, dp, page_bytes, err), err.c_str());
                h_host_pages[p] = hp;
                h_dev_ptrs[p] = static_cast<uint8_t*>(dp);
                h_idx_ptrs[p] = static_cast<uint8_t*>(arena.alloc(idx_page_bytes, 256));
            }
        }
        auto** d_kv_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        auto** d_idx_ptrs = static_cast<uint8_t**>(arena.alloc(kPages * sizeof(uint8_t*), 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kv_ptrs, h_dev_ptrs.data(), kPages * sizeof(uint8_t*), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_idx_ptrs, h_idx_ptrs.data(), kPages * sizeof(uint8_t*), err), err.c_str());

        // Double-buffered VRAM prefetch staging (2 buffers x 4 slots/buf) + 2 device pointer tables.
        constexpr uint32_t kSlotsPerBuf = 4u;
        const KvPrefetchPlan pf_layout = compute_kv_prefetch_layout(layer_stride, kPages, kSlotsPerBuf);
        auto* d_pf_base = static_cast<uint8_t*>(arena.alloc(pf_layout.total_vram_bytes, 256));
        uint8_t** d_pf_ptrs[2] = {
            reinterpret_cast<uint8_t**>(d_pf_base + pf_layout.data_bytes),
            reinterpret_cast<uint8_t**>(d_pf_base + pf_layout.data_bytes + pf_layout.ptr_table_bytes),
        };
        void* h_pf_ptrs_raw = nullptr;
        EXTENSA_ASSERT_MSG(cuda_alloc_pinned_small(h_pf_ptrs_raw, 2ull * 256ull, err), err.c_str());
        uint8_t** h_pf_ptrs[2] = {
            reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(h_pf_ptrs_raw)),
            reinterpret_cast<uint8_t**>(static_cast<uint8_t*>(h_pf_ptrs_raw) + 256ull),
        };

        auto* d_qn = static_cast<float*>(arena.alloc(head_dim * sizeof(float), 256));
        auto* d_kn = static_cast<float*>(arena.alloc(head_dim * sizeof(float), 256));
        auto* d_iqn = static_cast<float*>(arena.alloc(idx_d * sizeof(float), 256));
        auto* d_ikn = static_cast<float*>(arena.alloc(idx_d * sizeof(float), 256));
        std::vector<float> ones_h(head_dim, 1.0f), ones_i(idx_d, 1.0f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_qn, ones_h.data(), head_dim * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_kn, ones_h.data(), head_dim * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_iqn, ones_i.data(), idx_d * sizeof(float), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_ikn, ones_i.data(), idx_d * sizeof(float), err), err.c_str());

        std::array<float*, kTestQsaLayers> d_tails{};
        for (uint32_t q = 0u; q < kTestQsaLayers; ++q) {
            d_tails[q] = static_cast<float*>(arena.alloc(3u * idx_d * sizeof(float), 256));
            EXTENSA_ASSERT_MSG(cuda_memset_zero(d_tails[q], 3u * idx_d * sizeof(float), err), err.c_str());
        }

        constexpr uint32_t kChunk = 256u;
        auto* d_qf = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * 2u * head_dim * 4u, 256));
        auto* d_ki = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4u, 256));
        auto* d_vi = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_kv * head_dim * 4u, 256));
        auto* d_iqk = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * idx_proj * 4u, 256));
        auto* d_qo = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kChunk) * h_q * head_dim * 4u, 256));
        const uint32_t max_blk = kTotalToks / 4u + 16u;
        auto* d_scores = static_cast<float*>(arena.alloc(static_cast<uint64_t>(W) * max_blk * 4u, 256));
        auto* d_cells = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(W) * budget * 4u, 256));
        constexpr uint32_t kSplitFloats = 262144u;
        auto* d_split = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kSplitFloats) * 4u, 256));
        auto* d_out_ref_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(W) * h_q * head_dim * 4u, 256));
        auto* d_out_pf_win = static_cast<float*>(arena.alloc(static_cast<uint64_t>(W) * h_q * head_dim * 4u, 256));
        auto* d_out_ref_b1 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(h_q) * head_dim * 4u, 256));
        auto* d_out_pf_b1 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(h_q) * head_dim * 4u, 256));

        std::mt19937 rng(q4_kv ? 20261225u : 20261226u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> h_qf(kChunk * h_q * 2u * head_dim);
        std::vector<float> h_ki(kChunk * h_kv * head_dim);
        std::vector<float> h_vi(kChunk * h_kv * head_dim);
        std::vector<float> h_iqk(kChunk * idx_proj);

        // Populate all 4 QSA layers across 5,200 tokens (pages 0 & 5 in VRAM, pages 1..4 in pinned-mapped host RAM).
        uint32_t last_tc = 0u;
        for (uint32_t pos = 0u; pos < kTotalToks; pos += kChunk) {
            const uint32_t tc = std::min<uint32_t>(kChunk, kTotalToks - pos);
            last_tc = tc;
            for (size_t i = 0; i < tc * h_q * 2u * head_dim; ++i) h_qf[i] = dist(rng);
            for (size_t i = 0; i < tc * h_kv * head_dim; ++i) {
                h_ki[i] = dist(rng);
                h_vi[i] = dist(rng);
            }
            for (size_t i = 0; i < tc * idx_proj; ++i) h_iqk[i] = dist(rng);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_qf, h_qf.data(), tc * h_q * 2u * head_dim * 4u, compute_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_ki, h_ki.data(), tc * h_kv * head_dim * 4u, compute_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_vi, h_vi.data(), tc * h_kv * head_dim * 4u, compute_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_iqk, h_iqk.data(), tc * idx_proj * 4u, compute_stream, err), err.c_str());
            for (uint32_t q = 0u; q < kTestQsaLayers; ++q) {
                const KV kv_q{d_kv_ptrs, q, d_idx_ptrs, q4_kv, /*idx_fp8=*/true};
                EXTENSA_ASSERT_MSG(kernels::qsa_prep_qkv_rope_i8_window(
                    d_qf, d_ki, d_vi, d_qn, d_kn, d_qo, nullptr, nullptr, nullptr, nullptr,
                    static_cast<int32_t>(pos), tc, h_q, h_kv, head_dim, n_rot, 1e-6f, 1e7,
                    compute_stream, err, kv_q), err.c_str());
                EXTENSA_ASSERT_MSG(kernels::qsa_indexer_append_k_window(
                    d_iqk, idx_proj, idx_h * idx_d, d_ikn, d_tails[q], nullptr,
                    static_cast<int32_t>(pos), tc, idx_d, n_rot, 1e-6f, 1e7,
                    nullptr, 0, 0, compute_stream, err, kv_q), err.c_str());
            }
        }
        EXTENSA_ASSERT_MSG(cuda_stream_sync(compute_stream, err), err.c_str());

        const uint32_t base_off = last_tc - W;
        const int32_t base_p = static_cast<int32_t>(kTotalToks - W);
        bool consumed_rec[2]{false, false};

        // Test all 4 QSA layers in ping-pong order:
        //   q=0,2: full prefetch hit (all 4 cold host pages 1,2,3,4 staged in VRAM via prefetch_stream)
        //   q=1,3: partial prefetch hit (only 2 cold host pages staged; other 2 seamlessly fall back to mapped host)
        for (uint32_t q = 0u; q < kTestQsaLayers; ++q) {
            const uint32_t buf = q & 1u;
            const KV kv_base{d_kv_ptrs, q, d_idx_ptrs, q4_kv, /*idx_fp8=*/true};

            // 1. Launch async DMA prefetch on dedicated `prefetch_stream` (simulating 3 layers ahead).
            if (consumed_rec[buf]) {
                EXTENSA_ASSERT_MSG(cuda_stream_wait_event(prefetch_stream, ev_consumed[buf], err), err.c_str());
                consumed_rec[buf] = false;
            }
            std::memset(h_pf_ptrs[buf], 0, kPages * sizeof(uint8_t*));
            const uint32_t n_stage = ((q & 1u) == 0u) ? 4u : 2u;  // full-hit on even, partial-hit on odd
            const uint32_t pids[4] = {1u, 2u, 3u, 4u};
            uint8_t* buf_base = d_pf_base + static_cast<uint64_t>(buf) * kSlotsPerBuf * layer_stride;
            for (uint32_t s = 0u; s < n_stage; ++s) {
                const uint32_t pid = pids[s];
                const uint8_t* src_host = static_cast<const uint8_t*>(h_host_pages[pid]) +
                                          static_cast<uint64_t>(q) * layer_stride;
                uint8_t* dst_dev = buf_base + static_cast<uint64_t>(s) * layer_stride;
                EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(dst_dev, src_host, layer_stride, prefetch_stream, err), err.c_str());
                h_pf_ptrs[buf][pid] = dst_dev;
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pf_ptrs[buf], h_pf_ptrs[buf],
                                                   kPages * sizeof(uint8_t*), prefetch_stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_record(ev_ready[buf], prefetch_stream, err), err.c_str());

            // 2. Run sparse indexer + baseline zero-copy mapped-host QSA attention on `compute_stream`.
            EXTENSA_ASSERT_MSG(kernels::qsa_indexer_select_window(
                d_iqk + base_off * idx_proj, idx_proj, d_iqn, nullptr, d_scores, max_blk, d_cells,
                base_p, W, budget, idx_h, idx_d, n_rot, 1e-6f, 1e7, compute_stream, err, kv_base), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_qo + base_off * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                d_qf + base_off * h_q * 2u * head_dim, d_out_ref_win, base_p, W, h_q, h_kv, head_dim,
                compute_stream, err, d_cells, budget, kv_base, d_split, 0u, kSplitFloats), err.c_str());

            const int32_t last_pos = base_p + static_cast<int32_t>(W - 1u);
            const int32_t last_seq = last_pos + 1;
            const int32_t tail_len = last_seq & 3;
            const int32_t n_cells_b1 = (((budget - tail_len) >> 2) << 2) + tail_len;
            const int32_t* d_cells_last = d_cells + static_cast<size_t>(W - 1u) * budget;
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                d_qo + (base_off + W - 1u) * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                d_qf + (base_off + W - 1u) * h_q * 2u * head_dim, d_cells_last, d_out_ref_b1, n_cells_b1,
                h_q, h_kv, head_dim, compute_stream, err, kv_base, d_split, kSplitFloats), err.c_str());

            // 3. Lightweight `cudaStreamWaitEvent` sync right before QSA attention using prefetched VRAM view!
            EXTENSA_ASSERT_MSG(cuda_stream_wait_event(compute_stream, ev_ready[buf], err), err.c_str());
            KV kv_pf = kv_base;
            kv_pf.prefetch_layer_pages = d_pf_ptrs[buf];
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                d_qo + base_off * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                d_qf + base_off * h_q * 2u * head_dim, d_out_pf_win, base_p, W, h_q, h_kv, head_dim,
                compute_stream, err, d_cells, budget, kv_pf, d_split, 0u, kSplitFloats), err.c_str());
            EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated(
                d_qo + (base_off + W - 1u) * h_q * head_dim, nullptr, nullptr, nullptr, nullptr,
                d_qf + (base_off + W - 1u) * h_q * 2u * head_dim, d_cells_last, d_out_pf_b1, n_cells_b1,
                h_q, h_kv, head_dim, compute_stream, err, kv_pf, d_split, kSplitFloats), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_event_record(ev_consumed[buf], compute_stream, err), err.c_str());
            consumed_rec[buf] = true;

            EXTENSA_ASSERT_MSG(cuda_stream_sync(compute_stream, err), err.c_str());

            // 4. Verify 100% bit-identical IEEE-754 output (0.0f diff + memcmp == 0) for both window & B=1!
            std::vector<float> h_ref_w(W * h_q * head_dim), h_pf_w(W * h_q * head_dim);
            std::vector<float> h_ref_1(h_q * head_dim), h_pf_1(h_q * head_dim);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref_w.data(), d_out_ref_win, h_ref_w.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf_w.data(), d_out_pf_win, h_pf_w.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_ref_1.data(), d_out_ref_b1, h_ref_1.size() * 4u, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf_1.data(), d_out_pf_b1, h_pf_1.size() * 4u, err), err.c_str());

            float max_diff_w = 0.0f, max_diff_1 = 0.0f;
            for (size_t i = 0; i < h_ref_w.size(); ++i) {
                max_diff_w = std::max(max_diff_w, std::fabs(h_ref_w[i] - h_pf_w[i]));
            }
            for (size_t i = 0; i < h_ref_1.size(); ++i) {
                max_diff_1 = std::max(max_diff_1, std::fabs(h_ref_1[i] - h_pf_1[i]));
            }
            EXTENSA_ASSERT(max_diff_w == 0.0f);
            EXTENSA_ASSERT(max_diff_1 == 0.0f);
            EXTENSA_ASSERT(std::memcmp(h_ref_w.data(), h_pf_w.data(), h_ref_w.size() * sizeof(float)) == 0);
            EXTENSA_ASSERT(std::memcmp(h_ref_1.data(), h_pf_1.data(), h_ref_1.size() * sizeof(float)) == 0);
        }

        EXTENSA_ASSERT_MSG(cuda_stream_sync(prefetch_stream, err), err.c_str());
        cuda_free_pinned_small(h_pf_ptrs_raw);
        for (void* hp : h_host_pages) {
            if (hp != nullptr) cuda_free_pinned_small(hp);
        }
        std::printf("[PASS] kv_prefetch_3l_gpu_parity (%s KV, 5200 tok, 4 QSA ping-pong layers, full+partial hit, "
                    "B=1 & W=4 bit-identical max_diff=0.00e+00)\n",
                    q4_kv ? "INT4" : "INT8");
    };

    run_mode(/*q4_kv=*/false);
    run_mode(/*q4_kv=*/true);

    for (int b = 0; b < 2; ++b) {
        cuda_event_destroy(ev_ready[b]);
        cuda_event_destroy(ev_consumed[b]);
    }
    cuda_stream_destroy(prefetch_stream);
    cuda_stream_destroy(compute_stream);
}

}  // namespace extensa::tests
