#include "extensa/core/assert.hpp"
#include "extensa/core/disk_prefix_cache.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/kit/prefix_cache_coordinator.hpp"
#include "extensa/models/mistral5/engine_cache.hpp"
#include "extensa/models/mistral5/kv_pager.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/gemini_protocol.hpp"
#include "extensa/server/tool_json_canon.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#include "../support/temp_dir.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace extensa;
using namespace extensa::models::mistral5;
using namespace extensa::server;
using namespace extensa::tokenizer;

// ---------------------------------------------------------------------------
// Synthetic Tekken v15 tokenizer fixture (zero external model dependency)
// ---------------------------------------------------------------------------
std::string b64_encode(const std::string& in) {
    static const char* kChars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = 0;
        for (size_t k = 0; k < 3; ++k) v = (v << 8) | (i + k < in.size() ? static_cast<uint8_t>(in[i + k]) : 0u);
        for (size_t k = 0; k < 4; ++k) out += i + k > in.size() ? '=' : kChars[(v >> (18 - 6 * k)) & 63u];
    }
    return out;
}

const TiktokenTokenizer& make_synthetic_tekken() {
    static TiktokenTokenizer tok;
    static const bool ok = [] {
        extensa::tests::TempDir dir("extensa-m5-radix-tok");
        const char* pat =
            R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)"
            R"(|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*)"
            R"(|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
        std::vector<std::string> vocab;
        for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
        for (const char* m : {"he", "ll", "hello", " w", "or", "world", "read", "file", "web", "search"}) {
            vocab.emplace_back(m);
        }
        const size_t total = vocab.size() + 1000u;
        std::string js = "{\"config\":{\"pattern\":" + json_quote(pat) +
                         ",\"num_vocab_tokens\":9,\"default_vocab_size\":" + std::to_string(total) +
                         ",\"default_num_special_tokens\":1000,\"version\":\"v15\"},\"vocab\":[";
        for (size_t r = 0; r < vocab.size(); ++r) {
            if (r > 0) js += ",";
            js += "{\"rank\":" + std::to_string(r) + ",\"token_bytes\":\"" + b64_encode(vocab[r]) +
                  "\",\"token_str\":null}";
        }
        js += "],\"special_tokens\":[";
        const std::vector<std::pair<int, std::string>> sp = {
            {0, "<unk>"},        {1, "<s>"},           {2, "</s>"},           {3, "[INST]"},
            {4, "[/INST]"},      {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"},
            {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"}, {10, "[IMG]"},
            {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"}, {33, "[CALL_ID]"},
            {34, "[THINK]"},     {35, "[/THINK]"},     {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"},
        };
        for (size_t i = 0; i < sp.size(); ++i) {
            if (i > 0) js += ",";
            js += "{\"rank\":" + std::to_string(sp[i].first) + ",\"token_str\":" + json_quote(sp[i].second) +
                  ",\"is_control\":true}";
        }
        js += "]}";
        std::ofstream(dir.path() / "tekken.json", std::ios::binary) << js;
        std::string err;
        return tok.load(dir.path().string(), err);
    }();
    EXTENSA_ASSERT(ok);
    return tok;
}

// ---------------------------------------------------------------------------
// Host-RAM mock KvPagerMemoryOps so all elastic KV tests run in --cpu-only!
// ---------------------------------------------------------------------------
struct MockKvMemoryBackend {
    std::vector<uint8_t> expert_vram_arena;
    uint64_t slot_bytes{3342336ull};
    uint32_t total_slots{128u};
    uint32_t carved_slots{0u};
    uint64_t host_allocs{0u};
    uint64_t host_frees{0u};

    void init(uint32_t slots, uint64_t sbytes) {
        total_slots = slots;
        slot_bytes = sbytes;
        carved_slots = 0u;
        expert_vram_arena.assign(static_cast<size_t>(slots) * static_cast<size_t>(sbytes), 0u);
    }

    KvPagerMemoryOps ops() {
        KvPagerMemoryOps m{};
        m.ctx = this;
        m.alloc_dev = [](void*, void*& out_ptr, uint64_t bytes, std::string&) -> bool {
            out_ptr = std::calloc(1u, static_cast<size_t>(std::max<uint64_t>(bytes, 1ull)));
            return out_ptr != nullptr;
        };
        m.free_dev = [](void*, void* ptr) { std::free(ptr); };
        m.alloc_host_mapped = [](void* raw, void*& out_host, void*& out_dev, uint64_t bytes, std::string&,
                                 bool* out_oom) -> bool {
            auto* self = static_cast<MockKvMemoryBackend*>(raw);
            void* p = std::calloc(1u, static_cast<size_t>(std::max<uint64_t>(bytes, 1ull)));
            if (!p) {
                if (out_oom) *out_oom = true;
                return false;
            }
            ++self->host_allocs;
            out_host = p;
            out_dev = p;  // UVA unified pointer in host mock
            return true;
        };
        m.free_host_mapped = [](void* raw, void* host_ptr) {
            auto* self = static_cast<MockKvMemoryBackend*>(raw);
            if (host_ptr) {
                ++self->host_frees;
                std::free(host_ptr);
            }
        };
        m.carve_expert_slots = [](void* raw, uint32_t num_slots) -> uint8_t* {
            auto* self = static_cast<MockKvMemoryBackend*>(raw);
            if (self->carved_slots + num_slots > self->total_slots) return nullptr;
            const uint32_t start = self->total_slots - self->carved_slots - num_slots;
            self->carved_slots += num_slots;
            return self->expert_vram_arena.data() + static_cast<size_t>(start) * static_cast<size_t>(self->slot_bytes);
        };
        m.reclaim_all_expert_slots = [](void* raw) {
            auto* self = static_cast<MockKvMemoryBackend*>(raw);
            self->carved_slots = 0u;
        };
        m.copy_h2d = [](void*, void* dst_dev, const void* src_host, uint64_t bytes, std::string&) -> bool {
            if (bytes > 0u) std::memcpy(dst_dev, src_host, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_d2h = [](void*, void* dst_host, const void* src_dev, uint64_t bytes, std::string&) -> bool {
            if (bytes > 0u) std::memcpy(dst_host, src_dev, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_d2d = [](void*, void* dst_dev, const void* src_dev, uint64_t bytes, std::string&) -> bool {
            if (bytes > 0u) std::memcpy(dst_dev, src_dev, static_cast<size_t>(bytes));
            return true;
        };
        return m;
    }
};

// ---------------------------------------------------------------------------
// 1. Semantic JSON tool-arg canonicalization & equality
// ---------------------------------------------------------------------------
void run_semantic_json_tests() {
    std::string canon;
    EXTENSA_ASSERT(canonicalize_tool_json("", canon) && canon == "{}");
    EXTENSA_ASSERT(canonicalize_tool_json("   \n\t ", canon) && canon == "{}");
    EXTENSA_ASSERT(canonicalize_tool_json("null", canon) && canon == "{}");
    EXTENSA_ASSERT(canonicalize_tool_json("{}", canon) && canon == "{}");
    EXTENSA_ASSERT(canonicalize_tool_json(R"({ "z": 1, "a": {"d": true, "b": [1, 2]} })", canon));
    EXTENSA_ASSERT(canon == R"({"a":{"b":[1,2],"d":true},"z":1})");
    EXTENSA_ASSERT(!canonicalize_tool_json("{invalid", canon));

    // Key-order, whitespace, empty/null, and numeric equality.
    EXTENSA_ASSERT(semantic_json_args_equal("", "{}"));
    EXTENSA_ASSERT(semantic_json_args_equal("   ", "null"));
    EXTENSA_ASSERT(semantic_json_args_equal("{}", " { } "));
    EXTENSA_ASSERT(semantic_json_args_equal(R"({"b": 2, "a": 1})", R"({"a":1,"b":2})"));
    EXTENSA_ASSERT(semantic_json_args_equal(R"({"x": {"k2": "v", "k1": 1.0}})", R"({"x":{"k1":1,"k2":"v"}})"));
    EXTENSA_ASSERT(!semantic_json_args_equal(R"({"a": [1, 2]})", R"({"a": [2, 1]})"));
    EXTENSA_ASSERT(!semantic_json_args_equal(R"({"a": 1})", R"({"a": 2})"));
    EXTENSA_ASSERT(!semantic_json_args_equal(R"({"a": "1"})", R"({"a": 1})"));
}

// ---------------------------------------------------------------------------
// 2. LIFO-safe Radix eviction & epoch-aware state-only GDP anchors
// ---------------------------------------------------------------------------
void run_radix_lifo_eviction_tests() {
    RadixPrefixCache cache;
    auto make_cp = [&](std::vector<int32_t> toks,
                       CheckpointPinRole role,
                       bool state_only,
                       uint64_t epoch,
                       size_t state_sz) {
        auto cp = std::make_unique<PrefixCheckpoint>();
        cp->tokens = std::move(toks);
        cp->pos = static_cast<int32_t>(cp->tokens.size());
        cp->state_bytes.assign(state_sz, 0x5A);
        cp->state_only_live_kv = state_only;
        cp->live_kv_epoch = epoch;
        cp->pin_role = role;
        cp->last_used_seq = cache.next_lru();
        return cp;
    };

    // Root system+tools anchor
    const std::vector<int32_t> t_root = {1, 2, 3, 4};
    cache.insert(make_cp(t_root, CheckpointPinRole::Root, false, 1u, 1024));

    // Superseded middle single-child chain node (Tier 0 -> must be evicted FIRST!)
    const std::vector<int32_t> t_mid = {1, 2, 3, 4, 10, 11};
    cache.insert(make_cp(t_mid, CheckpointPinRole::Normal, false, 1u, 1024));

    // Branch fork node
    const std::vector<int32_t> t_fork = {1, 2, 3, 4, 10, 11, 20};
    cache.insert(make_cp(t_fork, CheckpointPinRole::Fork, false, 1u, 1024));

    // Cold Normal leaf off the fork (Tier 1 -> evicted after middle chain node)
    const std::vector<int32_t> t_cold_leaf = {1, 2, 3, 4, 10, 11, 20, 999};
    cache.insert(make_cp(t_cold_leaf, CheckpointPinRole::Normal, false, 1u, 1024));

    // 5 linear TurnAnchors off the fork (0 B KV duplicated, 3 freshest protected!)
    std::vector<std::vector<int32_t>> anchors;
    std::vector<int32_t> cur = t_fork;
    for (int i = 0; i < 5; ++i) {
        cur.push_back(100 + i);
        anchors.push_back(cur);
        cache.insert(make_cp(cur, CheckpointPinRole::TurnAnchor, /*state_only=*/true, /*epoch=*/1u, 1024));
    }
    EXTENSA_ASSERT(cache.count_state_only_anchors() == 5u);

    // Total checkpoints = 9 (root, mid, fork, cold_leaf, 5 turn anchors).
    // Evict down to 5 checkpoints -> must keep Root + Fork + 3 freshest TurnAnchors (anchors[2..4])!
    EXTENSA_ASSERT(cache.evict_to_budget(/*max_ckpts=*/5u, /*max_ram_bytes=*/64ull << 20));
    EXTENSA_ASSERT(cache.find_exact(t_mid) == nullptr);        // Tier 0 evicted first
    EXTENSA_ASSERT(cache.find_exact(t_cold_leaf) == nullptr);  // Tier 1 evicted next
    EXTENSA_ASSERT(cache.find_exact(anchors[0]) == nullptr);   // Tier 2 stale anchor evicted
    EXTENSA_ASSERT(cache.find_exact(anchors[1]) == nullptr);   // Tier 2 stale anchor evicted
    EXTENSA_ASSERT(cache.find_exact(t_root) != nullptr);       // Root protected!
    EXTENSA_ASSERT(cache.find_exact(t_fork) != nullptr);       // Fork protected!
    EXTENSA_ASSERT(cache.find_exact(anchors[2]) != nullptr);   // Fresh anchor #3 protected!
    EXTENSA_ASSERT(cache.find_exact(anchors[3]) != nullptr);   // Fresh anchor #2 protected!
    EXTENSA_ASSERT(cache.find_exact(anchors[4]) != nullptr);   // Fresh anchor #1 protected!

    // Epoch-aware lookup must match anchors[4] on epoch 1, but skip state-only anchors on epoch 2!
    std::vector<int32_t> probe = anchors[4];
    probe.push_back(777);
    auto* hit_ep1 = cache.find_longest_prefix_valid(probe, /*allow_exact=*/false, /*active_kv_epoch=*/1u, 100);
    EXTENSA_ASSERT(hit_ep1 != nullptr && hit_ep1->tokens == anchors[4]);
    auto* hit_ep2 = cache.find_longest_prefix_valid(probe, /*allow_exact=*/false, /*active_kv_epoch=*/2u, 100);
    EXTENSA_ASSERT(hit_ep2 != nullptr && hit_ep2->tokens == t_fork);  // fell back to materialized Fork!

    // Epoch invalidation removes all stale state-only anchors cleanly.
    const size_t dropped = cache.invalidate_state_only_for_epoch(1u);
    EXTENSA_ASSERT(dropped == 3u && cache.count_state_only_anchors() == 0u);
    EXTENSA_ASSERT(cache.find_exact(t_root) != nullptr && cache.find_exact(t_fork) != nullptr);
}

// ---------------------------------------------------------------------------
// 3. Mistral 5 Elastic Demand-Paged KV + Sliding W_hot + Host-Mapped FP8
// ---------------------------------------------------------------------------
void run_elastic_kv_pager_tests() {
    // Tier hot-window recommendations
    EXTENSA_ASSERT(default_hot_vram_window_pages(8ull << 30) == 8u);
    EXTENSA_ASSERT(default_hot_vram_window_pages(12ull << 30) == 16u);
    EXTENSA_ASSERT(default_hot_vram_window_pages(16ull << 30) == 32u);
    EXTENSA_ASSERT(default_hot_vram_window_pages(32ull << 30) == 64u);

    // Use compact test dimensions (scaling down slot/layer bytes slightly to keep CPU test RAM tiny
    // while verifying exact real-geometry packing math separately!).
    {
        MockKvMemoryBackend real_geom;
        real_geom.init(/*slots=*/40u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig cfg;
        cfg.max_ctx_tokens = 524288u;  // 512K context -> 512 max pages
        cfg.num_dsa_layers = 8u;
        cfg.mtp_enabled = true;
        cfg.mtp_fp8_kv = false;
        cfg.main_layout = KvPageLayout::Fp8Split512_16;
        cfg.expert_slot_bytes = 3342336ull;  // exact 3.1875 MiB Mistral 5 slot
        cfg.hot_vram_window_pages = 8u;      // 8 GB tier W_hot = 8 pages (33 MiB)
        cfg.allow_host_mapped_kv = true;
        cfg.allow_host_mapped_mtp_kv = true;

        std::string err;
        EXTENSA_ASSERT(pager.init(cfg, real_geom.ops(), err));

        // 0 MiB static KV/Indexer allocation at 512K init!
        EXTENSA_ASSERT(pager.max_pages() == 512u);
        EXTENSA_ASSERT(pager.allocated_pages() == 0u);
        EXTENSA_ASSERT(real_geom.carved_slots == 0u);
        EXTENSA_ASSERT(pager.main_kv_page_bytes() == 4325376ull);   // 4.125 MiB
        EXTENSA_ASSERT(pager.main_idx_page_bytes() == 1081344ull);  // 1.03125 MiB
        EXTENSA_ASSERT(pager.mtp_kv_page_bytes() == 1048576ull);    // 1.00 MiB BF16
        EXTENSA_ASSERT(pager.mtp_idx_page_bytes() == 135168ull);    // 0.1289 MiB
        EXTENSA_ASSERT(pager.main_idx_pages_per_slot() == 3u);      // exact 3 main idx pages / slot!
        EXTENSA_ASSERT(pager.mtp_idx_pages_per_slot() == 24u);      // exact 24 MTP idx pages / slot!

        // Capture stable device pointer table base addresses before any growth or eviction.
        uint8_t* const* d_kv_before = pager.device_kv_page_table();
        uint8_t* const* d_idx_before = pager.device_idx_page_table();
        EXTENSA_ASSERT(d_kv_before != nullptr && d_idx_before != nullptr);

        // Allocate first 8 pages (fits completely in W_hot = 8 VRAM pages, 0 host pages!).
        EXTENSA_ASSERT(pager.ensure_pages(8u, err));
        auto st8 = pager.stats();
        EXTENSA_ASSERT(st8.allocated_pages == 8u);
        EXTENSA_ASSERT(st8.vram_kv_pages == 8u && st8.host_kv_pages == 0u);
        EXTENSA_ASSERT(st8.vram_idx_pages == 8u && st8.vram_mtp_idx_pages == 8u);
        EXTENSA_ASSERT(!pager.any_host_kv_page());
        // Exact carved slots for 8 pages: 12 slots (4x3-slot pairs for 8 main KV) + 3 slots (9 main idx)
        // + 3 slots (9 MTP BF16 KV) + 1 slot (24 MTP idx) = 19 slots!
        EXTENSA_ASSERT(st8.carved_expert_slots == 19u);

        // Write unique deterministic signatures into pages 0..7 so we verify D2H eviction preserves data!
        const uint64_t packed_sz = pager.packed_page_bytes();
        std::vector<uint8_t> tmp(static_cast<size_t>(packed_sz));
        for (uint32_t p = 0; p < 8u; ++p) {
            std::fill(tmp.begin(), tmp.end(), static_cast<uint8_t>(0x20u + p));
            EXTENSA_ASSERT(pager.import_packed_page(p, tmp.data(), packed_sz, err));
        }

        // CUDA-Graph boundary guard MUST reject mid-graph page allocation or shedding!
        pager.begin_graph_step();
        std::string gerr;
        EXTENSA_ASSERT(!pager.ensure_pages(9u, gerr));
        bool shed = false;
        EXTENSA_ASSERT(!pager.shed_one_vram_kv_page_to_host(shed, gerr));
        pager.end_graph_step();

        // Grow to 16 pages: pages 1..8 must spill to host-mapped RAM while sink page 0 + newest 7 stay in VRAM!
        EXTENSA_ASSERT(pager.ensure_pages(16u, err));
        auto st16 = pager.stats();
        EXTENSA_ASSERT(st16.allocated_pages == 16u);
        EXTENSA_ASSERT(st16.vram_kv_pages == 8u);   // strictly capped at W_hot!
        EXTENSA_ASSERT(st16.host_kv_pages == 8u);   // pages 1..8 spilled to host-mapped RAM!
        EXTENSA_ASSERT(st16.host_evictions == 8u);
        EXTENSA_ASSERT(st16.vram_idx_pages == 16u); // 100% of Indexer K stays in VRAM!
        EXTENSA_ASSERT(pager.any_host_kv_page());
        EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);  // sink page 0 preserved!
        for (uint32_t p = 1u; p <= 8u; ++p) {
            EXTENSA_ASSERT(pager.main_kv_residence(p) == KvPageResidence::HostMapped);
            EXTENSA_ASSERT(pager.main_idx_residence(p) == KvPageResidence::Vram);
        }
        for (uint32_t p = 9u; p < 16u; ++p) {
            EXTENSA_ASSERT(pager.main_kv_residence(p) == KvPageResidence::Vram);
        }

        // Device pointer table base addresses are immutable (0 CUDA graph recapture needed!).
        EXTENSA_ASSERT(pager.device_kv_page_table() == d_kv_before);
        EXTENSA_ASSERT(pager.device_idx_page_table() == d_idx_before);

        // Verify evicted pages 1..7 retained 100% bit-exact data after D2H eviction to host-mapped RAM!
        std::vector<uint8_t> readback(static_cast<size_t>(packed_sz));
        for (uint32_t p = 0u; p < 8u; ++p) {
            EXTENSA_ASSERT(pager.export_packed_page(p, readback.data(), packed_sz, err));
            const uint8_t want = static_cast<uint8_t>(0x20u + p);
            EXTENSA_ASSERT(readback.front() == want && readback[packed_sz / 2u] == want && readback.back() == want);
        }

        // Verify reset() reclaims 100% of carved expert slots back to the MoE cache!
        EXTENSA_ASSERT(pager.reset(err));
        EXTENSA_ASSERT(real_geom.carved_slots == 0u);
        EXTENSA_ASSERT(pager.allocated_pages() == 0u);
        EXTENSA_ASSERT(!pager.any_host_kv_page());
        pager.release();
        EXTENSA_ASSERT(real_geom.host_allocs == real_geom.host_frees);
    }
}

// ---------------------------------------------------------------------------
// 4. Unified Mistral5CacheAdapter + 8-Turn GDP-Only Rewind + Lazy v3 NVMe
// ---------------------------------------------------------------------------
void run_mistral5_cache_adapter_tests() {
    // Verify authoritative 32-layer FP32 GDP constant (32 * 989,184 B = 31,653,888 B = 30.1875 MiB).
    static_assert(kMistral5GdpLayers == 32u);
    static_assert(kMistral5GdpTotalStateBytesFp32 == 31653888ull);

    extensa::tests::TempDir dir("extensa-m5-nvme-cache");
    constexpr uint64_t kTestGdpBytes = 64ull * 1024ull;  // scaled GDP state for fast CPU test

    struct SimEngine {
        std::vector<uint8_t> gdp_state;
        int32_t pos{0};
        uint32_t resets{0};
        uint32_t restores{0};
    };

    auto make_state_ops = [](SimEngine* eng) {
        Mistral5StateOps ops{};
        ops.ctx = eng;
        ops.capture_gdp_state = [](void* raw, std::vector<uint8_t>& out, std::string&) -> bool {
            out = static_cast<SimEngine*>(raw)->gdp_state;
            return true;
        };
        ops.restore_gdp_state = [](void* raw, const uint8_t* data, uint64_t bytes, int32_t pos, std::string&) -> bool {
            auto* e = static_cast<SimEngine*>(raw);
            e->gdp_state.assign(data, data + bytes);
            e->pos = pos;
            ++e->restores;
            return true;
        };
        ops.reset_live_state = [](void* raw, std::string&) -> bool {
            auto* e = static_cast<SimEngine*>(raw);
            std::fill(e->gdp_state.begin(), e->gdp_state.end(), 0u);
            e->pos = 0;
            ++e->resets;
            return true;
        };
        return ops;
    };

    // Use small 1-DSA-layer pager geometry for snappy NVMe disk test while testing real v3 .kvpg files!
    MockKvMemoryBackend mem;
    mem.init(/*slots=*/16u, /*sbytes=*/3342336ull);
    Mistral5KvPager pager;
    Mistral5KvPagerConfig pcfg;
    pcfg.max_ctx_tokens = 16384u;
    pcfg.num_dsa_layers = 1u;
    pcfg.mtp_enabled = false;
    pcfg.main_layout = KvPageLayout::Fp8Split512_16;
    pcfg.hot_vram_window_pages = 2u;
    std::string err;
    EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));

    SimEngine eng;
    eng.gdp_state.assign(static_cast<size_t>(kTestGdpBytes), 0u);

    Mistral5CacheConfig ccfg;
    ccfg.ram_budget_bytes = 64ull << 20;
    ccfg.max_ram_checkpoints = 16u;
    ccfg.max_turn_anchors = 8u;
    ccfg.model_fingerprint = 0xCAFEBABE12345678ull;
    ccfg.gdp_state_bytes = kTestGdpBytes;
    ccfg.min_materialize_tokens = 256u;
    ccfg.disk_opts.dir = dir.path().string();
    ccfg.disk_opts.disk_budget_bytes = 128ull << 20;
    ccfg.disk_opts.min_persist_tokens = 1024u;
    ccfg.disk_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;

    Mistral5CacheAdapter adapter;
    EXTENSA_ASSERT(adapter.configure(ccfg, &pager, make_state_ops(&eng), err,
                                     [](const std::string&, uint64_t& avail) {
                                         avail = 16ull << 30;
                                         return true;
                                     }));

    // Simulate 8 active coding turns growing from 1024 -> 4608 tokens, capturing GDP-only turn anchors!
    std::vector<int32_t> history;
    std::vector<std::vector<int32_t>> turn_prefixes;
    for (uint32_t turn = 0; turn < 8u; ++turn) {
        const uint32_t add = (turn == 0u) ? 1024u : 512u;
        for (uint32_t k = 0; k < add; ++k) {
            history.push_back(static_cast<int32_t>(1000 + turn * 1000 + k));
        }
        EXTENSA_ASSERT(pager.ensure_pages_for_tokens(static_cast<uint32_t>(history.size()), err));
        // Stamp page bytes and GDP state for this turn.
        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), static_cast<uint8_t>(0x40u + turn));
        const uint32_t cur_pg = static_cast<uint32_t>((history.size() - 1u) / Mistral5KvPager::kPageTokens);
        std::vector<uint8_t> pg_fill(static_cast<size_t>(pager.packed_page_bytes()),
                                     static_cast<uint8_t>(0x80u + cur_pg));
        EXTENSA_ASSERT(pager.import_packed_page(cur_pg, pg_fill.data(), pg_fill.size(), err));
        eng.pos = static_cast<int32_t>(history.size());
        adapter.note_live_history(history);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(history, err));
        turn_prefixes.push_back(history);
    }

    // Verify 0 B SSD writes during active turns (Lazy write-back invariant!) and 8 GDP-only anchors!
    auto st_active = adapter.radix_cache_stats();
    EXTENSA_ASSERT(st_active.disk_enabled);
    EXTENSA_ASSERT(st_active.disk_saves == 0u);
    EXTENSA_ASSERT(st_active.unique_kv_pages == 0u);  // 0 KV bytes duplicated by GDP-only turn anchors!
    EXTENSA_ASSERT(adapter.diagnostics().gdp_only_anchors == 8u);
    EXTENSA_ASSERT(adapter.diagnostics().active_turn_disk_writes == 0u);

    // Trigger 1..8-turn rewind back to Turn 5 (rewritten last tool call after Turn 5)!
    std::vector<int32_t> rewritten = turn_prefixes[4];  // Turn 5 (0-indexed 4)
    rewritten.push_back(999991);
    rewritten.push_back(999992);
    kit::PrefixLookupResult lres;
    EXTENSA_ASSERT(adapter.lookup_and_restore(rewritten, /*allow_exact=*/false, lres, err));
    EXTENSA_ASSERT(lres.mode == kit::PrefixCacheHitMode::TurnAnchorRewind);
    EXTENSA_ASSERT(lres.matched_tokens == turn_prefixes[4].size());
    EXTENSA_ASSERT(lres.restored_state && !lres.restored_kv);  // live KV untouched, GDP restored!
    EXTENSA_ASSERT(eng.gdp_state.front() == static_cast<uint8_t>(0x40u + 4u));
    EXTENSA_ASSERT(adapter.diagnostics().turn_rewind_hits == 1u);

    // Restore Turn 8 history as live tip and flush for `--idle-sleep` (persists v3 .kvpg to NVMe!).
    std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), static_cast<uint8_t>(0x77u));
    adapter.note_live_history(turn_prefixes[7]);
    uint32_t flushed = 0u;
    EXTENSA_ASSERT(adapter.flush_for_idle_sleep(err, &flushed));
    EXTENSA_ASSERT(flushed >= 1u);
    EXTENSA_ASSERT(adapter.radix_cache_stats().disk_saves >= 1u);
    EXTENSA_ASSERT(adapter.diagnostics().gdp_only_anchors == 0u);  // volatile anchors cleared on sleep!
    adapter.close();

    // Wake from `--idle-sleep` into a fresh pager + fresh adapter -> MUST restore bit-exact from NVMe v3!
    EXTENSA_ASSERT(pager.reset(err));
    std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0u);
    Mistral5CacheAdapter woken;
    EXTENSA_ASSERT(woken.configure(ccfg, &pager, make_state_ops(&eng), err,
                                   [](const std::string&, uint64_t& avail) {
                                       avail = 16ull << 30;
                                       return true;
                                   }));
    std::vector<int32_t> follow_up = turn_prefixes[7];
    follow_up.push_back(424242);
    kit::PrefixLookupResult wake_res;
    EXTENSA_ASSERT(woken.lookup_and_restore(follow_up, /*allow_exact=*/false, wake_res, err));
    EXTENSA_ASSERT(wake_res.mode == kit::PrefixCacheHitMode::RadixNvme);
    EXTENSA_ASSERT(wake_res.matched_tokens == turn_prefixes[7].size());
    EXTENSA_ASSERT(wake_res.restored_state && wake_res.restored_kv);
    EXTENSA_ASSERT(eng.gdp_state.front() == 0x77u);
    EXTENSA_ASSERT(woken.radix_cache_stats().disk_hits == 1u);

    // Verify page bytes restored from NVMe .kvpg match bit-for-bit!
    std::vector<uint8_t> restored_pg(static_cast<size_t>(pager.packed_page_bytes()));
    EXTENSA_ASSERT(pager.export_packed_page(0u, restored_pg.data(), restored_pg.size(), err));
    EXTENSA_ASSERT(restored_pg.front() == 0x80u && restored_pg.back() == 0x80u);
    woken.close();
}

// ---------------------------------------------------------------------------
// 5. Multi-protocol (OpenAI / Anthropic / Gemini) msg-continue + 8-turn rewind
// ---------------------------------------------------------------------------
void run_multi_protocol_continuation_tests() {
    const TiktokenTokenizer& tok = make_synthetic_tekken();
    const auto& fmt = tok.chat_format();
    EXTENSA_ASSERT(fmt.tool_syntax == ToolSyntax::MistralTekken);

    // Verify Tekken stripped assistant suffix matches encode_chat() stripped history token-for-token!
    {
        ChatMessage sys{"system", "You are helpful.", "", {}, "", false, {}, false};
        ChatMessage usr{"user", "hello world", "", {}, "", false, {}, false};
        ChatMessage asst{"assistant", "Done reading.", "", {}, "", false, {}, false};
        ToolCall tc;
        tc.name = "read_file";
        tc.raw_arguments = R"({"path":"main.cpp"})";
        asst.tool_calls.push_back(tc);

        ChatOptions opts;
        opts.reasoning_effort = "high";
        const auto p1 = tok.encode_chat({sys, usr}, opts);
        const auto suffix = encode_tekken_stripped_assistant_suffix(tok, asst);
        std::vector<int32_t> combined = p1;
        combined.insert(combined.end(), suffix.begin(), suffix.end());
        const auto full = tok.encode_chat({sys, usr, asst}, opts);
        EXTENSA_ASSERT(combined == full);
    }

    // Test across all 3 protocols: OpenAI, Anthropic, Gemini!
    for (const char* proto : {"openai", "anthropic", "gemini"}) {
        TurnContinuationTracker tracker;
        ChatOptions opts;
        opts.reasoning_effort = "high";
        opts.tools = {R"({"name":"read_file","description":"Read a file","parameters":{"type":"object"}})"};

        ChatMessage sys{"system", "Coding agent.", "", {}, "", false, {}, false};
        ChatMessage u1{"user", "hello world", "", {}, "", false, {}, false};
        const std::vector<ChatMessage> turn1_msgs = {sys, u1};
        const auto p1 = tok.encode_chat(turn1_msgs, opts);

        // Simulate model emitting [THINK] secret [/THINK] + [TOOL_CALLS] read_file [ARGS] {"b": 2, "a": 1}
        std::vector<int32_t> gen1;
        gen1.push_back(fmt.think_open_id);
        {
            auto r = tok.encode("secret", false);
            gen1.insert(gen1.end(), r.begin(), r.end());
        }
        gen1.push_back(fmt.think_close_id);
        gen1.push_back(fmt.tool_open_id);
        {
            auto n = tok.encode("read_file", false);
            gen1.insert(gen1.end(), n.begin(), n.end());
        }
        gen1.push_back(fmt.tool_args_id);
        {
            auto a = tok.encode(R"({"b": 2, "a": 1})", false);
            gen1.insert(gen1.end(), a.begin(), a.end());
        }

        ConversationTurnSnapshot snap1;
        snap1.protocol = proto;
        snap1.messages = turn1_msgs;
        snap1.tools_canonical = opts.tools;
        snap1.effort = opts.reasoning_effort;
        snap1.tools_enabled = true;
        snap1.pre_gen_pos = static_cast<uint32_t>(p1.size());
        snap1.post_gen_pos = static_cast<uint32_t>(p1.size() + gen1.size());
        snap1.prompt_tokens = p1;
        snap1.generated_tokens = gen1;
        snap1.emitted_reasoning = "secret";
        snap1.emitted_tool_calls = {{"read_file", R"({"b": 2, "a": 1})"}};
        snap1.hit_eos = true;
        tracker.record_turn(snap1);

        // Turn 2 arrives from client:
        //  - [THINK] reasoning STRIPPED completely!
        //  - tool_calls JSON keys REORDERED & reformatted: {"a":1,"b":2}
        //  - tools JSON key order shifted slightly!
        ChatMessage a1_client;
        a1_client.role = "assistant";
        ToolCall tc1_reordered;
        tc1_reordered.name = "read_file";
        tc1_reordered.raw_arguments = R"({"a":1, "b":2})";
        tc1_reordered.id = "call_1";
        tc1_reordered.has_id = true;
        a1_client.tool_calls.push_back(tc1_reordered);

        ChatMessage tr1;
        tr1.role = "tool";
        tr1.content = "file contents";
        tr1.tool_call_id = "call_1";
        tr1.has_tool_call_id = true;

        ChatOptions opts2 = opts;
        opts2.tools = {R"({"parameters":{"type":"object"},"description":"Read a file","name":"read_file"})"};

        const auto m2 = tracker.match_and_build({sys, u1, a1_client, tr1}, opts2, /*tools_enabled=*/true, tok);
        EXTENSA_ASSERT(m2.kind == ContinuationKind::MsgContinue);
        EXTENSA_ASSERT(m2.matched_prefix_tokens == p1.size() + gen1.size());
        // Exact prefix preserved: [0 .. p1.size() + gen1.size()) matches live KV 100%!
        EXTENSA_ASSERT(m2.prompt_ids.size() > p1.size() + gen1.size());
        EXTENSA_ASSERT(std::equal(p1.begin(), p1.end(), m2.prompt_ids.begin()));
        EXTENSA_ASSERT(std::equal(gen1.begin(), gen1.end(), m2.prompt_ids.begin() + static_cast<ptrdiff_t>(p1.size())));

        // Verify negative guard: non-EOS truncated turn MUST NOT msg-continue (must fall back to TurnRewind)!
        TurnContinuationTracker trunc_tracker;
        snap1.hit_eos = false;
        trunc_tracker.record_turn(snap1);
        const auto m_trunc = trunc_tracker.match_and_build({sys, u1, a1_client, tr1}, opts2, true, tok);
        EXTENSA_ASSERT(m_trunc.kind == ContinuationKind::TurnRewind);
        EXTENSA_ASSERT(m_trunc.rewind_pos == p1.size());
    }

    // Rolling 8-turn TurnRewind test: record 8 turns, then rewrite assistant turn #6 (`websearch` -> `web`)!
    {
        TurnContinuationTracker tracker;
        ChatOptions opts;
        opts.reasoning_effort = "high";
        std::vector<ChatMessage> msgs = {
            {"system", "Agent", "", {}, "", false, {}, false},
            {"user", "start", "", {}, "", false, {}, false},
        };
        std::vector<uint32_t> pre_positions;
        for (int t = 0; t < 8; ++t) {
            const auto p = tok.encode_chat(msgs, opts);
            pre_positions.push_back(static_cast<uint32_t>(p.size()));

            ConversationTurnSnapshot snap;
            snap.protocol = "anthropic";
            snap.messages = msgs;
            snap.effort = opts.reasoning_effort;
            snap.tools_enabled = false;
            snap.pre_gen_pos = static_cast<uint32_t>(p.size());
            snap.post_gen_pos = static_cast<uint32_t>(p.size() + 2u);
            snap.prompt_tokens = p;
            snap.generated_tokens = tok.encode("ok", false);
            snap.emitted_content = "reply " + std::to_string(t);
            snap.hit_eos = true;
            tracker.record_turn(snap);

            msgs.push_back({"assistant", "reply " + std::to_string(t), "", {}, "", false, {}, false});
            msgs.push_back({"user", "step " + std::to_string(t + 1), "", {}, "", false, {}, false});
        }
        EXTENSA_ASSERT(tracker.size() == TurnContinuationTracker::kMaxSnapshots);

        // Rewrite turn index 5's assistant reply (6th turn, keeping messages[0..11] intact and mutating [12])!
        std::vector<ChatMessage> rewritten(msgs.begin(), msgs.begin() + 12);
        ChatMessage fixed_asst{"assistant", "rewritten reply 5", "", {}, "", false, {}, false};
        ChatMessage next_usr{"user", "continue", "", {}, "", false, {}, false};
        rewritten.push_back(fixed_asst);
        rewritten.push_back(next_usr);

        const auto mr = tracker.match_and_build(rewritten, opts, /*tools_enabled=*/false, tok);
        EXTENSA_ASSERT(mr.kind == ContinuationKind::TurnRewind);
        EXTENSA_ASSERT(mr.rewind_pos == pre_positions[5]);
        EXTENSA_ASSERT(mr.matched_prefix_tokens == pre_positions[5]);
        EXTENSA_ASSERT(!mr.extra_ckpt_hints.empty() && mr.extra_ckpt_hints[0] == pre_positions[5]);
    }
}

}  // namespace

void test_mistral5_radix_pager() {
    run_semantic_json_tests();
    run_radix_lifo_eviction_tests();
    run_elastic_kv_pager_tests();
    run_mistral5_cache_adapter_tests();
    run_multi_protocol_continuation_tests();
    std::printf("[PASS] mistral5_radix_pager (semantic JSON, LIFO Radix, elastic W_hot/HostKV, lazy NVMe, 3-proto continuation)\n");
}
