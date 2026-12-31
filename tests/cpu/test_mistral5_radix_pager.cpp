#include "extensa/core/assert.hpp"
#include "extensa/core/disk_prefix_cache.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/kit/moe_cache.hpp"
#include "extensa/kit/prefix_cache_coordinator.hpp"
#include "extensa/models/mistral5/engine.hpp"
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
#include <filesystem>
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

const TiktokenTokenizer& make_synthetic_qwen4() {
    static TiktokenTokenizer tok;
    static const bool ok = [] {
        extensa::tests::TempDir dir("extensa-q4-radix-tok");
        std::string model;
        for (int i = 0; i < 256; ++i) {
            model += b64_encode(std::string(1, static_cast<char>(i))) + " " + std::to_string(i) + "\n";
        }
        model += b64_encode("he") + " 256\n";
        std::ofstream(dir.path() / "tiktoken.model", std::ios::binary) << model;
        std::ofstream(dir.path() / "tokenizer_config.json", std::ios::binary)
            << R"({"added_tokens_decoder": {
                "248044": {"content": "<|endoftext|>"}, "248045": {"content": "<|im_start|>"},
                "248046": {"content": "<|im_end|>"}, "248058": {"content": "<tool_call>"},
                "248059": {"content": "</tool_call>"}, "248068": {"content": "<think>"},
                "248069": {"content": "</think>"}}})";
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
    uint64_t h2d_copies{0u};
    uint64_t d2h_copies{0u};
    uint64_t fail_h2d_on_call{0u};  // 1-indexed fault injection (0 = disabled)

    void init(uint32_t slots, uint64_t sbytes) {
        total_slots = slots;
        slot_bytes = sbytes;
        carved_slots = 0u;
        h2d_copies = 0u;
        d2h_copies = 0u;
        fail_h2d_on_call = 0u;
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
        m.copy_h2d = [](void* raw, void* dst_dev, const void* src_host, uint64_t bytes, std::string& err) -> bool {
            auto* self = static_cast<MockKvMemoryBackend*>(raw);
            ++self->h2d_copies;
            if (self->fail_h2d_on_call > 0u && self->h2d_copies == self->fail_h2d_on_call) {
                err = "injected h2d failure";
                return false;
            }
            if (bytes > 0u) std::memcpy(dst_dev, src_host, static_cast<size_t>(bytes));
            return true;
        };
        m.copy_d2h = [](void* raw, void* dst_host, const void* src_dev, uint64_t bytes, std::string&) -> bool {
            auto* self = static_cast<MockKvMemoryBackend*>(raw);
            ++self->d2h_copies;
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

        // Grow to 16 pages: pages 1..7 (real data) evict D2H, uninitialized page 8 goes directly to HostMapped
        // (0 wasted D2H), while sink page 0 + newest 7 (pages 9..15) stay hot in VRAM for BOTH main & MTP KV!
        EXTENSA_ASSERT(pager.ensure_pages(16u, err));
        auto st16 = pager.stats();
        EXTENSA_ASSERT(st16.allocated_pages == 16u);
        EXTENSA_ASSERT(st16.vram_kv_pages == 8u);   // strictly capped at W_hot!
        EXTENSA_ASSERT(st16.host_kv_pages == 8u);   // pages 1..8 in host-mapped RAM!
        EXTENSA_ASSERT(st16.host_evictions == 7u);  // only real pages 1..7 evicted D2H (not uninit page 8!)
        EXTENSA_ASSERT(st16.vram_idx_pages == 16u); // 100% of Indexer K stays in VRAM!
        EXTENSA_ASSERT(st16.vram_mtp_kv_pages == 8u && st16.host_mtp_kv_pages == 8u);
        EXTENSA_ASSERT(pager.any_host_kv_page());
        EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);  // sink page 0 preserved!
        EXTENSA_ASSERT(pager.mtp_kv_residence(0u) == KvPageResidence::Vram);
        for (uint32_t p = 1u; p <= 8u; ++p) {
            EXTENSA_ASSERT(pager.main_kv_residence(p) == KvPageResidence::HostMapped);
            EXTENSA_ASSERT(pager.mtp_kv_residence(p) == KvPageResidence::HostMapped);
            EXTENSA_ASSERT(pager.main_idx_residence(p) == KvPageResidence::Vram);
        }
        for (uint32_t p = 9u; p < 16u; ++p) {
            EXTENSA_ASSERT(pager.main_kv_residence(p) == KvPageResidence::Vram);
            EXTENSA_ASSERT(pager.mtp_kv_residence(p) == KvPageResidence::Vram);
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

        // P2 #11: shed_one_vram_kv_page_to_host() shrinks active hot_vram_window() so subsequent growth stays capped!
        bool shed_ok = false;
        EXTENSA_ASSERT(pager.shed_one_vram_kv_page_to_host(shed_ok, err) && shed_ok);
        EXTENSA_ASSERT(pager.hot_vram_window() == 7u);
        EXTENSA_ASSERT(pager.stats().vram_kv_pages == 7u);
        EXTENSA_ASSERT(pager.ensure_pages(17u, err));
        EXTENSA_ASSERT(pager.stats().vram_kv_pages == 7u && pager.hot_vram_window() == 7u);

        // Verify reset() reclaims 100% of carved expert slots and restores hot_vram_window()!
        EXTENSA_ASSERT(pager.reset(err));
        EXTENSA_ASSERT(real_geom.carved_slots == 0u);
        EXTENSA_ASSERT(pager.allocated_pages() == 0u);
        EXTENSA_ASSERT(pager.hot_vram_window() == 8u);
        EXTENSA_ASSERT(!pager.any_host_kv_page());

        // P2 #10: Bulk ensure_pages(16) from empty (e.g. NVMe/RAM restore) performs ZERO D2H copies!
        real_geom.d2h_copies = 0u;
        EXTENSA_ASSERT(pager.ensure_pages(16u, err));
        EXTENSA_ASSERT(real_geom.d2h_copies == 0u);
        EXTENSA_ASSERT(pager.stats().vram_kv_pages == 8u && pager.stats().host_kv_pages == 8u);
        EXTENSA_ASSERT(pager.stats().vram_mtp_kv_pages == 8u && pager.stats().host_mtp_kv_pages == 8u);
        EXTENSA_ASSERT(pager.main_kv_residence(0u) == KvPageResidence::Vram);
        EXTENSA_ASSERT(pager.main_kv_residence(1u) == KvPageResidence::HostMapped);
        EXTENSA_ASSERT(pager.main_kv_residence(15u) == KvPageResidence::Vram);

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
    // P2 #13b: rewinding to Turn 5 drops deeper dead-branch anchors (Turns 6..8) so top-3 fresh set stays clean!
    EXTENSA_ASSERT(adapter.diagnostics().gdp_only_anchors == 5u);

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


// ---------------------------------------------------------------------------
// 6. Targeted Red-Team Regression Tests (P0 #1, P1 #2/#3/#5/#6/#7/#8/#9, P2 #11/#12/#13)
// ---------------------------------------------------------------------------
void run_redteam_regression_tests() {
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

    // --- P0 #1: Tight-RAM restore must NOT use-after-free or evict `ram_best` during outgoing materialization ---
    {
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/16u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 8192u;
        pcfg.num_dsa_layers = 1u;
        pcfg.mtp_enabled = false;
        pcfg.main_layout = KvPageLayout::Fp8Split512_16;
        pcfg.hot_vram_window_pages = 4u;
        std::string err;
        EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));

        constexpr uint64_t kGdp = 64ull * 1024ull;
        const uint64_t pg_bytes = pager.packed_page_bytes(false);  // 660 KiB
        // Budget fits ONE 2-page branch (~1.4 MiB) cleanly, but NOT TWO 2-page branches (~2.8 MiB)!
        const uint64_t tight_ram_cap = 2ull * pg_bytes + kGdp + (256ull << 10);
        EXTENSA_ASSERT(tight_ram_cap < 4ull * pg_bytes);

        SimEngine eng;
        eng.gdp_state.assign(static_cast<size_t>(kGdp), 0u);

        Mistral5CacheConfig ccfg;
        ccfg.ram_budget_bytes = tight_ram_cap;
        ccfg.max_ram_checkpoints = 8u;
        ccfg.max_turn_anchors = 4u;
        ccfg.gdp_state_bytes = kGdp;
        ccfg.min_materialize_tokens = 256u;

        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager, make_state_ops(&eng), err));

        // Materialize Branch A (2,048 tokens) into RAM.
        std::vector<int32_t> branch_a(2048u);
        std::iota(branch_a.begin(), branch_a.end(), 10000);
        EXTENSA_ASSERT(pager.ensure_pages(2u, err));
        std::vector<uint8_t> pg_a0(static_cast<size_t>(pg_bytes), 0xA1u);
        std::vector<uint8_t> pg_a1(static_cast<size_t>(pg_bytes), 0xA2u);
        EXTENSA_ASSERT(pager.import_packed_page(0u, pg_a0.data(), pg_bytes, err));
        EXTENSA_ASSERT(pager.import_packed_page(1u, pg_a1.data(), pg_bytes, err));
        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0xAAu);
        EXTENSA_ASSERT(adapter.capture_checkpoint(branch_a, CheckpointPinRole::Normal, err));

        // Move live engine onto diverging Branch B (2,048 tokens, NOT yet materialized).
        std::vector<int32_t> branch_b(2048u);
        std::iota(branch_b.begin(), branch_b.end(), 50000);
        std::vector<uint8_t> pg_b0(static_cast<size_t>(pg_bytes), 0xB1u);
        std::vector<uint8_t> pg_b1(static_cast<size_t>(pg_bytes), 0xB2u);
        EXTENSA_ASSERT(pager.import_packed_page(0u, pg_b0.data(), pg_bytes, err));
        EXTENSA_ASSERT(pager.import_packed_page(1u, pg_b1.data(), pg_bytes, err));
        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0xBBu);
        adapter.note_live_history(branch_b);

        // Request matching Branch A triggers outgoing materialization of Branch B before restoring Branch A.
        // Branch A (`ram_best`) MUST stay protected & alive (no UAF, no eviction of restore target!).
        std::vector<int32_t> probe_a = branch_a;
        probe_a.push_back(999999);
        kit::PrefixLookupResult lres;
        EXTENSA_ASSERT(adapter.lookup_and_restore(probe_a, /*allow_exact=*/false, lres, err, {},
                                                  /*materialize_outgoing_on_diverge=*/true));
        EXTENSA_ASSERT(lres.mode == kit::PrefixCacheHitMode::RadixRam);
        EXTENSA_ASSERT(lres.matched_tokens == 2048u);
        EXTENSA_ASSERT(eng.gdp_state.front() == 0xAAu && eng.gdp_state.back() == 0xAAu);
        std::vector<uint8_t> rb(static_cast<size_t>(pg_bytes));
        EXTENSA_ASSERT(pager.export_packed_page(0u, rb.data(), pg_bytes, err));
        EXTENSA_ASSERT(rb.front() == 0xA1u && rb.back() == 0xA1u);
        EXTENSA_ASSERT(pager.export_packed_page(1u, rb.data(), pg_bytes, err));
        EXTENSA_ASSERT(rb.front() == 0xA2u && rb.back() == 0xA2u);

        // Branch A must still be resident in RAM (not evicted during its own restore).
        adapter.invalidate_live_kv();
        kit::PrefixLookupResult lres2;
        EXTENSA_ASSERT(adapter.lookup_and_restore(probe_a, /*allow_exact=*/false, lres2, err, {}, false));
        EXTENSA_ASSERT(lres2.mode == kit::PrefixCacheHitMode::RadixRam && lres2.matched_tokens == 2048u);
        adapter.close();
    }

    // --- P1 #2: Materialized leaf with descendant GDP anchor stays protected (not Tier 0) & spills to NVMe ---
    {
        // (a) Direct eviction-tier & victim_is_leaf check.
        RadixPrefixCache cache;
        auto mk = [&](std::vector<int32_t> toks, CheckpointPinRole role, bool state_only) {
            auto cp = std::make_unique<PrefixCheckpoint>();
            cp->tokens = std::move(toks);
            cp->pos = static_cast<int32_t>(cp->tokens.size());
            cp->state_bytes.assign(1024u, 0x33u);
            cp->state_only_live_kv = state_only;
            cp->live_kv_epoch = 1u;
            cp->pin_role = role;
            cp->last_used_seq = cache.next_lru();
            return cp;
        };
        const std::vector<int32_t> t_root = {1, 2};
        const std::vector<int32_t> t_cold = {1, 2, 99};          // older cold leaf (Tier 1)
        const std::vector<int32_t> t_mid = {1, 2, 10};           // superseded middle chain node (Tier 0)
        const std::vector<int32_t> t_leaf_gdp = {1, 2, 10, 20};  // materialized leaf with descendant GDP anchor
        const std::vector<int32_t> t_gdp = {1, 2, 10, 20, 30};   // state_only_live_kv TurnAnchor

        cache.insert(mk(t_root, CheckpointPinRole::Root, false));
        cache.insert(mk(t_cold, CheckpointPinRole::Normal, false));
        cache.insert(mk(t_mid, CheckpointPinRole::Normal, false));
        cache.insert(mk(t_leaf_gdp, CheckpointPinRole::Normal, false));
        cache.insert(mk(t_gdp, CheckpointPinRole::TurnAnchor, true));

        std::vector<std::pair<std::vector<int32_t>, bool>> evicted;
        auto on_ev = [&](const PrefixCheckpoint& cp, bool is_leaf) { evicted.emplace_back(cp.tokens, is_leaf); };

        // Evict 5 -> 4: t_mid (Tier 0) must go first with is_leaf=false; t_leaf_gdp stays protected!
        EXTENSA_ASSERT(cache.evict_to_budget(4u, 64ull << 20, nullptr, on_ev));
        EXTENSA_ASSERT(evicted.size() == 1u && evicted[0].first == t_mid && evicted[0].second == false);
        EXTENSA_ASSERT(cache.find_exact(t_leaf_gdp) != nullptr);

        // Evict 4 -> 3: older t_cold (Tier 1) goes next; newer t_leaf_gdp STILL stays protected!
        EXTENSA_ASSERT(cache.evict_to_budget(3u, 64ull << 20, nullptr, on_ev));
        EXTENSA_ASSERT(evicted.size() == 2u && evicted[1].first == t_cold && evicted[1].second == true);
        EXTENSA_ASSERT(cache.find_exact(t_leaf_gdp) != nullptr);

        // Evict 3 -> 2: t_leaf_gdp finally evicts with is_leaf=true so NVMe spill fires!
        EXTENSA_ASSERT(cache.evict_to_budget(2u, 64ull << 20, nullptr, on_ev));
        EXTENSA_ASSERT(evicted.size() == 3u && evicted[2].first == t_leaf_gdp && evicted[2].second == true);

        // (b) End-to-end NVMe spill when materialized leaf with descendant GDP anchor is evicted.
        extensa::tests::TempDir dir("extensa-m5-p1-2-spill");
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/16u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 8192u;
        pcfg.num_dsa_layers = 1u;
        pcfg.mtp_enabled = false;
        pcfg.hot_vram_window_pages = 2u;
        std::string err;
        EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));

        constexpr uint64_t kGdp = 32ull * 1024ull;
        const uint64_t pg_bytes = pager.packed_page_bytes(false);
        SimEngine eng;
        eng.gdp_state.assign(static_cast<size_t>(kGdp), 0x51u);

        Mistral5CacheConfig ccfg;
        // Budget fits 1 materialized 1-page leaf + 1 GDP anchor, NOT 2 materialized leaves.
        ccfg.ram_budget_bytes = pg_bytes + 3ull * kGdp + (128ull << 10);
        ccfg.max_ram_checkpoints = 8u;
        ccfg.max_turn_anchors = 4u;
        ccfg.model_fingerprint = 0x22222222ull;
        ccfg.gdp_state_bytes = kGdp;
        ccfg.disk_opts.dir = dir.path().string();
        ccfg.disk_opts.disk_budget_bytes = 64ull << 20;
        ccfg.disk_opts.min_persist_tokens = 1024u;
        ccfg.disk_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;

        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager, make_state_ops(&eng), err,
                                         [](const std::string&, uint64_t& avail) {
                                             avail = 16ull << 30;
                                             return true;
                                         }));
        std::vector<int32_t> leaf1(1024u);
        std::iota(leaf1.begin(), leaf1.end(), 100);
        EXTENSA_ASSERT(pager.ensure_pages(2u, err));
        std::vector<uint8_t> pg0(static_cast<size_t>(pg_bytes), 0x61u);
        EXTENSA_ASSERT(pager.import_packed_page(0u, pg0.data(), pg_bytes, err));
        EXTENSA_ASSERT(adapter.capture_checkpoint(leaf1, CheckpointPinRole::Normal, err));

        // Capture a descendant state_only_live_kv GDP anchor beneath leaf1!
        std::vector<int32_t> anchor1 = leaf1;
        for (int i = 0; i < 128; ++i) anchor1.push_back(5000 + i);
        adapter.note_live_history(anchor1);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(anchor1, err));
        EXTENSA_ASSERT(adapter.radix_cache_stats().disk_saves == 0u);

        // Insert diverging leaf2 -> forces eviction of leaf1, which MUST spill to NVMe!
        std::vector<int32_t> leaf2(1024u);
        std::iota(leaf2.begin(), leaf2.end(), 90000);
        EXTENSA_ASSERT(adapter.capture_checkpoint(leaf2, CheckpointPinRole::Normal, err));
        EXTENSA_ASSERT(adapter.radix_cache_stats().disk_saves >= 1u);

        // Confirm leaf1 restores from NVMe!
        adapter.invalidate_live_kv();
        std::vector<int32_t> probe1 = leaf1;
        probe1.push_back(777);
        kit::PrefixLookupResult lres;
        EXTENSA_ASSERT(adapter.lookup_and_restore(probe1, false, lres, err, {}, false));
        EXTENSA_ASSERT(lres.mode == kit::PrefixCacheHitMode::RadixNvme && lres.matched_tokens == 1024u);
        adapter.close();
    }

    // --- P1 #3: 9th turn anchor evicts oldest anchor BEFORE reserve_transaction() -> 0 SSD spills ---
    {
        extensa::tests::TempDir dir("extensa-m5-p1-3-turn9");
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/16u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 16384u;
        pcfg.num_dsa_layers = 1u;
        pcfg.mtp_enabled = false;
        pcfg.hot_vram_window_pages = 4u;
        std::string err;
        EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));

        constexpr uint64_t kGdp = 64ull * 1024ull;
        const uint64_t pg_bytes = pager.packed_page_bytes(false);
        SimEngine eng;
        eng.gdp_state.assign(static_cast<size_t>(kGdp), 0x44u);

        // Tight budget: fits 1 materialized 1-page leaf + 8 GDP anchors (sum tokens <= 8800*4 = 35,200 B),
        // NOT 1 leaf + 9 GDP anchors (9 * 64 KiB + 36,000 B)!
        const uint64_t leaf_total = pg_bytes + kGdp + 4096ull;
        const uint64_t budget = leaf_total + 8ull * kGdp + 48000ull;
        EXTENSA_ASSERT(budget < leaf_total + 9ull * kGdp + 36000ull);

        Mistral5CacheConfig ccfg;
        ccfg.ram_budget_bytes = budget;
        ccfg.max_ram_checkpoints = 8u;
        ccfg.max_turn_anchors = 8u;
        ccfg.model_fingerprint = 0x33333333ull;
        ccfg.gdp_state_bytes = kGdp;
        ccfg.disk_opts.dir = dir.path().string();
        ccfg.disk_opts.disk_budget_bytes = 64ull << 20;
        ccfg.disk_opts.min_persist_tokens = 1024u;
        ccfg.disk_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;

        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager, make_state_ops(&eng), err,
                                         [](const std::string&, uint64_t& avail) {
                                             avail = 16ull << 30;
                                             return true;
                                         }));
        EXTENSA_ASSERT(pager.ensure_pages(3u, err));

        // Capture a materialized leaf on a separate branch.
        std::vector<int32_t> mat_leaf(1024u);
        std::iota(mat_leaf.begin(), mat_leaf.end(), 10000);
        EXTENSA_ASSERT(adapter.capture_checkpoint(mat_leaf, CheckpointPinRole::Normal, err));

        // Capture 9 consecutive turn anchors on the active session.
        std::vector<int32_t> hist;
        for (int turn = 0; turn < 9; ++turn) {
            for (int k = 0; k < 200; ++k) hist.push_back(1000 + turn * 200 + k);
            adapter.note_live_history(hist);
            EXTENSA_ASSERT(adapter.capture_turn_anchor(hist, err));
        }

        // 9th turn anchor MUST drop oldest turn anchor first -> ZERO SSD spills, leaf still in RAM!
        EXTENSA_ASSERT(adapter.diagnostics().gdp_only_anchors == 8u);
        EXTENSA_ASSERT(adapter.radix_cache_stats().disk_saves == 0u);
        EXTENSA_ASSERT(adapter.diagnostics().active_turn_disk_writes == 0u);

        std::vector<int32_t> probe_leaf = mat_leaf;
        probe_leaf.push_back(42);
        kit::PrefixLookupResult lres;
        EXTENSA_ASSERT(adapter.lookup_and_restore(probe_leaf, false, lres, err, {}, false));
        EXTENSA_ASSERT(lres.mode == kit::PrefixCacheHitMode::RadixRam && lres.matched_tokens == 1024u);
        adapter.close();
    }

    // --- P1 #5: include_mtp_in_pages=false must strip MTP from packed pages & match kv_mode ---
    {
        extensa::tests::TempDir dir("extensa-m5-p1-5-nomtp");
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/24u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager_mtp;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 8192u;
        pcfg.num_dsa_layers = 1u;
        pcfg.mtp_enabled = true;
        pcfg.mtp_fp8_kv = false;
        pcfg.main_layout = KvPageLayout::Fp8Split512_16;
        pcfg.hot_vram_window_pages = 2u;
        std::string err;
        EXTENSA_ASSERT(pager_mtp.init(pcfg, mem.ops(), err));

        const uint64_t main_only_bytes = pager_mtp.main_kv_page_bytes() + pager_mtp.main_idx_page_bytes();
        const uint64_t with_mtp_bytes = main_only_bytes + pager_mtp.mtp_kv_page_bytes() + pager_mtp.mtp_idx_page_bytes();
        EXTENSA_ASSERT(pager_mtp.packed_page_bytes(/*include_mtp=*/false) == main_only_bytes);
        EXTENSA_ASSERT(pager_mtp.packed_page_bytes(/*include_mtp=*/true) == with_mtp_bytes);
        EXTENSA_ASSERT(main_only_bytes < with_mtp_bytes);

        constexpr uint64_t kGdp = 32ull * 1024ull;
        SimEngine eng;
        eng.gdp_state.assign(static_cast<size_t>(kGdp), 0x55u);

        Mistral5CacheConfig ccfg;
        ccfg.ram_budget_bytes = 32ull << 20;
        ccfg.model_fingerprint = 0x55555555ull;
        ccfg.gdp_state_bytes = kGdp;
        ccfg.include_mtp_in_pages = false;
        ccfg.disk_opts.dir = dir.path().string();
        ccfg.disk_opts.disk_budget_bytes = 64ull << 20;
        ccfg.disk_opts.min_persist_tokens = 1024u;
        ccfg.disk_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;

        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager_mtp, make_state_ops(&eng), err,
                                         [](const std::string&, uint64_t& avail) {
                                             avail = 16ull << 30;
                                             return true;
                                         }));
        EXTENSA_ASSERT((adapter.kv_mode() & 0x100u) == 0u);

        std::vector<int32_t> toks(1024u);
        std::iota(toks.begin(), toks.end(), 1);
        EXTENSA_ASSERT(pager_mtp.ensure_pages(1u, err));
        std::vector<uint8_t> pg_main(static_cast<size_t>(main_only_bytes), 0x7Au);
        EXTENSA_ASSERT(pager_mtp.import_packed_page(0u, pg_main.data(), main_only_bytes, err, /*include_mtp=*/false));
        adapter.note_live_history(toks);
        uint32_t flushed = 0u;
        EXTENSA_ASSERT(adapter.flush_for_idle_sleep(err, &flushed) && flushed == 1u);
        adapter.close();

        // Reload into a pager with mtp_enabled=false -> MUST match .ecpk header & restore bit-exact!
        MockKvMemoryBackend mem2;
        mem2.init(/*slots=*/16u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager_plain;
        Mistral5KvPagerConfig pcfg2 = pcfg;
        pcfg2.mtp_enabled = false;
        EXTENSA_ASSERT(pager_plain.init(pcfg2, mem2.ops(), err));

        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0u);
        Mistral5CacheAdapter woken;
        EXTENSA_ASSERT(woken.configure(ccfg, &pager_plain, make_state_ops(&eng), err,
                                       [](const std::string&, uint64_t& avail) {
                                           avail = 16ull << 30;
                                           return true;
                                       }));
        std::vector<int32_t> probe = toks;
        probe.push_back(999);
        kit::PrefixLookupResult lres;
        EXTENSA_ASSERT(woken.lookup_and_restore(probe, false, lres, err));
        EXTENSA_ASSERT(lres.mode == kit::PrefixCacheHitMode::RadixNvme && lres.matched_tokens == 1024u);
        EXTENSA_ASSERT(eng.gdp_state.front() == 0x55u);
        std::vector<uint8_t> rb(static_cast<size_t>(main_only_bytes));
        EXTENSA_ASSERT(pager_plain.export_packed_page(0u, rb.data(), main_only_bytes, err, /*include_mtp=*/false));
        EXTENSA_ASSERT(rb.front() == 0x7Au && rb.back() == 0x7Au);
        woken.close();
    }

    // --- P1 #6: Partial page alloc failure rollback (no leaked VRAM slabs or corrupted counters) ---
    {
        // (a) Fail at step 2 (d_kv_pages_ H2D update fails after step 1 main idx & main KV VRAM eviction).
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/32u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 8192u;
        pcfg.num_dsa_layers = 8u;
        pcfg.mtp_enabled = true;
        pcfg.hot_vram_window_pages = 2u;
        pcfg.allow_host_mapped_kv = true;
        pcfg.allow_host_mapped_mtp_kv = true;
        std::string err;
        EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));
        EXTENSA_ASSERT(pager.ensure_pages(2u, err));
        const auto st2 = pager.stats();

        // For page 2: H2D #1 = d_idx_pages_[2], H2D #2 = d_kv_pages_[1] (victim eviction), H2D #3 = d_kv_pages_[2].
        // Inject failure on H2D #3 (recycled VRAM ptr must NOT leak, and step 1 idx must roll back!).
        mem.fail_h2d_on_call = mem.h2d_copies + 3u;
        EXTENSA_ASSERT(!pager.ensure_pages(3u, err));
        mem.fail_h2d_on_call = 0u;
        const auto st_fail = pager.stats();
        EXTENSA_ASSERT(st_fail.allocated_pages == 2u);
        EXTENSA_ASSERT(st_fail.vram_idx_pages == st2.vram_idx_pages);
        EXTENSA_ASSERT(st_fail.vram_mtp_idx_pages == st2.vram_mtp_idx_pages);
        EXTENSA_ASSERT(st_fail.vram_mtp_kv_pages == st2.vram_mtp_kv_pages);
        EXTENSA_ASSERT(st_fail.vram_kv_pages + st_fail.host_kv_pages == 2u);
        EXTENSA_ASSERT(pager.main_idx_residence(2u) == KvPageResidence::Unallocated);
        EXTENSA_ASSERT(pager.main_kv_residence(2u) == KvPageResidence::Unallocated);
        EXTENSA_ASSERT(pager.mtp_kv_residence(2u) == KvPageResidence::Unallocated);

        // Retry page 2: must reuse rolled-back idx + recycled VRAM KV slabs with ZERO extra carved slots!
        const uint32_t carved_after_fail = mem.carved_slots;
        EXTENSA_ASSERT(pager.ensure_pages(3u, err));
        EXTENSA_ASSERT(mem.carved_slots == carved_after_fail);
        EXTENSA_ASSERT(pager.stats().allocated_pages == 3u);
        EXTENSA_ASSERT(pager.stats().vram_kv_pages == 2u && pager.stats().host_kv_pages == 1u);
        EXTENSA_ASSERT(pager.stats().vram_idx_pages == 3u);
        pager.release();
        EXTENSA_ASSERT(mem.host_allocs == mem.host_frees);

        // (b) Fail at step 3 (MTP KV fails after step 1 main idx, step 2 main KV, AND step 3a MTP idx succeeded).
        MockKvMemoryBackend mem3;
        mem3.init(/*slots=*/32u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager3;
        Mistral5KvPagerConfig pcfg3 = pcfg;
        pcfg3.allow_host_mapped_kv = true;
        pcfg3.allow_host_mapped_mtp_kv = false;  // step 3b fails on page 2 once W_hot=2 MTP VRAM pages are full!
        EXTENSA_ASSERT(pager3.init(pcfg3, mem3.ops(), err));
        EXTENSA_ASSERT(pager3.ensure_pages(2u, err));
        EXTENSA_ASSERT(!pager3.ensure_pages(3u, err));
        const auto st3_fail = pager3.stats();
        EXTENSA_ASSERT(st3_fail.allocated_pages == 2u);
        EXTENSA_ASSERT(st3_fail.vram_idx_pages == 2u);
        EXTENSA_ASSERT(st3_fail.vram_mtp_idx_pages == 2u);
        EXTENSA_ASSERT(st3_fail.vram_mtp_kv_pages == 2u);
        EXTENSA_ASSERT(st3_fail.vram_kv_pages + st3_fail.host_kv_pages == 2u);
        EXTENSA_ASSERT(pager3.main_idx_residence(2u) == KvPageResidence::Unallocated);
        EXTENSA_ASSERT(pager3.main_kv_residence(2u) == KvPageResidence::Unallocated);
        EXTENSA_ASSERT(pager3.mtp_kv_residence(2u) == KvPageResidence::Unallocated);
        pager3.release();
        EXTENSA_ASSERT(mem3.host_allocs == mem3.host_frees);

        // (c) P2 #11: max_host_kv_pages enforced on MTP KV too.
        MockKvMemoryBackend mem4;
        mem4.init(/*slots=*/32u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager4;
        Mistral5KvPagerConfig pcfg4 = pcfg;
        pcfg4.max_host_kv_pages = 1u;
        EXTENSA_ASSERT(pager4.init(pcfg4, mem4.ops(), err));
        EXTENSA_ASSERT(pager4.ensure_pages(3u, err));   // 2 VRAM + 1 host
        EXTENSA_ASSERT(!pager4.ensure_pages(4u, err));  // exceeds max_host_kv_pages=1
        EXTENSA_ASSERT(pager4.allocated_pages() == 3u);
        pager4.release();
        EXTENSA_ASSERT(mem4.host_allocs == mem4.host_frees);
    }

    // --- P1 #7, P1 #8(a+b), P2 #12: Tekken compaction, reasoning_content mismatch, sys_prefix_hint & Qwen4 parity ---
    {
        const TiktokenTokenizer& tek = make_synthetic_tekken();
        const TiktokenTokenizer& q4 = make_synthetic_qwen4();

        // P1 #7: Tekken idle [THINK] compaction enabled!
        EXTENSA_ASSERT(tek.chat_format().supports_idle_think_compact);

        // P2 #12c: Tekken tool args fallback uses ", " and ": " matching tiktoken_bpe.cpp when raw_arguments is empty.
        {
            ChatMessage sys{"system", "Sys.", "", {}, "", false, {}, false};
            ChatMessage usr{"user", "hi", "", {}, "", false, {}, false};
            ChatMessage asst{"assistant", "Calling.", "", {}, "", false, {}, false};
            ToolCall tc;
            tc.name = "read_file";
            tc.args = {{"a", "1"}, {"b", "hello"}};  // raw_arguments intentionally empty!
            asst.tool_calls.push_back(tc);

            ChatOptions opts;
            opts.reasoning_effort = "high";
            const auto p1 = tek.encode_chat({sys, usr}, opts);
            const auto suffix = encode_tekken_stripped_assistant_suffix(tek, asst);
            std::vector<int32_t> combined = p1;
            combined.insert(combined.end(), suffix.begin(), suffix.end());
            EXTENSA_ASSERT(combined == tek.encode_chat({sys, usr, asst}, opts));
        }

        // P1 #8(a) + #8(b) + #7 idle compaction synchronization
        {
            TurnContinuationTracker tracker;
            ChatOptions opts;
            opts.reasoning_effort = "high";
            opts.tools = {R"({"name":"read_file","description":"Read","parameters":{"type":"object"}})"};

            ChatMessage sys{"system", "Coding agent.", "", {}, "", false, {}, true};
            ChatMessage u1{"user", "hello world", "", {}, "", false, {}, true};
            std::vector<uint32_t> tbounds;
            std::vector<uint32_t> pbounds;
            const auto p1 = tek.encode_chat({sys, u1}, opts, &tbounds, &pbounds);
            EXTENSA_ASSERT(tbounds.size() >= 2u);
            const uint32_t expected_sys_hint = tbounds[1];  // after system + tools

            // Turn 1 emitted NO reasoning_content ("") and plain content "ok".
            ConversationTurnSnapshot snap1;
            snap1.protocol = "anthropic";
            snap1.messages = {sys, u1};
            snap1.tools_canonical = opts.tools;
            snap1.effort = opts.reasoning_effort;
            snap1.tools_enabled = true;
            snap1.pre_gen_pos = static_cast<uint32_t>(p1.size());
            snap1.post_gen_pos = static_cast<uint32_t>(p1.size() + 2u);
            snap1.sys_prefix_hint = expected_sys_hint;
            for (uint32_t b : pbounds) {
                if (b < snap1.pre_gen_pos) snap1.priority_ckpt_hints.push_back(b);
            }
            snap1.prompt_tokens = p1;
            snap1.generated_tokens = tek.encode("ok", false);
            snap1.emitted_content = "ok";
            snap1.emitted_reasoning = "";  // empty!
            snap1.hit_eos = true;
            tracker.record_turn(snap1);

            // P1 #8(a): Client injects non-empty reasoning_content when emitted reasoning was empty -> MUST NOT MsgContinue!
            ChatMessage a1_injected{"assistant", "ok", "injected reasoning", {}, "", false, {}, false};
            ChatMessage u2{"user", "next", "", {}, "", false, {}, false};
            const auto m_inj = tracker.preview_match({sys, u1, a1_injected, u2}, opts, true, tek);
            EXTENSA_ASSERT(m_inj.kind != ContinuationKind::MsgContinue);

            // Matching Turn 2 (empty reasoning) WITH cache_breakpoint on a1 and u2 -> preserves sys_prefix_hint & cache_control!
            ChatMessage a1_clean{"assistant", "ok", "", {}, "", false, {}, true};
            ChatMessage u2_bp{"user", "step 2", "", {}, "", false, {}, true};
            ChatMessage u3{"user", "step 3", "", {}, "", false, {}, false};
            const auto m_ok = tracker.match_and_build({sys, u1, a1_clean, u2_bp, u3}, opts, true, tek);
            EXTENSA_ASSERT(m_ok.kind == ContinuationKind::MsgContinue);
            EXTENSA_ASSERT(m_ok.sys_prefix_hint == expected_sys_hint);
            EXTENSA_ASSERT(!m_ok.priority_ckpt_hints.empty());
            // Assistant cache_breakpoint position (right after a1_clean + </s>) MUST be in extra_ckpt_hints!
            const uint32_t asst_end = static_cast<uint32_t>(p1.size() + snap1.generated_tokens.size() + 1u);
            EXTENSA_ASSERT(std::find(m_ok.extra_ckpt_hints.begin(), m_ok.extra_ckpt_hints.end(), asst_end) !=
                           m_ok.extra_ckpt_hints.end());

            // Also test sys_prefix_hint fallback inference when snap.sys_prefix_hint == 0!
            TurnContinuationTracker tracker_infer;
            snap1.sys_prefix_hint = 0u;
            tracker_infer.record_turn(snap1);
            const auto m_inf = tracker_infer.preview_match({sys, u1, a1_clean, u2}, opts, true, tek);
            EXTENSA_ASSERT(m_inf.kind == ContinuationKind::MsgContinue);
            EXTENSA_ASSERT(m_inf.sys_prefix_hint == expected_sys_hint);

            // P1 #8(a) on cached history messages_semantically_equal(): record Turn 2 with empty a1 reasoning,
            // then Turn 3 injects reasoning into historical a1 -> MUST reject Turn 2 snapshot and rewind to Turn 1!
            ConversationTurnSnapshot snap2;
            snap2.protocol = "anthropic";
            snap2.messages = {sys, u1, a1_clean, u2};
            snap2.tools_canonical = opts.tools;
            snap2.effort = opts.reasoning_effort;
            snap2.tools_enabled = true;
            snap2.prompt_tokens = m_ok.prompt_ids;
            snap2.pre_gen_pos = static_cast<uint32_t>(m_ok.prompt_ids.size());
            snap2.generated_tokens = tek.encode("ok2", false);
            snap2.post_gen_pos = snap2.pre_gen_pos + static_cast<uint32_t>(snap2.generated_tokens.size());
            snap2.emitted_content = "ok2";
            snap2.hit_eos = true;
            tracker.record_turn(snap2);

            ChatMessage a2_clean{"assistant", "ok2", "", {}, "", false, {}, false};
            const auto m_hist_inj = tracker.preview_match({sys, u1, a1_injected, u2, a2_clean, u3}, opts, true, tek);
            EXTENSA_ASSERT(m_hist_inj.kind == ContinuationKind::TurnRewind);
            EXTENSA_ASSERT(m_hist_inj.rewind_pos == snap1.pre_gen_pos);

            // P1 #7: on_idle_compacted() keeps stripped Tekken MsgContinue working & rejects non-empty rc!
            TurnContinuationTracker compact_tracker;
            ConversationTurnSnapshot snap_c = snap1;
            snap_c.emitted_reasoning = "long chain of thought";
            compact_tracker.record_turn(snap_c);
            const auto stripped_suf = encode_tekken_stripped_assistant_suffix(tek, a1_clean);
            compact_tracker.on_idle_compacted(p1, stripped_suf);
            const auto mc_strip = compact_tracker.preview_match({sys, u1, a1_clean, u2}, opts, true, tek);
            EXTENSA_ASSERT(mc_strip.kind == ContinuationKind::MsgContinue);
            const auto mc_rc = compact_tracker.preview_match({sys, u1, a1_injected, u2}, opts, true, tek);
            EXTENSA_ASSERT(mc_rc.kind != ContinuationKind::MsgContinue);
        }

        // P2 #12a & #12b: Qwen4 TurnRewind with qwen_effort=="off" + non-empty rc, and saw_user==false parity!
        {
            // (12a) qwen_effort == "off" with rewritten assistant having reasoning_content must NOT silently drop rc.
            TurnContinuationTracker q4_tracker;
            ChatOptions qopts;
            qopts.reasoning_effort = "off";
            qopts.preserve_thinking = true;
            ChatMessage u1{"user", "hi", "", {}, "", false, {}, false};
            const auto qp1 = q4.encode_chat({u1}, qopts);

            ConversationTurnSnapshot qsnap;
            qsnap.protocol = "openai";
            qsnap.messages = {u1};
            qsnap.effort = "off";
            qsnap.tools_enabled = false;
            qsnap.pre_gen_pos = static_cast<uint32_t>(qp1.size());
            qsnap.post_gen_pos = qsnap.pre_gen_pos + 2u;
            qsnap.prompt_tokens = qp1;
            qsnap.generated_tokens = q4.encode("ok", false);
            qsnap.emitted_content = "ok";
            qsnap.hit_eos = true;
            q4_tracker.record_turn(qsnap);

            ChatMessage a1_with_rc{"assistant", "rewritten", "must keep reasoning", {}, "", false, {}, false};
            ChatMessage u2{"user", "next", "", {}, "", false, {}, false};
            const auto qr = q4_tracker.preview_match({u1, a1_with_rc, u2}, qopts, false, q4);
            EXTENSA_ASSERT(qr.kind == ContinuationKind::None);  // falls back to full encode_chat preserving rc!

            // (12b) saw_user == false (system + assistant only) matches encode_chat_qwen4 (last_user = -1)!
            TurnContinuationTracker q4_nouser;
            ChatOptions qopts_hi;
            qopts_hi.reasoning_effort = "high";
            qopts_hi.preserve_thinking = false;
            ChatMessage sys{"system", "Only system.", "", {}, "", false, {}, false};
            const auto qp_sys = q4.encode_chat({sys}, qopts_hi);
            ConversationTurnSnapshot qsnap_sys;
            qsnap_sys.protocol = "openai";
            qsnap_sys.messages = {sys};
            qsnap_sys.effort = "high";
            qsnap_sys.tools_enabled = false;
            qsnap_sys.pre_gen_pos = static_cast<uint32_t>(qp_sys.size());
            qsnap_sys.post_gen_pos = qsnap_sys.pre_gen_pos + 2u;
            qsnap_sys.prompt_tokens = qp_sys;
            qsnap_sys.generated_tokens = q4.encode("old", false);
            qsnap_sys.emitted_content = "old";
            qsnap_sys.hit_eos = true;
            q4_nouser.record_turn(qsnap_sys);

            ChatMessage a_rc{"assistant", "new", "keep me", {}, "", false, {}, false};
            ChatMessage tr{"tool", "res", "", {}, "", false, {}, false};
            const std::vector<ChatMessage> inc = {sys, a_rc, tr};
            const auto qr_nouser = q4_nouser.preview_match(inc, qopts_hi, false, q4);
            EXTENSA_ASSERT(qr_nouser.kind == ContinuationKind::TurnRewind);
            EXTENSA_ASSERT(qr_nouser.prompt_ids == q4.encode_chat(inc, qopts_hi));
        }
    }

    // --- P1 #9 & P2 #13(a+c): Multimodal image_spans prevent KV sharing, fallback to text ancestor, clear(true) ---
    {
        extensa::tests::TempDir dir("extensa-m5-p1-9-p2-13");
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/16u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 8192u;
        pcfg.num_dsa_layers = 1u;
        pcfg.mtp_enabled = false;
        pcfg.hot_vram_window_pages = 4u;
        std::string err;
        EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));

        constexpr uint64_t kGdp = 32ull * 1024ull;
        const uint64_t pg_bytes = pager.packed_page_bytes(false);
        SimEngine eng;
        eng.gdp_state.assign(static_cast<size_t>(kGdp), 0x11u);

        Mistral5CacheConfig ccfg;
        ccfg.ram_budget_bytes = 64ull << 20;
        ccfg.model_fingerprint = 0x99999999ull;
        ccfg.gdp_state_bytes = kGdp;
        ccfg.disk_opts.dir = dir.path().string();
        ccfg.disk_opts.disk_budget_bytes = 64ull << 20;
        ccfg.disk_opts.min_persist_tokens = 1024u;
        ccfg.disk_opts.write_mode = DiskPrefixCacheWriteMode::Lazy;

        kit::PrefixCacheCoordinator coord;
        kit::PrefixCacheCoordinatorConfig kcfg;
        kcfg.ram_budget_bytes = ccfg.ram_budget_bytes;
        kcfg.max_ram_checkpoints = 16u;
        kcfg.max_turn_anchors = 8u;
        kcfg.kv_page_tokens = Mistral5KvPager::kPageTokens;
        kcfg.kv_page_bytes = pg_bytes;
        kcfg.state_bytes = kGdp;
        DiskPrefixCacheContext dctx;
        dctx.model_fingerprint = ccfg.model_fingerprint;
        dctx.kv_mode = encode_mistral5_kv_mode(pcfg.main_layout, false, false, false);
        dctx.state_bytes = kGdp;
        dctx.kv_page_bytes = pg_bytes;
        EXTENSA_ASSERT(coord.configure(kcfg, ccfg.disk_opts, dctx, err,
                                       [](const std::string&, uint64_t& avail) {
                                           avail = 16ull << 30;
                                           return true;
                                       }));

        struct PairCtx {
            Mistral5KvPager* pager;
            SimEngine* eng;
        } pctx{&pager, &eng};
        kit::PrefixCacheOps ops{};
        ops.ctx = &pctx;
        ops.capture_state = [](void* raw, std::vector<uint8_t>& out, std::vector<uint8_t>& df, std::string&) -> bool {
            df.clear();
            out = static_cast<PairCtx*>(raw)->eng->gdp_state;
            return true;
        };
        ops.restore_state = [](void* raw, const uint8_t* s, uint64_t n, const uint8_t*, uint64_t, int32_t pos,
                               std::string&) -> bool {
            auto* c = static_cast<PairCtx*>(raw);
            c->eng->gdp_state.assign(s, s + n);
            c->eng->pos = pos;
            return true;
        };
        ops.export_kv_page = [](void* raw, uint32_t pg, uint8_t* dst, uint64_t n, std::string& e) -> bool {
            return static_cast<PairCtx*>(raw)->pager->export_packed_page(pg, dst, n, e, false);
        };
        ops.prepare_kv_pages = [](void* raw, uint32_t npg, std::string& e) -> bool {
            auto* pg = static_cast<PairCtx*>(raw)->pager;
            return pg->reset(e) && pg->ensure_pages(npg, e);
        };
        ops.import_kv_page = [](void* raw, uint32_t pg, const uint8_t* src, uint64_t n, std::string& e) -> bool {
            return static_cast<PairCtx*>(raw)->pager->import_packed_page(pg, src, n, e, false);
        };
        ops.reset_live = [](void* raw, std::string& e) -> bool {
            auto* c = static_cast<PairCtx*>(raw);
            std::fill(c->eng->gdp_state.begin(), c->eng->gdp_state.end(), 0u);
            return c->pager->reset(e);
        };

        // 1. Pure-text ancestor T0 at 1,024 tokens (page 0 = 0x11).
        std::vector<int32_t> t0(1024u);
        std::iota(t0.begin(), t0.end(), 100);
        EXTENSA_ASSERT(pager.ensure_pages(3u, err));
        std::vector<uint8_t> pg_text(static_cast<size_t>(pg_bytes), 0x11u);
        EXTENSA_ASSERT(pager.import_packed_page(0u, pg_text.data(), pg_bytes, err));
        EXTENSA_ASSERT(coord.capture_checkpoint(t0, ops, CheckpointPinRole::Normal, err));

        // 2. Multimodal checkpoint M_A at 2,048 tokens with Image A at [1100..1164), page 1 = 0xAA.
        std::vector<int32_t> m_a = t0;
        for (int i = 0; i < 1024; ++i) m_a.push_back(2000 + i);
        const std::vector<ImageSpanKey> spans_a = {{1100u, 64u, 0xAAAAull, 0x1111ull}};
        std::vector<uint8_t> pg_a1(static_cast<size_t>(pg_bytes), 0xAAu);
        EXTENSA_ASSERT(pager.import_packed_page(1u, pg_a1.data(), pg_bytes, err));
        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0xAAu);
        EXTENSA_ASSERT(coord.capture_checkpoint(m_a, ops, CheckpointPinRole::Normal, err, spans_a));

        // P2 #13a: Lookup with IDENTICAL tokens to M_A + suffix but Image B -> MUST fall back to text-only T0 (1,024)!
        std::vector<int32_t> m_b = m_a;
        for (int i = 0; i < 1024; ++i) m_b.push_back(4000 + i);
        const std::vector<ImageSpanKey> spans_b = {{1100u, 64u, 0xBBBBull, 0x2222ull}};
        kit::PrefixLookupResult mm_res;
        EXTENSA_ASSERT(coord.lookup_and_restore(m_b, false, ops, mm_res, err, spans_b, false));
        EXTENSA_ASSERT(mm_res.mode == kit::PrefixCacheHitMode::RadixRam);
        EXTENSA_ASSERT(mm_res.matched_tokens == 1024u);  // fell back to T0 instead of Cold!
        EXTENSA_ASSERT(eng.gdp_state.front() == 0x11u);

        // P1 #9: Capturing M_B (same [IMG] token IDs on [0..2048), DIFFERENT Image B!) MUST NOT share M_A's page 1!
        EXTENSA_ASSERT(pager.ensure_pages(3u, err));
        std::vector<uint8_t> pg_b1(static_cast<size_t>(pg_bytes), 0xBBu);
        std::vector<uint8_t> pg_b2(static_cast<size_t>(pg_bytes), 0xCCu);
        EXTENSA_ASSERT(pager.import_packed_page(0u, pg_text.data(), pg_bytes, err));
        EXTENSA_ASSERT(pager.import_packed_page(1u, pg_b1.data(), pg_bytes, err));
        EXTENSA_ASSERT(pager.import_packed_page(2u, pg_b2.data(), pg_bytes, err));
        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0xBBu);
        EXTENSA_ASSERT(coord.capture_checkpoint(m_b, ops, CheckpointPinRole::Normal, err, spans_b));

        const PrefixCheckpoint* cp_t0 = coord.radix().find_exact(t0);
        const PrefixCheckpoint* cp_ma = coord.radix().find_exact(m_a);
        const PrefixCheckpoint* cp_mb = coord.radix().find_exact(m_b);
        EXTENSA_ASSERT(cp_t0 && cp_ma && cp_mb);
        // Page 0 (pure text before image) IS shared with T0, while Page 1 MUST NOT be shared with M_A!
        EXTENSA_ASSERT(cp_mb->kv_page_data[0].get() == cp_t0->kv_page_data[0].get());
        EXTENSA_ASSERT(cp_mb->kv_page_data[1].get() != cp_ma->kv_page_data[1].get());
        EXTENSA_ASSERT(cp_mb->kv_page_data[1]->front() == 0xBBu);
        EXTENSA_ASSERT(cp_ma->kv_page_data[1]->front() == 0xAAu);

        // P2 #13c: clear(true) clears disk entries while keeping disk cache open & usable!
        uint32_t flushed = 0u;
        EXTENSA_ASSERT(coord.flush_for_idle_sleep(&ops, err, &flushed));
        EXTENSA_ASSERT(coord.stats().disk_enabled && coord.stats().disk_checkpoints >= 1u && coord.stats().disk_bytes > 0u);

        EXTENSA_ASSERT_MSG(coord.clear(/*clear_disk=*/true, &err), err.c_str());
        const auto st_cleared = coord.stats();
        EXTENSA_ASSERT(st_cleared.disk_enabled);          // disk cache stays enabled!
        EXTENSA_ASSERT(st_cleared.disk_checkpoints == 0u);
        EXTENSA_ASSERT(st_cleared.disk_bytes == 0u);

        // Old entry T0 is gone from both RAM and disk.
        std::vector<int32_t> probe_t0 = t0;
        probe_t0.push_back(555);
        kit::PrefixLookupResult cleared_res;
        EXTENSA_ASSERT(coord.lookup_and_restore(probe_t0, false, ops, cleared_res, err, {}, false));
        EXTENSA_ASSERT(cleared_res.mode == kit::PrefixCacheHitMode::Cold);

        // Disk cache remains usable: save a new checkpoint after clear(true) and restore it from NVMe!
        std::vector<int32_t> fresh_toks(1024u);
        std::iota(fresh_toks.begin(), fresh_toks.end(), 70000);
        EXTENSA_ASSERT(pager.ensure_pages(1u, err));
        std::vector<uint8_t> pg_fresh(static_cast<size_t>(pg_bytes), 0xFEu);
        EXTENSA_ASSERT(pager.import_packed_page(0u, pg_fresh.data(), pg_bytes, err));
        std::fill(eng.gdp_state.begin(), eng.gdp_state.end(), 0xEEu);
        coord.note_live_history(fresh_toks);
        uint32_t flushed2 = 0u;
        EXTENSA_ASSERT(coord.flush_for_idle_sleep(&ops, err, &flushed2) && flushed2 == 1u);
        EXTENSA_ASSERT(coord.stats().disk_enabled && coord.stats().disk_checkpoints == 1u);

        // Drop RAM only (clear_disk=false) -> fresh_toks MUST hit RadixNvme!
        EXTENSA_ASSERT_MSG(coord.clear(/*clear_disk=*/false, &err), err.c_str());
        std::vector<int32_t> probe_fresh = fresh_toks;
        probe_fresh.push_back(888);
        kit::PrefixLookupResult nvme_res;
        EXTENSA_ASSERT(coord.lookup_and_restore(probe_fresh, false, ops, nvme_res, err, {}, false));
        EXTENSA_ASSERT(nvme_res.mode == kit::PrefixCacheHitMode::RadixNvme && nvme_res.matched_tokens == 1024u);
        EXTENSA_ASSERT(eng.gdp_state.front() == 0xEEu);

        // Disk clear failure propagation: replace pages/ with an invalid obstacle -> PrefixCacheCoordinator::clear(true, &err)
        // MUST return false with non-empty err AND reset disk bookkeeping to 0, then succeed on retry once fixed!
        {
            namespace fs = std::filesystem;
            const fs::path pages_path = dir.path() / "pages";
            const fs::path pages_saved = dir.path() / "pages-saved";
            fs::rename(pages_path, pages_saved);
#ifndef _WIN32
            const fs::path sym_target = dir.path() / "outside-target";
            fs::create_directories(sym_target);
            fs::create_directory_symlink(sym_target, pages_path);
#else
            std::ofstream(pages_path, std::ios::binary) << "not-a-dir";
#endif
            std::string cerr;
            EXTENSA_ASSERT(!coord.clear(/*clear_disk=*/true, &cerr));
            EXTENSA_ASSERT(!cerr.empty());
            const auto st_fail = coord.stats();
            EXTENSA_ASSERT(st_fail.disk_enabled);
            EXTENSA_ASSERT(st_fail.disk_checkpoints == 0u);
            EXTENSA_ASSERT(st_fail.disk_bytes == 0u);

            // Remove obstacle, restore real pages/, and verify retry succeeds cleanly.
            fs::remove(pages_path);
            fs::rename(pages_saved, pages_path);
            cerr.clear();
            EXTENSA_ASSERT_MSG(coord.clear(/*clear_disk=*/true, &cerr), cerr.c_str());
            EXTENSA_ASSERT(coord.stats().disk_enabled && coord.stats().disk_checkpoints == 0u &&
                           coord.stats().disk_bytes == 0u);
            for (const auto& ent : fs::directory_iterator(dir.path())) {
                EXTENSA_ASSERT(ent.path().extension() != ".ecpk");
            }
            for (const auto& ent : fs::directory_iterator(pages_path)) {
                EXTENSA_ASSERT(ent.path().extension() != ".kvpg");
            }
        }
        coord.close();

        // Also verify Mistral5CacheAdapter::clear(true, &err) propagates disk clear failure & retry cleanly!
        {
            namespace fs = std::filesystem;
            extensa::tests::TempDir adir("extensa-m5-adapter-clear-prop");
            Mistral5CacheConfig acfg = ccfg;
            acfg.disk_opts.dir = adir.path().string();
            Mistral5StateOps asops{};
            asops.ctx = &eng;
            asops.capture_gdp_state = [](void* raw, std::vector<uint8_t>& out, std::string&) -> bool {
                out = static_cast<SimEngine*>(raw)->gdp_state;
                return true;
            };
            asops.restore_gdp_state = [](void* raw, const uint8_t* s, uint64_t n, int32_t pos, std::string&) -> bool {
                auto* e = static_cast<SimEngine*>(raw);
                e->gdp_state.assign(s, s + n);
                e->pos = pos;
                return true;
            };
            Mistral5CacheAdapter adapter;
            EXTENSA_ASSERT_MSG(adapter.configure(acfg, &pager, asops, err,
                                                 [](const std::string&, uint64_t& avail) {
                                                     avail = 16ull << 30;
                                                     return true;
                                                 }),
                               err.c_str());
            EXTENSA_ASSERT(pager.ensure_pages(1u, err));
            EXTENSA_ASSERT(pager.import_packed_page(0u, pg_fresh.data(), pg_bytes, err));
            adapter.note_live_history(fresh_toks);
            uint32_t aflushed = 0u;
            EXTENSA_ASSERT(adapter.flush_for_idle_sleep(err, &aflushed) && aflushed == 1u);
            EXTENSA_ASSERT(adapter.radix_cache_stats().disk_checkpoints == 1u);

            const fs::path apages = adir.path() / "pages";
            const fs::path apages_saved = adir.path() / "pages-saved";
            fs::rename(apages, apages_saved);
            {
                std::ofstream(apages, std::ios::binary) << "not-a-directory";
            }
            std::string acerr;
            EXTENSA_ASSERT(!adapter.clear(/*clear_disk=*/true, &acerr));
            EXTENSA_ASSERT(!acerr.empty());
            EXTENSA_ASSERT(adapter.radix_cache_stats().disk_checkpoints == 0u);
            EXTENSA_ASSERT(adapter.radix_cache_stats().disk_bytes == 0u);

            fs::remove(apages);
            fs::rename(apages_saved, apages);
            acerr.clear();
            EXTENSA_ASSERT_MSG(adapter.clear(/*clear_disk=*/true, &acerr), acerr.c_str());
            adapter.close();
        }
    }

    // --- Step 2A: DsaKvView Fp8_528_Split + has_host_pages + Mistral5CacheAdapter dflash_ring_bytes ---
    {
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/64u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        Mistral5KvPagerConfig pcfg;
        pcfg.max_ctx_tokens = 16384u;
        pcfg.num_dsa_layers = 8u;
        pcfg.mtp_enabled = true;
        pcfg.mtp_fp8_kv = true;
        pcfg.main_layout = KvPageLayout::Fp8Split512_16;
        pcfg.hot_vram_window_pages = 2u;
        std::string err;
        EXTENSA_ASSERT(pager.init(pcfg, mem.ops(), err));

        EXTENSA_ASSERT(pager.ensure_pages(2u, err));
        const auto v_hot = pager.main_kv_view(3u);
        EXTENSA_ASSERT(v_hot.format == kernels::DsaKvFormat::Fp8_528_Split);
        EXTENSA_ASSERT(v_hot.split_scale_offset_bytes == Mistral5KvPager::kFp8SplitCodesBytes);
        EXTENSA_ASSERT(!v_hot.has_host_pages);
        EXTENSA_ASSERT(!pager.mtp_kv_view().has_host_pages);

        // Allocate page 2 -> spills page 1 to HostMapped; has_host_pages must flip true!
        EXTENSA_ASSERT(pager.ensure_pages(3u, err));
        const auto v_spill = pager.main_kv_view(3u);
        EXTENSA_ASSERT(v_spill.format == kernels::DsaKvFormat::Fp8_528_Split);
        EXTENSA_ASSERT(v_spill.has_host_pages);
        EXTENSA_ASSERT(pager.mtp_kv_view().has_host_pages);

        // Verify Mistral5CacheAdapter threads dflash_ring_bytes + capture/restore callbacks cleanly.
        struct DFlashRingEng {
            std::vector<uint8_t> gdp{std::vector<uint8_t>(4096u, 0x31u)};
            std::vector<uint8_t> ring{std::vector<uint8_t>(2048u, 0x5Au)};
        } deng;
        Mistral5StateOps sops{};
        sops.ctx = &deng;
        sops.capture_gdp_state = [](void* c, std::vector<uint8_t>& out, std::string&) {
            out = static_cast<DFlashRingEng*>(c)->gdp;
            return true;
        };
        sops.restore_gdp_state = [](void* c, const uint8_t* s, uint64_t n, int32_t, std::string&) {
            static_cast<DFlashRingEng*>(c)->gdp.assign(s, s + n);
            return true;
        };
        sops.capture_dflash_ring = [](void* c, std::vector<uint8_t>& out, std::string&) {
            out = static_cast<DFlashRingEng*>(c)->ring;
            return true;
        };
        sops.restore_dflash_ring = [](void* c, const uint8_t* s, uint64_t n, std::string&) {
            static_cast<DFlashRingEng*>(c)->ring.assign(s, s + n);
            return true;
        };
        Mistral5CacheConfig ccfg;
        ccfg.gdp_state_bytes = deng.gdp.size();
        ccfg.dflash_ring_bytes = deng.ring.size();
        ccfg.include_mtp_in_pages = false;
        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager, sops, err));
        std::vector<int32_t> tok_a(1024u);
        std::iota(tok_a.begin(), tok_a.end(), 100);
        EXTENSA_ASSERT(adapter.capture_checkpoint(tok_a, CheckpointPinRole::Root, err));
        std::fill(deng.ring.begin(), deng.ring.end(), 0x00u);
        adapter.invalidate_live_kv();
        std::vector<int32_t> probe = tok_a;
        probe.push_back(999);
        kit::PrefixLookupResult res;
        EXTENSA_ASSERT(adapter.lookup_and_restore(probe, false, res, err, {}, false));
        EXTENSA_ASSERT(res.mode == kit::PrefixCacheHitMode::RadixRam && res.matched_tokens == 1024u);
        EXTENSA_ASSERT(deng.ring.size() == 2048u && deng.ring.front() == 0x5Au && deng.ring.back() == 0x5Au);
        adapter.close();
        pager.release();
    }

    // Exact-repeat TurnAnchorRewind via pre-tail TurnAnchor (N-1) alongside end-of-prompt TurnAnchor (N).
    {
        Mistral5KvPagerConfig kcfg;
        kcfg.max_ctx_tokens = 4096u;
        kcfg.num_dsa_layers = 2u;
        kcfg.mtp_enabled = false;
        kcfg.hot_vram_window_pages = 2u;
        kcfg.allow_host_mapped_kv = true;
        kcfg.allow_nvme_spill = false;
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/64u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        std::string err;
        EXTENSA_ASSERT(pager.init(kcfg, mem.ops(), err));
        EXTENSA_ASSERT(pager.ensure_pages(4u, err));  // 2 VRAM + 2 host-paged KV

        struct StateEng {
            std::vector<uint8_t> gdp{std::vector<uint8_t>(4096u, 0x11u)};
            uint32_t resets{0u};
        } seng;
        Mistral5StateOps sops{};
        sops.ctx = &seng;
        sops.capture_gdp_state = [](void* c, std::vector<uint8_t>& out, std::string&) {
            out = static_cast<StateEng*>(c)->gdp;
            return true;
        };
        sops.restore_gdp_state = [](void* c, const uint8_t* s, uint64_t n, int32_t, std::string&) {
            static_cast<StateEng*>(c)->gdp.assign(s, s + n);
            return true;
        };
        sops.reset_live_state = [](void* c, std::string&) {
            ++static_cast<StateEng*>(c)->resets;
            return true;
        };
        Mistral5CacheConfig ccfg;
        ccfg.gdp_state_bytes = seng.gdp.size();
        ccfg.dflash_ring_bytes = 0u;
        ccfg.include_mtp_in_pages = false;
        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager, sops, err));

        // Turn 1: prompt of 3100 tokens spans VRAM + host KV pages; capture pre-tail (3099) and end (3100).
        std::vector<int32_t> prompt(3100u);
        std::iota(prompt.begin(), prompt.end(), 1000);
        std::vector<int32_t> pre_tail(prompt.begin(), prompt.end() - 1);
        std::fill(seng.gdp.begin(), seng.gdp.end(), 0x42u);
        adapter.note_live_history(pre_tail);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(pre_tail, err));
        std::fill(seng.gdp.begin(), seng.gdp.end(), 0x77u);
        adapter.note_live_history(prompt);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(prompt, err));

        // Generation appends 64 tokens so live_tokens_.size() == 3164 > prompt.size().
        std::vector<int32_t> after_gen = prompt;
        for (int32_t t = 0; t < 64; ++t) after_gen.push_back(90000 + t);
        std::fill(seng.gdp.begin(), seng.gdp.end(), 0x99u);
        adapter.note_live_history(after_gen);

        // Turn 2 (exact repeat of prompt with allow_exact=false): must hit TurnAnchorRewind at N-1 (3099)
        // with 0 resets and 0 KV copies, NOT cold miss with cached=0!
        kit::PrefixLookupResult rep_res{};
        EXTENSA_ASSERT(adapter.lookup_and_restore(prompt, /*allow_exact=*/false, rep_res, err));
        EXTENSA_ASSERT(rep_res.mode == kit::PrefixCacheHitMode::TurnAnchorRewind);
        EXTENSA_ASSERT(rep_res.matched_tokens == 3099u);
        EXTENSA_ASSERT(!rep_res.restored_kv);
        EXTENSA_ASSERT(seng.resets == 0u);
        EXTENSA_ASSERT(seng.gdp.front() == 0x42u);

        // Re-prefill final token -> re-capture end anchor at 3100, then verify exact compact_prefix
        // (allow_exact=true) hits 3100 and multi-turn continuation (>3100) hits 3100 too.
        std::fill(seng.gdp.begin(), seng.gdp.end(), 0x77u);
        adapter.note_live_history(prompt);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(prompt, err));
        adapter.note_live_history(after_gen);

        kit::PrefixLookupResult exact_res{};
        EXTENSA_ASSERT(adapter.lookup_and_restore(prompt, /*allow_exact=*/true, exact_res, err, {}, false));
        EXTENSA_ASSERT(exact_res.mode == kit::PrefixCacheHitMode::TurnAnchorRewind);
        EXTENSA_ASSERT(exact_res.matched_tokens == 3100u);
        EXTENSA_ASSERT(seng.gdp.front() == 0x77u);

        std::vector<int32_t> cont = prompt;
        cont.push_back(77777);
        kit::PrefixLookupResult cont_res{};
        adapter.note_live_history(after_gen);
        EXTENSA_ASSERT(adapter.lookup_and_restore(cont, /*allow_exact=*/false, cont_res, err));
        EXTENSA_ASSERT(cont_res.mode == kit::PrefixCacheHitMode::TurnAnchorRewind);
        EXTENSA_ASSERT(cont_res.matched_tokens == 3100u);
        EXTENSA_ASSERT(seng.resets == 0u);

        adapter.close();
        pager.release();
    }

    // Multimodal pre-tail TurnAnchor at the last complete image-span boundary before a trailing image span
    // (when an image span straddles N-1, capturing at sp.start_pos enables TurnAnchorRewind on exact repeat!).
    {
        Mistral5KvPagerConfig kcfg;
        kcfg.max_ctx_tokens = 2048u;
        kcfg.num_dsa_layers = 2u;
        kcfg.mtp_enabled = false;
        kcfg.hot_vram_window_pages = 2u;
        kcfg.allow_host_mapped_kv = true;
        kcfg.allow_nvme_spill = false;
        MockKvMemoryBackend mem;
        mem.init(/*slots=*/64u, /*sbytes=*/3342336ull);
        Mistral5KvPager pager;
        std::string err;
        EXTENSA_ASSERT(pager.init(kcfg, mem.ops(), err));
        EXTENSA_ASSERT(pager.ensure_pages(2u, err));

        struct MmStateEng {
            std::vector<uint8_t> gdp{std::vector<uint8_t>(4096u, 0x11u)};
            uint32_t resets{0u};
        } seng;
        Mistral5StateOps sops{};
        sops.ctx = &seng;
        sops.capture_gdp_state = [](void* c, std::vector<uint8_t>& out, std::string&) {
            out = static_cast<MmStateEng*>(c)->gdp;
            return true;
        };
        sops.restore_gdp_state = [](void* c, const uint8_t* s, uint64_t n, int32_t, std::string&) {
            static_cast<MmStateEng*>(c)->gdp.assign(s, s + n);
            return true;
        };
        sops.reset_live_state = [](void* c, std::string&) {
            ++static_cast<MmStateEng*>(c)->resets;
            return true;
        };
        Mistral5CacheConfig ccfg;
        ccfg.gdp_state_bytes = seng.gdp.size();
        ccfg.dflash_ring_bytes = 0u;
        ccfg.include_mtp_in_pages = false;
        Mistral5CacheAdapter adapter;
        EXTENSA_ASSERT(adapter.configure(ccfg, &pager, sops, err));

        // Prompt [0..500): text [0..20), img1 [20..200), text [200..250), img2 [250..500) (straddles N-1=499!).
        std::vector<int32_t> prompt(500u);
        std::iota(prompt.begin(), prompt.end(), 5000);
        const std::vector<ImageSpanKey> all_spans = {
            {20u, 180u, 0x1111ull, 0x2222ull},
            {250u, 250u, 0x3333ull, 0x4444ull},
        };
        const std::vector<ImageSpanKey> pre_tail_spans = {all_spans[0]};
        std::vector<int32_t> pre_tail_boundary(prompt.begin(), prompt.begin() + 250);

        std::fill(seng.gdp.begin(), seng.gdp.end(), 0x55u);
        adapter.note_live_history(pre_tail_boundary);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(pre_tail_boundary, err, pre_tail_spans));

        std::fill(seng.gdp.begin(), seng.gdp.end(), 0x88u);
        adapter.note_live_history(prompt);
        EXTENSA_ASSERT(adapter.capture_turn_anchor(prompt, err, all_spans));

        std::vector<int32_t> after_gen = prompt;
        for (int32_t t = 0; t < 32; ++t) after_gen.push_back(80000 + t);
        std::fill(seng.gdp.begin(), seng.gdp.end(), 0xAAu);
        adapter.note_live_history(after_gen);

        // Exact repeat (allow_exact=false) with matching image spans MUST hit TurnAnchorRewind at 250 (0 resets!).
        kit::PrefixLookupResult mm_rep{};
        EXTENSA_ASSERT(adapter.lookup_and_restore(prompt, /*allow_exact=*/false, mm_rep, err, all_spans, false));
        EXTENSA_ASSERT(mm_rep.mode == kit::PrefixCacheHitMode::TurnAnchorRewind);
        EXTENSA_ASSERT(mm_rep.matched_tokens == 250u);
        EXTENSA_ASSERT(seng.resets == 0u);
        EXTENSA_ASSERT(seng.gdp.front() == 0x55u);

        // Repeat with DIFFERENT img1 hash MUST NOT falsely hit the 250 anchor!
        const std::vector<ImageSpanKey> diff_spans = {
            {20u, 180u, 0x9999ull, 0x8888ull},
            {250u, 250u, 0x3333ull, 0x4444ull},
        };
        adapter.note_live_history(after_gen);
        kit::PrefixLookupResult mm_diff{};
        EXTENSA_ASSERT(adapter.lookup_and_restore(prompt, /*allow_exact=*/false, mm_diff, err, diff_spans, false));
        EXTENSA_ASSERT(mm_diff.mode == kit::PrefixCacheHitMode::Cold);

        adapter.close();
        pager.release();
    }

    // SlotLender::lend_prefix must reject requests exceeding host_parking_capacity() cleanly without OOB.
    {
        kit::SlotLender lender;
        lender.init_host_parking(4u);
        EXTENSA_ASSERT(lender.has_host_parking() && lender.host_parking_capacity() == 4u);
        std::vector<const uint8_t*> slots(8u, nullptr);
        std::vector<uint32_t> cold_idx(8u, 0u);
        std::string err;
        const bool ok = lender.lend_prefix(nullptr, /*count=*/5u, 4096u, 4096u, 0u, nullptr, slots, cold_idx,
                                           nullptr, nullptr, err);
        EXTENSA_ASSERT(!ok);
        EXTENSA_ASSERT(err.find("host parking capacity") != std::string::npos);
    }

    // Mistral5Engine EngineState / MutationGuard lifecycle transitions and uninitialized guards.
    {
        using models::mistral5::EngineState;
        using models::mistral5::Mistral5Engine;
        using models::mistral5::MutationGuard;

        EngineState st = EngineState::Clean;
        {
            MutationGuard g(st);
            EXTENSA_ASSERT(st == EngineState::Mutating);
            g.commit();
        }
        EXTENSA_ASSERT(st == EngineState::Clean);

        // Uncommitted guard leaves state Dirty.
        {
            MutationGuard g(st);
            EXTENSA_ASSERT(st == EngineState::Mutating);
        }
        EXTENSA_ASSERT(st == EngineState::Dirty);

        // Nested guard: inner failure poisons outer so outer commit cannot clear Dirty.
        st = EngineState::Clean;
        {
            MutationGuard outer(st);
            EXTENSA_ASSERT(st == EngineState::Mutating);
            {
                MutationGuard inner(st);
                EXTENSA_ASSERT(st == EngineState::Mutating);
            }
            EXTENSA_ASSERT(st == EngineState::Dirty);
            outer.commit();
        }
        EXTENSA_ASSERT(st == EngineState::Dirty);

        // Reset guard recovers Dirty -> Mutating -> Clean.
        {
            MutationGuard reset_g(st, EngineState::Clean);
            EXTENSA_ASSERT(st == EngineState::Mutating);
            reset_g.commit();
        }
        EXTENSA_ASSERT(st == EngineState::Clean);

        // Explicit commit_as transitions cleanly from outer Mutating owner.
        {
            MutationGuard g(st);
            g.commit_as(EngineState::Dirty);
        }
        EXTENSA_ASSERT(st == EngineState::Dirty);
        {
            MutationGuard g(st);
            g.commit_as(EngineState::Clean);
        }
        EXTENSA_ASSERT(st == EngineState::Clean);

        // Fresh uninitialized Mistral5Engine must reject mutating operations without UB.
        Mistral5Engine uninit;
        EXTENSA_ASSERT(uninit.engine_state() == EngineState::Uninitialized);
        std::string err;
        uint32_t cached = 0u;
        std::vector<int32_t> prompt{1, 2, 3, 4};
        std::vector<int32_t> out_toks;
        std::vector<float> logits;
        bool dirty = false;
        EXTENSA_ASSERT(!uninit.reset(err));
        EXTENSA_ASSERT(!uninit.prefill(prompt, err));
        EXTENSA_ASSERT(!uninit.prefill_cached(prompt, cached, err));
        EXTENSA_ASSERT(!uninit.forward_token(1, true, err));
        EXTENSA_ASSERT(!uninit.copy_logits_to_host(logits, err));
        EXTENSA_ASSERT(!uninit.speculative_step(1, 2, {}, {}, out_toks, err));
        EXTENSA_ASSERT(uninit.compact_prefix({1, 2}, {3, 4}, {}, dirty, err) ==
                       server::CompactPrefixStatus::Skipped);
        EXTENSA_ASSERT(uninit.engine_state() == EngineState::Uninitialized);
    }
}

}  // namespace

void test_mistral5_radix_pager() {
    run_semantic_json_tests();
    run_radix_lifo_eviction_tests();
    run_elastic_kv_pager_tests();
    run_mistral5_cache_adapter_tests();
    run_multi_protocol_continuation_tests();
    run_redteam_regression_tests();
    std::printf("[PASS] mistral5_radix_pager (semantic JSON, LIFO Radix, elastic W_hot/HostKV, lazy NVMe, 3-proto continuation, redteam regressions)\n");
}
