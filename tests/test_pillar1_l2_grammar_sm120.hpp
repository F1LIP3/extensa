#pragma once

#include "test_common.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace extensa::tests {

void test_pillar1_l2_and_bitmask_cpu() {
    using namespace extensa;

    // 1. Env parsing for EXTENSA_L2_PERSIST and EXTENSA_L2_PERSIST_MB
    EXTENSA_ASSERT(parse_l2_persist_env_mode(nullptr) == L2PersistEnvMode::Auto);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("") == L2PersistEnvMode::Auto);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("auto") == L2PersistEnvMode::Auto);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("AUTO") == L2PersistEnvMode::Auto);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("0") == L2PersistEnvMode::Off);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("off") == L2PersistEnvMode::Off);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("FALSE") == L2PersistEnvMode::Off);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("1") == L2PersistEnvMode::On);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("on") == L2PersistEnvMode::On);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("True") == L2PersistEnvMode::On);
    EXTENSA_ASSERT(parse_l2_persist_env_mode("bogus") == L2PersistEnvMode::Auto);

    EXTENSA_ASSERT(parse_l2_persist_mb_env(nullptr) == -1);
    EXTENSA_ASSERT(parse_l2_persist_mb_env("") == -1);
    EXTENSA_ASSERT(parse_l2_persist_mb_env("0") == 0);
    EXTENSA_ASSERT(parse_l2_persist_mb_env("32") == 32);
    EXTENSA_ASSERT(parse_l2_persist_mb_env("-4") == -1);
    EXTENSA_ASSERT(parse_l2_persist_mb_env("abc") == -1);
    EXTENSA_ASSERT(parse_l2_persist_mb_env("99999") == 4096);

    // 2. Sizing math across RTX 5090 (96 MiB L2), RTX 5060 (32 MiB L2), and legacy GPUs
    constexpr uint64_t MiB = 1ull << 20;
    {
        // RTX 5090 (96 MiB L2, 64 MiB max persist, 128 MiB max window), 40 MiB hot region
        const auto p = compute_l2_persist_plan(96 * MiB, 64 * MiB, 128 * MiB, 40 * MiB, L2PersistEnvMode::Auto, -1);
        EXTENSA_ASSERT(p.enabled && p.set_aside_bytes == 40 * MiB && p.window_bytes == 40 * MiB &&
                       p.hit_ratio == 1.0f);
    }
    {
        // RTX 5090 with 72 MiB target -> auto caps at min(max_persist=64, L2/2=48) = 48 MiB
        const auto p = compute_l2_persist_plan(96 * MiB, 64 * MiB, 128 * MiB, 72 * MiB, L2PersistEnvMode::Auto, -1);
        EXTENSA_ASSERT(p.enabled && p.set_aside_bytes == 48 * MiB && p.window_bytes == 48 * MiB &&
                       p.hit_ratio == 1.0f);
    }
    {
        // Explicit EXTENSA_L2_PERSIST_MB=32 and explicit disable via 0 / Off
        const auto p32 = compute_l2_persist_plan(96 * MiB, 64 * MiB, 128 * MiB, 60 * MiB, L2PersistEnvMode::Auto, 32);
        EXTENSA_ASSERT(p32.enabled && p32.set_aside_bytes == 32 * MiB && p32.window_bytes == 32 * MiB);
        const auto p0 = compute_l2_persist_plan(96 * MiB, 64 * MiB, 128 * MiB, 60 * MiB, L2PersistEnvMode::Auto, 0);
        EXTENSA_ASSERT(!p0.enabled && p0.set_aside_bytes == 0u && p0.window_bytes == 0u);
        const auto poff = compute_l2_persist_plan(96 * MiB, 64 * MiB, 128 * MiB, 60 * MiB, L2PersistEnvMode::Off, 32);
        EXTENSA_ASSERT(!poff.enabled);
    }
    {
        // RTX 5060 Laptop (32 MiB L2, 16 MiB max persist): Auto -> OFF (0 VRAM / 0 L2 risk), On -> clamped to 16 MiB
        const auto p_auto = compute_l2_persist_plan(32 * MiB, 16 * MiB, 128 * MiB, 40 * MiB, L2PersistEnvMode::Auto, -1);
        EXTENSA_ASSERT(!p_auto.enabled);
        const auto p_on = compute_l2_persist_plan(32 * MiB, 16 * MiB, 128 * MiB, 40 * MiB, L2PersistEnvMode::On, -1);
        EXTENSA_ASSERT(p_on.enabled && p_on.set_aside_bytes == 16 * MiB && p_on.window_bytes == 16 * MiB &&
                       p_on.hit_ratio == 1.0f);
        const auto p_clamp = compute_l2_persist_plan(32 * MiB, 16 * MiB, 128 * MiB, 40 * MiB, L2PersistEnvMode::On, 64);
        EXTENSA_ASSERT(p_clamp.enabled && p_clamp.set_aside_bytes == 16 * MiB && p_clamp.window_bytes == 16 * MiB);
    }
    {
        // Window clamp & legacy GPU (max_persist == 0)
        const auto p_win = compute_l2_persist_plan(96 * MiB, 64 * MiB, 8 * MiB, 40 * MiB, L2PersistEnvMode::On, 32);
        EXTENSA_ASSERT(p_win.enabled && p_win.set_aside_bytes == 32 * MiB && p_win.window_bytes == 8 * MiB);
        const auto p_leg = compute_l2_persist_plan(96 * MiB, 0u, 128 * MiB, 40 * MiB, L2PersistEnvMode::On, 32);
        EXTENSA_ASSERT(!p_leg.enabled);
    }

    // 3. Override plumbing round-trip
    l2_persist_set_override(1);
    l2_persist_set_mb_override(24);
    EXTENSA_ASSERT(l2_persist_mode() == L2PersistEnvMode::On);
    EXTENSA_ASSERT(l2_persist_mb_setting() == 24);
    l2_persist_set_override(0);
    EXTENSA_ASSERT(l2_persist_mode() == L2PersistEnvMode::Off);
    l2_persist_set_override(-2);
    l2_persist_set_mb_override(-1);

    // 4. Packed bitmask word counts & CPU mask builders (non-multiple-of-32 tails, complete/unconstrained/none)
    using server::JsonGrammarRunner;
    using server::JsonSchemaGrammar;
    using server::ToolChoiceMode;
    using server::ToolChoiceRunner;
    using server::ToolChoiceSpec;

    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(0u) == 0u);
    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(1u) == 1u);
    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(31u) == 1u);
    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(32u) == 1u);
    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(33u) == 2u);
    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(152064u) == 4752u);
    EXTENSA_ASSERT(JsonGrammarRunner::bitmask_words(248320u) == 7760u);

    {
        auto g = JsonSchemaGrammar::make_json_object();
        JsonGrammarRunner runner(g, nullptr, /*eos=*/35, /*eot=*/37);
        auto st = g.initial_state();
        EXTENSA_ASSERT(g.step_bytes(st, "{}"));
        EXTENSA_ASSERT(st.is_complete());
        std::vector<uint32_t> words(JsonGrammarRunner::bitmask_words(65u), 0xDEADBEEFu);
        const uint32_t n_ok = runner.fill_allowed_bitmask_state(st, words.data(), 65u);
        EXTENSA_ASSERT(n_ok == 2u);
        EXTENSA_ASSERT(words[0] == 0u);
        EXTENSA_ASSERT(words[1] == ((1u << 3u) | (1u << 5u)));
        EXTENSA_ASSERT(words[2] == 0u);
    }
    {
        ToolChoiceSpec spec{};
        spec.mode = ToolChoiceMode::None;
        ToolChoiceRunner tc(spec, nullptr, /*open=*/33, /*close=*/34);
        std::vector<uint32_t> words(ToolChoiceRunner::bitmask_words(37u), 0u);
        const uint32_t n_ok = tc.fill_allowed_bitmask(words.data(), 37u);
        EXTENSA_ASSERT(n_ok == 36u);
        EXTENSA_ASSERT(words[0] == 0xFFFFFFFFu);
        // Bits 0..4 valid (32..36), bit 1 (token 33 = open) cleared, bits 5..31 cleared!
        EXTENSA_ASSERT(words[1] == (((1u << 5u) - 1u) & ~(1u << 1u)));
    }

    std::printf("[PASS] pillar1_l2_and_bitmask_cpu (L2 sizing/clamping/overrides + packed bitmask builders)\n");
}

#ifdef EXTENSA_MODEL_QWEN4_MOE

void test_pillar1_l2_persist_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    EXTENSA_ASSERT(query_device_info(0, dev, err));

    // Auto mode must stay OFF on GPUs with < 48 MiB L2 (like RTX 5060 8 GB) and ON on >= 48 MiB L2 (RTX 5090).
    const auto auto_plan = compute_l2_persist_plan(
        dev.l2_cache_bytes, dev.max_persisting_l2_bytes, dev.access_policy_max_window_bytes,
        16ull << 20, L2PersistEnvMode::Auto, -1);
    if (dev.l2_cache_bytes < kL2PersistAutoMinL2Bytes) {
        EXTENSA_ASSERT(!auto_plan.enabled);
    } else if (dev.max_persisting_l2_bytes > 0u && dev.access_policy_max_window_bytes > 0u) {
        EXTENSA_ASSERT(auto_plan.enabled);
    }

    // Force EXTENSA_L2_PERSIST=1 with an oversized request (64 MiB) to verify clean clamping on RTX 5060!
    l2_persist_set_override(1);
    l2_persist_set_mb_override(64);
    const auto forced_plan = compute_l2_persist_plan(
        dev.l2_cache_bytes, dev.max_persisting_l2_bytes, dev.access_policy_max_window_bytes,
        4ull << 20, l2_persist_mode(), l2_persist_mb_setting());

    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));

    VramArena arena;
    constexpr uint32_t kBatch = 1u;
    constexpr uint32_t kVocab = 4096u;
    constexpr uint32_t kWords = (kVocab + 31u) >> 5;
    EXTENSA_ASSERT(arena.init(4ull << 20, err));
    auto* d_logits = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kVocab) * sizeof(float), 256));
    auto* d_mask = static_cast<uint32_t*>(arena.alloc(static_cast<uint64_t>(kWords) * sizeof(uint32_t), 256));
    auto* d_scratch = arena.alloc(64ull * 1024u, 256);
    auto* d_argmax = static_cast<int32_t*>(arena.alloc(sizeof(int32_t), 256));

    std::vector<float> h_logits(kVocab, -1.0f);
    h_logits[137] = 9.5f;   // masked out
    h_logits[2049] = 4.25f; // allowed winner
    std::vector<uint32_t> h_mask(kWords, 0xFFFFFFFFu);
    h_mask[137 >> 5] &= ~(1u << (137 & 31u));
    EXTENSA_ASSERT(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), err));

    uint64_t applied_bytes = 0u;
    L2AccessPolicyWindow win{};
    if (forced_plan.enabled) {
        EXTENSA_ASSERT(cuda_set_persisting_l2_size(forced_plan.set_aside_bytes, applied_bytes, err));
        EXTENSA_ASSERT(applied_bytes <= dev.max_persisting_l2_bytes);
        if (applied_bytes > 0u) {
            win.base_ptr = arena.base();
            win.num_bytes = std::min<uint64_t>(forced_plan.window_bytes, applied_bytes) & ~127ull;
            win.hit_ratio = 1.0f;
            win.enabled = (win.num_bytes > 0u);
            EXTENSA_ASSERT(cuda_stream_set_l2_access_policy(stream, win, err));
        }
    }

    // Capture and replay a DecodeGraphManager all_vram graph with the L2 access policy attached!
    DecodeGraphManager dgm;
    EXTENSA_ASSERT(dgm.init(err));
    dgm.set_l2_access_policy(win);

    DecodeGraphKey key{};
    key.batch = kBatch;
    key.all_vram = true;
    key.pdl_active = pdl_enabled();
    key.stream_ptr = stream;
    key.verify_mode = true;
    key.l2_persist_active = win.enabled;

    DecodeGraphManager::AllVramLayerCallbacks cbs{};
    cbs.is_qsa_layer = [](uint32_t) { return false; };
    cbs.record_pre_qsa = [&](uint32_t l, std::string& rerr) -> bool {
        if (l != 0u) return true;
        return kernels::apply_packed_bitmask_f32(d_logits, d_mask, kBatch, kVocab, stream, rerr);
    };
    cbs.record_qsa_body = [](uint32_t, bool, std::string&) { return true; };
    cbs.record_post_qsa = [&](uint32_t l, std::string& rerr) -> bool {
        if (l != 0u) return true;
        return kernels::argmax_batch_f32(d_logits, kBatch, kVocab, d_scratch, d_argmax, stream, rerr);
    };

    for (int rep = 0; rep < 5; ++rep) {
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_logits, h_logits.data(), h_logits.size() * sizeof(float), stream, err));
        EXTENSA_ASSERT(dgm.run_or_capture_all_vram_segment(key, 0u, 0u, 1u, false, cbs, stream, err));
        int32_t got = -1;
        EXTENSA_ASSERT(cuda_copy_d2h_async(&got, d_argmax, sizeof(int32_t), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        EXTENSA_ASSERT_MSG(got == 2049, "L2-persisting graph replay produced wrong argmax");
    }
    EXTENSA_ASSERT(dgm.total_captures() == 1u);
    EXTENSA_ASSERT(dgm.total_replays() == 5u);
    const uint64_t tagged_nodes = dgm.total_l2_policy_nodes();
    if (win.enabled) {
        EXTENSA_ASSERT(tagged_nodes >= 3u);
    }

    // Clean teardown / sleep reset
    dgm.release();
    L2AccessPolicyWindow clear_win{};
    EXTENSA_ASSERT(cuda_stream_set_l2_access_policy(stream, clear_win, err));
    EXTENSA_ASSERT(cuda_reset_persisting_l2_cache(err));
    cuda_stream_destroy(stream);
    arena.release();
    l2_persist_set_override(-2);
    l2_persist_set_mb_override(-1);

    std::printf("[PASS] pillar1_l2_persist_gpu (device=%s L2=%.1fMiB max_persist=%.1fMiB max_win=%.1fMiB "
                "applied=%.1fMiB graph_nodes_tagged=%llu)\n",
                dev.name.c_str(),
                static_cast<double>(dev.l2_cache_bytes) / (1024.0 * 1024.0),
                static_cast<double>(dev.max_persisting_l2_bytes) / (1024.0 * 1024.0),
                static_cast<double>(dev.access_policy_max_window_bytes) / (1024.0 * 1024.0),
                static_cast<double>(applied_bytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(tagged_nodes));
}

void test_pillar1_packed_bitmask_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));

    VramArena arena;
    constexpr uint32_t kMaxVocab = 248320u;
    constexpr uint32_t kMaxBatch = 4u;
    constexpr uint32_t kMaxWords = (kMaxVocab + 31u) >> 5;
    EXTENSA_ASSERT(arena.init(16ull << 20, err));
    auto* d_f32 = static_cast<float*>(arena.alloc(static_cast<uint64_t>(kMaxBatch) * kMaxVocab * sizeof(float), 256));
    auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(kMaxBatch) * kMaxVocab * sizeof(uint16_t), 256));
    auto* d_mask = static_cast<uint32_t*>(arena.alloc(static_cast<uint64_t>(kMaxBatch) * kMaxWords * sizeof(uint32_t), 256));
    auto* d_scratch = arena.alloc(256ull * 1024u, 256);
    auto* d_argmax = static_cast<int32_t*>(arena.alloc(static_cast<uint64_t>(kMaxBatch) * sizeof(int32_t), 256));

    std::mt19937 rng(20261225u);
    auto check_case = [&](uint32_t vocab, uint32_t batch, bool broadcast, int pattern) {
        const uint32_t words = (vocab + 31u) >> 5;
        const size_t total = static_cast<size_t>(batch) * vocab;
        std::vector<float> h_in_f32(total);
        std::vector<uint16_t> h_in_bf16(total);
        for (size_t i = 0; i < total; ++i) {
            float v = static_cast<float>(static_cast<int>(i % 257u) - 128) * 0.125f;
            if (i % 97u == 0u) v = -0.0f;  // verify -0.0f bit preservation on allowed tokens
            h_in_f32[i] = v;
            h_in_bf16[i] = f32_to_bf16(v);
        }

        const uint32_t mask_rows = broadcast ? 1u : batch;
        std::vector<uint32_t> h_mask(static_cast<size_t>(mask_rows) * words, 0u);
        for (uint32_t r = 0u; r < mask_rows; ++r) {
            uint32_t* mr = h_mask.data() + static_cast<size_t>(r) * words;
            if (pattern == 0) {
                // all-zero
            } else if (pattern == 1) {
                // all-one (including garbage in tail bits >= vocab to ensure tail bits never cause OOB!)
                std::fill_n(mr, words, 0xFFFFFFFFu);
            } else if (pattern == 2) {
                // single bit at 0 and vocab - 1
                mr[0] |= 1u;
                mr[(vocab - 1u) >> 5] |= (1u << ((vocab - 1u) & 31u));
            } else if (pattern == 3) {
                // alternating nibbles covering all 16 combinations 0x0..0xF
                for (uint32_t w = 0u; w < words; ++w) {
                    uint32_t word = 0u;
                    for (uint32_t nib = 0u; nib < 8u; ++nib) {
                        word |= (((w * 8u + nib + r) & 0xFu) << (nib * 4u));
                    }
                    mr[w] = word;
                }
            } else {
                // sparse random (~2% allowed)
                for (uint32_t v = 0u; v < vocab; ++v) {
                    if ((rng() % 50u) == 0u) mr[v >> 5] |= (1u << (v & 31u));
                }
            }
        }

        // CPU bit-exact references
        std::vector<float> ref_f32 = h_in_f32;
        std::vector<uint16_t> ref_bf16 = h_in_bf16;
        constexpr uint32_t kNegInfF32Bits = 0xFF800000u;
        constexpr uint16_t kNegInfBf16Bits = 0xFF80u;
        float neg_inf_f32 = 0.0f;
        std::memcpy(&neg_inf_f32, &kNegInfF32Bits, sizeof(neg_inf_f32));
        for (uint32_t r = 0u; r < batch; ++r) {
            const uint32_t* mr = h_mask.data() + static_cast<size_t>(broadcast ? 0u : r) * words;
            for (uint32_t v = 0u; v < vocab; ++v) {
                const bool ok = ((mr[v >> 5] >> (v & 31u)) & 1u) != 0u;
                if (!ok) {
                    ref_f32[static_cast<size_t>(r) * vocab + v] = neg_inf_f32;
                    ref_bf16[static_cast<size_t>(r) * vocab + v] = kNegInfBf16Bits;
                }
            }
        }

        // GPU FP32 + BF16
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_f32, h_in_f32.data(), total * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_bf16, h_in_bf16.data(), total * sizeof(uint16_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_h2d_async(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), stream, err));
        EXTENSA_ASSERT(kernels::apply_packed_bitmask_f32(d_f32, d_mask, batch, vocab, stream, err, broadcast));
        EXTENSA_ASSERT(kernels::apply_packed_bitmask_bf16(d_bf16, d_mask, batch, vocab, stream, err, broadcast));

        std::vector<float> got_f32(total);
        std::vector<uint16_t> got_bf16(total);
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_f32.data(), d_f32, total * sizeof(float), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_bf16.data(), d_bf16, total * sizeof(uint16_t), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        // Bit-for-bit comparison (memcmp verifies exact IEEE bits including -0.0f and -INFINITY)
        EXTENSA_ASSERT(std::memcmp(got_f32.data(), ref_f32.data(), total * sizeof(float)) == 0);
        EXTENSA_ASSERT(std::memcmp(got_bf16.data(), ref_bf16.data(), total * sizeof(uint16_t)) == 0);

        // Argmax parity when at least one token is allowed
        if (pattern == 1 || pattern == 2 || pattern == 3) {
            EXTENSA_ASSERT(kernels::argmax_batch_f32(d_f32, batch, vocab, d_scratch, d_argmax, stream, err));
            std::vector<int32_t> got_ids(batch, -1);
            EXTENSA_ASSERT(cuda_copy_d2h_async(got_ids.data(), d_argmax, batch * sizeof(int32_t), stream, err));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            for (uint32_t r = 0u; r < batch; ++r) {
                int32_t best_i = 0;
                float best_v = -std::numeric_limits<float>::infinity();
                bool have = false;
                for (uint32_t v = 0u; v < vocab; ++v) {
                    const float val = ref_f32[static_cast<size_t>(r) * vocab + v];
                    if (!have || val > best_v) {
                        have = true;
                        best_v = val;
                        best_i = static_cast<int32_t>(v);
                    }
                }
                EXTENSA_ASSERT(got_ids[r] == best_i);
            }
        }
    };

    const uint32_t edge_vocabs[] = {1u, 3u, 4u, 5u, 31u, 32u, 33u, 37u, 63u, 64u, 65u, 100u, 1023u, 151936u, 152064u, 248320u};
    for (uint32_t v : edge_vocabs) {
        for (int pat = 0; pat < 5; ++pat) {
            check_case(v, 1u, false, pat);
        }
    }
    // Batched (including unaligned row stride vocab=37 and large vocab=152064) with per-row and broadcast masks
    check_case(37u, 4u, false, 3);
    check_case(37u, 4u, true, 3);
    check_case(152064u, 4u, false, 3);
    check_case(152064u, 4u, true, 4);

    // Microbenchmark on 152,064 (~19 KB mask) and 248,320 (~31 KB mask)
    void *ev0 = nullptr, *ev1 = nullptr;
    EXTENSA_ASSERT(cuda_event_create(ev0, err));
    EXTENSA_ASSERT(cuda_event_create(ev1, err));

    void* h_pinned_mask_raw = nullptr;
    void* h_pinned_id_raw = nullptr;
    EXTENSA_ASSERT(cuda_alloc_pinned_small(h_pinned_mask_raw, kMaxWords * sizeof(uint32_t), err));
    EXTENSA_ASSERT(cuda_alloc_pinned_small(h_pinned_id_raw, sizeof(int32_t), err));
    auto* h_pmask = static_cast<uint32_t*>(h_pinned_mask_raw);
    auto* h_pid = static_cast<int32_t*>(h_pinned_id_raw);
    for (uint32_t w = 0u; w < kMaxWords; ++w) h_pmask[w] = (w % 7u == 0u) ? 0x01010101u : 0x00000000u;

    std::vector<float> h_legacy_logits(kMaxVocab, 0.0f);
    for (uint32_t v : {152064u, 248320u}) {
        const uint32_t words = (v + 31u) >> 5;
        const size_t mask_bytes = static_cast<size_t>(words) * sizeof(uint32_t);
        constexpr int kWarm = 20;
        constexpr int kIters = 200;

        // 1. Standalone kernel FP32
        EXTENSA_ASSERT(cuda_copy_h2d(d_mask, h_pmask, mask_bytes, err));
        for (int i = 0; i < kWarm; ++i) {
            EXTENSA_ASSERT(kernels::apply_packed_bitmask_f32(d_f32, d_mask, 1u, v, stream, err));
        }
        EXTENSA_ASSERT(cuda_event_record(ev0, stream, err));
        for (int i = 0; i < kIters; ++i) {
            EXTENSA_ASSERT(kernels::apply_packed_bitmask_f32(d_f32, d_mask, 1u, v, stream, err));
        }
        EXTENSA_ASSERT(cuda_event_record(ev1, stream, err));
        const double k_f32_us = (cuda_event_elapsed_ms(ev0, ev1) * 1000.0) / kIters;

        // 2. Standalone kernel BF16
        for (int i = 0; i < kWarm; ++i) {
            EXTENSA_ASSERT(kernels::apply_packed_bitmask_bf16(d_bf16, d_mask, 1u, v, stream, err));
        }
        EXTENSA_ASSERT(cuda_event_record(ev0, stream, err));
        for (int i = 0; i < kIters; ++i) {
            EXTENSA_ASSERT(kernels::apply_packed_bitmask_bf16(d_bf16, d_mask, 1u, v, stream, err));
        }
        EXTENSA_ASSERT(cuda_event_record(ev1, stream, err));
        const double k_bf16_us = (cuda_event_elapsed_ms(ev0, ev1) * 1000.0) / kIters;

        // 3. End-to-end GPU constrained step: 19/31 KB H2D + apply_packed_bitmask_f32 + argmax + 4 B D2H
        for (int i = 0; i < 10; ++i) {
            EXTENSA_ASSERT(cuda_copy_h2d_async(d_mask, h_pmask, mask_bytes, stream, err));
            EXTENSA_ASSERT(kernels::apply_packed_bitmask_f32(d_f32, d_mask, 1u, v, stream, err));
            EXTENSA_ASSERT(kernels::argmax_batch_f32(d_f32, 1u, v, d_scratch, d_argmax, stream, err));
            EXTENSA_ASSERT(cuda_copy_d2h_async(h_pid, d_argmax, sizeof(int32_t), stream, err));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            EXTENSA_ASSERT(cuda_copy_h2d_async(d_mask, h_pmask, mask_bytes, stream, err));
            EXTENSA_ASSERT(kernels::apply_packed_bitmask_f32(d_f32, d_mask, 1u, v, stream, err));
            EXTENSA_ASSERT(kernels::argmax_batch_f32(d_f32, 1u, v, d_scratch, d_argmax, stream, err));
            EXTENSA_ASSERT(cuda_copy_d2h_async(h_pid, d_argmax, sizeof(int32_t), stream, err));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        }
        const double e2e_gpu_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kIters;

        // 4. Legacy comparison: full logits D2H (608 / 993 KB) + CPU masked argmax scan
        const auto t1 = std::chrono::steady_clock::now();
        volatile int32_t sink = 0;
        for (int i = 0; i < 50; ++i) {
            EXTENSA_ASSERT(cuda_copy_d2h_async(h_legacy_logits.data(), d_f32, static_cast<size_t>(v) * sizeof(float),
                                               stream, err));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
            int32_t best_i = 0;
            float best_v = -std::numeric_limits<float>::infinity();
            for (uint32_t idx = 0u; idx < v; ++idx) {
                if (((h_pmask[idx >> 5] >> (idx & 31u)) & 1u) != 0u && h_legacy_logits[idx] > best_v) {
                    best_v = h_legacy_logits[idx];
                    best_i = static_cast<int32_t>(idx);
                }
            }
            sink = best_i;
        }
        (void) sink;
        const double e2e_legacy_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t1).count() / 50.0;

        std::printf("[bench] apply_packed_bitmask vocab=%u (mask=%.1fKB): kernel_f32=%.2fus kernel_bf16=%.2fus "
                    "e2e_gpu=%.1fus vs legacy_d2h_cpu=%.1fus (%.2fx)\n",
                    v, static_cast<double>(mask_bytes) / 1024.0, k_f32_us, k_bf16_us,
                    e2e_gpu_us, e2e_legacy_us, e2e_legacy_us / std::max(0.1, e2e_gpu_us));
    }

    cuda_free_pinned_small(h_pinned_mask_raw);
    cuda_free_pinned_small(h_pinned_id_raw);
    cuda_event_destroy(ev0);
    cuda_event_destroy(ev1);
    cuda_stream_destroy(stream);
    arena.release();
    std::printf("[PASS] pillar1_packed_bitmask_gpu (16 edge vocabs x 5 patterns + batch/broadcast + BF16/FP32 + bench)\n");
}

void test_pillar1_sm120_gdn_pdl_safety_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    void* stream = nullptr;
    EXTENSA_ASSERT(cuda_stream_create(stream, err));

    // 1. GDN FP16 state & conv-f16 saturation safety: extreme magnitudes must saturate cleanly (0 Inf, 0 NaN)
    {
        constexpr uint32_t B = 64u;
        constexpr uint32_t HK = 2u;
        constexpr uint32_t HV = 4u;
        constexpr uint32_t D = 128u;
        constexpr uint32_t KEY_DIM = HK * D;
        constexpr uint32_t VAL_DIM = HV * D;
        constexpr uint32_t QKV_DIM = 2u * KEY_DIM + VAL_DIM;

        VramArena arena;
        EXTENSA_ASSERT(arena.init(16ull << 20, err));
        auto* d_state = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(HV) * D * D * sizeof(uint16_t), 256));
        auto* d_hist = static_cast<float*>(arena.alloc(static_cast<uint64_t>(QKV_DIM) * 3u * sizeof(float), 256));
        auto* d_conv_w = static_cast<float*>(arena.alloc(static_cast<uint64_t>(QKV_DIM) * 4u * sizeof(float), 256));
        auto* d_qkv_bf16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(B) * QKV_DIM * sizeof(uint16_t), 256));
        auto* d_qkv_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(B) * QKV_DIM * sizeof(uint16_t), 256));
        auto* d_alpha = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * HV * sizeof(float), 256));
        auto* d_beta = static_cast<float*>(arena.alloc(static_cast<uint64_t>(B) * HV * sizeof(float), 256));
        auto* d_dt = static_cast<float*>(arena.alloc(static_cast<uint64_t>(HV) * sizeof(float), 256));
        auto* d_aneg = static_cast<float*>(arena.alloc(static_cast<uint64_t>(HV) * sizeof(float), 256));
        auto* d_out_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<uint64_t>(B) * VAL_DIM * sizeof(uint16_t), 256));
        const uint64_t ws_bytes = kernels::gdn_wy_prefill_scratch_bytes(B, HV);
        void* d_ws = arena.alloc(ws_bytes, 256);

        // Construct extreme conv inputs (> 65504 after 4-tap conv) and near-overflow initial FP16 state (60000.0)
        std::vector<uint16_t> h_state(static_cast<size_t>(HV) * D * D, ops::detail::f32_to_f16_scalar_rn(60000.0f));
        std::vector<float> h_hist(static_cast<size_t>(QKV_DIM) * 3u, 0.0f);
        std::vector<float> h_conv_w(static_cast<size_t>(QKV_DIM) * 4u, 2.0f);
        std::vector<uint16_t> h_qkv_bf16(static_cast<size_t>(B) * QKV_DIM, f32_to_bf16(20000.0f));
        std::vector<float> h_alpha(static_cast<size_t>(B) * HV, -2.0f);
        std::vector<float> h_beta(static_cast<size_t>(B) * HV, 2.0f);
        std::vector<float> h_dt(HV, 0.0f);
        std::vector<float> h_aneg(HV, -0.01f);

        EXTENSA_ASSERT(cuda_copy_h2d(d_state, h_state.data(), h_state.size() * sizeof(uint16_t), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_hist, h_hist.data(), h_hist.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_conv_w, h_conv_w.data(), h_conv_w.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_qkv_bf16, h_qkv_bf16.data(), h_qkv_bf16.size() * sizeof(uint16_t), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_beta, h_beta.data(), h_beta.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_dt, h_dt.data(), h_dt.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_aneg, h_aneg.data(), h_aneg.size() * sizeof(float), err));

        EXTENSA_ASSERT(kernels::gdn_conv_silu_prefill_par_bf16in_f16out(
            d_hist, d_qkv_bf16, d_conv_w, d_qkv_f16, B, QKV_DIM, stream, err));
        EXTENSA_ASSERT(kernels::gdn_wy_prefill_f16io(
            d_state, /*state_is_fp16=*/true, d_qkv_f16, d_alpha, d_beta, d_dt, d_aneg,
            d_ws, d_out_f16, B, QKV_DIM, KEY_DIM, HK, HV, 1e-6f, stream, err, /*write_state=*/true));

        std::vector<uint16_t> got_qkv(h_qkv_bf16.size());
        std::vector<uint16_t> got_state(h_state.size());
        std::vector<uint16_t> got_out(static_cast<size_t>(B) * VAL_DIM);
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_qkv.data(), d_qkv_f16, got_qkv.size() * sizeof(uint16_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_state.data(), d_state, got_state.size() * sizeof(uint16_t), stream, err));
        EXTENSA_ASSERT(cuda_copy_d2h_async(got_out.data(), d_out_f16, got_out.size() * sizeof(uint16_t), stream, err));
        EXTENSA_ASSERT(cuda_stream_sync(stream, err));

        auto assert_all_f16_finite = [](const std::vector<uint16_t>& buf, const char* label) {
            for (uint16_t h : buf) {
                const uint16_t exp = (h >> 10) & 0x1Fu;
                EXTENSA_ASSERT_MSG(exp != 0x1Fu, label);
            }
        };
        assert_all_f16_finite(got_qkv, "gdn_conv_silu_prefill_par_bf16in_f16out emitted Inf/NaN");
        assert_all_f16_finite(got_state, "gdn_wy_prefill_f16io emitted Inf/NaN into FP16 state");
        assert_all_f16_finite(got_out, "gdn_wy_prefill_f16io emitted Inf/NaN into FP16 out");
    }

    // 2. PDL safety across pdl_v2 = 1 vs pdl_v2 = 0 (with pdl_enabled = 1) and pdl = 0,
    //    exercising non-multiple-of-4 tail rows (rows = 13) + gr_pre_gated_mix + Q6 batch/fused GEMV!
    {
        const int saved_pdl_v2 = ops::pdl_v2_get_override();
        constexpr uint32_t kRows = 13u;   // non-multiple-of-4 tail CTA!
        constexpr uint32_t kCols = 1024u;
        constexpr uint32_t kBatch = 3u;
        constexpr uint32_t kHc = 4u;

        VramArena arena;
        EXTENSA_ASSERT(arena.init(4ull << 20, err));
        const size_t blk_bytes = static_cast<size_t>(kRows) * (kCols >> 10) * 800ull;
        auto* d_blocks = static_cast<uint8_t*>(arena.alloc(blk_bytes, 256));
        auto* d_scales = static_cast<float*>(arena.alloc(kRows * sizeof(float), 256));
        auto* d_xn = static_cast<float*>(arena.alloc(kBatch * kHc * kCols * sizeof(float), 256));
        auto* d_gate = static_cast<float*>(arena.alloc(kBatch * kHc * kCols * sizeof(float), 256));
        auto* d_mixed = static_cast<float*>(arena.alloc(kBatch * kCols * sizeof(float), 256));
        auto* d_y = static_cast<float*>(arena.alloc(kBatch * kRows * sizeof(float), 256));

        std::vector<uint8_t> h_blocks(blk_bytes, 0x33u);
        std::vector<float> h_scales(kRows, 0.01f);
        std::vector<float> h_xn(kBatch * kHc * kCols);
        std::vector<float> h_gate(kBatch * kHc * kCols);
        for (size_t i = 0; i < h_xn.size(); ++i) {
            h_xn[i] = static_cast<float>(static_cast<int>(i % 17u) - 8) * 0.1f;
            h_gate[i] = static_cast<float>(static_cast<int>(i % 13u) - 6) * 0.15f;
        }
        EXTENSA_ASSERT(cuda_copy_h2d(d_blocks, h_blocks.data(), h_blocks.size(), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_scales, h_scales.data(), h_scales.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_xn, h_xn.data(), h_xn.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_gate, h_gate.data(), h_gate.size() * sizeof(float), err));

        ops::Q6Matrix w{};
        w.blocks = d_blocks;
        w.row_scales = d_scales;
        w.rows = kRows;
        w.cols = kCols;

        auto run_chain = [&](int pdl_mode, int pdl_v2_mode, std::vector<float>& out_b1, std::vector<float>& out_b3) {
            pdl_set_override(pdl_mode);
            ops::pdl_v2_set_override(pdl_v2_mode);
            EXTENSA_ASSERT(cuda_memset_zero_async(d_mixed, kBatch * kCols * sizeof(float), stream, err));
            EXTENSA_ASSERT(cuda_memset_zero_async(d_y, kBatch * kRows * sizeof(float), stream, err));
            // Predecessor kernel writes d_mixed, immediately followed by Q6 GEMV (B=1 tail rows & B=3)!
            EXTENSA_ASSERT(kernels::gr_pre_gated_mix(d_xn, d_gate, d_mixed, kCols, kHc, stream, err, 1u));
            EXTENSA_ASSERT(ops::gemv_q6(w, d_mixed, d_y, stream, err));
            out_b1.resize(kRows);
            EXTENSA_ASSERT(cuda_copy_d2h_async(out_b1.data(), d_y, kRows * sizeof(float), stream, err));

            EXTENSA_ASSERT(kernels::gr_pre_gated_mix(d_xn, d_gate, d_mixed, kCols, kHc, stream, err, kBatch));
            EXTENSA_ASSERT(ops::gemv_q6_batch(w, d_mixed, d_y, kBatch, stream, err));
            out_b3.resize(kBatch * kRows);
            EXTENSA_ASSERT(cuda_copy_d2h_async(out_b3.data(), d_y, kBatch * kRows * sizeof(float), stream, err));
            EXTENSA_ASSERT(cuda_stream_sync(stream, err));
        };

        std::vector<float> ref_b1, ref_b3, p0_b1, p0_b3, p1_b1, p1_b3;
        run_chain(0, 0, ref_b1, ref_b3);  // PDL completely off (reference)
        run_chain(1, 0, p0_b1, p0_b3);    // PDL on, PDL-v2 off (previously raced in gemv_q6_batch!)
        run_chain(1, 1, p1_b1, p1_b3);    // PDL on, PDL-v2 on (sm_120 default, tail rows = 13!)

        pdl_set_override(-1);
        ops::pdl_v2_set_override(saved_pdl_v2);

        EXTENSA_ASSERT(ref_b1 == p0_b1 && ref_b1 == p1_b1);
        EXTENSA_ASSERT(ref_b3 == p0_b3 && ref_b3 == p1_b3);
    }

    cuda_stream_destroy(stream);
    std::printf("[PASS] pillar1_sm120_gdn_pdl_safety_gpu (GDN FP16 state saturation + PDL v1/v2 tail-row parity)\n");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

}  // namespace extensa::tests
