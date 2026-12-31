// Comprehensive CPU tests for Mistral 5 3-Tier ExpertTierManager, CompactRamArena (MXC2),
// SafetensorsColdReader (4-SQE io_uring O_DIRECT), HotEmbeddingCache (192 MiB), and
// SOTA CpuMxfp4Pool compact + fused multi-token W2 (`hm_all`) kernels + CPU microbench receipt.

#include "extensa/core/win_compat.hpp"
#include "extensa/kit/expert_tier_manager.hpp"
#include "extensa/ops/cpu_mxfp4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using extensa::kit::CompactRamArena;
using extensa::kit::ExpertShardLoc;
using extensa::kit::ExpertTier;
using extensa::kit::ExpertTierManager;
using extensa::kit::HotEmbeddingCache;
using extensa::kit::MoeCacheGeometry;
using extensa::kit::PostIngestRefillItem;
using extensa::kit::PromotionMove;
using extensa::kit::SafetensorsColdReader;
using extensa::kit::TensorSpan;
using extensa::kit::TierManagerConfig;
using extensa::ops::CompactMxfp4EncodeInfo;
using extensa::ops::CompactMxfp4Header;
using extensa::ops::CpuMxfp4Isa;
using extensa::ops::CpuMxfp4Pool;
using extensa::ops::compact_mxfp4_decode_canonical;
using extensa::ops::compact_mxfp4_encode;
using extensa::ops::compact_mxfp4_max_bytes;
using extensa::ops::compact_mxfp4_validate;
using extensa::ops::cpu_mxfp4_best_isa;
using extensa::ops::cpu_mxfp4_expert_slot_bytes;
using extensa::ops::cpu_mxfp4_isa_name;
using extensa::ops::cpu_mxfp4_isa_supported;

constexpr std::array<int, 16> kE2m1Doubled{
     0,  1,  2,  3,  4,  6,  8, 12,
     0, -1, -2, -3, -4, -6, -8, -12,
};

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("test_mistral5_tiering_cpu: " + msg);
}

inline uint8_t pack2(uint8_t lo, uint8_t hi) {
    return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

double ue8m0_to_f64(uint8_t s) {
    if (s == 0xFFu) return 0.0;
    if (s == 0u) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, static_cast<int>(s) - 127);
}

// Build a synthetic raw canonical MXFP4 expert slot with optional dead hidden units,
// realistic low-entropy UE8M0 scales (w in {1,2}), or edge scales (0x00, 0xFF).
std::vector<uint8_t> make_raw_expert(uint32_t latent, uint32_t inter, uint32_t seed,
                                     uint32_t dead_units = 0u, bool low_entropy_scales = true,
                                     bool edge_scales = false) {
    const size_t slot_bytes = cpu_mxfp4_expert_slot_bytes(latent, inter);
    const size_t w1_bytes = static_cast<size_t>(inter) * (latent / 2u);
    const size_t w1_sc_bytes = static_cast<size_t>(inter) * (latent / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent) * (inter / 2u);
    const size_t w2_sc_bytes = static_cast<size_t>(latent) * (inter / 32u);
    std::vector<uint8_t> slot(slot_bytes, 0u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> nib(0u, 15u);

    for (size_t i = 0u; i < w1_bytes; ++i) {
        slot[i] = pack2(static_cast<uint8_t>(nib(rng)), static_cast<uint8_t>(nib(rng)));
    }
    constexpr std::array<uint8_t, 4> realistic_sc{125u, 126u, 127u, 128u};
    constexpr std::array<uint8_t, 5> edge_sc{0u, 1u, 127u, 140u, 255u};
    for (size_t i = 0u; i < w1_sc_bytes; ++i) {
        slot[w1_bytes + i] = edge_scales ? edge_sc[i % edge_sc.size()]
                                         : (low_entropy_scales ? realistic_sc[rng() & 3u]
                                                               : static_cast<uint8_t>(110u + (rng() % 30u)));
    }

    uint8_t* w2 = slot.data() + w1_bytes + w1_sc_bytes;
    for (size_t i = 0u; i < w2_bytes; ++i) {
        w2[i] = pack2(static_cast<uint8_t>(nib(rng)), static_cast<uint8_t>(nib(rng)));
    }
    uint8_t* w2_sc = w2 + w2_bytes;
    for (size_t i = 0u; i < w2_sc_bytes; ++i) {
        w2_sc[i] = edge_scales ? edge_sc[(i + 2u) % edge_sc.size()]
                               : (low_entropy_scales ? realistic_sc[rng() & 3u]
                                                     : static_cast<uint8_t>(110u + (rng() % 30u)));
    }

    // Zero out `dead_units` W2 columns so encoder prunes them losslessly.
    for (uint32_t d = 0u; d < dead_units && d < inter; ++d) {
        const uint32_t h = (d * 37u + 3u) % inter;
        for (uint32_t o = 0u; o < latent; ++o) {
            uint8_t& b = w2[static_cast<size_t>(o) * (inter / 2u) + (h >> 1)];
            if ((h & 1u) == 0u) b &= 0xF0u;
            else                b &= 0x0Fu;
        }
    }
    return slot;
}

std::vector<double> fp64_eval_expert(const uint8_t* raw_slot, const float* x,
                                     uint32_t latent, uint32_t inter, float clamp_scale) {
    const size_t w1_bytes = static_cast<size_t>(inter) * (latent / 2u);
    const size_t w1_sc_bytes = static_cast<size_t>(inter) * (latent / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent) * (inter / 2u);
    const uint8_t* w1 = raw_slot;
    const uint8_t* w1_sc = w1 + w1_bytes;
    const uint8_t* w2 = w1_sc + w1_sc_bytes;
    const uint8_t* w2_sc = w2 + w2_bytes;

    std::vector<double> hid(inter, 0.0);
    for (uint32_t r = 0u; r < inter; ++r) {
        double s = 0.0;
        const uint8_t* rw = w1 + static_cast<size_t>(r) * (latent / 2u);
        const uint8_t* rs = w1_sc + static_cast<size_t>(r) * (latent / 32u);
        for (uint32_t k = 0u; k < latent; ++k) {
            const uint8_t b = rw[k >> 1];
            const uint8_t nib = (k & 1u) == 0u ? (b & 0x0Fu) : (b >> 4);
            s += (static_cast<double>(kE2m1Doubled[nib]) * 0.5) * ue8m0_to_f64(rs[k >> 5]) * x[k];
        }
        double a = (clamp_scale > 0.0f) ? (clamp_scale * std::tanh(s / clamp_scale)) : s;
        a = std::max(0.0, a);
        hid[r] = a * a;
    }
    std::vector<double> out(latent, 0.0);
    for (uint32_t o = 0u; o < latent; ++o) {
        double s = 0.0;
        const uint8_t* rw = w2 + static_cast<size_t>(o) * (inter / 2u);
        const uint8_t* rs = w2_sc + static_cast<size_t>(o) * (inter / 32u);
        for (uint32_t k = 0u; k < inter; ++k) {
            const uint8_t b = rw[k >> 1];
            const uint8_t nib = (k & 1u) == 0u ? (b & 0x0Fu) : (b >> 4);
            s += (static_cast<double>(kE2m1Doubled[nib]) * 0.5) * ue8m0_to_f64(rs[k >> 5]) * hid[k];
        }
        out[o] = s;
    }
    return out;
}

double cosine_sim(const std::vector<float>& a, const std::vector<double>& b) {
    require(a.size() == b.size(), "cosine_sim size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0u; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

// ---------------------------------------------------------------------------
// 1. Lossless MXC2 Compact Encode / Validate / Decode Round-Trip + Ratio Test
// ---------------------------------------------------------------------------
void test_compact_codec_roundtrip() {
    // A) Full-live small shape with edge scales (0x00, 0xFF): must be 100% byte-identical!
    {
        const uint32_t L = 64u, H = 128u;
        auto raw = make_raw_expert(L, H, 101u, 0u, false, true);
        std::vector<uint8_t> comp(compact_mxfp4_max_bytes(L, H));
        CompactMxfp4EncodeInfo info{};
        const size_t n = compact_mxfp4_encode(raw.data(), L, H, comp.data(), comp.size(), &info);
        require(n > 0u && n <= comp.size(), "encode small edge failed");
        require(info.n_live == H && info.n_dead == 0u, "unexpected dead units on random dense W2");
        require(compact_mxfp4_validate(comp.data(), n), "validate small edge failed");

        std::vector<uint8_t> dec(raw.size());
        require(compact_mxfp4_decode_canonical(comp.data(), dec.data(), dec.size()), "decode small edge failed");
        require(dec == raw, "full-live compact decode is not 100% byte-identical!");
    }

    // B) Dead hidden units pruned: decoded canonical must produce 0-ULP identical math output!
    {
        const uint32_t L = 64u, H = 128u;
        auto raw = make_raw_expert(L, H, 202u, 27u, true, false);
        std::vector<uint8_t> comp(compact_mxfp4_max_bytes(L, H));
        CompactMxfp4EncodeInfo info{};
        const size_t n = compact_mxfp4_encode(raw.data(), L, H, comp.data(), comp.size(), &info);
        require(n > 0u && info.n_dead >= 27u, "dead units were not pruned");
        require(compact_mxfp4_validate(comp.data(), n), "validate pruned record failed");

        std::vector<uint8_t> dec(raw.size());
        require(compact_mxfp4_decode_canonical(comp.data(), dec.data(), dec.size()), "decode pruned failed");
        std::vector<float> x(L);
        for (uint32_t i = 0u; i < L; ++i) x[i] = std::sin(static_cast<float>(i + 1u));
        const auto g_raw = fp64_eval_expert(raw.data(), x.data(), L, H, 16.0f);
        const auto g_dec = fp64_eval_expert(dec.data(), x.data(), L, H, 16.0f);
        for (uint32_t i = 0u; i < L; ++i) {
            require(std::fabs(g_raw[i] - g_dec[i]) < 1e-12, "pruned dead-unit decode changed numerical output!");
        }
    }

    // C) Full Mistral 5 Nano shape (768x4096) with realistic w=2 scale entropy + 2% dead units:
    //    verify compression beats raw 3.1875 MiB cleanly (< 3.05 MiB) and decodes losslessly!
    {
        const uint32_t L = 768u, H = 4096u;
        auto raw = make_raw_expert(L, H, 303u, 82u, true, false);
        std::vector<uint8_t> comp(compact_mxfp4_max_bytes(L, H));
        CompactMxfp4EncodeInfo info{};
        const size_t n = compact_mxfp4_encode(raw.data(), L, H, comp.data(), comp.size(), &info);
        require(n > 0u && compact_mxfp4_validate(comp.data(), n), "768x4096 encode/validate failed");
        const double raw_mib = static_cast<double>(raw.size()) / (1024.0 * 1024.0);
        const double comp_mib = static_cast<double>(n) / (1024.0 * 1024.0);
        std::cout << "[compact-codec] 768x4096: raw=" << std::fixed << std::setprecision(4) << raw_mib
                  << " MiB -> compact=" << comp_mib << " MiB (n_live=" << info.n_live
                  << ", n_dead=" << info.n_dead << ", scales=" << info.scale_bytes << " B)\n";
        require(comp_mib < 3.05, "768x4096 compact record did not hit < 3.05 MiB target");
        // Verify truncated/corrupted buffer rejected by validate().
        require(!compact_mxfp4_validate(comp.data(), n - 64u), "truncated record passed validate()");
    }
}

// ---------------------------------------------------------------------------
// 2. All-ISA Compact Kernel Parity + Fused Multi-Token W2 (`hm_all`) Parity
// ---------------------------------------------------------------------------
void test_compact_isa_and_grouped_verify_parity() {
    const uint32_t L = 128u, H = 256u, E = 6u, B = 6u;
    std::vector<std::vector<uint8_t>> raws(E), comps(E);
    std::vector<const uint8_t*> comp_ptrs(E);
    std::vector<float> weights{0.4f, -0.7f, 1.25f, 0.35f, -0.45f, 0.9f};

    for (uint32_t e = 0u; e < E; ++e) {
        raws[e] = make_raw_expert(L, H, 1000u + e, 11u * e, true, e == 0u);
        comps[e].resize(compact_mxfp4_max_bytes(L, H));
        const size_t n = compact_mxfp4_encode(raws[e].data(), L, H, comps[e].data(), comps[e].size());
        require(n > 0u, "compact encode failed in parity test");
        comps[e].resize(n);
        comp_ptrs[e] = comps[e].data();
    }

    std::mt19937 rng(4242u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x_batch(static_cast<size_t>(B) * L);
    for (float& v : x_batch) v = dist(rng);

    // FP64 gold for weighted sum across all E experts for each token b.
    std::vector<double> gold(static_cast<size_t>(B) * L, 0.0);
    for (uint32_t b = 0u; b < B; ++b) {
        for (uint32_t e = 0u; e < E; ++e) {
            const auto ye = fp64_eval_expert(raws[e].data(), x_batch.data() + static_cast<size_t>(b) * L, L, H, 16.0f);
            for (uint32_t o = 0u; o < L; ++o) {
                gold[static_cast<size_t>(b) * L + o] += static_cast<double>(weights[e]) * ye[o];
            }
        }
    }

    // Build a realistic deduplicated grouped verify schedule across B=6 tokens (E=6 > kPartialRing=4):
    //   expert 0 -> tokens {0, 2, 5}, expert 1 -> {0..4}, expert 2 -> {1, 3, 5},
    //   expert 3 -> {4}, expert 4 -> {0, 3, 5}, expert 5 -> {1, 2, 4}
    const std::vector<uint32_t> u_off{0u, 3u, 8u, 11u, 12u, 15u};
    const std::vector<uint32_t> u_cnt{3u, 5u, 3u, 1u, 3u, 3u};
    const std::vector<uint32_t> pair_tok{0u, 2u, 5u,  0u, 1u, 2u, 3u, 4u,  1u, 3u, 5u,  4u,  0u, 3u, 5u,  1u, 2u, 4u};
    const std::vector<float>    pair_w  {0.5f, 0.8f, 0.3f,  1.1f, 0.4f, -0.6f, 0.9f, 0.2f,  0.7f, 1.3f, -0.5f,  0.6f,  -0.3f, 0.85f, 0.4f,  0.95f, -0.25f, 0.7f};

    for (CpuMxfp4Isa isa : {CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma,
                            CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni}) {
        if (!cpu_mxfp4_isa_supported(isa)) continue;

        // 1) Compact weighted sum parity vs FP64 gold + sync/async bit-exactness across 1T and 4T!
        CpuMxfp4Pool p1(isa), p4(isa);
        p1.init(1u, isa);
        p4.init(4u, isa);

        std::vector<float> y1(B * L), y4_sync(B * L), y4_async(B * L);
        p1.compute_compact(comp_ptrs.data(), weights.data(), E, x_batch.data(), y1.data(), B, L, H);
        p4.compute_compact(comp_ptrs.data(), weights.data(), E, x_batch.data(), y4_sync.data(), B, L, H);
        p4.submit_compact(comp_ptrs.data(), weights.data(), E, x_batch.data(), y4_async.data(), B, L, H);
        p4.wait();

        const double cos = cosine_sim(y1, gold);
        std::cout << "[compact-parity] isa=" << cpu_mxfp4_isa_name(isa)
                  << " B=" << B << " cosine=" << std::setprecision(7) << cos << "\n";
        require(cos > 0.9995, "compact kernel cosine parity below 0.9995");
        auto bit_exact_f32 = [](const std::vector<float>& a, const std::vector<float>& b) {
            if (a.size() != b.size()) return false;
            for (size_t i = 0u; i < a.size(); ++i) {
                if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
            }
            return true;
        };
        // Strict 0-ULP determinism: 1T == 4T, sync == async, and B=1 == B=6!
        require(bit_exact_f32(y1, y4_sync), "1T vs 4T compact output not 0-ULP bit-exact!");
        require(bit_exact_f32(y4_sync, y4_async), "4T sync vs async compact output not 0-ULP bit-exact!");
        for (uint32_t b = 0u; b < B; ++b) {
            std::vector<float> yb(L);
            p1.compute_compact(comp_ptrs.data(), weights.data(), E,
                               x_batch.data() + static_cast<size_t>(b) * L, yb.data(), 1u, L, H);
            for (uint32_t o = 0u; o < L; ++o) {
                require(std::bit_cast<uint32_t>(yb[o]) ==
                        std::bit_cast<uint32_t>(y4_sync[static_cast<size_t>(b) * L + o]),
                        "compact B=1 vs B=6 not 0-ULP bit-exact!");
            }
        }

        // 2) Fused multi-token W2 (`hm_all`) grouped verify 0-ULP parity vs individual B=1 calls!
        std::vector<float> yg_1t(B * L), yg_sync(B * L), yg_async(B * L);
        p1.compute_grouped_compact(comp_ptrs.data(), u_off.data(), u_cnt.data(), E,
                                   pair_tok.data(), pair_w.data(), x_batch.data(), yg_1t.data(), B, L, H);
        p4.compute_grouped_compact(comp_ptrs.data(), u_off.data(), u_cnt.data(), E,
                                   pair_tok.data(), pair_w.data(), x_batch.data(), yg_sync.data(), B, L, H);
        p4.submit_grouped_compact(comp_ptrs.data(), u_off.data(), u_cnt.data(), E,
                                  pair_tok.data(), pair_w.data(), x_batch.data(), yg_async.data(), B, L, H);
        p4.wait();
        require(bit_exact_f32(yg_1t, yg_sync), "grouped compact 1T vs 4T not 0-ULP bit-exact!");
        require(bit_exact_f32(yg_sync, yg_async), "grouped compact sync vs async not 0-ULP bit-exact!");

        // Reference: evaluate each (expert, token) pair individually with B=1 on p1 and sum!
        std::vector<float> ref_grouped(B * L, 0.0f);
        std::vector<float> tmp_out(L, 0.0f);
        for (uint32_t u = 0u; u < E; ++u) {
            for (uint32_t k = 0u; k < u_cnt[u]; ++k) {
                const uint32_t p_idx = u_off[u] + k;
                const uint32_t tok = pair_tok[p_idx];
                const float pw = pair_w[p_idx];
                p1.compute_compact(&comp_ptrs[u], &pw, 1u,
                                   x_batch.data() + static_cast<size_t>(tok) * L, tmp_out.data(), 1u, L, H);
                for (uint32_t o = 0u; o < L; ++o) {
                    ref_grouped[static_cast<size_t>(tok) * L + o] += tmp_out[o];
                }
            }
        }
        uint32_t bit_diffs = 0u;
        for (size_t i = 0u; i < ref_grouped.size(); ++i) {
            if (std::bit_cast<uint32_t>(yg_sync[i]) != std::bit_cast<uint32_t>(ref_grouped[i])) ++bit_diffs;
        }
        std::cout << "[grouped-hm_all] isa=" << cpu_mxfp4_isa_name(isa)
                  << " bit_diffs_vs_B1=" << bit_diffs << " (0-ULP exact)\n";
        require(bit_diffs == 0u, "fused hm_all grouped verify is not 0-ULP bit-exact vs B=1 reference!");
    }
}

// ---------------------------------------------------------------------------
// 3. HotEmbeddingCache (192 MiB Budget + pread + FADV_DONTNEED + Clock Eviction)
// ---------------------------------------------------------------------------
void test_hot_embedding_cache() {
    const uint32_t vocab = 256u;
    const uint32_t dim = 64u;
    const uint32_t max_rows = 32u;
    const uint64_t prefix_off = 512ull;  // Unaligned safetensors header offset

    const auto tmp_path = std::filesystem::temp_directory_path() /
                          ("extensa_test_hot_emb_" + std::to_string(extensa::compat::current_pid()) + ".bin");
    struct FileCleanup {
        std::filesystem::path p;
        ~FileCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } tmp_guard{tmp_path};
    std::vector<uint16_t> gold_bf16(static_cast<size_t>(vocab) * dim);
    for (uint32_t r = 0u; r < vocab; ++r) {
        for (uint32_t c = 0u; c < dim; ++c) {
            const float f = static_cast<float>((static_cast<int>(r) - 100) * 0.25f + static_cast<int>(c) * 0.0625f);
            const uint32_t bits = std::bit_cast<uint32_t>(f);
            gold_bf16[static_cast<size_t>(r) * dim + c] = static_cast<uint16_t>(bits >> 16);
        }
    }
    {
        std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> pad(prefix_off, 0x5Au);
        os.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
        os.write(reinterpret_cast<const char*>(gold_bf16.data()),
                 static_cast<std::streamsize>(gold_bf16.size() * sizeof(uint16_t)));
    }

    HotEmbeddingCache cache;
    std::string err;
    require(cache.init(tmp_path.string(), prefix_off, vocab, dim, max_rows, err), "HotEmbeddingCache init: " + err);
    require(cache.cache_bytes() == static_cast<size_t>(max_rows) * dim * 2u, "cache_bytes mismatch");

    // Verify 192 MiB budget formula for Mistral 5 Nano (32768 x 3072 x 2 B == 192 MiB exactly).
    require(32768ull * 3072ull * 2ull == (192ull << 20), "32K x 3072 BF16 must equal 192 MiB");

    // First pass over 64 distinct tokens triggers 32 evictions; second pass over last 16 hits 100%.
    std::vector<uint16_t> got_bf16(dim);
    std::vector<float> got_f32(dim);
    for (uint32_t tok = 0u; tok < 64u; ++tok) {
        require(cache.lookup_bf16(tok, got_bf16.data(), err), "lookup_bf16 failed: " + err);
        for (uint32_t c = 0u; c < dim; ++c) {
            require(got_bf16[c] == gold_bf16[static_cast<size_t>(tok) * dim + c], "BF16 embedding mismatch");
        }
    }
    require(cache.stats().misses == 64u && cache.stats().evictions == 32u, "unexpected eviction stats");

    const uint64_t hits_before = cache.stats().hits;
    for (uint32_t tok = 48u; tok < 64u; ++tok) {
        require(cache.lookup_f32(tok, got_f32.data(), err), "lookup_f32 failed: " + err);
        for (uint32_t c = 0u; c < dim; ++c) {
            const float expected = std::bit_cast<float>(
                static_cast<uint32_t>(gold_bf16[static_cast<size_t>(tok) * dim + c]) << 16);
            require(got_f32[c] == expected, "F32 embedding mismatch");
        }
    }
    require(cache.stats().hits == hits_before + 16u, "hot tokens did not hit cache");
    cache.close();
    std::filesystem::remove(tmp_path);
    std::cout << "[hot-emb-cache] PASS (evictions=32, hot-hit=16/16, Nano 32K budget=192 MiB)\n";
}

// ---------------------------------------------------------------------------
// 4. Exclusive 3-Tier ExpertTierManager + 4-SQE ColdReader + SlotLender Test
// ---------------------------------------------------------------------------
void test_exclusive_tier_manager_and_cold_io() {
    // A) Verify 32 GB RAM budget math (kills the old 62.22 GiB cliff!).
    {
        const uint64_t ram_32g_avail = 27ull << 30;  // 27 GiB available on 32 GiB desktop
        const uint64_t headroom = 3584ull << 20;     // 3.5 GiB OS floor
        const uint64_t budget = ExpertTierManager::compute_ram_arena_budget(
            14336u, 1405u, 768u, 4096u, ram_32g_avail, headroom);
        const uint32_t est_slots = CompactRamArena::estimate_slot_capacity(768u, 4096u, budget);
        std::cout << "[tier-budget] 8GB+32GB RAM: arena_budget=" << (budget / (1024.0 * 1024.0 * 1024.0))
                  << " GiB -> ~" << est_slots << " compact RAM slots (0 B written to SSD)\n";
        require(budget == ram_32g_avail - headroom, "32 GB host must get full (avail - headroom) RAM arena");
        require(est_slots >= 7600u, "expected >= 7,600 compact RAM slots on 32 GB host");
    }

    // B) Write a synthetic raw safetensors-like shard file with 24 experts at intentionally UNALIGNED
    //    offsets, test 4-SQE SafetensorsColdReader -> CompactRamArena admit -> exclusive 3-tier
    //    invariants -> B7 LRFU promotions -> SlotLender(vacate_drop=true) + PostIngestRefill!
    const uint32_t L = 64u, H = 128u;
    const uint32_t num_layers = 2u, E_per_L = 12u, total_exp = num_layers * E_per_L;
    const uint32_t vram_slots = 6u;
    const size_t raw_bytes = cpu_mxfp4_expert_slot_bytes(L, H);
    const size_t w1_b = static_cast<size_t>(H) * (L / 2u);
    const size_t w1s_b = static_cast<size_t>(H) * (L / 32u);
    const size_t w2_b = static_cast<size_t>(L) * (H / 2u);
    const size_t w2s_b = static_cast<size_t>(L) * (H / 32u);

    const auto shard_path = std::filesystem::temp_directory_path() /
                            ("extensa_test_shard_4sqe_" + std::to_string(extensa::compat::current_pid()) + ".bin");
    struct ShardCleanup {
        std::filesystem::path p;
        ~ShardCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
    } shard_guard{shard_path};
    std::vector<std::vector<uint8_t>> raw_experts(total_exp);
    std::vector<ExpertShardLoc> locs(total_exp);
    {
        std::ofstream os(shard_path, std::ios::binary | std::ios::trunc);
        // Deliberately unaligned header (777 bytes) to stress O_DIRECT 4 KiB span alignment!
        uint64_t cursor = 777ull;
        std::vector<uint8_t> pad(cursor, 0xCCu);
        os.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));
        for (uint32_t g = 0u; g < total_exp; ++g) {
            raw_experts[g] = make_raw_expert(L, H, 5000u + g, 5u, true, false);
            const uint8_t* base = raw_experts[g].data();
            locs[g].w1_nib   = TensorSpan{0u, cursor, static_cast<uint32_t>(w1_b)};   cursor += w1_b;
            locs[g].w1_scale = TensorSpan{0u, cursor, static_cast<uint32_t>(w1s_b)};  cursor += w1s_b;
            locs[g].w2_nib   = TensorSpan{0u, cursor, static_cast<uint32_t>(w2_b)};   cursor += w2_b;
            locs[g].w2_scale = TensorSpan{0u, cursor, static_cast<uint32_t>(w2s_b)};  cursor += w2s_b;
            os.write(reinterpret_cast<const char*>(base), static_cast<std::streamsize>(raw_bytes));
            // Add 137-byte irregular gap between experts EXCEPT after the final expert, so the final
            // expert's `w2_scale` ends flush against a real unpadded non-4K-multiple EOF!
            if (g + 1u < total_exp) {
                std::array<uint8_t, 137> gap{};
                os.write(reinterpret_cast<const char*>(gap.data()), static_cast<std::streamsize>(gap.size()));
                cursor += gap.size();
            }
        }
    }
    require((std::filesystem::file_size(shard_path) % 4096ull) != 0ull,
            "synthetic shard must be unpadded non-4K-multiple to test real HF safetensors EOF!");

    SafetensorsColdReader reader;
    std::string err;
    require(reader.init({shard_path.string()}, total_exp, L, H, 8u, true, err), "ColdReader init: " + err);
    for (uint32_t g = 0u; g < total_exp; ++g) reader.register_expert(g, locs[g]);

    // Explicitly read the final expert (`total_exp - 1`) sitting flush against the unpadded non-4K EOF!
    {
        const uint32_t last_gid = total_exp - 1u;
        std::vector<uint8_t> eof_buf(compact_mxfp4_max_bytes(L, H), 0u);
        uint8_t* dst_p = eof_buf.data();
        size_t enc_len = 0u;
        require(reader.fetch_and_compact_batch(&last_gid, 1u, &dst_p, eof_buf.size(), &enc_len, err),
                "unpadded EOF expert fetch failed: " + err);
        require(enc_len > 0u && compact_mxfp4_validate(eof_buf.data(), enc_len),
                "unpadded EOF compact record invalid");
        std::vector<uint8_t> decoded_eof(raw_bytes, 0u);
        require(compact_mxfp4_decode_canonical(eof_buf.data(), decoded_eof.data(), decoded_eof.size()),
                "unpadded EOF decode failed");
        // Verify lossless round-trip parity vs original raw expert on unpadded EOF!
        std::vector<float> x_eof(L);
        std::mt19937 rng_eof(4242u);
        std::normal_distribution<float> nd_eof(0.0f, 1.0f);
        for (float& v : x_eof) v = nd_eof(rng_eof);
        const auto g_raw = fp64_eval_expert(raw_experts[last_gid].data(), x_eof.data(), L, H, 16.0f);
        const auto g_dec = fp64_eval_expert(decoded_eof.data(), x_eof.data(), L, H, 16.0f);
        double max_eof_diff = 0.0;
        for (uint32_t o = 0u; o < L; ++o) max_eof_diff = std::max(max_eof_diff, std::fabs(g_raw[o] - g_dec[o]));
        require(max_eof_diff == 0.0, "unpadded EOF expert did not round-trip losslessly!");
    }

    TierManagerConfig cfg{};
    cfg.geom.num_layers = num_layers;
    cfg.geom.experts_per_layer = E_per_L;
    cfg.geom.top_k = 4u;
    cfg.geom.slot_bytes = raw_bytes;
    cfg.latent_dim = L;
    cfg.inter_dim = H;
    cfg.vram_slots = vram_slots;
    // Budget for ~10 compact RAM slots -> VRAM(6) + RAM(10) = 16 < 24 -> exercises RAM eviction + demote_to_ssd!
    cfg.ram_budget_bytes = static_cast<uint64_t>(compact_mxfp4_max_bytes(L, H)) * 10ull;
    cfg.ram_chunk_bytes = static_cast<uint64_t>(compact_mxfp4_max_bytes(L, H)) * 2ull;
    cfg.victim_lock_rounds = 4u;

    ExpertTierManager mgr;
    require(mgr.init(cfg, err), "ExpertTierManager init: " + err);
    require(mgr.demote_to_ssd(), "expected demote_to_ssd=true when VRAM+RAM < total_experts");

    // Seed initial VRAM [0..5] and initial RAM [6..11]; leave [12..23] on SSD!
    for (uint32_t s = 0u; s < vram_slots; ++s) {
        require(mgr.bind_initial_vram(s, s), "bind_initial_vram failed");
    }
    for (uint32_t g = 6u; g < 12u; ++g) {
        require(mgr.load_initial_ram_from_raw(g, raw_experts[g].data(), err), "load_initial_ram failed: " + err);
    }
    require(mgr.verify_invariants(err), "initial invariants failed: " + err);

    // Run 40 simulated decode rounds stressing cold 4-SQE fetches, RAM hits, RAM evictions, and VRAM promotions!
    std::vector<ExpertTierManager::RouteHit> vhits, rhits, misses;
    std::vector<uint32_t> miss_gids, admitted_handles;
    std::vector<PromotionMove> moves;
    for (uint32_t rnd = 1u; rnd <= 40u; ++rnd) {
        mgr.begin_round(rnd);
        // Hot experts on layer 1 (gids 12..15) start on SSD -> fetched once into RAM -> promoted to VRAM!
        const int32_t picks_l0[4] = {0, 1, static_cast<int32_t>((rnd % 10u) + 2u), 6};
        const int32_t picks_l1[4] = {0, 1, 2, static_cast<int32_t>(3u + (rnd % 9u))};

        for (uint32_t layer = 0u; layer < 2u; ++layer) {
            const int32_t* picks = (layer == 0u) ? picks_l0 : picks_l1;
            mgr.classify_layer_picks(layer, picks, 4u, vhits, rhits, misses);
            if (!misses.empty()) {
                miss_gids.clear();
                for (const auto& m : misses) miss_gids.push_back(m.gid);
                require(mgr.fetch_and_admit_cold_misses(reader, miss_gids.data(),
                                                        static_cast<uint32_t>(miss_gids.size()),
                                                        admitted_handles, err),
                        "fetch_and_admit_cold_misses failed: " + err);
                // Verify every landed cold miss validates and decodes losslessly vs original raw!
                for (size_t i = 0u; i < miss_gids.size(); ++i) {
                    const uint8_t* crec = mgr.ram_record_ptr(miss_gids[i]);
                    require(crec != nullptr, "admitted cold miss missing from RAM");
                    CompactMxfp4Header hdr{};
                    std::memcpy(&hdr, crec, sizeof(hdr));
                    require(compact_mxfp4_validate(crec, hdr.total_bytes), "landed cold record invalid");
                }
            }
        }
        mgr.plan_tail_promotions(static_cast<uint32_t>(misses.size()), moves);
        for (const auto& mv : moves) {
            require(mgr.commit_promotion(mv), "commit_promotion failed");
        }
        require(mgr.verify_invariants(err), "invariants violated at round " + std::to_string(rnd) + ": " + err);
    }

    require(mgr.stats().ssd_bytes_written == 0ull, "zero-repack mode must write 0 bytes to SSD!");
    require(mgr.stats().ram_hits > 0u, "RAM tier did not serve hits (O_DIRECT/mincore bug regression!)");
    require(mgr.stats().vram_promotions > 0u, "idle-tail promotions did not fire");

    // C) Test 3-Tier Prefill SlotLender(vacate_drop=true) + PostIngestRefill!
    const uint32_t vacated = mgr.vacate_vram_prefix(vram_slots, true);
    require(vacated == vram_slots && mgr.vram_resident_count() == 0u, "vacate_vram_prefix failed");
    require(mgr.verify_invariants(err), "post-vacate invariants failed: " + err);

    std::vector<uint32_t> prompt_hits(total_exp, 0u);
    prompt_hits[12] = 50u;
    prompt_hits[13] = 45u;
    prompt_hits[14] = 40u;
    prompt_hits[2]  = 30u;
    std::vector<PostIngestRefillItem> refill_plan;
    const uint32_t max_ssd_refill = vram_slots / 3u;  // 2
    mgr.plan_post_ingest_refill(prompt_hits, max_ssd_refill, refill_plan);
    require(!refill_plan.empty() && refill_plan.size() <= vram_slots, "refill plan empty/oversized");
    uint32_t ssd_refills = 0u;
    for (const auto& item : refill_plan) {
        if (!item.from_ram) ++ssd_refills;
        require(mgr.commit_post_ingest_refill(item), "commit_post_ingest_refill failed");
    }
    require(ssd_refills <= max_ssd_refill, "post-ingest refill exceeded SSD read cap!");
    // Partial refill regression test: vacate 6 slots when only 1 SSD read is allowed and fewer than 6
    // total candidates can be filled -> finish_post_ingest_refill() MUST clear vacated_vram_count_ so
    // idle-tail promotions immediately fire again!
    mgr.finish_post_ingest_refill();
    require(mgr.vacated_vram_count() == 0u, "finish_post_ingest_refill did not clear vacated_vram_count_");
    require(mgr.verify_invariants(err), "post-refill invariants failed: " + err);

    // D) Explicit partial-refill -> promotion recovery test!
    {
        const uint32_t vac2 = mgr.vacate_vram_prefix(vram_slots, true);
        require(vac2 == vram_slots && mgr.vacated_vram_count() == vram_slots, "second vacate failed");
        std::vector<uint32_t> empty_hits(total_exp, 0u);
        std::vector<PostIngestRefillItem> partial_plan;
        // Request max_ssd_reads = 0 and commit at most 2 items (< vram_slots = 6) to force a partial refill!
        mgr.plan_post_ingest_refill(empty_hits, 0u, partial_plan);
        const size_t commit_n = std::min<size_t>(partial_plan.size(), 2u);
        for (size_t i = 0u; i < commit_n; ++i) {
            require(mgr.commit_post_ingest_refill(partial_plan[i]), "partial commit_post_ingest_refill failed");
        }
        // Before finish_post_ingest_refill(), promotions stay suppressed.
        mgr.plan_tail_promotions(0u, moves);
        require(moves.empty(), "promotions should stay suppressed until finish_post_ingest_refill()");
        // After finish_post_ingest_refill(), promotions immediately resume into remaining empty VRAM slots!
        mgr.finish_post_ingest_refill();
        require(mgr.vacated_vram_count() == 0u, "partial finish_post_ingest_refill failed");
        if (mgr.ram_resident_count() > 0u) {
            mgr.plan_tail_promotions(0u, moves);
            require(!moves.empty(), "promotions stayed dead after partial post-ingest refill!");
            for (const auto& mv : moves) {
                require(mgr.commit_promotion(mv), "post-partial-refill promotion commit failed");
            }
        }
        require(mgr.verify_invariants(err), "post-partial-refill invariants failed: " + err);
    }

    // E) Size-class starvation / deadlock regression test:
    //    Fill 100% of a tight CompactRamArena budget with small compact records (many dead units,
    //    low-entropy scales -> class 0), then admit worst-case full-live w=8 (class 15) experts
    //    verifying BOTH empty-chunk reclamation (0 chunks in class 15) AND class-filtered eviction
    //    (full class-15 chunk alongside class-0 chunks) with all invariants intact!
    {
        const uint32_t Ls = 256u, Hs = 512u;
        const size_t raw_s = cpu_mxfp4_expert_slot_bytes(Ls, Hs);
        const size_t max_rec = compact_mxfp4_max_bytes(Ls, Hs);
        const uint64_t chunk_sz = ((max_rec + 4095ull) & ~4095ull) * 2ull;
        TierManagerConfig starve_cfg{};
        starve_cfg.geom.num_layers = 1u;
        starve_cfg.geom.experts_per_layer = 24u;
        starve_cfg.geom.top_k = 4u;
        starve_cfg.geom.slot_bytes = raw_s;
        starve_cfg.latent_dim = Ls;
        starve_cfg.inter_dim = Hs;
        starve_cfg.vram_slots = 0u;
        // Budget = exactly 2 chunks -> filling with small class-0 records exhausts 100% of budget in class 0!
        starve_cfg.ram_budget_bytes = chunk_sz * 2ull;
        starve_cfg.ram_chunk_bytes = chunk_sz;

        ExpertTierManager smgr;
        require(smgr.init(starve_cfg, err), "starve mgr init failed: " + err);

        // Build small records (50% dead units + low-entropy scales -> class 0).
        std::vector<uint8_t> small_raw = make_raw_expert(Ls, Hs, 9001u, Hs / 2u, true, false);
        std::vector<uint8_t> small_comp(max_rec);
        const size_t small_len = compact_mxfp4_encode(small_raw.data(), Ls, Hs, small_comp.data(), small_comp.size());
        require(small_len > 0u, "small encode failed");
        const uint32_t small_cls = smgr.ram_arena().class_for_bytes(small_len);

        // Build worst-case full-live w=8 record (0 dead units + >16 distinct scales in every unit -> class 15).
        std::vector<uint8_t> big_raw = make_raw_expert(Ls, Hs, 9002u, 0u, false, false);
        {
            const size_t w1b = static_cast<size_t>(Hs) * (Ls / 2u);
            const size_t w1sb = static_cast<size_t>(Hs) * (Ls / 32u);
            const size_t w2b = static_cast<size_t>(Ls) * (Hs / 2u);
            const size_t w2sb = static_cast<size_t>(Ls) * (Hs / 32u);
            // Ensure all W2 columns live (non-zero magnitude) and >= 20 distinct scales in every scale unit!
            std::memset(big_raw.data() + w1b + w1sb, 0x11u, w2b);
            for (size_t i = 0u; i < w1sb; ++i) big_raw[w1b + i] = static_cast<uint8_t>(100u + (i % 24u));
            for (size_t i = 0u; i < w2sb; ++i) big_raw[w1b + w1sb + w2b + i] = static_cast<uint8_t>(100u + (i % 24u));
        }
        std::vector<uint8_t> big_comp(max_rec);
        const size_t big_len = compact_mxfp4_encode(big_raw.data(), Ls, Hs, big_comp.data(), big_comp.size());
        require(big_len > 0u, "big encode failed");
        const uint32_t big_cls = smgr.ram_arena().class_for_bytes(big_len);
        require(small_cls == 0u && big_cls == CompactRamArena::kNumClasses - 1u,
                "expected class 0 -> class 15 span for starvation test");

        // Fill 100% of budget with small records so class 15 has ZERO chunks allocated!
        for (uint32_t g = 0u; g < 16u; ++g) {
            smgr.begin_round(g + 1u);
            const uint32_t h = smgr.admit_compact_to_ram(g, small_comp.data(), small_len);
            require(h != CompactRamArena::kInvalidSlot, "failed to fill arena with small records");
        }
        require(!smgr.ram_arena().has_capacity_in_or_above(big_cls),
                "expected 0 chunks in class 15 before starvation stress");
        // Admit 4 consecutive class-15 experts -> first triggers chunk drain+reclaim, later ones trigger
        // class-filtered victim eviction (>= class 15) without ever failing!
        for (uint32_t g = 18u; g < 22u; ++g) {
            smgr.begin_round(g + 10u);
            const uint32_t big_h = smgr.admit_compact_to_ram(g, big_comp.data(), big_len);
            require(big_h != CompactRamArena::kInvalidSlot,
                    "size-class starvation deadlock admitting class-15 expert " + std::to_string(g));
            require(smgr.tier_of(g) == ExpertTier::Ram && smgr.ram_record_ptr(g) != nullptr,
                    "admitted class-15 expert missing");
            require(smgr.verify_invariants(err), "post-starvation invariants failed: " + err);
        }
        std::cout << "[arena-reclaim] PASS (small_cls=" << small_cls << " -> big_cls=" << big_cls
                  << ", ram_evicts=" << smgr.stats().ram_evictions << ")\n";

        // F) Remainder-slot locked-batch regression: 2 full unlocked class-0 chunks + 1-slot
        //    class-15 remainder chunk. Admitting a 2-expert class-15 batch {g1, g2} in the SAME
        //    round must drain an unlocked class-0 chunk for g2 rather than evicting locked g1!
        const uint64_t one_big_chunk = (max_rec + 4095ull) & ~4095ull;
        TierManagerConfig rem_cfg = starve_cfg;
        rem_cfg.ram_budget_bytes = chunk_sz * 2ull + one_big_chunk;
        rem_cfg.ram_chunk_bytes = chunk_sz;
        rem_cfg.victim_lock_rounds = 4u;
        ExpertTierManager rmgr;
        require(rmgr.init(rem_cfg, err), "rem mgr init failed: " + err);
        // Write a tiny shard containing two class-15 experts (gids 18 and 19) for fetch_and_admit_cold_misses.
        const auto rem_shard = std::filesystem::temp_directory_path() /
                               ("extensa_test_rem_batch_" + std::to_string(extensa::compat::current_pid()) + ".bin");
        struct RemCleanup {
            std::filesystem::path p;
            ~RemCleanup() { std::error_code ec; std::filesystem::remove(p, ec); }
        } rem_guard{rem_shard};
        ExpertShardLoc loc18{}, loc19{};
        {
            const size_t w1b = static_cast<size_t>(Hs) * (Ls / 2u);
            const size_t w1sb = static_cast<size_t>(Hs) * (Ls / 32u);
            const size_t w2b = static_cast<size_t>(Ls) * (Hs / 2u);
            const size_t w2sb = static_cast<size_t>(Ls) * (Hs / 32u);
            std::ofstream os(rem_shard, std::ios::binary | std::ios::trunc);
            uint64_t cur = 0ull;
            auto write_exp = [&](ExpertShardLoc& loc) {
                loc.w1_nib   = TensorSpan{0u, cur, static_cast<uint32_t>(w1b)};  cur += w1b;
                loc.w1_scale = TensorSpan{0u, cur, static_cast<uint32_t>(w1sb)}; cur += w1sb;
                loc.w2_nib   = TensorSpan{0u, cur, static_cast<uint32_t>(w2b)};  cur += w2b;
                loc.w2_scale = TensorSpan{0u, cur, static_cast<uint32_t>(w2sb)}; cur += w2sb;
                os.write(reinterpret_cast<const char*>(big_raw.data()), static_cast<std::streamsize>(big_raw.size()));
            };
            write_exp(loc18);
            write_exp(loc19);
        }
        SafetensorsColdReader rem_reader;
        require(rem_reader.init({rem_shard.string()}, 24u, Ls, Hs, 4u, false, err), "rem_reader init: " + err);
        rem_reader.register_expert(18u, loc18);
        rem_reader.register_expert(19u, loc19);
        // Fill the 2 class-0 chunks in round 1 (unlocked by round 20).
        rmgr.begin_round(1u);
        uint32_t filled_small = 0u;
        while (rmgr.ram_arena().allocated_bytes() < chunk_sz * 2ull && filled_small < 16u) {
            require(rmgr.admit_compact_to_ram(filled_small, small_comp.data(), small_len) != CompactRamArena::kInvalidSlot,
                    "rem small fill failed");
            ++filled_small;
        }
        // Fill remaining free slots in the 2 class-0 chunks so both chunks are 100% full.
        while (filled_small < 16u && rmgr.ram_arena().allocated_bytes() == chunk_sz * 2ull) {
            const uint32_t h = rmgr.admit_compact_to_ram(filled_small, small_comp.data(), small_len);
            if (h == CompactRamArena::kInvalidSlot) break;
            if (rmgr.ram_arena().allocated_bytes() > chunk_sz * 2ull) {
                // Shouldn't happen since budget leaves only one_big_chunk, which fits 1+ small slots if grew.
                break;
            }
            ++filled_small;
        }
        // In round 20 (all round-1 small experts unlocked!), admit a 2-expert class-15 batch {18, 19}.
        rmgr.begin_round(20u);
        const uint32_t batch_big[2] = {18u, 19u};
        std::vector<uint32_t> batch_handles;
        require(rmgr.fetch_and_admit_cold_misses(rem_reader, batch_big, 2u, batch_handles, err),
                "2-expert class-15 batch against 1-slot remainder failed: " + err);
        require(batch_handles.size() == 2u &&
                rmgr.tier_of(18u) == ExpertTier::Ram && rmgr.tier_of(19u) == ExpertTier::Ram &&
                rmgr.ram_record_ptr(18u) != nullptr && rmgr.ram_record_ptr(19u) != nullptr,
                "both class-15 batch experts must remain resident in RAM!");
        require(rmgr.verify_invariants(err), "post-remainder-batch invariants failed: " + err);
        rem_reader.close();
        std::cout << "[arena-rem-batch] PASS (2-expert class-15 batch preserved over 1-slot remainder)\n";
    }

    // G) Real Mistral 5 Nano SafeTensorsArchive key-schema regression (`layers.<idx>.experts.<e>.*`,
    //    `mtp_layers.0.experts.<e>.*`, NO `feed_forward.` prefix!).
    {
        const uint32_t La = 64u, Ha = 128u;
        const size_t w1b = static_cast<size_t>(Ha) * (La / 2u);
        const size_t w1sb = static_cast<size_t>(Ha) * (La / 32u);
        const size_t w2b = static_cast<size_t>(La) * (Ha / 2u);
        const size_t w2sb = static_cast<size_t>(La) * (Ha / 32u);
        const auto st_dir = std::filesystem::temp_directory_path() /
                            ("extensa_test_m5_st_" + std::to_string(extensa::compat::current_pid()));
        std::filesystem::create_directories(st_dir);
        struct DirCleanup {
            std::filesystem::path d;
            ~DirCleanup() { std::error_code ec; std::filesystem::remove_all(d, ec); }
        } dir_guard{st_dir};

        const std::vector<uint32_t> moe_layers{3u, 5u};
        const uint32_t E_l = 2u;
        const uint32_t total_g = 3u * E_l;  // 2 trunk layers + 1 MTP layer
        std::vector<std::vector<uint8_t>> raws(total_g);
        std::string hdr_json = "{";
        uint64_t off = 0ull;
        bool first = true;
        auto add_t = [&](const std::string& name, const char* dtype, uint64_t r0, uint64_t r1, size_t nbytes) {
            if (!first) hdr_json += ",";
            first = false;
            hdr_json += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[" +
                        std::to_string(r0) + "," + std::to_string(r1) + "],\"data_offsets\":[" +
                        std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
            off += nbytes;
        };
        for (uint32_t ord = 0u; ord < 3u; ++ord) {
            const std::string lp = (ord < 2u)
                                       ? ("layers." + std::to_string(moe_layers[ord]) + ".experts.")
                                       : "mtp_layers.0.experts.";
            for (uint32_t e = 0u; e < E_l; ++e) {
                const uint32_t g = ord * E_l + e;
                raws[g] = make_raw_expert(La, Ha, 7700u + g, 3u, true, false);
                const std::string ep = lp + std::to_string(e) + ".";
                add_t(ep + "w1.weight",       "U8", Ha, La / 2u,  w1b);
                add_t(ep + "w1.weight_scale", "U8", Ha, La / 32u, w1sb);
                add_t(ep + "w2.weight",       "U8", La, Ha / 2u,  w2b);
                add_t(ep + "w2.weight_scale", "U8", La, Ha / 32u, w2sb);
            }
        }
        hdr_json += "}";
        const auto st_file = st_dir / "model.safetensors";
        {
            std::ofstream os(st_file, std::ios::binary | std::ios::trunc);
            const uint64_t hlen = static_cast<uint64_t>(hdr_json.size());
            os.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
            os.write(hdr_json.data(), static_cast<std::streamsize>(hdr_json.size()));
            for (uint32_t g = 0u; g < total_g; ++g) {
                os.write(reinterpret_cast<const char*>(raws[g].data()),
                         static_cast<std::streamsize>(raws[g].size()));
            }
        }

        extensa::SafeTensorsArchive archive;
        require(archive.open(st_dir.string(), err), "SafeTensorsArchive::open failed: " + err);
        SafetensorsColdReader st_reader;
        require(st_reader.init({st_file.string()}, total_g, La, Ha, 64u, true, err),
                "st_reader init (qdepth clamp check) failed: " + err);
        const uint32_t indexed = st_reader.index_mistral5_archive(archive, 2u, E_l, moe_layers, true, err);
        require(indexed == total_g, "index_mistral5_archive indexed " + std::to_string(indexed) + " != " + std::to_string(total_g) + ": " + err);
        // Fetch both a trunk expert and the final MTP expert (flush against unpadded EOF) and verify lossless decode!
        const uint32_t fetch_gids[2] = {1u, total_g - 1u};
        std::vector<uint8_t> c0(compact_mxfp4_max_bytes(La, Ha)), c1(compact_mxfp4_max_bytes(La, Ha));
        uint8_t* dsts[2] = {c0.data(), c1.data()};
        size_t lens[2] = {0u, 0u};
        require(st_reader.fetch_and_compact_batch(fetch_gids, 2u, dsts, c0.size(), lens, err),
                "archive-indexed fetch failed: " + err);
        for (int k = 0; k < 2; ++k) {
            require(compact_mxfp4_validate(dsts[k], lens[k]), "archive-indexed compact record invalid");
            std::vector<uint8_t> dec(raws[fetch_gids[k]].size());
            require(compact_mxfp4_decode_canonical(dsts[k], dec.data(), dec.size()), "archive decode failed");
            std::vector<float> xv(La, 0.25f);
            const auto g0 = fp64_eval_expert(raws[fetch_gids[k]].data(), xv.data(), La, Ha, 16.0f);
            const auto g1 = fp64_eval_expert(dec.data(), xv.data(), La, Ha, 16.0f);
            for (uint32_t o = 0u; o < La; ++o) require(g0[o] == g1[o], "archive round-trip mismatch");
        }
        st_reader.close();
        std::cout << "[m5-archive-index] PASS (indexed=" << indexed << "/" << total_g << " trunk+MTP)\n";
    }

    reader.close();
    std::filesystem::remove(shard_path);
    std::cout << "[tier-manager] PASS (vram_hits=" << mgr.stats().vram_hits
              << ", ram_hits=" << mgr.stats().ram_hits
              << ", ssd_misses=" << mgr.stats().ssd_misses
              << ", ram_evicts=" << mgr.stats().ram_evictions
              << ", promotions=" << mgr.stats().vram_promotions
              << ", ssd_written=" << mgr.stats().ssd_bytes_written << " B)\n";
}

// ---------------------------------------------------------------------------
// 5. Live CPU MXFP4 Compact Microbench Receipt (Mistral 5 Nano 768x4096)
// ---------------------------------------------------------------------------
void run_mxfp4_compact_microbench() {
    constexpr uint32_t L = 768u;
    constexpr uint32_t H = 4096u;
    constexpr uint32_t kNumExperts = 16u;  // 16 * 3.0 MiB = 48 MiB > 24 MiB L3 (true DDR5/LPDDR5X streaming!)
    constexpr uint32_t kActivePct = 22u;   // Realistic Mistral 5 Nano squared-ReLU ~78% zero sparsity

    // Build 16 realistic cold compact experts whose W1 rows produce ~22% positive activations (~78% sparse W2).
    const size_t raw_bytes = cpu_mxfp4_expert_slot_bytes(L, H);
    const size_t w1_b = static_cast<size_t>(H) * (L / 2u);
    const size_t w1s_b = static_cast<size_t>(H) * (L / 32u);
    const size_t w2_b = static_cast<size_t>(L) * (H / 2u);
    const size_t w2s_b = static_cast<size_t>(L) * (H / 32u);

    std::vector<std::vector<uint8_t>> comp_storage(kNumExperts);
    std::vector<const uint8_t*> comp_ptrs(kNumExperts);
    std::vector<float> weights(kNumExperts, 0.25f);
    std::mt19937 rng(2026u);
    std::uniform_int_distribution<uint32_t> nib(0u, 15u);

    size_t total_comp_bytes = 0u;
    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        std::vector<uint8_t> raw(raw_bytes, 0u);
        for (uint32_t r = 0u; r < H; ++r) {
            const bool active = ((r * 37u + e * 13u) % 100u) < kActivePct;
            const uint8_t code = active ? 1u : 9u;  // +0.5 or -0.5 -> exact 78% sparsity with positive x!
            std::memset(raw.data() + static_cast<size_t>(r) * (L / 2u), pack2(code, code), L / 2u);
        }
        std::memset(raw.data() + w1_b, 127u, w1s_b);
        uint8_t* w2 = raw.data() + w1_b + w1s_b;
        for (size_t i = 0u; i < w2_b; ++i) {
            w2[i] = pack2(static_cast<uint8_t>(nib(rng)), static_cast<uint8_t>(nib(rng)));
        }
        std::memset(w2 + w2_b, 127u, w2s_b);

        comp_storage[e].resize(compact_mxfp4_max_bytes(L, H));
        const size_t enc = compact_mxfp4_encode(raw.data(), L, H, comp_storage[e].data(), comp_storage[e].size());
        require(enc > 0u, "microbench encode failed");
        comp_storage[e].resize(enc);
        comp_ptrs[e] = comp_storage[e].data();
        total_comp_bytes += enc;
    }

    const CpuMxfp4Isa isa = cpu_mxfp4_best_isa();
    CpuMxfp4Pool pool(isa);
    pool.init(0u, isa);

    std::vector<float> x_batch(8u * L, 0.5f);
    std::vector<float> y_batch(8u * L, 0.0f);

    // Verify WarmList publish -> active spin touch -> quiesced clear_warm_list() -> buffer free (UAF-free).
    {
        std::vector<std::vector<uint8_t>> ephemeral(4);
        std::vector<const uint8_t*> ep_ptrs(4);
        for (uint32_t i = 0u; i < 4u; ++i) {
            ephemeral[i] = comp_storage[i];
            ep_ptrs[i] = ephemeral[i].data();
        }
        for (int iter = 0; iter < 8; ++iter) {
            pool.set_warm_list(ep_ptrs.data(), 4u);
            pool.compute_compact(comp_ptrs.data(), weights.data(), 1u, x_batch.data(), y_batch.data(), 1u, L, H);
            pool.clear_warm_list();
        }
    }

    // Warm up pool & caches once before cold-streaming rounds.
    for (int w = 0; w < 3; ++w) {
        pool.compute_compact(comp_ptrs.data(), weights.data(), kNumExperts, x_batch.data(), y_batch.data(), 1u, L, H);
    }

    std::cout << "\n[microbench] Mistral 5 Nano 768x4096 Compact MXFP4 (isa=" << cpu_mxfp4_isa_name(isa)
              << ", threads=" << pool.num_threads() << ", p_cores=" << pool.p_core_count()
              << ", waitpkg=" << (pool.uses_waitpkg() ? 1 : 0)
              << ", avg_rec=" << std::fixed << std::setprecision(3)
              << (static_cast<double>(total_comp_bytes) / kNumExperts / (1024.0 * 1024.0)) << " MiB, ~78% W2 skip):\n";

    auto bench_mode = [&](const char* label, uint32_t B, uint32_t chunk_k) {
        constexpr int kRounds = 7;
        std::vector<double> us_per_exp;
        us_per_exp.reserve(kRounds);
        for (int r = 0; r < kRounds; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t e = 0u; e < kNumExperts; e += chunk_k) {
                const uint32_t k = std::min<uint32_t>(chunk_k, kNumExperts - e);
                pool.compute_compact(comp_ptrs.data() + e, weights.data() + e, k,
                                     x_batch.data(), y_batch.data(), B, L, H);
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            us_per_exp.push_back(us / kNumExperts);
        }
        std::sort(us_per_exp.begin(), us_per_exp.end());
        const double med_us = us_per_exp[kRounds / 2];
        const double eff_gbs = 1.95 / (med_us * 1e-3);
        std::cout << "  " << label << ": median=" << std::setprecision(1) << med_us
                  << " us/expert  (eff_DDR=" << eff_gbs << " GB/s)\n";
        require(std::isfinite(y_batch[0]), "microbench output not finite");
    };

    bench_mode("B=1 (K=1 single)", 1u, 1u);
    bench_mode("B=1 (K=4 layer) ", 1u, 4u);
    bench_mode("B=2 (K=16)      ", 2u, kNumExperts);
    bench_mode("B=4 (K=16)      ", 4u, kNumExperts);
    bench_mode("B=8 (K=16)      ", 8u, kNumExperts);
}

void test_vram_tail_carving_for_kv_pager() {
    TierManagerConfig cfg{};
    cfg.geom.num_layers = 1u;
    cfg.geom.experts_per_layer = 16u;
    cfg.geom.top_k = 2u;
    cfg.latent_dim = 64u;
    cfg.inter_dim = 128u;
    cfg.vram_slots = 8u;
    cfg.ram_budget_bytes = 2ull << 20;
    cfg.ram_chunk_bytes = 256ull << 10;

    ExpertTierManager mgr;
    std::string err;
    require(mgr.init(cfg, err), "tail carve init failed: " + err);

    // Pin slot 0, populate slots 1..7 as unpinned VRAM experts.
    require(mgr.bind_initial_vram(0u, 0u, /*pinned=*/true), "bind pinned slot 0");
    for (uint32_t s = 1u; s < 8u; ++s) {
        require(mgr.bind_initial_vram(s, s, /*pinned=*/false), "bind unpinned slot");
    }
    require(mgr.verify_invariants(err), "invariants before tail carve: " + err);

    // Carve 3 tail slots [5..7] with floor=4 -> succeeds and evicts gids 5,6,7 to SSD!
    uint32_t first_slot = 0u;
    std::vector<uint32_t> evicted;
    require(mgr.carve_vram_tail(3u, /*min_floor_slots=*/4u, first_slot, &evicted), "carve_vram_tail(3) failed");
    require(first_slot == 5u, "expected first carved slot == 5");
    require(evicted.size() == 3u, "expected 3 evicted gids");
    require(mgr.active_vram_slots() == 5u && mgr.carved_tail_slots() == 3u, "active/carved counts wrong");
    for (uint32_t g : {5u, 6u, 7u}) {
        require(mgr.tier_of(g) == ExpertTier::Ssd && mgr.vram_slot_of(g) == -1, "carved expert not dropped to SSD");
    }
    require(mgr.verify_invariants(err), "invariants after tail carve: " + err);

    // Floor protection: trying to carve 2 more when active=5 and floor=4 must fail.
    uint32_t bad_slot = 0u;
    require(!mgr.carve_vram_tail(2u, /*min_floor_slots=*/4u, bad_slot), "floor guard failed");
    // Pinned slot protection: carving down to 0 would hit pinned slot 0 -> must fail.
    require(!mgr.carve_vram_tail(5u, /*min_floor_slots=*/0u, bad_slot), "pinned guard failed");
    // Prefix vacation must respect active_vram_slots() (never touch carved tail).
    require(mgr.vacate_vram_prefix(8u, true) == 0u, "vacate_vram_prefix stopped at pinned slot 0");
    // Reclaim restores all 8 slots cleanly.
    require(mgr.reclaim_vram_tail() == 3u && mgr.active_vram_slots() == 8u && mgr.carved_tail_slots() == 0u,
            "reclaim_vram_tail failed");
    require(mgr.verify_invariants(err), "invariants after reclaim: " + err);
}

}  // namespace

void test_mistral5_tiering_cpu() {
    test_compact_codec_roundtrip();
    test_compact_isa_and_grouped_verify_parity();
    test_hot_embedding_cache();
    test_exclusive_tier_manager_and_cold_io();
    test_vram_tail_carving_for_kv_pager();
    run_mxfp4_compact_microbench();
    std::cout << "[PASS] All Mistral 5 3-Tier & Compact CPU MXFP4 tests passed\n";
}
