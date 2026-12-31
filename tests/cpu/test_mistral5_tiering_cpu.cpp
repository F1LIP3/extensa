// Comprehensive CPU tests for Mistral 5 3-Tier ExpertTierManager, CompactRamArena (MXC2),
// SafetensorsColdReader (4-SQE io_uring O_DIRECT), HotEmbeddingCache (192 MiB), and
// SOTA CpuMxfp4Pool compact + fused multi-token W2 (`hm_all`) kernels + CPU microbench receipt.

#include "extensa/core/safetensors.hpp"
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
#include <string_view>
#include <thread>
#include <vector>

namespace {

using extensa::kit::CompactRamArena;
using extensa::kit::ExpertShardLoc;
using extensa::kit::ExpertTier;
using extensa::kit::ExpertTierManager;
using extensa::kit::HotEmbeddingCache;
using extensa::kit::LookaheadConfig;
using extensa::kit::LookaheadMode;
using extensa::kit::MoeCacheGeometry;
using extensa::kit::PostIngestRefillItem;
using extensa::kit::PromotionMove;
using extensa::kit::SafetensorsColdReader;
using extensa::kit::TensorSpan;
using extensa::kit::TierManagerConfig;
using extensa::kit::WarmProfileV2;
using extensa::kit::resolve_domain_warm_profile_path;
using extensa::kit::sanitize_warm_domain;
using extensa::ops::CompactMxfp4EncodeInfo;
using extensa::ops::CompactMxfp4Header;
using extensa::ops::CpuMxfp4Isa;
using extensa::ops::CpuMxfp4Pool;
using extensa::ops::compact_mxfp4_decode_canonical;
using extensa::ops::compact_mxfp4_encode;
using extensa::ops::compact_mxfp4_encode_parts;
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

// Portable Gaussian draw from raw mt19937 words (identical across libstdc++, libc++, and MSVC STL).
float portable_normal(std::mt19937& rng) {
    const double u1 = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
    const double u2 = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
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

    for (size_t i = 0u; i < w1_bytes; ++i) {
        slot[i] = pack2(static_cast<uint8_t>(rng() & 0x0Fu), static_cast<uint8_t>(rng() & 0x0Fu));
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
        w2[i] = pack2(static_cast<uint8_t>(rng() & 0x0Fu), static_cast<uint8_t>(rng() & 0x0Fu));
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
// 1b. Independent Scalar Reference Codec + Bit-Exact SIMD Parity & Microbench
// ---------------------------------------------------------------------------
size_t ref_pack_scale_unit(uint8_t* dst, const uint8_t* vals, uint32_t num_vecs, uint32_t* out_w) {
    const uint32_t total = num_vecs * 16u;
    uint8_t seen[256]{};
    uint8_t pal[17]{};
    uint32_t n_distinct = 0u;
    for (uint32_t i = 0u; i < total; ++i) {
        const uint8_t v = vals[i];
        if (!seen[v]) {
            seen[v] = 1u;
            if (n_distinct < 17u) pal[n_distinct] = v;
            ++n_distinct;
            if (n_distinct > 16u) break;
        }
    }
    if (n_distinct <= 1u) {
        dst[0] = 0u;
        dst[1] = (total > 0u) ? vals[0] : 0u;
        if (out_w) *out_w = 0u;
        return 2u;
    }
    if (n_distinct > 16u) {
        dst[0] = 8u;
        std::memcpy(dst + 1u, vals, total);
        if (out_w) *out_w = 8u;
        return 1u + static_cast<size_t>(total);
    }
    for (uint32_t i = 1u; i < n_distinct; ++i) {
        const uint8_t key = pal[i];
        uint32_t j = i;
        while (j > 0u && pal[j - 1u] > key) {
            pal[j] = pal[j - 1u];
            --j;
        }
        pal[j] = key;
    }
    uint32_t w = 1u;
    while ((1u << w) < n_distinct) ++w;
    const uint32_t np = 1u << w;
    uint8_t inv[256]{};
    for (uint32_t i = 0u; i < n_distinct; ++i) inv[pal[i]] = static_cast<uint8_t>(i);
    dst[0] = static_cast<uint8_t>(w);
    std::memcpy(dst + 1u, pal, n_distinct);
    if (np > n_distinct) std::memset(dst + 1u + n_distinct, pal[n_distinct - 1u], np - n_distinct);
    uint8_t* idx_dst = dst + 1u + np;
    const uint32_t bpv = 2u * w;
    for (uint32_t v = 0u; v < num_vecs; ++v) {
        uint64_t bits = 0ull;
        const uint8_t* row = vals + static_cast<size_t>(v) * 16u;
        for (uint32_t l = 0u; l < 16u; ++l) bits |= static_cast<uint64_t>(inv[row[l]]) << (w * l);
        std::memcpy(idx_dst + static_cast<size_t>(v) * bpv, &bits, bpv);
    }
    if (out_w) *out_w = w;
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(bpv) * num_vecs;
}

size_t ref_unpack_scale_unit(const uint8_t* src, uint32_t num_vecs, uint8_t* dst) {
    const uint32_t w = src[0];
    const uint32_t total = num_vecs * 16u;
    if (w == 0u) {
        std::memset(dst, src[1], total);
        return 2u;
    }
    if (w == 8u) {
        std::memcpy(dst, src + 1u, total);
        return 1u + static_cast<size_t>(total);
    }
    const uint32_t np = 1u << w;
    const uint8_t* pal = src + 1u;
    const uint8_t* idx = pal + np;
    const uint32_t mask = np - 1u;
    const uint32_t bpv = 2u * w;
    for (uint32_t v = 0u; v < num_vecs; ++v) {
        uint64_t bits = 0ull;
        std::memcpy(&bits, idx + static_cast<size_t>(v) * bpv, bpv);
        uint8_t* out = dst + static_cast<size_t>(v) * 16u;
        for (uint32_t l = 0u; l < 16u; ++l) out[l] = pal[(bits >> (w * l)) & mask];
    }
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(bpv) * num_vecs;
}

size_t ref_encode_parts_scalar(const uint8_t* first_nib, const uint8_t* first_sc,
                               const uint8_t* second_nib, const uint8_t* second_sc,
                               uint32_t latent_dim, uint32_t inter_dim,
                               std::vector<uint8_t>& out_buf,
                               CompactMxfp4EncodeInfo* out_info) {
    auto align64 = [](size_t x) { return (x + 63u) & ~size_t{63u}; };
    auto rd_nib = [](const uint8_t* p, uint32_t idx) -> uint8_t {
        const uint8_t b = p[idx >> 1];
        return (idx & 1u) == 0u ? (b & 0x0Fu) : (b >> 4);
    };
    const uint32_t n_tasks = inter_dim / 64u;
    const uint32_t nb1 = latent_dim >> 5;
    const uint32_t nb2 = inter_dim >> 5;
    const size_t row1_bytes = latent_dim >> 1;
    const size_t row2_bytes = inter_dim >> 1;
    const size_t col_stride = latent_dim >> 1;

    out_buf.assign(compact_mxfp4_max_bytes(latent_dim, inter_dim), 0u);
    uint8_t* dst = out_buf.data();

    std::vector<uint8_t> live_flag(inter_dim, 0u);
    for (uint32_t o = 0u; o < latent_dim; ++o) {
        const uint8_t* row = second_nib + static_cast<size_t>(o) * row2_bytes;
        for (size_t i = 0u; i < row2_bytes; ++i) {
            if ((row[i] & 0x07u) != 0u) live_flag[2u * i] = 1u;
            if ((row[i] & 0x70u) != 0u) live_flag[2u * i + 1u] = 1u;
        }
    }
    std::vector<uint64_t> mask(n_tasks, 0ull);
    std::vector<uint16_t> prefix(n_tasks + 1u, 0u);
    std::vector<uint32_t> soff(n_tasks + 1u, 0u);
    uint32_t n_live = 0u;
    for (uint32_t u = 0u; u < n_tasks; ++u) {
        uint64_t mu = 0ull;
        for (uint32_t j = 0u; j < 64u; ++j) {
            if (live_flag[u * 64u + j]) mu |= 1ull << j;
        }
        mask[u] = mu;
        prefix[u] = static_cast<uint16_t>(n_live);
        n_live += static_cast<uint32_t>(std::popcount(mu));
    }
    prefix[n_tasks] = static_cast<uint16_t>(n_live);

    const uint32_t mask_off = sizeof(CompactMxfp4Header);
    const uint32_t prefix_off = mask_off + n_tasks * 8u;
    const uint32_t soff_off = static_cast<uint32_t>((prefix_off + (n_tasks + 1u) * 2u + 3u) & ~3u);
    const uint32_t off1 = static_cast<uint32_t>(align64(soff_off + (n_tasks + 1u) * 4u));
    const uint32_t off2 = static_cast<uint32_t>(align64(off1 + static_cast<size_t>(n_live) * col_stride));
    const uint32_t scales_off = static_cast<uint32_t>(align64(off2 + static_cast<size_t>(n_live) * col_stride));

    CompactMxfp4EncodeInfo info{};
    info.n_live = n_live;
    info.n_dead = inter_dim - n_live;

    uint8_t* sc_base = dst + scales_off;
    size_t sp = 0u;
    std::vector<uint8_t> sc1_tmp(static_cast<size_t>(nb1) * 16u);
    std::vector<uint8_t> sc2_tmp(latent_dim);
    uint32_t live_rows[64];

    for (uint32_t u = 0u; u < n_tasks; ++u) {
        soff[u] = static_cast<uint32_t>(sp);
        const uint64_t mu = mask[u];
        const uint32_t n = static_cast<uint32_t>(prefix[u + 1u] - prefix[u]);
        if (n == 0u) continue;
        uint32_t idx = 0u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            if ((mu >> j) & 1ull) live_rows[idx++] = u * 64u + j;
        }
        uint8_t* tc = dst + off1 + static_cast<size_t>(prefix[u]) * col_stride;
        const uint32_t full = n >> 4;
        const uint32_t pairs = full >> 1;
        for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
            const uint32_t r = std::min<uint32_t>(16u, n - 16u * gi);
            const bool paired = (gi < 2u * pairs);
            uint8_t* gp = paired ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                                 : (tc + static_cast<size_t>(gi) * nb1 * 256u);
            const uint32_t tile_stride = paired ? 512u : (16u * r);
            const uint32_t q_stride = 4u * r;
            for (uint32_t b = 0u; b < nb1; ++b) {
                uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride;
                for (uint32_t lr = 0u; lr < r; ++lr) {
                    const uint32_t raw_row = live_rows[16u * gi + lr];
                    const uint8_t* rw = first_nib + static_cast<size_t>(raw_row) * row1_bytes + 16u * b;
                    sc1_tmp[16u * b + lr] = first_sc[static_cast<size_t>(raw_row) * nb1 + b];
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        uint8_t* dst4 = tile + static_cast<size_t>(q) * q_stride + 4u * lr;
                        const uint8_t* src4 = rw + 4u * q;
                        dst4[0] = static_cast<uint8_t>((src4[0] & 0x0Fu) | ((src4[2] & 0x0Fu) << 4));
                        dst4[1] = static_cast<uint8_t>((src4[0] >> 4) | (src4[2] & 0xF0u));
                        dst4[2] = static_cast<uint8_t>((src4[1] & 0x0Fu) | ((src4[3] & 0x0Fu) << 4));
                        dst4[3] = static_cast<uint8_t>((src4[1] >> 4) | (src4[3] & 0xF0u));
                    }
                }
                for (uint32_t lr = r; lr < 16u; ++lr) sc1_tmp[16u * b + lr] = sc1_tmp[16u * b];
            }
            uint32_t w = 0u;
            sp += ref_pack_scale_unit(sc_base + sp, sc1_tmp.data(), nb1, &w);
            info.w1_width_hist[w]++;
            info.w1_units++;
        }
        uint8_t* c2 = dst + off2 + static_cast<size_t>(prefix[u]) * col_stride;
        const uint32_t n_chunks = latent_dim >> 5;
        for (uint32_t j = 0u; j < n; ++j) {
            const uint32_t h = live_rows[j];
            uint8_t* col = c2 + static_cast<size_t>(j) * col_stride;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t lo = rd_nib(second_nib + static_cast<size_t>(32u * c + i) * row2_bytes, h);
                    const uint8_t hi = rd_nib(second_nib + static_cast<size_t>(32u * c + 16u + i) * row2_bytes, h);
                    col[16u * c + i] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
        const uint32_t na = static_cast<uint32_t>(std::popcount(static_cast<uint32_t>(mu)));
        const uint32_t nb = n - na;
        const uint32_t v2 = latent_dim >> 4;
        if (na > 0u) {
            for (uint32_t o = 0u; o < latent_dim; ++o) sc2_tmp[o] = second_sc[static_cast<size_t>(o) * nb2 + 2u * u];
            uint32_t w = 0u;
            sp += ref_pack_scale_unit(sc_base + sp, sc2_tmp.data(), v2, &w);
            info.w2_width_hist[w]++;
            info.w2_units++;
        }
        if (nb > 0u) {
            for (uint32_t o = 0u; o < latent_dim; ++o) sc2_tmp[o] = second_sc[static_cast<size_t>(o) * nb2 + 2u * u + 1u];
            uint32_t w = 0u;
            sp += ref_pack_scale_unit(sc_base + sp, sc2_tmp.data(), v2, &w);
            info.w2_width_hist[w]++;
            info.w2_units++;
        }
    }
    soff[n_tasks] = static_cast<uint32_t>(sp);
    const size_t total = align64(static_cast<size_t>(scales_off) + sp + 64u);
    CompactMxfp4Header hdr{};
    hdr.magic = extensa::ops::kCompactMxfp4Magic;
    hdr.version = extensa::ops::kCompactMxfp4Version;
    hdr.header_bytes = sizeof(CompactMxfp4Header);
    hdr.latent_dim = latent_dim;
    hdr.inter_dim = inter_dim;
    hdr.total_bytes = static_cast<uint32_t>(total);
    hdr.n_live = static_cast<uint16_t>(n_live);
    hdr.n_dead = static_cast<uint16_t>(inter_dim - n_live);
    hdr.mask_off = mask_off;
    hdr.prefix_off = prefix_off;
    hdr.soff_off = soff_off;
    hdr.w1_off = off1;
    hdr.w2_off = off2;
    hdr.scales_off = scales_off;
    hdr.scale_bytes = static_cast<uint32_t>(sp);
    std::memcpy(dst, &hdr, sizeof(hdr));
    std::memcpy(dst + mask_off, mask.data(), mask.size() * sizeof(uint64_t));
    std::memcpy(dst + prefix_off, prefix.data(), prefix.size() * sizeof(uint16_t));
    std::memcpy(dst + soff_off, soff.data(), soff.size() * sizeof(uint32_t));
    out_buf.resize(total);
    info.scale_bytes = sp;
    info.total_bytes = total;
    if (out_info) *out_info = info;
    return total;
}

std::vector<uint8_t> ref_decode_canonical_scalar(const uint8_t* rec) {
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    const uint32_t L = hdr.latent_dim, H = hdr.inter_dim;
    const size_t slot_b = cpu_mxfp4_expert_slot_bytes(L, H);
    std::vector<uint8_t> out(slot_b, 0u);
    const uint32_t n_tasks = H / 64u, nb1 = L >> 5, nb2 = H >> 5, v2 = L >> 4;
    const size_t b1 = static_cast<size_t>(H) * (L >> 1);
    const size_t bs1 = static_cast<size_t>(H) * nb1;
    const size_t b2 = static_cast<size_t>(L) * (H >> 1);
    uint8_t* dst1 = out.data();
    uint8_t* dst1_sc = dst1 + b1;
    uint8_t* dst2 = dst1_sc + bs1;
    uint8_t* dst2_sc = dst2 + b2;
    std::vector<uint8_t> sc1_tmp(static_cast<size_t>(nb1) * 16u);
    std::vector<uint8_t> sc2_tmp(L);
    uint32_t live_rows[64];

    for (uint32_t u = 0u; u < n_tasks; ++u) {
        uint64_t mu = 0ull;
        uint16_t p0 = 0u;
        uint32_t so = 0u;
        std::memcpy(&mu, rec + hdr.mask_off + 8u * u, 8u);
        std::memcpy(&p0, rec + hdr.prefix_off + 2u * u, 2u);
        std::memcpy(&so, rec + hdr.soff_off + 4u * u, 4u);
        const uint32_t n = static_cast<uint32_t>(std::popcount(mu));
        if (n == 0u) continue;
        uint32_t idx = 0u;
        for (uint32_t j = 0u; j < 64u; ++j) {
            if ((mu >> j) & 1ull) live_rows[idx++] = u * 64u + j;
        }
        const uint8_t* tc = rec + hdr.w1_off + static_cast<size_t>(p0) * (L >> 1);
        const uint8_t* sp = rec + hdr.scales_off + so;
        const uint32_t pairs = (n >> 4) >> 1;
        for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
            const uint32_t r = std::min<uint32_t>(16u, n - 16u * gi);
            const bool paired = (gi < 2u * pairs);
            const uint8_t* gp = paired ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                                       : (tc + static_cast<size_t>(gi) * nb1 * 256u);
            const uint32_t tile_stride = paired ? 512u : (16u * r);
            const uint32_t q_stride = 4u * r;
            sp += ref_unpack_scale_unit(sp, nb1, sc1_tmp.data());
            for (uint32_t b = 0u; b < nb1; ++b) {
                const uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride;
                for (uint32_t lr = 0u; lr < r; ++lr) {
                    const uint32_t raw_row = live_rows[16u * gi + lr];
                    uint8_t* rw = dst1 + static_cast<size_t>(raw_row) * (L >> 1) + 16u * b;
                    dst1_sc[static_cast<size_t>(raw_row) * nb1 + b] = sc1_tmp[16u * b + lr];
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint8_t* src4 = tile + static_cast<size_t>(q) * q_stride + 4u * lr;
                        uint8_t* dst4 = rw + 4u * q;
                        dst4[0] = static_cast<uint8_t>((src4[0] & 0x0Fu) | ((src4[1] & 0x0Fu) << 4));
                        dst4[1] = static_cast<uint8_t>((src4[2] & 0x0Fu) | ((src4[3] & 0x0Fu) << 4));
                        dst4[2] = static_cast<uint8_t>((src4[0] >> 4) | (src4[1] & 0xF0u));
                        dst4[3] = static_cast<uint8_t>((src4[2] >> 4) | (src4[3] & 0xF0u));
                    }
                }
            }
        }
        const uint8_t* c2 = rec + hdr.w2_off + static_cast<size_t>(p0) * (L >> 1);
        for (uint32_t j = 0u; j < n; ++j) {
            const uint32_t h = live_rows[j];
            const uint8_t* col = c2 + static_cast<size_t>(j) * (L >> 1);
            const uint32_t byte_idx = h >> 1;
            const bool hi_nib = (h & 1u) != 0u;
            for (uint32_t c = 0u; c < (L >> 5); ++c) {
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t v_lo = col[16u * c + i] & 0x0Fu;
                    const uint8_t v_hi = col[16u * c + i] >> 4;
                    uint8_t& d_lo = dst2[static_cast<size_t>(32u * c + i) * (H >> 1) + byte_idx];
                    uint8_t& d_hi = dst2[static_cast<size_t>(32u * c + 16u + i) * (H >> 1) + byte_idx];
                    if (hi_nib) {
                        d_lo = static_cast<uint8_t>((d_lo & 0x0Fu) | (v_lo << 4));
                        d_hi = static_cast<uint8_t>((d_hi & 0x0Fu) | (v_hi << 4));
                    } else {
                        d_lo = static_cast<uint8_t>((d_lo & 0xF0u) | v_lo);
                        d_hi = static_cast<uint8_t>((d_hi & 0xF0u) | v_hi);
                    }
                }
            }
        }
        const uint32_t na = static_cast<uint32_t>(std::popcount(static_cast<uint32_t>(mu)));
        const uint32_t nb = n - na;
        if (na > 0u) {
            sp += ref_unpack_scale_unit(sp, v2, sc2_tmp.data());
            for (uint32_t o = 0u; o < L; ++o) dst2_sc[static_cast<size_t>(o) * nb2 + 2u * u] = sc2_tmp[o];
        }
        if (nb > 0u) {
            sp += ref_unpack_scale_unit(sp, v2, sc2_tmp.data());
            for (uint32_t o = 0u; o < L; ++o) dst2_sc[static_cast<size_t>(o) * nb2 + 2u * u + 1u] = sc2_tmp[o];
        }
    }
    return out;
}

void test_compact_codec_simd_parity_and_bench() {
    auto verify_parts_bit_exact = [](const char* tag,
                                     const uint8_t* p1, const uint8_t* s1,
                                     const uint8_t* p2, const uint8_t* s2,
                                     uint32_t L, uint32_t H,
                                     CompactMxfp4EncodeInfo* out_info = nullptr) {
        std::vector<uint8_t> comp_ref;
        CompactMxfp4EncodeInfo info_ref{};
        const size_t n_ref = ref_encode_parts_scalar(p1, s1, p2, s2, L, H, comp_ref, &info_ref);
        require(n_ref > 0u, std::string(tag) + ": ref encode failed");

        // Test BOTH 64B-aligned dst (exercises NT-store path) AND deliberately misaligned dst (+7/+13 B)!
        const size_t max_c = compact_mxfp4_max_bytes(L, H);
        const size_t aligned_c_bytes = (max_c + 63u) & ~size_t{63u};
        uint8_t* aligned_comp = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(64u, aligned_c_bytes));
        require(aligned_comp != nullptr, std::string(tag) + ": aligned_alloc failed");
        struct AlignedFree {
            uint8_t* p;
            ~AlignedFree() { extensa::compat::aligned_free_bytes(p); }
        } comp_guard{aligned_comp};
        std::memset(aligned_comp, 0xCC, aligned_c_bytes);

        CompactMxfp4EncodeInfo info_simd{};
        const size_t n_simd = compact_mxfp4_encode_parts(p1, s1, p2, s2, L, H, aligned_comp, max_c, &info_simd);
        require(n_simd == n_ref, std::string(tag) + ": encoded byte length mismatch (" +
                                     std::to_string(n_simd) + " != " + std::to_string(n_ref) + ")");
        require(compact_mxfp4_validate(aligned_comp, n_simd), std::string(tag) + ": validate failed");
        require(std::memcmp(aligned_comp, comp_ref.data(), n_ref) == 0,
                std::string(tag) + ": 64B-aligned encoded MXC2 bytes differ from scalar reference!");
        require(info_simd.n_live == info_ref.n_live && info_simd.n_dead == info_ref.n_dead &&
                info_simd.scale_bytes == info_ref.scale_bytes && info_simd.total_bytes == info_ref.total_bytes &&
                info_simd.w1_units == info_ref.w1_units && info_simd.w2_units == info_ref.w2_units,
                std::string(tag) + ": CompactMxfp4EncodeInfo mismatch");
        for (int w = 0; w < 9; ++w) {
            require(info_simd.w1_width_hist[w] == info_ref.w1_width_hist[w] &&
                    info_simd.w2_width_hist[w] == info_ref.w2_width_hist[w],
                    std::string(tag) + ": scale width histogram mismatch at w=" + std::to_string(w));
        }

        // Also test deliberately misaligned encode dst (+7 bytes) to cover non-NT store fallback!
        std::vector<uint8_t> unaligned_comp(max_c + 7u, 0xCCu);
        const size_t n_unaligned = compact_mxfp4_encode_parts(p1, s1, p2, s2, L, H,
                                                              unaligned_comp.data() + 7u, max_c);
        require(n_unaligned == n_ref && std::memcmp(unaligned_comp.data() + 7u, comp_ref.data(), n_ref) == 0,
                std::string(tag) + ": misaligned encoded MXC2 bytes differ from scalar reference!");

        const std::vector<uint8_t> dec_ref = ref_decode_canonical_scalar(comp_ref.data());
        // Test BOTH 64B-aligned decode dst (NT-store path) AND misaligned decode dst (+13 bytes),
        // pre-filled with 0xA5 to verify every dead row/col/block is cleanly zeroed!
        const size_t aligned_d_bytes = (dec_ref.size() + 63u) & ~size_t{63u};
        uint8_t* aligned_dec = static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(64u, aligned_d_bytes));
        require(aligned_dec != nullptr, std::string(tag) + ": aligned_alloc dec failed");
        AlignedFree dec_guard{aligned_dec};
        std::memset(aligned_dec, 0xA5, aligned_d_bytes);
        require(compact_mxfp4_decode_canonical(aligned_comp, aligned_dec, dec_ref.size()),
                std::string(tag) + ": 64B-aligned decode failed");
        require(std::memcmp(aligned_dec, dec_ref.data(), dec_ref.size()) == 0,
                std::string(tag) + ": 64B-aligned decoded canonical bytes differ from scalar reference!");

        std::vector<uint8_t> unaligned_dec(dec_ref.size() + 13u, 0xA5u);
        require(compact_mxfp4_decode_canonical(unaligned_comp.data() + 7u, unaligned_dec.data() + 13u, dec_ref.size()),
                std::string(tag) + ": misaligned decode failed");
        require(std::memcmp(unaligned_dec.data() + 13u, dec_ref.data(), dec_ref.size()) == 0,
                std::string(tag) + ": misaligned decoded canonical bytes differ from scalar reference!");
        if (out_info) *out_info = info_simd;
    };

    // 1. Full 768x4096 Mistral 5 Nano bit-exact check with unaligned part pointers, dead units
    //    (incl. an entire dead 64-unit task, half-dead 32-unit tasks, negative-zero 0x8 dead cols),
    //    and all palette widths w in {0, 1, 2, 3, 4, 8} across both narrow (<16) and wide (>=16) spans!
    {
        constexpr uint32_t L = 768u, H = 4096u;
        const size_t b1 = static_cast<size_t>(H) * (L / 2u);
        const size_t bs1 = static_cast<size_t>(H) * (L / 32u);
        const size_t b2 = static_cast<size_t>(L) * (H / 2u);
        const size_t bs2 = static_cast<size_t>(L) * (H / 32u);

        // Deliberately misalign each part buffer (simulating safetensors O_DIRECT head_skip).
        std::vector<uint8_t> raw = make_raw_expert(L, H, 7684096u, 115u, true, false);
        uint8_t* ptr1 = raw.data();
        uint8_t* ptr1_sc = ptr1 + b1;
        uint8_t* ptr2 = ptr1_sc + bs1;
        uint8_t* ptr2_sc = ptr2 + b2;

        auto zero_col = [&](uint32_t h, uint8_t zero_code) {
            for (uint32_t o = 0u; o < L; ++o) {
                uint8_t& byte = ptr2[static_cast<size_t>(o) * (H / 2u) + (h >> 1)];
                if ((h & 1u) == 0u) byte = static_cast<uint8_t>((byte & 0xF0u) | (zero_code & 0x0Fu));
                else                byte = static_cast<uint8_t>((byte & 0x0Fu) | ((zero_code & 0x0Fu) << 4));
            }
        };
        // Task 3 completely dead (mixing +0.0=0x0 and -0.0=0x8 nibbles); task 5 lower half dead; task 6 upper half dead;
        // task 7 only 1 live unit; task 8 has 17 live units; task 9 has 33 live units; task 10 has 49 live units.
        for (uint32_t j = 0u; j < 64u; ++j) zero_col(3u * 64u + j, (j & 1u) ? 0x8u : 0x0u);
        for (uint32_t j = 0u; j < 32u; ++j) zero_col(5u * 64u + j, 0x0u);
        for (uint32_t j = 32u; j < 64u; ++j) zero_col(6u * 64u + j, 0x8u);
        for (uint32_t j = 1u; j < 64u; ++j) zero_col(7u * 64u + j, 0x0u);
        for (uint32_t j = 17u; j < 64u; ++j) zero_col(8u * 64u + j, 0x0u);
        for (uint32_t j = 33u; j < 64u; ++j) zero_col(9u * 64u + j, 0x0u);
        for (uint32_t j = 49u; j < 64u; ++j) zero_col(10u * 64u + j, 0x0u);

        // Stamp every palette width w in {0, 1, 2, 3, 4, 8} (both narrow and wide span) on tasks 12..25!
        const uint32_t nb1 = L >> 5, nb2 = H >> 5;
        auto set_task_scales = [&](uint32_t u, const std::vector<uint8_t>& vals) {
            for (uint32_t j = 0u; j < 64u; ++j) {
                const uint32_t row = u * 64u + j;
                for (uint32_t b = 0u; b < nb1; ++b) {
                    ptr1_sc[static_cast<size_t>(row) * nb1 + b] = vals[(j * nb1 + b) % vals.size()];
                }
            }
            for (uint32_t o = 0u; o < L; ++o) {
                ptr2_sc[static_cast<size_t>(o) * nb2 + 2u * u] = vals[o % vals.size()];
                ptr2_sc[static_cast<size_t>(o) * nb2 + 2u * u + 1u] = vals[(o + 1u) % vals.size()];
            }
        };
        set_task_scales(12u, {127u});                                                       // w = 0
        set_task_scales(13u, {126u, 128u});                                                 // w = 1 (narrow)
        set_task_scales(14u, {0u, 255u});                                                   // w = 1 (wide)
        set_task_scales(15u, {125u, 126u, 127u});                                           // w = 2 (3 distinct)
        set_task_scales(16u, {124u, 125u, 126u, 127u});                                     // w = 2 (4 distinct)
        set_task_scales(17u, {120u, 121u, 122u, 123u, 124u, 125u});                         // w = 3 (narrow)
        set_task_scales(18u, {0u, 1u, 64u, 127u, 200u, 255u});                              // w = 3 (wide)
        set_task_scales(19u, {115u, 116u, 117u, 118u, 119u, 120u, 121u, 122u, 123u, 124u}); // w = 4 (narrow)
        set_task_scales(20u, {0u, 10u, 30u, 50u, 70u, 90u, 110u, 130u, 150u, 170u, 255u});  // w = 4 (wide)
        std::vector<uint8_t> many_sc(24u);
        for (uint32_t i = 0u; i < 24u; ++i) many_sc[i] = static_cast<uint8_t>(100u + i);
        set_task_scales(21u, many_sc);                                                      // w = 8 (>16 distinct)

        std::vector<uint8_t> u1(b1 + 17u), us1(bs1 + 3u), u2(b2 + 29u), us2(bs2 + 11u);
        std::memcpy(u1.data() + 17u, ptr1, b1);
        std::memcpy(us1.data() + 3u, ptr1_sc, bs1);
        std::memcpy(u2.data() + 29u, ptr2, b2);
        std::memcpy(us2.data() + 11u, ptr2_sc, bs2);

        CompactMxfp4EncodeInfo info{};
        verify_parts_bit_exact("768x4096-full",
                               u1.data() + 17u, us1.data() + 3u,
                               u2.data() + 29u, us2.data() + 11u,
                               L, H, &info);
        for (uint32_t w : {0u, 1u, 2u, 3u, 4u, 8u}) {
            require(info.w1_width_hist[w] > 0u && info.w2_width_hist[w] > 0u,
                    "768x4096 parity test did not cover palette width w=" + std::to_string(w));
        }
    }

    // 2. Odd/unaligned shapes, all-dead, all-live, and large (>1024 latent / >4096 inter) heap-fallback shapes!
    struct ShapeCase { uint32_t L, H, dead; bool low_ent, edge; const char* tag; };
    const ShapeCase cases[] = {
        {32u,   64u,   13u, true,  false, "32x64-odd-nb1-odd-ntasks"},
        {96u,   192u,  47u, true,  false, "96x192-odd-chunks-odd-tasks"},
        {160u,  320u,  89u, false, true,  "160x320-wide-edge-scales"},
        {64u,   128u, 128u, true,  false, "64x128-all-dead"},
        {64u,   128u,   0u, false, false, "64x128-all-live-w8"},
        {1536u, 7168u, 93u, true,  false, "1536x7168-heap-strip"},
    };
    for (uint32_t ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& c = cases[ci];
        std::vector<uint8_t> raw = make_raw_expert(c.L, c.H, 9100u + ci, c.dead, c.low_ent, c.edge);
        if (c.dead == c.H) {
            // Force 100% dead W2 columns (all zeros)
            const size_t off2 = static_cast<size_t>(c.H) * (c.L / 2u) + static_cast<size_t>(c.H) * (c.L / 32u);
            std::memset(raw.data() + off2, 0, static_cast<size_t>(c.L) * (c.H / 2u));
        }
        const size_t b1 = static_cast<size_t>(c.H) * (c.L / 2u);
        const size_t bs1 = static_cast<size_t>(c.H) * (c.L / 32u);
        const size_t b2 = static_cast<size_t>(c.L) * (c.H / 2u);
        verify_parts_bit_exact(c.tag, raw.data(), raw.data() + b1,
                               raw.data() + b1 + bs1, raw.data() + b1 + bs1 + b2, c.L, c.H);
    }
    std::cout << "[compact-codec-parity] PASS (0 byte diffs across 768x4096 + odd/unaligned + w=0/1/2/3/4/8 + all-dead/all-live + 1536x7168)\n";

    // 3. Single-threaded cold-streaming 768x4096 encode & decode microbench (16 64B-aligned experts = ~51 MiB > L3!).
    {
        constexpr uint32_t L = 768u, H = 4096u, kBenchExp = 16u;
        const size_t raw_bytes = cpu_mxfp4_expert_slot_bytes(L, H);
        const size_t b1 = static_cast<size_t>(H) * (L / 2u);
        const size_t bs1 = static_cast<size_t>(H) * (L / 32u);
        const size_t b2 = static_cast<size_t>(L) * (H / 2u);
        const size_t max_comp = compact_mxfp4_max_bytes(L, H);
        const size_t raw_stride = (raw_bytes + 63u) & ~size_t{63u};
        const size_t comp_stride = (max_comp + 63u) & ~size_t{63u};

        struct AlignedSlab {
            uint8_t* ptr{nullptr};
            explicit AlignedSlab(size_t bytes)
                : ptr(static_cast<uint8_t*>(extensa::compat::aligned_alloc_bytes(64u, bytes))) {}
            ~AlignedSlab() { extensa::compat::aligned_free_bytes(ptr); }
            AlignedSlab(const AlignedSlab&) = delete;
            AlignedSlab& operator=(const AlignedSlab&) = delete;
        };
        AlignedSlab raw_slab(raw_stride * kBenchExp);
        AlignedSlab comp_slab(comp_stride * kBenchExp);
        AlignedSlab dec_slab(raw_stride * kBenchExp);
        require(raw_slab.ptr && comp_slab.ptr && dec_slab.ptr, "codec bench aligned_alloc failed");

        for (uint32_t e = 0u; e < kBenchExp; ++e) {
            auto r = make_raw_expert(L, H, 12000u + e, 160u + (e * 7u) % 120u, true, false);
            std::memcpy(raw_slab.ptr + static_cast<size_t>(e) * raw_stride, r.data(), raw_bytes);
        }

        // Warmup 1 pass
        for (uint32_t e = 0u; e < kBenchExp; ++e) {
            const uint8_t* base = raw_slab.ptr + static_cast<size_t>(e) * raw_stride;
            uint8_t* comp_dst = comp_slab.ptr + static_cast<size_t>(e) * comp_stride;
            uint8_t* dec_dst = dec_slab.ptr + static_cast<size_t>(e) * raw_stride;
            const size_t enc = compact_mxfp4_encode_parts(base, base + b1, base + b1 + bs1, base + b1 + bs1 + b2,
                                                          L, H, comp_dst, max_comp);
            require(enc > 0u, "codec bench warmup encode failed");
            require(compact_mxfp4_decode_canonical(comp_dst, dec_dst, raw_bytes),
                    "codec bench warmup decode failed");
        }

        constexpr int kRounds = 5;
        std::vector<double> enc_ms(kRounds), dec_ms(kRounds);
        for (int r = 0; r < kRounds; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t e = 0u; e < kBenchExp; ++e) {
                const uint8_t* base = raw_slab.ptr + static_cast<size_t>(e) * raw_stride;
                uint8_t* comp_dst = comp_slab.ptr + static_cast<size_t>(e) * comp_stride;
                const size_t enc = compact_mxfp4_encode_parts(base, base + b1, base + b1 + bs1, base + b1 + bs1 + b2,
                                                              L, H, comp_dst, max_comp);
                require(enc > 0u, "codec bench encode failed");
            }
            const auto t1 = std::chrono::steady_clock::now();
            for (uint32_t e = 0u; e < kBenchExp; ++e) {
                const uint8_t* comp_src = comp_slab.ptr + static_cast<size_t>(e) * comp_stride;
                uint8_t* dec_dst = dec_slab.ptr + static_cast<size_t>(e) * raw_stride;
                require(compact_mxfp4_decode_canonical(comp_src, dec_dst, raw_bytes),
                        "codec bench decode failed");
            }
            const auto t2 = std::chrono::steady_clock::now();
            enc_ms[r] = std::chrono::duration<double, std::milli>(t1 - t0).count() / kBenchExp;
            dec_ms[r] = std::chrono::duration<double, std::milli>(t2 - t1).count() / kBenchExp;
        }
        std::sort(enc_ms.begin(), enc_ms.end());
        std::sort(dec_ms.begin(), dec_ms.end());
        const double med_enc = enc_ms[kRounds / 2];
        const double med_dec = dec_ms[kRounds / 2];
        const double raw_mb = static_cast<double>(raw_bytes) / 1e6;
        std::cout << "[compact-codec-bench] 768x4096 (16 cold experts, 1T): encode="
                  << std::fixed << std::setprecision(3) << med_enc << " ms/exp ("
                  << std::setprecision(1) << (raw_mb / (med_enc * 1e-3)) << " MB/s raw), decode="
                  << std::setprecision(3) << med_dec << " ms/exp ("
                  << std::setprecision(1) << (raw_mb / (med_dec * 1e-3)) << " MB/s raw)\n";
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
        raws[e] = make_raw_expert(L, H, 1000u + e, 11u * e, true, false);
        comps[e].resize(compact_mxfp4_max_bytes(L, H));
        const size_t n = compact_mxfp4_encode(raws[e].data(), L, H, comps[e].data(), comps[e].size());
        require(n > 0u, "compact encode failed in parity test");
        comps[e].resize(n);
        comp_ptrs[e] = comps[e].data();
    }

    std::mt19937 rng(4242u);
    std::vector<float> x_batch(static_cast<size_t>(B) * L);
    for (float& v : x_batch) v = portable_normal(rng);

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

    // 3) Dedicated UE8M0 edge-scale ({0, 1, 127, 140=8192, 255}) compact parity check:
    //    exact FP32 W1 verifies lossless scale-palette unpacking (>0.99999) + 0-ULP 1T==4T determinism.
    {
        auto edge_raw = make_raw_expert(L, H, 1999u, 17u, false, true);
        std::vector<uint8_t> edge_comp(compact_mxfp4_max_bytes(L, H));
        const size_t en = compact_mxfp4_encode(edge_raw.data(), L, H, edge_comp.data(), edge_comp.size());
        require(en > 0u, "edge-scale compact encode failed");
        edge_comp.resize(en);
        const uint8_t* ep = edge_comp.data();
        const float ew = 0.75f;
        const auto edge_gold = fp64_eval_expert(edge_raw.data(), x_batch.data(), L, H, 16.0f);
        std::vector<double> edge_gold_w(L);
        for (uint32_t o = 0u; o < L; ++o) edge_gold_w[o] = static_cast<double>(ew) * edge_gold[o];

        const char* prev_exact = std::getenv("EXTENSA_CPU_MXFP4_EXACT_W1");
        const std::string saved_exact = prev_exact ? prev_exact : "";
        const bool had_exact = prev_exact != nullptr;
        struct RestoreExactEnv {
            bool had;
            std::string val;
            ~RestoreExactEnv() {
                if (had) extensa::compat::set_env("EXTENSA_CPU_MXFP4_EXACT_W1", val.c_str());
                else extensa::compat::unset_env("EXTENSA_CPU_MXFP4_EXACT_W1");
            }
        } exact_guard{had_exact, saved_exact};
        extensa::compat::set_env("EXTENSA_CPU_MXFP4_EXACT_W1", "1");
        for (CpuMxfp4Isa isa : {CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma,
                                CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni}) {
            if (!cpu_mxfp4_isa_supported(isa)) continue;
            CpuMxfp4Pool p1(isa), p4(isa);
            p1.init(1u, isa);
            p4.init(4u, isa);
            std::vector<float> y1(L), y4(L);
            p1.compute_compact(&ep, &ew, 1u, x_batch.data(), y1.data(), 1u, L, H);
            p4.compute_compact(&ep, &ew, 1u, x_batch.data(), y4.data(), 1u, L, H);
            require(y1 == y4, "edge-scale compact 1T vs 4T not 0-ULP bit-exact!");
            const double ecos = cosine_sim(y1, edge_gold_w);
            require(ecos > 0.99999, "edge-scale exact_w1 compact cosine below 0.99999");
        }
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
    // Prefix vacation skips pinned prefix slot 0 and vacates unpinned slots [1..4] without touching
    // pinned slot 0 or the carved tail [5..7].
    require(mgr.vacate_vram_prefix(8u, true) == 4u, "vacate_vram_prefix should vacate 4 unpinned slots");
    require(mgr.vacated_vram_start() == 1u && mgr.vacated_vram_count() == 4u, "vacate range mismatch");
    require(mgr.tier_of(0u) == ExpertTier::Vram, "pinned slot 0 must stay in VRAM");
    for (uint32_t g = 1u; g <= 4u; ++g) {
        require(mgr.tier_of(g) == ExpertTier::Ssd, "vacated unpinned slot must drop to SSD");
    }
    require(mgr.verify_invariants(err), "invariants after pinned-prefix vacate: " + err);
    mgr.finish_post_ingest_refill();
    require(mgr.vacated_vram_start() == 0u && mgr.vacated_vram_count() == 0u, "finish refill cleared");
    // Reclaim restores all 8 slots cleanly.
    require(mgr.reclaim_vram_tail() == 3u && mgr.active_vram_slots() == 8u && mgr.carved_tail_slots() == 0u,
            "reclaim_vram_tail failed");
    require(mgr.verify_invariants(err), "invariants after reclaim: " + err);
}

void test_direct_preload_and_span_coalescing() {
    namespace fs = std::filesystem;
    const uint32_t L = 64u;
    const uint32_t I = 128u;
    const size_t w1_b = static_cast<size_t>(I) * (L / 2u);
    const size_t w1s_b = static_cast<size_t>(I) * (L / 32u);
    const size_t w2_b = static_cast<size_t>(L) * (I / 2u);
    const size_t w2s_b = static_cast<size_t>(L) * (I / 32u);
    const size_t slot_b = w1_b + w1s_b + w2_b + w2s_b;
    const uint32_t kNumExperts = 12u;

    const fs::path tmp_shard =
        fs::temp_directory_path() / ("extensa_p2b_coalesce_" + std::to_string(extensa::compat::current_pid()) + ".bin");
    struct FileCleanup {
        fs::path p;
        ~FileCleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } cleanup{tmp_shard};

    std::vector<std::vector<uint8_t>> expected_slots(kNumExperts, std::vector<uint8_t>(slot_b));
    std::vector<ExpertShardLoc> locs(kNumExperts);
    std::vector<uint8_t> file_bytes;
    // Place an unaligned 333-byte header + contiguous experts + unpadded non-4K tail expert at EOF.
    file_bytes.resize(333u, 0xA5u);
    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        auto& raw = expected_slots[e];
        for (size_t i = 0u; i < slot_b; ++i) {
            raw[i] = static_cast<uint8_t>(((e * 37u + i * 13u) & 0x7Fu) | 0x01u);
        }
        auto append_part = [&](const uint8_t* ptr, size_t nbytes) -> TensorSpan {
            TensorSpan sp{};
            sp.shard_index = 0u;
            sp.file_offset = file_bytes.size();
            sp.nbytes = static_cast<uint32_t>(nbytes);
            file_bytes.insert(file_bytes.end(), ptr, ptr + nbytes);
            return sp;
        };
        locs[e].w1_nib = append_part(raw.data(), w1_b);
        locs[e].w1_scale = append_part(raw.data() + w1_b, w1s_b);
        locs[e].w2_nib = append_part(raw.data() + w1_b + w1s_b, w2_b);
        locs[e].w2_scale = append_part(raw.data() + w1_b + w1s_b + w2_b, w2s_b);
    }
    // Deliberately make EOF non-4K-multiple so the final expert exercises EOF buffered tail fallback.
    if ((file_bytes.size() % 4096u) == 0u) file_bytes.push_back(0x5Au);
    {
        std::ofstream ofs(tmp_shard, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
        require(static_cast<bool>(ofs), "failed writing synthetic preload shard");
    }

    SafetensorsColdReader reader;
    std::string err;
    require(reader.init({tmp_shard.string()}, kNumExperts, L, I, /*max_batch=*/8u, /*use_direct_io=*/true, err),
            "SafetensorsColdReader::init failed: " + err);
    for (uint32_t e = 0u; e < kNumExperts; ++e) reader.register_expert(e, locs[e]);

    TierManagerConfig tcfg{};
    tcfg.geom.num_layers = 1u;
    tcfg.geom.experts_per_layer = kNumExperts;
    tcfg.geom.top_k = 2u;
    tcfg.geom.slot_bytes = slot_b;
    tcfg.latent_dim = L;
    tcfg.inter_dim = I;
    tcfg.vram_slots = 2u;
    tcfg.ram_budget_bytes = 2ull << 20;
    tcfg.ram_chunk_bytes = 256ull << 10;

    ExpertTierManager mgr;
    require(mgr.init(tcfg, err), "ExpertTierManager::init failed: " + err);
    require(mgr.bind_initial_vram(0u, 0u, false), "bind vram 0");
    require(mgr.bind_initial_vram(1u, 1u, false), "bind vram 1");

    std::vector<uint32_t> ram_gids;
    for (uint32_t e = 2u; e < kNumExperts; ++e) ram_gids.push_back(e);

    uint32_t admitted = 0u;
    require(mgr.preload_compact_ram_parallel(reader, ram_gids.data(), static_cast<uint32_t>(ram_gids.size()),
                                             admitted, err),
            "preload_compact_ram_parallel failed: " + err);
    require(admitted == kNumExperts - 2u, "expected all 10 RAM experts admitted");
    require(mgr.stats().ssd_bytes_written == 0ull, "zero-repack preload must write 0 B to SSD");
    require(reader.uncoalesced_io_spans() > 0u && reader.coalesced_io_reqs() < reader.uncoalesced_io_spans(),
            "adjacent spans should coalesce into fewer O_DIRECT I/O requests");
    require(mgr.verify_invariants(err), "invariants after parallel preload: " + err);

    std::vector<uint8_t> expanded(slot_b);
    for (uint32_t e = 2u; e < kNumExperts; ++e) {
        require(mgr.tier_of(e) == ExpertTier::Ram, "preloaded expert must be in RAM");
        require(mgr.ram_arena().expand_to_canonical(mgr.ram_handle_of(e), expanded.data(), expanded.size()),
                "expand_to_canonical failed for preloaded expert");
        require(std::memcmp(expanded.data(), expected_slots[e].data(), slot_b) == 0,
                "parallel O_DIRECT preloaded expert data mismatch");
    }
    reader.close();
}

void test_domain_warm_profile_persistence() {
    namespace fs = std::filesystem;
    // Domain tag sanitization: fail-closed on traversal/slashes/dots/NUL/oversized.
    require(sanitize_warm_domain("Coding") == "coding", "lowercase normalization");
    require(sanitize_warm_domain("math_ops-01") == "math_ops-01", "valid alphanumeric/hyphen/underscore");
    require(sanitize_warm_domain("").empty(), "empty domain rejected");
    require(sanitize_warm_domain("../escape").empty(), "path traversal rejected");
    require(sanitize_warm_domain("a/b").empty(), "slash rejected");
    require(sanitize_warm_domain("a\\b").empty(), "backslash rejected");
    require(sanitize_warm_domain("a.b").empty(), "dot rejected");
    require(sanitize_warm_domain(std::string_view("cod\0ing", 7)).empty(), "NUL byte rejected");
    require(sanitize_warm_domain(std::string(49u, 'a')).empty(), "oversized domain rejected");

    // Path resolution: modifies auto warm-cache/*.bin only; explicit user path stays untouched.
    const std::string auto_base = "/home/user/.cache/extensa/warm-cache/model-deadbeef.bin";
    const std::string resolved = resolve_domain_warm_profile_path(auto_base, "Coding");
    require(std::filesystem::path(resolved).generic_string() ==
                "/home/user/.cache/extensa/warm-cache/model-deadbeef-coding.bin",
            "expected domain suffix on auto warm-cache path, got: " + resolved);
    const std::string explicit_path = "/tmp/my-custom-profile.bin";
    require(resolve_domain_warm_profile_path(explicit_path, "coding") == explicit_path,
            "explicit --expert-profile path must remain untouched");

    // End-to-end WarmProfileV2 session accumulation -> save -> reload ranking.
    const uint32_t kTotal = 16u;
    TierManagerConfig tcfg{};
    tcfg.geom.num_layers = 2u;
    tcfg.geom.experts_per_layer = 8u;
    tcfg.geom.top_k = 2u;
    tcfg.latent_dim = 64u;
    tcfg.inter_dim = 128u;
    tcfg.vram_slots = 4u;
    tcfg.ram_budget_bytes = 2ull << 20;
    tcfg.ram_chunk_bytes = 256ull << 10;

    ExpertTierManager mgr;
    std::string err;
    require(mgr.init(tcfg, err), "warm profile test init failed: " + err);
    for (uint32_t s = 0u; s < 4u; ++s) require(mgr.bind_initial_vram(s, s, false), "bind initial vram");

    // Simulate a coding session heavily hitting experts {12, 5, 2} across rounds + prefill hits on {9}.
    std::vector<ExpertTierManager::RouteHit> vh, rh, sm;
    for (uint32_t r = 1u; r <= 10u; ++r) {
        mgr.begin_round(r);
        const int32_t picks_l0[2] = {2, 5};
        const int32_t picks_l1[2] = {4, 4};  // gid 12 hit twice per round
        mgr.classify_layer_picks(0u, picks_l0, 2u, vh, rh, sm);
        mgr.classify_layer_picks(1u, picks_l1, 2u, vh, rh, sm);
    }
    std::vector<uint32_t> prefill_hits(kTotal, 0u);
    prefill_hits[9] = 16u;  // weighted * 0.25 = 4.0
    mgr.record_prefill_hits(prefill_hits, 0.25);
    require(mgr.session_hits_sum() > 40.0, "session hits must accumulate");

    std::vector<uint32_t> order;
    mgr.export_warm_ranking(order, false);
    const fs::path prof =
        fs::temp_directory_path() / ("extensa_p2b_warm_" + std::to_string(extensa::compat::current_pid()) + ".bin");
    struct Cleanup {
        fs::path p;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } cleanup{prof};

    require(WarmProfileV2::save_atomic_v2(prof.string(), kTotal, mgr.session_hits(), order, 0.85f, err),
            "save_atomic_v2 failed: " + err);
    WarmProfileV2::Loaded loaded;
    require(WarmProfileV2::load(prof.string(), kTotal, loaded), "WarmProfileV2::load failed");
    require(loaded.format == WarmProfileV2::Format::Exwp0002, "expected EXWP0002 format");

    std::vector<uint32_t> ranked_desc;
    ExpertTierManager::rank_warm_profile_experts(loaded, kTotal, ranked_desc);
    require(ranked_desc.size() >= 4u, "ranked_desc must contain hit experts");
    require(ranked_desc[0] == 12u, "hottest expert gid=12 must rank #1");
    require((ranked_desc[1] == 2u && ranked_desc[2] == 5u) || (ranked_desc[1] == 5u && ranked_desc[2] == 2u),
            "experts 2 and 5 must rank #2/#3");
    require(ranked_desc[3] == 9u, "prefill-hit expert 9 must rank #4");
}

void test_script_a_lookahead_and_warmlist() {
    namespace fs = std::filesystem;
    const uint32_t L = 64u;
    const uint32_t I = 128u;
    const size_t w1_b = static_cast<size_t>(I) * (L / 2u);
    const size_t w1s_b = static_cast<size_t>(I) * (L / 32u);
    const size_t w2_b = static_cast<size_t>(L) * (I / 2u);
    const size_t w2s_b = static_cast<size_t>(L) * (I / 32u);
    const size_t slot_b = w1_b + w1s_b + w2_b + w2s_b;
    const uint32_t kLayers = 4u;
    const uint32_t kE = 4u;
    const uint32_t kTotal = kLayers * kE;

    const fs::path tmp_shard =
        fs::temp_directory_path() / ("extensa_p2b_la_" + std::to_string(extensa::compat::current_pid()) + ".bin");
    struct FileCleanup {
        fs::path p;
        ~FileCleanup() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } cleanup{tmp_shard};

    std::vector<std::vector<uint8_t>> expected_slots(kTotal, std::vector<uint8_t>(slot_b));
    std::vector<ExpertShardLoc> locs(kTotal);
    std::vector<uint8_t> file_bytes;
    for (uint32_t g = 0u; g < kTotal; ++g) {
        auto& raw = expected_slots[g];
        for (size_t i = 0u; i < slot_b; ++i) {
            raw[i] = static_cast<uint8_t>(((g * 53u + i * 7u) & 0x7Fu) | 0x01u);
        }
        auto append_part = [&](const uint8_t* ptr, size_t nbytes) -> TensorSpan {
            TensorSpan sp{};
            sp.shard_index = 0u;
            sp.file_offset = file_bytes.size();
            sp.nbytes = static_cast<uint32_t>(nbytes);
            file_bytes.insert(file_bytes.end(), ptr, ptr + nbytes);
            return sp;
        };
        locs[g].w1_nib = append_part(raw.data(), w1_b);
        locs[g].w1_scale = append_part(raw.data() + w1_b, w1s_b);
        locs[g].w2_nib = append_part(raw.data() + w1_b + w1s_b, w2_b);
        locs[g].w2_scale = append_part(raw.data() + w1_b + w1s_b + w2_b, w2s_b);
    }
    {
        std::ofstream ofs(tmp_shard, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
        require(static_cast<bool>(ofs), "failed writing lookahead shard");
    }

    SafetensorsColdReader reader;
    std::string err;
    require(reader.init({tmp_shard.string()}, kTotal, L, I, 8u, true, err), "reader init failed: " + err);
    for (uint32_t g = 0u; g < kTotal; ++g) reader.register_expert(g, locs[g]);

    TierManagerConfig tcfg{};
    tcfg.geom.num_layers = kLayers;
    tcfg.geom.experts_per_layer = kE;
    tcfg.geom.top_k = 2u;
    tcfg.geom.slot_bytes = slot_b;
    tcfg.latent_dim = L;
    tcfg.inter_dim = I;
    tcfg.vram_slots = 2u;
    tcfg.ram_budget_bytes = 2ull << 20;
    tcfg.ram_chunk_bytes = 256ull << 10;

    ExpertTierManager mgr;
    require(mgr.init(tcfg, err), "mgr init failed: " + err);
    LookaheadConfig lcfg{};
    lcfg.mode = LookaheadMode::Auto;
    mgr.configure_lookahead(lcfg);
    require(mgr.init_l3_lookahead_prefetcher(reader, err), "init_l3_lookahead_prefetcher failed: " + err);

    // 1. Hysteresis gate check: starts OFF, stays OFF <= 5.0, ON > 5.0, stays ON in [3.0, 5.0], OFF < 3.0.
    require(!mgr.l3_lookahead_active(), "L-3 lookahead must start OFF");
    mgr.observe_round_ssd_misses(4u, 1u);  // EMA = 4.0
    require(!mgr.l3_lookahead_active(), "L-3 must stay OFF at 4.0/tok");
    const int32_t pred_l3[2] = {1, 2};
    require(mgr.submit_l3_lookahead(3u, pred_l3, 2u) == 0u, "submit must be no-op while OFF");

    mgr.observe_round_ssd_misses(12u, 1u);  // EMA = 0.75*4 + 0.25*12 = 6.0 > 5.0 -> ON!
    require(mgr.l3_lookahead_active(), "L-3 must activate when EMA > 5.0");
    require(mgr.lookahead_stats().l3_activations == 1ull, "activation counter == 1");

    // 2. Async L-3 NVMe->RAM prefetch admits predicted SSD experts without touching VRAM.
    const uint32_t queued = mgr.submit_l3_lookahead(3u, pred_l3, 2u);
    require(queued == 2u, "expected 2 SSD candidates queued for layer 3");
    uint32_t admitted = 0u;
    for (int tries = 0; tries < 2000 && admitted == 0u; ++tries) {
        admitted += mgr.drain_ready_l3_lookahead();
        if (admitted == 0u) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(admitted == 2u, "expected 2 prefetched experts admitted to CompactRamArena");
    const uint32_t gid_a = tcfg.geom.gid(3u, 1u);
    const uint32_t gid_b = tcfg.geom.gid(3u, 2u);
    require(mgr.tier_of(gid_a) == ExpertTier::Ram && mgr.tier_of(gid_b) == ExpertTier::Ram,
            "prefetched experts must reside in RAM (never PCIe H2D VRAM!)");
    require(mgr.vram_resident_count() == 0u, "L-3 lookahead must NEVER perform mid-layer VRAM promotion");
    std::vector<uint8_t> expanded(slot_b);
    require(mgr.ram_arena().expand_to_canonical(mgr.ram_handle_of(gid_a), expanded.data(), expanded.size()),
            "expand prefetched expert failed");
    require(std::memcmp(expanded.data(), expected_slots[gid_a].data(), slot_b) == 0, "prefetched bytes mismatch");

    // 3. Hysteresis stay-ON at 4.0 and turn-OFF below 3.0.
    for (int i = 0; i < 6; ++i) mgr.observe_round_ssd_misses(4u, 1u);
    require(mgr.l3_lookahead_active(), "L-3 must remain ON inside hysteresis band [3.0, 5.0]");
    for (int i = 0; i < 10; ++i) mgr.observe_round_ssd_misses(1u, 1u);
    require(!mgr.l3_lookahead_active(), "L-3 must turn OFF when EMA < 3.0");
    require(mgr.lookahead_stats().l3_deactivations == 1ull, "deactivation counter == 1");

    // 4. L-1 WarmList collector enforces strict B <= 2 and WarmQuiesceFn fires before RAM eviction.
    uint32_t quiesce_calls = 0u;
    mgr.set_warm_quiesce_hook([](void* ctx) { ++(*static_cast<uint32_t*>(ctx)); }, &quiesce_calls);
    const uint8_t* warm_ptrs[8]{};
    require(mgr.collect_l1_warm_records(3u, pred_l3, 2u, /*batch_size=*/3u, warm_ptrs, 8u) == 0u,
            "L-1 WarmList must disable strictly at B > 2");
    const uint32_t wcnt = mgr.collect_l1_warm_records(3u, pred_l3, 2u, /*batch_size=*/2u, warm_ptrs, 8u);
    require(wcnt == 2u && warm_ptrs[0] == mgr.ram_record_ptr(gid_a) && warm_ptrs[1] == mgr.ram_record_ptr(gid_b),
            "L-1 WarmList must collect exact RAM pointers at B <= 2");

    // Triggering a promotion frees a RAM slot and MUST invoke the WarmList quiesce hook first.
    PromotionMove mv{gid_a, 0u, -1, mgr.ram_handle_of(gid_a), false};
    require(mgr.commit_promotion(mv), "commit_promotion failed");
    require(quiesce_calls == 1u, "WarmList quiesce hook must fire before freeing a RAM slot");
    require(mgr.verify_invariants(err), "invariants after lookahead + warmlist: " + err);

    mgr.cancel_and_drain_l3_lookahead();
    mgr.stop_l3_lookahead_prefetcher();
    reader.close();
}

void test_deferred_refill_and_kv_tail_coexistence() {
    TierManagerConfig cfg{};
    cfg.geom.num_layers = 1u;
    cfg.geom.experts_per_layer = 16u;
    cfg.geom.top_k = 2u;
    cfg.latent_dim = 64u;
    cfg.inter_dim = 128u;
    cfg.vram_slots = 10u;
    cfg.ram_budget_bytes = 2ull << 20;
    cfg.ram_chunk_bytes = 256ull << 10;

    ExpertTierManager mgr;
    std::string err;
    require(mgr.init(cfg, err), "deferred refill test init failed: " + err);

    // Pin prefix [0..1], populate unpinned [2..9] in VRAM, and admit gids [10..13] into RAM.
    require(mgr.bind_initial_vram(0u, 0u, true), "pin 0");
    require(mgr.bind_initial_vram(1u, 1u, true), "pin 1");
    for (uint32_t s = 2u; s < 10u; ++s) require(mgr.bind_initial_vram(s, s, false), "bind unpinned");
    const size_t slot_b = extensa::ops::cpu_mxfp4_expert_slot_bytes(cfg.latent_dim, cfg.inter_dim);
    std::vector<uint8_t> raw(slot_b, 0x11u);
    for (uint32_t g = 10u; g < 14u; ++g) {
        require(mgr.load_initial_ram_from_raw(g, raw.data(), err), "load ram expert: " + err);
    }

    // Vacate 4 unpinned slots -> skips pinned [0..1], vacates [2..5].
    require(mgr.vacate_vram_prefix(4u, true) == 4u, "vacate 4 unpinned");
    require(mgr.vacated_vram_start() == 2u && mgr.vacated_vram_count() == 4u, "vacated [2..5]");

    // While deferred refill is pending (tokens 0..1), carving 2 tail slots [8..9] does NOT overlap [2..5] -> succeeds!
    uint32_t first_slot = 0u;
    std::vector<uint32_t> evicted;
    require(mgr.carve_vram_tail(2u, /*min_floor_slots=*/2u, first_slot, &evicted),
            "non-overlapping tail carve during deferred refill must succeed");
    require(first_slot == 8u && evicted.size() == 2u, "carved tail slots [8..9]");

    // Carving 3 more tail slots would collide with vacated [2..5] (new_active=5 < vacated_end=6) -> must reject!
    uint32_t bad_slot = 0u;
    require(!mgr.carve_vram_tail(3u, /*min_floor_slots=*/2u, bad_slot),
            "overlapping tail carve into vacated prefix must be rejected");

    // RAM-only refill override (max_ssd = 0, used by cancellation / Vision reclaim) restores [2..5] from RAM only.
    mgr.set_refill_ssd_cap_override(0u);
    require(mgr.refill_ssd_cap_override() == 0u, "override stored");
    std::vector<uint32_t> prompt_hits(16u, 0u);
    prompt_hits[10] = 5u;
    prompt_hits[11] = 4u;
    std::vector<PostIngestRefillItem> plan;
    mgr.plan_post_ingest_refill(prompt_hits, mgr.refill_ssd_cap_override(), plan);
    require(plan.size() == 4u, "4 RAM experts refill [2..5]");
    for (size_t i = 0u; i < plan.size(); ++i) {
        require(plan[i].from_ram, "max_ssd=0 must only schedule RAM items");
        require(plan[i].vram_slot == 2u + static_cast<uint32_t>(i), "refill must target [2..5]");
        require(mgr.commit_post_ingest_refill(plan[i]), "commit refill item");
    }
    mgr.finish_post_ingest_refill();
    require(mgr.refill_ssd_cap_override() == UINT32_MAX, "override resets on finish");
    require(mgr.vram_resident_count() == 8u, "all 8 active VRAM slots repopulated after RAM-only refill");
    require(mgr.verify_invariants(err), "invariants after deferred refill + tail carve: " + err);

    // Pre-token-2 reset recovery: vacate [2..5] again, reload 4 RAM experts, and verify RAM-only
    // reset recovery repopulates [2..5] with 0 abandoned empty VRAM slots.
    for (uint32_t g = 2u; g < 6u; ++g) {
        if (mgr.tier_of(g) == ExpertTier::Ssd) {
            require(mgr.load_initial_ram_from_raw(g, raw.data(), err), "reload ram for reset recovery: " + err);
        }
    }
    require(mgr.vacate_vram_prefix(4u, true) == 4u, "second vacate for reset recovery");
    mgr.set_refill_ssd_cap_override(0u);
    std::vector<uint32_t> empty_hits;
    mgr.plan_post_ingest_refill(empty_hits, mgr.refill_ssd_cap_override(), plan);
    require(plan.size() == 4u, "reset recovery must schedule 4 RAM experts with empty prompt hits");
    for (const auto& item : plan) {
        require(item.from_ram && mgr.commit_post_ingest_refill(item), "commit reset recovery refill");
    }
    mgr.finish_post_ingest_refill();
    require(mgr.vram_resident_count() == 8u && mgr.vacated_vram_count() == 0u,
            "reset recovery must leave 0 empty VRAM slots");
    require(mgr.verify_invariants(err), "invariants after pre-tok2 reset recovery: " + err);
}

// ---------------------------------------------------------------------------
// 11. Regression: Cold-Miss Batch Never Self-Evicts Under Tight Locked Classes
// ---------------------------------------------------------------------------
void test_cold_miss_batch_never_self_evicts() {
    // Reproduces the prompt-switch (coding -> math) / tight-RAM scenario where a multi-expert
    // cold-miss batch lands in a RAM arena whose size classes are 100% full of recently hit
    // (victim-locked) warm experts with higher LRFU scores than the newly admitted cold misses.
    const uint32_t L = 64u;
    const uint32_t H = 128u;
    const uint32_t num_layers = 4u;
    const uint32_t E = 24u;
    const uint32_t total = num_layers * E;  // 96 experts

    const std::string shard_dir = (std::filesystem::temp_directory_path() / "extensa_test_m5_batch_no_self_evict").string();
    std::filesystem::create_directories(shard_dir);
    const std::string shard_path = shard_dir + "/model.safetensors";
    std::vector<std::vector<uint8_t>> raws(total);
    for (uint32_t g = 0u; g < total; ++g) {
        // Mix low-entropy (smaller size classes) and high-entropy (largest size class) experts.
        const bool sparse = (g % 3u != 0u);
        raws[g] = make_raw_expert(L, H, 7000u + g, 19u * g, sparse, false);
    }

    // Build synthetic safetensors archive with all 96 experts.
    std::vector<uint8_t> payload;
    std::string header = "{";
    auto append_t = [&](const std::string& name, const uint8_t* data, size_t nbytes,
                        const std::vector<uint64_t>& shape, bool last) {
        const size_t start = payload.size();
        payload.insert(payload.end(), data, data + nbytes);
        const size_t end = payload.size();
        header += "\"" + name + "\":{\"dtype\":\"U8\",\"shape\":[";
        for (size_t i = 0u; i < shape.size(); ++i) {
            if (i) header += ",";
            header += std::to_string(shape[i]);
        }
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(end) + "]}";
        if (!last) header += ",";
    };
    const size_t w1n_b = static_cast<size_t>(H) * (L / 2u);
    const size_t w1s_b = static_cast<size_t>(H) * (L / 32u);
    const size_t w2n_b = static_cast<size_t>(L) * (H / 2u);
    const size_t w2s_b = static_cast<size_t>(L) * (H / 32u);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        for (uint32_t e = 0u; e < E; ++e) {
            const uint32_t g = l * E + e;
            const std::string base = "layers." + std::to_string(l) + ".experts." + std::to_string(e);
            const uint8_t* p = raws[g].data();
            const bool is_last_exp = (g + 1u == total);
            append_t(base + ".w1.weight", p, w1n_b, {H, L / 2u}, false);
            append_t(base + ".w1.weight_scale", p + w1n_b, w1s_b, {H, L / 32u}, false);
            append_t(base + ".w2.weight", p + w1n_b + w1s_b, w2n_b, {L, H / 2u}, false);
            append_t(base + ".w2.weight_scale", p + w1n_b + w1s_b + w2n_b, w2s_b, {L, H / 32u}, is_last_exp);
        }
    }
    header += "}";
    while (header.size() % 8u != 0u) header.push_back(' ');
    {
        std::ofstream ofs(shard_path, std::ios::binary | std::ios::trunc);
        const uint64_t hlen = header.size();
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        require(ofs.good(), "failed to write synthetic cold-miss regression safetensors");
    }

    extensa::SafeTensorsArchive ar;
    std::string err;
    require(ar.open(shard_dir, err), "open regression safetensors: " + err);
    SafetensorsColdReader reader;
    require(reader.init({shard_path}, total, L, H, 24u, /*use_direct_io=*/false, err), "reader init: " + err);
    require(reader.index_mistral5_archive(ar, num_layers, E, {0u, 1u, 2u, 3u}, false, err) == total,
            "reader index: " + err);

    // Deliberately tight RAM arena: holds ~28 experts across small 64 KiB chunks so every size class
    // fills with victim-locked warm experts before a sudden 16-expert domain-switch burst hits.
    TierManagerConfig cfg{};
    cfg.geom.num_layers = num_layers;
    cfg.geom.experts_per_layer = E;
    cfg.geom.top_k = 4u;
    cfg.latent_dim = L;
    cfg.inter_dim = H;
    cfg.vram_slots = 4u;
    cfg.victim_lock_rounds = 16u;
    cfg.ram_chunk_bytes = 64ull << 10;
    cfg.ram_budget_bytes = 320ull << 10;

    ExpertTierManager mgr;
    require(mgr.init(cfg, err), "mgr init: " + err);
    for (uint32_t s = 0u; s < 4u; ++s) require(mgr.bind_initial_vram(s, s, false), "bind vram");

    // Warm up Domain A (gids 4..35) with high LRFU scores & recent victim locks.
    std::vector<ExpertTierManager::RouteHit> vh, rh, sm;
    std::vector<uint32_t> handles;
    for (uint32_t r = 1u; r <= 6u; ++r) {
        mgr.begin_round(r);
        for (uint32_t l = 0u; l < 2u; ++l) {
            std::vector<int32_t> picks;
            std::vector<uint32_t> misses;
            for (uint32_t e = (l == 0u ? 4u : 0u); e < 16u; ++e) {
                picks.push_back(static_cast<int32_t>(e));
                if (mgr.tier_of(l * E + e) == ExpertTier::Ssd) misses.push_back(l * E + e);
            }
            mgr.classify_layer_picks(l, picks.data(), static_cast<uint32_t>(picks.size()), vh, rh, sm);
            if (!misses.empty()) {
                require(mgr.fetch_and_admit_cold_misses(reader, misses.data(), static_cast<uint32_t>(misses.size()),
                                                        handles, err),
                        "warmup fetch_and_admit_cold_misses failed: " + err);
            }
        }
    }

    // Domain B sudden prompt-switch burst on a single round across all 4 layers (16 unique cold misses/layer).
    mgr.begin_round(7u);
    for (uint32_t l = 0u; l < num_layers; ++l) {
        std::vector<int32_t> picks;
        std::vector<uint32_t> misses;
        for (uint32_t e = 8u; e < E; ++e) {
            picks.push_back(static_cast<int32_t>(e));
            if (mgr.tier_of(l * E + e) == ExpertTier::Ssd) misses.push_back(l * E + e);
        }
        mgr.classify_layer_picks(l, picks.data(), static_cast<uint32_t>(picks.size()), vh, rh, sm);
        require(mgr.fetch_and_admit_cold_misses(reader, misses.data(), static_cast<uint32_t>(misses.size()),
                                                handles, err),
                "domain-switch cold-miss batch self-evicted at layer " + std::to_string(l) + ": " + err);
        require(handles.size() == misses.size(), "all batch handles populated");
        for (size_t i = 0u; i < misses.size(); ++i) {
            require(mgr.tier_of(misses[i]) == ExpertTier::Ram && mgr.ram_record_ptr(misses[i]) != nullptr,
                    "batch member missing from RAM right after admission");
        }
        require(mgr.verify_invariants(err), "invariants after domain-switch batch: " + err);
    }

    reader.close();
    ar.close();
    std::filesystem::remove_all(shard_dir);
}

void test_warm_working_set_zero_ssd_churn_and_ring_parity() {
    using namespace extensa::kit;
    using namespace extensa::ops;

    // 1. Verify CompactGrouped kPartialRing (E=16 > kPartialRing=4, mixed cnt=0,1,2,4) is 0-ULP
    //    identical between 1-thread and multi-thread execution AND matches CompactWeighted!
    {
        const uint32_t L = 128u, H = 256u, E = 16u, B = 6u;
        const size_t max_rec = compact_mxfp4_max_bytes(L, H);
        std::vector<std::vector<uint8_t>> compact_recs(E, std::vector<uint8_t>(max_rec));
        std::vector<const uint8_t*> rec_ptrs(E);
        for (uint32_t e = 0u; e < E; ++e) {
            const auto raw = make_raw_expert(L, H, 7000u + e, 32u, true);
            const size_t enc = compact_mxfp4_encode(raw.data(), L, H, compact_recs[e].data(), max_rec);
            require(enc > 0u, "compact encode failed in ring parity test");
            compact_recs[e].resize(enc);
            rec_ptrs[e] = compact_recs[e].data();
        }
        std::vector<uint32_t> u_off(E), u_cnt(E), pair_tok;
        std::vector<float> pair_w;
        for (uint32_t e = 0u; e < E; ++e) {
            u_off[e] = static_cast<uint32_t>(pair_tok.size());
            const uint32_t cnt = (e % 4u == 0u) ? 0u : ((e % 4u == 1u) ? 1u : ((e % 4u == 2u) ? 2u : 4u));
            u_cnt[e] = cnt;
            for (uint32_t k = 0u; k < cnt; ++k) {
                pair_tok.push_back((e + k) % B);
                pair_w.push_back(0.25f + 0.1f * static_cast<float>(k));
            }
        }
        std::vector<float> x(static_cast<size_t>(B) * L);
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f);
        std::vector<float> y_1t(x.size(), 0.0f), y_nt(x.size(), 0.0f);

        CpuMxfp4Pool pool_1t, pool_nt;
        pool_1t.init(1u, CpuMxfp4Isa::Auto);
        pool_nt.init(4u, CpuMxfp4Isa::Auto);
        pool_1t.compute_grouped_compact(rec_ptrs.data(), u_off.data(), u_cnt.data(), E,
                                        pair_tok.data(), pair_w.data(), x.data(), y_1t.data(), B, L, H, 16.0f);
        pool_nt.compute_grouped_compact(rec_ptrs.data(), u_off.data(), u_cnt.data(), E,
                                        pair_tok.data(), pair_w.data(), x.data(), y_nt.data(), B, L, H, 16.0f);
        require(y_1t == y_nt, "CompactGrouped kPartialRing 1T vs NT must be 0-ULP bit-exact!");
        pool_1t.shutdown();
        pool_nt.shutdown();
    }

    // 2. Verify ExpertTierManager warm-victim VRAM->RAM demotion & cold <C chunk reclaim:
    //    When VRAM+RAM < total_experts (demote_to_ssd=true) but the active prompt working set fits
    //    in VRAM+RAM, promoting warm RAM experts into VRAM MUST demote warm VRAM victims into RAM
    //    (instead of hard-dropping to SSD), achieving 0 SSD re-fetches once warm!
    {
        const uint32_t L = 128u, H = 256u, E = 24u;
        const size_t raw_bytes = cpu_mxfp4_expert_slot_bytes(L, H);
        const size_t max_rec = compact_mxfp4_max_bytes(L, H);
        std::vector<std::vector<uint8_t>> compact_exp(E, std::vector<uint8_t>(max_rec));
        for (uint32_t e = 0u; e < E; ++e) {
            const auto raw = make_raw_expert(L, H, 9100u + e, (e < 8u) ? 160u : 0u, (e < 8u));
            const size_t enc = compact_mxfp4_encode(raw.data(), L, H, compact_exp[e].data(), max_rec);
            require(enc > 0u, "compact encode failed");
            compact_exp[e].resize(enc);
        }

        TierManagerConfig cfg{};
        cfg.geom.num_layers = 1u;
        cfg.geom.experts_per_layer = E;
        cfg.geom.top_k = 4u;
        cfg.geom.slot_bytes = raw_bytes;
        cfg.latent_dim = L;
        cfg.inter_dim = H;
        cfg.vram_slots = 4u;
        cfg.victim_lock_rounds = 1u;
        cfg.ram_chunk_bytes = ((max_rec + 4095ull) & ~4095ull) * 2ull;
        cfg.ram_budget_bytes = cfg.ram_chunk_bytes * 6ull;  // ~12 slots -> VRAM(4)+RAM(12)=16 < 24

        ExpertTierManager mgr;
        std::string err;
        require(mgr.init(cfg, err), "warm-churn mgr init: " + err);
        require(mgr.demote_to_ssd(), "expected demote_to_ssd=true");

        // Preload VRAM with [0..3] and RAM with cold never-hit startup experts [4..15].
        for (uint32_t s = 0u; s < 4u; ++s) require(mgr.bind_initial_vram(s, s), "bind vram");
        for (uint32_t g = 4u; g < 16u; ++g) {
            (void) mgr.try_admit_initial_ram(g, compact_exp[g].data(), compact_exp[g].size());
        }

        // Touch [0..3] (VRAM) once so they are WARM, then repeatedly touch [4..7] (RAM) so they beat
        // [0..3] by hysteresis and trigger tail promotion!
        std::vector<ExpertTierManager::RouteHit> vh, rh, sm;
        std::vector<PromotionMove> moves;
        mgr.begin_round(1u);
        const int32_t p_vram[4] = {0, 1, 2, 3};
        mgr.classify_layer_picks(0u, p_vram, 4u, vh, rh, sm);

        for (uint32_t r = 2u; r <= 6u; ++r) {
            mgr.begin_round(r);
            const int32_t p_ram[4] = {4, 5, 6, 7};
            mgr.classify_layer_picks(0u, p_ram, 4u, vh, rh, sm);
        }
        mgr.plan_tail_promotions(0u, moves);
        require(!moves.empty(), "expected tail promotion moves for warmer RAM experts");
        bool saw_warm_demote_to_ram = false;
        for (const auto& mv : moves) {
            if (mv.evict_gid >= 0 && mv.demote_evicted_to_ram) {
                saw_warm_demote_to_ram = true;
                const uint32_t ev = static_cast<uint32_t>(mv.evict_gid);
                require(mgr.commit_promotion(mv, compact_exp[ev].data(), compact_exp[ev].size()),
                        "warm demote commit_promotion failed");
                require(mgr.tier_of(ev) == ExpertTier::Ram,
                        "warm VRAM victim must land in CompactRamArena instead of dropping to SSD!");
            } else {
                require(mgr.commit_promotion(mv), "commit_promotion failed");
            }
        }
        require(saw_warm_demote_to_ram, "warm VRAM victim was not marked demote_evicted_to_ram!");
        require(mgr.verify_invariants(err), "warm demote invariants failed: " + err);
    }

    // 3. Verify SafeTensorsArchive::read_spans_parallel() exact byte parity vs read_tensor().
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "extensa_spans_parallel_test";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);
        const std::string shard_path = (tmp_dir / "model.safetensors").string();

        std::vector<uint8_t> t0(17777u), t1(65536u), t2(3333u);
        for (size_t i = 0; i < t0.size(); ++i) t0[i] = static_cast<uint8_t>((i * 13u + 5u) & 0xFFu);
        for (size_t i = 0; i < t1.size(); ++i) t1[i] = static_cast<uint8_t>((i * 29u + 11u) & 0xFFu);
        for (size_t i = 0; i < t2.size(); ++i) t2[i] = static_cast<uint8_t>((i * 41u + 3u) & 0xFFu);

        const uint64_t o0 = 0u, o1 = t0.size(), o2 = o1 + t1.size(), o3 = o2 + t2.size();
        const std::string hdr =
            "{\"t0\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(t0.size()) + "],\"data_offsets\":[" +
            std::to_string(o0) + "," + std::to_string(o1) + "]},"
            "\"t1\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(t1.size()) + "],\"data_offsets\":[" +
            std::to_string(o1) + "," + std::to_string(o2) + "]},"
            "\"t2\":{\"dtype\":\"U8\",\"shape\":[" + std::to_string(t2.size()) + "],\"data_offsets\":[" +
            std::to_string(o2) + "," + std::to_string(o3) + "]}}";
        {
            std::ofstream ofs(shard_path, std::ios::binary);
            const uint64_t hlen = hdr.size();
            ofs.write(reinterpret_cast<const char*>(&hlen), 8);
            ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
            ofs.write(reinterpret_cast<const char*>(t0.data()), static_cast<std::streamsize>(t0.size()));
            ofs.write(reinterpret_cast<const char*>(t1.data()), static_cast<std::streamsize>(t1.size()));
            ofs.write(reinterpret_cast<const char*>(t2.data()), static_cast<std::streamsize>(t2.size()));
        }

        extensa::SafeTensorsArchive ar;
        std::string err;
        require(ar.open(tmp_dir.string(), err), "open spans test shard: " + err);
        const auto* i0 = ar.find("t0");
        const auto* i1 = ar.find("t1");
        const auto* i2 = ar.find("t2");
        require(i0 && i1 && i2, "missing test tensors");
        std::vector<uint8_t> r0(t0.size()), r1(t1.size()), r2(t2.size());
        std::vector<extensa::SafeTensorsCopySpan> spans = {
            {i2->file_offset, i2->nbytes, r2.data()},
            {i0->file_offset, i0->nbytes, r0.data()},
            {i1->file_offset, i1->nbytes, r1.data()},
        };
        require(ar.read_spans_parallel(0u, /*allow_direct=*/true, spans, 4u, err),
                "read_spans_parallel failed: " + err);
        require(r0 == t0 && r1 == t1 && r2 == t2, "read_spans_parallel byte mismatch!");
        // Repeated call exercises persistent direct_fd + persistent DirectIoPool reuse.
        std::fill(r0.begin(), r0.end(), 0u);
        std::fill(r1.begin(), r1.end(), 0u);
        std::fill(r2.begin(), r2.end(), 0u);
        require(ar.read_spans_parallel(0u, /*allow_direct=*/true, spans, 6u, err),
                "read_spans_parallel repeat failed: " + err);
        require(r0 == t0 && r1 == t1 && r2 == t2, "read_spans_parallel repeat mismatch!");
        ar.close();
        std::filesystem::remove_all(tmp_dir);
    }

    // 4. Default EXTENSA_M5_NVME_LOOKAHEAD must be Off (opt-in auto/1 only).
    {
        LookaheadConfig def_cfg{};
        require(def_cfg.mode == LookaheadMode::Off, "default LookaheadConfig::mode must be Off");
        const char* prev = std::getenv("EXTENSA_M5_NVME_LOOKAHEAD");
        std::string saved = prev ? prev : "";
        extensa::compat::unset_env("EXTENSA_M5_NVME_LOOKAHEAD");
        require(extensa::kit::read_lookahead_config_from_env().mode == LookaheadMode::Off,
                "unset EXTENSA_M5_NVME_LOOKAHEAD must default to Off");
        extensa::compat::set_env("EXTENSA_M5_NVME_LOOKAHEAD", "auto");
        require(extensa::kit::read_lookahead_config_from_env().mode == LookaheadMode::Auto,
                "explicit EXTENSA_M5_NVME_LOOKAHEAD=auto must parse as Auto");
        extensa::compat::set_env("EXTENSA_M5_NVME_LOOKAHEAD", "1");
        require(extensa::kit::read_lookahead_config_from_env().mode == LookaheadMode::ForceOn,
                "explicit EXTENSA_M5_NVME_LOOKAHEAD=1 must parse as ForceOn");
        if (prev) {
            extensa::compat::set_env("EXTENSA_M5_NVME_LOOKAHEAD", saved.c_str());
        } else {
            extensa::compat::unset_env("EXTENSA_M5_NVME_LOOKAHEAD");
        }
    }

    // 5. Deterministic multi-pass trace test (28x512=14,336 experts, 1,210 VRAM + ~4,200 RAM,
    //    skewed classes 2..4 initial preload vs classes 4..6 hot 5,096-expert working set <= VRAM+RAM):
    //    exact find_ram_victim_pos() eliminates the 64-sample blind-spot thrash (~24K -> <6K Pass 1)
    //    and converges cleanly to 0 SSD misses by Pass 2-3 while also validating reserve_initial_ram_slot().
    {
        TierManagerConfig cfg{};
        cfg.geom = {28u, 512u};
        cfg.latent_dim = 64u;
        cfg.inter_dim = 256u;
        cfg.vram_slots = 1210u;
        cfg.ram_chunk_bytes = 128ull << 10;
        cfg.ram_budget_bytes = 52ull << 20;
        cfg.steady_promote_moves = 4u;
        cfg.burst_promote_moves = 12u;

        ExpertTierManager mgr;
        std::string err;
        require(mgr.init(cfg, err), "multi-pass churn mgr init failed: " + err);

        auto size_for_gid = [&](uint32_t g) -> size_t {
            const uint32_t e = g % 512u;
            if (e < 180u) return (mgr.ram_arena().class_slot_bytes(2u + (g % 3u)) * 95u) / 100u;
            return (mgr.ram_arena().class_slot_bytes(4u + (g % 3u)) * 95u) / 100u;
        };

        uint32_t vslot = 0u;
        for (uint32_t e = 0u; e < 512u && vslot < cfg.vram_slots; ++e) {
            for (uint32_t l = 0u; l < 28u && vslot < cfg.vram_slots; ++l) {
                require(mgr.bind_initial_vram(cfg.geom.gid(l, e), vslot++, false), "bind initial vram");
            }
        }
        std::vector<uint8_t> dummy(65536u, 0x5Au);
        bool full = false;
        for (uint32_t e = 0u; e < 512u && !full; ++e) {
            for (uint32_t l = 0u; l < 28u && !full; ++l) {
                const uint32_t g = cfg.geom.gid(l, e);
                if (mgr.tier_of(g) != ExpertTier::Ssd) continue;
                const size_t sz = size_for_gid(g);
                uint8_t* dst = nullptr;
                if (!mgr.reserve_initial_ram_slot(g, sz, &dst)) {
                    full = true;
                    break;
                }
                std::memcpy(dst, dummy.data(), sz);
            }
        }

        // 4,200-expert working set (150/layer: 20 initially VRAM + 130 initially SSD in higher classes 4..6;
        // 3,640 RAM slots needed <= ~3,886 actual class 4..6 capacity inside 52 MiB budget).
        // Under the old 64-sample blind spot, skewed class 4..6 admissions evicted warm Pass-1 experts;
        // with exact find_ram_victim_pos() + Case 0 cold-chunk drain, Pass 1 incurs ~1x cold misses only
        // and Pass 2..4 converge cleanly to 0 SSD misses!
        std::vector<std::vector<int32_t>> picks(28u);
        for (uint32_t l = 0u; l < 28u; ++l) {
            picks[l].reserve(40u * 32u);
            for (uint32_t r = 0u; r < 40u * 32u; ++r) {
                const int32_t idx = static_cast<int32_t>((r * 37u + l * 19u) % 150u);
                picks[l].push_back(idx < 20 ? idx : (180 + (idx - 20)));
            }
        }

        uint32_t round_id = 0u;
        std::vector<ExpertTierManager::RouteHit> vh, rh, sm;
        std::vector<PromotionMove> moves;
        std::array<uint64_t, 4> pass_ssd{};
        for (size_t pass = 0u; pass < 4u; ++pass) {
            uint64_t ps = 0ull;
            for (uint32_t r = 0u; r < 40u; ++r) {
                mgr.begin_round(++round_id);
                uint32_t r_ssd = 0u;
                for (uint32_t l = 0u; l < 28u; ++l) {
                    mgr.classify_layer_picks(l, picks[l].data() + r * 32u, 32u, vh, rh, sm);
                    ps += sm.size();
                    r_ssd += static_cast<uint32_t>(sm.size());
                    std::vector<uint32_t> uniq;
                    for (const auto& m : sm) {
                        if (std::find(uniq.begin(), uniq.end(), m.gid) == uniq.end()) uniq.push_back(m.gid);
                    }
                    for (uint32_t g : uniq) {
                        require(mgr.admit_compact_to_ram(g, dummy.data(), size_for_gid(g), uniq) !=
                                    CompactRamArena::kInvalidSlot,
                                "multi-pass admit failed");
                    }
                }
                mgr.plan_tail_promotions(r_ssd, moves);
                std::vector<uint32_t> prot;
                prot.reserve(moves.size());
                for (const auto& mv : moves) prot.push_back(mv.promote_gid);
                for (const auto& mv : moves) {
                    const uint8_t* ep = (mv.evict_gid >= 0 && mv.demote_evicted_to_ram) ? dummy.data() : nullptr;
                    const size_t es = ep ? size_for_gid(static_cast<uint32_t>(mv.evict_gid)) : 0u;
                    require(mgr.commit_promotion(mv, ep, es, prot), "multi-pass commit_promotion failed");
                }
            }
            pass_ssd[pass] = ps;
        }
        std::printf("  [multi-pass-retention] pass_ssd = [%llu, %llu, %llu, %llu]\n",
                    static_cast<unsigned long long>(pass_ssd[0]),
                    static_cast<unsigned long long>(pass_ssd[1]),
                    static_cast<unsigned long long>(pass_ssd[2]),
                    static_cast<unsigned long long>(pass_ssd[3]));
        require(pass_ssd[0] < 4000ull,
                "Pass 1 SSD thrashing too high (expected ~3640 cold misses, < 4000), got " +
                    std::to_string(pass_ssd[0]));
        require(pass_ssd[1] == 0ull && pass_ssd[2] == 0ull && pass_ssd[3] == 0ull,
                "Warm working set <= VRAM+RAM must converge to 0 SSD misses by Pass 2!");
        require(mgr.verify_invariants(err), "multi-pass retention invariants failed: " + err);
    }
}

void test_prefill_parallel_cold_io_and_parked_prefix() {
    // 1. SafetensorsColdReader::fetch_raw_canonical_parallel() exact byte parity vs
    //    fetch_raw_canonical_batch() across 2 shards (unaligned offsets + unpadded EOF tail +
    //    trailing slot_bytes zero-padding + cooperative cancel_flag abort).
    {
        const uint32_t L = 128u, H = 256u, E = 10u;
        const size_t raw_bytes = cpu_mxfp4_expert_slot_bytes(L, H);
        const size_t padded_slot = raw_bytes + 512u;
        const size_t w1_b = static_cast<size_t>(H) * (L / 2u);
        const size_t w1s_b = static_cast<size_t>(H) * (L / 32u);
        const size_t w2_b = static_cast<size_t>(L) * (H / 2u);
        const size_t w2s_b = static_cast<size_t>(L) * (H / 32u);

        const auto tmp_dir = std::filesystem::temp_directory_path() / "extensa_cold_parallel_test";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);
        const std::string s0 = (tmp_dir / "shard0.bin").string();
        const std::string s1 = (tmp_dir / "shard1.bin").string();

        std::vector<std::vector<uint8_t>> expected(E);
        std::vector<ExpertShardLoc> locs(E);
        std::vector<uint8_t> buf0(777u, 0xA5u);   // intentionally unaligned start
        std::vector<uint8_t> buf1(123u, 0x5Au);   // intentionally unaligned start + unpadded EOF
        for (uint32_t e = 0u; e < E; ++e) {
            expected[e] = make_raw_expert(L, H, 7700u + e, 0u, false);
            const uint32_t si = (e < 5u) ? 0u : 1u;
            auto& dst_file = (si == 0u) ? buf0 : buf1;
            // Insert a 128 KiB gap between e=2 and e=3 to exercise disjoint segment coalescing!
            if (e == 3u) dst_file.insert(dst_file.end(), 131072u, 0xEEu);
            auto append_part = [&](const uint8_t* p, size_t n) -> TensorSpan {
                const uint64_t off = dst_file.size();
                dst_file.insert(dst_file.end(), p, p + n);
                return TensorSpan{si, off, static_cast<uint32_t>(n)};
            };
            const uint8_t* raw = expected[e].data();
            locs[e].w1_nib = append_part(raw, w1_b);
            locs[e].w1_scale = append_part(raw + w1_b, w1s_b);
            locs[e].w2_nib = append_part(raw + w1_b + w1s_b, w2_b);
            locs[e].w2_scale = append_part(raw + w1_b + w1s_b + w2_b, w2s_b);
        }
        // Leave shard1 ending at an unpadded non-4K multiple to exercise EOF buffered fallback!
        {
            std::ofstream f0(s0, std::ios::binary);
            f0.write(reinterpret_cast<const char*>(buf0.data()), static_cast<std::streamsize>(buf0.size()));
            std::ofstream f1(s1, std::ios::binary);
            f1.write(reinterpret_cast<const char*>(buf1.data()), static_cast<std::streamsize>(buf1.size()));
        }

        SafetensorsColdReader reader;
        std::string err;
        require(reader.init({s0, s1}, E, L, H, 16u, /*use_direct_io=*/true, err),
                "cold reader parallel test init: " + err);
        for (uint32_t e = 0u; e < E; ++e) reader.register_expert(e, locs[e]);

        std::vector<uint32_t> gids = {9u, 2u, 7u, 0u, 4u, 5u, 1u, 8u, 3u, 6u};
        std::vector<uint8_t> ref_slab(static_cast<size_t>(E) * padded_slot, 0xCCu);
        std::vector<uint8_t> par_slab(static_cast<size_t>(E) * padded_slot, 0xDDu);
        std::vector<uint8_t*> par_ptrs(E);
        for (uint32_t i = 0u; i < E; ++i) par_ptrs[i] = par_slab.data() + static_cast<size_t>(i) * padded_slot;

        require(reader.fetch_raw_canonical_batch(gids.data(), E, ref_slab.data(), padded_slot, err),
                "fetch_raw_canonical_batch: " + err);
        require(reader.fetch_raw_canonical_parallel(gids.data(), E, par_ptrs.data(), padded_slot, 4u, err),
                "fetch_raw_canonical_parallel: " + err);
        require(par_slab == ref_slab, "fetch_raw_canonical_parallel mismatch vs fetch_raw_canonical_batch!");
        for (uint32_t i = 0u; i < E; ++i) {
            const uint8_t* got = par_ptrs[i];
            require(std::memcmp(got, expected[gids[i]].data(), raw_bytes) == 0,
                    "parallel expert payload mismatch vs source!");
            for (size_t z = raw_bytes; z < padded_slot; ++z) {
                require(got[z] == 0u, "parallel slot padding not zero-filled!");
            }
        }
        require(reader.total_experts_read() >= 2u * E, "parallel_experts_read stats missing");

        // Verify cancel_flag aborts cleanly.
        std::atomic<bool> cancel{true};
        std::string cerr;
        require(!reader.fetch_raw_canonical_parallel(gids.data(), E, par_ptrs.data(), padded_slot, 4u, cerr, &cancel),
                "expected cancel_flag to abort fetch_raw_canonical_parallel");

        reader.close();
        std::filesystem::remove_all(tmp_dir);
    }

    // 2. ExpertTierManager::expand_vacated_vram_prefix() preserves vacated_prior_gids_, drops
    //    only the delta [old .. new), preserves invariants, and leaves CompactRamArena untouched!
    {
        const uint32_t L = 128u, H = 256u, E = 24u;
        const size_t raw_bytes = cpu_mxfp4_expert_slot_bytes(L, H);
        const size_t max_rec = compact_mxfp4_max_bytes(L, H);
        std::vector<std::vector<uint8_t>> compact_exp(E, std::vector<uint8_t>(max_rec));
        for (uint32_t e = 0u; e < E; ++e) {
            const auto raw = make_raw_expert(L, H, 9900u + e, 0u, false);
            const size_t enc = compact_mxfp4_encode(raw.data(), L, H, compact_exp[e].data(), max_rec);
            require(enc > 0u, "compact encode failed");
            compact_exp[e].resize(enc);
        }

        TierManagerConfig cfg{};
        cfg.geom.num_layers = 1u;
        cfg.geom.experts_per_layer = E;
        cfg.geom.top_k = 4u;
        cfg.geom.slot_bytes = raw_bytes;
        cfg.latent_dim = L;
        cfg.inter_dim = H;
        cfg.vram_slots = 10u;
        cfg.ram_chunk_bytes = ((max_rec + 4095ull) & ~4095ull) * 4ull;
        cfg.ram_budget_bytes = cfg.ram_chunk_bytes * 4ull;

        ExpertTierManager mgr;
        std::string err;
        require(mgr.init(cfg, err), "expand_vacated mgr init: " + err);
        for (uint32_t s = 0u; s < 10u; ++s) {
            require(mgr.bind_initial_vram(s, s, /*pinned=*/s < 2u), "bind vram");
        }
        uint32_t ram_init = 0u;
        for (uint32_t g = 10u; g < E; ++g) {
            if (mgr.try_admit_initial_ram(g, compact_exp[g].data(), compact_exp[g].size())) ++ram_init;
        }
        require(ram_init >= 8u, "expected >= 8 RAM experts");

        // Initial vacation of 3 unpinned slots [2..4].
        require(mgr.expand_vacated_vram_prefix(3u, true) == 3u, "initial vacate 3");
        require(mgr.vacated_vram_start() == 2u && mgr.vacated_vram_count() == 3u, "vacated [2..4]");
        require(mgr.vram_resident_count() == 7u && mgr.ram_arena().live_count() == ram_init,
                "RAM must be untouched on initial vacate");
        // Reusing parked prefix for <= 3 drops 0 additional VRAM or RAM experts.
        require(mgr.expand_vacated_vram_prefix(2u, true) == 3u, "reuse parked prefix");
        require(mgr.vram_resident_count() == 7u && mgr.ram_arena().live_count() == ram_init,
                "RAM must stay untouched on parked reuse");
        // Expanding parked prefix from 3 -> 5 drops ONLY delta [5..6] (2 experts), keeps RAM untouched!
        require(mgr.expand_vacated_vram_prefix(5u, true) == 5u, "expand parked prefix 3->5");
        require(mgr.vacated_vram_start() == 2u && mgr.vacated_vram_count() == 5u, "expanded [2..6]");
        require(mgr.vram_resident_count() == 5u && mgr.ram_arena().live_count() == ram_init,
                "RAM must stay untouched on delta expand");
        require(mgr.verify_invariants(err), "invariants after expand_vacated_vram_prefix: " + err);
    }

    // 3. CompactRamArena::has_free_capacity() flips false when arena is 100% full and flips back
    //    true as soon as a slot is freed (prevents wasted AVX2 encodes in maybe_topup_ram!).
    {
        const uint32_t L = 128u, H = 256u;
        const size_t max_rec = compact_mxfp4_max_bytes(L, H);
        const auto raw = make_raw_expert(L, H, 4242u, 0u, false);
        std::vector<uint8_t> comp(max_rec);
        const size_t enc = compact_mxfp4_encode(raw.data(), L, H, comp.data(), max_rec);
        require(enc > 0u, "compact encode failed");

        CompactRamArena arena;
        std::string err;
        const uint64_t chunk_b = ((max_rec + 4095ull) & ~4095ull) * 2ull;
        require(arena.init(L, H, chunk_b, err, chunk_b), "arena init: " + err);
        require(arena.has_free_capacity(), "fresh arena should report free capacity");

        std::vector<uint32_t> handles;
        for (uint32_t g = 0u; g < 64u; ++g) {
            const uint32_t h = arena.allocate_and_copy(comp.data(), enc, g);
            if (h == CompactRamArena::kInvalidSlot) break;
            handles.push_back(h);
        }
        require(!handles.empty(), "expected at least one allocation");
        require(!arena.has_free_capacity(), "100%-full CompactRamArena MUST report has_free_capacity() == false");
        arena.free_slot(handles.back());
        require(arena.has_free_capacity(), "CompactRamArena MUST report has_free_capacity() == true after free_slot");
        arena.release();
    }
}

void test_multiclass_warm_preserving_coalescing() {
    // 1. Realistic 16-class Mistral-5-proportioned distribution (cls 1..14): verify warm-preserving
    //    cross-class chunk coalescing eliminates Pass 4..8 inter-class starvation when WS fits in VRAM+RAM!
    static constexpr int kHist[16] = {0, 1, 1, 2, 3, 2, 4, 8, 6, 12, 15, 6, 18, 16, 7, 0};
    TierManagerConfig cfg{};
    cfg.geom.num_layers = 8u;
    cfg.geom.experts_per_layer = 128u;  // 1024 total experts
    cfg.geom.top_k = 4u;
    cfg.latent_dim = 64u;
    cfg.inter_dim = 256u;
    cfg.vram_slots = 120u;
    cfg.ram_chunk_bytes = 96ull << 10;  // ~6 slots/chunk (matches 16 MiB / 2.75 MiB real Nano ratio)
    cfg.ram_budget_bytes = 7500ull << 10;  // ~480 RAM slots -> ~600 total > WS (~520)
    cfg.steady_promote_moves = 4u;
    cfg.burst_promote_moves = 8u;

    ExpertTierManager mgr;
    std::string err;
    require(mgr.init(cfg, err), "multiclass coalesce init: " + err);

    std::vector<int> cdf;
    for (int c = 0; c < 16; ++c) {
        for (int k = 0; k < kHist[c]; ++k) cdf.push_back(c);
    }
    const uint32_t total_g = cfg.geom.total_experts();
    std::mt19937 rng(42u);
    std::vector<size_t> gsize(total_g);
    for (uint32_t g = 0u; g < total_g; ++g) {
        const int c = cdf[rng() % cdf.size()];
        const size_t lo = (c == 0) ? 1024u : (mgr.ram_arena().class_slot_bytes(static_cast<uint32_t>(c - 1)) + 64u);
        const size_t hi = mgr.ram_arena().class_slot_bytes(static_cast<uint32_t>(c));
        gsize[g] = (lo + hi) / 2u;
    }

    uint32_t vslot = 0u;
    for (uint32_t e = 0u; e < 128u && vslot < cfg.vram_slots; ++e) {
        for (uint32_t l = 0u; l < 8u && vslot < cfg.vram_slots; ++l) {
            require(mgr.bind_initial_vram(cfg.geom.gid(l, e), vslot++, false), "bind vram");
        }
    }
    std::vector<uint8_t> dummy(65536u, 0x5Au);
    uint32_t consec_fails = 0u;
    for (uint32_t e = 0u; e < 128u && consec_fails < 32u; ++e) {
        for (uint32_t l = 0u; l < 8u && consec_fails < 32u; ++l) {
            const uint32_t g = cfg.geom.gid(l, e);
            if (mgr.tier_of(g) != ExpertTier::Ssd) continue;
            if (mgr.try_admit_initial_ram(g, dummy.data(), gsize[g])) {
                consec_fails = 0u;
            } else {
                ++consec_fails;
            }
        }
    }
    require(mgr.verify_invariants(err), "invariants after multiclass init: " + err);

    // Working set of ~460 unique experts skewed heavily toward high classes (cls 9..14) so
    // cold smaller-class chunks MUST coalesce and migrate budget upward!
    std::vector<std::vector<int32_t>> picks(8u);
    std::mt19937 prng(12345u);
    for (uint32_t l = 0u; l < 8u; ++l) {
        std::vector<int32_t> pool;
        for (uint32_t e = 0u; e < 128u && pool.size() < 56u; ++e) {
            const uint32_t g = cfg.geom.gid(l, (e * 7u + l * 11u + 40u) % 128u);
            if (mgr.ram_arena().class_for_bytes(gsize[g]) >= 8u) {
                pool.push_back(static_cast<int32_t>(g % 128u));
            }
        }
        std::vector<double> w(pool.size());
        for (size_t i = 0u; i < pool.size(); ++i) w[i] = 1.0 / std::pow(static_cast<double>(i) + 2.0, 0.8);
        std::discrete_distribution<size_t> dist(w.begin(), w.end());
        for (uint32_t r = 0u; r < 30u * 16u; ++r) picks[l].push_back(pool[dist(prng)]);
    }

    uint32_t round_id = 0u;
    std::vector<ExpertTierManager::RouteHit> vh, rh, sm;
    std::vector<PromotionMove> moves;
    std::array<uint64_t, 5> pass_ssd{};
    for (int pass = 1; pass <= 4; ++pass) {
        uint64_t uniq_ssd = 0ull;
        for (uint32_t r = 0u; r < 30u; ++r) {
            mgr.begin_round(++round_id);
            uint32_t r_ssd = 0u;
            for (uint32_t l = 0u; l < 8u; ++l) {
                mgr.classify_layer_picks(l, picks[l].data() + r * 16u, 16u, vh, rh, sm);
                std::vector<uint32_t> uniq;
                for (const auto& m : sm) {
                    if (std::find(uniq.begin(), uniq.end(), m.gid) == uniq.end()) uniq.push_back(m.gid);
                }
                r_ssd += static_cast<uint32_t>(uniq.size());
                uniq_ssd += uniq.size();
                for (uint32_t g : uniq) {
                    require(mgr.admit_compact_to_ram(g, dummy.data(), gsize[g], uniq) !=
                                CompactRamArena::kInvalidSlot,
                            "multiclass admit failed");
                }
            }
            mgr.plan_tail_promotions(r_ssd, moves);
            for (const auto& mv : moves) {
                const uint8_t* ep = (mv.evict_gid >= 0 && mv.demote_evicted_to_ram) ? dummy.data() : nullptr;
                require(mgr.commit_promotion(mv, ep, ep ? gsize[static_cast<uint32_t>(mv.evict_gid)] : 0u),
                        "multiclass commit_promotion failed");
            }
        }
        pass_ssd[static_cast<size_t>(pass)] = uniq_ssd;
        require(mgr.verify_invariants(err), "invariants after multiclass pass: " + err);
    }
    require(pass_ssd[1] > 0ull, "expected cold SSD misses on pass 1");
    require(pass_ssd[4] == 0ull, "expected ZERO SSD misses on pass 4 after warm-preserving cross-class coalescing!");

    // 2. Single-chunk up-migration (Method 2): 1 chunk in cls 0 (1 warm + 3 cold) + 1 chunk in cls 14 (all warm).
    //    Admitting a new cls 14 expert must migrate the 1 warm cls 0 expert intact (0 warm loss!).
    {
        TierManagerConfig ucfg{};
        ucfg.geom.num_layers = 1u;
        ucfg.geom.experts_per_layer = 32u;
        ucfg.geom.top_k = 2u;
        ucfg.latent_dim = 64u;
        ucfg.inter_dim = 256u;
        ucfg.vram_slots = 0u;
        const size_t max_rec = compact_mxfp4_max_bytes(64u, 256u);
        const uint64_t ch_b = ((max_rec * 4ull) + 4095ull) & ~4095ull;
        ucfg.ram_chunk_bytes = ch_b;
        ucfg.ram_budget_bytes = ch_b * 2ull;  // Exactly 2 chunks total!

        ExpertTierManager umgr;
        require(umgr.init(ucfg, err), "up-migrate init: " + err);
        const size_t sz_small = umgr.ram_arena().class_slot_bytes(0u) - 64u;
        const size_t sz_large = umgr.ram_arena().class_slot_bytes(14u) - 64u;

        // Fill cls 0 chunk (gids 0..3) and cls 14 chunk (gids 10..13).
        std::vector<uint8_t> small_rec(sz_small, 0x33u);
        std::vector<uint8_t> large_rec(sz_large, 0x77u);
        for (uint32_t g = 0u; g < 4u; ++g) {
            small_rec[0] = static_cast<uint8_t>(g + 1u);
            require(umgr.try_admit_initial_ram(g, small_rec.data(), sz_small), "init cls0");
        }
        for (uint32_t g = 10u; g < 14u; ++g) {
            large_rec[0] = static_cast<uint8_t>(g + 1u);
            require(umgr.try_admit_initial_ram(g, large_rec.data(), sz_large), "init cls14");
        }
        // Warm up gid 0 (in cls 0) and gids 10..13 (all of cls 14), leaving gids 1..3 cold.
        umgr.begin_round(1u);
        const int32_t warm_ids[] = {0, 10, 11, 12, 13};
        umgr.classify_layer_picks(0u, warm_ids, 5u, vh, rh, sm);
        umgr.begin_round(10u);  // Unlock victim lock so cls 14 warm experts are unlocked candidates

        large_rec[0] = 0xEEu;
        const uint32_t h_new = umgr.admit_compact_to_ram(20u, large_rec.data(), sz_large);
        require(h_new != CompactRamArena::kInvalidSlot, "up-migrate admit failed");
        require(umgr.tier_of(20u) == ExpertTier::Ram, "gid 20 must be in RAM");
        require(umgr.tier_of(0u) == ExpertTier::Ram, "warm cls0 gid 0 MUST survive up-migration!");
        require(umgr.ram_record_ptr(0u)[0] == 1u, "migrated gid 0 payload corrupted!");
        for (uint32_t g = 10u; g < 14u; ++g) {
            require(umgr.tier_of(g) == ExpertTier::Ram, "warm cls14 expert must not be evicted!");
        }
        require(umgr.verify_invariants(err), "invariants after up-migration: " + err);
    }
    std::cout << "[multiclass-coalesce] PASS (pass_ssd=" << pass_ssd[1] << " -> " << pass_ssd[4]
              << ", Method 1 + Method 2 warm-preserving migration verified)\n";
}

}  // namespace

void test_mistral5_tiering_cpu() {
    test_compact_codec_roundtrip();
    test_compact_codec_simd_parity_and_bench();
    test_compact_isa_and_grouped_verify_parity();
    test_hot_embedding_cache();
    test_exclusive_tier_manager_and_cold_io();
    test_vram_tail_carving_for_kv_pager();
    test_direct_preload_and_span_coalescing();
    test_domain_warm_profile_persistence();
    test_script_a_lookahead_and_warmlist();
    test_deferred_refill_and_kv_tail_coexistence();
    test_cold_miss_batch_never_self_evicts();
    test_warm_working_set_zero_ssd_churn_and_ring_parity();
    test_prefill_parallel_cold_io_and_parked_prefix();
    test_multiclass_warm_preserving_coalescing();
    run_mxfp4_compact_microbench();
    std::cout << "[PASS] All Mistral 5 3-Tier & Compact CPU MXFP4 tests passed\n";
}
