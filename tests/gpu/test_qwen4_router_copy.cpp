#include "../support/scoped_env.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace extensa::tests {

void test_router_packed_d2h_and_zero_spill() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    namespace D = extensa::models::qwen4_moe::dflash2_kernels;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(2ull << 20, err), err.c_str());

    constexpr uint32_t kB = 8u;
    constexpr uint32_t kE = 256u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_logits(kB * kE);
    for (float& x : h_logits) x = nd(rng);
    std::vector<int32_t> h_map(kE, -1);
    for (uint32_t e = 0u; e < kE; e += 3u) h_map[e] = static_cast<int32_t>(e / 3u);

    auto* d_logits = static_cast<float*>(arena.alloc(h_logits.size() * sizeof(float), 256));
    auto* d_map = static_cast<int32_t*>(arena.alloc(h_map.size() * sizeof(int32_t), 256));
    auto* d_ids_a = static_cast<int32_t*>(arena.alloc(16 * 8 * sizeof(int32_t), 256));
    auto* d_w_a = static_cast<float*>(arena.alloc(16 * 8 * sizeof(float), 256));
    auto* d_ids_b = static_cast<int32_t*>(arena.alloc(16 * 8 * sizeof(int32_t), 256));
    auto* d_w_b = static_cast<float*>(arena.alloc(16 * 8 * sizeof(float), 256));
    auto* d_us = static_cast<const uint8_t**>(arena.alloc(256 * sizeof(const uint8_t*), 256));
    auto* d_uo = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_uc = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_pt = static_cast<uint32_t*>(arena.alloc(256 * sizeof(uint32_t), 256));
    auto* d_pw = static_cast<float*>(arena.alloc(256 * sizeof(float), 256));
    auto* d_nu = static_cast<uint32_t*>(arena.alloc(64, 256));
    auto* d_fake_cache = static_cast<const uint8_t*>(arena.alloc(256, 256));

    EXTENSA_ASSERT(cuda_copy_h2d(d_logits, h_logits.data(), h_logits.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_map, h_map.data(), h_map.size() * sizeof(int32_t), err));

    EXTENSA_ASSERT_MSG(extensa::models::qwen4_moe::kernels::moe_router_top8_and_plan_batch(
                           d_logits, d_ids_a, d_w_a, d_map, d_fake_cache, 256ull, kB,
                           d_us, d_uo, d_uc, d_pt, d_pw, d_nu, nullptr, err, /*pack_weights_after_ids=*/false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(extensa::models::qwen4_moe::kernels::moe_router_top8_and_plan_batch(
                           d_logits, d_ids_b, d_w_b, d_map, d_fake_cache, 256ull, kB,
                           d_us, d_uo, d_uc, d_pt, d_pw, d_nu, nullptr, err, /*pack_weights_after_ids=*/true),
                       err.c_str());
    EXTENSA_ASSERT(cuda_sync(err));

    std::vector<int32_t> h_ids_a(kB * 8u), h_packed_b(kB * 16u);
    std::vector<float> h_w_a(kB * 8u), h_w_b(kB * 8u);
    EXTENSA_ASSERT(cuda_copy_d2h(h_ids_a.data(), d_ids_a, h_ids_a.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_w_a.data(), d_w_a, h_w_a.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_packed_b.data(), d_ids_b, h_packed_b.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_d2h(h_w_b.data(), d_w_b, h_w_b.size() * sizeof(float), err));

    std::vector<float> h_packed_w(kB * 8u);
    std::memcpy(h_packed_w.data(), h_packed_b.data() + kB * 8u, kB * 8u * sizeof(float));
    for (uint32_t i = 0u; i < kB * 8u; ++i) {
        EXTENSA_ASSERT(h_packed_b[i] == h_ids_a[i]);
        EXTENSA_ASSERT(h_w_b[i] == h_w_a[i]);
        EXTENSA_ASSERT(h_packed_w[i] == h_w_a[i]);
    }
    std::printf("[PASS] router_packed_d2h_and_zero_spill (bit-exact 512B packed ids+weights)\n");
}

}  // namespace extensa::tests
