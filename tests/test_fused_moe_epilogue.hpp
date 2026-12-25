#pragma once

// Fused MoE down + shared expert + 4-stream HC post-residual (+ optional next-layer per-stream RMSNorm)
// epilogue tests:
//   - test_fused_moe_epilogue_cpu(): runs under --cpu-only; verifies all gating invariants (8 GB hybrid /
//     RTX 5060 strictly OFF), runtime override get/set, DecodeGraphKey differentiation, and CPU reference
//     numerical parity of the fused epilogue math (including 16-row tile sum_sq reduction).
//   - run_fused_moe_epilogue_gpu_parity_tests(): runs on GPU (sm_75+); compares
//     ops::nvfp4_experts_batch_grouped_fused_epilogue vs ops::nvfp4_experts_batch_grouped +
//     dflash2_kernels::moe_combine_post_residual_rmsnorm across B = 1, 2, 4, 8, DoNorm = {false, true},
//     U == 0, forked aux stream + ev_moe_join_, unsynced back-to-back launches, and CUDA graph capture/replay.

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace extensa::ops {
void set_moe_stream8_override(int mode);
}  // namespace extensa::ops

namespace extensa::tests {

namespace detail_fused_moe_epi {

inline ops::FusedMoeEpilogueInputs base_eligible_inputs() {
    ops::FusedMoeEpilogueInputs in{};
    in.all_vram = true;
    in.large_blackwell = true;
    in.is_sm61 = false;
    in.stream8_enabled = true;
    in.epilogue_enabled = true;
    in.retire_ctr_ready = true;
    in.batch = 1u;
    in.hidden_size = models::qwen4_moe::Qwen4A3BShape::kHiddenSize;
    in.inter_size = models::qwen4_moe::Qwen4A3BShape::kMoeInter;
    in.hc = models::qwen4_moe::Qwen4A3BShape::kHcCount;
    return in;
}

inline bool f32_bits_equal(float a, float b) {
    uint32_t ua = 0u, ub = 0u;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

inline float host_sigmoidf(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

struct FusedEpiSlotLayout {
    uint32_t H{0};
    uint32_t I{0};
    uint64_t g_data_off{0}, g_scale_off{0}, g_scale_bytes{0};
    uint64_t u_data_off{0}, u_scale_off{0}, u_scale_bytes{0};
    uint64_t d_data_off{0}, d_scale_off{0}, d_scale_bytes{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};
};

inline FusedEpiSlotLayout make_u8_slot_layout(uint32_t H, uint32_t I) {
    FusedEpiSlotLayout l{};
    l.H = H;
    l.I = I;
    const uint64_t gu_data = static_cast<uint64_t>(I) * (H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(H) * (I >> 1);
    l.g_scale_bytes = static_cast<uint64_t>(I) * (H >> 4);
    l.u_scale_bytes = l.g_scale_bytes;
    l.d_scale_bytes = static_cast<uint64_t>(H) * (I >> 4);
    uint64_t off = 0ull;
    l.g_data_off = off; off = align_up(off + gu_data, 256);
    l.g_scale_off = off; off = align_up(off + l.g_scale_bytes, 256);
    l.u_data_off = off; off = align_up(off + gu_data, 256);
    l.u_scale_off = off; off = align_up(off + l.u_scale_bytes, 256);
    l.d_data_off = off; off = align_up(off + dn_data, 256);
    l.d_scale_off = off; off = align_up(off + l.d_scale_bytes, 256);
    l.meta_off = off; off = align_up(off + 256ull, 256);
    l.slot_bytes = off;
    return l;
}

inline void fill_synth_expert_slot(uint8_t* slot, const FusedEpiSlotLayout& l, uint32_t seed) {
    std::mt19937 rng(seed);
    std::memset(slot, 0, static_cast<size_t>(l.slot_bytes));
    const uint64_t gu_data = static_cast<uint64_t>(l.I) * (l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(l.H) * (l.I >> 1);
    auto fill_raw = [&](uint64_t off, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) slot[off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    };
    auto fill_sc = [&](uint64_t off, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) slot[off + i] = static_cast<uint8_t>(0x24u + (rng() % 0x2Cu));
    };
    fill_raw(l.g_data_off, gu_data);
    fill_raw(l.u_data_off, gu_data);
    fill_raw(l.d_data_off, dn_data);
    fill_sc(l.g_scale_off, l.g_scale_bytes);
    fill_sc(l.u_scale_off, l.u_scale_bytes);
    fill_sc(l.d_scale_off, l.d_scale_bytes);
    auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(slot + l.meta_off);
    meta->gate_input_scale = 1.0f;
    meta->gate_weight_scale2 = 0.015f;
    meta->up_input_scale = 1.0f;
    meta->up_weight_scale2 = 0.013f;
    meta->down_input_scale = 1.0f;
    meta->down_weight_scale2 = 0.017f;
    ops::stamp_expert_scale_flags(slot,
                                  l.g_scale_off, l.g_scale_bytes,
                                  l.u_scale_off, l.u_scale_bytes,
                                  l.d_scale_off, l.d_scale_bytes,
                                  l.meta_off);
}

}  // namespace detail_fused_moe_epi

inline void test_fused_moe_epilogue_cpu() {
    using namespace detail_fused_moe_epi;
    using models::qwen4_moe::DecodeGraphKey;

    // 1. Gating invariants: baseline eligible on all_vram large Blackwell for B=1..8.
    for (uint32_t b = 1u; b <= 8u; ++b) {
        auto in = base_eligible_inputs();
        in.batch = b;
        EXTENSA_ASSERT(ops::fused_moe_epilogue_eligible(in));
    }

    // 8 GB hybrid / RTX 5060 MUST stay strictly disabled (even when epilogue_enabled=true).
    {
        auto in = base_eligible_inputs();
        in.all_vram = false;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.large_blackwell = false;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.all_vram = false;
        in.large_blackwell = false;
        in.epilogue_enabled = true;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    // Pascal sm_61, disabled stream8, disabled env toggle, unallocated retire_ctr.
    {
        auto in = base_eligible_inputs();
        in.is_sm61 = true;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.stream8_enabled = false;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.epilogue_enabled = false;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.retire_ctr_ready = false;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    // Batch, hc, hidden, inter bounds.
    {
        auto in = base_eligible_inputs();
        in.batch = 0u;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
        in.batch = 9u;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.hc = 2u;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
        in.hc = 8u;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }
    {
        auto in = base_eligible_inputs();
        in.hidden_size = 64u;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
        in.hidden_size = 2048u;
        in.inter_size = 192u;
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_eligible(in));
    }

    // 2. Runtime override save/set/restore.
    {
        const int saved = ops::get_fused_moe_epilogue_override();
        ops::set_fused_moe_epilogue_override(0);
        EXTENSA_ASSERT(!ops::fused_moe_epilogue_enabled());
        ops::set_fused_moe_epilogue_override(1);
        EXTENSA_ASSERT(ops::fused_moe_epilogue_enabled());
        ops::set_fused_moe_epilogue_override(saved);
    }

    // 3. DecodeGraphKey distinguishes fused_moe_epilogue.
    {
        DecodeGraphKey k0{};
        DecodeGraphKey k1{};
        EXTENSA_ASSERT(k0 == k1);
        k1.fused_moe_epilogue = true;
        EXTENSA_ASSERT(!(k0 == k1));
        k0.fused_moe_epilogue = true;
        EXTENSA_ASSERT(k0 == k1);
    }

    // 4. Pure CPU numerical parity check of the fused epilogue math vs moe_combine_post_residual_rmsnorm:
    //    Verifies bit-identical R_new and <= 1e-5f RMSNorm parity across B = 1, 2, 4, 8.
    constexpr uint32_t H = 2048u;
    constexpr uint32_t HC = 4u;
    constexpr uint32_t kTile = 16u;
    constexpr uint32_t kTiles = H / kTile;
    constexpr float kEps = 1e-6f;
    std::mt19937 rng(0x5090BEEFu);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (uint32_t batch : {1u, 2u, 4u, 8u}) {
        std::vector<float> R_init(batch * HC * H);
        std::vector<float> routed(batch * H);
        std::vector<float> shared(batch * H);
        std::vector<float> shared_gate(batch);
        std::vector<float> inject(batch * HC);
        std::vector<float> next_gamma(HC * H);
        for (float& v : R_init) v = dist(rng);
        for (float& v : routed) v = dist(rng);
        for (float& v : shared) v = dist(rng);
        for (float& v : shared_gate) v = dist(rng);
        for (float& v : inject) v = dist(rng);
        for (float& v : next_gamma) v = 0.5f + 0.5f * dist(rng);

        // Reference (unfused moe_combine_post_residual_rmsnorm order).
        std::vector<float> R_ref = R_init;
        std::vector<float> xn_ref(batch * HC * H, 0.0f);
        for (uint32_t n = 0u; n < batch; ++n) {
            const float sg = host_sigmoidf(shared_gate[n]);
            for (uint32_t c = 0u; c < HC; ++c) {
                const float w = 2.0f * host_sigmoidf(inject[n * HC + c] / static_cast<float>(HC));
                const size_t r_base = (static_cast<size_t>(n) * HC + c) * H;
                double sum_sq_ref = 0.0;
                for (uint32_t d = 0u; d < H; ++d) {
                    const float bo = std::fma(shared[n * H + d], sg, routed[n * H + d]);
                    const float rv = std::fma(bo, w, R_ref[r_base + d]);
                    R_ref[r_base + d] = rv;
                    sum_sq_ref += static_cast<double>(rv) * static_cast<double>(rv);
                }
                const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq_ref) * (1.0f / 2048.0f) + kEps);
                for (uint32_t d = 0u; d < H; ++d) {
                    xn_ref[r_base + d] = R_ref[r_base + d] * inv_rms * next_gamma[c * H + d];
                }
            }
        }

        // Fused simulation (exact 16-row tile sum_sq + deterministic tile reduction).
        std::vector<float> R_fused = R_init;
        std::vector<float> tile_ss(batch * HC * kTiles, 0.0f);
        for (uint32_t tile = 0u; tile < kTiles; ++tile) {
            for (uint32_t n = 0u; n < batch; ++n) {
                const float sg = host_sigmoidf(shared_gate[n]);
                for (uint32_t c = 0u; c < HC; ++c) {
                    const uint32_t sc_idx = n * HC + c;
                    const float w = 2.0f * host_sigmoidf(inject[sc_idx] * 0.25f);
                    float sq = 0.0f;
                    for (uint32_t r = 0u; r < kTile; ++r) {
                        const uint32_t d = tile * kTile + r;
                        const float bo = std::fma(shared[n * H + d], sg, routed[n * H + d]);
                        const size_t r_idx = static_cast<size_t>(sc_idx) * H + d;
                        const float rv = std::fma(bo, w, R_fused[r_idx]);
                        R_fused[r_idx] = rv;
                        sq += rv * rv;
                    }
                    tile_ss[static_cast<size_t>(sc_idx) * kTiles + tile] = sq;
                }
            }
        }
        std::vector<float> xn_fused(batch * HC * H, 0.0f);
        for (uint32_t sc_idx = 0u; sc_idx < batch * HC; ++sc_idx) {
            float sum = 0.0f;
            for (uint32_t tile = 0u; tile < kTiles; ++tile) {
                sum += tile_ss[static_cast<size_t>(sc_idx) * kTiles + tile];
            }
            const float inv_rms = 1.0f / std::sqrt(sum * (1.0f / 2048.0f) + kEps);
            const uint32_t c = sc_idx & 3u;
            for (uint32_t d = 0u; d < H; ++d) {
                xn_fused[static_cast<size_t>(sc_idx) * H + d] =
                    R_fused[static_cast<size_t>(sc_idx) * H + d] * inv_rms * next_gamma[c * H + d];
            }
        }

        for (size_t i = 0; i < R_ref.size(); ++i) {
            EXTENSA_ASSERT(f32_bits_equal(R_ref[i], R_fused[i]));
        }
        float max_xn_diff = 0.0f;
        for (size_t i = 0; i < xn_ref.size(); ++i) {
            max_xn_diff = std::max(max_xn_diff, std::fabs(xn_ref[i] - xn_fused[i]));
        }
        EXTENSA_ASSERT(max_xn_diff <= 1e-5f);
    }

    std::printf("test_fused_moe_epilogue_cpu: OK\n");
}

inline void run_fused_moe_epilogue_gpu_parity_tests() {
    using namespace detail_fused_moe_epi;
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        std::printf("[SKIP] test_fused_moe_epilogue_gpu_parity (no CUDA device)\n");
        return;
    }
    const int cc = prop.major * 10 + prop.minor;
    if (cc < 75) {
        std::printf("[SKIP] test_fused_moe_epilogue_gpu_parity (sm_%d < sm_75)\n", cc);
        return;
    }

    constexpr uint32_t H = 2048u;
    constexpr uint32_t I = 512u;
    constexpr uint32_t HC = 4u;
    constexpr uint32_t kMaxB = 8u;
    constexpr uint32_t kTopK = 8u;
    constexpr uint32_t kNumExperts = 16u;
    constexpr float kEps = 1e-6f;

    const FusedEpiSlotLayout lay = make_u8_slot_layout(H, I);
    std::vector<uint8_t> h_slots(static_cast<size_t>(kNumExperts) * lay.slot_bytes);
    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        fill_synth_expert_slot(h_slots.data() + static_cast<size_t>(e) * lay.slot_bytes, lay, 0xA000u + e * 37u);
    }

    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaStreamCreate(&aux_stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) == cudaSuccess);

    // Force stream8 ON for the reference nvfp4_experts_batch_grouped comparison so both sides run identical MMA math.
    ops::set_moe_stream8_override(1);

    uint8_t* d_slots = nullptr;
    float* d_x = nullptr;
    uint16_t* d_x_f16 = nullptr;
    float* d_inter = nullptr;
    float* d_routed_ref = nullptr;
    float* d_shared = nullptr;
    float* d_shared_src = nullptr;
    float* d_shared_gate = nullptr;
    float* d_inject = nullptr;
    float* d_next_gamma = nullptr;
    float* d_R_ref = nullptr;
    float* d_R_fused = nullptr;
    float* d_xn_ref = nullptr;
    float* d_xn_fused = nullptr;
    float* d_tile_ss = nullptr;
    uint32_t* d_retire_ctr = nullptr;
    const uint8_t** d_uslots = nullptr;
    uint32_t* d_uoff = nullptr;
    uint32_t* d_ucnt = nullptr;
    uint32_t* d_ptok = nullptr;
    float* d_pw = nullptr;
    uint32_t* d_nu = nullptr;

    EXTENSA_ASSERT(cudaMalloc(&d_slots, h_slots.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_x, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_x_f16, kMaxB * H * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inter, kMaxB * kTopK * I * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_routed_ref, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_shared, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_shared_src, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_shared_gate, kMaxB * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inject, kMaxB * HC * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_next_gamma, HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_R_ref, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_R_fused, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_xn_ref, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_xn_fused, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_tile_ss, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_retire_ctr, sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_uslots, kMaxB * kTopK * sizeof(const uint8_t*)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_uoff, kMaxB * kTopK * sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ucnt, kMaxB * kTopK * sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ptok, kMaxB * kTopK * sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_pw, kMaxB * kTopK * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_nu, sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemset(d_retire_ctr, 0, sizeof(uint32_t)) == cudaSuccess);

    std::mt19937 rng(0x120A5090u);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

    auto run_case = [&](uint32_t batch, bool do_norm, bool force_zero_u, bool use_aux_fork, uint32_t repeats) {
        std::vector<float> h_x(batch * H);
        std::vector<float> h_shared(batch * H);
        std::vector<float> h_sg(batch);
        std::vector<float> h_inj(batch * HC);
        std::vector<float> h_gamma(HC * H);
        std::vector<float> h_R0(batch * HC * H);
        for (float& v : h_x) v = dist(rng);
        for (float& v : h_shared) v = dist(rng);
        for (float& v : h_sg) v = dist(rng);
        for (float& v : h_inj) v = dist(rng);
        for (float& v : h_gamma) v = 0.5f + 0.5f * dist(rng);
        for (float& v : h_R0) v = dist(rng);

        // Build deterministic grouped routing plan across kNumExperts.
        std::vector<std::vector<std::pair<uint32_t, float>>> buckets(kNumExperts);
        if (!force_zero_u) {
            for (uint32_t n = 0u; n < batch; ++n) {
                float wsum = 0.0f;
                std::vector<float> wts(kTopK);
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    wts[k] = 0.1f + 0.05f * static_cast<float>(k);
                    wsum += wts[k];
                }
                for (uint32_t k = 0u; k < kTopK; ++k) {
                    const uint32_t e = (n * 3u + k) % kNumExperts;
                    buckets[e].push_back({n, wts[k] / wsum});
                }
            }
        }
        std::vector<const uint8_t*> h_uslots;
        std::vector<uint32_t> h_uoff, h_ucnt, h_ptok;
        std::vector<float> h_pw;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            if (buckets[e].empty()) continue;
            h_uslots.push_back(d_slots + static_cast<size_t>(e) * lay.slot_bytes);
            h_uoff.push_back(static_cast<uint32_t>(h_ptok.size()));
            h_ucnt.push_back(static_cast<uint32_t>(buckets[e].size()));
            for (const auto& pr : buckets[e]) {
                h_ptok.push_back(pr.first);
                h_pw.push_back(pr.second);
            }
        }
        const uint32_t num_u = static_cast<uint32_t>(h_uslots.size());
        const uint32_t max_u = batch * kTopK;

        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_shared, h_shared.data(), h_shared.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_shared_src, h_shared.data(), h_shared.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_shared_gate, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inject, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_next_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_R_ref, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_R_fused, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_xn_ref, 0, batch * HC * H * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_xn_fused, 0, batch * HC * H * sizeof(float)) == cudaSuccess);
        if (num_u > 0u) {
            EXTENSA_ASSERT(cudaMemcpy(d_uslots, h_uslots.data(), num_u * sizeof(const uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_uoff, h_uoff.data(), num_u * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_ucnt, h_ucnt.data(), num_u * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_ptok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        }
        EXTENSA_ASSERT(cudaMemcpy(d_nu, &num_u, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        std::string err;
        EXTENSA_ASSERT(ops::convert_f32_to_f16(d_x, d_x_f16, batch * H, stream, err));
        const uint32_t full_mask = (1u << batch) - 1u;

        // Reference: unsynced `repeats` iterations of unfused grouped MoE + moe_combine_post_residual_rmsnorm.
        for (uint32_t rep = 0u; rep < repeats; ++rep) {
            EXTENSA_ASSERT(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                d_x, d_inter, d_routed_ref, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true, d_nu));
            EXTENSA_ASSERT(models::qwen4_moe::dflash2_kernels::moe_combine_post_residual_rmsnorm(
                d_R_ref, d_routed_ref, d_shared, d_shared_gate, nullptr, full_mask, 0u, d_inject,
                do_norm ? d_next_gamma : nullptr, do_norm ? d_xn_ref : nullptr,
                H, HC, kEps, batch, stream, err));
        }

        // Fused: unsynced `repeats` iterations (verifies retire_ctr self-reset with zero host sync).
        for (uint32_t rep = 0u; rep < repeats; ++rep) {
            bool waited = false;
            if (use_aux_fork) {
                // Poison d_shared (NaN) on the main stream so a missing join reads garbage instead of the
                // identical data the aux copy writes.
                EXTENSA_ASSERT(cudaMemsetAsync(d_shared, 0xFF, h_shared.size() * sizeof(float), stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaEventRecord(ev_fork, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamWaitEvent(aux_stream, ev_fork, 0) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_shared, h_shared.data(), h_shared.size() * sizeof(float),
                                               cudaMemcpyHostToDevice, aux_stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaEventRecord(ev_join, aux_stream) == cudaSuccess);
            }
            ops::MoeDownFusedEpilogue epi{};
            epi.R_dev = d_R_fused;
            epi.shared_out_dev = d_shared;
            epi.shared_gate_dev = d_shared_gate;
            epi.inject_dev = d_inject;
            epi.next_gamma_dev = do_norm ? d_next_gamma : nullptr;
            epi.xn_out_dev = do_norm ? d_xn_fused : nullptr;
            epi.tile_ss_scratch_dev = d_tile_ss;
            epi.retire_ctr_dev = d_retire_ctr;
            epi.hc = HC;
            epi.eps = kEps;
            epi.pre_down_wait_event = use_aux_fork ? static_cast<void*>(ev_join) : nullptr;
            epi.pre_down_event_waited = use_aux_fork ? &waited : nullptr;
            EXTENSA_ASSERT(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                d_x, d_inter, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu));
            if (use_aux_fork) EXTENSA_ASSERT(waited);
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        uint32_t ctr_after = 999u;
        EXTENSA_ASSERT(cudaMemcpy(&ctr_after, d_retire_ctr, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(ctr_after == 0u);

        std::vector<float> h_R_ref(batch * HC * H), h_R_fused(batch * HC * H);
        EXTENSA_ASSERT(cudaMemcpy(h_R_ref.data(), d_R_ref, h_R_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_R_fused.data(), d_R_fused, h_R_fused.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < h_R_ref.size(); ++i) {
            EXTENSA_ASSERT_MSG(std::isfinite(h_R_ref[i]) && std::isfinite(h_R_fused[i]),
                               "fused MoE epilogue R_new must be finite");
            EXTENSA_ASSERT_MSG(f32_bits_equal(h_R_ref[i], h_R_fused[i]),
                               "fused MoE epilogue R_new must be bit-identical to unfused reference");
        }
        if (do_norm) {
            std::vector<float> h_xn_ref(batch * HC * H), h_xn_fused(batch * HC * H);
            EXTENSA_ASSERT(cudaMemcpy(h_xn_ref.data(), d_xn_ref, h_xn_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_xn_fused.data(), d_xn_fused, h_xn_fused.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            float max_diff = 0.0f;
            for (size_t i = 0; i < h_xn_ref.size(); ++i) {
                EXTENSA_ASSERT_MSG(std::isfinite(h_xn_ref[i]) && std::isfinite(h_xn_fused[i]),
                                   "fused MoE epilogue xn must be finite");
                max_diff = std::max(max_diff, std::fabs(h_xn_ref[i] - h_xn_fused[i]));
            }
            EXTENSA_ASSERT(max_diff <= 1e-5f);
        }
    };

    for (uint32_t b : {1u, 2u, 4u, 8u}) {
        run_case(b, /*do_norm=*/false, /*force_zero_u=*/false, /*use_aux_fork=*/false, /*repeats=*/1u);
        run_case(b, /*do_norm=*/true,  /*force_zero_u=*/false, /*use_aux_fork=*/true,  /*repeats=*/4u);
    }
    // Edge case: U == 0 (*num_unique_dev == 0) with DoNorm=true.
    run_case(1u, /*do_norm=*/true, /*force_zero_u=*/true, /*use_aux_fork=*/false, /*repeats=*/2u);

    // CUDA Graph capture + 3 replays with forked aux stream + ev_moe_join_ inside the captured graph!
    {
        constexpr uint32_t batch = 8u;
        std::vector<float> h_R0(batch * HC * H);
        for (float& v : h_R0) v = dist(rng);
        EXTENSA_ASSERT(cudaMemcpy(d_R_ref, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_R_fused, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        // Reuse the B=8 plan by running 1 setup call on B=8 first, then capturing!
        std::vector<const uint8_t*> h_uslots;
        std::vector<uint32_t> h_uoff, h_ucnt, h_ptok;
        std::vector<float> h_pw;
        std::vector<std::vector<std::pair<uint32_t, float>>> buckets(kNumExperts);
        for (uint32_t n = 0u; n < batch; ++n) {
            for (uint32_t k = 0u; k < kTopK; ++k) {
                buckets[(n * 5u + k) % kNumExperts].push_back({n, 0.125f});
            }
        }
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            if (buckets[e].empty()) continue;
            h_uslots.push_back(d_slots + static_cast<size_t>(e) * lay.slot_bytes);
            h_uoff.push_back(static_cast<uint32_t>(h_ptok.size()));
            h_ucnt.push_back(static_cast<uint32_t>(buckets[e].size()));
            for (const auto& pr : buckets[e]) {
                h_ptok.push_back(pr.first);
                h_pw.push_back(pr.second);
            }
        }
        const uint32_t num_u = static_cast<uint32_t>(h_uslots.size());
        const uint32_t max_u = batch * kTopK;
        EXTENSA_ASSERT(cudaMemcpy(d_uslots, h_uslots.data(), num_u * sizeof(const uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_uoff, h_uoff.data(), num_u * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ucnt, h_ucnt.data(), num_u * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ptok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_nu, &num_u, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        std::string err;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        // Poison d_shared (NaN) inside the graph before the fork: only the joined aux copy makes it valid again.
        EXTENSA_ASSERT(cudaMemsetAsync(d_shared, 0xFF, batch * H * sizeof(float), stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaEventRecord(ev_fork, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaStreamWaitEvent(aux_stream, ev_fork, 0) == cudaSuccess);
        // Aux branch: non-aliasing D2D copy into d_shared to exercise forked graph branch joined before down_stream8_fused.
        EXTENSA_ASSERT(cudaMemcpyAsync(d_shared, d_shared_src, batch * H * sizeof(float), cudaMemcpyDeviceToDevice, aux_stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaEventRecord(ev_join, aux_stream) == cudaSuccess);
        bool waited = false;
        ops::MoeDownFusedEpilogue epi{};
        epi.R_dev = d_R_fused;
        epi.shared_out_dev = d_shared;
        epi.shared_gate_dev = d_shared_gate;
        epi.inject_dev = d_inject;
        epi.next_gamma_dev = d_next_gamma;
        epi.xn_out_dev = d_xn_fused;
        epi.tile_ss_scratch_dev = d_tile_ss;
        epi.retire_ctr_dev = d_retire_ctr;
        epi.hc = HC;
        epi.eps = kEps;
        epi.pre_down_wait_event = ev_join;
        epi.pre_down_event_waited = &waited;
        EXTENSA_ASSERT(ops::nvfp4_experts_batch_grouped_fused_epilogue(
            d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
            d_x, d_inter, batch, H, I,
            lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
            lay.d_data_off, lay.d_scale_off, lay.meta_off,
            epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu));
        EXTENSA_ASSERT(waited);
        EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

        const uint32_t full_mask = (1u << batch) - 1u;
        for (int r = 0; r < 3; ++r) {
            EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
            EXTENSA_ASSERT(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                d_x, d_inter, d_routed_ref, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true, d_nu));
            EXTENSA_ASSERT(models::qwen4_moe::dflash2_kernels::moe_combine_post_residual_rmsnorm(
                d_R_ref, d_routed_ref, d_shared, d_shared_gate, nullptr, full_mask, 0u, d_inject,
                d_next_gamma, d_xn_ref, H, HC, kEps, batch, stream, err));
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        uint32_t ctr_after = 999u;
        EXTENSA_ASSERT(cudaMemcpy(&ctr_after, d_retire_ctr, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(ctr_after == 0u);

        std::vector<float> h_R_ref(batch * HC * H), h_R_fused(batch * HC * H);
        std::vector<float> h_xn_ref(batch * HC * H), h_xn_fused(batch * HC * H);
        EXTENSA_ASSERT(cudaMemcpy(h_R_ref.data(), d_R_ref, h_R_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_R_fused.data(), d_R_fused, h_R_fused.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_xn_ref.data(), d_xn_ref, h_xn_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_xn_fused.data(), d_xn_fused, h_xn_fused.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < h_R_ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(h_R_ref[i]) && std::isfinite(h_R_fused[i]));
            EXTENSA_ASSERT(f32_bits_equal(h_R_ref[i], h_R_fused[i]));
        }
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_xn_ref.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(h_xn_ref[i]) && std::isfinite(h_xn_fused[i]));
            max_diff = std::max(max_diff, std::fabs(h_xn_ref[i] - h_xn_fused[i]));
        }
        EXTENSA_ASSERT(max_diff <= 1e-5f);

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    ops::set_moe_stream8_override(-1);
    cudaFree(d_nu);
    cudaFree(d_pw);
    cudaFree(d_ptok);
    cudaFree(d_ucnt);
    cudaFree(d_uoff);
    cudaFree(d_uslots);
    cudaFree(d_retire_ctr);
    cudaFree(d_tile_ss);
    cudaFree(d_xn_fused);
    cudaFree(d_xn_ref);
    cudaFree(d_R_fused);
    cudaFree(d_R_ref);
    cudaFree(d_next_gamma);
    cudaFree(d_inject);
    cudaFree(d_shared_gate);
    cudaFree(d_shared_src);
    cudaFree(d_shared);
    cudaFree(d_routed_ref);
    cudaFree(d_inter);
    cudaFree(d_x_f16);
    cudaFree(d_x);
    cudaFree(d_slots);
    cudaEventDestroy(ev_join);
    cudaEventDestroy(ev_fork);
    cudaStreamDestroy(aux_stream);
    cudaStreamDestroy(stream);

    std::printf("test_fused_moe_epilogue_gpu_parity: OK (B=1,2,4,8, DoNorm=0/1, U=0, aux-fork, graph-replay)\n");
}

}  // namespace extensa::tests
