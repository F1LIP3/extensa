#pragma once

// Large-Blackwell (sm_120a, >= 128 SMs) T=1..8 Software-Pipelined NVFP4 MoE Decode/Verify tests:
//   - test_moe_t8_5090_cpu(): runs under --cpu-only (safe on sm_61); directly exercises the production
//     constexpr dispatch predicates in gemv.hpp (RTX 5060 / 8 GB & sm_61 strict OFF, EXTENSA_MOE_T8_PIPE
//     opt-out & override, EXTENSA_MOE_L2_HINTS pipe policy) and runtime override round-trip.
//   - run_moe_t8_5090_gpu_parity_tests(): runs on GPU (sm_75+); verifies 0-ULP bit-exact parity
//     between EXTENSA_MOE_T8_PIPE=1 (pipelined Stream8WFrag/Stream8Frag bw kernels) and legacy
//     stream8 (EXTENSA_MOE_T8_PIPE=0) at Qwen4-35B-A3B shape (H=2048, I=512, HC=4) across:
//       * All batches B = 1, 2, 3, 4, 5, 6, 7, 8 (including an 8-token shared expert cnt==8 on B=8)
//       * Both U8 (Sc6=false) and SC6 (Sc6=true) expert scale layouts
//       * Unfused zero_out={true,false}, softcap, and fused DoNorm={false,true} + L2 hints {0,1}
//       * Explicit U edge cases: U=1, U=3 (idle DownPar lanes), U=64 (full SMEM cache limit),
//         and U=0 (unfused zero_out={true,false} + fused device-side & host-side zero)
//       * Unfused back-to-back in-place slot rewrite coherence (hybrid 5090 safety)
//       * Forked aux stream (ev_moe_join_) + CUDA Graph 3x replay with CHANGED routes (U8 & SC6)

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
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

namespace detail_moe_t8_5090 {

inline uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

inline bool f32_bits_equal(float a, float b) {
    return f32_bits(a) == f32_bits(b);
}

inline void assert_vec_bits_equal(const char* tag,
                                  int sc6_i,
                                  uint32_t batch,
                                  int sub,
                                  const std::vector<float>& ref,
                                  const std::vector<float>& bw) {
    EXTENSA_ASSERT(ref.size() == bw.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = ref[i];
        const float b = bw[i];
        if (!std::isfinite(r) || !std::isfinite(b) || !f32_bits_equal(r, b)) {
            std::fprintf(stderr,
                         "[moe_t8_5090 FAIL] %s sc6=%d B=%u sub=%d idx=%zu ref=%.8g (0x%08x) bw=%.8g (0x%08x) diff=%.3e\n",
                         tag, sc6_i, batch, sub, i, r, f32_bits(r), b, f32_bits(b), std::fabs(r - b));
            EXTENSA_ASSERT(std::isfinite(r) && std::isfinite(b));
            EXTENSA_ASSERT(f32_bits_equal(r, b));
        }
    }
}

struct MoeT8SlotLayout {
    uint32_t H{2048u};
    uint32_t I{512u};
    bool sc6{false};
    uint64_t g_data_off{0}, g_scale_off{0}, g_scale_bytes{0};
    uint64_t u_data_off{0}, u_scale_off{0}, u_scale_bytes{0};
    uint64_t d_data_off{0}, d_scale_off{0}, d_scale_bytes{0};
    uint64_t meta_off{0};
    uint64_t slot_bytes{0};
};

inline MoeT8SlotLayout make_slot_layout(bool sc6) {
    MoeT8SlotLayout l{};
    l.H = 2048u;
    l.I = 512u;
    l.sc6 = sc6;
    const uint64_t gu_data = static_cast<uint64_t>(l.I) * (l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(l.H) * (l.I >> 1);
    const uint64_t gu_u8 = static_cast<uint64_t>(l.I) * (l.H >> 4);
    const uint64_t dn_u8 = static_cast<uint64_t>(l.H) * (l.I >> 4);
    l.g_scale_bytes = sc6 ? ((gu_u8 * 3ull) >> 2) : gu_u8;
    l.u_scale_bytes = l.g_scale_bytes;
    l.d_scale_bytes = sc6 ? ((dn_u8 * 3ull) >> 2) : dn_u8;
    uint64_t off = 0ull;
    l.g_data_off = off;  off = align_up(off + gu_data, 256);
    l.g_scale_off = off; off = align_up(off + l.g_scale_bytes, 256);
    l.u_data_off = off;  off = align_up(off + gu_data, 256);
    l.u_scale_off = off; off = align_up(off + l.u_scale_bytes, 256);
    l.d_data_off = off;  off = align_up(off + dn_data, 256);
    l.d_scale_off = off; off = align_up(off + l.d_scale_bytes, 256);
    l.meta_off = off;    off = align_up(off + 256ull, 256);
    l.slot_bytes = off;
    return l;
}

inline void fill_synth_slot(uint8_t* slot, const MoeT8SlotLayout& l, uint32_t seed) {
    std::mt19937 rng(seed);
    std::memset(slot, 0, static_cast<size_t>(l.slot_bytes));
    const uint64_t gu_data = static_cast<uint64_t>(l.I) * (l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(l.H) * (l.I >> 1);
    for (uint64_t i = 0; i < gu_data; ++i) slot[l.g_data_off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (uint64_t i = 0; i < gu_data; ++i) slot[l.u_data_off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    for (uint64_t i = 0; i < dn_data; ++i) slot[l.d_data_off + i] = static_cast<uint8_t>(rng() & 0xFFu);

    // Valid non-NaN positive FP8 E4M3 block scales within a 6-bit dynamic range (0x24..0x4B -> span <= 40 < 64).
    const size_t gu_u8 = static_cast<size_t>(l.I) * (l.H >> 4);
    const size_t dn_u8 = static_cast<size_t>(l.H) * (l.I >> 4);
    std::vector<uint8_t> gs(gu_u8), us(gu_u8), ds(dn_u8);
    for (uint8_t& v : gs) v = static_cast<uint8_t>(0x24u + (rng() % 0x28u));
    for (uint8_t& v : us) v = static_cast<uint8_t>(0x24u + (rng() % 0x28u));
    for (uint8_t& v : ds) v = static_cast<uint8_t>(0x24u + (rng() % 0x28u));

    auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(slot + l.meta_off);
    meta->gate_input_scale = 1.0f;
    meta->gate_weight_scale2 = 0.015f;
    meta->up_input_scale = 1.0f;
    meta->up_weight_scale2 = 0.013f;
    meta->down_input_scale = 1.0f;
    meta->down_weight_scale2 = 0.017f;

    if (l.sc6) {
        const auto rg = ops::sc6_scan_scales(gs.data(), gs.size());
        const auto ru = ops::sc6_scan_scales(us.data(), us.size());
        const auto rd = ops::sc6_scan_scales(ds.data(), ds.size());
        EXTENSA_ASSERT(rg.fits_sc6 && ru.fits_sc6 && rd.fits_sc6);
        ops::sc6_pack_scales(gs.data(), gs.size(), rg.min_val, slot + l.g_scale_off);
        ops::sc6_pack_scales(us.data(), us.size(), ru.min_val, slot + l.u_scale_off);
        ops::sc6_pack_scales(ds.data(), ds.size(), rd.min_val, slot + l.d_scale_off);
        meta->pad[0] = ops::kExpertScaleFlagsMagic | ops::kExpertScalePackedSc6;
        meta->pad[1] = static_cast<uint32_t>(rg.min_val)
                        | (static_cast<uint32_t>(ru.min_val) << 8)
                        | (static_cast<uint32_t>(rd.min_val) << 16)
                        | ops::kExpertSc6BasesTag;
    } else {
        std::memcpy(slot + l.g_scale_off, gs.data(), gs.size());
        std::memcpy(slot + l.u_scale_off, us.data(), us.size());
        std::memcpy(slot + l.d_scale_off, ds.data(), ds.size());
        ops::stamp_expert_scale_flags(slot, l.g_scale_off, l.g_scale_bytes,
                                      l.u_scale_off, l.u_scale_bytes,
                                      l.d_scale_off, l.d_scale_bytes, l.meta_off);
    }
}

struct RoutePlan {
    std::vector<const uint8_t*> uslots;
    std::vector<uint32_t> uoff;
    std::vector<uint32_t> ucnt;
    std::vector<uint32_t> ptok;
    std::vector<float> pw;
    uint32_t U() const { return static_cast<uint32_t>(uslots.size()); }
};

inline RoutePlan build_route_plan(const std::vector<std::vector<std::pair<uint32_t, float>>>& per_exp,
                                  const uint8_t* d_slots,
                                  uint64_t slot_bytes) {
    RoutePlan plan{};
    for (uint32_t e = 0; e < per_exp.size(); ++e) {
        if (per_exp[e].empty()) continue;
        plan.uslots.push_back(d_slots + static_cast<size_t>(e) * slot_bytes);
        plan.uoff.push_back(static_cast<uint32_t>(plan.ptok.size()));
        plan.ucnt.push_back(static_cast<uint32_t>(per_exp[e].size()));
        for (const auto& [tok, w] : per_exp[e]) {
            plan.ptok.push_back(tok);
            plan.pw.push_back(w);
        }
    }
    return plan;
}

inline RoutePlan make_random_route(uint32_t batch,
                                   uint32_t topk,
                                   uint32_t pool_e,
                                   const uint8_t* d_slots,
                                   uint64_t slot_bytes,
                                   std::mt19937& rng,
                                   std::uniform_real_distribution<float>& dist,
                                   bool force_shared_all_tokens = false) {
    std::vector<std::vector<std::pair<uint32_t, float>>> per_exp(pool_e);
    for (uint32_t tok = 0; tok < batch; ++tok) {
        std::vector<uint32_t> picked;
        if (force_shared_all_tokens) picked.push_back(0u);
        while (picked.size() < topk) {
            const uint32_t e = force_shared_all_tokens ? (1u + (rng() % (pool_e - 1u))) : (rng() % pool_e);
            if (std::find(picked.begin(), picked.end(), e) == picked.end()) picked.push_back(e);
        }
        float wsum = 0.0f;
        std::vector<float> ws(topk);
        for (uint32_t k = 0; k < topk; ++k) {
            ws[k] = 0.05f + std::fabs(dist(rng));
            wsum += ws[k];
        }
        for (uint32_t k = 0; k < topk; ++k) {
            per_exp[picked[k]].push_back({tok, ws[k] / wsum});
        }
    }
    return build_route_plan(per_exp, d_slots, slot_bytes);
}

inline void upload_route_async(const RoutePlan& plan,
                               const uint8_t** d_uslots,
                               uint32_t* d_uoff,
                               uint32_t* d_ucnt,
                               uint32_t* d_ptok,
                               float* d_pw,
                               uint32_t* d_nu,
                               cudaStream_t stream) {
    const uint32_t U = plan.U();
    if (U > 0u) {
        EXTENSA_ASSERT(cudaMemcpyAsync(d_uslots, plan.uslots.data(), U * sizeof(const uint8_t*),
                                       cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpyAsync(d_uoff, plan.uoff.data(), U * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpyAsync(d_ucnt, plan.ucnt.data(), U * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpyAsync(d_ptok, plan.ptok.data(), plan.ptok.size() * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpyAsync(d_pw, plan.pw.data(), plan.pw.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream) == cudaSuccess);
    }
    EXTENSA_ASSERT(cudaMemcpyAsync(d_nu, &U, sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess);
}

}  // namespace detail_moe_t8_5090

inline void test_moe_t8_5090_cpu() {
    // 1. Strict 8 GB RTX 5060 / small-GPU non-regression via production constexpr predicate in gemv.hpp:
    //    always OFF when large_blackwell==false unless explicit test override >= 0.
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/0, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/1, /*ov=*/-1));
    EXTENSA_ASSERT(ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/-1, /*ov=*/1));

    // 2. Strict sm_61 OFF even with explicit override (never touches runtime CUDA queries here).
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/true, /*env=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/true, /*env=*/1, /*ov=*/1));

    // 3. Large Blackwell (>= 128 SMs): default ON when unset, clean opt-out via env=0 or override=0.
    EXTENSA_ASSERT(ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/1, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/0, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/1, /*ov=*/0));
    EXTENSA_ASSERT(ops::moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/0, /*ov=*/1));

    // 4. Pipe L2 hints gating via production constexpr predicate in gemv.hpp:
    //    default ON on CUDA >= 13.4, respects env=0 opt-out and compiled_support=false.
    EXTENSA_ASSERT(ops::moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/0, /*ov=*/-1));
    EXTENSA_ASSERT(ops::moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/1, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/1, /*ov=*/0));
    EXTENSA_ASSERT(ops::moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/0, /*ov=*/1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_l2_hints_active(/*compiled=*/false, /*env_raw=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!ops::moe_t8_pipe_l2_hints_active(/*compiled=*/false, /*env_raw=*/1, /*ov=*/1));

    // 5. Runtime override round-trip (restore -1 cleanly).
    const int saved = ops::get_moe_t8_pipe_override();
    ops::set_moe_t8_pipe_override(0);
    EXTENSA_ASSERT(ops::get_moe_t8_pipe_override() == 0);
    ops::set_moe_t8_pipe_override(1);
    EXTENSA_ASSERT(ops::get_moe_t8_pipe_override() == 1);
    ops::set_moe_t8_pipe_override(saved);
    EXTENSA_ASSERT(ops::get_moe_t8_pipe_override() == saved);

    std::printf("[PASS] test_moe_t8_5090_cpu (production constexpr gating, 5060/sm61 safety, L2 policy, override)\n");
}

inline void run_moe_t8_5090_gpu_parity_tests() {
    using namespace detail_moe_t8_5090;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[SKIP] test_moe_t8_5090_gpu_parity (no CUDA device)\n");
        return;
    }
    int dev = 0, major = 0, minor = 0;
    EXTENSA_ASSERT(cudaGetDevice(&dev) == cudaSuccess);
    EXTENSA_ASSERT(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess);
    EXTENSA_ASSERT(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess);
    if (major * 10 + minor < 75) {
        std::printf("[SKIP] test_moe_t8_5090_gpu_parity (requires sm_75+, got sm_%d%d)\n", major, minor);
        return;
    }

    constexpr uint32_t H = 2048u;
    constexpr uint32_t I = 512u;
    constexpr uint32_t HC = 4u;
    constexpr uint32_t kMaxB = 8u;
    constexpr uint32_t kTopK = 8u;
    constexpr uint32_t kPoolE = 64u;
    constexpr float kEps = 1e-6f;

    cudaStream_t stream = nullptr, aux_stream = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) == cudaSuccess);

    const int saved_pipe = ops::get_moe_t8_pipe_override();
    const int saved_l2 = ops::moe_l2_hints_get_override();
    const int saved_b1 = ops::get_b1_moe_vec_override();
    ops::set_moe_stream8_override(1);
    ops::set_b1_moe_vec_override(0);  // ensure B=1 exercises stream8 vs moe_t8_pipe

    std::mt19937 rng(0x5090B308u);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

    float* d_x = nullptr;
    uint16_t* d_x_f16 = nullptr;
    float* d_inter = nullptr;
    float* d_out_ref = nullptr;
    float* d_out_bw = nullptr;
    float* d_R_init = nullptr;
    float* d_R_ref = nullptr;
    float* d_R_bw = nullptr;
    float* d_xn_ref = nullptr;
    float* d_xn_bw = nullptr;
    float* d_shared = nullptr;
    float* d_shared_src = nullptr;
    float* d_sg = nullptr;
    float* d_inj = nullptr;
    float* d_gamma = nullptr;
    float* d_tile_ss = nullptr;
    uint32_t* d_retire_ctr = nullptr;
    const uint8_t** d_uslots = nullptr;
    uint32_t* d_uoff = nullptr;
    uint32_t* d_ucnt = nullptr;
    uint32_t* d_ptok = nullptr;
    float* d_pw = nullptr;
    uint32_t* d_nu = nullptr;

    EXTENSA_ASSERT(cudaMalloc(&d_x, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_x_f16, kMaxB * H * sizeof(uint16_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inter, kMaxB * kTopK * I * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_ref, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out_bw, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_R_init, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_R_ref, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_R_bw, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_xn_ref, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_xn_bw, kMaxB * HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_shared, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_shared_src, kMaxB * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_sg, kMaxB * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inj, kMaxB * HC * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_gamma, HC * H * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_tile_ss, kMaxB * HC * 128u * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_retire_ctr, sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemsetAsync(d_retire_ctr, 0, sizeof(uint32_t), stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_uslots, kMaxB * kTopK * sizeof(const uint8_t*)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_uoff, kMaxB * kTopK * sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ucnt, kMaxB * kTopK * sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ptok, kMaxB * kTopK * sizeof(uint32_t)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_pw, kMaxB * kTopK * sizeof(float)) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_nu, sizeof(uint32_t)) == cudaSuccess);

    std::vector<float> h_x(kMaxB * H), h_R(kMaxB * HC * H), h_sh(kMaxB * H), h_sg(kMaxB), h_inj(kMaxB * HC), h_gam(HC * H);
    std::vector<uint16_t> h_x_f16(kMaxB * H);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = dist(rng);
        h_x_f16[i] = ops::detail::f32_to_f16_scalar_rn(h_x[i]);
    }
    for (float& v : h_R) v = dist(rng);
    for (float& v : h_sh) v = dist(rng);
    for (float& v : h_sg) v = dist(rng);
    for (float& v : h_inj) v = dist(rng);
    for (float& v : h_gam) v = 0.7f + 0.5f * std::fabs(dist(rng));

    // All copies run on `stream` (never stream 0 against cudaStreamNonBlocking!) so every launch is race-free.
    EXTENSA_ASSERT(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_x_f16, h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_R_init, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_shared, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_shared_src, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpyAsync(d_gamma, h_gam.data(), h_gam.size() * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

    std::string err;

    auto verify_unfused_and_fused = [&](int sc6_i,
                                        const MoeT8SlotLayout& lay,
                                        const RoutePlan& plan,
                                        uint32_t batch,
                                        uint32_t max_u,
                                        bool check_zero_false,
                                        bool check_softcap,
                                        bool check_l2_modes,
                                        const char* label) {
        upload_route_async(plan, d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_nu, stream);

        // Unfused parity
        const int z_modes = check_zero_false ? 2 : 1;
        for (int z_i = 0; z_i < z_modes; ++z_i) {
            const bool zero_out = (z_i == 0);
            const float gsc = (check_softcap && z_i == 1) ? 20.0f : 0.0f;
            const float usc = (check_softcap && z_i == 1) ? 25.0f : 0.0f;
            if (!zero_out) {
                EXTENSA_ASSERT(cudaMemcpyAsync(d_out_ref, h_sh.data(), batch * H * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_out_bw, h_sh.data(), batch * H * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
            }
            ops::set_moe_t8_pipe_override(0);
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                d_x, d_inter, d_out_ref, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, zero_out, d_x_f16, /*x_f16_ready=*/true, d_nu, gsc, usc), err.c_str());

            ops::set_moe_t8_pipe_override(1);
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                d_x, d_inter, d_out_bw, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, zero_out, d_x_f16, /*x_f16_ready=*/true, d_nu, gsc, usc), err.c_str());

            std::vector<float> o_ref(batch * H), o_bw(batch * H);
            EXTENSA_ASSERT(cudaMemcpyAsync(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpyAsync(o_bw.data(), d_out_bw, o_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            assert_vec_bits_equal(label, sc6_i, batch, z_i, o_ref, o_bw);
        }

        // Fused epilogue parity
        for (int dn = 0; dn < 2; ++dn) {
            const bool do_norm = (dn == 1);
            const int l2_modes = (check_l2_modes && dn == 1) ? 2 : 1;
            for (int lm = 0; lm < l2_modes; ++lm) {
                ops::set_moe_l2_hints_override((check_l2_modes && dn == 1) ? lm : -1);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_R_ref, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_R_bw, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);

                ops::MoeDownFusedEpilogue epi{};
                epi.shared_out_dev = d_shared;
                epi.shared_gate_dev = d_sg;
                epi.inject_dev = d_inj;
                epi.next_gamma_dev = do_norm ? d_gamma : nullptr;
                epi.tile_ss_scratch_dev = d_tile_ss;
                epi.retire_ctr_dev = d_retire_ctr;
                epi.hc = HC;
                epi.eps = kEps;

                ops::set_moe_t8_pipe_override(0);
                epi.R_dev = d_R_ref;
                epi.xn_out_dev = do_norm ? d_xn_ref : nullptr;
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                    d_x, d_inter, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                ops::set_moe_t8_pipe_override(1);
                epi.R_dev = d_R_bw;
                epi.xn_out_dev = do_norm ? d_xn_bw : nullptr;
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                    d_x, d_inter, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                std::vector<float> r_ref(batch * HC * H), r_bw(batch * HC * H);
                EXTENSA_ASSERT(cudaMemcpyAsync(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(r_bw.data(), d_R_bw, r_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                std::vector<float> x_ref, x_bw;
                if (do_norm) {
                    x_ref.resize(batch * HC * H);
                    x_bw.resize(batch * HC * H);
                    EXTENSA_ASSERT(cudaMemcpyAsync(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                    EXTENSA_ASSERT(cudaMemcpyAsync(x_bw.data(), d_xn_bw, x_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                }
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                assert_vec_bits_equal("fused_R", sc6_i, batch, dn * 10 + lm, r_ref, r_bw);
                if (do_norm) {
                    assert_vec_bits_equal("fused_xn", sc6_i, batch, dn * 10 + lm, x_ref, x_bw);
                }
            }
            ops::set_moe_l2_hints_override(-1);
        }
    };

    for (int sc6_i = 0; sc6_i < 2; ++sc6_i) {
        const bool sc6 = (sc6_i == 1);
        const MoeT8SlotLayout lay = make_slot_layout(sc6);
        std::vector<uint8_t> h_slots(static_cast<size_t>(kPoolE) * lay.slot_bytes);
        for (uint32_t e = 0; e < kPoolE; ++e) {
            fill_synth_slot(h_slots.data() + static_cast<size_t>(e) * lay.slot_bytes, lay, 1000u + sc6_i * 100u + e);
        }
        uint8_t* d_slots = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_slots, h_slots.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpyAsync(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        // A) Full batch sweep B = 1..8 (covers adaptive spec ladder {3,5,8} + all intermediate sizes).
        //    On B==8, force expert 0 shared by all 8 tokens (cnt==8 -> exercises MMA columns 5..7).
        for (uint32_t batch = 1u; batch <= 8u; ++batch) {
            const RoutePlan plan = make_random_route(batch, kTopK, kPoolE, d_slots, lay.slot_bytes,
                                                     rng, dist, /*force_shared_all_tokens=*/(batch == 8u));
            if (batch == 8u) {
                EXTENSA_ASSERT(plan.ucnt[0] == 8u);
            }
            verify_unfused_and_fused(sc6_i, lay, plan, batch, batch * kTopK,
                                     /*check_zero_false=*/true,
                                     /*check_softcap=*/(batch == 4u),
                                     /*check_l2_modes=*/(batch == 8u),
                                     "batch_sweep_unfused");
        }

        // B) Explicit U edge cases: U=1, U=3 (idle DownPar=4 lanes) and U=64 (full SMEM cache limit).
        {
            // U = 1 (batch=1, 1 expert)
            std::vector<std::vector<std::pair<uint32_t, float>>> pe1(kPoolE);
            pe1[7].push_back({0u, 1.0f});
            const RoutePlan p1 = build_route_plan(pe1, d_slots, lay.slot_bytes);
            EXTENSA_ASSERT(p1.U() == 1u);
            verify_unfused_and_fused(sc6_i, lay, p1, /*batch=*/1u, /*max_u=*/8u, false, false, false, "edge_U1");

            // U = 3 (batch=3, 3 experts -> 1 idle DownPar lane)
            std::vector<std::vector<std::pair<uint32_t, float>>> pe3(kPoolE);
            pe3[2].push_back({0u, 0.6f});
            pe3[2].push_back({1u, 0.4f});
            pe3[19].push_back({1u, 0.6f});
            pe3[19].push_back({2u, 0.5f});
            pe3[63].push_back({0u, 0.4f});
            pe3[63].push_back({2u, 0.5f});
            const RoutePlan p3 = build_route_plan(pe3, d_slots, lay.slot_bytes);
            EXTENSA_ASSERT(p3.U() == 3u);
            verify_unfused_and_fused(sc6_i, lay, p3, /*batch=*/3u, /*max_u=*/24u, false, false, false, "edge_U3");

            // U = 64 (batch=8, 64 distinct experts -> exact kMaxCachedU=64 SMEM cache limit!)
            std::vector<std::vector<std::pair<uint32_t, float>>> pe64(kPoolE);
            for (uint32_t tok = 0; tok < 8u; ++tok) {
                for (uint32_t k = 0; k < 8u; ++k) {
                    pe64[tok * 8u + k].push_back({tok, 0.125f});
                }
            }
            const RoutePlan p64 = build_route_plan(pe64, d_slots, lay.slot_bytes);
            EXTENSA_ASSERT(p64.U() == 64u);
            verify_unfused_and_fused(sc6_i, lay, p64, /*batch=*/8u, /*max_u=*/64u, false, false, false, "edge_U64");
        }

        // C) U == 0 edge cases: unfused device U=0 (must zero out when zero_out=true and preserve when false)
        //    AND fused device U=0 / host max_u=0.
        {
            const uint32_t batch = 4u;
            const uint32_t zero_u = 0u;
            EXTENSA_ASSERT(cudaMemcpyAsync(d_nu, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess);

            for (int z_i = 0; z_i < 2; ++z_i) {
                const bool zero_out = (z_i == 0);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_out_ref, h_sh.data(), batch * H * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_out_bw, h_sh.data(), batch * H * sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess);

                ops::set_moe_t8_pipe_override(0);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_uslots, d_uoff, d_ucnt, /*num_unique=*/32u, d_ptok, d_pw,
                    d_x, d_inter, d_out_ref, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    stream, err, zero_out, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                ops::set_moe_t8_pipe_override(1);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                    d_uslots, d_uoff, d_ucnt, /*num_unique=*/32u, d_ptok, d_pw,
                    d_x, d_inter, d_out_bw, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    stream, err, zero_out, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                std::vector<float> o_ref(batch * H), o_bw(batch * H);
                EXTENSA_ASSERT(cudaMemcpyAsync(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(o_bw.data(), d_out_bw, o_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                assert_vec_bits_equal("unfused_U0", sc6_i, batch, z_i, o_ref, o_bw);
                for (size_t i = 0; i < o_bw.size(); ++i) {
                    const float expected = zero_out ? 0.0f : h_sh[i];
                    EXTENSA_ASSERT(f32_bits_equal(o_bw[i], expected));
                }
            }

            for (int host_zero = 0; host_zero < 2; ++host_zero) {
                EXTENSA_ASSERT(cudaMemcpyAsync(d_R_ref, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_R_bw, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
                const uint32_t max_u = host_zero ? 0u : 32u;

                ops::MoeDownFusedEpilogue epi{};
                epi.shared_out_dev = d_shared;
                epi.shared_gate_dev = d_sg;
                epi.inject_dev = d_inj;
                epi.next_gamma_dev = d_gamma;
                epi.tile_ss_scratch_dev = d_tile_ss;
                epi.retire_ctr_dev = d_retire_ctr;
                epi.hc = HC;
                epi.eps = kEps;

                ops::set_moe_t8_pipe_override(0);
                epi.R_dev = d_R_ref;
                epi.xn_out_dev = d_xn_ref;
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                    d_x, d_inter, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                ops::set_moe_t8_pipe_override(1);
                epi.R_dev = d_R_bw;
                epi.xn_out_dev = d_xn_bw;
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                    d_x, d_inter, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                std::vector<float> r_ref(batch * HC * H), r_bw(batch * HC * H);
                std::vector<float> x_ref(batch * HC * H), x_bw(batch * HC * H);
                EXTENSA_ASSERT(cudaMemcpyAsync(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(r_bw.data(), d_R_bw, r_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(x_bw.data(), d_xn_bw, x_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                assert_vec_bits_equal("fused_U0_R", sc6_i, batch, host_zero, r_ref, r_bw);
                assert_vec_bits_equal("fused_U0_xn", sc6_i, batch, host_zero, x_ref, x_bw);
            }
        }

        // D) Unfused hybrid slot-rewrite coherence test (Claude F1):
        //    Run unfused bw on slot 0, overwrite slot 0 in-place via cudaMemcpyAsync on `stream` (no host sync),
        //    immediately re-run unfused bw, and verify 0-ULP bit-exact match vs legacy ref on the rewritten slot.
        {
            const uint32_t batch = 4u;
            std::vector<std::vector<std::pair<uint32_t, float>>> pe_rw(kPoolE);
            for (uint32_t tok = 0; tok < batch; ++tok) pe_rw[0].push_back({tok, 1.0f});
            const RoutePlan prw = build_route_plan(pe_rw, d_slots, lay.slot_bytes);
            upload_route_async(prw, d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_nu, stream);

            std::vector<uint8_t> h_slot_new(static_cast<size_t>(lay.slot_bytes));
            fill_synth_slot(h_slot_new.data(), lay, 9999u + static_cast<uint32_t>(sc6_i) * 77u);
            auto* meta_new = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(h_slot_new.data() + lay.meta_off);
            meta_new->down_weight_scale2 = 0.029f;  // distinctly changed meta scalar

            // First call warms SM caches on old slot 0; async overwrite + immediate second call tests coherence.
            ops::set_moe_t8_pipe_override(1);
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                d_x, d_inter, d_out_bw, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

            EXTENSA_ASSERT(cudaMemcpyAsync(d_slots, h_slot_new.data(), h_slot_new.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess);

            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                d_x, d_inter, d_out_bw, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

            ops::set_moe_t8_pipe_override(0);
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped(
                d_uslots, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                d_x, d_inter, d_out_ref, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, /*zero_out=*/true, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

            std::vector<float> o_ref(batch * H), o_bw(batch * H);
            EXTENSA_ASSERT(cudaMemcpyAsync(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpyAsync(o_bw.data(), d_out_bw, o_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            assert_vec_bits_equal("slot_rewrite_unfused", sc6_i, batch, 0, o_ref, o_bw);

            // Restore original slot 0 for subsequent graph tests.
            EXTENSA_ASSERT(cudaMemcpyAsync(d_slots, h_slots.data(), static_cast<size_t>(lay.slot_bytes), cudaMemcpyHostToDevice, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        }

        // E) Forked aux-stream + CUDA Graph capture & 3x replay with CHANGED routing on EVERY replay
        //    (covers both U8 and SC6, verifying nothing is baked into the graph and settled loads observe updates).
        {
            const uint32_t batch = 8u;
            const uint32_t max_u = 64u;
            std::vector<RoutePlan> replay_plans;
            replay_plans.push_back(make_random_route(batch, kTopK, 16u, d_slots, lay.slot_bytes, rng, dist, false));
            replay_plans.push_back(make_random_route(batch, kTopK, 40u, d_slots, lay.slot_bytes, rng, dist, true));
            {
                std::vector<std::vector<std::pair<uint32_t, float>>> pe64(kPoolE);
                for (uint32_t tok = 0; tok < 8u; ++tok) {
                    for (uint32_t k = 0; k < 8u; ++k) {
                        pe64[tok * 8u + k].push_back({tok, 0.125f});
                    }
                }
                replay_plans.push_back(build_route_plan(pe64, d_slots, lay.slot_bytes));
            }
            EXTENSA_ASSERT(replay_plans[0].U() != replay_plans[1].U() || replay_plans[1].U() != replay_plans[2].U());

            ops::MoeDownFusedEpilogue epi_g{};
            epi_g.R_dev = d_R_bw;
            epi_g.shared_out_dev = d_shared;
            epi_g.shared_gate_dev = d_sg;
            epi_g.inject_dev = d_inj;
            epi_g.next_gamma_dev = d_gamma;
            epi_g.xn_out_dev = d_xn_bw;
            epi_g.tile_ss_scratch_dev = d_tile_ss;
            epi_g.retire_ctr_dev = d_retire_ctr;
            epi_g.hc = HC;
            epi_g.eps = kEps;
            epi_g.pre_down_wait_event = ev_join;
            bool waited = false;
            epi_g.pre_down_event_waited = &waited;

            ops::set_moe_t8_pipe_override(1);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess);
            EXTENSA_ASSERT(cudaEventRecord(ev_fork, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamWaitEvent(aux_stream, ev_fork, 0) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpyAsync(d_shared, d_shared_src, batch * H * sizeof(float),
                                           cudaMemcpyDeviceToDevice, aux_stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaEventRecord(ev_join, aux_stream) == cudaSuccess);
            EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                d_x, d_inter, batch, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                epi_g, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());
            EXTENSA_ASSERT(waited);
            EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
            EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

            for (int rep = 0; rep < 3; ++rep) {
                upload_route_async(replay_plans[rep], d_uslots, d_uoff, d_ucnt, d_ptok, d_pw, d_nu, stream);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_R_bw, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);

                // Eager legacy reference for this exact changed routing plan
                EXTENSA_ASSERT(cudaMemcpyAsync(d_R_ref, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice, stream) == cudaSuccess);
                ops::MoeDownFusedEpilogue epi_ref{};
                epi_ref.R_dev = d_R_ref;
                epi_ref.shared_out_dev = d_shared_src;
                epi_ref.shared_gate_dev = d_sg;
                epi_ref.inject_dev = d_inj;
                epi_ref.next_gamma_dev = d_gamma;
                epi_ref.xn_out_dev = d_xn_ref;
                epi_ref.tile_ss_scratch_dev = d_tile_ss;
                epi_ref.retire_ctr_dev = d_retire_ctr;
                epi_ref.hc = HC;
                epi_ref.eps = kEps;
                ops::set_moe_t8_pipe_override(0);
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                    d_x, d_inter, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi_ref, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());

                std::vector<float> r_ref(batch * HC * H), r_bw(batch * HC * H);
                std::vector<float> x_ref(batch * HC * H), x_bw(batch * HC * H);
                EXTENSA_ASSERT(cudaMemcpyAsync(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(r_bw.data(), d_R_bw, r_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(x_bw.data(), d_xn_bw, x_bw.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                assert_vec_bits_equal("graph_changed_route_R", sc6_i, batch, rep, r_ref, r_bw);
                assert_vec_bits_equal("graph_changed_route_xn", sc6_i, batch, rep, x_ref, x_bw);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }

        cudaFree(d_slots);
    }

    ops::set_moe_stream8_override(-1);
    ops::set_moe_t8_pipe_override(saved_pipe);
    ops::set_moe_l2_hints_override(saved_l2);
    ops::set_b1_moe_vec_override(saved_b1);

    cudaFree(d_nu);
    cudaFree(d_pw);
    cudaFree(d_ptok);
    cudaFree(d_ucnt);
    cudaFree(d_uoff);
    cudaFree(d_uslots);
    cudaFree(d_retire_ctr);
    cudaFree(d_tile_ss);
    cudaFree(d_gamma);
    cudaFree(d_inj);
    cudaFree(d_sg);
    cudaFree(d_shared_src);
    cudaFree(d_shared);
    cudaFree(d_xn_bw);
    cudaFree(d_xn_ref);
    cudaFree(d_R_bw);
    cudaFree(d_R_ref);
    cudaFree(d_R_init);
    cudaFree(d_out_bw);
    cudaFree(d_out_ref);
    cudaFree(d_inter);
    cudaFree(d_x_f16);
    cudaFree(d_x);
    cudaEventDestroy(ev_join);
    cudaEventDestroy(ev_fork);
    cudaStreamDestroy(aux_stream);
    cudaStreamDestroy(stream);

    std::printf("[PASS] test_moe_t8_5090_gpu_parity (0-ULP bit-exact B=1..8, cnt==8, U=0/1/3/64, U8+SC6, softcap, slot-rewrite, graph changed-route 3x)\n");
}

}  // namespace extensa::tests
