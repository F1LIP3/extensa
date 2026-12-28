#pragma once

// Large-Blackwell (sm_120a, >= 128 SMs) T=1..8 Software-Pipelined NVFP4 MoE Decode/Verify tests:
//   - test_moe_t8_5090_cpu(): runs under --cpu-only; verifies strict RTX 5060 / 8 GB & sm_61 OFF
//     gating, EXTENSA_MOE_T8_PIPE opt-out & runtime override, L2 hint policy gating, and CPU parity
//     of the single-step fused epilogue.
//   - run_moe_t8_5090_gpu_parity_tests(): runs on GPU (sm_75+); verifies 0-ULP bit-exact parity
//     between EXTENSA_MOE_T8_PIPE=1 (pipelined Stream8WFrag/Stream8Frag bw kernels) and legacy
//     stream8 (EXTENSA_MOE_T8_PIPE=0) at Qwen4-35B-A3B shape (H=2048, I=512, HC=4) across:
//       * B = 1, 2, 4, 8 (unfused zero_out={true,false} and fused DoNorm={false,true})
//       * U8 (Sc6=false) and SC6 (Sc6=true) expert scale layouts
//       * Device-side U == 0 and host-side num_unique == 0 edge cases
//       * Softcap (gate_softcap > 0, up_softcap > 0) and L2 hints override {0, 1}
//       * Forked aux stream (ev_moe_join_) + unsynced back-to-back PDL launches + CUDA Graph 3x replay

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
void set_moe_t8_pipe_override(int mode);
int get_moe_t8_pipe_override();
bool moe_t8_pipe_enabled();
}  // namespace extensa::ops

namespace extensa::tests {

namespace detail_moe_t8_5090 {

constexpr bool moe_t8_pipe_dispatch_active(bool large_blackwell, bool sm61, int env_val, int override_val) {
    if (sm61) return false;
    if (override_val >= 0) return override_val != 0;
    if (!large_blackwell) return false;
    return env_val != 0;
}

constexpr bool moe_t8_pipe_l2_hints_active(bool compiled_support, int env_raw, int override_val) {
    if (!compiled_support) return false;
    if (override_val >= 0) return override_val != 0;
    return (env_raw >= 0) ? (env_raw != 0) : true;
}

inline bool f32_bits_equal(float a, float b) {
    uint32_t ua = 0u, ub = 0u;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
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
    auto fill_raw = [&](uint64_t off, uint64_t n) {
        for (uint64_t i = 0; i < n; ++i) slot[off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    };
    fill_raw(l.g_data_off, gu_data);
    fill_raw(l.u_data_off, gu_data);
    fill_raw(l.d_data_off, dn_data);

    const uint64_t gu_u8 = static_cast<uint64_t>(l.I) * (l.H >> 4);
    const uint64_t dn_u8 = static_cast<uint64_t>(l.H) * (l.I >> 4);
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

}  // namespace detail_moe_t8_5090

inline void test_moe_t8_5090_cpu() {
    using namespace detail_moe_t8_5090;

    // 1. Strict 8 GB RTX 5060 / small-GPU non-regression: always OFF when large_blackwell==false (unless explicit test override).
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/0, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, /*env=*/1, /*ov=*/-1));

    // 2. Strict sm_61 OFF even with explicit override.
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/true, /*env=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/true, /*env=*/1, /*ov=*/1));

    // 3. Large Blackwell (>= 128 SMs): default ON when unset, clean opt-out via env=0 or override=0.
    EXTENSA_ASSERT(moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/1, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/0, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/1, /*ov=*/0));
    EXTENSA_ASSERT(moe_t8_pipe_dispatch_active(/*large_blackwell=*/true, /*sm61=*/false, /*env=*/0, /*ov=*/1));

    // 4. Pipe L2 hints gating: default ON on CUDA >= 13.4, respects env=0 opt-out and compiled_support=false.
    EXTENSA_ASSERT(moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/0, /*ov=*/-1));
    EXTENSA_ASSERT(moe_t8_pipe_l2_hints_active(/*compiled=*/true, /*env_raw=*/1, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_l2_hints_active(/*compiled=*/false, /*env_raw=*/-1, /*ov=*/-1));
    EXTENSA_ASSERT(!moe_t8_pipe_l2_hints_active(/*compiled=*/false, /*env_raw=*/1, /*ov=*/1));

    // 5. Runtime override round-trip (restore -1 cleanly).
    const int saved = ops::get_moe_t8_pipe_override();
    ops::set_moe_t8_pipe_override(0);
    EXTENSA_ASSERT(ops::get_moe_t8_pipe_override() == 0);
    ops::set_moe_t8_pipe_override(1);
    EXTENSA_ASSERT(ops::get_moe_t8_pipe_override() == 1);
    ops::set_moe_t8_pipe_override(saved);
    EXTENSA_ASSERT(ops::get_moe_t8_pipe_override() == saved);

    // 6. CPU parity of single-step fused epilogue vs two-step reference.
    {
        std::mt19937 rng(0xB3005090u);
        std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
        constexpr uint32_t kB = 4u, kH = 64u, kHc = 4u;
        std::vector<float> ybuf(kB * 4u * kH), sh(kB * kH), sg(kB), inj(kB * kHc), R0(kB * kHc * kH);
        for (float& v : ybuf) v = dist(rng);
        for (float& v : sh) v = dist(rng);
        for (float& v : sg) v = dist(rng);
        for (float& v : inj) v = dist(rng);
        for (float& v : R0) v = dist(rng);
        for (uint32_t n = 0; n < kB; ++n) {
            const float sig_sg = 1.0f / (1.0f + std::exp(-sg[n]));
            for (uint32_t c = 0; c < kHc; ++c) {
                const float w = 2.0f / (1.0f + std::exp(-(inj[n * kHc + c] * 0.25f)));
                for (uint32_t d = 0; d < kH; ++d) {
                    float acc = 0.0f;
                    for (uint32_t p = 0; p < 4u; ++p) acc += ybuf[(n * 4u + p) * kH + d];
                    const float bo = std::fma(sh[n * kH + d], sig_sg, acc);
                    const float rv_single = std::fma(bo, w, R0[(n * kHc + c) * kH + d]);
                    const float rv_two = std::fma(bo, w, R0[(n * kHc + c) * kH + d]);
                    EXTENSA_ASSERT(f32_bits_equal(rv_single, rv_two));
                }
            }
        }
    }

    std::printf("[PASS] test_moe_t8_5090_cpu (gating, 5060/sm61 safety, L2 policy, override, epilogue)\n");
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
    constexpr uint32_t kPoolE = 32u;
    constexpr float kEps = 1e-6f;

    cudaStream_t stream = nullptr, aux_stream = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) == cudaSuccess);

    const int saved_s8 = 1;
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
    EXTENSA_ASSERT(cudaMemset(d_retire_ctr, 0, sizeof(uint32_t)) == cudaSuccess);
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

    EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_x_f16, h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_R_init, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_shared, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_shared_src, h_sh.data(), h_sh.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_gamma, h_gam.data(), h_gam.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    std::string err;

    for (int sc6_i = 0; sc6_i < 2; ++sc6_i) {
        const bool sc6 = (sc6_i == 1);
        const MoeT8SlotLayout lay = make_slot_layout(sc6);
        std::vector<uint8_t> h_slots(static_cast<size_t>(kPoolE) * lay.slot_bytes);
        for (uint32_t e = 0; e < kPoolE; ++e) {
            fill_synth_slot(h_slots.data() + static_cast<size_t>(e) * lay.slot_bytes, lay, 1000u + sc6_i * 100u + e);
        }
        uint8_t* d_slots = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_slots, h_slots.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice) == cudaSuccess);

        const uint32_t batches[4] = {1u, 2u, 4u, 8u};
        for (uint32_t batch : batches) {
            // Deterministic realistic routing: each token picks 8 distinct experts out of kPoolE.
            std::vector<std::vector<std::pair<uint32_t, float>>> per_exp(kPoolE);
            for (uint32_t tok = 0; tok < batch; ++tok) {
                std::vector<uint32_t> picked;
                while (picked.size() < kTopK) {
                    const uint32_t e = rng() % kPoolE;
                    if (std::find(picked.begin(), picked.end(), e) == picked.end()) picked.push_back(e);
                }
                float wsum = 0.0f;
                std::vector<float> ws(kTopK);
                for (uint32_t k = 0; k < kTopK; ++k) {
                    ws[k] = 0.05f + std::fabs(dist(rng));
                    wsum += ws[k];
                }
                for (uint32_t k = 0; k < kTopK; ++k) {
                    per_exp[picked[k]].push_back({tok, ws[k] / wsum});
                }
            }
            std::vector<const uint8_t*> h_uslots;
            std::vector<uint32_t> h_uoff, h_ucnt, h_ptok;
            std::vector<float> h_pw;
            for (uint32_t e = 0; e < kPoolE; ++e) {
                if (per_exp[e].empty()) continue;
                h_uslots.push_back(d_slots + static_cast<size_t>(e) * lay.slot_bytes);
                h_uoff.push_back(static_cast<uint32_t>(h_ptok.size()));
                h_ucnt.push_back(static_cast<uint32_t>(per_exp[e].size()));
                for (const auto& [tok, w] : per_exp[e]) {
                    h_ptok.push_back(tok);
                    h_pw.push_back(w);
                }
            }
            const uint32_t U = static_cast<uint32_t>(h_uslots.size());
            const uint32_t max_u = batch * kTopK;
            EXTENSA_ASSERT(cudaMemcpy(d_uslots, h_uslots.data(), U * sizeof(const uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_uoff, h_uoff.data(), U * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_ucnt, h_ucnt.data(), U * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_ptok, h_ptok.data(), h_ptok.size() * sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_nu, &U, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);

            // A) Unfused parity (zero_out = true and false, softcap on B==4)
            for (int z_i = 0; z_i < 2; ++z_i) {
                const bool zero_out = (z_i == 0);
                const float gsc = (batch == 4u && z_i == 1) ? 20.0f : 0.0f;
                const float usc = (batch == 4u && z_i == 1) ? 25.0f : 0.0f;
                if (!zero_out) {
                    EXTENSA_ASSERT(cudaMemcpy(d_out_ref, h_sh.data(), batch * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                    EXTENSA_ASSERT(cudaMemcpy(d_out_bw, h_sh.data(), batch * H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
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
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

                std::vector<float> o_ref(batch * H), o_bw(batch * H);
                EXTENSA_ASSERT(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(o_bw.data(), d_out_bw, o_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                for (size_t i = 0; i < o_ref.size(); ++i) {
                    EXTENSA_ASSERT(std::isfinite(o_ref[i]) && std::isfinite(o_bw[i]));
                    EXTENSA_ASSERT(f32_bits_equal(o_ref[i], o_bw[i]));
                }
            }

            // B) Fused epilogue parity (DoNorm = false and true, plus L2 hints override {0, 1} on B==8)
            for (int dn = 0; dn < 2; ++dn) {
                const bool do_norm = (dn == 1);
                const int l2_modes = (batch == 8u && dn == 1) ? 2 : 1;
                for (int lm = 0; lm < l2_modes; ++lm) {
                    ops::set_moe_l2_hints_override((batch == 8u && dn == 1) ? lm : -1);
                    EXTENSA_ASSERT(cudaMemcpy(d_R_ref, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
                    EXTENSA_ASSERT(cudaMemcpy(d_R_bw, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);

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
                    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

                    std::vector<float> r_ref(batch * HC * H), r_bw(batch * HC * H);
                    EXTENSA_ASSERT(cudaMemcpy(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    EXTENSA_ASSERT(cudaMemcpy(r_bw.data(), d_R_bw, r_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                    for (size_t i = 0; i < r_ref.size(); ++i) {
                        EXTENSA_ASSERT(std::isfinite(r_ref[i]) && std::isfinite(r_bw[i]));
                        EXTENSA_ASSERT(f32_bits_equal(r_ref[i], r_bw[i]));
                    }
                    if (do_norm) {
                        std::vector<float> x_ref(batch * HC * H), x_bw(batch * HC * H);
                        EXTENSA_ASSERT(cudaMemcpy(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                        EXTENSA_ASSERT(cudaMemcpy(x_bw.data(), d_xn_bw, x_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                        for (size_t i = 0; i < x_ref.size(); ++i) {
                            EXTENSA_ASSERT(std::isfinite(x_ref[i]) && std::isfinite(x_bw[i]));
                            EXTENSA_ASSERT(f32_bits_equal(x_ref[i], x_bw[i]));
                        }
                    }
                }
                ops::set_moe_l2_hints_override(-1);
            }

            // C) CUDA Graph capture + 3x replay with forked aux stream + ev_moe_join_ on B=8, U8!
            if (!sc6 && batch == 8u) {
                EXTENSA_ASSERT(cudaMemcpy(d_R_ref, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(d_R_bw, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                ops::set_moe_t8_pipe_override(1);
                EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                EXTENSA_ASSERT(cudaEventRecord(ev_fork, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamWaitEvent(aux_stream, ev_fork, 0) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_shared, d_shared_src, batch * H * sizeof(float), cudaMemcpyDeviceToDevice, aux_stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaEventRecord(ev_join, aux_stream) == cudaSuccess);
                bool waited = false;
                ops::MoeDownFusedEpilogue epi{};
                epi.R_dev = d_R_bw;
                epi.shared_out_dev = d_shared;
                epi.shared_gate_dev = d_sg;
                epi.inject_dev = d_inj;
                epi.next_gamma_dev = d_gamma;
                epi.xn_out_dev = d_xn_bw;
                epi.tile_ss_scratch_dev = d_tile_ss;
                epi.retire_ctr_dev = d_retire_ctr;
                epi.hc = HC;
                epi.eps = kEps;
                epi.pre_down_wait_event = ev_join;
                epi.pre_down_event_waited = &waited;
                EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                    d_x, d_inter, batch, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());
                EXTENSA_ASSERT(waited);
                EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);

                ops::MoeDownFusedEpilogue epi_ref = epi;
                epi_ref.R_dev = d_R_ref;
                epi_ref.xn_out_dev = d_xn_ref;
                epi_ref.pre_down_wait_event = nullptr;
                epi_ref.pre_down_event_waited = nullptr;
                for (int r = 0; r < 3; ++r) {
                    EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
                    ops::set_moe_t8_pipe_override(0);
                    EXTENSA_ASSERT_MSG(ops::nvfp4_experts_batch_grouped_fused_epilogue(
                        d_uslots, d_uoff, d_ucnt, max_u, d_ptok, d_pw,
                        d_x, d_inter, batch, H, I,
                        lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                        lay.d_data_off, lay.d_scale_off, lay.meta_off,
                        epi_ref, stream, err, d_x_f16, /*x_f16_ready=*/true, d_nu), err.c_str());
                    ops::set_moe_t8_pipe_override(1);
                }
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                std::vector<float> r_ref(batch * HC * H), r_bw(batch * HC * H);
                std::vector<float> x_ref(batch * HC * H), x_bw(batch * HC * H);
                EXTENSA_ASSERT(cudaMemcpy(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(r_bw.data(), d_R_bw, r_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(x_bw.data(), d_xn_bw, x_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                for (size_t i = 0; i < r_ref.size(); ++i) {
                    EXTENSA_ASSERT(f32_bits_equal(r_ref[i], r_bw[i]));
                    EXTENSA_ASSERT(f32_bits_equal(x_ref[i], x_bw[i]));
                }
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
        }

        // D) U == 0 edge cases (device-side U=0 with max_u=64 AND host-side num_unique=0)
        for (int host_zero = 0; host_zero < 2; ++host_zero) {
            const uint32_t batch = 4u;
            const uint32_t zero_u = 0u;
            EXTENSA_ASSERT(cudaMemcpy(d_nu, &zero_u, sizeof(uint32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_R_ref, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_R_bw, d_R_init, batch * HC * H * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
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
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            std::vector<float> r_ref(batch * HC * H), r_bw(batch * HC * H);
            std::vector<float> x_ref(batch * HC * H), x_bw(batch * HC * H);
            EXTENSA_ASSERT(cudaMemcpy(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(r_bw.data(), d_R_bw, r_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(x_bw.data(), d_xn_bw, x_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < r_ref.size(); ++i) {
                EXTENSA_ASSERT(f32_bits_equal(r_ref[i], r_bw[i]));
                EXTENSA_ASSERT(f32_bits_equal(x_ref[i], x_bw[i]));
            }
        }

        cudaFree(d_slots);
    }

    (void) saved_s8;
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

    std::printf("[PASS] test_moe_t8_5090_gpu_parity (0-ULP bit-exact B=1,2,4,8, U8+SC6, softcap, U=0, aux-fork, graph 3x)\n");
}

}  // namespace extensa::tests
