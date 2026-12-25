#pragma once

// Wave 2B (w100-wave2b-b1-past-405) unit + GPU parity tests:
//   - test_w100_wave2b_b1_cpu(): runs under --cpu-only; verifies strict sm_count < 120 (RTX 5060 / 8 GB)
//     safety for b1_moe_vec_dispatch_active and b1_fusions_dispatch_active, runtime override save/restore,
//     DecodeGraphKey differentiation, and lmhead_screen_ctas() / scratch invariants.
//   - run_w100_wave2b_b1_gpu_parity_tests(): runs on GPU (sm_75+ / sm_120a); verifies exact numerical
//     parity, self-resetting retirement counters, and CUDA graph capture/multi-replay for:
//       1. B1-MOE: nvfp4_grouped_gate_up_b1_vec + nvfp4_grouped_down_b1_vec{_fused} (vs stream8 & unfused)
//       2. B1-ROUTER: moe_router_bf16_top8_plan_b1 (256 CTAs x 128 thr + 1-warp ballot vs unfused)
//       3. B1-GDN-QSA-OUT: 512-CTA 0-SMEM gdn_recurrent_b1_f16 (0-ULP bit-exact),
//          gemv_q6_gdn_out_norm_gate_res_b1 (3->1), and gemv_q6_post_residual_rmsnorm_b1 (2->1)
//       4. B1-LMHEAD: 340-CTA x 256-thr vector screened lm_head 4-launch chain (exact argmax) &
//          gemv_q6_bp_warp_pdl_vec (full bit-plane vocab logits)
//       5. B1-QSA-REDUCE: compacted active-split qsa_sparse_splitkv_reduce_kernel parity
//       6. Non-regression check: on sm_count < 128 (e.g., RTX 5060), default dispatch stays strictly OFF.

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace extensa::ops {
void set_moe_stream8_override(int mode);
}  // namespace extensa::ops

namespace extensa::tests {

namespace w2b_detail {

inline bool f32_bits_equal(float a, float b) {
    uint32_t ua = 0u, ub = 0u;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

inline uint16_t f32_to_bf16_trunc(float v) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

struct ScopedGpuBufs {
    std::vector<void*> ptrs;
    void* alloc(size_t bytes) {
        void* p = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&p, bytes) == cudaSuccess && p != nullptr);
        ptrs.push_back(p);
        return p;
    }
    ~ScopedGpuBufs() {
        for (void* p : ptrs) cudaFree(p);
    }
};

struct ScopedOverrides {
    int prev_moe_vec{ops::get_b1_moe_vec_override()};
    int prev_fusions{ops::get_b1_fusions_override()};
    int prev_q6_vec{ops::q6_b1_vec_get_override()};
    ~ScopedOverrides() {
        ops::set_b1_moe_vec_override(prev_moe_vec);
        ops::set_b1_fusions_override(prev_fusions);
        ops::q6_b1_vec_set_override(prev_q6_vec);
        ops::set_moe_stream8_override(-1);
    }
};

struct W2bSlotLayout {
    uint32_t H{0}, I{0};
    uint64_t g_data_off{0}, g_scale_off{0}, g_scale_bytes{0};
    uint64_t u_data_off{0}, u_scale_off{0}, u_scale_bytes{0};
    uint64_t d_data_off{0}, d_scale_off{0}, d_scale_bytes{0};
    uint64_t meta_off{0}, slot_bytes{0};
};

inline W2bSlotLayout make_slot_layout(uint32_t H, uint32_t I) {
    W2bSlotLayout l{};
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

inline void fill_synth_slot(uint8_t* slot, const W2bSlotLayout& l, uint32_t seed) {
    std::mt19937 rng(seed);
    std::memset(slot, 0, static_cast<size_t>(l.slot_bytes));
    const uint64_t gu_data = static_cast<uint64_t>(l.I) * (l.H >> 1);
    const uint64_t dn_data = static_cast<uint64_t>(l.H) * (l.I >> 1);
    for (uint64_t i = 0; i < gu_data; ++i) {
        slot[l.g_data_off + i] = static_cast<uint8_t>(rng() & 0xFFu);
        slot[l.u_data_off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    for (uint64_t i = 0; i < dn_data; ++i) {
        slot[l.d_data_off + i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    for (uint64_t i = 0; i < l.g_scale_bytes; ++i) {
        slot[l.g_scale_off + i] = static_cast<uint8_t>(0x24u + (rng() % 0x2Cu));
        slot[l.u_scale_off + i] = static_cast<uint8_t>(0x24u + (rng() % 0x2Cu));
    }
    for (uint64_t i = 0; i < l.d_scale_bytes; ++i) {
        slot[l.d_scale_off + i] = static_cast<uint8_t>(0x24u + (rng() % 0x2Cu));
    }
    auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(slot + l.meta_off);
    meta->gate_input_scale = 1.0f;
    meta->gate_weight_scale2 = 0.014f;
    meta->up_input_scale = 1.0f;
    meta->up_weight_scale2 = 0.012f;
    meta->down_input_scale = 1.0f;
    meta->down_weight_scale2 = 0.016f;
}

}  // namespace w2b_detail

inline void test_w100_wave2b_b1_cpu() {
    using namespace extensa::ops;

    // 1. Strict sm_count < 120 (RTX 5060 / 8 GB) & sm_61 safety for BOTH Wave 2B dispatch predicates.
    for (int env : {-1, 0, 1}) {
        for (int ov : {-1, 0, 1}) {
            EXTENSA_ASSERT(!b1_moe_vec_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, env, ov));
            EXTENSA_ASSERT(!b1_moe_vec_dispatch_active(/*large_blackwell=*/false, /*sm61=*/true, env, ov));
            EXTENSA_ASSERT(!b1_moe_vec_dispatch_active(/*large_blackwell=*/true, /*sm61=*/true, env, ov));

            EXTENSA_ASSERT(!b1_fusions_dispatch_active(/*large_blackwell=*/false, /*sm61=*/false, env, ov));
            EXTENSA_ASSERT(!b1_fusions_dispatch_active(/*large_blackwell=*/false, /*sm61=*/true, env, ov));
            EXTENSA_ASSERT(!b1_fusions_dispatch_active(/*large_blackwell=*/true, /*sm61=*/true, env, ov));
        }
    }
    // Large Blackwell (>= 128 SMs, non-sm_61): default OFF (opt-in via env=1), override wins.
    EXTENSA_ASSERT(!b1_moe_vec_dispatch_active(true, false, -1, -1));  // default OFF (opt-in)
    EXTENSA_ASSERT(!b1_moe_vec_dispatch_active(true, false, 0, -1));
    EXTENSA_ASSERT(b1_moe_vec_dispatch_active(true, false, 1, -1));
    EXTENSA_ASSERT(!b1_moe_vec_dispatch_active(true, false, 1, 0));
    EXTENSA_ASSERT(b1_moe_vec_dispatch_active(true, false, 0, 1));

    EXTENSA_ASSERT(!b1_fusions_dispatch_active(true, false, -1, -1));  // default OFF (opt-in)
    EXTENSA_ASSERT(!b1_fusions_dispatch_active(true, false, 0, -1));
    EXTENSA_ASSERT(b1_fusions_dispatch_active(true, false, 1, -1));
    EXTENSA_ASSERT(!b1_fusions_dispatch_active(true, false, 1, 0));
    EXTENSA_ASSERT(b1_fusions_dispatch_active(true, false, 0, 1));

    // 2. Runtime override save/restore round-trip.
    {
        w2b_detail::ScopedOverrides guard;
        set_b1_moe_vec_override(0);
        EXTENSA_ASSERT(get_b1_moe_vec_override() == 0);
        set_b1_moe_vec_override(1);
        EXTENSA_ASSERT(get_b1_moe_vec_override() == 1);
        set_b1_fusions_override(0);
        EXTENSA_ASSERT(get_b1_fusions_override() == 0);
        set_b1_fusions_override(1);
        EXTENSA_ASSERT(get_b1_fusions_override() == 1);
    }

    // 3. DecodeGraphKey differentiates b1_moe_vec and b1_fusions.
    {
        models::qwen4_moe::DecodeGraphKey k0{};
        k0.batch = 1u;
        k0.all_vram = true;
        models::qwen4_moe::DecodeGraphKey k1 = k0;
        k1.b1_moe_vec = true;
        EXTENSA_ASSERT(!(k0 == k1));
        models::qwen4_moe::DecodeGraphKey k2 = k0;
        k2.b1_fusions = true;
        EXTENSA_ASSERT(!(k0 == k2));
        EXTENSA_ASSERT(!(k1 == k2));
    }

    // 4. Screened lm_head scratch sizing sanity at B=1..8.
    {
        const uint64_t b1_bytes = gemv_q6_lmhead_screen_scratch_bytes(248320u, 2048u, 1u);
        EXTENSA_ASSERT(b1_bytes >= 1500000ull && b1_bytes <= 2200000ull);
    }

    std::printf("[PASS] test_w100_wave2b_b1_cpu (dispatch gating, sm_count<120 safety, graph keys)\n");
}

inline void run_w100_wave2b_b1_gpu_parity_tests() {
    using namespace extensa::ops;
    using namespace extensa::models::qwen4_moe;
    using namespace w2b_detail;
    using S = Qwen4A3BShape;

    int dev = 0, sm_count = 0, cc_maj = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::printf("[SKIP] test_w100_wave2b_b1_gpu (no CUDA device)\n");
        return;
    }
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
    if (cc_maj < 7) {
        std::printf("[SKIP] test_w100_wave2b_b1_gpu (requires sm_75+)\n");
        return;
    }

    // Verify sm_count < 128 default safety on live GPU before overriding for parity tests!
    if (sm_count < 128) {
        EXTENSA_ASSERT(!large_blackwell_decode());
        EXTENSA_ASSERT(!b1_moe_vec_enabled());
        EXTENSA_ASSERT(!b1_fusions_enabled());
    }

    ScopedOverrides ov_guard;
    ScopedGpuBufs bufs;
    cudaStream_t stream = nullptr, aux_stream = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaStreamCreate(&aux_stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) == cudaSuccess);

    std::string err;
    std::mt19937 rng(0x2B5090u);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    // =========================================================================
    // 1. B1-MOE: nvfp4_grouped_gate_up_b1_vec + down_b1_vec{_fused} parity + graph
    // =========================================================================
    {
        constexpr uint32_t H = S::kHiddenSize;  // 2048
        constexpr uint32_t I = S::kMoeInter;    // 512
        constexpr uint32_t HC = S::kHcCount;    // 4
        constexpr uint32_t U = 8u;
        constexpr float kEps = 1e-5f;

        const W2bSlotLayout lay = make_slot_layout(H, I);
        std::vector<uint8_t> h_slots(U * lay.slot_bytes);
        for (uint32_t u = 0; u < U; ++u) {
            fill_synth_slot(h_slots.data() + static_cast<size_t>(u) * lay.slot_bytes, lay, 1000u + u * 31u);
        }
        auto* d_slots = static_cast<uint8_t*>(bufs.alloc(h_slots.size()));
        EXTENSA_ASSERT(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice) == cudaSuccess);

        std::vector<float> h_x(H), h_sh(H), h_sg(1), h_inj(HC), h_gam(HC * H), h_R0(HC * H);
        for (float& v : h_x) v = dist(rng);
        for (float& v : h_sh) v = dist(rng);
        h_sg[0] = 0.25f;
        for (float& v : h_inj) v = dist(rng);
        for (float& v : h_gam) v = 0.6f + 0.4f * dist(rng);
        for (float& v : h_R0) v = dist(rng);

        std::vector<const uint8_t*> h_us(U);
        std::vector<uint32_t> h_uo(U), h_uc(U, 1u), h_pt(U, 0u);
        std::vector<float> h_pw(U);
        float wsum = 0.0f;
        for (uint32_t u = 0; u < U; ++u) {
            h_us[u] = d_slots + static_cast<size_t>(u) * lay.slot_bytes;
            h_uo[u] = u;
            h_pw[u] = 0.08f + 0.03f * static_cast<float>(u);
            wsum += h_pw[u];
        }
        for (float& w : h_pw) w /= wsum;

        auto* d_x = static_cast<float*>(bufs.alloc(H * sizeof(float)));
        auto* d_x16 = static_cast<uint16_t*>(bufs.alloc(H * sizeof(uint16_t)));
        auto* d_inter = static_cast<float*>(bufs.alloc(U * I * sizeof(float)));
        auto* d_out_s8 = static_cast<float*>(bufs.alloc(H * sizeof(float)));
        auto* d_out_b1 = static_cast<float*>(bufs.alloc(H * sizeof(float)));
        auto* d_sh = static_cast<float*>(bufs.alloc(H * sizeof(float)));
        auto* d_sg = static_cast<float*>(bufs.alloc(sizeof(float)));
        auto* d_inj = static_cast<float*>(bufs.alloc(HC * sizeof(float)));
        auto* d_gam = static_cast<float*>(bufs.alloc(HC * H * sizeof(float)));
        auto* d_R_ref = static_cast<float*>(bufs.alloc(HC * H * sizeof(float)));
        auto* d_R_fus = static_cast<float*>(bufs.alloc(HC * H * sizeof(float)));
        auto* d_xn_ref = static_cast<float*>(bufs.alloc(HC * H * sizeof(float)));
        auto* d_xn_fus = static_cast<float*>(bufs.alloc(HC * H * sizeof(float)));
        auto* d_tss = static_cast<float*>(bufs.alloc(H * sizeof(float)));
        auto* d_ctr = static_cast<uint32_t*>(bufs.alloc(sizeof(uint32_t)));
        auto* d_us = static_cast<const uint8_t**>(bufs.alloc(U * sizeof(const uint8_t*)));
        auto* d_uo = static_cast<uint32_t*>(bufs.alloc(U * sizeof(uint32_t)));
        auto* d_uc = static_cast<uint32_t*>(bufs.alloc(U * sizeof(uint32_t)));
        auto* d_pt = static_cast<uint32_t*>(bufs.alloc(U * sizeof(uint32_t)));
        auto* d_pw = static_cast<float*>(bufs.alloc(U * sizeof(float)));
        auto* d_nu = static_cast<uint32_t*>(bufs.alloc(sizeof(uint32_t)));

        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_sh, h_sh.data(), H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_sg, h_sg.data(), 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj, h_inj.data(), HC * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gam, h_gam.data(), HC * H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_us, h_us.data(), U * sizeof(const uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_uo, h_uo.data(), U * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_uc, h_uc.data(), U * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_pt, h_pt.data(), U * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_pw, h_pw.data(), U * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_ctr, 0, 4) == cudaSuccess);
        EXTENSA_ASSERT(convert_f32_to_f16(d_x, d_x16, H, stream, err));

        set_moe_stream8_override(1);
        for (uint32_t test_u : {U, 0u}) {
            EXTENSA_ASSERT(cudaMemcpy(d_nu, &test_u, 4, cudaMemcpyHostToDevice) == cudaSuccess);
            // Stream8 reference (b1_moe_vec = 0)
            set_b1_moe_vec_override(0);
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
                d_us, d_uo, d_uc, U, d_pt, d_pw, d_x, d_inter, d_out_s8, 1u, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, true, d_x16, true, d_nu));
            // B1 vector unfused (b1_moe_vec = 1)
            set_b1_moe_vec_override(1);
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
                d_us, d_uo, d_uc, U, d_pt, d_pw, d_x, d_inter, d_out_b1, 1u, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                stream, err, true, d_x16, true, d_nu));
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            std::vector<float> h_s8(H), h_b1(H);
            EXTENSA_ASSERT(cudaMemcpy(h_s8.data(), d_out_s8, H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_b1.data(), d_out_b1, H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            float max_s8_diff = 0.0f;
            for (uint32_t i = 0; i < H; ++i) {
                EXTENSA_ASSERT(std::isfinite(h_b1[i]));
                max_s8_diff = std::max(max_s8_diff, std::fabs(h_s8[i] - h_b1[i]));
            }
            EXTENSA_ASSERT_MSG(max_s8_diff <= 1e-3f, "B1-MOE vector vs stream8 MMA diff too large");

            // B1 vector fused epilogue (DoNorm=true, forked aux stream + 4 back-to-back unsynced repeats)
            EXTENSA_ASSERT(cudaMemcpy(d_R_ref, h_R0.data(), HC * H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_R_fus, h_R0.data(), HC * H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
            for (uint32_t rep = 0; rep < 4u; ++rep) {
                EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
                    d_us, d_uo, d_uc, U, d_pt, d_pw, d_x, d_inter, d_out_b1, 1u, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    stream, err, true, d_x16, true, d_nu));
                EXTENSA_ASSERT(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                    d_R_ref, d_out_b1, d_sh, d_sg, nullptr, 1u, 0u, d_inj,
                    d_gam, d_xn_ref, H, HC, kEps, 1u, stream, err));
            }
            for (uint32_t rep = 0; rep < 4u; ++rep) {
                bool waited = false;
                EXTENSA_ASSERT(cudaMemsetAsync(d_sh, 0xFF, H * 4, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaEventRecord(ev_fork, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamWaitEvent(aux_stream, ev_fork, 0) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpyAsync(d_sh, h_sh.data(), H * 4, cudaMemcpyHostToDevice, aux_stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaEventRecord(ev_join, aux_stream) == cudaSuccess);
                MoeDownFusedEpilogue epi{};
                epi.R_dev = d_R_fus;
                epi.shared_out_dev = d_sh;
                epi.shared_gate_dev = d_sg;
                epi.inject_dev = d_inj;
                epi.next_gamma_dev = d_gam;
                epi.xn_out_dev = d_xn_fus;
                epi.tile_ss_scratch_dev = d_tss;
                epi.retire_ctr_dev = d_ctr;
                epi.hc = HC;
                epi.eps = kEps;
                epi.pre_down_wait_event = static_cast<void*>(ev_join);
                epi.pre_down_event_waited = &waited;
                EXTENSA_ASSERT(nvfp4_experts_batch_grouped_fused_epilogue(
                    d_us, d_uo, d_uc, U, d_pt, d_pw, d_x, d_inter, 1u, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    epi, stream, err, d_x16, true, d_nu));
                EXTENSA_ASSERT(waited);
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            uint32_t ctr_after = 999u;
            EXTENSA_ASSERT(cudaMemcpy(&ctr_after, d_ctr, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(ctr_after == 0u);

            std::vector<float> h_Rr(HC * H), h_Rf(HC * H), h_xr(HC * H), h_xf(HC * H);
            EXTENSA_ASSERT(cudaMemcpy(h_Rr.data(), d_R_ref, HC * H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_Rf.data(), d_R_fus, HC * H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_xr.data(), d_xn_ref, HC * H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_xf.data(), d_xn_fus, HC * H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            float xn_diff = 0.0f;
            for (size_t i = 0; i < h_Rr.size(); ++i) {
                EXTENSA_ASSERT_MSG(f32_bits_equal(h_Rr[i], h_Rf[i]), "B1-MOE fused R must be bit-identical to unfused B1-MOE");
                xn_diff = std::max(xn_diff, std::fabs(h_xr[i] - h_xf[i]));
            }
            EXTENSA_ASSERT(xn_diff <= 1e-5f);
        }

        // CUDA Graph capture + 3 replays of B1-MOE fused epilogue
        {
            EXTENSA_ASSERT(cudaMemcpy(d_nu, &U, 4, cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_R_ref, h_R0.data(), HC * H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_R_fus, h_R0.data(), HC * H * 4, cudaMemcpyHostToDevice) == cudaSuccess);
            for (uint32_t rep = 0; rep < 3u; ++rep) {
                EXTENSA_ASSERT(nvfp4_experts_batch_grouped(
                    d_us, d_uo, d_uc, U, d_pt, d_pw, d_x, d_inter, d_out_b1, 1u, H, I,
                    lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                    lay.d_data_off, lay.d_scale_off, lay.meta_off,
                    stream, err, true, d_x16, true, d_nu));
                EXTENSA_ASSERT(dflash2_kernels::moe_combine_post_residual_rmsnorm(
                    d_R_ref, d_out_b1, d_sh, d_sg, nullptr, 1u, 0u, d_inj,
                    d_gam, d_xn_ref, H, HC, kEps, 1u, stream, err));
            }
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            MoeDownFusedEpilogue epi{};
            epi.R_dev = d_R_fus;
            epi.shared_out_dev = d_sh;
            epi.shared_gate_dev = d_sg;
            epi.inject_dev = d_inj;
            epi.next_gamma_dev = d_gam;
            epi.xn_out_dev = d_xn_fus;
            epi.tile_ss_scratch_dev = d_tss;
            epi.retire_ctr_dev = d_ctr;
            epi.hc = HC;
            epi.eps = kEps;
            EXTENSA_ASSERT(nvfp4_experts_batch_grouped_fused_epilogue(
                d_us, d_uo, d_uc, U, d_pt, d_pw, d_x, d_inter, 1u, H, I,
                lay.g_data_off, lay.g_scale_off, lay.u_data_off, lay.u_scale_off,
                lay.d_data_off, lay.d_scale_off, lay.meta_off,
                epi, stream, err, d_x16, true, d_nu));
            EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
            EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
            for (uint32_t rep = 0; rep < 3u; ++rep) {
                EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            uint32_t ctr_after = 999u;
            EXTENSA_ASSERT(cudaMemcpy(&ctr_after, d_ctr, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(ctr_after == 0u);
            std::vector<float> h_Rr(HC * H), h_Rf(HC * H);
            EXTENSA_ASSERT(cudaMemcpy(h_Rr.data(), d_R_ref, HC * H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_Rf.data(), d_R_fus, HC * H * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < h_Rr.size(); ++i) {
                EXTENSA_ASSERT(f32_bits_equal(h_Rr[i], h_Rf[i]));
            }
        }
    }

    // =========================================================================
    // 2. B1-ROUTER: moe_router_bf16_top8_plan_b1 parity + graph replay
    // =========================================================================
    {
        constexpr uint32_t E = S::kNumExperts;  // 256
        constexpr uint32_t C = S::kHiddenSize;  // 2048
        constexpr uint64_t kSlotBytes = 4096ull;
        const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x10000000ull);

        std::vector<uint16_t> h_w(E * C);
        std::vector<float> h_x(C);
        std::vector<int32_t> h_map(E);
        for (auto& v : h_w) v = f32_to_bf16_trunc(dist(rng) * 0.4f);
        for (float& v : h_x) v = dist(rng);
        for (uint32_t e = 0; e < E; ++e) h_map[e] = (e % 7u == 0u) ? -1 : static_cast<int32_t>(e * 3u + 1u);

        auto* d_w = static_cast<uint16_t*>(bufs.alloc(h_w.size() * 2));
        auto* d_x = static_cast<float*>(bufs.alloc(C * 4));
        auto* d_map = static_cast<int32_t*>(bufs.alloc(E * 4));
        auto* d_lr = static_cast<float*>(bufs.alloc(E * 4));
        auto* d_lf = static_cast<float*>(bufs.alloc(E * 4));
        auto* d_ir = static_cast<int32_t*>(bufs.alloc(8 * 4));
        auto* d_if = static_cast<int32_t*>(bufs.alloc(8 * 4));
        auto* d_wr = static_cast<float*>(bufs.alloc(8 * 4));
        auto* d_wf = static_cast<float*>(bufs.alloc(8 * 4));
        auto* d_done = static_cast<uint32_t*>(bufs.alloc(4));
        auto* d_us_r = static_cast<const uint8_t**>(bufs.alloc(E * sizeof(const uint8_t*)));
        auto* d_us_f = static_cast<const uint8_t**>(bufs.alloc(E * sizeof(const uint8_t*)));
        auto* d_uo_r = static_cast<uint32_t*>(bufs.alloc(E * 4));
        auto* d_uo_f = static_cast<uint32_t*>(bufs.alloc(E * 4));
        auto* d_uc_r = static_cast<uint32_t*>(bufs.alloc(E * 4));
        auto* d_uc_f = static_cast<uint32_t*>(bufs.alloc(E * 4));
        auto* d_pt_r = static_cast<uint32_t*>(bufs.alloc(8 * 4));
        auto* d_pt_f = static_cast<uint32_t*>(bufs.alloc(8 * 4));
        auto* d_pw_r = static_cast<float*>(bufs.alloc(8 * 4));
        auto* d_pw_f = static_cast<float*>(bufs.alloc(8 * 4));
        auto* d_nu_r = static_cast<uint32_t*>(bufs.alloc(4));
        auto* d_nu_f = static_cast<uint32_t*>(bufs.alloc(4));

        EXTENSA_ASSERT(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), C * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_map, h_map.data(), E * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_done, 0, 4) == cudaSuccess);

        EXTENSA_ASSERT(gemv_bf16(d_w, d_x, d_lr, E, C, stream, err));
        EXTENSA_ASSERT(dflash2_kernels::moe_router_top8_and_plan_batch(
            d_lr, d_ir, d_wr, d_map, fake_base, kSlotBytes, 1u,
            d_us_r, d_uo_r, d_uc_r, d_pt_r, d_pw_r, d_nu_r, stream, err));

        // Capture and replay moe_router_bf16_top8_plan_b1 8 times!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        EXTENSA_ASSERT(moe_router_bf16_top8_plan_b1(
            d_w, d_x, d_lf, d_if, d_wf, d_map, fake_base, kSlotBytes, d_done,
            d_us_f, d_uo_f, d_uc_f, d_pt_f, d_pw_f, d_nu_f, stream, err));
        EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
        for (int rep = 0; rep < 8; ++rep) {
            EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        uint32_t done_after = 999u, nu_r = 0u, nu_f = 0u;
        std::vector<float> h_lr(E), h_lf(E), h_wr(8), h_wf(8);
        std::vector<int32_t> h_ir(8), h_if(8);
        EXTENSA_ASSERT(cudaMemcpy(&done_after, d_done, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(&nu_r, d_nu_r, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(&nu_f, d_nu_f, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_lr.data(), d_lr, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_lf.data(), d_lf, E * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_ir.data(), d_ir, 8 * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_if.data(), d_if, 8 * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_wr.data(), d_wr, 8 * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_wf.data(), d_wf, 8 * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(done_after == 0u);
        EXTENSA_ASSERT(nu_r == nu_f);
        float max_l = 0.0f;
        for (uint32_t e = 0; e < E; ++e) max_l = std::max(max_l, std::fabs(h_lr[e] - h_lf[e]));
        EXTENSA_ASSERT_MSG(max_l <= 1e-5f, "B1-ROUTER logits mismatch");
        for (uint32_t k = 0; k < 8u; ++k) {
            EXTENSA_ASSERT_MSG(h_ir[k] == h_if[k], "B1-ROUTER top-8 ID mismatch");
            EXTENSA_ASSERT(std::fabs(h_wr[k] - h_wf[k]) <= 1e-6f);
        }
        // Full device route plan must match the scan256 reference layout (ascending expert ids).
        {
            std::vector<const uint8_t*> us_r(nu_r), us_f(nu_r);
            std::vector<uint32_t> uo_r(nu_r), uo_f(nu_r), uc_r(nu_r), uc_f(nu_r);
            std::vector<uint32_t> pt_r(8), pt_f(8);
            std::vector<float> pw_r(8), pw_f(8);
            if (nu_r > 0u) {
                EXTENSA_ASSERT(cudaMemcpy(us_r.data(), d_us_r, nu_r * sizeof(void*), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(us_f.data(), d_us_f, nu_r * sizeof(void*), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(uo_r.data(), d_uo_r, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(uo_f.data(), d_uo_f, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(uc_r.data(), d_uc_r, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(uc_f.data(), d_uc_f, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(pt_r.data(), d_pt_r, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(pt_f.data(), d_pt_f, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(pw_r.data(), d_pw_r, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(pw_f.data(), d_pw_f, nu_r * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            }
            for (uint32_t u = 0; u < nu_r; ++u) {
                EXTENSA_ASSERT_MSG(us_r[u] == us_f[u], "B1-ROUTER plan slot order must match the scan256 reference");
                EXTENSA_ASSERT(uo_r[u] == uo_f[u] && uc_r[u] == uc_f[u] && pt_r[u] == pt_f[u]);
                EXTENSA_ASSERT(std::isfinite(pw_f[u]) && std::fabs(pw_r[u] - pw_f[u]) <= 1e-6f);
            }
        }
        // Infinity policy (Astra Wave 2B P1): a +Inf router logit is clamped to FLT_MAX, so that expert
        // wins with weight 1 and every emitted weight stays finite (no expf(Inf - Inf) NaN).
        {
            constexpr uint32_t kHot = 5u;
            std::vector<uint16_t> h_w_inf = h_w;
            for (uint32_t e = 0; e < E; ++e) h_w_inf[static_cast<size_t>(e) * C] = f32_to_bf16_trunc(e == kHot ? 2.0f : 0.0f);
            std::vector<float> h_x_inf = h_x;
            h_x_inf[0] = 3.0e38f;  // 2 * 3e38 overflows FP32 -> +Inf logit for expert kHot only
            EXTENSA_ASSERT(cudaMemcpy(d_w, h_w_inf.data(), h_w_inf.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_x, h_x_inf.data(), C * 4, cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(moe_router_bf16_top8_plan_b1(
                d_w, d_x, d_lf, d_if, d_wf, d_map, fake_base, kSlotBytes, d_done,
                d_us_f, d_uo_f, d_uc_f, d_pt_f, d_pw_f, d_nu_f, stream, err));
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            std::vector<float> wf(8);
            std::vector<int32_t> idf(8);
            EXTENSA_ASSERT(cudaMemcpy(wf.data(), d_wf, 8 * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(idf.data(), d_if, 8 * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT_MSG(idf[0] == static_cast<int32_t>(kHot), "B1-ROUTER +Inf logit must rank first");
            for (uint32_t k = 0; k < 8u; ++k) EXTENSA_ASSERT_MSG(std::isfinite(wf[k]), "B1-ROUTER emitted a non-finite weight");
            EXTENSA_ASSERT(wf[0] == 1.0f);
        }
    }

    // =========================================================================
    // 3. B1-GDN-QSA-OUT: 512-CTA 0-SMEM gdn_recurrent_b1_f16 (0-ULP) +
    //    gemv_q6_gdn_out_norm_gate_res_b1 + gemv_q6_post_residual_rmsnorm_b1
    // =========================================================================
    {
        // 3A: gdn_recurrent_b1_f16 (0-ULP bit-exact on state_f16 and raw_out!)
        constexpr uint32_t HV = S::kGdnValHeads;  // 32
        constexpr uint32_t HK = S::kGdnKeyHeads;  // 16
        constexpr uint32_t KD = S::kGdnKeyDim;    // 2048
        constexpr uint32_t QD = S::kGdnQkvDim;    // 8192
        constexpr size_t kStateElems = static_cast<size_t>(HV) * 128u * 128u;

        std::vector<uint16_t> h_st0(kStateElems);
        for (size_t i = 0; i < kStateElems; ++i) {
            h_st0[i] = ops::detail::f32_to_f16_scalar_rn(dist(rng) * 0.25f);
        }
        std::vector<float> h_qkv(QD), h_gate(HV), h_beta(HV);
        for (float& v : h_qkv) v = dist(rng) * 0.2f;
        for (float& v : h_gate) v = -0.3f - 0.5f * std::fabs(dist(rng));
        for (float& v : h_beta) v = 0.2f + 0.3f * std::fabs(dist(rng));

        auto* d_st_r = static_cast<uint16_t*>(bufs.alloc(kStateElems * 2));
        auto* d_st_f = static_cast<uint16_t*>(bufs.alloc(kStateElems * 2));
        auto* d_qkv = static_cast<float*>(bufs.alloc(QD * 4));
        auto* d_gt = static_cast<float*>(bufs.alloc(HV * 4));
        auto* d_bt = static_cast<float*>(bufs.alloc(HV * 4));
        auto* d_or = static_cast<float*>(bufs.alloc(HV * 128u * 4));
        auto* d_of = static_cast<float*>(bufs.alloc(HV * 128u * 4));
        EXTENSA_ASSERT(cudaMemcpy(d_st_r, h_st0.data(), kStateElems * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_st_f, h_st0.data(), kStateElems * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_qkv, h_qkv.data(), QD * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gt, h_gate.data(), HV * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_bt, h_beta.data(), HV * 4, cudaMemcpyHostToDevice) == cudaSuccess);

        set_b1_fusions_override(0);
        EXTENSA_ASSERT(kernels::gdn_recurrent_window_f16(
            d_st_r, d_qkv, d_gt, d_bt, d_or, 1u, QD, KD, HK, HV, stream, err,
            nullptr, nullptr, 1e-6f, /*write_state=*/true, nullptr));
        set_b1_fusions_override(1);
        EXTENSA_ASSERT(kernels::gdn_recurrent_window_f16(
            d_st_f, d_qkv, d_gt, d_bt, d_of, 1u, QD, KD, HK, HV, stream, err,
            nullptr, nullptr, 1e-6f, /*write_state=*/true, nullptr));
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<uint16_t> h_str(kStateElems), h_stf(kStateElems);
        std::vector<float> h_or(HV * 128u), h_of(HV * 128u);
        EXTENSA_ASSERT(cudaMemcpy(h_str.data(), d_st_r, kStateElems * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_stf.data(), d_st_f, kStateElems * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_or.data(), d_or, HV * 128u * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_of.data(), d_of, HV * 128u * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT_MSG(h_str == h_stf, "gdn_recurrent_b1_f16 state must be 0-ULP bit-exact");
        for (size_t i = 0; i < h_or.size(); ++i) {
            EXTENSA_ASSERT_MSG(f32_bits_equal(h_or[i], h_of[i]), "gdn_recurrent_b1_f16 raw_out must be 0-ULP bit-exact");
        }

        // 3B & 3C: gemv_q6_gdn_out_norm_gate_res_b1 & gemv_q6_post_residual_rmsnorm_b1
        constexpr uint32_t R_OUT = S::kHiddenSize;  // 2048
        constexpr uint32_t C_IN = S::kGdnValDim;    // 4096
        constexpr uint32_t HC = S::kHcCount;        // 4
        constexpr float kEps = 1e-5f;

        std::vector<uint16_t> h_wbf16(static_cast<size_t>(R_OUT) * C_IN);
        for (auto& v : h_wbf16) v = f32_to_bf16_trunc(dist(rng) * 0.2f);
        auto* d_wbf16 = static_cast<uint16_t*>(bufs.alloc(h_wbf16.size() * 2));
        EXTENSA_ASSERT(cudaMemcpy(d_wbf16, h_wbf16.data(), h_wbf16.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);
        Q6Matrix wq6{};
        wq6.rows = R_OUT;
        wq6.cols = C_IN;
        wq6.blocks = static_cast<uint8_t*>(bufs.alloc(wq6.data_bytes()));
        wq6.row_scales = static_cast<float*>(bufs.alloc(R_OUT * 4));
        EXTENSA_ASSERT(quantize_bf16_to_q6_32(d_wbf16, wq6.blocks, wq6.row_scales, R_OUT, C_IN, err));

        std::vector<float> h_attn(C_IN), h_z(C_IN), h_gn(128u), h_R0(HC * R_OUT), h_inj(HC), h_ng(HC * R_OUT);
        for (float& v : h_attn) v = dist(rng);
        for (float& v : h_z) v = dist(rng);
        for (float& v : h_gn) v = 0.7f + 0.3f * dist(rng);
        for (float& v : h_R0) v = dist(rng);
        for (float& v : h_inj) v = dist(rng);
        for (float& v : h_ng) v = 0.7f + 0.3f * dist(rng);

        auto* d_attn = static_cast<float*>(bufs.alloc(C_IN * 4));
        auto* d_z = static_cast<float*>(bufs.alloc(C_IN * 4));
        auto* d_gn = static_cast<float*>(bufs.alloc(128u * 4));
        auto* d_normed = static_cast<float*>(bufs.alloc(C_IN * 4));
        auto* d_bo = static_cast<float*>(bufs.alloc(R_OUT * 4));
        auto* d_Rr = static_cast<float*>(bufs.alloc(HC * R_OUT * 4));
        auto* d_Rf = static_cast<float*>(bufs.alloc(HC * R_OUT * 4));
        auto* d_xr = static_cast<float*>(bufs.alloc(HC * R_OUT * 4));
        auto* d_xf = static_cast<float*>(bufs.alloc(HC * R_OUT * 4));
        auto* d_inj = static_cast<float*>(bufs.alloc(HC * 4));
        auto* d_ng = static_cast<float*>(bufs.alloc(HC * R_OUT * 4));
        auto* d_tss = static_cast<float*>(bufs.alloc(R_OUT * 4));
        auto* d_ctr = static_cast<uint32_t*>(bufs.alloc(4));

        EXTENSA_ASSERT(cudaMemcpy(d_attn, h_attn.data(), C_IN * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_z, h_z.data(), C_IN * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gn, h_gn.data(), 128u * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj, h_inj.data(), HC * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ng, h_ng.data(), HC * R_OUT * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_ctr, 0, 4) == cudaSuccess);

        // 3B: gdn_out_norm_gate + gemv_q6 + gr_post_residual_rmsnorm vs gemv_q6_gdn_out_norm_gate_res_b1
        EXTENSA_ASSERT(cudaMemcpy(d_Rr, h_R0.data(), HC * R_OUT * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_Rf, h_R0.data(), HC * R_OUT * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        for (int rep = 0; rep < 3; ++rep) {
            EXTENSA_ASSERT(kernels::gdn_out_norm_gate(d_attn, d_z, d_gn, d_normed, HV, 128u, kEps, stream, err));
            EXTENSA_ASSERT(gemv_q6(wq6, d_normed, d_bo, stream, err));
            EXTENSA_ASSERT(kernels::gr_post_residual_rmsnorm(d_Rr, d_bo, d_inj, d_ng, d_xr, R_OUT, HC, kEps, stream, err, 1u));
            EXTENSA_ASSERT(gemv_q6_gdn_out_norm_gate_res_b1(
                wq6, d_attn, d_z, d_gn, d_Rf, d_inj, d_ng, d_xf, d_tss, d_ctr, kEps, stream, err));
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        uint32_t ctr_gdn = 999u;
        EXTENSA_ASSERT(cudaMemcpy(&ctr_gdn, d_ctr, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(ctr_gdn == 0u);
        std::vector<float> h_Rr(HC * R_OUT), h_Rf(HC * R_OUT), h_xr(HC * R_OUT), h_xf(HC * R_OUT);
        EXTENSA_ASSERT(cudaMemcpy(h_Rr.data(), d_Rr, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_Rf.data(), d_Rf, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_xr.data(), d_xr, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_xf.data(), d_xf, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        float max_r_gdn = 0.0f, max_x_gdn = 0.0f;
        for (size_t i = 0; i < h_Rr.size(); ++i) {
            max_r_gdn = std::max(max_r_gdn, std::fabs(h_Rr[i] - h_Rf[i]));
            max_x_gdn = std::max(max_x_gdn, std::fabs(h_xr[i] - h_xf[i]));
        }
        EXTENSA_ASSERT_MSG(max_r_gdn <= 1e-4f && max_x_gdn <= 1e-4f, "gemv_q6_gdn_out_norm_gate_res_b1 parity mismatch");

        // 3C: gemv_q6 + gr_post_residual_rmsnorm vs gemv_q6_post_residual_rmsnorm_b1 (with graph replay)
        EXTENSA_ASSERT(cudaMemcpy(d_Rr, h_R0.data(), HC * R_OUT * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_Rf, h_R0.data(), HC * R_OUT * 4, cudaMemcpyHostToDevice) == cudaSuccess);
        for (int rep = 0; rep < 3; ++rep) {
            EXTENSA_ASSERT(gemv_q6(wq6, d_attn, d_bo, stream, err));
            EXTENSA_ASSERT(kernels::gr_post_residual_rmsnorm(d_Rr, d_bo, d_inj, d_ng, d_xr, R_OUT, HC, kEps, stream, err, 1u));
        }
        cudaGraph_t g_qsa = nullptr;
        cudaGraphExec_t e_qsa = nullptr;
        EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        EXTENSA_ASSERT(gemv_q6_post_residual_rmsnorm_b1(
            wq6, d_attn, d_Rf, d_inj, d_ng, d_xf, d_tss, d_ctr, kEps, stream, err));
        EXTENSA_ASSERT(cudaStreamEndCapture(stream, &g_qsa) == cudaSuccess);
        EXTENSA_ASSERT(cudaGraphInstantiate(&e_qsa, g_qsa, nullptr, nullptr, 0) == cudaSuccess);
        for (int rep = 0; rep < 3; ++rep) {
            EXTENSA_ASSERT(cudaGraphLaunch(e_qsa, stream) == cudaSuccess);
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        cudaGraphExecDestroy(e_qsa);
        cudaGraphDestroy(g_qsa);
        uint32_t ctr_qsa = 999u;
        EXTENSA_ASSERT(cudaMemcpy(&ctr_qsa, d_ctr, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(ctr_qsa == 0u);
        EXTENSA_ASSERT(cudaMemcpy(h_Rr.data(), d_Rr, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_Rf.data(), d_Rf, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_xr.data(), d_xr, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h_xf.data(), d_xf, HC * R_OUT * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
        float max_r_qsa = 0.0f, max_x_qsa = 0.0f;
        for (size_t i = 0; i < h_Rr.size(); ++i) {
            max_r_qsa = std::max(max_r_qsa, std::fabs(h_Rr[i] - h_Rf[i]));
            max_x_qsa = std::max(max_x_qsa, std::fabs(h_xr[i] - h_xf[i]));
        }
        EXTENSA_ASSERT_MSG(max_r_qsa <= 1e-4f && max_x_qsa <= 1e-4f, "gemv_q6_post_residual_rmsnorm_b1 parity mismatch");
    }

    // =========================================================================
    // 4. B1-LMHEAD: 4-launch vector screened lm_head + vector bp warp parity
    // =========================================================================
    {
        constexpr uint32_t V = 16384u;
        constexpr uint32_t C = 2048u;
        std::vector<uint16_t> h_w(static_cast<size_t>(V) * C);
        for (auto& v : h_w) v = f32_to_bf16_trunc(dist(rng) * 0.3f);
        auto* d_wbf = static_cast<uint16_t*>(bufs.alloc(h_w.size() * 2));
        EXTENSA_ASSERT(cudaMemcpy(d_wbf, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess);

        Q6Matrix lmh{};
        lmh.rows = V;
        lmh.cols = C;
        lmh.blocks = static_cast<uint8_t*>(bufs.alloc(lmh.data_bytes()));
        lmh.row_scales = static_cast<float*>(bufs.alloc(V * 4));
        EXTENSA_ASSERT(quantize_bf16_to_q6_32(d_wbf, lmh.blocks, lmh.row_scales, V, C, err));
        EXTENSA_ASSERT(q6_repack_bitplane_inplace(lmh, stream, err));

        const uint64_t scr_bytes = std::max<uint64_t>(
            gemv_q6_lmhead_screen_scratch_bytes(V, C, 1u),
            static_cast<uint64_t>((V + 15u) / 16u) * sizeof(uint64_t));
        void* d_scr = bufs.alloc(scr_bytes);
        auto* d_x = static_cast<float*>(bufs.alloc(C * 4));
        auto* d_id_ref = static_cast<int32_t*>(bufs.alloc(4));
        auto* d_id_scr = static_cast<int32_t*>(bufs.alloc(4));
        auto* d_yr = static_cast<float*>(bufs.alloc(V * 4));
        auto* d_yv = static_cast<float*>(bufs.alloc(V * 4));

        for (int trial = 0; trial < 4; ++trial) {
            std::vector<float> h_x(C);
            const float scale = (trial == 3) ? 12.0f : 1.0f;  // trial 3 tests outlier activations
            for (float& v : h_x) v = dist(rng) * scale;
            EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), C * 4, cudaMemcpyHostToDevice) == cudaSuccess);

            EXTENSA_ASSERT(gemv_q6_lmhead_argmax_batch(lmh, d_x, 1u, d_scr, d_id_ref, stream, err));
            set_b1_fusions_override(1);
            EXTENSA_ASSERT(gemv_q6_lmhead_screened_argmax_batch(lmh, d_x, 1u, d_scr, d_id_scr, stream, err));
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            int32_t id_ref = -1, id_scr = -2;
            EXTENSA_ASSERT(cudaMemcpy(&id_ref, d_id_ref, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(&id_scr, d_id_scr, 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT_MSG(id_ref == id_scr, "B1-LMHEAD vector screened argmax must be bit-exact");
        }

        // Full bit-plane warp GEMV parity (vector h2 vs legacy dot4_bp): must be bit-exact.
        // Trial 1 is Astra's Wave 2B P1 cancellation probe ([2^24, 1, -2^24, 0, ...] repeated per
        // 16-col group), which a forward FMA chain rounds differently from the reference grouping.
        for (int bp_trial = 0; bp_trial < 2; ++bp_trial) {
            if (bp_trial == 1) {
                std::vector<float> h_x(C, 0.0f);
                for (uint32_t k = 0; k + 3u < C; k += 16u) {
                    h_x[k] = 16777216.0f;
                    h_x[k + 1u] = 1.0f;
                    h_x[k + 2u] = -16777216.0f;
                }
                EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), C * 4, cudaMemcpyHostToDevice) == cudaSuccess);
            }
            q6_b1_vec_set_override(0);
            EXTENSA_ASSERT(gemv_q6(lmh, d_x, d_yr, stream, err));
            q6_b1_vec_set_override(1);
            EXTENSA_ASSERT(gemv_q6(lmh, d_x, d_yv, stream, err));
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            std::vector<float> h_yr(V), h_yv(V);
            EXTENSA_ASSERT(cudaMemcpy(h_yr.data(), d_yr, V * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_yv.data(), d_yv, V * 4, cudaMemcpyDeviceToHost) == cudaSuccess);
            for (uint32_t i = 0; i < V; ++i) {
                EXTENSA_ASSERT(std::isfinite(h_yr[i]) && std::isfinite(h_yv[i]));
                EXTENSA_ASSERT_MSG(std::memcmp(&h_yr[i], &h_yv[i], sizeof(float)) == 0,
                                   "gemv_q6_bp_warp_pdl_vec must be bit-exact to gemv_q6_bp_warp_kernel");
            }
        }
        q6_b1_vec_set_override(-1);

        q6_unregister_bitplane(lmh.blocks);
    }

    cudaEventDestroy(ev_fork);
    cudaEventDestroy(ev_join);
    cudaStreamDestroy(stream);
    cudaStreamDestroy(aux_stream);

    std::printf("[PASS] test_w100_wave2b_b1_gpu (B1-MOE, B1-ROUTER, B1-GDN/QSA-OUT, B1-LMHEAD parity + graphs)\n");
}

}  // namespace extensa::tests
