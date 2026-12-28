#pragma once

// Large-Blackwell (sm_120a, >= 128 SMs) Track E4 Kernel Upgrade tests (--filter=e4_kernels_5090):
//   - test_e4_kernels_5090_cpu(): runs under --cpu-only; validates bw120_e4_kernels_active() truth table
//     (strictly OFF on 8 GB / RTX 5060 and sm_61, ON by default on large Blackwell, env & override gating).
//   - run_e4_kernels_5090_gpu_parity_tests(): runs on GPU (sm_80+); verifies 0-ULP bit-exact parity
//     between EXTENSA_BW120_E4_KERNELS=1 and EXTENSA_BW120_E4_KERNELS=0 across:
//       1) E4.1b + E4.1a: df2_nvfp4_gemv_f16in (256-CTA 8-row/CTA + early PDL) on L.o (2048x2048),
//          L.down (2048x6144), non-16-aligned (2040x2048), and small (256x2048) across B=1,3,7,8.
//       2) E4.1a: Chained DFlash2 layer (conv_dyn -> qkv_fused -> gate_up_swiglu -> gemv_f16in) at B=8.
//       3) E4.3a + E4.3b: 256-CTA router_gemv_bf16_bw120_batch (B=5..8) + bitmask-inverted
//          moe_router_top8_and_plan_batch (B=1,3,5,8; ties, NaN, duplicates, partial misses, pack_weights).
//       4) E4.2: Forked aux-stream (ev_moe_join_) + nvfp4_experts_batch_grouped_fused_epilogue
//          (pre-gate_up wait restoring gate_up_bw -> down_bw PDL) across 8-layer CUDA Graph + 5x replay
//          with changing routes.

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "extensa/ops/gemv.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace extensa::ops {
void set_moe_stream8_override(int mode);
bool router_gemv_bf16_bw120_batch(const uint16_t* router_gate_bf16_dev,
                                  const float* x_dev,
                                  float* logits_out_dev,
                                  uint32_t batch,
                                  void* stream,
                                  std::string& err);
}  // namespace extensa::ops

namespace extensa::tests {

inline void test_e4_kernels_5090_cpu() {
    using extensa::ops::bw120_e4_kernels_active;
    // sm_61 is strictly OFF regardless of large_blackwell, env, or override.
    EXTENSA_ASSERT(!bw120_e4_kernels_active(true, true, -1, -1));
    EXTENSA_ASSERT(!bw120_e4_kernels_active(true, true, 1, 1));
    // 8 GB / RTX 5060 (large_blackwell == false): strictly OFF for unset/0/1 env; only test override flips it.
    EXTENSA_ASSERT(!bw120_e4_kernels_active(false, false, -1, -1));
    EXTENSA_ASSERT(!bw120_e4_kernels_active(false, false, 0, -1));
    EXTENSA_ASSERT(!bw120_e4_kernels_active(false, false, 1, -1));
    EXTENSA_ASSERT(bw120_e4_kernels_active(false, false, 0, 1));
    EXTENSA_ASSERT(!bw120_e4_kernels_active(false, false, 1, 0));
    // Large Blackwell (>= 128 SMs, non-sm_61): ON by default when unset, opt-out with env=0, override wins.
    EXTENSA_ASSERT(bw120_e4_kernels_active(true, false, -1, -1));
    EXTENSA_ASSERT(!bw120_e4_kernels_active(true, false, 0, -1));
    EXTENSA_ASSERT(bw120_e4_kernels_active(true, false, 1, -1));
    EXTENSA_ASSERT(!bw120_e4_kernels_active(true, false, 1, 0));
    EXTENSA_ASSERT(bw120_e4_kernels_active(true, false, 0, 1));

    // Runtime override round-trip.
    const int saved = extensa::ops::bw120_e4_kernels_get_override();
    extensa::ops::bw120_e4_kernels_set_override(0);
    EXTENSA_ASSERT(extensa::ops::bw120_e4_kernels_get_override() == 0);
    extensa::ops::bw120_e4_kernels_set_override(1);
    EXTENSA_ASSERT(extensa::ops::bw120_e4_kernels_get_override() == 1);
    extensa::ops::bw120_e4_kernels_set_override(saved);
    std::printf("[PASS] test_e4_kernels_5090_cpu (bw120_e4_kernels_active gate + 8GB/sm61 isolation + override)\n");
}

namespace detail_e4_kernels_5090 {

inline uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline void fill_nvfp4_mat(std::mt19937& rng,
                           uint32_t rows,
                           uint32_t cols,
                           VramArena& arena,
                           void* stream,
                           ops::Nvfp4Matrix& out) {
    std::string err;
    const size_t d_bytes = static_cast<size_t>(rows) * (cols >> 1);
    const size_t s_bytes = static_cast<size_t>(rows) * (cols >> 4);
    const size_t r_bytes = static_cast<size_t>(rows) * sizeof(float);
    std::vector<uint8_t> h_d(d_bytes), h_s(s_bytes);
    std::vector<float> h_r(rows);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    // Keep FP8-E4M3 scales in safe non-NaN/non-Inf finite range [0x20..0x58].
    std::uniform_int_distribution<int> sc_dist(0x20, 0x58);
    std::uniform_real_distribution<float> rsc_dist(0.05f, 0.35f);
    for (auto& b : h_d) b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_s) b = static_cast<uint8_t>(sc_dist(rng));
    for (auto& v : h_r) v = rsc_dist(rng);

    out = {};
    out.rows = rows;
    out.cols = cols;
    out.data = static_cast<uint8_t*>(arena.alloc(d_bytes, 256));
    out.group_scales = static_cast<uint8_t*>(arena.alloc(s_bytes, 256));
    out.row_scales = static_cast<float*>(arena.alloc(r_bytes, 256));
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(out.data, h_d.data(), d_bytes, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(out.group_scales, h_s.data(), s_bytes, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(out.row_scales, h_r.data(), r_bytes, stream, err), err.c_str());
}

}  // namespace detail_e4_kernels_5090

inline void run_e4_kernels_5090_gpu_parity_tests() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::printf("[SKIP] test_e4_kernels_5090_gpu_parity (no CUDA device)\n");
        return;
    }
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major < 8) {
        std::printf("[SKIP] test_e4_kernels_5090_gpu_parity (requires sm_80+, got sm_%d%d)\n", major, minor);
        return;
    }

    using namespace extensa::models::qwen4_moe;
    namespace D = detail_e4_kernels_5090;
    std::string err;

    struct OverrideGuard {
        int e4 = ops::bw120_e4_kernels_get_override();
        int pipe = ops::get_moe_t8_pipe_override();
        ~OverrideGuard() {
            ops::bw120_e4_kernels_set_override(e4);
            ops::set_moe_t8_pipe_override(pipe);
            ops::set_moe_stream8_override(-1);
        }
    } guard;
    ops::set_moe_stream8_override(1);
    ops::set_moe_t8_pipe_override(1);

    void* stream = nullptr;
    void* aux_stream = nullptr;
    void* ev_fork = nullptr;
    void* ev_join = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_create(aux_stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_fork, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_event_create_disable_timing(ev_join, err), err.c_str());

    struct StreamGuard {
        void*& s1;
        void*& s2;
        void*& e1;
        void*& e2;
        ~StreamGuard() {
            if (e1) cuda_event_destroy(e1);
            if (e2) cuda_event_destroy(e2);
            if (s1) cuda_stream_destroy(s1);
            if (s2) cuda_stream_destroy(s2);
        }
    } sg{stream, aux_stream, ev_fork, ev_join};

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str());
    std::mt19937 rng(0xE4509042u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    // -------------------------------------------------------------------------
    // 1. E4.1b + E4.1a: df2_nvfp4_gemv_f16in 0-ULP bit-exact parity (E4=1 vs 0)
    // -------------------------------------------------------------------------
    {
        struct ShapeCase { uint32_t rows; uint32_t cols; };
        const ShapeCase shapes[] = {{2048u, 2048u}, {2048u, 6144u}, {2040u, 2048u}, {256u, 2048u}};
        const uint32_t batches[] = {1u, 3u, 7u, 8u};
        auto* d_x16 = static_cast<uint16_t*>(arena.alloc(8ull * 6144u * sizeof(uint16_t), 256));
        auto* d_y0 = static_cast<float*>(arena.alloc(8ull * 2048u * sizeof(float), 256));
        auto* d_y1 = static_cast<float*>(arena.alloc(8ull * 2048u * sizeof(float), 256));
        std::vector<uint16_t> h_x16(8ull * 6144u);
        for (auto& h : h_x16) h = ops::detail::f32_to_f16_scalar_rn(udist(rng) * 0.5f);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x16, h_x16.data(), h_x16.size() * sizeof(uint16_t), stream, err), err.c_str());

        for (const auto& sc : shapes) {
            ops::Nvfp4Matrix w{};
            D::fill_nvfp4_mat(rng, sc.rows, sc.cols, arena, stream, w);
            for (uint32_t B : batches) {
                const size_t n = static_cast<size_t>(B) * sc.rows;
                std::vector<float> y0(n, 0.0f), y1(n, 0.0f);
                ops::bw120_e4_kernels_set_override(0);
                EXTENSA_ASSERT_MSG(dflash2_kernels::df2_nvfp4_gemv_f16in(w, d_x16, d_y0, B, stream, err), err.c_str());
                ops::bw120_e4_kernels_set_override(1);
                EXTENSA_ASSERT_MSG(dflash2_kernels::df2_nvfp4_gemv_f16in(w, d_x16, d_y1, B, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(y0.data(), d_y0, n * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(y1.data(), d_y1, n * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(std::memcmp(y0.data(), y1.data(), n * sizeof(float)) == 0,
                                   "E4.1b df2_nvfp4_gemv_f16in mismatch vs legacy");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 2. E4.1a: Chained DFlash2 early-PDL layer (conv_dyn -> qkv -> gate_up -> down)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t B = 8u, H = 2048u, G = 32u, Grps = H / G, I = 6144u, KV = 512u;
        ops::Nvfp4Matrix w_conv{}, w_q{}, w_kv{}, w_gate{}, w_up{}, w_down{};
        D::fill_nvfp4_mat(rng, 4u * Grps, H, arena, stream, w_conv);
        D::fill_nvfp4_mat(rng, H, H, arena, stream, w_q);
        D::fill_nvfp4_mat(rng, 2u * KV, H, arena, stream, w_kv);
        D::fill_nvfp4_mat(rng, I, H, arena, stream, w_gate);
        D::fill_nvfp4_mat(rng, I, H, arena, stream, w_up);
        D::fill_nvfp4_mat(rng, H, I, arena, stream, w_down);

        auto* d_xf32 = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(float), 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(uint16_t), 256));
        auto* d_base = static_cast<float*>(arena.alloc(4ull * H * sizeof(float), 256));
        auto* d_dyn = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 4u * Grps * sizeof(float), 256));
        auto* d_bh16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(uint16_t), 256));
        auto* d_q = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(float), 256));
        auto* d_kv = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 2u * KV * sizeof(float), 256));
        auto* d_mlph = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * I * sizeof(uint16_t), 256));
        auto* d_down = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(float), 256));

        std::vector<float> h_xf32(B * H), h_base(4u * H);
        std::vector<uint16_t> h_xf16(B * H);
        for (size_t i = 0; i < h_xf32.size(); ++i) {
            h_xf32[i] = udist(rng) * 0.4f;
            h_xf16[i] = ops::detail::f32_to_f16_scalar_rn(h_xf32[i]);
        }
        for (auto& v : h_base) v = udist(rng) * 0.25f;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_xf32, h_xf32.data(), h_xf32.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_xf16, h_xf16.data(), h_xf16.size() * sizeof(uint16_t), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_base, h_base.data(), h_base.size() * sizeof(float), stream, err), err.c_str());

        std::vector<float> q0(B * H), q1(B * H), kv0(B * 2u * KV), kv1(B * 2u * KV), dn0(B * H), dn1(B * H);
        for (int mode = 0; mode < 2; ++mode) {
            ops::bw120_e4_kernels_set_override(mode);
            EXTENSA_ASSERT_MSG(dflash2_kernels::df2_nvfp4_conv_dyn_f16in_f16out(
                w_conv, d_xf16, d_xf32, d_base, d_dyn, 4u * Grps, d_bh16, B, H, G, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::df2_nvfp4_qkv_fused_f16in(
                w_q, w_kv, d_bh16, d_q, d_kv, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::df2_nvfp4_gate_up_swiglu_f16in_f16out(
                w_gate, w_up, d_bh16, d_mlph, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(dflash2_kernels::df2_nvfp4_gemv_f16in(
                w_down, d_mlph, d_down, B, stream, err), err.c_str());
            auto& q_dst = mode ? q1 : q0;
            auto& kv_dst = mode ? kv1 : kv0;
            auto& dn_dst = mode ? dn1 : dn0;
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(q_dst.data(), d_q, q_dst.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(kv_dst.data(), d_kv, kv_dst.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(dn_dst.data(), d_down, dn_dst.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
        }
        EXTENSA_ASSERT_MSG(std::memcmp(q0.data(), q1.data(), q0.size() * sizeof(float)) == 0, "E4.1a qkv Q mismatch");
        EXTENSA_ASSERT_MSG(std::memcmp(kv0.data(), kv1.data(), kv0.size() * sizeof(float)) == 0, "E4.1a qkv KV mismatch");
        EXTENSA_ASSERT_MSG(std::memcmp(dn0.data(), dn1.data(), dn0.size() * sizeof(float)) == 0, "E4.1a MLP down mismatch");
    }

    // -------------------------------------------------------------------------
    // 3. E4.3a + E4.3b: 256-CTA router GEMV (B=5..8) + bitmask top8 & plan (B=1..8)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t E = 256u, H = 2048u;
        auto* d_rw = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(E) * H * sizeof(uint16_t), 256));
        auto* d_rx = static_cast<float*>(arena.alloc(8ull * H * sizeof(float), 256));
        auto* d_rlog0 = static_cast<float*>(arena.alloc(8ull * E * sizeof(float), 256));
        auto* d_rlog1 = static_cast<float*>(arena.alloc(8ull * E * sizeof(float), 256));
        std::vector<uint16_t> h_rw(E * H);
        std::vector<float> h_rx(8u * H);
        for (auto& v : h_rw) v = D::f32_to_bf16_rn(udist(rng) * 0.25f);
        for (auto& v : h_rx) v = udist(rng) * 0.75f;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rw, h_rw.data(), h_rw.size() * sizeof(uint16_t), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rx, h_rx.data(), h_rx.size() * sizeof(float), stream, err), err.c_str());

        for (uint32_t B = 5u; B <= 8u; ++B) {
            std::vector<float> l0(B * E), l1(B * E);
            ops::bw120_e4_kernels_set_override(0);
            EXTENSA_ASSERT_MSG(ops::router_gemv_bf16_bw120_batch(d_rw, d_rx, d_rlog0, B, stream, err), err.c_str());
            ops::bw120_e4_kernels_set_override(1);
            EXTENSA_ASSERT_MSG(ops::router_gemv_bf16_bw120_batch(d_rw, d_rx, d_rlog1, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(l0.data(), d_rlog0, l0.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(l1.data(), d_rlog1, l1.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(std::memcmp(l0.data(), l1.data(), l0.size() * sizeof(float)) == 0,
                               "E4.3a 256-CTA router_gemv_bf16_bw120_batch mismatch vs 128-CTA");
        }

        // E4.3b: router top-8 + plan across B=1,3,5,8 with ties, NaN, shared experts, partial misses, pack={false,true}.
        auto* d_e2s = static_cast<int32_t*>(arena.alloc(E * sizeof(int32_t), 256));
        auto* d_ids0 = static_cast<int32_t*>(arena.alloc(16ull * 8u * sizeof(int32_t), 256));
        auto* d_ids1 = static_cast<int32_t*>(arena.alloc(16ull * 8u * sizeof(int32_t), 256));
        auto* d_w0 = static_cast<float*>(arena.alloc(8ull * 8u * sizeof(float), 256));
        auto* d_w1 = static_cast<float*>(arena.alloc(8ull * 8u * sizeof(float), 256));
        auto* d_us0 = static_cast<const uint8_t**>(arena.alloc(64ull * sizeof(uint8_t*), 256));
        auto* d_us1 = static_cast<const uint8_t**>(arena.alloc(64ull * sizeof(uint8_t*), 256));
        auto* d_uo0 = static_cast<uint32_t*>(arena.alloc(64ull * sizeof(uint32_t), 256));
        auto* d_uo1 = static_cast<uint32_t*>(arena.alloc(64ull * sizeof(uint32_t), 256));
        auto* d_uc0 = static_cast<uint32_t*>(arena.alloc(64ull * sizeof(uint32_t), 256));
        auto* d_uc1 = static_cast<uint32_t*>(arena.alloc(64ull * sizeof(uint32_t), 256));
        auto* d_pt0 = static_cast<uint32_t*>(arena.alloc(64ull * sizeof(uint32_t), 256));
        auto* d_pt1 = static_cast<uint32_t*>(arena.alloc(64ull * sizeof(uint32_t), 256));
        auto* d_pw0 = static_cast<float*>(arena.alloc(64ull * sizeof(float), 256));
        auto* d_pw1 = static_cast<float*>(arena.alloc(64ull * sizeof(float), 256));
        auto* d_nu0 = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));
        auto* d_nu1 = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));

        std::vector<int32_t> h_e2s(E);
        for (uint32_t e = 0u; e < E; ++e) h_e2s[e] = (e % 7u == 0u) ? -1 : static_cast<int32_t>(e);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_e2s, h_e2s.data(), E * sizeof(int32_t), stream, err), err.c_str());

        std::vector<float> h_logits(8u * E);
        for (uint32_t b = 0u; b < 8u; ++b) {
            for (uint32_t e = 0u; e < E; ++e) h_logits[b * E + e] = udist(rng) * 3.0f - 1.0f;
            // Force exact ties, shared experts across all tokens, and a NaN entry.
            h_logits[b * E + 3u] = 4.25f;
            h_logits[b * E + 19u] = 4.25f;
            h_logits[b * E + 7u] = 5.0f;  // miss expert (slot == -1)
            h_logits[b * E + 42u] = std::numeric_limits<float>::quiet_NaN();
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_rlog0, h_logits.data(), h_logits.size() * sizeof(float), stream, err), err.c_str());
        const auto* fake_base = reinterpret_cast<const uint8_t*>(0x100000ull);
        constexpr uint64_t fake_stride = 4096ull;

        for (uint32_t B : {1u, 3u, 5u, 8u}) {
            for (bool pack : {false, true}) {
                EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_ids0, 16ull * 8u * sizeof(int32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_ids1, 16ull * 8u * sizeof(int32_t), stream, err), err.c_str());
                ops::bw120_e4_kernels_set_override(0);
                EXTENSA_ASSERT_MSG(dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_rlog0, d_ids0, d_w0, d_e2s, fake_base, fake_stride, B,
                    d_us0, d_uo0, d_uc0, d_pt0, d_pw0, d_nu0, stream, err, pack), err.c_str());
                ops::bw120_e4_kernels_set_override(1);
                EXTENSA_ASSERT_MSG(dflash2_kernels::moe_router_top8_and_plan_batch(
                    d_rlog0, d_ids1, d_w1, d_e2s, fake_base, fake_stride, B,
                    d_us1, d_uo1, d_uc1, d_pt1, d_pw1, d_nu1, stream, err, pack), err.c_str());

                uint32_t nu0 = 0u, nu1 = 0u;
                std::vector<int32_t> ids0(B * 16u), ids1(B * 16u);
                std::vector<float> w0(B * 8u), w1(B * 8u), pw0(B * 8u), pw1(B * 8u);
                std::vector<const uint8_t*> us0(64u), us1(64u);
                std::vector<uint32_t> uo0(64u), uo1(64u), uc0(64u), uc1(64u), pt0(B * 8u), pt1(B * 8u);
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(&nu0, d_nu0, sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(&nu1, d_nu1, sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ids0.data(), d_ids0, ids0.size() * sizeof(int32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(ids1.data(), d_ids1, ids1.size() * sizeof(int32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(w0.data(), d_w0, w0.size() * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(w1.data(), d_w1, w1.size() * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(us0.data(), d_us0, 64u * sizeof(uint8_t*), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(us1.data(), d_us1, 64u * sizeof(uint8_t*), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(uo0.data(), d_uo0, 64u * sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(uo1.data(), d_uo1, 64u * sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(uc0.data(), d_uc0, 64u * sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(uc1.data(), d_uc1, 64u * sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(pt0.data(), d_pt0, pt0.size() * sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(pt1.data(), d_pt1, pt1.size() * sizeof(uint32_t), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(pw0.data(), d_pw0, pw0.size() * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(pw1.data(), d_pw1, pw1.size() * sizeof(float), stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

                EXTENSA_ASSERT(nu0 == nu1 && nu0 > 0u);
                EXTENSA_ASSERT(std::memcmp(ids0.data(), ids1.data(), ids0.size() * sizeof(int32_t)) == 0);
                EXTENSA_ASSERT(std::memcmp(w0.data(), w1.data(), w0.size() * sizeof(float)) == 0);
                EXTENSA_ASSERT(std::memcmp(us0.data(), us1.data(), nu0 * sizeof(uint8_t*)) == 0);
                EXTENSA_ASSERT(std::memcmp(uo0.data(), uo1.data(), nu0 * sizeof(uint32_t)) == 0);
                EXTENSA_ASSERT(std::memcmp(uc0.data(), uc1.data(), nu0 * sizeof(uint32_t)) == 0);
                uint32_t tot_p = 0u;
                for (uint32_t u = 0u; u < nu0; ++u) tot_p += uc0[u];
                EXTENSA_ASSERT(tot_p > 0u && tot_p <= B * 8u);
                EXTENSA_ASSERT(std::memcmp(pt0.data(), pt1.data(), tot_p * sizeof(uint32_t)) == 0);
                EXTENSA_ASSERT(std::memcmp(pw0.data(), pw1.data(), tot_p * sizeof(float)) == 0);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. E4.2: Multi-layer forked aux-stream (ev_moe_join_) + fused_epilogue
    //          CUDA Graph capture + 5x replay with changing routes (E4=1 vs 0)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t B = 8u, H = 2048u, I = 512u, HC = 4u, kPoolE = 16u, kLayers = 8u;
        struct E4ExpertLayout {
            uint64_t gate_data_off{0}, gate_scale_off{0};
            uint64_t up_data_off{0}, up_scale_off{0};
            uint64_t down_data_off{0}, down_scale_off{0};
            uint64_t meta_off{0}, slot_bytes{0};
        } el{};
        {
            uint64_t off = 0ull;
            const uint64_t gu_d = static_cast<uint64_t>(I) * (H >> 1);
            const uint64_t gu_s = static_cast<uint64_t>(I) * (H >> 4);
            const uint64_t dn_d = static_cast<uint64_t>(H) * (I >> 1);
            const uint64_t dn_s = static_cast<uint64_t>(H) * (I >> 4);
            el.gate_data_off = off;  off = align_up(off + gu_d, 256);
            el.gate_scale_off = off; off = align_up(off + gu_s, 256);
            el.up_data_off = off;    off = align_up(off + gu_d, 256);
            el.up_scale_off = off;   off = align_up(off + gu_s, 256);
            el.down_data_off = off;  off = align_up(off + dn_d, 256);
            el.down_scale_off = off; off = align_up(off + dn_s, 256);
            el.meta_off = off;       off = align_up(off + 256ull, 256);
            el.slot_bytes = off;
        }
        auto* d_pool = static_cast<uint8_t*>(arena.alloc(static_cast<size_t>(kPoolE) * el.slot_bytes, 256));
        std::vector<uint8_t> h_pool(static_cast<size_t>(kPoolE) * el.slot_bytes, 0u);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> sc_dist(0x28, 0x48);
        for (uint32_t e = 0u; e < kPoolE; ++e) {
            uint8_t* sl = h_pool.data() + static_cast<size_t>(e) * el.slot_bytes;
            for (size_t i = 0; i < static_cast<size_t>(I) * (H >> 1); ++i) {
                sl[el.gate_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
                sl[el.up_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (size_t i = 0; i < static_cast<size_t>(H) * (I >> 1); ++i) {
                sl[el.down_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
            }
            for (size_t i = 0; i < static_cast<size_t>(I) * (H >> 4); ++i) {
                sl[el.gate_scale_off + i] = static_cast<uint8_t>(sc_dist(rng));
                sl[el.up_scale_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            for (size_t i = 0; i < static_cast<size_t>(H) * (I >> 4); ++i) {
                sl[el.down_scale_off + i] = static_cast<uint8_t>(sc_dist(rng));
            }
            auto* meta = reinterpret_cast<models::qwen4_moe::ExpertMeta*>(sl + el.meta_off);
            meta->gate_input_scale = 1.0f;
            meta->gate_weight_scale2 = 0.08f;
            meta->up_input_scale = 1.0f;
            meta->up_weight_scale2 = 0.08f;
            meta->down_input_scale = 1.0f;
            meta->down_weight_scale2 = 0.08f;
        }
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pool, h_pool.data(), h_pool.size(), stream, err), err.c_str());

        auto* d_x_f16 = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(uint16_t), 256));
        auto* d_inter = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * 8u * I * sizeof(float), 256));
        auto* d_R_init = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HC * H * sizeof(float), 256));
        auto* d_R_work = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HC * H * sizeof(float), 256));
        auto* d_xn = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HC * H * sizeof(float), 256));
        auto* d_sh_src = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(float), 256));
        auto* d_sh_out = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * H * sizeof(float), 256));
        auto* d_sh_gsrc = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * sizeof(float), 256));
        auto* d_sh_gate = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * sizeof(float), 256));
        auto* d_inj = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HC * sizeof(float), 256));
        auto* d_gamma = static_cast<float*>(arena.alloc(H * sizeof(float), 256));
        auto* d_ss = static_cast<float*>(arena.alloc(static_cast<size_t>(B) * HC * 128u * sizeof(float), 256));
        auto* d_ctr = static_cast<uint32_t*>(arena.alloc(64u, 256));
        auto* d_us = static_cast<const uint8_t**>(arena.alloc(64u * sizeof(uint8_t*), 256));
        auto* d_uo = static_cast<uint32_t*>(arena.alloc(64u * sizeof(uint32_t), 256));
        auto* d_uc = static_cast<uint32_t*>(arena.alloc(64u * sizeof(uint32_t), 256));
        auto* d_pt = static_cast<uint32_t*>(arena.alloc(64u * sizeof(uint32_t), 256));
        auto* d_pw = static_cast<float*>(arena.alloc(64u * sizeof(float), 256));
        auto* d_nu = static_cast<uint32_t*>(arena.alloc(sizeof(uint32_t), 256));

        std::vector<uint16_t> h_x16(B * H);
        std::vector<float> h_R(B * HC * H), h_sh(B * H), h_sg(B), h_inj(B * HC), h_gam(H, 1.0f);
        for (auto& v : h_x16) v = ops::detail::f32_to_f16_scalar_rn(udist(rng) * 0.4f);
        for (auto& v : h_R) v = udist(rng) * 0.5f;
        for (auto& v : h_sh) v = udist(rng) * 0.3f;
        for (auto& v : h_sg) v = udist(rng);
        for (auto& v : h_inj) v = udist(rng);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_x_f16, h_x16.data(), h_x16.size() * sizeof(uint16_t), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_R_init, h_R.data(), h_R.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_sh_src, h_sh.data(), h_sh.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_sh_gsrc, h_sg.data(), h_sg.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_inj, h_inj.data(), h_inj.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_gamma, h_gam.data(), h_gam.size() * sizeof(float), stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(d_ctr, 64u, stream, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());

        auto upload_route = [&](uint32_t step) {
            const uint32_t U = 8u + (step % 9u);  // 8..16 unique experts
            std::vector<const uint8_t*> us(U);
            std::vector<uint32_t> uo(U), uc(U), pt;
            std::vector<float> pw;
            uint32_t off = 0u;
            for (uint32_t u = 0u; u < U; ++u) {
                const uint32_t e = (u + step * 3u) % kPoolE;
                const uint32_t c = 1u + ((u + step) % 4u);
                us[u] = d_pool + static_cast<size_t>(e) * el.slot_bytes;
                uo[u] = off;
                uc[u] = c;
                for (uint32_t k = 0u; k < c; ++k) {
                    pt.push_back((u + k) % B);
                    pw.push_back(0.125f);
                }
                off += c;
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_us, us.data(), U * sizeof(uint8_t*), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_uo, uo.data(), U * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_uc, uc.data(), U * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pt, pt.data(), pt.size() * sizeof(uint32_t), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_pw, pw.data(), pw.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d_async(d_nu, &U, sizeof(uint32_t), stream, err), err.c_str());
        };

        auto capture_and_replay = [&](int e4_mode, std::vector<float>& out_R, std::vector<float>& out_xn) {
            ops::bw120_e4_kernels_set_override(e4_mode);
            void* exec = nullptr;
            EXTENSA_ASSERT_MSG(cuda_stream_begin_capture(stream, err), err.c_str());
            bool ok = true;
            for (uint32_t l = 0u; l < kLayers && ok; ++l) {
                ok = cuda_event_record(ev_fork, stream, err) &&
                     cuda_stream_wait_event(aux_stream, ev_fork, err) &&
                     cuda_copy_d2d_async(d_sh_out, d_sh_src, static_cast<size_t>(B) * H * sizeof(float), aux_stream, err) &&
                     cuda_copy_d2d_async(d_sh_gate, d_sh_gsrc, static_cast<size_t>(B) * sizeof(float), aux_stream, err) &&
                     cuda_event_record(ev_join, aux_stream, err);
                if (!ok) break;
                bool waited = false;
                ops::MoeDownFusedEpilogue epi{};
                epi.R_dev = d_R_work;
                epi.shared_out_dev = d_sh_out;
                epi.shared_gate_dev = d_sh_gate;
                epi.inject_dev = d_inj;
                epi.next_gamma_dev = d_gamma;
                epi.xn_out_dev = d_xn;
                epi.tile_ss_scratch_dev = d_ss;
                epi.retire_ctr_dev = d_ctr;
                epi.hc = HC;
                epi.eps = 1e-6f;
                epi.pre_down_wait_event = ev_join;
                epi.pre_down_event_waited = &waited;
                ok = ops::nvfp4_experts_batch_grouped_fused_epilogue(
                    d_us, d_uo, d_uc, 64u, d_pt, d_pw, nullptr, d_inter,
                    B, H, I, el.gate_data_off, el.gate_scale_off, el.up_data_off, el.up_scale_off,
                    el.down_data_off, el.down_scale_off, el.meta_off, epi, stream, err,
                    d_x_f16, /*x_f16_ready=*/true, d_nu);
                EXTENSA_ASSERT(ok && waited);
            }
            EXTENSA_ASSERT_MSG(cuda_stream_end_capture_instantiate(stream, exec, err), err.c_str());
            EXTENSA_ASSERT(ok && exec != nullptr);

            EXTENSA_ASSERT_MSG(cuda_copy_d2d_async(d_R_work, d_R_init, h_R.size() * sizeof(float), stream, err), err.c_str());
            for (uint32_t step = 0u; step < 5u; ++step) {
                upload_route(step);
                EXTENSA_ASSERT_MSG(cuda_graph_launch(exec, stream, err), err.c_str());
            }
            out_R.resize(h_R.size());
            out_xn.resize(h_R.size());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_R.data(), d_R_work, out_R.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h_async(out_xn.data(), d_xn, out_xn.size() * sizeof(float), stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
            cuda_graph_exec_destroy(exec);
        };

        std::vector<float> R0, xn0, R1, xn1;
        capture_and_replay(0, R0, xn0);
        capture_and_replay(1, R1, xn1);
        EXTENSA_ASSERT_MSG(std::memcmp(R0.data(), R1.data(), R0.size() * sizeof(float)) == 0,
                           "E4.2 forked-aux 8L graph replay R mismatch vs legacy");
        EXTENSA_ASSERT_MSG(std::memcmp(xn0.data(), xn1.data(), xn0.size() * sizeof(float)) == 0,
                           "E4.2 forked-aux 8L graph replay xn mismatch vs legacy");
    }

    std::printf("[PASS] test_e4_kernels_5090_gpu_parity (0-ULP bit-exact: E4.1 df2 256-CTA+earlyPDL, E4.2 forked-aux 8L graph 5x replay, E4.3 256-CTA router+bitmask plan)\n");
}

}  // namespace extensa::tests
