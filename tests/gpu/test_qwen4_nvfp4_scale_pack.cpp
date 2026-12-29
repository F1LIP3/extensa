#include "../support/scoped_env.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/shape.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/gemv.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace extensa::ops {
void set_moe_stream8_override(int mode);
}

#include "../support/nvfp4_scale_fixture.hpp"

namespace extensa::tests::nvfp4_scale {

bool test_nvfp4_packed_scale_gpu_parity() {
    std::printf("[nvfp4_scale] 3. GPU SC6 parity (topk, stream8, f16_tc, f16_tc_n32, fp4_tc, f32_tc) + stream8 microbench...\n");
    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "FAIL: query_device_info: %s\n", err.c_str());
        return false;
    }
    // SC6 scale slots are only selected for cc >= 7 (config.cpp), so the legacy sm_61
    // fallback kernels do not implement the SC6 layout.
    if (dev.cc_major < 7) {
        std::printf("[SKIP] nvfp4 packed-scale GPU parity (cc %d.%d < 7: SC6 disabled on pre-Volta)\n",
                    dev.cc_major, dev.cc_minor);
        return true;
    }

    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const auto u8l = make_synth_layout(H, I, false);
    const auto sc6l = make_synth_layout(H, I, true);
    constexpr uint32_t kU = 16u;  // ~28 MiB legacy + ~27 MiB SC6 = ~55 MiB total VRAM (<150 MiB!)

    VramArena v_u8, v_sc6, v_work;
    if (!v_u8.init(kU * u8l.slot_bytes, err) ||
        !v_sc6.init(kU * sc6l.slot_bytes, err) ||
        !v_work.init(32ull << 20, err)) {
        std::fprintf(stderr, "FAIL: VramArena init: %s\n", err.c_str());
        return false;
    }

    std::vector<uint8_t> h_u8(static_cast<size_t>(u8l.slot_bytes));
    std::vector<uint8_t> h_sc6(static_cast<size_t>(sc6l.slot_bytes));
    std::vector<const uint8_t*> d_u8_ptrs(kU), d_sc6_ptrs(kU);
    for (uint32_t u = 0; u < kU; ++u) {
        // Mix normal-only and subnormal-containing experts (all span <= 63).
        const uint8_t lo = (u % 4u == 1u) ? 0x02u : 0x22u;
        const uint8_t hi = static_cast<uint8_t>(lo + 58u);
        fill_synth_legacy_slot(h_u8.data(), u8l, 2000u + u, lo, hi, false);
        std::unique_ptr<uint8_t[]> dummy;
        if (!convert_legacy_to_packed_slot(h_u8.data(), u8l, h_sc6.data(), sc6l, dummy)) {
            std::fprintf(stderr, "FAIL: GPU test expert %u did not pack SC6\n", u);
            return false;
        }
        uint8_t* du = static_cast<uint8_t*>(v_u8.alloc(u8l.slot_bytes, 256));
        uint8_t* ds = static_cast<uint8_t*>(v_sc6.alloc(sc6l.slot_bytes, 256));
        if (!cuda_copy_h2d(du, h_u8.data(), u8l.slot_bytes, err) ||
            !cuda_copy_h2d(ds, h_sc6.data(), sc6l.slot_bytes, err)) {
            std::fprintf(stderr, "FAIL: H2D expert upload: %s\n", err.c_str());
            return false;
        }
        d_u8_ptrs[u] = du;
        d_sc6_ptrs[u] = ds;
    }

    void* stream = nullptr;
    if (!cuda_stream_create(stream, err)) {
        std::fprintf(stderr, "FAIL: stream create: %s\n", err.c_str());
        return false;
    }

    constexpr uint32_t kMaxB = 128u;
    constexpr uint32_t kMaxPairs = 128u * 8u;
    auto* d_ptrs_u8  = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_ptrs_sc6 = static_cast<const uint8_t**>(v_work.alloc(kU * sizeof(const uint8_t*), 256));
    auto* d_uoff     = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ucnt     = static_cast<uint32_t*>(v_work.alloc(kU * sizeof(uint32_t), 256));
    auto* d_ptok     = static_cast<uint32_t*>(v_work.alloc(kMaxPairs * sizeof(uint32_t), 256));
    auto* d_pw       = static_cast<float*>(v_work.alloc(kMaxPairs * sizeof(float), 256));
    auto* d_x        = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xf16     = static_cast<uint16_t*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(uint16_t), 256));
    auto* d_inter    = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxPairs) * I * sizeof(float), 256));
    auto* d_out_u8   = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_out_sc6  = static_cast<float*>(v_work.alloc(static_cast<uint64_t>(kMaxB) * H * sizeof(float), 256));
    auto* d_xfp4     = static_cast<uint8_t*>(v_work.alloc(4ull << 20, 256));
    auto* d_ifp4     = static_cast<uint8_t*>(v_work.alloc(4ull << 20, 256));

    if (!cuda_copy_h2d(d_ptrs_u8, d_u8_ptrs.data(), kU * sizeof(const uint8_t*), err) ||
        !cuda_copy_h2d(d_ptrs_sc6, d_sc6_ptrs.data(), kU * sizeof(const uint8_t*), err)) {
        cuda_stream_destroy(stream);
        return false;
    }

    std::vector<float> h_x(static_cast<size_t>(kMaxB) * H);
    std::mt19937 rng(999u);
    std::uniform_real_distribution<float> dist(-1.2f, 1.2f);
    for (float& v : h_x) v = dist(rng);
    if (!cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err)) {
        cuda_stream_destroy(stream);
        return false;
    }

    auto check_gpu_diff = [&](uint32_t B, const char* label, float tol) -> bool {
        std::vector<float> hu(static_cast<size_t>(B) * H), hs(static_cast<size_t>(B) * H);
        if (!cuda_stream_sync(stream, err) ||
            !cuda_copy_d2h(hu.data(), d_out_u8, hu.size() * sizeof(float), err) ||
            !cuda_copy_d2h(hs.data(), d_out_sc6, hs.size() * sizeof(float), err)) {
            std::fprintf(stderr, "FAIL: D2H %s: %s\n", label, err.c_str());
            return false;
        }
        float md = 0.0f, mrel = 0.0f;
        for (size_t i = 0; i < hu.size(); ++i) {
            const float d = std::fabs(hu[i] - hs[i]);
            md = std::max(md, d);
            mrel = std::max(mrel, d / std::max(1.0f, std::fabs(hu[i])));
        }
        std::printf("  GPU %-28s max_abs = %.3e  max_rel = %.3e (tol=%.1e)\n", label, md, mrel, tol);
        const bool ok = (tol == 0.0f) ? (md == 0.0f) : (md <= std::max(tol, 5e-4f) || mrel <= 1e-4f);
        if (!ok) {
            std::fprintf(stderr, "FAIL: GPU %s diff=%.3e rel=%.3e > %.1e\n", label, md, mrel, tol);
            return false;
        }
        return true;
    };

    // 3a. nvfp4_experts_topk
    {
        const float h_w[8] = {0.20f, 0.15f, 0.14f, 0.12f, 0.11f, 0.10f, 0.09f, 0.09f};
        if (!cuda_copy_h2d(d_pw, h_w, sizeof(h_w), err)) { cuda_stream_destroy(stream); return false; }
        if (!ops::nvfp4_experts_topk(d_ptrs_u8, d_pw, d_x, d_inter, d_out_u8, 8u, H, I,
                                     u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                     u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err) ||
            !ops::nvfp4_experts_topk(d_ptrs_sc6, d_pw, d_x, d_inter, d_out_sc6, 8u, H, I,
                                     sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                     sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err) ||
            !check_gpu_diff(1u, "topk(B=1,K=8)", 0.0f)) {
            cuda_stream_destroy(stream);
            return false;
        }
    }

    auto upload_routing = [&](uint32_t B, uint32_t U, uint32_t cnt_per_u) -> uint32_t {
        std::vector<uint32_t> off(U), cnt(U, cnt_per_u), ptok;
        std::vector<float> pw;
        for (uint32_t u = 0; u < U; ++u) {
            off[u] = static_cast<uint32_t>(ptok.size());
            for (uint32_t k = 0; k < cnt_per_u; ++k) {
                ptok.push_back((u + k) % B);
                pw.push_back(0.125f);
            }
        }
        (void) cuda_copy_h2d(d_uoff, off.data(), U * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_ucnt, cnt.data(), U * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_ptok, ptok.data(), ptok.size() * sizeof(uint32_t), err);
        (void) cuda_copy_h2d(d_pw, pw.data(), pw.size() * sizeof(float), err);
        return static_cast<uint32_t>(ptok.size());
    };

    // 3b. stream8 DownPar=4 parity
    {
        ops::set_moe_stream8_override(1);
        const uint32_t B = 8u;
        (void) upload_routing(B, 14u, 4u);
        if (!ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                              d_x, d_inter, d_out_u8, B, H, I,
                                              u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                              u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                              true, d_xf16, false) ||
            !ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 14u, d_ptok, d_pw,
                                              d_x, d_inter, d_out_sc6, B, H, I,
                                              sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                              sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                              true, d_xf16, true)) {
            std::fprintf(stderr, "FAIL: stream8 launch: %s\n", err.c_str());
            ops::set_moe_stream8_override(-1);
            cuda_stream_destroy(stream);
            return false;
        }
        if (!check_gpu_diff(B, "stream8(DownPar=4)", 0.0f)) {
            ops::set_moe_stream8_override(-1);
            cuda_stream_destroy(stream);
            return false;
        }
        ops::set_moe_stream8_override(-1);
    }

    // 3c. f16_tc (stream8=0, B=4) + f16_tc_n32 (B=64) + f32_tc (x_f16=null, B=4)
    {
        ops::set_moe_stream8_override(0);
        (void) upload_routing(4u, 8u, 4u);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 4u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                true, d_xf16, false);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 4u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                true, d_xf16, true);
        if (!check_gpu_diff(4u, "f16_tc(B=4,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // f32_tc (x_f16 = nullptr)
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 4u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err, true, nullptr);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 4u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err, true, nullptr);
        if (!check_gpu_diff(4u, "f32_tc(B=4,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // f16_tc_n32 (B=64)
        (void) upload_routing(64u, 8u, 32u);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_u8, 64u, H, I,
                                                u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                true, d_xf16, false);
        (void) ops::nvfp4_experts_batch_grouped(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                d_x, d_inter, d_out_sc6, 64u, H, I,
                                                sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                true, d_xf16, true);
        if (!check_gpu_diff(64u, "f16_tc_n32(B=64,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

        // fp4_tc opt on Blackwell
        if (ops::prefill_fp4_tc_enabled()) {
            const uint32_t pairs_n64 = upload_routing(64u, 8u, 64u);
            (void) ops::nvfp4_experts_batch_grouped_opt(d_ptrs_u8, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                        d_x, d_out_u8, 64u, H, I,
                                                        u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                        u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                        true, 0.0f, 0.0f, d_xfp4, false, d_ifp4, pairs_n64);
            (void) ops::nvfp4_experts_batch_grouped_opt(d_ptrs_sc6, d_uoff, d_ucnt, 8u, d_ptok, d_pw,
                                                        d_x, d_out_sc6, 64u, H, I,
                                                        sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                        sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                        true, 0.0f, 0.0f, d_xfp4, true, d_ifp4, pairs_n64);
            if (!check_gpu_diff(64u, "fp4_opt(B=64,U=8)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }

            const uint32_t pairs_n128 = upload_routing(128u, 4u, 128u);
            (void) ops::nvfp4_experts_batch_grouped_opt(d_ptrs_u8, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                                                        d_x, d_out_u8, 128u, H, I,
                                                        u8l.g_data_off, u8l.g_scale_off, u8l.u_data_off, u8l.u_scale_off,
                                                        u8l.d_data_off, u8l.d_scale_off, u8l.meta_off, stream, err,
                                                        true, 0.0f, 0.0f, d_xfp4, false, d_ifp4, pairs_n128);
            (void) ops::nvfp4_experts_batch_grouped_opt(d_ptrs_sc6, d_uoff, d_ucnt, 4u, d_ptok, d_pw,
                                                        d_x, d_out_sc6, 128u, H, I,
                                                        sc6l.g_data_off, sc6l.g_scale_off, sc6l.u_data_off, sc6l.u_scale_off,
                                                        sc6l.d_data_off, sc6l.d_scale_off, sc6l.meta_off, stream, err,
                                                        true, 0.0f, 0.0f, d_xfp4, true, d_ifp4, pairs_n128);
            if (!check_gpu_diff(128u, "fp4_opt(B=128,U=4)", 1e-4f)) { ops::set_moe_stream8_override(-1); cuda_stream_destroy(stream); return false; }
        }
        ops::set_moe_stream8_override(-1);
    }

    // 3d. Live RTX 5060 microbench of stream8 (U=8, 16; B=1, 8) comparing legacy vs SC6 at DownPar=4!
    {
        ops::set_moe_stream8_override(1);
        void *ev0 = nullptr, *ev1 = nullptr;
        (void) cuda_event_create(ev0, err);
        (void) cuda_event_create(ev1, err);
        for (uint32_t U : {8u, 16u}) {
            const uint32_t B = (U == 8u) ? 1u : 8u;
            const uint32_t cnt_u = (U == 8u) ? 1u : 4u;
            (void) upload_routing(B, U, cnt_u);
            auto bench = [&](const char* label, bool sc6) {
                const auto& l = sc6 ? sc6l : u8l;
                const uint8_t* const* dp = sc6 ? d_ptrs_sc6 : d_ptrs_u8;
                for (int w = 0; w < 20; ++w) {
                    (void) ops::nvfp4_experts_batch_grouped(dp, d_uoff, d_ucnt, U, d_ptok, d_pw,
                                                            d_x, d_inter, d_out_sc6, B, H, I,
                                                            l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                                            l.d_data_off, l.d_scale_off, l.meta_off, stream, err,
                                                            true, d_xf16, true);
                }
                constexpr int kIters = 200;
                (void) cuda_event_record(ev0, stream, err);
                for (int it = 0; it < kIters; ++it) {
                    (void) ops::nvfp4_experts_batch_grouped(dp, d_uoff, d_ucnt, U, d_ptok, d_pw,
                                                            d_x, d_inter, d_out_sc6, B, H, I,
                                                            l.g_data_off, l.g_scale_off, l.u_data_off, l.u_scale_off,
                                                            l.d_data_off, l.d_scale_off, l.meta_off, stream, err,
                                                            true, d_xf16, true);
                }
                (void) cuda_event_record(ev1, stream, err);
                (void) cuda_event_sync(ev1, err);
                const float ms = cuda_event_elapsed_ms(ev0, ev1) / static_cast<float>(kIters);
                const double bw_gbs = (static_cast<double>(U) * static_cast<double>(l.slot_bytes)) / (ms * 1e6);
                std::printf("  [gpu-bench U=%2u B=%u] %-24s: %.4f ms/call (%.1f GB/s)\n", U, B, label, ms, bw_gbs);
            };
            bench("u8  DownPar=4", false);
            bench("sc6 DownPar=4", true);
        }
        cuda_event_destroy(ev0);
        cuda_event_destroy(ev1);
        ops::set_moe_stream8_override(-1);
    }

    cuda_stream_destroy(stream);
    return true;
}

}  // namespace extensa::tests::nvfp4_scale
