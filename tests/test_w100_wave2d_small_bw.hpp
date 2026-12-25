#pragma once

// Wave 2D (RTX 5060 Laptop / small Blackwell): PDL + multi-row BF16 router GEMV.
// CPU: dispatch policy (never on large Blackwell, never without PDL v2, env/override off switch, rows per CTA).
// GPU: the PDL kernel must be bit-identical to gemv_bf16_batch_block_kernel<B> for B = 2..8, both eagerly
// and inside a captured CUDA graph, and non-router shapes must keep the legacy kernel.

#include "extensa/ops/gemv.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace extensa::tests {

inline void test_w100_wave2d_small_bw_cpu() {
    using namespace extensa::ops;
    // 1. Router PDL gate (Phase 1)
    {
        const int saved = small_bw_router_pdl_get_override();
        small_bw_router_pdl_set_override(1);
        EXTENSA_ASSERT(small_bw_router_pdl_active(true, false));
        EXTENSA_ASSERT(!small_bw_router_pdl_active(true, true));    // RTX 5090 (>= 128 SMs): never
        EXTENSA_ASSERT(!small_bw_router_pdl_active(false, false));  // no PDL v2 (pre-sm_120 / EXTENSA_PDL=0): never
        small_bw_router_pdl_set_override(0);
        EXTENSA_ASSERT(!small_bw_router_pdl_active(true, false));   // EXTENSA_SMALL_BW_ROUTER_PDL=0 restores legacy
        small_bw_router_pdl_set_override(saved);
        for (uint32_t b = 1u; b <= 4u; ++b) EXTENSA_ASSERT(small_bw_router_rows_per_cta(b) == 1);
        for (uint32_t b = 5u; b <= 8u; ++b) EXTENSA_ASSERT(small_bw_router_rows_per_cta(b) == 2);
        static_assert(256u % 2u == 0u, "router rows must split evenly into 2-row CTAs");
    }
    // 2. Small-Blackwell HC Read opt gate (Phase 2)
    {
        const int saved = small_bw_hc_opt_get_override();
        small_bw_hc_opt_set_override(1);
        EXTENSA_ASSERT(small_bw_hc_opt_active(true, false, true));
        EXTENSA_ASSERT(!small_bw_hc_opt_active(true, true, true));    // RTX 5090: never
        EXTENSA_ASSERT(!small_bw_hc_opt_active(false, false, true));  // no PDL v2: never
        EXTENSA_ASSERT(!small_bw_hc_opt_active(true, false, false));  // non-Q6/FP8 (NVFP4/Q6_256): never
        small_bw_hc_opt_set_override(0);
        EXTENSA_ASSERT(!small_bw_hc_opt_active(true, false, true));   // off switch restores legacy
        small_bw_hc_opt_set_override(saved);
    }
    // 3. Small-Blackwell Shared MXFP8 opt gate (Phase 2)
    {
        const int saved = small_bw_shared_mxfp8_get_override();
        small_bw_shared_mxfp8_set_override(1);
        for (uint32_t b = 1u; b <= 8u; ++b) {
            EXTENSA_ASSERT(small_bw_shared_mxfp8_active(true, false, b, 512u, 2048u));
        }
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(true, true, 8u, 512u, 2048u));    // RTX 5090: never
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(false, false, 8u, 512u, 2048u));  // no PDL v2: never
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(true, false, 0u, 512u, 2048u));   // batch 0: never
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(true, false, 9u, 512u, 2048u));   // batch > 8: never
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(true, false, 8u, 1024u, 2048u));  // 4*inter > hidden: never
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(true, false, 8u, 512u, 2016u));   // hidden % 64 != 0: never
        small_bw_shared_mxfp8_set_override(0);
        EXTENSA_ASSERT(!small_bw_shared_mxfp8_active(true, false, 8u, 512u, 2048u));   // off switch restores legacy
        small_bw_shared_mxfp8_set_override(saved);
    }
    std::printf("[PASS] w100_wave2d_small_bw_cpu (router PDL + HC opt + shared MXFP8 gates: small-BW + PDL v2 only)\n");
}

namespace w100_wave2d_detail {

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_bits_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace w100_wave2d_detail

inline void test_w100_wave2d_router_pdl_gpu() {
    using namespace extensa::ops;
    using namespace w100_wave2d_detail;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("[SKIP] w100_wave2d_router_pdl_gpu (no CUDA device)\n");
        return;
    }
    constexpr uint32_t kRows = 256u, kCols = 2048u, kMaxB = 8u;
    uint32_t seed = 0x5060u;
    auto rnd = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<float>(seed & 0xFFFFFFu) / 16777216.0f - 0.5f;
    };
    std::vector<uint16_t> h_w(static_cast<size_t>(kRows) * kCols);
    std::vector<float> h_x(static_cast<size_t>(kMaxB) * kCols);
    for (auto& v : h_w) v = f32_to_bf16_bits(rnd() * 0.08f);
    for (auto& v : h_x) v = rnd() * 4.0f;

    uint16_t* d_w = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_w, h_w.size() * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_x, h_x.size() * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_y, static_cast<size_t>(kMaxB) * kRows * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t s = nullptr;
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);

    const int saved = small_bw_router_pdl_get_override();
    const bool pdl_path = pdl_v2_enabled() && !large_blackwell_decode();
    double max_ref_err = 0.0;
    for (uint32_t b = 2u; b <= kMaxB; ++b) {
        std::vector<float> legacy(static_cast<size_t>(b) * kRows), fast(legacy.size()), graphed(legacy.size());
        std::string err;
        small_bw_router_pdl_set_override(0);
        EXTENSA_ASSERT(cudaMemsetAsync(d_y, 0xFF, legacy.size() * 4u, s) == cudaSuccess);
        EXTENSA_ASSERT(gemv_bf16_batch(d_w, d_x, d_y, b, kRows, kCols, s, err));
        EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(legacy.data(), d_y, legacy.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);

        small_bw_router_pdl_set_override(1);
        EXTENSA_ASSERT(cudaMemsetAsync(d_y, 0xFF, legacy.size() * 4u, s) == cudaSuccess);
        EXTENSA_ASSERT(gemv_bf16_batch(d_w, d_x, d_y, b, kRows, kCols, s, err));
        EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(fast.data(), d_y, fast.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT_MSG(std::memcmp(legacy.data(), fast.data(), legacy.size() * 4u) == 0,
                           "PDL router logits must be bit-identical to gemv_bf16_batch_block_kernel");

        // CUDA graph capture + replay (decode graphs capture the router on large GPUs; keep the PDL path legal).
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        EXTENSA_ASSERT(cudaMemsetAsync(d_y, 0xFF, legacy.size() * 4u, s) == cudaSuccess);
        EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
        EXTENSA_ASSERT(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        EXTENSA_ASSERT(gemv_bf16_batch(d_w, d_x, d_y, b, kRows, kCols, s, err));
        EXTENSA_ASSERT(cudaStreamEndCapture(s, &graph) == cudaSuccess);
        EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        for (int rep = 0; rep < 3; ++rep) EXTENSA_ASSERT(cudaGraphLaunch(exec, s) == cudaSuccess);
        EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(graphed.data(), d_y, graphed.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(std::memcmp(legacy.data(), graphed.data(), legacy.size() * 4u) == 0);
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        // Sanity against a double-precision host reference.
        for (uint32_t t = 0u; t < b; ++t) {
            for (uint32_t r = 0u; r < kRows; ++r) {
                double ref = 0.0;
                for (uint32_t k = 0u; k < kCols; ++k) {
                    ref += static_cast<double>(bf16_bits_to_f32(h_w[static_cast<size_t>(r) * kCols + k])) *
                           static_cast<double>(h_x[static_cast<size_t>(t) * kCols + k]);
                }
                max_ref_err = std::max(max_ref_err, std::fabs(ref - static_cast<double>(fast[t * kRows + r])));
            }
        }
    }
    EXTENSA_ASSERT(max_ref_err < 1e-3);

    // Non-router shapes keep the legacy kernels (cols != 2048 or rows <= 32 split-K) under the override.
    {
        constexpr uint32_t kC2 = 1024u;
        std::vector<float> a(4u * kRows), c(4u * kRows);
        std::string err;
        for (int ov : {0, 1}) {
            small_bw_router_pdl_set_override(ov);
            EXTENSA_ASSERT(gemv_bf16_batch(d_w, d_x, d_y, 4u, kRows, kC2, s, err));
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(ov ? c.data() : a.data(), d_y, a.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        EXTENSA_ASSERT(std::memcmp(a.data(), c.data(), a.size() * 4u) == 0);
    }
    small_bw_router_pdl_set_override(saved);
    cudaStreamDestroy(s);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    std::printf("[PASS] w100_wave2d_router_pdl_gpu (B=2..8 bit-exact eager + graph replay, pdl_path=%d, "
                "max |ref err|=%.2e)\n", pdl_path ? 1 : 0, max_ref_err);
}

namespace w100_wave2d_detail {

inline double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
}

inline double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

}  // namespace w100_wave2d_detail

inline void test_w100_wave2d_hc_opt_gpu() {
    using namespace extensa::ops;
    using namespace w100_wave2d_detail;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("[SKIP] w100_wave2d_hc_opt_gpu (no CUDA device)\n");
        return;
    }
    constexpr uint32_t kLo = 256u, kCols = 8192u, kHidden = 2048u, kMaxB = 8u;
    constexpr size_t kDownBytes = static_cast<size_t>(kLo) * 8ull * 800ull;
    constexpr size_t kUpBytes = static_cast<size_t>(kCols) * kLo;

    uint32_t seed = 0x5061u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto rnd = [&]() { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f - 0.5f; };

    // Valid Q6_32 blocks (lo/hi nibbles + valid non-NaN FP8 E4M3 group scales 0x30..0x3C).
    std::vector<uint8_t> h_down_blk(kDownBytes);
    for (size_t row = 0; row < kLo; ++row) {
        for (size_t blk = 0; blk < 8; ++blk) {
            uint8_t* p = h_down_blk.data() + (row * 8 + blk) * 800;
            for (size_t i = 0; i < 768; ++i) p[i] = static_cast<uint8_t>(next_u32() & 0xFFu);
            for (size_t i = 0; i < 32; ++i) p[768 + i] = static_cast<uint8_t>(0x30u + (next_u32() & 0x0Fu));
        }
    }
    std::vector<float> h_down_sc(kLo), h_up_sc(kCols);
    for (auto& v : h_down_sc) v = 0.002f + std::fabs(rnd()) * 0.004f;
    for (auto& v : h_up_sc) v = 0.004f + std::fabs(rnd()) * 0.008f;

    // Valid FP8 E4M3 weights (exponents 0x20..0x48, signed, zero NaN/Inf).
    std::vector<uint8_t> h_up_w(kUpBytes);
    for (auto& b : h_up_w) {
        const uint8_t sign = static_cast<uint8_t>((next_u32() & 1u) << 7);
        const uint8_t mag = static_cast<uint8_t>(0x24u + (next_u32() % 28u));
        b = sign | mag;
    }
    std::vector<uint16_t> h_inj_w(4u * kCols);
    for (auto& v : h_inj_w) v = f32_to_bf16_bits(rnd() * 0.05f);
    std::vector<float> h_xn(static_cast<size_t>(kMaxB) * kCols);
    for (auto& v : h_xn) v = rnd() * 2.0f;

    uint8_t *d_dn_b = nullptr, *d_up_w = nullptr;
    float *d_dn_s = nullptr, *d_up_s = nullptr, *d_xn = nullptr, *d_part = nullptr;
    float *d_mix = nullptr, *d_inj_out = nullptr;
    uint16_t *d_inj_w = nullptr, *d_mix_f16 = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_dn_b, kDownBytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_dn_s, kLo * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_up_w, kUpBytes) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_up_s, kCols * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inj_w, h_inj_w.size() * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_xn, h_xn.size() * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_part, static_cast<size_t>(kMaxB) * 8u * kLo * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_mix, static_cast<size_t>(kMaxB) * kHidden * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_mix_f16, static_cast<size_t>(kMaxB) * kHidden * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inj_out, static_cast<size_t>(kMaxB) * 4u * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_dn_b, h_down_blk.data(), kDownBytes, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_dn_s, h_down_sc.data(), kLo * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_up_w, h_up_w.data(), kUpBytes, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_up_s, h_up_sc.data(), kCols * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);

    Q6Matrix wd{};
    wd.blocks = d_dn_b;
    wd.row_scales = d_dn_s;
    wd.rows = kLo;
    wd.cols = kCols;
    Fp8Matrix wu{};
    wu.data = d_up_w;
    wu.row_scales = d_up_s;
    wu.rows = kCols;
    wu.cols = kLo;

    cudaStream_t s = nullptr;
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);

    const int saved = small_bw_hc_opt_get_override();
    const bool opt_path = pdl_v2_enabled() && !large_blackwell_decode();
    double worst_mix_diff = 0.0, worst_mix_cos = 1.0, worst_inj_diff = 0.0;

    for (uint32_t b : {1u, 2u, 4u, 8u}) {
        for (bool use_inj : {false, true}) {
            std::vector<float> leg_mix(b * kHidden), opt_mix(b * kHidden), grp_mix(b * kHidden);
            std::vector<uint16_t> leg_f16(b * kHidden), opt_f16(b * kHidden), grp_f16(b * kHidden);
            std::vector<float> leg_inj(b * 4u, 0.0f), opt_inj(b * 4u, 0.0f), grp_inj(b * 4u, 0.0f);
            std::string err;

            small_bw_hc_opt_set_override(0);
            EXTENSA_ASSERT(cudaMemsetAsync(d_mix, 0xFF, leg_mix.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(d_inj_out, 0xFF, leg_inj.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(hc_read_fused_q6_fp8_batch(wd, wu, d_xn, d_part, d_mix, b, s, err,
                                                      use_inj ? d_inj_w : nullptr,
                                                      use_inj ? d_inj_out : nullptr, d_mix_f16));
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(leg_mix.data(), d_mix, leg_mix.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(leg_f16.data(), d_mix_f16, leg_f16.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            if (use_inj) EXTENSA_ASSERT(cudaMemcpy(leg_inj.data(), d_inj_out, leg_inj.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);

            small_bw_hc_opt_set_override(1);
            EXTENSA_ASSERT(cudaMemsetAsync(d_mix, 0xFF, opt_mix.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(d_inj_out, 0xFF, opt_inj.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(hc_read_fused_q6_fp8_batch(wd, wu, d_xn, d_part, d_mix, b, s, err,
                                                      use_inj ? d_inj_w : nullptr,
                                                      use_inj ? d_inj_out : nullptr, d_mix_f16));
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(opt_mix.data(), d_mix, opt_mix.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(opt_f16.data(), d_mix_f16, opt_f16.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            if (use_inj) EXTENSA_ASSERT(cudaMemcpy(opt_inj.data(), d_inj_out, opt_inj.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);

            worst_mix_diff = std::max(worst_mix_diff, max_abs_diff(leg_mix, opt_mix));
            worst_mix_cos = std::min(worst_mix_cos, cosine_sim(leg_mix, opt_mix));
            if (use_inj) worst_inj_diff = std::max(worst_inj_diff, max_abs_diff(leg_inj, opt_inj));

            // CUDA graph capture + 3x replay must be bit-identical to eager optimized output.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXTENSA_ASSERT(cudaMemsetAsync(d_mix, 0xFF, grp_mix.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(d_inj_out, 0xFF, grp_inj.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            EXTENSA_ASSERT(hc_read_fused_q6_fp8_batch(wd, wu, d_xn, d_part, d_mix, b, s, err,
                                                      use_inj ? d_inj_w : nullptr,
                                                      use_inj ? d_inj_out : nullptr, d_mix_f16));
            EXTENSA_ASSERT(cudaStreamEndCapture(s, &graph) == cudaSuccess);
            EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
            for (int rep = 0; rep < 3; ++rep) EXTENSA_ASSERT(cudaGraphLaunch(exec, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(grp_mix.data(), d_mix, grp_mix.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(grp_f16.data(), d_mix_f16, grp_f16.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(std::memcmp(opt_mix.data(), grp_mix.data(), opt_mix.size() * 4u) == 0);
            EXTENSA_ASSERT(std::memcmp(opt_f16.data(), grp_f16.data(), opt_f16.size() * 2u) == 0);
            if (use_inj) {
                EXTENSA_ASSERT(cudaMemcpy(grp_inj.data(), d_inj_out, grp_inj.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(std::memcmp(opt_inj.data(), grp_inj.data(), opt_inj.size() * 4u) == 0);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
    }
    EXTENSA_ASSERT(worst_mix_diff < 5e-3);
    EXTENSA_ASSERT(worst_mix_cos > 0.99999);
    EXTENSA_ASSERT(worst_inj_diff < 5e-4);

    // Also test hc_read_fused_q6_fp8_batch_with_residual (ResMode=1 PostAttn) for B=1 and B=8!
    double worst_res_diff = 0.0;
    {
        float *d_rin = nullptr, *d_rout = nullptr, *d_bout = nullptr, *d_inj_in = nullptr, *d_gam = nullptr;
        std::vector<float> h_rin(kMaxB * kCols), h_bout(kMaxB * kHidden), h_inj_in(kMaxB * 4u), h_gam(kHidden);
        for (auto& v : h_rin) v = rnd() * 1.5f;
        for (auto& v : h_bout) v = rnd() * 0.5f;
        for (auto& v : h_inj_in) v = rnd() * 2.0f;
        for (auto& v : h_gam) v = 0.8f + std::fabs(rnd()) * 0.4f;
        EXTENSA_ASSERT(cudaMalloc(&d_rin, h_rin.size() * 4u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_rout, h_rin.size() * 4u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_bout, h_bout.size() * 4u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj_in, h_inj_in.size() * 4u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gam, h_gam.size() * 4u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_rin, h_rin.data(), h_rin.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_bout, h_bout.data(), h_bout.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj_in, h_inj_in.data(), h_inj_in.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gam, h_gam.data(), h_gam.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);
        for (uint32_t b : {1u, 8u}) {
            std::vector<float> leg(b * kHidden), opt(b * kHidden);
            std::string err;
            for (int ov : {0, 1}) {
                small_bw_hc_opt_set_override(ov);
                EXTENSA_ASSERT(cudaMemsetAsync(d_mix, 0xFF, leg.size() * 4u, s) == cudaSuccess);
                EXTENSA_ASSERT(hc_read_fused_q6_fp8_batch_with_residual(
                    wd, wu, d_rin, d_rout, d_bout, d_inj_in, d_gam, 1e-6f, d_xn, d_part, d_mix, b, s, err,
                    d_inj_w, d_inj_out, d_mix_f16, /*res_mode=*/1));
                EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(ov ? opt.data() : leg.data(), d_mix, leg.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            }
            worst_res_diff = std::max(worst_res_diff, max_abs_diff(leg, opt));
        }
        cudaFree(d_rin);
        cudaFree(d_rout);
        cudaFree(d_bout);
        cudaFree(d_inj_in);
        cudaFree(d_gam);
    }
    EXTENSA_ASSERT(worst_res_diff < 1e-4);

    small_bw_hc_opt_set_override(saved);
    cudaStreamDestroy(s);
    cudaFree(d_dn_b);
    cudaFree(d_dn_s);
    cudaFree(d_up_w);
    cudaFree(d_up_s);
    cudaFree(d_inj_w);
    cudaFree(d_xn);
    cudaFree(d_part);
    cudaFree(d_mix);
    cudaFree(d_mix_f16);
    cudaFree(d_inj_out);
    std::printf("[PASS] w100_wave2d_hc_opt_gpu (B=1/2/4/8 inj=0/1 + with_residual + graph replay, opt_path=%d, "
                "max |mix|=%.2e cos=%.6f max |inj|=%.2e max |res|=%.2e)\n",
                opt_path ? 1 : 0, worst_mix_diff, worst_mix_cos, worst_inj_diff, worst_res_diff);
}

inline void test_w100_wave2d_shared_mxfp8_gpu() {
    using namespace extensa::ops;
    using namespace w100_wave2d_detail;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("[SKIP] w100_wave2d_shared_mxfp8_gpu (no CUDA device)\n");
        return;
    }
    constexpr uint32_t kInter = 512u, kHidden = 2048u, kMaxB = 10u;
    uint32_t seed = 0x5062u;
    auto next_u32 = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    auto rnd = [&]() { return static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f - 0.5f; };
    auto fill_fp8 = [&](std::vector<uint8_t>& v) {
        for (auto& b : v) {
            const uint8_t sign = static_cast<uint8_t>((next_u32() & 1u) << 7);
            const uint8_t mag = static_cast<uint8_t>(0x24u + (next_u32() % 28u));
            b = sign | mag;
        }
    };
    auto fill_ue8m0 = [&](std::vector<uint8_t>& v) {
        for (auto& s : v) s = static_cast<uint8_t>(120u + (next_u32() % 9u));  // 2^-7 .. 2^+1
    };

    std::vector<uint8_t> h_gw(kInter * kHidden), h_gs(kInter * (kHidden / 32u));
    std::vector<uint8_t> h_uw(kInter * kHidden), h_us(kInter * (kHidden / 32u));
    std::vector<uint8_t> h_dw(kHidden * kInter), h_ds(kHidden * (kInter / 32u));
    fill_fp8(h_gw); fill_ue8m0(h_gs);
    fill_fp8(h_uw); fill_ue8m0(h_us);
    fill_fp8(h_dw); fill_ue8m0(h_ds);

    std::vector<uint16_t> h_eg(kHidden);
    for (auto& v : h_eg) v = f32_to_bf16_bits(rnd() * 0.1f);
    std::vector<float> h_x(kMaxB * kHidden);
    for (auto& v : h_x) v = rnd() * 2.0f;

    uint8_t *d_gw = nullptr, *d_gs = nullptr, *d_uw = nullptr, *d_us = nullptr, *d_dw = nullptr, *d_ds = nullptr;
    uint16_t *d_eg = nullptr, *d_xf16 = nullptr, *d_inter = nullptr;
    float *d_x = nullptr, *d_out = nullptr, *d_gsc = nullptr;
    EXTENSA_ASSERT(cudaMalloc(&d_gw, h_gw.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_gs, h_gs.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_uw, h_uw.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_us, h_us.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_dw, h_dw.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_ds, h_ds.size()) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_eg, h_eg.size() * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_x, h_x.size() * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_xf16, h_x.size() * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_inter, kMaxB * kInter * 2u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_out, kMaxB * kHidden * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMalloc(&d_gsc, kMaxB * 4u) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_gw, h_gw.data(), h_gw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_gs, h_gs.data(), h_gs.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_us, h_us.data(), h_us.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_ds, h_ds.data(), h_ds.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_eg, h_eg.data(), h_eg.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4u, cudaMemcpyHostToDevice) == cudaSuccess);

    MxFp8Matrix wg{d_gw, d_gs, kInter, kHidden};
    MxFp8Matrix wu{d_uw, d_us, kInter, kHidden};
    MxFp8Matrix wd{d_dw, d_ds, kHidden, kInter};

    cudaStream_t s = nullptr;
    EXTENSA_ASSERT(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);

    const int saved = small_bw_shared_mxfp8_get_override();
    const bool opt_path = pdl_v2_enabled() && !large_blackwell_decode();
    double worst_out_diff = 0.0, worst_out_cos = 1.0, worst_gsc_diff = 0.0;

    double max_mag = 0.0;
    for (uint32_t b : {1u, 2u, 4u, 8u}) {
        for (bool xf16_ready : {false, true}) {
            std::vector<float> leg_out(b * kHidden), opt_out(b * kHidden), grp_out(b * kHidden);
            std::vector<float> leg_gsc(b), opt_gsc(b), grp_gsc(b);
            std::vector<uint16_t> opt_inter(b * kInter), grp_inter(b * kInter);
            std::string err;

            if (xf16_ready) {
                EXTENSA_ASSERT(convert_f32_to_f16(d_x, d_xf16, b * kHidden, s, err));
            }
            small_bw_shared_mxfp8_set_override(0);
            EXTENSA_ASSERT(cudaMemsetAsync(d_out, 0xFF, leg_out.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(d_gsc, 0xFF, b * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(shared_expert_fused_mxfp8_batch(wg, wu, wd, d_eg, d_x, d_xf16, d_inter, d_out, d_gsc, b, s, err, xf16_ready));
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(leg_out.data(), d_out, leg_out.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(leg_gsc.data(), d_gsc, b * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);

            small_bw_shared_mxfp8_set_override(1);
            EXTENSA_ASSERT(cudaMemsetAsync(d_out, 0xFF, opt_out.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(d_gsc, 0xFF, b * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(shared_expert_fused_mxfp8_batch(wg, wu, wd, d_eg, d_x, d_xf16, d_inter, d_out, d_gsc, b, s, err, xf16_ready));
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(opt_out.data(), d_out, opt_out.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(opt_gsc.data(), d_gsc, b * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(opt_inter.data(), d_inter, opt_inter.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);

            for (float v : leg_out) max_mag = std::max(max_mag, static_cast<double>(std::fabs(v)));
            worst_out_diff = std::max(worst_out_diff, max_abs_diff(leg_out, opt_out));
            worst_out_cos = std::min(worst_out_cos, cosine_sim(leg_out, opt_out));
            worst_gsc_diff = std::max(worst_gsc_diff, max_abs_diff(leg_gsc, opt_gsc));

            // CUDA graph capture + 3x replay must be bit-identical to eager optimized output.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXTENSA_ASSERT(cudaMemsetAsync(d_out, 0xFF, grp_out.size() * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(d_gsc, 0xFF, b * 4u, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            EXTENSA_ASSERT(shared_expert_fused_mxfp8_batch(wg, wu, wd, d_eg, d_x, d_xf16, d_inter, d_out, d_gsc, b, s, err, xf16_ready));
            EXTENSA_ASSERT(cudaStreamEndCapture(s, &graph) == cudaSuccess);
            EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
            for (int rep = 0; rep < 3; ++rep) EXTENSA_ASSERT(cudaGraphLaunch(exec, s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(grp_out.data(), d_out, grp_out.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(grp_gsc.data(), d_gsc, b * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(grp_inter.data(), d_inter, grp_inter.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(std::memcmp(opt_out.data(), grp_out.data(), opt_out.size() * 4u) == 0);
            EXTENSA_ASSERT(std::memcmp(opt_gsc.data(), grp_gsc.data(), b * 4u) == 0);
            EXTENSA_ASSERT(std::memcmp(opt_inter.data(), grp_inter.data(), opt_inter.size() * 2u) == 0);
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
    }
    const double rel_out = (max_mag > 0.0) ? (worst_out_diff / max_mag) : worst_out_diff;
    EXTENSA_ASSERT(rel_out < 1e-4);
    EXTENSA_ASSERT(worst_out_cos > 0.999999);
    EXTENSA_ASSERT(worst_gsc_diff < 1e-4);

    // Non-eligible batch (B=10 > 8) must keep the legacy path bit-identically.
    {
        std::vector<float> a(10u * kHidden), c(10u * kHidden);
        std::string err;
        for (int ov : {0, 1}) {
            small_bw_shared_mxfp8_set_override(ov);
            EXTENSA_ASSERT(shared_expert_fused_mxfp8_batch(wg, wu, wd, d_eg, d_x, d_xf16, d_inter, d_out, d_gsc, 10u, s, err, false));
            EXTENSA_ASSERT(cudaStreamSynchronize(s) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(ov ? c.data() : a.data(), d_out, a.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
        }
        EXTENSA_ASSERT(std::memcmp(a.data(), c.data(), a.size() * 4u) == 0);
    }

    small_bw_shared_mxfp8_set_override(saved);
    cudaStreamDestroy(s);
    cudaFree(d_gw);
    cudaFree(d_gs);
    cudaFree(d_uw);
    cudaFree(d_us);
    cudaFree(d_dw);
    cudaFree(d_ds);
    cudaFree(d_eg);
    cudaFree(d_x);
    cudaFree(d_xf16);
    cudaFree(d_inter);
    cudaFree(d_out);
    cudaFree(d_gsc);
    std::printf("[PASS] w100_wave2d_shared_mxfp8_gpu (B=1/2/4/8 x_f16_ready=0/1 + B=10 fallback + graph replay, "
                "opt_path=%d, rel=%.2e cos=%.7f max |gsc|=%.2e)\n",
                opt_path ? 1 : 0, rel_out, worst_out_cos, worst_gsc_diff);
}

}  // namespace extensa::tests
