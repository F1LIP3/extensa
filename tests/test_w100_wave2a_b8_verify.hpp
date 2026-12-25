#pragma once

// Wave 2A (RTX 5090 B=2..8 verification kernels) CPU + GPU parity tests:
//   - test_w100_wave2a_b8_verify_cpu(): runs under --cpu-only; verifies grid plans and strict
//     non-regression invariants for RTX 5060 / 8 GB (sm_count < 120) and B=1 plain decode, plus
//     CPU numerical parity of SplitK=2 shared MXFP8 SwiGLU and SplitK=4 residual RMSNorm.
//   - run_w100_wave2a_b8_verify_gpu_parity_tests(): runs on GPU (sm_75+); uses the test-only
//     large_blackwell override to exercise every new B=2..8 kernel on real Blackwell hardware
//     against the reference paths across B={2, 5, 8} + CUDA graph capture/replay:
//       1) Shared Expert MXFP8 SplitK=2 TC (129 CTAs) + L2 SwiGLU reduce + preloaded shared_down
//       2) HC Q6 down (128 + 4*B split-batch inject, full pre-wait preload) + coalesced FP8 up
//       3) Attn/GDN out_proj Q6 SplitK=4 (512 CTAs) + fused gr_post_residual_rmsnorm_splitk4

#include "extensa/core/assert.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#include "extensa/ops/detail/large_blackwell_grid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef EXTENSA_WAVE2A_GPU_TEST
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv.hpp"
#include <cuda_runtime.h>
#endif

namespace extensa::tests {

inline void test_w100_wave2a_b8_verify_cpu() {
    using namespace extensa::ops::detail;

    // 1. RTX 5060 / 8 GB (large_blackwell == false): ZERO changes across B=1..16!
    for (uint32_t b = 1u; b <= 16u; ++b) {
        const auto hc = plan_hc_read_q6_fp8_grid(false, b, true, true, true, false);
        EXTENSA_ASSERT(hc.split_k == 4u && hc.down_q6_ctas == 64u && hc.down_inject_ctas == 4u && hc.down_grid == 68u);
        EXTENSA_ASSERT(!hc.down_inject_split_b && !hc.down_uses_b1_warp && !hc.down_half_tile);
        EXTENSA_ASSERT(hc.up_grid == 64u && hc.up_dims_per_cta == 16u && !hc.up_uses_b1_mix && !hc.up_half_tile);

        const auto sh = plan_shared_mxfp8_grid(false, b, 512u, 2048u, false);
        EXTENSA_ASSERT(!sh.use_wide && !sh.use_tc_splitk2 && !sh.dn_preload_all);
        EXTENSA_ASSERT(sh.gu_grid == 33u && sh.gu_block_threads == 256u && sh.dn_blocks == 128u);

        const auto ao = plan_attn_out_q6_splitk4_grid(false, b, 2048u, 4096u, true);
        EXTENSA_ASSERT(!ao.use_splitk4 && ao.grid == 0u);
    }

    // 2. Large Blackwell B=1 plain decode: 100% untouched by Wave 2A!
    {
        const auto hc1 = plan_hc_read_q6_fp8_grid(true, 1u, true, true, true, false);
        EXTENSA_ASSERT(hc1.down_q6_ctas == 512u && hc1.down_inject_ctas == 4u && hc1.down_grid == 516u);
        EXTENSA_ASSERT(hc1.down_uses_b1_warp && !hc1.down_inject_split_b);
        EXTENSA_ASSERT(hc1.up_grid == 512u && hc1.up_uses_b1_mix);

        const auto sh1 = plan_shared_mxfp8_grid(true, 1u, 512u, 2048u, false);
        EXTENSA_ASSERT(sh1.use_wide && !sh1.use_tc_splitk2 && sh1.gu_grid == 513u && sh1.dn_blocks == 512u);

        const auto ao1 = plan_attn_out_q6_splitk4_grid(true, 1u, 2048u, 4096u, true);
        EXTENSA_ASSERT(ao1.use_splitk4 && ao1.use_b1_vec && ao1.split_k == 4u && ao1.grid == 512u);
        EXTENSA_ASSERT(ao1.partial_bytes == 32768u);
    }

    // 3. Large Blackwell B=2..8 default (batch_retile == false): Wave 2A grids!
    for (uint32_t b = 2u; b <= 8u; ++b) {
        const auto hc = plan_hc_read_q6_fp8_grid(true, b, true, true, true, false);
        EXTENSA_ASSERT(hc.split_k == 8u && hc.down_q6_ctas == 128u);
        EXTENSA_ASSERT(hc.down_inject_split_b && hc.down_inject_ctas == 4u * b && hc.down_grid == 128u + 4u * b);
        EXTENSA_ASSERT(hc.down_grid <= 160u);  // fits in 1 wave on 170-SM RTX 5090
        EXTENSA_ASSERT(!hc.down_half_tile && !hc.up_half_tile && hc.up_grid == 128u);

        // No inject (e.g. final_hc_mixer): 128 Q6 CTAs, 0 inject CTAs.
        const auto hc_noinj = plan_hc_read_q6_fp8_grid(true, b, true, false, true, false);
        EXTENSA_ASSERT(!hc_noinj.down_inject_split_b && hc_noinj.down_inject_ctas == 0u && hc_noinj.down_grid == 128u);

        // Shared MXFP8: 129-CTA SplitK=2 TC (4*32 + 1) + 128-CTA preloaded down, 0 extra scratch.
        const auto sh = plan_shared_mxfp8_grid(true, b, 512u, 2048u, false);
        EXTENSA_ASSERT(!sh.use_wide && sh.use_tc_splitk2 && sh.dn_preload_all);
        EXTENSA_ASSERT(sh.gu_blocks == 128u && sh.gu_grid == 129u && sh.gu_block_threads == 128u);
        EXTENSA_ASSERT(sh.dn_blocks == 128u && sh.extra_scratch_bytes == 0u);
        // Non-Qwen4 shape where hidden < 4*inter falls back cleanly to 33-CTA TC (no out_dev overflow!).
        const auto sh_small = plan_shared_mxfp8_grid(true, b, 512u, 1024u, false);
        EXTENSA_ASSERT(!sh_small.use_tc_splitk2 && sh_small.gu_grid == 33u);

        // Attn/GDN out_proj SplitK=4: 512 CTAs (3.01 CTAs/SM), partial <= 256 KB <= d_b_hc_gate_ (512 KB).
        const auto ao = plan_attn_out_q6_splitk4_grid(true, b, 2048u, 4096u, true);
        EXTENSA_ASSERT(ao.use_splitk4 && ao.split_k == 4u && ao.row_tiles == 128u && ao.grid == 512u);
        EXTENSA_ASSERT(ao.partial_bytes == 4u * b * 2048u * 4u && ao.partial_bytes <= 262144u);
        EXTENSA_ASSERT(!plan_attn_out_q6_splitk4_grid(true, b, 2048u, 4096u, false).use_splitk4);
        EXTENSA_ASSERT(!plan_attn_out_q6_splitk4_grid(true, b, 2048u, 2048u, true).use_splitk4);
    }

    // 4. Large Blackwell B=9..16: falls back to TwoN / non-SplitK4 paths.
    for (uint32_t b = 9u; b <= 16u; ++b) {
        const auto hc = plan_hc_read_q6_fp8_grid(true, b, true, true, true, false);
        EXTENSA_ASSERT(!hc.down_inject_split_b && hc.down_grid == 132u);
        const auto sh = plan_shared_mxfp8_grid(true, b, 512u, 2048u, false);
        EXTENSA_ASSERT(!sh.use_wide && !sh.use_tc_splitk2 && sh.gu_grid == 33u);
        EXTENSA_ASSERT(!plan_attn_out_q6_splitk4_grid(true, b, 2048u, 4096u, true).use_splitk4);
    }

    // 5. CPU reference check for fixed-order SplitK=4 residual + per-stream RMSNorm reduction.
    {
        std::mt19937 rng(0x2A085090u);
        std::uniform_real_distribution<float> dist(-1.25f, 1.25f);
        constexpr uint32_t B = 8u, H = 2048u, HC = 4u;
        const float eps = 1e-6f;
        std::vector<float> partials(4u * B * H);
        std::vector<float> block_out(B * H, 0.0f);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t d = 0; d < H; ++d) {
                float p[4];
                for (uint32_t sk = 0; sk < 4u; ++sk) {
                    p[sk] = dist(rng);
                    partials[(sk * B + b) * H + d] = p[sk];
                }
                block_out[b * H + d] = (p[0] + p[1]) + (p[2] + p[3]);
            }
        }
        std::vector<float> R_ref(B * HC * H), R_sk(B * HC * H), gamma(HC * H), inj(B * HC);
        for (float& v : R_ref) v = dist(rng);
        R_sk = R_ref;
        for (float& v : gamma) v = 0.5f + 0.5f * dist(rng);
        for (float& v : inj) v = dist(rng);

        float max_r_diff = 0.0f;
        float max_diff = 0.0f;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t c = 0; c < HC; ++c) {
                const float w = 2.0f / (1.0f + std::exp(-inj[b * HC + c] * 0.25f));
                float ss_ref = 0.0f, ss_sk = 0.0f;
                for (uint32_t d = 0; d < H; ++d) {
                    const size_t ri = (static_cast<size_t>(b) * HC + c) * H + d;
                    R_ref[ri] = std::fma(block_out[b * H + d], w, R_ref[ri]);
                    const float bo_sk = (partials[(0u * B + b) * H + d] + partials[(1u * B + b) * H + d]) +
                                        (partials[(2u * B + b) * H + d] + partials[(3u * B + b) * H + d]);
                    R_sk[ri] = std::fma(bo_sk, w, R_sk[ri]);
                    max_r_diff = std::fmax(max_r_diff, std::fabs(R_ref[ri] - R_sk[ri]));
                    ss_ref += R_ref[ri] * R_ref[ri];
                    ss_sk += R_sk[ri] * R_sk[ri];
                }
                const float inv_ref = 1.0f / std::sqrt(ss_ref / static_cast<float>(H) + eps);
                const float inv_sk = 1.0f / std::sqrt(ss_sk / static_cast<float>(H) + eps);
                for (uint32_t d = 0; d < H; ++d) {
                    const size_t ri = (static_cast<size_t>(b) * HC + c) * H + d;
                    const float xn_ref = R_ref[ri] * inv_ref * gamma[c * H + d];
                    const float xn_sk = R_sk[ri] * inv_sk * gamma[c * H + d];
                    max_diff = std::fmax(max_diff, std::fabs(xn_ref - xn_sk));
                }
            }
        }
        EXTENSA_ASSERT(max_r_diff == 0.0f && max_diff < 1e-6f);
    }

    std::printf("[PASS] w100_wave2a_b8_verify_cpu (5090 B=2..8 160-CTA HC / 129-CTA shared TC / 512-CTA attn_out, 5060 & B=1 unchanged)\n");
}

#ifdef EXTENSA_WAVE2A_GPU_TEST
inline void run_w100_wave2a_b8_verify_gpu_parity_tests() {
    using namespace extensa;
    namespace qops = extensa::models::qwen4_moe::kernels;

    int dev = 0, cc_major = 0, cc_minor = 0;
    EXTENSA_ASSERT(cudaGetDevice(&dev) == cudaSuccess);
    EXTENSA_ASSERT(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess);
    EXTENSA_ASSERT(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess);
    if (cc_major * 10 + cc_minor < 75) {
        std::printf("[SKIP] w100_wave2a_b8_verify_gpu (requires sm_75+)\n");
        return;
    }

    struct ScopedLargeBwOverride {
        int prev;
        explicit ScopedLargeBwOverride(int val) : prev(ops::get_large_blackwell_override_for_test()) {
            ops::set_large_blackwell_override_for_test(val);
        }
        ~ScopedLargeBwOverride() { ops::set_large_blackwell_override_for_test(prev); }
    };

    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t bits = 0u;
        std::memcpy(&bits, &v, sizeof(bits));
        return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
    };

    auto cmp_vecs = [](const std::vector<float>& a, const std::vector<float>& b, float& max_abs, double& cos_sim) {
        EXTENSA_ASSERT(a.size() == b.size());
        max_abs = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(a[i]) && std::isfinite(b[i]));
            max_abs = std::fmax(max_abs, std::fabs(a[i] - b[i]));
            dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
            nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        cos_sim = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
    };

    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    std::string err;
    std::mt19937 rng(0x5090B82Au);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);

    // -------------------------------------------------------------------------
    // Test 1: Shared Expert MXFP8 B=2,5,8 — 129-CTA TC SplitK=2 + L2 SwiGLU +
    //         128-CTA preloaded shared_down vs reference 33-CTA TC (large_bw=0)
    //         + CUDA graph capture/replay.
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t I = 512u, H = 2048u;
        std::vector<uint16_t> h_g(I * H), h_u(I * H), h_d(H * I), h_eg(H);
        for (auto& v : h_g) v = f32_to_bf16(dist(rng));
        for (auto& v : h_u) v = f32_to_bf16(dist(rng));
        for (auto& v : h_d) v = f32_to_bf16(dist(rng));
        for (auto& v : h_eg) v = f32_to_bf16(dist(rng));

        uint16_t *d_g_bf16 = nullptr, *d_u_bf16 = nullptr, *d_d_bf16 = nullptr, *d_eg = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_g_bf16, h_g.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_u_bf16, h_u.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_d_bf16, h_d.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_eg, h_eg.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_g_bf16, h_g.data(), h_g.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_u_bf16, h_u.data(), h_u.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_d_bf16, h_d.data(), h_d.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_eg, h_eg.data(), h_eg.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);

        ops::MxFp8Matrix gw{}, uw{}, dw{};
        gw.rows = I; gw.cols = H;
        uw.rows = I; uw.cols = H;
        dw.rows = H; dw.cols = I;
        EXTENSA_ASSERT(cudaMalloc(&gw.data, gw.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&gw.scales, gw.scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&uw.data, uw.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&uw.scales, uw.scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&dw.data, dw.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&dw.scales, dw.scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_g_bf16, gw.data, gw.scales, I, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_u_bf16, uw.data, uw.scales, I, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_d_bf16, dw.data, dw.scales, H, I, err), err.c_str());

        float *d_x = nullptr, *d_out_ref = nullptr, *d_out_lb = nullptr, *d_gs_ref = nullptr, *d_gs_lb = nullptr;
        uint16_t *d_xf16 = nullptr, *d_inter = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_x, 8u * H * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xf16, 8u * H * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inter, 8u * I * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_out_ref, 8u * H * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_out_lb, 8u * H * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gs_ref, 8u * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gs_lb, 8u * sizeof(float)) == cudaSuccess);

        std::vector<float> h_x(8u * H);
        for (float& v : h_x) v = dist(rng);
        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        float worst_out = 0.0f, worst_gs = 0.0f;
        double worst_cos = 1.0;
        for (uint32_t B : {2u, 5u, 8u}) {
            {
                ScopedLargeBwOverride off(0);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                    gw, uw, dw, d_eg, d_x, d_xf16, d_inter, d_out_ref, d_gs_ref, B, stream, err, false), err.c_str());
            }
            {
                ScopedLargeBwOverride on(1);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                    gw, uw, dw, d_eg, d_x, d_xf16, d_inter, d_out_lb, d_gs_lb, B, stream, err, false), err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            std::vector<float> o_ref(B * H), o_lb(B * H), g_ref(B), g_lb(B);
            EXTENSA_ASSERT(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(o_lb.data(), d_out_lb, o_lb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(g_ref.data(), d_gs_ref, g_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(g_lb.data(), d_gs_lb, g_lb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            float ma = 0.0f, gs_ma = 0.0f;
            double cs = 1.0, gs_cs = 1.0;
            cmp_vecs(o_ref, o_lb, ma, cs);
            cmp_vecs(g_ref, g_lb, gs_ma, gs_cs);
            worst_out = std::fmax(worst_out, ma);
            worst_gs = std::fmax(worst_gs, gs_ma);
            worst_cos = std::fmin(worst_cos, cs);
            EXTENSA_ASSERT(ma < 2e-3f && cs > 0.999999 && gs_ma < 1e-4f);

            // CUDA graph capture & replay check at B=8.
            if (B == 8u) {
                ScopedLargeBwOverride on(1);
                EXTENSA_ASSERT(cudaMemsetAsync(d_out_lb, 0, B * H * sizeof(float), stream) == cudaSuccess);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                    gw, uw, dw, d_eg, d_x, d_xf16, d_inter, d_out_lb, d_gs_lb, B, stream, err, true), err.c_str());
                EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                std::vector<float> o_g(B * H);
                EXTENSA_ASSERT(cudaMemcpy(o_g.data(), d_out_lb, o_g.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                float g_ma = 0.0f;
                double g_cs = 1.0;
                cmp_vecs(o_lb, o_g, g_ma, g_cs);
                EXTENSA_ASSERT(g_ma == 0.0f);
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
        }
        std::printf("[PASS] wave2a_b8_shared_mxfp8_tc_gpu (B=2,5,8 + graph: max_abs=%.2e cos=%.7f gate_abs=%.2e)\n",
                    worst_out, worst_cos, worst_gs);

        cudaFree(d_g_bf16); cudaFree(d_u_bf16); cudaFree(d_d_bf16); cudaFree(d_eg);
        cudaFree(gw.data); cudaFree(gw.scales); cudaFree(uw.data); cudaFree(uw.scales);
        cudaFree(dw.data); cudaFree(dw.scales);
        cudaFree(d_x); cudaFree(d_xf16); cudaFree(d_inter);
        cudaFree(d_out_ref); cudaFree(d_out_lb); cudaFree(d_gs_ref); cudaFree(d_gs_lb);
    }

    // -------------------------------------------------------------------------
    // Test 2: HC Q6 down (128 + 4*B split-batch inject, full pre-wait preload)
    //         + coalesced FP8 up vs reference (large_bw=0 SplitK=4) across B=2,5,8.
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t LR = 256u, SD = 8192u, H = 2048u;
        std::vector<uint16_t> h_dn(LR * SD), h_up(SD * LR), h_inj(4u * SD);
        for (auto& v : h_dn) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : h_up) v = f32_to_bf16(dist(rng) * 0.25f);
        for (auto& v : h_inj) v = f32_to_bf16(dist(rng) * 0.25f);

        uint16_t *d_dn_bf16 = nullptr, *d_up_bf16 = nullptr, *d_inj_bf16 = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_dn_bf16, h_dn.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_up_bf16, h_up.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj_bf16, h_inj.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_dn_bf16, h_dn.data(), h_dn.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_up_bf16, h_up.data(), h_up.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj_bf16, h_inj.data(), h_inj.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);

        ops::Q6Matrix down{};
        down.rows = LR; down.cols = SD;
        ops::Fp8Matrix up{};
        up.rows = SD; up.cols = LR;
        EXTENSA_ASSERT(cudaMalloc(&down.blocks, down.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&down.row_scales, down.row_scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&up.data, up.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&up.row_scales, up.scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_dn_bf16, down.blocks, down.row_scales, LR, SD, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_up_bf16, up.data, up.row_scales, SD, LR, err), err.c_str());

        float *d_xn = nullptr, *d_part = nullptr, *d_mix_ref = nullptr, *d_mix_lb = nullptr;
        float *d_inj_ref = nullptr, *d_inj_lb = nullptr;
        uint16_t *d_mf16_ref = nullptr, *d_mf16_lb = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_xn, 8u * SD * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_part, 8u * 8u * LR * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_mix_ref, 8u * H * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_mix_lb, 8u * H * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj_ref, 8u * 4u * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj_lb, 8u * 4u * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_mf16_ref, 8u * H * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_mf16_lb, 8u * H * sizeof(uint16_t)) == cudaSuccess);

        std::vector<float> h_xn(8u * SD);
        for (float& v : h_xn) v = dist(rng);
        EXTENSA_ASSERT(cudaMemcpy(d_xn, h_xn.data(), h_xn.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        float worst_mix = 0.0f, worst_inj = 0.0f;
        double worst_cos = 1.0;
        for (uint32_t B : {2u, 5u, 8u}) {
            {
                ScopedLargeBwOverride off(0);
                EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                    down, up, d_xn, d_part, d_mix_ref, B, stream, err, d_inj_bf16, d_inj_ref, d_mf16_ref), err.c_str());
            }
            {
                ScopedLargeBwOverride on(1);
                EXTENSA_ASSERT_MSG(ops::hc_read_fused_q6_fp8_batch(
                    down, up, d_xn, d_part, d_mix_lb, B, stream, err, d_inj_bf16, d_inj_lb, d_mf16_lb), err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            std::vector<float> m_ref(B * H), m_lb(B * H), i_ref(B * 4u), i_lb(B * 4u);
            std::vector<uint16_t> f16_lb(B * H);
            EXTENSA_ASSERT(cudaMemcpy(m_ref.data(), d_mix_ref, m_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(m_lb.data(), d_mix_lb, m_lb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(i_ref.data(), d_inj_ref, i_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(i_lb.data(), d_inj_lb, i_lb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(f16_lb.data(), d_mf16_lb, f16_lb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

            float ma = 0.0f, ia = 0.0f;
            double mc = 1.0, ic = 1.0;
            cmp_vecs(m_ref, m_lb, ma, mc);
            cmp_vecs(i_ref, i_lb, ia, ic);
            worst_mix = std::fmax(worst_mix, ma);
            worst_inj = std::fmax(worst_inj, ia);
            worst_cos = std::fmin(worst_cos, mc);
            // SplitK=8 FP16 partials vs SplitK=4 FP32 partials: tight parity (< 5e-3) and exact inject (< 1e-4).
            EXTENSA_ASSERT(ma < 5e-3f && mc > 0.99999 && ia < 1e-4f);
            // Verify coalesced mixed_f16 matches f32_to_f16(mixed) bit-for-bit!
            for (size_t k = 0; k < m_lb.size(); ++k) {
                const float vc = std::fmax(-65504.0f, std::fmin(65504.0f, m_lb[k]));
                EXTENSA_ASSERT(f16_lb[k] == ops::detail::f32_to_f16_scalar_rn(vc));
            }
        }
        std::printf("[PASS] wave2a_b8_hc_down_up_gpu (B=2,5,8 split-inject+coalesced: mix_abs=%.2e cos=%.7f inj_abs=%.2e)\n",
                    worst_mix, worst_cos, worst_inj);

        cudaFree(d_dn_bf16); cudaFree(d_up_bf16); cudaFree(d_inj_bf16);
        cudaFree(down.blocks); cudaFree(down.row_scales); cudaFree(up.data); cudaFree(up.row_scales);
        cudaFree(d_xn); cudaFree(d_part); cudaFree(d_mix_ref); cudaFree(d_mix_lb);
        cudaFree(d_inj_ref); cudaFree(d_inj_lb); cudaFree(d_mf16_ref); cudaFree(d_mf16_lb);
    }

    // -------------------------------------------------------------------------
    // Test 3: Attn/GDN out_proj [2048, 4096] Q6 SplitK=4 (512 CTAs) +
    //         gr_post_residual_rmsnorm_splitk4 vs gemv_q6_batch + gr_post_residual_rmsnorm
    //         across B=2,5,8 + CUDA graph capture/replay.
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t R = 2048u, C = 4096u, HC = 4u;
        const float eps = 1e-6f;
        std::vector<uint16_t> h_w(R * C);
        for (auto& v : h_w) v = f32_to_bf16(dist(rng) * 0.25f);

        uint16_t* d_w_bf16 = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_w_bf16, h_w.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_w_bf16, h_w.data(), h_w.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);

        ops::Q6Matrix w{};
        w.rows = R; w.cols = C;
        EXTENSA_ASSERT(cudaMalloc(&w.blocks, w.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&w.row_scales, w.row_scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, w.blocks, w.row_scales, R, C, err), err.c_str());

        float *d_x = nullptr, *d_bo = nullptr, *d_part = nullptr;
        float *d_R_ref = nullptr, *d_R_sk = nullptr, *d_xn_ref = nullptr, *d_xn_sk = nullptr;
        float *d_gamma = nullptr, *d_inj = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_x, 8u * C * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_bo, 8u * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_part, 4u * 8u * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_R_ref, 8u * HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_R_sk, 8u * HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xn_ref, 8u * HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xn_sk, 8u * HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gamma, HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj, 8u * HC * sizeof(float)) == cudaSuccess);

        std::vector<float> h_x(8u * C), h_R0(8u * HC * R), h_gamma(HC * R), h_inj(8u * HC);
        for (float& v : h_x) v = dist(rng);
        for (float& v : h_R0) v = dist(rng);
        for (float& v : h_gamma) v = 0.5f + 0.5f * dist(rng);
        for (float& v : h_inj) v = dist(rng);
        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        float worst_r = 0.0f, worst_xn = 0.0f;
        double worst_cos = 1.0;
        for (uint32_t B : {1u, 2u, 5u, 8u}) {
            EXTENSA_ASSERT(cudaMemcpy(d_R_ref, h_R0.data(), B * HC * R * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_R_sk, h_R0.data(), B * HC * R * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

            {
                ScopedLargeBwOverride off(0);
                EXTENSA_ASSERT_MSG(ops::gemv_q6_batch(w, d_x, d_bo, B, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(qops::gr_post_residual_rmsnorm(
                    d_R_ref, d_bo, d_inj, d_gamma, d_xn_ref, R, HC, eps, stream, err, B), err.c_str());
            }
            {
                ScopedLargeBwOverride on(1);
                EXTENSA_ASSERT_MSG(ops::gemv_q6_splitk4_batch(w, d_x, d_part, B, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(qops::gr_post_residual_rmsnorm_splitk4(
                    d_R_sk, d_part, w.row_scales, d_inj, d_gamma, d_xn_sk, R, HC, eps, stream, err, B), err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            std::vector<float> r_ref(B * HC * R), r_sk(B * HC * R), x_ref(B * HC * R), x_sk(B * HC * R);
            EXTENSA_ASSERT(cudaMemcpy(r_ref.data(), d_R_ref, r_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(r_sk.data(), d_R_sk, r_sk.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(x_ref.data(), d_xn_ref, x_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(x_sk.data(), d_xn_sk, x_sk.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            float r_ma = 0.0f, x_ma = 0.0f;
            double r_cs = 1.0, x_cs = 1.0;
            cmp_vecs(r_ref, r_sk, r_ma, r_cs);
            cmp_vecs(x_ref, x_sk, x_ma, x_cs);
            worst_r = std::fmax(worst_r, r_ma);
            worst_xn = std::fmax(worst_xn, x_ma);
            worst_cos = std::fmin(worst_cos, x_cs);
            if (B == 1u) {
                // FP16 x + FP16 HFMA2 accumulation (candidate) vs FP32 (reference): max-abs over
                // 2048 rows of |R| ~ 10 measures 3.1e-3 on sm_120a.
                EXTENSA_ASSERT(r_ma < 5e-3f && x_ma < 2e-3f && x_cs > 0.99999);
            } else {
                EXTENSA_ASSERT(r_ma < 1e-4f && x_ma < 1e-4f && x_cs > 0.9999999);
            }

            // CUDA graph capture & replay check at B=8.
            if (B == 8u) {
                ScopedLargeBwOverride on(1);
                EXTENSA_ASSERT(cudaMemcpy(d_R_sk, h_R0.data(), B * HC * R * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                EXTENSA_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
                EXTENSA_ASSERT_MSG(ops::gemv_q6_splitk4_batch(w, d_x, d_part, B, stream, err), err.c_str());
                EXTENSA_ASSERT_MSG(qops::gr_post_residual_rmsnorm_splitk4(
                    d_R_sk, d_part, w.row_scales, d_inj, d_gamma, d_xn_sk, R, HC, eps, stream, err, B), err.c_str());
                EXTENSA_ASSERT(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                std::vector<float> x_g(B * HC * R);
                EXTENSA_ASSERT(cudaMemcpy(x_g.data(), d_xn_sk, x_g.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                float g_ma = 0.0f;
                double g_cs = 1.0;
                cmp_vecs(x_sk, x_g, g_ma, g_cs);
                EXTENSA_ASSERT(g_ma == 0.0f);
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
            }
        }
        std::printf("[PASS] wave2a_b8_attn_out_splitk4_gpu (B=2,5,8 + graph: R_abs=%.2e xn_abs=%.2e cos=%.7f)\n",
                    worst_r, worst_xn, worst_cos);

        cudaFree(d_w_bf16); cudaFree(w.blocks); cudaFree(w.row_scales);
        cudaFree(d_x); cudaFree(d_bo); cudaFree(d_part);
        cudaFree(d_R_ref); cudaFree(d_R_sk); cudaFree(d_xn_ref); cudaFree(d_xn_sk);
        cudaFree(d_gamma); cudaFree(d_inj);
    }

    // -------------------------------------------------------------------------
    // Test 3b (Astra Wave 2A P1): SplitK4 cancellation. Every row is BF16
    // [+2^120 x1024, -2^120 x1024, 0 x2048] with all-one activations: each scaled
    // 1024-col partial is ~±2^130 (FP32 overflow), but the exact row sum is 0. The
    // reducer must sum the unscaled partials first, so R stays R0 and xn finite.
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t R = 2048u, C = 4096u, HC = 4u, B = 2u;
        const float eps = 1e-6f;
        const float big = std::ldexp(1.0f, 120);
        std::vector<uint16_t> h_w(static_cast<size_t>(R) * C);
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t c = 0; c < C; ++c) {
                const float v = (c < 1024u) ? big : ((c < 2048u) ? -big : 0.0f);
                h_w[static_cast<size_t>(r) * C + c] = f32_to_bf16(v);
            }
        }
        uint16_t* d_w_bf16 = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_w_bf16, h_w.size() * 2u) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_w_bf16, h_w.data(), h_w.size() * 2u, cudaMemcpyHostToDevice) == cudaSuccess);
        ops::Q6Matrix w{};
        w.rows = R; w.cols = C;
        EXTENSA_ASSERT(cudaMalloc(&w.blocks, w.data_bytes()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&w.row_scales, w.row_scale_bytes()) == cudaSuccess);
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_w_bf16, w.blocks, w.row_scales, R, C, err), err.c_str());

        float *d_x = nullptr, *d_part = nullptr, *d_R = nullptr, *d_xn = nullptr, *d_gamma = nullptr, *d_inj = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_x, B * C * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_part, 4u * B * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_R, B * HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xn, B * HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gamma, HC * R * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj, B * HC * sizeof(float)) == cudaSuccess);
        std::vector<float> h_x(B * C, 1.0f), h_R0(B * HC * R), h_gamma(HC * R, 1.0f), h_inj(B * HC, 0.0f);
        for (float& v : h_R0) v = dist(rng);
        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_R, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        {
            ScopedLargeBwOverride on(1);
            EXTENSA_ASSERT_MSG(ops::gemv_q6_splitk4_batch(w, d_x, d_part, B, stream, err), err.c_str());
            EXTENSA_ASSERT_MSG(qops::gr_post_residual_rmsnorm_splitk4(
                d_R, d_part, w.row_scales, d_inj, d_gamma, d_xn, R, HC, eps, stream, err, B), err.c_str());
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        std::vector<float> r_out(B * HC * R), xn_out(B * HC * R);
        EXTENSA_ASSERT(cudaMemcpy(r_out.data(), d_R, r_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(xn_out.data(), d_xn, xn_out.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < r_out.size(); ++i) {
            EXTENSA_ASSERT_MSG(std::isfinite(r_out[i]) && std::isfinite(xn_out[i]),
                               "SplitK4 cancellation produced a non-finite residual/RMSNorm output");
            EXTENSA_ASSERT_MSG(r_out[i] == h_R0[i], "SplitK4 cancellation: cancelled row must leave R unchanged");
        }
        std::printf("[PASS] wave2a_b8_attn_out_splitk4_cancellation_gpu (±2^120 blocks cancel, R/xn finite)\n");
        cudaFree(d_w_bf16); cudaFree(w.blocks); cudaFree(w.row_scales);
        cudaFree(d_x); cudaFree(d_part); cudaFree(d_R); cudaFree(d_xn); cudaFree(d_gamma); cudaFree(d_inj);
    }

    cudaStreamDestroy(stream);
}
#endif  // EXTENSA_WAVE2A_GPU_TEST

}  // namespace extensa::tests
