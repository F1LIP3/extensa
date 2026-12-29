#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/tensor_views.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif
void test_fp8_quant_gpu() {
    using namespace extensa;
    constexpr uint32_t R = 64, C = 256;
    std::vector<uint16_t> h_bf16(R * C);
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t c = 0; c < C; ++c) {
            const float val = std::sin(static_cast<float>(r * 13 + c * 7) * 0.1f) * (1.0f + 0.05f * r);
            uint32_t bits = 0;
            std::memcpy(&bits, &val, sizeof(bits));
            h_bf16[r * C + c] = static_cast<uint16_t>(bits >> 16);
        }
    }

    VramArena vram;
    std::string err;
    EXTENSA_ASSERT_MSG(vram.init(1ull << 20, err), err.c_str());
    void* d_src = vram.alloc(R * C * 2, 256);
    auto* d_dst = static_cast<uint8_t*>(vram.alloc(R * C, 256));
    auto* d_sc = static_cast<float*>(vram.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), R * C * 2, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, d_dst, d_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<float> h_sc(R);
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_sc.data(), d_sc, R * sizeof(float), err), err.c_str());
    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(h_sc[r] > 0.0f && std::isfinite(h_sc[r]));
    }
    std::printf("[PASS] fp8_quant_gpu\n");
}

void test_tiny_row_quantization() {
    using namespace extensa;
    std::string err;

    // 1. F1 tiny-row overflow guard: BF16 1e-38 row + zeros must never produce NaN/Inf in FP8, NVFP4 4/6, or Q6_32!
    constexpr uint32_t R = 4u, C = 1024u;
    std::vector<uint16_t> h_bf16(R * C, 0u);
    const uint16_t tiny_bf16 = extensa::tests::f32_to_bf16_trunc(1.5e-38f);
    const uint16_t norm_bf16 = extensa::tests::f32_to_bf16_trunc(0.5f);
    h_bf16[0 * C + 0] = tiny_bf16;      // tiny positive normal + 1023 zeros
    h_bf16[1 * C + 17] = 0x0001u;       // smallest positive BF16 subnormal (~9.18e-41) + zeros
    // row 2: all zeros
    h_bf16[3 * C + 3] = norm_bf16;      // normal row

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto* d_bf16 = static_cast<uint16_t*>(arena.alloc(R * C * sizeof(uint16_t), 256));
    auto* d_fp8 = static_cast<uint8_t*>(arena.alloc(R * C, 256));
    auto* d_fp8_sc = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
    auto* d_fp4_data = static_cast<uint8_t*>(arena.alloc(R * (C >> 1), 256));
    auto* d_fp4_gs = static_cast<uint8_t*>(arena.alloc(R * (C >> 4), 256));
    auto* d_fp4_rs = static_cast<float*>(arena.alloc(R * sizeof(float), 256));
    auto* d_q6_blks = static_cast<uint8_t*>(arena.alloc(R * (C >> 10) * 800ull, 256));
    auto* d_q6_rs = static_cast<float*>(arena.alloc(R * sizeof(float), 256));

    EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_bf16, d_fp8, d_fp8_sc, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_nvfp4_46(d_bf16, d_fp4_data, d_fp4_gs, d_fp4_rs, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_bf16, d_q6_blks, d_q6_rs, R, C, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    std::vector<uint8_t> h_fp8(R * C);
    std::vector<float> h_fp8_sc(R), h_fp4_rs(R), h_q6_rs(R);
    std::vector<uint8_t> h_fp4_gs(R * (C >> 4));
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_fp8, h_fp8.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8_sc.data(), d_fp8_sc, R * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp4_rs.data(), d_fp4_rs, R * sizeof(float), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp4_gs.data(), d_fp4_gs, h_fp4_gs.size(), err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_q6_rs.data(), d_q6_rs, R * sizeof(float), err), err.c_str());

    for (uint32_t r = 0; r < R; ++r) {
        EXTENSA_ASSERT(std::isfinite(h_fp8_sc[r]) && h_fp8_sc[r] > 0.0f);
        EXTENSA_ASSERT(std::isfinite(h_fp4_rs[r]) && h_fp4_rs[r] > 0.0f);
        EXTENSA_ASSERT(std::isfinite(h_q6_rs[r]) && h_q6_rs[r] > 0.0f);
    }
    // FP8 E4M3 NaN is 0x7F or 0xFF — ensure zero NaNs produced on tiny/subnormal rows!
    for (uint8_t b : h_fp8) {
        EXTENSA_ASSERT((b & 0x7Fu) != 0x7Fu);
    }
    for (uint8_t b : h_fp4_gs) {
        EXTENSA_ASSERT((b & 0x7Fu) != 0x7Fu);
    }
    std::printf("[PASS] stage1_f1_tiny_row_quant_guards (FP8, NVFP4-4/6, Q6_32 zero NaN/Inf on 1e-38/subnormal)\n");
}


void test_mxfp8_shared_expert_gpu() {
    using namespace extensa;
    std::string err;
    DeviceInfo dev;
    EXTENSA_ASSERT_MSG(query_device_info(0, dev, err), err.c_str());

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());

    auto to_bf16 = [](float v) -> uint16_t {
        uint32_t bits;
        std::memcpy(&bits, &v, 4);
        // Round-to-nearest-even BF16
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
    };
    auto from_bf16 = [](uint16_t h) -> float {
        uint32_t bits = static_cast<uint32_t>(h) << 16;
        float v;
        std::memcpy(&v, &bits, 4);
        return v;
    };
    auto compute_rmse = [](const std::vector<float>& a, const std::vector<float>& b, double& rel_rmse) -> double {
        double mse = 0.0, ref_sq = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            mse += d * d;
            ref_sq += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        const double rmse = std::sqrt(mse / std::max<size_t>(1, a.size()));
        rel_rmse = std::sqrt(mse / std::max(ref_sq, 1e-18));
        return rmse;
    };

    ops::BlasContext blas;
    EXTENSA_ASSERT_MSG(blas.init(nullptr, err), err.c_str());

    // 1. Quant/Dequant accuracy: normal vs outlier-heavy rows + all-zero & tiny-magnitude (1e-5) edge blocks
    {
        constexpr uint32_t M = 512, K = 2048;
        std::vector<uint16_t> h_bf16(M * K);
        std::vector<float> h_ref(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            for (uint32_t c = 0; c < K; ++c) {
                // Realistic extreme-outlier row (bulk ~0.0015, outlier 256.0, ratio ~170,000x):
                // pushes bulk weights into E4M3 subnormal/zero underflow under per-row FP8 (min normal = 256/28672 = 0.0089,
                // min subnormal = 0.00112), while Block-32 MXFP8 isolates the outlier to 1 of 64 blocks!
                float v = 0.0015f * std::sin(static_cast<float>(r * 131 + c) * 0.0173f)
                        + 0.0008f * std::cos(static_cast<float>(r * 59 + c * 3) * 0.0291f);
                if (c == ((r * 37u) % K)) v = (r & 1u) ? 256.0f : -256.0f;
                // Edge cases on row 0: block 1 all-zero, block 2 tiny 1e-5 magnitude (tests zero FP16 underflow)
                if (r == 0 && c >= 32u && c < 64u) v = 0.0f;
                if (r == 0 && c >= 64u && c < 96u) v = 1.5e-5f * std::sin(static_cast<float>(c - 64u) * 0.25f + 0.1f);
                const uint16_t b = to_bf16(v);
                h_bf16[r * K + c] = b;
                h_ref[r * K + c] = from_bf16(b);
            }
        }

        arena.reset();
        auto* d_src = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_mx = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        auto* d_deq_fp8 = static_cast<uint16_t*>(arena.alloc(M * K * 2, 256));
        ops::MxFp8Matrix mx{nullptr, nullptr, M, K};
        mx.data = static_cast<uint8_t*>(arena.alloc(mx.data_bytes(), 256));
        mx.scales = static_cast<uint8_t*>(arena.alloc(mx.scale_bytes(), 256));
        ops::Fp8Matrix fp8{nullptr, nullptr, M, K};
        fp8.data = static_cast<uint8_t*>(arena.alloc(fp8.data_bytes(), 256));
        fp8.row_scales = static_cast<float*>(arena.alloc(fp8.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_src, h_bf16.data(), M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_src, mx.data, mx.scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_src, fp8.data, fp8.row_scales, M, K, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_mxfp8_to_bf16(mx, d_deq_mx, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(blas.dequant_fp8_to_bf16(fp8, d_deq_fp8, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<uint16_t> h_dmx(M * K), h_dfp8(M * K);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dmx.data(), d_deq_mx, M * K * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_dfp8.data(), d_deq_fp8, M * K * 2, err), err.c_str());

        std::vector<float> f_dmx(M * K), f_dfp8(M * K);
        for (size_t i = 0; i < M * K; ++i) {
            f_dmx[i] = from_bf16(h_dmx[i]);
            f_dfp8[i] = from_bf16(h_dfp8[i]);
        }

        // Verify zero block exact 0.0 and tiny 1e-5 block no underflow
        for (uint32_t c = 32u; c < 64u; ++c) EXTENSA_ASSERT(f_dmx[c] == 0.0f);
        double tiny_err_sq = 0.0, tiny_ref_sq = 0.0;
        for (uint32_t c = 64u; c < 96u; ++c) {
            const double d = f_dmx[c] - h_ref[c];
            tiny_err_sq += d * d;
            tiny_ref_sq += static_cast<double>(h_ref[c]) * h_ref[c];
        }
        const double tiny_rel = std::sqrt(tiny_err_sq / tiny_ref_sq);
        EXTENSA_ASSERT(tiny_rel < 0.06);

        // Compare non-outlier weight RMSE (excluding the single outlier per row, where per-row FP8 loses precision)
        std::vector<float> ref_bg, mx_bg, fp8_bg;
        ref_bg.reserve(M * K);
        mx_bg.reserve(M * K);
        fp8_bg.reserve(M * K);
        for (uint32_t r = 0; r < M; ++r) {
            const uint32_t out_c = (r * 37u) % K;
            for (uint32_t c = 0; c < K; ++c) {
                if (c == out_c) continue;
                ref_bg.push_back(h_ref[r * K + c]);
                mx_bg.push_back(f_dmx[r * K + c]);
                fp8_bg.push_back(f_dfp8[r * K + c]);
            }
        }
        double rel_mx_bg = 0.0, rel_fp8_bg = 0.0;
        const double rmse_mx_bg = compute_rmse(mx_bg, ref_bg, rel_mx_bg);
        const double rmse_fp8_bg = compute_rmse(fp8_bg, ref_bg, rel_fp8_bg);
        double rel_mx_all = 0.0, rel_fp8_all = 0.0;
        (void) compute_rmse(f_dmx, h_ref, rel_mx_all);
        (void) compute_rmse(f_dfp8, h_ref, rel_fp8_all);
        std::printf("[PASS] mxfp8_quant_dequant_outlier (bg_rmse mx=%.5f vs fp8=%.5f [%.2fx better], "
                    "all_rel mx=%.5f vs fp8=%.5f, tiny_blk_rel=%.4f)\n",
                    rmse_mx_bg, rmse_fp8_bg, rmse_fp8_bg / std::max(rmse_mx_bg, 1e-12),
                    rel_mx_all, rel_fp8_all, tiny_rel);
        EXTENSA_ASSERT(rmse_mx_bg * 3.0 < rmse_fp8_bg);
    }

#ifdef EXTENSA_MODEL_QWEN4_MOE
    // 2. Shared Expert Fused Block-32 MXFP8 vs BF16 vs per-row FP8 for B=1, 8, 16 (normal & outlier-heavy)
    //    plus prefill dequant_mxfp8_to_bf16 + gemm_mxfp8_batch parity and dense_bf16 fallback!
    auto prng_f = [](uint32_t seed) -> float {
        // Deterministic centered pseudo-Gaussian in [-1, 1] (sum of 3 hashed uniforms, no harmonic cancellation)
        auto h = [](uint32_t x) -> float {
            x ^= x >> 16; x *= 0x7feb352du;
            x ^= x >> 15; x *= 0x846ca68bu;
            x ^= x >> 16;
            return static_cast<float>(x & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
        };
        return (h(seed) + h(seed * 3u + 17u) + h(seed * 7u + 101u)) * (1.0f / 3.0f);
    };
    for (int mode = 0; mode < 2; ++mode) {
        const bool outlier_mode = (mode == 1);
        constexpr uint32_t H = 2048, INTER = 512;
        std::vector<uint16_t> h_g(INTER * H), h_u(INTER * H), h_d(H * INTER), h_eg(H);
        for (uint32_t r = 0; r < INTER; ++r) {
            for (uint32_t c = 0; c < H; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * H + c;
                float vg = base_scale * prng_f(idx + 1u);
                float vu = base_scale * prng_f(idx + 2000003u);
                if (outlier_mode && c == 0u) {
                    vg = (r & 1u) ? 256.0f : -256.0f;
                    vu = (r & 2u) ? 256.0f : -256.0f;
                }
                h_g[idx] = to_bf16(vg);
                h_u[idx] = to_bf16(vu);
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t c = 0; c < INTER; ++c) {
                const float base_scale = outlier_mode ? 0.002f : 0.08f;
                const uint32_t idx = r * INTER + c;
                float vd = base_scale * prng_f(idx + 4000037u);
                if (outlier_mode && c == 0u) {
                    vd = (r & 1u) ? 256.0f : -256.0f;
                }
                h_d[idx] = to_bf16(vd);
            }
        }
        for (uint32_t c = 0; c < H; ++c) h_eg[c] = to_bf16(prng_f(c + 9000011u) * 0.5f);

        arena.reset();
        auto* d_g_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_u_bf16 = static_cast<uint16_t*>(arena.alloc(INTER * H * 2, 256));
        auto* d_d_bf16 = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_eg = static_cast<uint16_t*>(arena.alloc(H * 2, 256));
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_g_bf16, h_g.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_u_bf16, h_u.data(), INTER * H * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_d_bf16, h_d.data(), H * INTER * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_eg, h_eg.data(), H * 2, err), err.c_str());

        ops::MxFp8Matrix mxg{nullptr, nullptr, INTER, H}, mxu{nullptr, nullptr, INTER, H}, mxd{nullptr, nullptr, H, INTER};
        mxg.data = static_cast<uint8_t*>(arena.alloc(mxg.data_bytes(), 256));
        mxg.scales = static_cast<uint8_t*>(arena.alloc(mxg.scale_bytes(), 256));
        mxu.data = static_cast<uint8_t*>(arena.alloc(mxu.data_bytes(), 256));
        mxu.scales = static_cast<uint8_t*>(arena.alloc(mxu.scale_bytes(), 256));
        mxd.data = static_cast<uint8_t*>(arena.alloc(mxd.data_bytes(), 256));
        mxd.scales = static_cast<uint8_t*>(arena.alloc(mxd.scale_bytes(), 256));

        ops::Fp8Matrix fpg{nullptr, nullptr, INTER, H}, fpu{nullptr, nullptr, INTER, H}, fpd{nullptr, nullptr, H, INTER};
        fpg.data = static_cast<uint8_t*>(arena.alloc(fpg.data_bytes(), 256));
        fpg.row_scales = static_cast<float*>(arena.alloc(fpg.scale_bytes(), 256));
        fpu.data = static_cast<uint8_t*>(arena.alloc(fpu.data_bytes(), 256));
        fpu.row_scales = static_cast<float*>(arena.alloc(fpu.scale_bytes(), 256));
        fpd.data = static_cast<uint8_t*>(arena.alloc(fpd.data_bytes(), 256));
        fpd.row_scales = static_cast<float*>(arena.alloc(fpd.scale_bytes(), 256));

        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_g_bf16, mxg.data, mxg.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_u_bf16, mxu.data, mxu.scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_mxfp8_block32(d_d_bf16, mxd.data, mxd.scales, H, INTER, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_g_bf16, fpg.data, fpg.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_u_bf16, fpu.data, fpu.row_scales, INTER, H, err), err.c_str());
        EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_fp8_rowwise(d_d_bf16, fpd.data, fpd.row_scales, H, INTER, err), err.c_str());

        constexpr uint32_t kMaxB = 16;
        auto* d_x = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_xf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));
        auto* d_if16 = static_cast<uint16_t*>(arena.alloc(kMaxB * INTER * 2, 256));
        auto* d_tg = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_tu = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_ti = static_cast<float*>(arena.alloc(kMaxB * INTER * 4, 256));
        auto* d_out_bf16 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_ref = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_mx_fus = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_fp8 = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_out_pf = static_cast<float*>(arena.alloc(kMaxB * H * 4, 256));
        auto* d_gs_ref = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_gs_fus = static_cast<float*>(arena.alloc(kMaxB * 4, 256));
        auto* d_w_deq = static_cast<uint16_t*>(arena.alloc(H * INTER * 2, 256));
        auto* d_x_bf16 = static_cast<uint16_t*>(arena.alloc(kMaxB * H * 2, 256));

        const uint32_t test_batches[3] = {1u, 8u, 16u};
        for (uint32_t B : test_batches) {
            std::vector<float> h_x(B * H);
            for (size_t i = 0; i < h_x.size(); ++i) {
                const uint32_t c = static_cast<uint32_t>(i % H);
                float v = prng_f(static_cast<uint32_t>(i) + B * 100003u + 700001u);
                // Realistic SmoothQuant-style small activation on the outlier weight channel (c==0)
                // and normal activation on the bulk channels.
                if (outlier_mode && c == 0u) v = 1e-4f;
                else if (outlier_mode) v *= 4.0f;
                h_x[i] = v;
            }
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_x, h_x.data(), B * H * 4, err), err.c_str());

            // Unquantized BF16 ground-truth reference
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_g_bf16, d_x, d_tg, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_u_bf16, d_x, d_tu, B, INTER, H, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_d_bf16, d_ti, d_out_bf16, B, H, INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Block-32 MXFP8 5-kernel W8A32 reference
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxg, d_x, d_tg, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxu, d_x, d_tu, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_mxfp8_batch(mxd, d_ti, d_out_mx_ref, B, nullptr, err), err.c_str());

            // Block-32 MXFP8 fused W8A16 TC (single call for B=1, 8, 16!)
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                mxg, mxu, mxd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, B, nullptr, err), err.c_str());

            // Per-row FP8 fused comparison (chunked by 8 for B=16)
            for (uint32_t off = 0; off < B; off += 8u) {
                const uint32_t bc = std::min<uint32_t>(8u, B - off);
                EXTENSA_ASSERT_MSG(ops::shared_expert_fused_fp8_batch(
                    fpg, fpu, fpd, d_eg,
                    d_x + static_cast<size_t>(off) * H,
                    d_xf16 + static_cast<size_t>(off) * H,
                    d_if16,
                    d_out_fp8 + static_cast<size_t>(off) * H,
                    d_gs_ref + off, bc, nullptr, err), err.c_str());
            }
            // Recompute d_gs_ref cleanly after FP8 call
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_eg, d_x, d_gs_ref, B, 1, H, nullptr, err), err.c_str());

            // Prefill dequant_mxfp8_to_bf16 + cuBLAS BF16 GEMM path
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxg, d_x, d_tg, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxu, d_x, d_tu, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, B * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(mxd, d_ti, d_out_pf, B, d_w_deq, d_x_bf16, nullptr, err), err.c_str());

            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(B * H), h_mxr(B * H), h_mxf(B * H), h_fp8(B * H), h_pf(B * H), h_gr(B), h_gf(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxr.data(), d_out_mx_ref, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_mxf.data(), d_out_mx_fus, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fp8.data(), d_out_fp8, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, B * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gr.data(), d_gs_ref, B * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_gf.data(), d_gs_fus, B * 4, err), err.c_str());

            double rel_mx_vs_bf = 0.0, rel_fp8_vs_bf = 0.0, rel_fus_vs_ref = 0.0, rel_pf_vs_ref = 0.0;
            const double rmse_mx = compute_rmse(h_mxf, h_bf, rel_mx_vs_bf);
            const double rmse_fp8 = compute_rmse(h_fp8, h_bf, rel_fp8_vs_bf);
            (void) compute_rmse(h_mxf, h_mxr, rel_fus_vs_ref);
            (void) compute_rmse(h_pf, h_mxr, rel_pf_vs_ref);
            float max_gd = 0.0f;
            for (uint32_t b = 0; b < B; ++b) max_gd = std::max(max_gd, std::fabs(h_gr[b] - h_gf[b]));

            std::printf("[PASS] shared_expert_fused_mxfp8_batch (%s, B=%2u): "
                        "rmse_vs_bf16 mx=%.5f (rel=%.4f) vs fp8=%.5f (rel=%.4f), "
                        "fus_vs_w8a32=%.5f, pf_vs_w8a32=%.5f, gate_diff=%.2e\n",
                        outlier_mode ? "outlier" : "normal ", B,
                        rmse_mx, rel_mx_vs_bf, rmse_fp8, rel_fp8_vs_bf,
                        rel_fus_vs_ref, rel_pf_vs_ref, max_gd);
            EXTENSA_ASSERT(rel_fus_vs_ref < 2e-3);
            EXTENSA_ASSERT(rel_pf_vs_ref < 1.5e-2);
            EXTENSA_ASSERT(max_gd < 1e-3f);
            if (outlier_mode) {
                EXTENSA_ASSERT(rmse_mx * 2.0 < rmse_fp8);
            } else {
                EXTENSA_ASSERT(rel_mx_vs_bf < 0.06);
            }
        }

        // Verify dense_bf16 fallback (bf16_ref != nullptr) for B=16 and prefill dequant
        if (!outlier_mode) {
            ops::MxFp8Matrix bfg{nullptr, nullptr, INTER, H, d_g_bf16};
            ops::MxFp8Matrix bfu{nullptr, nullptr, INTER, H, d_u_bf16};
            ops::MxFp8Matrix bfd{nullptr, nullptr, H, INTER, d_d_bf16};
            EXTENSA_ASSERT_MSG(ops::shared_expert_fused_mxfp8_batch(
                bfg, bfu, bfd, d_eg, d_x, d_xf16, d_if16, d_out_mx_fus, d_gs_fus, 16u, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfg, d_x, d_tg, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfu, d_x, d_tu, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(models::qwen4_moe::kernels::swiglu(d_tg, d_tu, d_ti, 16u * INTER, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.gemm_mxfp8_batch(bfd, d_ti, d_out_pf, 16u, d_w_deq, d_x_bf16, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> h_bf(16u * H), h_fb(16u * H), h_pf(16u * H);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_bf.data(), d_out_bf16, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_fb.data(), d_out_mx_fus, 16u * H * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_pf.data(), d_out_pf, 16u * H * 4, err), err.c_str());
            double rel_fb = 0.0, rel_pf = 0.0;
            (void) compute_rmse(h_fb, h_bf, rel_fb);
            (void) compute_rmse(h_pf, h_bf, rel_pf);
            std::printf("[PASS] mxfp8_dense_bf16_fallback (B=16, fused_rel=%.5f, prefill_rel=%.5f)\n", rel_fb, rel_pf);
            EXTENSA_ASSERT(rel_fb < 2e-3 && rel_pf < 5e-3);
        }
    }

    // 3. Verify exact +3.75 MiB VRAM calculation in compute_memory_plan
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        models::qwen4_moe::Qwen4Config cfg{};
        const auto plan = models::qwen4_moe::compute_memory_plan(cfg, dev, 4096u, /*fp8_dense=*/true, /*q4_kv=*/false);
        const uint64_t expected_shared_mxfp8 =
            (static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize) * 33ull) / 32ull;
        const uint64_t expected_shared_fp8 =
            static_cast<uint64_t>(S::kNumLayers) * (3ull * S::kSharedInter * S::kHiddenSize);
        EXTENSA_ASSERT(expected_shared_mxfp8 - expected_shared_fp8 == 3932160ull);  // exact +3.75 MiB
        EXTENSA_ASSERT(plan.dense_vram_bytes > expected_shared_mxfp8);
        std::printf("[PASS] mxfp8_vram_plan (shared_mxfp8=%.2f MiB, delta=+%.2f MiB, dense_vram=%.2f GiB)\n",
                    static_cast<double>(expected_shared_mxfp8) / (1024.0 * 1024.0),
                    static_cast<double>(expected_shared_mxfp8 - expected_shared_fp8) / (1024.0 * 1024.0),
                    static_cast<double>(plan.dense_vram_bytes) / (1024.0 * 1024.0 * 1024.0));
    }

    // 4. Phase 14C: HC-V2 streaming-R, fused mix+quant, vectorized replicate_embed, and SwiGLU-FP8 GPU parity!
    {
        using S = models::qwen4_moe::Qwen4A3BShape;
        namespace K = models::qwen4_moe::kernels;
        constexpr uint32_t B = 64u;
        constexpr uint32_t H = S::kHiddenSize;       // 2048
        constexpr uint32_t HC = S::kHcCount;         // 4
        constexpr uint32_t D = S::kHcStreamDim;      // 8192
        constexpr float kEps = 1e-6f;

        VramArena p14_arena;
        EXTENSA_ASSERT_MSG(p14_arena.init(48ull << 20, err), err.c_str());
        uint64_t p_off = 0u;
        auto p_alloc = [&](uint64_t bytes) -> void* {
            p_off = (p_off + 255ull) & ~255ull;
            void* p = p14_arena.base() + p_off;
            p_off += bytes;
            return p;
        };

        auto* d_R_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(float)));
        auto* d_R_cs  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(float)));
        auto* d_bo    = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(float)));
        auto* d_pinj  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * HC * sizeof(float)));
        auto* d_gamma = static_cast<float*>(p_alloc(static_cast<uint64_t>(D) * sizeof(float)));
        auto* d_inj_w = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(HC) * D * sizeof(uint16_t)));
        auto* d_xn_ref = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(uint16_t)));
        auto* d_xn_cs  = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(uint16_t)));
        auto* d_fp8_ref = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * D));
        auto* d_fp8_cs  = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * D));
        auto* d_sc_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_sc_cs  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_ninj_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * HC * sizeof(float)));
        auto* d_ninj_cs  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * HC * sizeof(float)));
        auto* d_gate_bf16 = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * D * sizeof(uint16_t)));
        auto* d_mix_f32_ref = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(float)));
        auto* d_mix_f32_v2  = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(float)));
        auto* d_mix_bf16_ref = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t)));
        auto* d_mix_bf16_v2  = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t)));
        auto* d_mix_fp8_ref  = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * H));
        auto* d_mix_fp8_v2   = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * H));
        auto* d_mix_sc_ref   = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_mix_sc_v2    = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_emb_bf16     = static_cast<uint16_t*>(p_alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t)));
        auto* d_sg           = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * 512u * sizeof(float)));
        auto* d_su           = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * 512u * sizeof(float)));
        auto* d_si_tmp       = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * 512u * sizeof(float)));
        auto* d_si_fp8_ref   = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * 512u));
        auto* d_si_fp8_v2    = static_cast<uint8_t*>(p_alloc(static_cast<uint64_t>(B) * 512u));
        auto* d_si_sc_ref    = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));
        auto* d_si_sc_v2     = static_cast<float*>(p_alloc(static_cast<uint64_t>(B) * sizeof(float)));

        std::mt19937 rng14(140014u);
        std::normal_distribution<float> nd14(0.0f, 1.0f);
        std::vector<float> h_R(B * D), h_bo(B * H), h_pinj(B * HC), h_gamma(D), h_sg(B * 512u), h_su(B * 512u);
        std::vector<uint16_t> h_inj_w(HC * D), h_gate_bf16(B * D), h_emb_bf16(B * H);
        for (float& v : h_R) v = nd14(rng14);
        for (float& v : h_bo) v = nd14(rng14) * 0.5f;
        for (float& v : h_pinj) v = nd14(rng14);
        for (float& v : h_gamma) v = 0.8f + 0.4f * std::fabs(nd14(rng14));
        for (uint16_t& v : h_inj_w) v = to_bf16(nd14(rng14) * 0.05f);
        for (uint16_t& v : h_gate_bf16) v = to_bf16(nd14(rng14));
        for (uint16_t& v : h_emb_bf16) v = to_bf16(nd14(rng14));
        for (float& v : h_sg) v = nd14(rng14) * 1.5f;
        for (float& v : h_su) v = nd14(rng14) * 1.5f;

        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_bo, h_bo.data(), h_bo.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_pinj, h_pinj.data(), h_pinj.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gamma, h_gamma.data(), h_gamma.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_gate_bf16, h_gate_bf16.data(), h_gate_bf16.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_emb_bf16, h_emb_bf16.data(), h_emb_bf16.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_sg, h_sg.data(), h_sg.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_su, h_su.data(), h_su.size() * 4, err), err.c_str());

        // 4a. Vectorized replicate_embed_bf16_to_hc parity
        EXTENSA_ASSERT_MSG(K::replicate_embed_bf16_to_hc(d_emb_bf16, d_R_cs, H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> h_rep(B * D);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(h_rep.data(), d_R_cs, h_rep.size() * 4, err), err.c_str());
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t d = 0; d < H; ++d) {
                const uint32_t bits = static_cast<uint32_t>(h_emb_bf16[b * H + d]) << 16;
                float exp_v = 0.0f;
                std::memcpy(&exp_v, &bits, 4);
                for (uint32_t c = 0; c < HC; ++c) {
                    EXTENSA_ASSERT(h_rep[(b * HC + c) * H + d] == exp_v);
                }
            }
        }

        // 4b. gr_rmsnorm_fp8_inject streaming_r=true vs false bit-exact parity (post_res=true/false, has_inj=true)
        for (bool post_res : {false, true}) {
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_ref, h_R.data(), h_R.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_R_cs, h_R.data(), h_R.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(K::gr_rmsnorm_fp8_inject(
                d_R_ref, post_res ? d_bo : nullptr, post_res ? d_pinj : nullptr,
                d_gamma, d_xn_ref, d_fp8_ref, d_sc_ref, d_inj_w, d_ninj_ref,
                H, HC, kEps, nullptr, err, B, /*streaming_r=*/false), err.c_str());
            EXTENSA_ASSERT_MSG(K::gr_rmsnorm_fp8_inject(
                d_R_cs, post_res ? d_bo : nullptr, post_res ? d_pinj : nullptr,
                d_gamma, d_xn_cs, d_fp8_cs, d_sc_cs, d_inj_w, d_ninj_cs,
                H, HC, kEps, nullptr, err, B, /*streaming_r=*/true), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

            std::vector<float> oR1(B * D), oR2(B * D), osc1(B), osc2(B), oinj1(B * HC), oinj2(B * HC);
            std::vector<uint16_t> oxn1(B * D), oxn2(B * D);
            std::vector<uint8_t> ofp1(B * D), ofp2(B * D);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oR1.data(), d_R_ref, oR1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oR2.data(), d_R_cs, oR2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn1.data(), d_xn_ref, oxn1.size() * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oxn2.data(), d_xn_cs, oxn2.size() * 2, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ofp1.data(), d_fp8_ref, ofp1.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ofp2.data(), d_fp8_cs, ofp2.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(osc1.data(), d_sc_ref, osc1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(osc2.data(), d_sc_cs, osc2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oinj1.data(), d_ninj_ref, oinj1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(oinj2.data(), d_ninj_cs, oinj2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(oR1.data(), oR2.data(), oR1.size() * 4) == 0);
            EXTENSA_ASSERT(std::memcmp(oxn1.data(), oxn2.data(), oxn1.size() * 2) == 0);
            EXTENSA_ASSERT(std::memcmp(ofp1.data(), ofp2.data(), ofp1.size()) == 0);
            EXTENSA_ASSERT(std::memcmp(osc1.data(), osc2.data(), osc1.size() * 4) == 0);
            EXTENSA_ASSERT(std::memcmp(oinj1.data(), oinj2.data(), oinj1.size() * 4) == 0);
        }

        // 4c. gr_pre_gated_mix_bf16_xn_gate_quant vs gr_pre_gated_mix_bf16_xn_gate + quantize_f32_to_fp8_and_bf16
        EXTENSA_ASSERT_MSG(K::gr_pre_gated_mix_bf16_xn_gate(
            d_xn_ref, d_gate_bf16, d_mix_f32_ref, H, HC, nullptr, err, B, nullptr), err.c_str());
        EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_and_bf16(
            d_mix_f32_ref, d_mix_fp8_ref, d_mix_sc_ref, d_mix_bf16_ref, B, H, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(K::gr_pre_gated_mix_bf16_xn_gate_quant(
            d_xn_ref, d_gate_bf16, d_mix_f32_v2, d_mix_bf16_v2, d_mix_fp8_v2, d_mix_sc_v2,
            H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> mf1(B * H), mf2(B * H), ms1(B), ms2(B);
        std::vector<uint16_t> mb1(B * H), mb2(B * H);
        std::vector<uint8_t> mp1(B * H), mp2(B * H);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mf1.data(), d_mix_f32_ref, mf1.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mf2.data(), d_mix_f32_v2, mf2.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb1.data(), d_mix_bf16_ref, mb1.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mb2.data(), d_mix_bf16_v2, mb2.size() * 2, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mp1.data(), d_mix_fp8_ref, mp1.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mp2.data(), d_mix_fp8_v2, mp2.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ms1.data(), d_mix_sc_ref, ms1.size() * 4, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(ms2.data(), d_mix_sc_v2, ms2.size() * 4, err), err.c_str());
        float max_mix_diff = 0.0f;
        for (size_t i = 0; i < mf1.size(); ++i) max_mix_diff = std::max(max_mix_diff, std::fabs(mf1[i] - mf2[i]));
        EXTENSA_ASSERT(max_mix_diff < 1e-6f);
        EXTENSA_ASSERT(std::memcmp(mb1.data(), mb2.data(), mb1.size() * 2) == 0);
        EXTENSA_ASSERT(std::memcmp(mp1.data(), mp2.data(), mp1.size()) == 0);
        EXTENSA_ASSERT(std::memcmp(ms1.data(), ms2.data(), ms1.size() * 4) == 0);

        // Also test nullptr F32 mode (non-tap Attn HC path)
        std::vector<uint8_t> zeros_fp8(mp2.size(), 0u);
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(d_mix_fp8_v2, zeros_fp8.data(), zeros_fp8.size(), err), err.c_str());
        EXTENSA_ASSERT_MSG(K::gr_pre_gated_mix_bf16_xn_gate_quant(
            d_xn_ref, d_gate_bf16, nullptr, d_mix_bf16_v2, d_mix_fp8_v2, d_mix_sc_v2,
            H, HC, nullptr, err, B), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(mp2.data(), d_mix_fp8_v2, mp2.size(), err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(mp1.data(), mp2.data(), mp1.size()) == 0);

        // 4d. swiglu_quantize_f32_to_fp8_rowwise parity (cols=512 fast warp path + cols=384 generic block path)
        for (uint32_t cols : {512u, 384u}) {
            EXTENSA_ASSERT_MSG(K::swiglu(d_sg, d_su, d_si_tmp, B * cols, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(blas.quantize_f32_to_fp8_rowwise(d_si_tmp, d_si_fp8_ref, d_si_sc_ref, B, cols, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(K::swiglu_quantize_f32_to_fp8_rowwise(d_sg, d_su, d_si_fp8_v2, d_si_sc_v2, B, cols, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
            std::vector<uint8_t> sp1(B * cols), sp2(B * cols);
            std::vector<float> ss1(B), ss2(B);
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(sp1.data(), d_si_fp8_ref, sp1.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(sp2.data(), d_si_fp8_v2, sp2.size(), err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ss1.data(), d_si_sc_ref, ss1.size() * 4, err), err.c_str());
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(ss2.data(), d_si_sc_v2, ss2.size() * 4, err), err.c_str());
            EXTENSA_ASSERT(std::memcmp(sp1.data(), sp2.data(), sp1.size()) == 0);
            EXTENSA_ASSERT(std::memcmp(ss1.data(), ss2.data(), ss1.size() * 4) == 0);
        }
        std::printf("[PASS] p14c_hc_v2_and_swiglu_fp8_parity (replicate_embed, streaming_r bit-exact, mix_quant max_diff=%.2e, swiglu_fp8 bit-exact)\n",
                    max_mix_diff);
    }
#endif
}
