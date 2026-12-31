// GPU unit tests & microbench for Mistral 5 Blackwell sm_120a full-rate mxf4nvf4 prefill GEMMs:
//   - EXTENSA_M5_PREFILL_FP4 env mode parsing and alignment/format guards
//   - Block-32 MXFP4 activation quantizer (2-candidate exact L2 MSE UE8M0)
//   - scale_vec::2X MXFP4 grouped MoE prefill (exact E2M1 non-uniform-scale parity, Nano/Flash shapes,
//     multi-wave reuse, deterministic 2^26 fixed-point det_acc parity)
//   - scale_vec::4X NVFP4 dense prefill + TMA (exact E2M1/UE4M3 parity, TMA vs cp.async bit-exactness,
//     fused RHT-128 & unrotated Mistral 5 dense shapes, prequant reuse, streaming cols > 4096)
//   - Paired compute microbench vs QMMA.SF W4A8 MoE and cuBLASLt FP8 dense prefill

#include "extensa/core/win_compat.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemm_blackwell_mxfp4.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "extensa/ops/gemv_nvfp4.hpp"
#include "extensa/ops/rht128.cuh"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ops = extensa::ops;

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_OK(expr)                                                                           \
    do {                                                                                         \
        if (!(expr)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s (err=%s)\n", __FILE__, __LINE__, #expr,         \
                         err.c_str());                                                           \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_COND(cond, ...)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d (%s): ", __FILE__, __LINE__, #cond);                \
            std::fprintf(stderr, __VA_ARGS__);                                                   \
            std::fprintf(stderr, "\n");                                                          \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float host_ue8m0_to_f32(uint8_t e) {
    const uint32_t u = static_cast<uint32_t>(e) << 23;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float host_fp8_e4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 q;
    q.__x = b;
    return static_cast<float>(q);
}

uint8_t host_f32_to_fp8_e4m3(float v) {
    __nv_fp8_e4m3 q(v);
    return q.__x;
}

double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

size_t count_bit_diffs(const float* a, const float* b, size_t n) {
    size_t diffs = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua != ub) ++diffs;
    }
    return diffs;
}

void host_pack_mxfp4_matrix(const std::vector<float>& src,
                            uint32_t rows,
                            uint32_t cols,
                            std::vector<uint8_t>& dst_data,
                            std::vector<uint8_t>& dst_sc) {
    dst_data.assign(static_cast<size_t>(rows) * (cols >> 1), 0u);
    dst_sc.assign(static_cast<size_t>(rows) * (cols >> 5), 127u);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t blk = 0u; blk < (cols >> 5); ++blk) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) {
                amax = std::fmax(amax, std::fabs(src[static_cast<size_t>(r) * cols + blk * 32u + j]));
            }
            uint8_t e = 127u;
            if (amax > 0.0f) {
                const float ratio = std::fmax(amax / 6.0f, 1e-30f);
                uint32_t u = 0;
                std::memcpy(&u, &ratio, 4);
                const int ei = std::clamp(static_cast<int>((u + 0x007FFFFFu) >> 23), 1, 253);
                e = static_cast<uint8_t>(ei);
            }
            dst_sc[static_cast<size_t>(r) * (cols >> 5) + blk] = e;
            const float inv = 1.0f / host_ue8m0_to_f32(e);
            for (uint32_t j = 0u; j < 32u; j += 2u) {
                auto enc = [](float x) -> uint8_t {
                    const uint8_t s = (x < 0.0f) ? 8u : 0u;
                    const float ax = std::fabs(x);
                    uint8_t m = 7u;
                    if (ax < 0.25f) m = 0u;
                    else if (ax < 0.75f) m = 1u;
                    else if (ax < 1.25f) m = 2u;
                    else if (ax < 1.75f) m = 3u;
                    else if (ax < 2.50f) m = 4u;
                    else if (ax < 3.50f) m = 5u;
                    else if (ax < 5.00f) m = 6u;
                    return static_cast<uint8_t>(s | m);
                };
                const uint8_t lo = enc(src[static_cast<size_t>(r) * cols + blk * 32u + j] * inv);
                const uint8_t hi = enc(src[static_cast<size_t>(r) * cols + blk * 32u + j + 1u] * inv);
                dst_data[static_cast<size_t>(r) * (cols >> 1) + blk * 16u + (j >> 1)] =
                    static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

void check_env_and_guards() {
    const char* prev_raw = std::getenv("EXTENSA_M5_PREFILL_FP4");
    const bool had_prev = (prev_raw != nullptr);
    const std::string prev_val = had_prev ? std::string(prev_raw) : std::string();

    auto restore = [&]() {
        if (had_prev) extensa::compat::set_env("EXTENSA_M5_PREFILL_FP4", prev_val.c_str());
        else extensa::compat::unset_env("EXTENSA_M5_PREFILL_FP4");
    };

    extensa::compat::unset_env("EXTENSA_M5_PREFILL_FP4");
    CHECK_COND(ops::m5_prefill_fp4_mode() == ops::M5PrefillFp4Mode::Auto, "unset must map to Auto");

    extensa::compat::set_env("EXTENSA_M5_PREFILL_FP4", "0");
    CHECK_COND(ops::m5_prefill_fp4_mode() == ops::M5PrefillFp4Mode::Off, "0 must map to Off");
    CHECK_COND(!ops::m5_prefill_fp4_moe_enabled() && !ops::m5_prefill_fp4_dense_enabled(),
               "Off must disable both MoE and Dense");

    extensa::compat::set_env("EXTENSA_M5_PREFILL_FP4", "1");
    CHECK_COND(ops::m5_prefill_fp4_mode() == ops::M5PrefillFp4Mode::All, "1 must map to All");

    extensa::compat::set_env("EXTENSA_M5_PREFILL_FP4", "moe");
    CHECK_COND(ops::m5_prefill_fp4_mode() == ops::M5PrefillFp4Mode::MoeOnly, "moe must map to MoeOnly");
    CHECK_COND(!ops::m5_prefill_fp4_dense_enabled(), "MoeOnly must disable dense");

    extensa::compat::set_env("EXTENSA_M5_PREFILL_FP4", "dense");
    CHECK_COND(ops::m5_prefill_fp4_mode() == ops::M5PrefillFp4Mode::DenseOnly, "dense must map to DenseOnly");
    CHECK_COND(!ops::m5_prefill_fp4_moe_enabled(), "DenseOnly must disable MoE");

    extensa::compat::set_env("EXTENSA_M5_PREFILL_FP4", "auto");
    CHECK_COND(ops::m5_prefill_fp4_mode() == ops::M5PrefillFp4Mode::Auto, "auto must map to Auto");
    restore();

    // Verify alignment/format guards fail cleanly without launching invalid kernels.
    std::string err;
    ops::Nvfp4Matrix bad_w{};
    bad_w.rows = 128u;
    bad_w.cols = 128u;
    bad_w.colmajor = true;
    CHECK_COND(!ops::nvfp4_prefill_dense_gemm_prequant(bad_w, nullptr, nullptr, nullptr, nullptr, 64u, nullptr, err),
               "colmajor or null matrix must be rejected");
    CHECK_COND(!err.empty(), "rejected call must populate err");

    // Verify 16-byte alignment guard on x_data_dev and w.data with valid device buffers offset by 8 bytes
    // across BOTH TMA (force_cpasync=false) and cp.async (force_cpasync=true) paths.
    {
        constexpr uint32_t kGuardBatch = 64u;
        constexpr uint32_t kGuardRows = 128u;
        constexpr uint32_t kGuardCols = 128u;
        uint8_t *d_xd = nullptr, *d_xgs = nullptr, *d_wd = nullptr, *d_wgs = nullptr;
        float *d_xrs = nullptr, *d_wrs = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_xd, kGuardBatch * (kGuardCols >> 1) + 16u));
        CHECK_CUDA(cudaMalloc(&d_xgs, kGuardBatch * (kGuardCols >> 4) + 16u));
        CHECK_CUDA(cudaMalloc(&d_wd, kGuardRows * (kGuardCols >> 1) + 16u));
        CHECK_CUDA(cudaMalloc(&d_wgs, kGuardRows * (kGuardCols >> 4) + 16u));
        CHECK_CUDA(cudaMalloc(&d_xrs, kGuardBatch * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wrs, kGuardRows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, kGuardBatch * kGuardRows * sizeof(float)));

        for (bool force_cp : {false, true}) {
            ops::Nvfp4Matrix w_aligned{d_wd, d_wgs, d_wrs, kGuardRows, kGuardCols, false};
            err.clear();
            CHECK_COND(!ops::nvfp4_prefill_dense_gemm_prequant(w_aligned, d_xd + 8u, d_xgs, d_xrs, d_y, kGuardBatch,
                                                               nullptr, err, force_cp),
                       "8B-misaligned x_data_dev must be rejected (force_cpasync=%d)", force_cp ? 1 : 0);
            CHECK_COND(err.find("16-byte aligned") != std::string::npos,
                       "unexpected error for misaligned x_data_dev: %s", err.c_str());

            ops::Nvfp4Matrix w_misaligned{d_wd + 8u, d_wgs, d_wrs, kGuardRows, kGuardCols, false};
            err.clear();
            CHECK_COND(!ops::nvfp4_prefill_dense_gemm_prequant(w_misaligned, d_xd, d_xgs, d_xrs, d_y, kGuardBatch,
                                                               nullptr, err, force_cp),
                       "8B-misaligned w.data must be rejected (force_cpasync=%d)", force_cp ? 1 : 0);
            CHECK_COND(err.find("16-byte aligned") != std::string::npos,
                       "unexpected error for misaligned w.data: %s", err.c_str());
        }

        CHECK_CUDA(cudaFree(d_xd));
        CHECK_CUDA(cudaFree(d_xgs));
        CHECK_CUDA(cudaFree(d_wd));
        CHECK_CUDA(cudaFree(d_wgs));
        CHECK_CUDA(cudaFree(d_xrs));
        CHECK_CUDA(cudaFree(d_wrs));
        CHECK_CUDA(cudaFree(d_y));
    }

    std::printf("[fp4_prefill] PASS env toggle & argument guards\n");
}

void check_mxfp4_quant_accuracy() {
    constexpr uint32_t kRows = 64u;
    constexpr uint32_t kCols = 768u;
    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> h_src(kRows * kCols);
    for (float& v : h_src) v = dist(rng);
    // Block 0: all zeros.
    for (uint32_t c = 0u; c < 32u; ++c) h_src[c] = 0.0f;
    // Block 1: exact E2M1 values * 2.0f.
    for (uint32_t c = 0u; c < 32u; ++c) h_src[32u + c] = kE2M1Lut[c & 15u] * 2.0f;
    // Block 2: 31 small values + 1 heavy outlier (tests 2-candidate MSE beating naive e_ceil!).
    for (uint32_t c = 0u; c < 31u; ++c) h_src[64u + c] = 0.35f * ((c & 1u) ? 1.0f : -1.0f);
    h_src[64u + 31u] = 4.2f;

    float* d_src = nullptr;
    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_src, h_src.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_fp4, kRows * (kCols >> 1)));
    CHECK_CUDA(cudaMalloc(&d_sc, kRows * (kCols >> 5)));
    CHECK_CUDA(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    CHECK_OK(ops::mxfp4_quantize_act_f32_to_mxfp4(d_src, d_fp4, d_sc, kRows, kCols, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> h_fp4(kRows * (kCols >> 1));
    std::vector<uint8_t> h_sc(kRows * (kCols >> 5));
    CHECK_CUDA(cudaMemcpy(h_fp4.data(), d_fp4, h_fp4.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc.data(), d_sc, h_sc.size(), cudaMemcpyDeviceToHost));

    std::vector<float> h_rec(kRows * kCols);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t blk = 0u; blk < (kCols >> 5); ++blk) {
            const uint8_t e = h_sc[r * (kCols >> 5) + blk];
            CHECK_COND(e >= 1u && e <= 253u, "UE8M0 scale out of valid range: %u", e);
            const float s = host_ue8m0_to_f32(e);
            for (uint32_t j = 0u; j < 32u; j += 2u) {
                const uint8_t b = h_fp4[r * (kCols >> 1) + blk * 16u + (j >> 1)];
                h_rec[r * kCols + blk * 32u + j + 0u] = kE2M1Lut[b & 0xFu] * s;
                h_rec[r * kCols + blk * 32u + j + 1u] = kE2M1Lut[b >> 4] * s;
            }
        }
    }

    // Check exact zero block & exact E2M1 block.
    for (uint32_t c = 0u; c < 32u; ++c) {
        CHECK_COND(h_rec[c] == 0.0f, "zero block mismatch at %u: %g", c, h_rec[c]);
        CHECK_COND(std::fabs(h_rec[32u + c] - h_src[32u + c]) < 1e-6f,
                   "exact E2M1 block mismatch at %u: got=%g want=%g", c, h_rec[32u + c], h_src[32u + c]);
    }
    const double cos_sim = cosine_similarity(h_src, h_rec);
    CHECK_COND(cos_sim > 0.980, "MXFP4 activation quantizer cosine too low: %.6f", cos_sim);

    CHECK_CUDA(cudaFree(d_src));
    CHECK_CUDA(cudaFree(d_fp4));
    CHECK_CUDA(cudaFree(d_sc));
    std::printf("[fp4_prefill] PASS mxfp4_quantize_act_f32_to_mxfp4 (cos=%.6f)\n", cos_sim);
}

// Exact-E2M1 non-uniform-scale parity test: every lane, Bid, TidA, TidB, swz64, __byte_perm, and
// coalesced float2 atomic index is verified with non-uniform UE8M0 scales and exact E2M1 operands.
void check_moe_exact_indexing_parity() {
    constexpr uint32_t kL = 256u;
    constexpr uint32_t kI = 256u;
    constexpr uint32_t kBatch = 135u;  // exercises TM=128 full tile + partial tail tile (7 tokens)!
    constexpr float kClamp = 16.0f;
    const auto layout = ops::MxFp4ExpertLayout::packed(kL, kI);

    std::mt19937 rng(777u);
    std::uniform_int_distribution<int> e_dist(124, 128);  // scales 2^-3 .. 2^1
    std::uniform_int_distribution<int> q_dist(0, 15);

    // Build 2 experts with distinct non-uniform UE8M0 scales per 32-element K block and per row.
    std::vector<uint8_t> h_slot0(layout.slot_bytes), h_slot1(layout.slot_bytes);
    auto fill_slot = [&](std::vector<uint8_t>& s) {
        for (size_t i = 0; i < static_cast<size_t>(kI) * (kL >> 1); ++i)
            s[layout.w1_data_off + i] = static_cast<uint8_t>(q_dist(rng) | (q_dist(rng) << 4));
        for (size_t i = 0; i < static_cast<size_t>(kI) * (kL >> 5); ++i)
            s[layout.w1_scale_off + i] = static_cast<uint8_t>(e_dist(rng));
        for (size_t i = 0; i < static_cast<size_t>(kL) * (kI >> 1); ++i)
            s[layout.w2_data_off + i] = static_cast<uint8_t>(q_dist(rng) | (q_dist(rng) << 4));
        for (size_t i = 0; i < static_cast<size_t>(kL) * (kI >> 5); ++i)
            s[layout.w2_scale_off + i] = static_cast<uint8_t>(e_dist(rng));
    };
    fill_slot(h_slot0);
    fill_slot(h_slot1);

    // Build exact-E2M1 inputs x [kBatch, kL] with non-uniform power-of-2 scales per block-32 so
    // quantize_f32_to_mxfp4 reproduces x with ZERO quantization error!
    std::vector<float> h_x(kBatch * kL, 0.0f);
    for (uint32_t t = 0u; t < kBatch; ++t) {
        for (uint32_t blk = 0u; blk < (kL >> 5); ++blk) {
            const float sc = host_ue8m0_to_f32(static_cast<uint8_t>(124 + ((t + blk) & 3u)));
            // Include at least one +/-6.0*sc so e_ceil matches `sc` uniquely.
            h_x[t * kL + blk * 32u + 0u] = 6.0f * sc * ((t & 1u) ? 1.0f : -1.0f);
            for (uint32_t j = 1u; j < 32u; ++j) {
                h_x[t * kL + blk * 32u + j] = kE2M1Lut[q_dist(rng)] * sc;
            }
        }
    }

    // Expert 0 gets all 135 tokens (TM=128 -> 2 tiles: 128 + 7), Expert 1 gets 37 tokens (1 tile).
    const uint32_t cnt0 = kBatch, cnt1 = 37u;
    const uint32_t total_pairs = cnt0 + cnt1;
    std::vector<uint32_t> h_off = {0u, cnt0};
    std::vector<uint32_t> h_cnt = {cnt0, cnt1};
    std::vector<uint32_t> h_ptok(total_pairs);
    std::vector<float> h_pw(total_pairs);
    for (uint32_t i = 0u; i < cnt0; ++i) {
        h_ptok[i] = i;
        h_pw[i] = 0.6f + 0.002f * static_cast<float>(i % 13u);
    }
    for (uint32_t i = 0u; i < cnt1; ++i) {
        h_ptok[cnt0 + i] = (i * 3u) % kBatch;
        h_pw[cnt0 + i] = 0.35f;
    }

    uint8_t *d_s0 = nullptr, *d_s1 = nullptr;
    const uint8_t** d_slots = nullptr;
    uint32_t *d_off = nullptr, *d_cnt = nullptr, *d_ptok = nullptr;
    float *d_pw = nullptr, *d_x = nullptr, *d_out_fp4 = nullptr, *d_out_ref = nullptr;
    void *d_ws_fp4 = nullptr, *d_ws_ref = nullptr;

    CHECK_CUDA(cudaMalloc(&d_s0, layout.slot_bytes));
    CHECK_CUDA(cudaMalloc(&d_s1, layout.slot_bytes));
    CHECK_CUDA(cudaMalloc(&d_slots, 2u * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_off, 2u * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_cnt, 2u * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ptok, total_pairs * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_pw, total_pairs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_fp4, kBatch * kL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, kBatch * kL * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ws_fp4, ops::mxfp4_prefill_w4a4_scratch_bytes(kBatch, total_pairs, 2u, kL, kI)));
    CHECK_CUDA(cudaMalloc(&d_ws_ref, ops::mxfp4_grouped_scratch_bytes(kBatch, total_pairs, kL, kI,
                                                                      ops::MxFp4Path::PortableW4A16)));

    const uint8_t* h_slot_ptrs[2] = {d_s0, d_s1};
    CHECK_CUDA(cudaMemcpy(d_s0, h_slot0.data(), layout.slot_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s1, h_slot1.data(), layout.slot_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slot_ptrs, sizeof(h_slot_ptrs), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), 2u * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), 2u * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ptok, h_ptok.data(), total_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pw, h_pw.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, 2u, d_ptok, d_pw, d_x, d_ws_fp4,
                                                   d_out_fp4, kBatch, total_pairs, layout, kClamp, nullptr, err));
    CHECK_OK(ops::mxfp4_experts_batch_grouped(d_slots, d_off, d_cnt, 2u, d_ptok, d_pw, d_x, d_ws_ref, d_out_ref,
                                              kBatch, total_pairs, layout, kClamp, nullptr, err,
                                              ops::MxFp4Path::PortableW4A16));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_fp4(kBatch * kL), h_ref(kBatch * kL);
    CHECK_CUDA(cudaMemcpy(h_fp4.data(), d_out_fp4, h_fp4.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < h_fp4.size(); ++i) {
        CHECK_COND(std::isfinite(h_fp4[i]), "non-finite W4A4 MoE output at %zu", i);
    }
    const double cos_sim = cosine_similarity(h_fp4, h_ref);
    CHECK_COND(cos_sim > 0.985, "exact-input W4A4 MoE vs PortableW4A16 cosine too low: %.6f", cos_sim);

    // Also compare GPU W4A4 directly against exact CPU FP64 simulation of block-32 MXFP4
    // (2-candidate UE8M0 MSE on x and ReLU^2 intermediate) to prove 0-bug indexing across every lane!
    auto host_quant_mxfp4_row = [](const float* src, uint32_t cols, std::vector<float>& dst) {
        dst.resize(cols);
        for (uint32_t blk = 0u; blk < (cols >> 5); ++blk) {
            float amax = 0.0f;
            for (uint32_t j = 0u; j < 32u; ++j) amax = std::fmax(amax, std::fabs(src[blk * 32u + j]));
            if (!(amax > 0.0f)) {
                for (uint32_t j = 0u; j < 32u; ++j) dst[blk * 32u + j] = 0.0f;
                continue;
            }
            const float ratio = std::fmax(amax * (1.0f / 6.0f), 1e-30f);
            uint32_t ru = 0;
            std::memcpy(&ru, &ratio, 4);
            const int e0 = std::clamp(static_cast<int>((ru + 0x007FFFFFu) >> 23), 1, 253);
            const int e1 = std::max(1, e0 - 1);
            auto eval_e = [&](int ei, float out32[32]) -> double {
                const float sc = host_ue8m0_to_f32(static_cast<uint8_t>(ei));
                const float inv = host_ue8m0_to_f32(static_cast<uint8_t>(254 - ei));
                double mse = 0.0;
                for (uint32_t j = 0u; j < 32u; ++j) {
                    const float v = src[blk * 32u + j];
                    const float ax = std::fabs(v * inv);
                    float mv = 6.0f;
                    if (ax < 0.25f) mv = 0.0f;
                    else if (ax < 0.75f) mv = 0.5f;
                    else if (ax < 1.25f) mv = 1.0f;
                    else if (ax < 1.75f) mv = 1.5f;
                    else if (ax < 2.50f) mv = 2.0f;
                    else if (ax < 3.50f) mv = 3.0f;
                    else if (ax < 5.00f) mv = 4.0f;
                    const float qv = ((v * inv) < 0.0f ? -mv : mv) * sc;
                    out32[j] = qv;
                    const double d = static_cast<double>(qv) - static_cast<double>(v);
                    mse += d * d;
                }
                return mse;
            };
            float q0[32], q1[32];
            const double m0 = eval_e(e0, q0);
            const double m1 = (e1 != e0) ? eval_e(e1, q1) : m0;
            const float* best = (e1 != e0 && m1 < m0) ? q1 : q0;
            for (uint32_t j = 0u; j < 32u; ++j) dst[blk * 32u + j] = best[j];
        }
    };
    auto dequant_slot_mat = [](const std::vector<uint8_t>& slot, uint64_t doff, uint64_t soff, uint32_t rows,
                               uint32_t cols) {
        std::vector<float> mat(static_cast<size_t>(rows) * cols);
        for (uint32_t r = 0u; r < rows; ++r) {
            for (uint32_t blk = 0u; blk < (cols >> 5); ++blk) {
                const float sc = host_ue8m0_to_f32(slot[soff + static_cast<size_t>(r) * (cols >> 5) + blk]);
                for (uint32_t j = 0u; j < 32u; j += 2u) {
                    const uint8_t b = slot[doff + static_cast<size_t>(r) * (cols >> 1) + blk * 16u + (j >> 1)];
                    mat[static_cast<size_t>(r) * cols + blk * 32u + j + 0u] = kE2M1Lut[b & 0xFu] * sc;
                    mat[static_cast<size_t>(r) * cols + blk * 32u + j + 1u] = kE2M1Lut[b >> 4] * sc;
                }
            }
        }
        return mat;
    };
    const std::vector<float> s0_w1 = dequant_slot_mat(h_slot0, layout.w1_data_off, layout.w1_scale_off, kI, kL);
    const std::vector<float> s0_w2 = dequant_slot_mat(h_slot0, layout.w2_data_off, layout.w2_scale_off, kL, kI);
    const std::vector<float> s1_w1 = dequant_slot_mat(h_slot1, layout.w1_data_off, layout.w1_scale_off, kI, kL);
    const std::vector<float> s1_w2 = dequant_slot_mat(h_slot1, layout.w2_data_off, layout.w2_scale_off, kL, kI);
    std::vector<float> h_x_q(kBatch * kL), tmp_q;
    for (uint32_t t = 0u; t < kBatch; ++t) {
        host_quant_mxfp4_row(h_x.data() + t * kL, kL, tmp_q);
        std::memcpy(h_x_q.data() + t * kL, tmp_q.data(), kL * sizeof(float));
    }
    std::vector<float> h_gold_w4a4(kBatch * kL, 0.0f), inter_raw(kI), inter_q(kI);
    for (uint32_t p = 0u; p < total_pairs; ++p) {
        const bool is_e0 = (p < cnt0);
        const auto& w1 = is_e0 ? s0_w1 : s1_w1;
        const auto& w2 = is_e0 ? s0_w2 : s1_w2;
        const uint32_t tok = h_ptok[p];
        const float pw = h_pw[p];
        for (uint32_t r = 0u; r < kI; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < kL; ++c) acc += static_cast<double>(w1[r * kL + c]) * h_x_q[tok * kL + c];
            const float x = static_cast<float>(acc);
            float y = 0.0f;
            if (x > 0.0f) {
                const float clamped = std::fmin(std::fmax(0.0f, kClamp * std::tanh(x / kClamp)), kClamp);
                y = clamped * clamped;
            }
            inter_raw[r] = y;
        }
        host_quant_mxfp4_row(inter_raw.data(), kI, inter_q);
        for (uint32_t r = 0u; r < kL; ++r) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < kI; ++c) acc += static_cast<double>(w2[r * kI + c]) * inter_q[c];
            h_gold_w4a4[tok * kL + r] += pw * static_cast<float>(acc);
        }
    }
    const double cos_exact_w4a4 = cosine_similarity(h_fp4, h_gold_w4a4);
    if (!(cos_exact_w4a4 > 0.99999)) {
        std::vector<float> t0_g(h_fp4.begin(), h_fp4.begin() + 128u * kL);
        std::vector<float> t0_r(h_gold_w4a4.begin(), h_gold_w4a4.begin() + 128u * kL);
        std::vector<float> t1_g(h_fp4.begin() + 128u * kL, h_fp4.end());
        std::vector<float> t1_r(h_gold_w4a4.begin() + 128u * kL, h_gold_w4a4.end());
        std::fprintf(stderr, "DIAG exact_w4a4: full=%.8f tok[0..127]=%.8f tok[128..134]=%.8f\n",
                     cos_exact_w4a4, cosine_similarity(t0_g, t0_r), cosine_similarity(t1_g, t1_r));
        int printed = 0;
        for (uint32_t t = 0u; t < kBatch && printed < 6; ++t) {
            for (uint32_t c = 0u; c < kL && printed < 6; ++c) {
                const float g = h_fp4[t * kL + c], r = h_gold_w4a4[t * kL + c];
                if (std::fabs(g - r) > 0.05f * (1.0f + std::fabs(r))) {
                    std::fprintf(stderr, "  diff tok=%u col=%u gpu=%.6f cpu=%.6f\n", t, c, g, r);
                    ++printed;
                }
            }
        }
    }
    CHECK_COND(cos_exact_w4a4 > 0.99999, "GPU W4A4 vs exact CPU W4A4 simulation cos=%.8f", cos_exact_w4a4);

    CHECK_CUDA(cudaFree(d_s0));
    CHECK_CUDA(cudaFree(d_s1));
    CHECK_CUDA(cudaFree(d_slots));
    CHECK_CUDA(cudaFree(d_off));
    CHECK_CUDA(cudaFree(d_cnt));
    CHECK_CUDA(cudaFree(d_ptok));
    CHECK_CUDA(cudaFree(d_pw));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_fp4));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_ws_fp4));
    CHECK_CUDA(cudaFree(d_ws_ref));
    std::printf("[fp4_prefill] PASS MoE non-uniform-scale indexing parity (cos_w4a16=%.6f cos_exact_w4a4=%.8f)\n",
                cos_sim, cos_exact_w4a4);
}

void check_moe_shape_multiwave_and_det(const char* label,
                                       uint32_t latent_dim,
                                       uint32_t inter_dim,
                                       uint32_t batch,
                                       uint32_t num_experts,
                                       uint32_t top_k) {
    const auto layout = ops::MxFp4ExpertLayout::packed(latent_dim, inter_dim);
    std::mt19937 rng(1234u + latent_dim + batch);
    std::normal_distribution<float> w_dist(0.0f, 0.04f);
    std::normal_distribution<float> x_dist(0.0f, 0.6f);

    std::vector<uint8_t> h_slots_blob(static_cast<size_t>(num_experts) * layout.slot_bytes);
    std::vector<float> tmp_w1(static_cast<size_t>(inter_dim) * latent_dim);
    std::vector<float> tmp_w2(static_cast<size_t>(latent_dim) * inter_dim);
    std::vector<uint8_t> d1, s1, d2, s2;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        for (float& v : tmp_w1) v = w_dist(rng);
        for (float& v : tmp_w2) v = w_dist(rng);
        host_pack_mxfp4_matrix(tmp_w1, inter_dim, latent_dim, d1, s1);
        host_pack_mxfp4_matrix(tmp_w2, latent_dim, inter_dim, d2, s2);
        uint8_t* base = h_slots_blob.data() + static_cast<size_t>(e) * layout.slot_bytes;
        std::memcpy(base + layout.w1_data_off, d1.data(), d1.size());
        std::memcpy(base + layout.w1_scale_off, s1.data(), s1.size());
        std::memcpy(base + layout.w2_data_off, d2.data(), d2.size());
        std::memcpy(base + layout.w2_scale_off, s2.data(), s2.size());
    }

    std::vector<float> h_x(static_cast<size_t>(batch) * latent_dim);
    for (float& v : h_x) v = x_dist(rng);

    const uint32_t total_pairs = batch * top_k;
    std::vector<std::vector<uint32_t>> by_exp(num_experts);
    std::vector<std::vector<float>> by_w(num_experts);
    for (uint32_t t = 0u; t < batch; ++t) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = (t * 7u + k * 3u) % num_experts;
            by_exp[e].push_back(t);
            by_w[e].push_back(1.0f / static_cast<float>(top_k));
        }
    }

    std::vector<uint32_t> h_off(num_experts), h_cnt(num_experts), h_ptok, h_off_w0, h_cnt_w0, h_off_w1, h_cnt_w1;
    std::vector<float> h_pw;
    uint32_t cur = 0u;
    for (uint32_t e = 0u; e < num_experts; ++e) {
        h_off[e] = cur;
        h_cnt[e] = static_cast<uint32_t>(by_exp[e].size());
        h_ptok.insert(h_ptok.end(), by_exp[e].begin(), by_exp[e].end());
        h_pw.insert(h_pw.end(), by_w[e].begin(), by_w[e].end());
        cur += h_cnt[e];
    }

    // Two-wave split (half experts in wave 0, half in wave 1) matching bulk_experts() multi-wave contract.
    const uint32_t split_e = num_experts / 2u;
    const uint32_t wave0_pairs = h_off[split_e];
    const uint32_t wave1_pairs = total_pairs - wave0_pairs;
    for (uint32_t e = 0u; e < split_e; ++e) {
        h_off_w0.push_back(h_off[e]);
        h_cnt_w0.push_back(h_cnt[e]);
    }
    for (uint32_t e = split_e; e < num_experts; ++e) {
        h_off_w1.push_back(h_off[e] - wave0_pairs);
        h_cnt_w1.push_back(h_cnt[e]);
    }

    uint8_t* d_blob = nullptr;
    const uint8_t** d_slots = nullptr;
    uint32_t *d_off = nullptr, *d_cnt = nullptr, *d_off1 = nullptr, *d_cnt1 = nullptr, *d_ptok = nullptr;
    float *d_pw = nullptr, *d_x = nullptr, *d_out_single = nullptr, *d_out_mw = nullptr;
    float *d_out_det1 = nullptr, *d_out_det2 = nullptr, *d_out_ref = nullptr;
    uint64_t* d_det_acc = nullptr;
    void *d_ws_fp4 = nullptr, *d_ws_ref = nullptr;

    CHECK_CUDA(cudaMalloc(&d_blob, h_slots_blob.size()));
    CHECK_CUDA(cudaMalloc(&d_slots, num_experts * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_off, num_experts * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_cnt, num_experts * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_off1, h_off_w1.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_cnt1, h_cnt_w1.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_ptok, total_pairs * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_pw, total_pairs * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    const size_t out_bytes = static_cast<size_t>(batch) * latent_dim * sizeof(float);
    CHECK_CUDA(cudaMalloc(&d_out_single, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_out_mw, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_out_det1, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_out_det2, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_out_ref, out_bytes));
    CHECK_CUDA(cudaMalloc(&d_det_acc, static_cast<size_t>(batch) * latent_dim * sizeof(uint64_t)));
    CHECK_CUDA(cudaMalloc(&d_ws_fp4,
                          ops::mxfp4_prefill_w4a4_scratch_bytes(batch, total_pairs, num_experts, latent_dim, inter_dim)));
    CHECK_CUDA(cudaMalloc(&d_ws_ref, ops::mxfp4_grouped_scratch_bytes(batch, total_pairs, latent_dim, inter_dim,
                                                                      ops::MxFp4Path::PortableW4A16)));

    std::vector<const uint8_t*> h_slot_ptrs(num_experts);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        h_slot_ptrs[e] = d_blob + static_cast<size_t>(e) * layout.slot_bytes;
    }
    CHECK_CUDA(cudaMemcpy(d_blob, h_slots_blob.data(), h_slots_blob.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slot_ptrs.data(), num_experts * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), num_experts * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), num_experts * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_off1, h_off_w1.data(), h_off_w1.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cnt1, h_cnt_w1.data(), h_cnt_w1.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ptok, h_ptok.data(), total_pairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pw, h_pw.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    constexpr float kClamp = 16.0f;
    // 1. Single-wave W4A4 vs PortableW4A16 reference.
    CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, num_experts, d_ptok, d_pw, d_x, d_ws_fp4,
                                                   d_out_single, batch, total_pairs, layout, kClamp, nullptr, err));
    CHECK_OK(ops::mxfp4_experts_batch_grouped(d_slots, d_off, d_cnt, num_experts, d_ptok, d_pw, d_x, d_ws_ref,
                                              d_out_ref, batch, total_pairs, layout, kClamp, nullptr, err,
                                              ops::MxFp4Path::PortableW4A16));

    // 2. Multi-wave W4A4 (wave 0 quantizes x; wave 1 reuses x_mxfp4_ready=true, zero_out=false).
    CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, split_e, d_ptok, d_pw, d_x, d_ws_fp4,
                                                   d_out_mw, batch, wave0_pairs, layout, kClamp, nullptr, err,
                                                   /*zero_out=*/true, nullptr, /*x_mxfp4_ready=*/false));
    CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots + split_e, d_off1, d_cnt1, num_experts - split_e,
                                                   d_ptok + wave0_pairs, d_pw + wave0_pairs, d_x, d_ws_fp4,
                                                   d_out_mw, batch, wave1_pairs, layout, kClamp, nullptr, err,
                                                   /*zero_out=*/false, nullptr, /*x_mxfp4_ready=*/true));

    // 3. Deterministic 2^26 fixed-point det_acc run twice -> bit-exact repeatability!
    CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, num_experts, d_ptok, d_pw, d_x, d_ws_fp4,
                                                   d_out_det1, batch, total_pairs, layout, kClamp, nullptr, err,
                                                   true, nullptr, false, d_det_acc));
    CHECK_OK(ops::mxfp4_det_acc_finalize_f32(d_det_acc, d_out_det1, static_cast<size_t>(batch) * latent_dim, nullptr,
                                             err));
    CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, num_experts, d_ptok, d_pw, d_x, d_ws_fp4,
                                                   d_out_det2, batch, total_pairs, layout, kClamp, nullptr, err,
                                                   true, nullptr, false, d_det_acc));
    CHECK_OK(ops::mxfp4_det_acc_finalize_f32(d_det_acc, d_out_det2, static_cast<size_t>(batch) * latent_dim, nullptr,
                                             err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_single(batch * latent_dim), h_mw(batch * latent_dim), h_det1(batch * latent_dim),
        h_det2(batch * latent_dim), h_ref(batch * latent_dim);
    CHECK_CUDA(cudaMemcpy(h_single.data(), d_out_single, out_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_mw.data(), d_out_mw, out_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_det1.data(), d_out_det1, out_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_det2.data(), d_out_det2, out_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, out_bytes, cudaMemcpyDeviceToHost));

    // Analytical Bayes-optimal cosine for double-quantized W4A4 (MXFP4 X -> W1 -> ReLU^2 -> MXFP4 inter -> W2)
    // on synthetic i.i.d. Gaussian inputs is ~0.9841 (verified in CPU FP64 simulation; ReLU^2 doubles relative noise).
    const double cos_ref = cosine_similarity(h_single, h_ref);
    CHECK_COND(cos_ref >= 0.980, "%s W4A4 vs PortableW4A16 cos=%.6f", label, cos_ref);

    float max_mw_diff = 0.0f, max_det_diff = 0.0f;
    for (size_t i = 0; i < h_single.size(); ++i) {
        max_mw_diff = std::fmax(max_mw_diff, std::fabs(h_single[i] - h_mw[i]));
        max_det_diff = std::fmax(max_det_diff, std::fabs(h_single[i] - h_det1[i]));
    }
    const size_t det_bit_diffs = count_bit_diffs(h_det1.data(), h_det2.data(), h_det1.size());
    CHECK_COND(max_mw_diff < 1e-4f, "%s multi-wave mismatch max_diff=%g", label, max_mw_diff);
    CHECK_COND(max_det_diff < 1e-4f, "%s det_acc mismatch max_diff=%g", label, max_det_diff);
    CHECK_COND(det_bit_diffs == 0u, "%s det_acc repeat bit_diffs=%zu", label, det_bit_diffs);

    CHECK_CUDA(cudaFree(d_blob));
    CHECK_CUDA(cudaFree(d_slots));
    CHECK_CUDA(cudaFree(d_off));
    CHECK_CUDA(cudaFree(d_cnt));
    CHECK_CUDA(cudaFree(d_off1));
    CHECK_CUDA(cudaFree(d_cnt1));
    CHECK_CUDA(cudaFree(d_ptok));
    CHECK_CUDA(cudaFree(d_pw));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_out_single));
    CHECK_CUDA(cudaFree(d_out_mw));
    CHECK_CUDA(cudaFree(d_out_det1));
    CHECK_CUDA(cudaFree(d_out_det2));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_det_acc));
    CHECK_CUDA(cudaFree(d_ws_fp4));
    CHECK_CUDA(cudaFree(d_ws_ref));
    std::printf("[fp4_prefill] PASS MoE %s (B=%u L=%u I=%u cos=%.6f mw_diff=%g det_bits=%zu)\n",
                label, batch, latent_dim, inter_dim, cos_ref, max_mw_diff, det_bit_diffs);
}

// Exact pre-quantized NVFP4 dense parity (non-multiple-of-128 batch & rows, distinct UE4M3 group scales & row scales)
// verifying BOTH TMA and cp.async paths against FP64 exact sum AND 0-bit diff between TMA and cp.async!
void check_dense_nvfp4_exact_tma_parity() {
    constexpr uint32_t kBatch = 130u;  // >128, non-multiple of 128 -> exercises OOB TMA zero-fill!
    constexpr uint32_t kRows = 144u;   // multiple of 16, non-multiple of 128 -> exercises OOB rows!
    constexpr uint32_t kCols = 256u;   // 2 K-tiles (ks = 0, 1)

    std::mt19937 rng(909u);
    std::uniform_int_distribution<int> q_dist(0, 15);
    const float gs_pool[8] = {0.25f, 0.5f, 0.75f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f};

    std::vector<uint8_t> h_xd(kBatch * (kCols >> 1)), h_xgs(kBatch * (kCols >> 4));
    std::vector<uint8_t> h_wd(kRows * (kCols >> 1)), h_wgs(kRows * (kCols >> 4));
    std::vector<float> h_xrs(kBatch), h_wrs(kRows);

    for (auto& b : h_xd) b = static_cast<uint8_t>(q_dist(rng) | (q_dist(rng) << 4));
    for (auto& b : h_wd) b = static_cast<uint8_t>(q_dist(rng) | (q_dist(rng) << 4));
    for (size_t i = 0; i < h_xgs.size(); ++i) h_xgs[i] = host_f32_to_fp8_e4m3(gs_pool[(i * 5u + 1u) & 7u]);
    for (size_t i = 0; i < h_wgs.size(); ++i) h_wgs[i] = host_f32_to_fp8_e4m3(gs_pool[(i * 3u + 2u) & 7u]);
    for (uint32_t t = 0u; t < kBatch; ++t) h_xrs[t] = 0.01f + 0.0005f * static_cast<float>(t);
    for (uint32_t r = 0u; r < kRows; ++r) h_wrs[r] = 0.02f + 0.0003f * static_cast<float>(r);

    // Exact FP64 gold reference.
    std::vector<float> h_ref(kBatch * kRows, 0.0f);
    for (uint32_t t = 0u; t < kBatch; ++t) {
        for (uint32_t r = 0u; r < kRows; ++r) {
            double acc = 0.0;
            for (uint32_t g = 0u; g < (kCols >> 4); ++g) {
                const double sx = static_cast<double>(host_fp8_e4m3_to_f32(h_xgs[t * (kCols >> 4) + g]));
                const double sw = static_cast<double>(host_fp8_e4m3_to_f32(h_wgs[r * (kCols >> 4) + g]));
                double gsum = 0.0;
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint8_t bx = h_xd[t * (kCols >> 1) + g * 8u + j];
                    const uint8_t bw = h_wd[r * (kCols >> 1) + g * 8u + j];
                    gsum += static_cast<double>(kE2M1Lut[bx & 0xFu]) * static_cast<double>(kE2M1Lut[bw & 0xFu]);
                    gsum += static_cast<double>(kE2M1Lut[bx >> 4]) * static_cast<double>(kE2M1Lut[bw >> 4]);
                }
                acc += gsum * sx * sw;
            }
            h_ref[t * kRows + r] = static_cast<float>(acc * h_xrs[t] * h_wrs[r]);
        }
    }

    uint8_t *d_xd = nullptr, *d_xgs = nullptr, *d_wd = nullptr, *d_wgs = nullptr;
    float *d_xrs = nullptr, *d_wrs = nullptr, *d_y_tma = nullptr, *d_y_cp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xd, h_xd.size()));
    CHECK_CUDA(cudaMalloc(&d_xgs, h_xgs.size()));
    CHECK_CUDA(cudaMalloc(&d_wd, h_wd.size()));
    CHECK_CUDA(cudaMalloc(&d_wgs, h_wgs.size()));
    CHECK_CUDA(cudaMalloc(&d_xrs, h_xrs.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wrs, h_wrs.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_tma, h_ref.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_cp, h_ref.size() * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_xd, h_xd.data(), h_xd.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xgs, h_xgs.data(), h_xgs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wd, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wgs, h_wgs.data(), h_wgs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xrs, h_xrs.data(), h_xrs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wrs, h_wrs.data(), h_wrs.size() * sizeof(float), cudaMemcpyHostToDevice));

    ops::Nvfp4Matrix w{d_wd, d_wgs, d_wrs, kRows, kCols, false};
    std::string err;
    CHECK_OK(ops::nvfp4_prefill_dense_gemm_prequant(w, d_xd, d_xgs, d_xrs, d_y_tma, kBatch, nullptr, err,
                                                    /*force_cpasync=*/false));
    CHECK_OK(ops::nvfp4_prefill_dense_gemm_prequant(w, d_xd, d_xgs, d_xrs, d_y_cp, kBatch, nullptr, err,
                                                    /*force_cpasync=*/true));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_tma(h_ref.size()), h_cp(h_ref.size());
    CHECK_CUDA(cudaMemcpy(h_tma.data(), d_y_tma, h_tma.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_cp.data(), d_y_cp, h_cp.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        CHECK_COND(std::isfinite(h_tma[i]), "non-finite TMA output at %zu", i);
        max_err = std::fmax(max_err, std::fabs(h_tma[i] - h_ref[i]));
    }
    const size_t tma_cp_diffs = count_bit_diffs(h_tma.data(), h_cp.data(), h_tma.size());
    CHECK_COND(max_err < 1e-3f, "dense NVFP4 exact parity max_err=%g", max_err);
    CHECK_COND(tma_cp_diffs == 0u, "TMA vs cp.async bit_diffs=%zu", tma_cp_diffs);

    CHECK_CUDA(cudaFree(d_xd));
    CHECK_CUDA(cudaFree(d_xgs));
    CHECK_CUDA(cudaFree(d_wd));
    CHECK_CUDA(cudaFree(d_wgs));
    CHECK_CUDA(cudaFree(d_xrs));
    CHECK_CUDA(cudaFree(d_wrs));
    CHECK_CUDA(cudaFree(d_y_tma));
    CHECK_CUDA(cudaFree(d_y_cp));
    std::printf("[fp4_prefill] PASS dense NVFP4 exact TMA vs FP64 & cp.async (max_err=%g bit_diffs=%zu)\n",
                max_err, tma_cp_diffs);
}

void check_dense_nvfp4_e2e_shape(const char* label,
                                 uint32_t batch,
                                 uint32_t rows,
                                 uint32_t cols,
                                 bool use_rht128) {
    std::mt19937 rng(31337u + rows + cols + batch + (use_rht128 ? 1u : 0u));
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);

    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(rows) * cols);
    std::vector<float> h_x(static_cast<size_t>(batch) * cols);
    for (auto& v : h_w_bf16) v = host_f32_to_bf16(w_dist(rng));
    for (float& v : h_x) v = x_dist(rng);
    // Inject strong activation outliers (tests RHT-128 suppression + Four-over-Six stability).
    for (uint32_t t = 0u; t < batch; ++t) {
        h_x[static_cast<size_t>(t) * cols + ((t * 17u) % cols)] = (t & 1u) ? 14.0f : -13.5f;
    }

    uint16_t* d_w_bf16 = nullptr;
    uint8_t *d_wd = nullptr, *d_wgs = nullptr, *d_act_ws = nullptr;
    float *d_wrs = nullptr, *d_x = nullptr, *d_xrs = nullptr, *d_y = nullptr, *d_y_pre = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_wd, static_cast<size_t>(rows) * (cols >> 1)));
    CHECK_CUDA(cudaMalloc(&d_wgs, static_cast<size_t>(rows) * (cols >> 4)));
    CHECK_CUDA(cudaMalloc(&d_wrs, rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_act_ws, ops::nvfp4_prefill_act_scratch_bytes(batch, cols)));
    CHECK_CUDA(cudaMalloc(&d_xrs, batch * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(batch) * rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_pre, static_cast<size_t>(batch) * rows * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    if (use_rht128) {
        CHECK_OK(ops::quantize_bf16_to_nvfp4_46_rht128(d_w_bf16, d_wd, d_wgs, d_wrs, rows, cols, err));
    } else {
        CHECK_OK(ops::quantize_bf16_to_nvfp4_46(d_w_bf16, d_wd, d_wgs, d_wrs, rows, cols, err));
    }
    ops::Nvfp4Matrix w{d_wd, d_wgs, d_wrs, rows, cols, false};
    CHECK_OK(ops::nvfp4_prefill_dense_gemm(w, d_x, use_rht128, d_act_ws, d_xrs, d_y, batch, nullptr, err));

    // Verify prequant reuse path produces 0-bit diff against wrapper.
    const uint64_t x_data_bytes = (static_cast<uint64_t>(batch) * (cols >> 1) + 255ull) & ~255ull;
    CHECK_OK(ops::nvfp4_quantize_act_f32_prefill(d_x, d_act_ws, d_act_ws + x_data_bytes, d_xrs, batch, cols,
                                                 use_rht128, nullptr, err));
    CHECK_OK(ops::nvfp4_prefill_dense_gemm_prequant(w, d_act_ws, d_act_ws + x_data_bytes, d_xrs, d_y_pre, batch,
                                                    nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_y(static_cast<size_t>(batch) * rows), h_y_pre(static_cast<size_t>(batch) * rows);
    CHECK_CUDA(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_y_pre.data(), d_y_pre, h_y_pre.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_COND(count_bit_diffs(h_y.data(), h_y_pre.data(), h_y.size()) == 0u,
               "%s prequant reuse mismatch", label);

    // Sample 16 spread tokens against exact FP64 BF16*F32 reference (fast on CPU, verifies full rows & cols).
    const uint32_t step_t = std::max<uint32_t>(1u, batch / 16u);
    std::vector<float> sample_got, sample_ref;
    for (uint32_t t = 0u; t < batch; t += step_t) {
        for (uint32_t r = 0u; r < rows; ++r) {
            double acc = 0.0;
            const float* xr = h_x.data() + static_cast<size_t>(t) * cols;
            const uint16_t* wr = h_w_bf16.data() + static_cast<size_t>(r) * cols;
            for (uint32_t c = 0u; c < cols; ++c) {
                acc += static_cast<double>(xr[c]) * static_cast<double>(host_bf16_to_f32(wr[c]));
            }
            sample_got.push_back(h_y[static_cast<size_t>(t) * rows + r]);
            sample_ref.push_back(static_cast<float>(acc));
        }
    }
    const double cos_sim = cosine_similarity(sample_got, sample_ref);
    const double min_cos = use_rht128 ? 0.990 : 0.985;
    CHECK_COND(cos_sim >= min_cos, "%s dense NVFP4 vs FP64 cos=%.6f < %.3f", label, cos_sim, min_cos);

    CHECK_CUDA(cudaFree(d_w_bf16));
    CHECK_CUDA(cudaFree(d_wd));
    CHECK_CUDA(cudaFree(d_wgs));
    CHECK_CUDA(cudaFree(d_wrs));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_act_ws));
    CHECK_CUDA(cudaFree(d_xrs));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_y_pre));
    std::printf("[fp4_prefill] PASS dense %s (B=%u [%ux%u] rht=%d cos=%.6f)\n",
                label, batch, rows, cols, use_rht128 ? 1 : 0, cos_sim);
}

void run_prefill_compute_microbench() {
    std::string err;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // 1. MoE grouped prefill microbench (Mistral 5 Nano: B=2048, top_k=8, E=128, L=768, I=4096).
    {
        constexpr uint32_t kB = 2048u, kTopK = 8u, kE = 128u, kL = 768u, kI = 4096u;
        constexpr uint32_t kPairs = kB * kTopK;
        const auto layout = ops::MxFp4ExpertLayout::packed(kL, kI);

        uint8_t* d_slot = nullptr;
        const uint8_t** d_slots = nullptr;
        uint32_t *d_off = nullptr, *d_cnt = nullptr, *d_ptok = nullptr;
        float *d_pw = nullptr, *d_x = nullptr, *d_out = nullptr;
        void *d_ws_a8 = nullptr, *d_ws_a4 = nullptr;

        // Reuse 16 unique resident slots cyclically across 128 expert entries (fits easily in VRAM).
        constexpr uint32_t kPool = 16u;
        CHECK_CUDA(cudaMalloc(&d_slot, static_cast<size_t>(kPool) * layout.slot_bytes));
        CHECK_CUDA(cudaMemset(d_slot, 0x22, static_cast<size_t>(kPool) * layout.slot_bytes));
        CHECK_CUDA(cudaMalloc(&d_slots, kE * sizeof(uint8_t*)));
        CHECK_CUDA(cudaMalloc(&d_off, kE * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_cnt, kE * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_ptok, kPairs * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_pw, kPairs * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kB) * kL * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out, static_cast<size_t>(kB) * kL * sizeof(float)));
        std::vector<float> h_bench_x(static_cast<size_t>(kB) * kL);
        for (size_t i = 0; i < h_bench_x.size(); ++i) h_bench_x[i] = (static_cast<int>(i % 17u) - 8) * 0.1f;
        CHECK_CUDA(cudaMemcpy(d_x, h_bench_x.data(), h_bench_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMalloc(&d_ws_a8, ops::mxfp4_grouped_scratch_bytes(kB, kPairs, kL, kI,
                                                                         ops::MxFp4Path::BlackwellW4A8)));
        CHECK_CUDA(cudaMalloc(&d_ws_a4, ops::mxfp4_prefill_w4a4_scratch_bytes(kB, kPairs, kE, kL, kI)));

        std::vector<const uint8_t*> h_slots(kE);
        std::vector<uint32_t> h_off(kE), h_cnt(kE), h_ptok(kPairs);
        std::vector<float> h_pw(kPairs, 0.125f);
        for (uint32_t e = 0u; e < kE; ++e) {
            h_slots[e] = d_slot + static_cast<size_t>(e % kPool) * layout.slot_bytes;
            h_off[e] = e * (kPairs / kE);
            h_cnt[e] = kPairs / kE;  // 128 tokens/expert
        }
        for (uint32_t p = 0u; p < kPairs; ++p) h_ptok[p] = p % kB;

        CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), kE * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_off, h_off.data(), kE * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_cnt, h_cnt.data(), kE * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ptok, h_ptok.data(), kPairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pw, h_pw.data(), kPairs * sizeof(float), cudaMemcpyHostToDevice));

        constexpr int kWarm = 3, kIter = 10;
        for (int i = 0; i < kWarm; ++i) {
            CHECK_OK(ops::mxfp4_experts_batch_grouped(d_slots, d_off, d_cnt, kE, d_ptok, d_pw, d_x, d_ws_a8, d_out,
                                                      kB, kPairs, layout, 16.0f, nullptr, err,
                                                      ops::MxFp4Path::BlackwellW4A8));
            CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, kE, d_ptok, d_pw, d_x, d_ws_a4,
                                                           d_out, kB, kPairs, layout, 16.0f, nullptr, err));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        float ms_a8 = 0.0f, ms_a4 = 0.0f;
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIter; ++i) {
            CHECK_OK(ops::mxfp4_experts_batch_grouped(d_slots, d_off, d_cnt, kE, d_ptok, d_pw, d_x, d_ws_a8, d_out,
                                                      kB, kPairs, layout, 16.0f, nullptr, err,
                                                      ops::MxFp4Path::BlackwellW4A8));
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms_a8, ev0, ev1));
        ms_a8 /= kIter;

        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIter; ++i) {
            CHECK_OK(ops::mxfp4_experts_batch_grouped_w4a4(d_slots, d_off, d_cnt, kE, d_ptok, d_pw, d_x, d_ws_a4,
                                                           d_out, kB, kPairs, layout, 16.0f, nullptr, err));
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms_a4, ev0, ev1));
        ms_a4 /= kIter;

        const double flops = 4.0 * static_cast<double>(kPairs) * kL * kI;
        std::printf("[fp4_prefill] BENCH MoE Nano (B=%u, 16384 pairs): W4A8=%.3f ms (%.1f TF/s) vs W4A4=%.3f ms (%.1f TF/s), speedup=%.2fx\n",
                    kB, ms_a8, (flops / (ms_a8 * 1e9)), ms_a4, (flops / (ms_a4 * 1e9)), ms_a8 / ms_a4);

        CHECK_CUDA(cudaFree(d_slot));
        CHECK_CUDA(cudaFree(d_slots));
        CHECK_CUDA(cudaFree(d_off));
        CHECK_CUDA(cudaFree(d_cnt));
        CHECK_CUDA(cudaFree(d_ptok));
        CHECK_CUDA(cudaFree(d_pw));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_out));
        CHECK_CUDA(cudaFree(d_ws_a8));
        CHECK_CUDA(cudaFree(d_ws_a4));
    }

    // 2. Dense NVFP4 prefill microbench (gdp.wqkvg [18432x3072] at B=2048): cublasLt FP8 vs TMA scale_vec::4X.
    {
        constexpr uint32_t kB = 2048u, kRows = 18432u, kCols = 3072u;
        ops::BlasContext blas;
        CHECK_OK(blas.init(nullptr, err));

        uint8_t *d_wd = nullptr, *d_wgs = nullptr, *d_wfp8 = nullptr, *d_xfp8 = nullptr, *d_act_ws = nullptr;
        float *d_wrs = nullptr, *d_wfp8_sc = nullptr, *d_x = nullptr, *d_xsc = nullptr, *d_y = nullptr;
        CHECK_CUDA(cudaMalloc(&d_wd, static_cast<size_t>(kRows) * (kCols >> 1)));
        CHECK_CUDA(cudaMalloc(&d_wgs, static_cast<size_t>(kRows) * (kCols >> 4)));
        CHECK_CUDA(cudaMalloc(&d_wrs, kRows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_wfp8, static_cast<size_t>(kRows) * kCols));
        CHECK_CUDA(cudaMalloc(&d_wfp8_sc, kRows * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xfp8, static_cast<size_t>(kB) * kCols));
        CHECK_CUDA(cudaMalloc(&d_act_ws, ops::nvfp4_prefill_act_scratch_bytes(kB, kCols)));
        CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(kB) * kCols * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_xsc, kB * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(kB) * kRows * sizeof(float)));

        CHECK_CUDA(cudaMemset(d_wd, 0x22, static_cast<size_t>(kRows) * (kCols >> 1)));
        CHECK_CUDA(cudaMemset(d_wgs, 0x38, static_cast<size_t>(kRows) * (kCols >> 4)));
        std::vector<float> h_dense_x(static_cast<size_t>(kB) * kCols);
        for (size_t i = 0; i < h_dense_x.size(); ++i) h_dense_x[i] = (static_cast<int>(i % 19u) - 9) * 0.1f;
        CHECK_CUDA(cudaMemcpy(d_x, h_dense_x.data(), h_dense_x.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> h_ones(kRows, 0.01f);
        CHECK_CUDA(cudaMemcpy(d_wrs, h_ones.data(), kRows * sizeof(float), cudaMemcpyHostToDevice));
        ops::Nvfp4Matrix w{d_wd, d_wgs, d_wrs, kRows, kCols, false};

        constexpr int kWarm = 3, kIter = 10;
        CHECK_OK(blas.dequant_nvfp4_to_fp8(w, d_wfp8, d_wfp8_sc, nullptr, err));
        for (int i = 0; i < kWarm; ++i) {
            CHECK_OK(blas.quantize_f32_to_fp8_rowwise(d_x, d_xfp8, d_xsc, kB, kCols, nullptr, err));
            CHECK_OK(blas.gemm_fp8_raw(d_wfp8, d_wfp8_sc, d_xfp8, d_xsc, d_y, kB, kRows, kCols, 1.0f, nullptr, err));
            CHECK_OK(ops::nvfp4_prefill_dense_gemm(w, d_x, true, d_act_ws, d_xsc, d_y, kB, nullptr, err));
        }
        CHECK_CUDA(cudaDeviceSynchronize());

        float ms_fp8 = 0.0f, ms_fp4 = 0.0f;
        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIter; ++i) {
            CHECK_OK(blas.quantize_f32_to_fp8_rowwise(d_x, d_xfp8, d_xsc, kB, kCols, nullptr, err));
            CHECK_OK(blas.gemm_fp8_raw(d_wfp8, d_wfp8_sc, d_xfp8, d_xsc, d_y, kB, kRows, kCols, 1.0f, nullptr, err));
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms_fp8, ev0, ev1));
        ms_fp8 /= kIter;

        CHECK_CUDA(cudaEventRecord(ev0));
        for (int i = 0; i < kIter; ++i) {
            CHECK_OK(ops::nvfp4_prefill_dense_gemm(w, d_x, true, d_act_ws, d_xsc, d_y, kB, nullptr, err));
        }
        CHECK_CUDA(cudaEventRecord(ev1));
        CHECK_CUDA(cudaEventSynchronize(ev1));
        CHECK_CUDA(cudaEventElapsedTime(&ms_fp4, ev0, ev1));
        ms_fp4 /= kIter;

        const double flops = 2.0 * static_cast<double>(kB) * kRows * kCols;
        std::printf("[fp4_prefill] BENCH Dense gdp.wqkvg (B=%u [%ux%u]): FP8=%.3f ms (%.1f TF/s) vs NVFP4+RHT+TMA=%.3f ms (%.1f TF/s), speedup=%.2fx\n",
                    kB, kRows, kCols, ms_fp8, (flops / (ms_fp8 * 1e9)), ms_fp4, (flops / (ms_fp4 * 1e9)), ms_fp8 / ms_fp4);

        blas.release();
        CHECK_CUDA(cudaFree(d_wd));
        CHECK_CUDA(cudaFree(d_wgs));
        CHECK_CUDA(cudaFree(d_wrs));
        CHECK_CUDA(cudaFree(d_wfp8));
        CHECK_CUDA(cudaFree(d_wfp8_sc));
        CHECK_CUDA(cudaFree(d_xfp8));
        CHECK_CUDA(cudaFree(d_act_ws));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(d_xsc));
        CHECK_CUDA(cudaFree(d_y));
    }

    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
}

// Verify 0-ULP bit-exact parity between dsa_mqa_prefill directly on a paged host-mapped
// Fp8_528_Split KV cache (UseCpAsync=false) vs dsa_kv_gather_fp8_to_split_range into a contiguous
// VRAM Fp8_528_Split workspace (UseCpAsync=true), covering both dense and sparse top-K rows.
void check_dsa_kv_gather_fp8_parity() {
    using namespace extensa::models::mistral5::kernels;
    constexpr uint32_t kNumPages = 4u;
    constexpr uint32_t kPageShift = 7u;  // 128 tokens/page
    constexpr uint32_t kPageTok = 1u << kPageShift;
    constexpr uint32_t kNumLayers = 3u;
    constexpr uint32_t kLayerIdx = 2u;
    constexpr uint32_t kPrefix = 192u;
    constexpr uint32_t kNewTok = 192u;
    constexpr uint32_t kSeqLen = kPrefix + kNewTok;  // 384 tokens across 3 pages
    constexpr uint32_t kHeads = 16u;
    constexpr uint32_t kTopK = 128u;
    const uint64_t kLayerStride = static_cast<uint64_t>(kPageTok) * (sizeof(DsaFp8KvCodes) + sizeof(DsaFp8KvScales));
    const uint64_t kPageBytes = kNumLayers * kLayerStride;

    std::mt19937 rng(0x5A17D5A4u);
    std::normal_distribution<float> dist(0.0f, 0.75f);

    std::vector<float> h_k(static_cast<size_t>(kSeqLen) * kDsaHeadDim);
    std::vector<float> h_v(static_cast<size_t>(kSeqLen) * kDsaHeadDim);
    std::vector<float> h_q(static_cast<size_t>(kNewTok) * kHeads * kDsaHeadDim);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    for (float& x : h_q) x = dist(rng);

    std::vector<int32_t> h_sel(static_cast<size_t>(kNewTok) * kTopK, -1);
    for (uint32_t t = 0u; t < kNewTok; ++t) {
        const uint32_t lim = kPrefix + t + 1u;
        for (uint32_t k = 0u; k < kTopK; ++k) {
            h_sel[static_cast<size_t>(t) * kTopK + k] = static_cast<int32_t>((k * 3u + t) % lim);
        }
        std::sort(h_sel.begin() + static_cast<std::ptrdiff_t>(t * kTopK),
                  h_sel.begin() + static_cast<std::ptrdiff_t>((t + 1u) * kTopK));
    }

    uint8_t* h_pages[kNumPages]{};
    uint8_t* d_page_ptrs_host[kNumPages]{};
    for (uint32_t p = 0u; p < kNumPages; ++p) {
        CHECK_CUDA(cudaHostAlloc(reinterpret_cast<void**>(&h_pages[p]), kPageBytes, cudaHostAllocMapped));
        std::memset(h_pages[p], 0, kPageBytes);
        CHECK_CUDA(cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_page_ptrs_host[p]), h_pages[p], 0));
    }
    uint8_t** d_pages_tbl = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pages_tbl, kNumPages * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_pages_tbl, d_page_ptrs_host, kNumPages * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_out_ref = nullptr, *d_out_gath = nullptr;
    int32_t* d_sel = nullptr;
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_gath, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    DsaKvView src_view{};
    src_view.pages = d_pages_tbl;
    src_view.layer_stride_bytes = kLayerStride;
    src_view.layer_idx = kLayerIdx;
    src_view.page_shift = kPageShift;
    src_view.page_mask = kPageTok - 1u;
    src_view.format = DsaKvFormat::Fp8_528_Split;
    src_view.has_host_pages = true;

    const uint64_t split_off = (static_cast<uint64_t>(kSeqLen) * sizeof(DsaFp8KvCodes) + 255ull) & ~255ull;
    const uint64_t ws_bytes = split_off + static_cast<uint64_t>(kSeqLen) * sizeof(DsaFp8KvScales);
    uint8_t* d_ws = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ws, ws_bytes));
    CHECK_CUDA(cudaMemset(d_ws, 0, ws_bytes));

    DsaKvView dst_view{};
    dst_view.contiguous = d_ws;
    dst_view.format = DsaKvFormat::Fp8_528_Split;
    dst_view.split_scale_offset_bytes = split_off;
    dst_view.has_host_pages = false;

    std::string err;
    const uint64_t src_cap_rows = static_cast<uint64_t>(kNumPages) * kPageTok;
    const uint64_t dst_cap_rows = static_cast<uint64_t>(kSeqLen);
    // Overflow & capacity bounds guards must fail closed without launching a kernel.
    CHECK_COND(!dsa_kv_gather_fp8_to_split_range(src_view, dst_view, UINT64_MAX - 4ull, 8ull,
                                                 dst_cap_rows, src_cap_rows, nullptr, err),
               "overflowing start_row + num_rows must be rejected");
    CHECK_COND(!dsa_kv_gather_fp8_to_split_range(src_view, dst_view, 0ull, dst_cap_rows + 1ull,
                                                 dst_cap_rows, src_cap_rows, nullptr, err),
               "end_row > dst_cap_rows must be rejected");
    CHECK_COND(!dsa_kv_gather_fp8_to_split_range(src_view, dst_view, 0ull, kPrefix,
                                                 dst_cap_rows, kPrefix - 1ull, nullptr, err),
               "end_row > src_cap_rows must be rejected");
    {
        DsaKvView bad_dst = dst_view;
        bad_dst.split_scale_offset_bytes = (dst_cap_rows - 1ull) * sizeof(DsaFp8KvCodes);
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(src_view, bad_dst, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "undersized dst split_scale_offset_bytes must be rejected");
    }
    // Malformed source layout & alignment negative guards (contiguous + paged).
    {
        // Misaligned contiguous src pointer (Fp8_528_Split and Fp8_528).
        DsaKvView bad_contig_split = dst_view;
        bad_contig_split.contiguous = d_ws + 8u;
        err.clear();
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_contig_split, dst_view, 0ull, 16ull,
                                                     dst_cap_rows, dst_cap_rows, nullptr, err),
                   "misaligned contiguous Fp8_528_Split src must be rejected");
        CHECK_COND(!err.empty(), "misaligned contiguous split src must populate err");

        DsaKvView bad_contig_interleaved{};
        bad_contig_interleaved.contiguous = d_ws + 8u;
        bad_contig_interleaved.format = DsaKvFormat::Fp8_528;
        err.clear();
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_contig_interleaved, dst_view, 0ull, 16ull,
                                                     dst_cap_rows, dst_cap_rows, nullptr, err),
                   "misaligned contiguous Fp8_528 src must be rejected");

        // Misaligned contiguous src split_scale_offset_bytes.
        DsaKvView bad_contig_stride = dst_view;
        bad_contig_stride.split_scale_offset_bytes = split_off + 8ull;
        err.clear();
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_contig_stride, dst_view, 0ull, 16ull,
                                                     dst_cap_rows, dst_cap_rows, nullptr, err),
                   "misaligned contiguous src split_scale_offset_bytes must be rejected");

        // Overflowing paged split_scale_offset_bytes (exceeds layer_stride_bytes and u64 wrap).
        DsaKvView bad_paged_scale = src_view;
        bad_paged_scale.split_scale_offset_bytes = kLayerStride - 16ull;
        err.clear();
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_scale, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "paged src split_scale_offset_bytes + page_tokens*16 > layer_stride_bytes must be rejected");

        bad_paged_scale.split_scale_offset_bytes = UINT64_MAX - 15ull;
        err.clear();
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_scale, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "wrapping paged src split_scale_offset_bytes must be rejected");

        // Paged split_scale_offset_bytes overlapping codes (< kPageTok * 512) or misaligned.
        bad_paged_scale.split_scale_offset_bytes = (kPageTok - 1ull) * sizeof(DsaFp8KvCodes);
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_scale, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "paged src split_scale_offset_bytes overlapping codes must be rejected");

        bad_paged_scale.split_scale_offset_bytes = kPageTok * sizeof(DsaFp8KvCodes) + 8ull;
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_scale, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "misaligned paged src split_scale_offset_bytes must be rejected");

        // Misaligned or overflowing paged layer_stride_bytes / layer_idx.
        DsaKvView bad_paged_stride = src_view;
        bad_paged_stride.layer_stride_bytes = kLayerStride + 8ull;
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_stride, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "misaligned paged src layer_stride_bytes must be rejected");

        bad_paged_stride.layer_stride_bytes = (UINT64_MAX / 2ull) & ~15ull;
        bad_paged_stride.layer_idx = 4u;
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_stride, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "overflowing paged src layer_idx * layer_stride_bytes must be rejected");

        // Undersized Fp8_528 paged layer_stride_bytes.
        DsaKvView bad_paged_interleaved = src_view;
        bad_paged_interleaved.format = DsaKvFormat::Fp8_528;
        bad_paged_interleaved.layer_stride_bytes = kPageTok * sizeof(DsaFp8KvRow) - 16ull;
        CHECK_COND(!dsa_kv_gather_fp8_to_split_range(bad_paged_interleaved, dst_view, 0ull, kPrefix,
                                                     dst_cap_rows, src_cap_rows, nullptr, err),
                   "undersized paged Fp8_528 src layer_stride_bytes must be rejected");
    }
    err.clear();

    // Append prefix [0..kPrefix) to host-mapped paged cache, gather into VRAM dst_view,
    // then append [kPrefix..kSeqLen) directly to both views (exact engine bulk_dsa flow).
    CHECK_OK(dsa_kv_append(d_k, d_v, false, src_view, 0ull, kPrefix, nullptr, err));
    CHECK_OK(dsa_kv_gather_fp8_to_split_range(src_view, dst_view, 0ull, kPrefix,
                                              dst_cap_rows, src_cap_rows, nullptr, err));
    CHECK_OK(dsa_kv_append(d_k + static_cast<size_t>(kPrefix) * kDsaHeadDim,
                           d_v + static_cast<size_t>(kPrefix) * kDsaHeadDim,
                           false, src_view, kPrefix, kNewTok, nullptr, err));
    CHECK_OK(dsa_kv_append(d_k + static_cast<size_t>(kPrefix) * kDsaHeadDim,
                           d_v + static_cast<size_t>(kPrefix) * kDsaHeadDim,
                           false, dst_view, kPrefix, kNewTok, nullptr, err));

    // Sparse top-K parity (UseCpAsync=false on host-mapped paged vs UseCpAsync=true on VRAM gather).
    CHECK_OK(dsa_mqa_prefill(d_q, false, src_view, d_sel, d_out_ref, false, kPrefix, kNewTok, kHeads, kTopK,
                             kDsaDefaultSoftmaxScale, nullptr, nullptr, err));
    CHECK_OK(dsa_mqa_prefill(d_q, false, dst_view, d_sel, d_out_gath, false, kPrefix, kNewTok, kHeads, kTopK,
                             kDsaDefaultSoftmaxScale, nullptr, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_ref(h_q.size()), h_gath(h_q.size());
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_gath.data(), d_out_gath, h_gath.size() * sizeof(float), cudaMemcpyDeviceToHost));
    size_t bit_diffs = 0u;
    for (size_t i = 0u; i < h_ref.size(); ++i) {
        uint32_t b0 = 0u, b1 = 0u;
        std::memcpy(&b0, &h_ref[i], 4);
        std::memcpy(&b1, &h_gath[i], 4);
        if (b0 != b1) ++bit_diffs;
    }
    std::printf("[fp4_prefill] dsa_kv_gather_fp8_to_split (host-mapped paged -> VRAM cp.async): bit_diffs=%zu\n",
                bit_diffs);
    if (bit_diffs != 0u) {
        std::fprintf(stderr, "FAIL: dsa_kv_gather_fp8_to_split_range parity mismatch (%zu bit_diffs)\n", bit_diffs);
        std::abort();
    }

    CHECK_CUDA(cudaFree(d_ws));
    CHECK_CUDA(cudaFree(d_out_gath));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_sel));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_pages_tbl));
    for (uint32_t p = 0u; p < kNumPages; ++p) CHECK_CUDA(cudaFreeHost(h_pages[p]));
}

// Regression test for tail bulk-prefill batches 1 <= count < 64 (e.g. 4136 % 512 = 40):
// verifies rht128_rotate_f32 + gemv_nvfp4_batch_exact across row-major RHT-128, row-major plain,
// and col-major plain NVFP4 weights matches B=1 bit-for-bit (0-ULP) and FP64 BF16 reference.
void check_dense_nvfp4_tail_batch40() {
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 1024u;
    constexpr uint32_t kMaxBatch = 63u;

    std::mt19937 rng(41360u);
    std::normal_distribution<float> w_dist(0.0f, 0.05f);
    std::normal_distribution<float> x_dist(0.0f, 0.9f);

    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(kRows) * kCols);
    std::vector<float> h_x(static_cast<size_t>(kMaxBatch) * kCols);
    for (auto& v : h_w_bf16) v = host_f32_to_bf16(w_dist(rng));
    for (float& v : h_x) v = x_dist(rng);
    for (uint32_t b = 0u; b < kMaxBatch; ++b) {
        h_x[static_cast<size_t>(b) * kCols + ((b * 13u) % kCols)] = (b & 1u) ? 12.0f : -11.5f;
    }

    uint16_t* d_w_bf16 = nullptr;
    uint8_t *d_wd = nullptr, *d_wgs = nullptr;
    float *d_wrs = nullptr, *d_x = nullptr, *d_xr = nullptr, *d_y_b1 = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_wd, static_cast<size_t>(kRows) * (kCols >> 1)));
    CHECK_CUDA(cudaMalloc(&d_wgs, static_cast<size_t>(kRows) * (kCols >> 4)));
    CHECK_CUDA(cudaMalloc(&d_wrs, kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xr, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_b1, static_cast<size_t>(kMaxBatch) * kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(kMaxBatch) * kRows * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    for (int variant = 0; variant < 3; ++variant) {
        const bool use_rht = (variant == 0);
        const bool use_colmajor = (variant == 2);
        if (use_rht) {
            CHECK_OK(ops::quantize_bf16_to_nvfp4_46_rht128(d_w_bf16, d_wd, d_wgs, d_wrs, kRows, kCols, err));
            CHECK_OK(ops::rht128_rotate_f32(d_x, d_xr, kMaxBatch, kCols, nullptr, err));
        } else {
            CHECK_OK(ops::quantize_bf16_to_nvfp4_46(d_w_bf16, d_wd, d_wgs, d_wrs, kRows, kCols, err));
        }
        ops::Nvfp4Matrix w{d_wd, d_wgs, d_wrs, kRows, kCols, false};
        if (use_colmajor) {
            CHECK_OK(ops::nvfp4_repack_colmajor_inplace(w, nullptr, err));
            CHECK_COND(w.colmajor, "expected colmajor NVFP4 matrix");
        }
        const float* x_in = use_rht ? d_xr : d_x;
        for (uint32_t b = 0u; b < kMaxBatch; ++b) {
            CHECK_OK(ops::gemv_nvfp4_batch_exact(w, x_in + static_cast<size_t>(b) * kCols,
                                                 d_y_b1 + static_cast<size_t>(b) * kRows, 1u, nullptr, err));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_b1(static_cast<size_t>(kMaxBatch) * kRows);
        CHECK_CUDA(cudaMemcpy(h_b1.data(), d_y_b1, h_b1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        for (uint32_t batch : {1u, 39u, 40u, 63u}) {
            CHECK_CUDA(cudaMemset(d_y, 0, static_cast<size_t>(batch) * kRows * sizeof(float)));
            CHECK_OK(ops::gemv_nvfp4_batch_exact(w, x_in, d_y, batch, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            std::vector<float> h_got(static_cast<size_t>(batch) * kRows);
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (float v : h_got) CHECK_COND(std::isfinite(v), "non-finite tail NVFP4 output");
            const size_t diffs = count_bit_diffs(h_got.data(), h_b1.data(), h_got.size());
            CHECK_COND(diffs == 0u, "tail NVFP4 variant=%d B=%u bit_diffs=%zu vs B=1", variant, batch, diffs);
            if (batch == 40u) {
                std::vector<float> h_ref(static_cast<size_t>(batch) * kRows);
                for (uint32_t t = 0u; t < batch; ++t) {
                    for (uint32_t r = 0u; r < kRows; ++r) {
                        double acc = 0.0;
                        const float* xr = h_x.data() + static_cast<size_t>(t) * kCols;
                        const uint16_t* wr = h_w_bf16.data() + static_cast<size_t>(r) * kCols;
                        for (uint32_t c = 0u; c < kCols; ++c) {
                            acc += static_cast<double>(xr[c]) * static_cast<double>(host_bf16_to_f32(wr[c]));
                        }
                        h_ref[static_cast<size_t>(t) * kRows + r] = static_cast<float>(acc);
                    }
                }
                const double cos_sim = cosine_similarity(h_got, h_ref);
                CHECK_COND(cos_sim >= 0.990, "tail NVFP4 variant=%d B=40 cos=%.6f < 0.990", variant, cos_sim);
            }
        }
    }

    CHECK_CUDA(cudaFree(d_w_bf16));
    CHECK_CUDA(cudaFree(d_wd));
    CHECK_CUDA(cudaFree(d_wgs));
    CHECK_CUDA(cudaFree(d_wrs));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xr));
    CHECK_CUDA(cudaFree(d_y_b1));
    CHECK_CUDA(cudaFree(d_y));
    std::printf("[fp4_prefill] PASS dense NVFP4 tail B={1,39,40,63} (rht128/plain/colmajor 0-ULP vs B=1)\n");
}

}  // namespace

void run_mistral5_prefill_wsw_canary_standalone();

void test_mistral5_fp4_prefill() {
    check_env_and_guards();
    check_mxfp4_quant_accuracy();
    check_dsa_kv_gather_fp8_parity();
    check_dense_nvfp4_tail_batch40();
    run_mistral5_prefill_wsw_canary_standalone();

    if (!ops::mxfp4_prefill_w4a4_supported() || !ops::nvfp4_prefill_w4a4_supported()) {
        std::printf("[fp4_prefill] SKIP sm_120a mxf4nvf4 kernels (not running on Blackwell sm_120a)\n");
        return;
    }

    check_moe_exact_indexing_parity();
    check_moe_shape_multiwave_and_det("nano_small", 768u, 4096u, 32u, 4u, 2u);
    check_moe_shape_multiwave_and_det("nano_bulk", 768u, 4096u, 256u, 8u, 4u);
    check_moe_shape_multiwave_and_det("flash_bulk", 1536u, 7168u, 128u, 4u, 2u);

    check_dense_nvfp4_exact_tma_parity();
    check_dense_nvfp4_e2e_shape("dsa_k_rht", 64u, 256u, 3072u, true);
    check_dense_nvfp4_e2e_shape("dsa_q_rht", 130u, 4096u, 3072u, true);
    check_dense_nvfp4_e2e_shape("gdp_qkvg_rht", 128u, 18432u, 3072u, true);
    check_dense_nvfp4_e2e_shape("dense_up_plain", 96u, 12288u, 3072u, false);
    check_dense_nvfp4_e2e_shape("stream_wide_rht", 64u, 256u, 4224u, true);

    run_prefill_compute_microbench();
}
