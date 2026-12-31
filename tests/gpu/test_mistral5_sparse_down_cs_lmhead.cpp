// GPU unit tests for Phase 2B Track 2A:
//   1. Coalesced col-major ReLU^2 sparse down-projection kernels (Q6_32, NVFP4, and lazy warm VRAM MXFP4 MoE):
//      - 0.000 KLD exact in-place repack + prefill dequant parity (BF16 / FP8 / F32)
//      - 0-ULP bit-exact parity across B = 1, 2, 3, 4, 5, 8, 16, 32
//      - Mixed turned/unturned and all-turned warm VRAM MoE slot parity & round-trip unturn
//   2. Certified Cauchy-Schwarz Q6_32 lm_head screening (en[r] + inv_d[k]):
//      - 0 mismatches on T=0 argmax (including outlier & zero columns) + tighter survivor bound than L1
//      - 0 certified mismatches on T=1.0, min_p=0.005 top-K (both peaked seed-backfill & flat tail-certificate)
//      - Auto-fallback to unscreened persistent top-K when min_p == 0 (DEAD_ENDS #15)

#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv_moe_mxfp4_decode_tc.hpp"
#include "extensa/ops/gemv_nvfp4.hpp"
#include "extensa/ops/gemv_q6.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>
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

uint16_t float_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

std::vector<float> make_sparse_relu2_inputs(uint32_t batch, uint32_t cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    std::uniform_real_distribution<float> mag(0.05f, 3.0f);
    std::vector<float> x(static_cast<size_t>(batch) * cols, 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        if (prob(rng) < 0.125f) {
            const float v = mag(rng);
            x[i] = v * v;
        }
    }
    return x;
}

std::vector<uint16_t> make_random_bf16(size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = float_to_bf16(dist(rng));
    }
    return out;
}

void check_bit_exact_f32(const std::vector<float>& ref,
                         const std::vector<float>& got,
                         uint32_t rows,
                         uint32_t batch,
                         const char* tag) {
    CHECK_COND(ref.size() == static_cast<size_t>(batch) * rows, "%s: ref size mismatch", tag);
    CHECK_COND(got.size() == ref.size(), "%s: got size mismatch", tag);
    for (size_t i = 0; i < ref.size(); ++i) {
        uint32_t a = 0u, b = 0u;
        std::memcpy(&a, &ref[i], sizeof(a));
        std::memcpy(&b, &got[i], sizeof(b));
        CHECK_COND(a == b, "%s: 0-ULP mismatch at idx %zu (ref=%.8g [0x%08x] got=%.8g [0x%08x])",
                   tag, i, ref[i], a, got[i], b);
    }
}

void verify_q6_colmajor_sparse_down() {
    std::string err;
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 2048u;
    constexpr uint32_t kMaxB = 32u;

    const auto h_bf16 = make_random_bf16(static_cast<size_t>(kRows) * kCols, 101u, 0.3f);
    const auto h_x = make_sparse_relu2_inputs(kMaxB, kCols, 202u);

    uint16_t* d_bf16 = nullptr;
    uint8_t* d_blocks = nullptr;
    float* d_rscales = nullptr;
    float* d_x = nullptr;
    float* d_y_row = nullptr;
    float* d_y_col = nullptr;
    uint16_t* d_dq_bf16_a = nullptr;
    uint16_t* d_dq_bf16_b = nullptr;
    uint8_t* d_dq_fp8_a = nullptr;
    uint8_t* d_dq_fp8_b = nullptr;
    float* d_dq_f32_a = nullptr;
    float* d_dq_f32_b = nullptr;

    ops::Q6Matrix w{};
    w.rows = kRows;
    w.cols = kCols;

    CHECK_CUDA(cudaMalloc(&d_bf16, h_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_blocks, w.data_bytes()));
    CHECK_CUDA(cudaMalloc(&d_rscales, w.row_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_row, static_cast<size_t>(kMaxB) * kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_col, static_cast<size_t>(kMaxB) * kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dq_bf16_a, static_cast<size_t>(kRows) * kCols * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_dq_bf16_b, static_cast<size_t>(kRows) * kCols * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_dq_fp8_a, static_cast<size_t>(kRows) * kCols));
    CHECK_CUDA(cudaMalloc(&d_dq_fp8_b, static_cast<size_t>(kRows) * kCols));
    CHECK_CUDA(cudaMalloc(&d_dq_f32_a, static_cast<size_t>(kRows) * kCols * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dq_f32_b, static_cast<size_t>(kRows) * kCols * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    w.blocks = d_blocks;
    w.row_scales = d_rscales;

    CHECK_OK(ops::quantize_bf16_to_q6_32(d_bf16, w.blocks, w.row_scales, kRows, kCols, err));

    ops::BlasContext blas;
    CHECK_OK(blas.init(nullptr, err));
    CHECK_OK(blas.dequant_q6_to_bf16(w, d_dq_bf16_a, nullptr, err));
    CHECK_OK(blas.dequant_q6_to_fp8(w, d_dq_fp8_a, nullptr, err));
    CHECK_OK(blas.dequant_q6_to_f32(w, d_dq_f32_a, nullptr, err));
    CHECK_OK(ops::gemv_q6_batch_exact(w, d_x, d_y_row, kMaxB, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_y_row(static_cast<size_t>(kMaxB) * kRows);
    CHECK_CUDA(cudaMemcpy(h_y_row.data(), d_y_row, h_y_row.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // In-place repack to col-major + idempotency check.
    CHECK_OK(ops::q6_repack_colmajor_inplace(w, nullptr, err));
    CHECK_COND(ops::q6_is_colmajor(w), "Q6 matrix must report colmajor=true after repack");
    CHECK_OK(ops::q6_repack_colmajor_inplace(w, nullptr, err));

    // Verify 0.000 KLD prefill dequant parity (BF16, FP8, F32 bit-identical!).
    CHECK_OK(blas.dequant_q6_to_bf16(w, d_dq_bf16_b, nullptr, err));
    CHECK_OK(blas.dequant_q6_to_fp8(w, d_dq_fp8_b, nullptr, err));
    CHECK_OK(blas.dequant_q6_to_f32(w, d_dq_f32_b, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> bf_a(static_cast<size_t>(kRows) * kCols), bf_b(bf_a.size());
    std::vector<uint8_t> fp8_a(bf_a.size()), fp8_b(bf_a.size());
    std::vector<float> f32_a(bf_a.size()), f32_b(bf_a.size());
    CHECK_CUDA(cudaMemcpy(bf_a.data(), d_dq_bf16_a, bf_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(bf_b.data(), d_dq_bf16_b, bf_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(fp8_a.data(), d_dq_fp8_a, fp8_a.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(fp8_b.data(), d_dq_fp8_b, fp8_b.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(f32_a.data(), d_dq_f32_a, f32_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(f32_b.data(), d_dq_f32_b, f32_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_COND(bf_a == bf_b, "Q6 colmajor dequant BF16 mismatch");
    CHECK_COND(fp8_a == fp8_b, "Q6 colmajor dequant FP8 mismatch");
    CHECK_COND(std::memcmp(f32_a.data(), f32_b.data(), f32_a.size() * sizeof(float)) == 0,
               "Q6 colmajor dequant F32 mismatch");

    // Collect B=1 reference for all 32 tokens individually via gemv_q6.
    std::vector<float> h_b1_all(static_cast<size_t>(kMaxB) * kRows);
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        CHECK_OK(ops::gemv_q6(w, d_x + static_cast<size_t>(b) * kCols,
                              d_y_col + static_cast<size_t>(b) * kRows, nullptr, err));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_b1_all.data(), d_y_col, h_b1_all.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify numerical match vs row-major Q6 (0.000 KLD; only FP32 summation order diff).
    float max_diff = 0.0f;
    for (size_t i = 0; i < h_b1_all.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(h_b1_all[i] - h_y_row[i]));
    }
    CHECK_COND(max_diff < 1e-3f, "Q6 colmajor vs row-major diff too large: %.6g", max_diff);

    // Verify 0-ULP bit-exact parity across B = 2, 3, 4 (sparse) and B = 5, 8, 16, 32 (dense col-major).
    const uint32_t batches[] = {2u, 3u, 4u, 5u, 8u, 16u, 32u};
    for (uint32_t B : batches) {
        CHECK_CUDA(cudaMemset(d_y_col, 0, static_cast<size_t>(B) * kRows * sizeof(float)));
        CHECK_OK(ops::gemv_q6_batch_exact(w, d_x, d_y_col, B, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_got(static_cast<size_t>(B) * kRows);
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_col, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> h_ref(h_b1_all.begin(), h_b1_all.begin() + static_cast<ptrdiff_t>(B * kRows));
        check_bit_exact_f32(h_ref, h_got, kRows, B, "q6_colmajor_exact_parity");
    }

    CHECK_CUDA(cudaFree(d_dq_f32_b));
    CHECK_CUDA(cudaFree(d_dq_f32_a));
    CHECK_CUDA(cudaFree(d_dq_fp8_b));
    CHECK_CUDA(cudaFree(d_dq_fp8_a));
    CHECK_CUDA(cudaFree(d_dq_bf16_b));
    CHECK_CUDA(cudaFree(d_dq_bf16_a));
    CHECK_CUDA(cudaFree(d_y_col));
    CHECK_CUDA(cudaFree(d_y_row));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_rscales));
    CHECK_CUDA(cudaFree(d_blocks));
    CHECK_CUDA(cudaFree(d_bf16));
    std::printf("[sparse_down_cs_lmhead] Q6 colmajor sparse-down: PASS (max_diff=%.2e, 0-ULP B=1..32)\n", max_diff);
}

void verify_nvfp4_colmajor_sparse_down() {
    std::string err;
    constexpr uint32_t kRows = 256u;
    constexpr uint32_t kCols = 1536u;
    constexpr uint32_t kMaxB = 32u;

    const auto h_bf16 = make_random_bf16(static_cast<size_t>(kRows) * kCols, 303u, 0.25f);
    const auto h_x = make_sparse_relu2_inputs(kMaxB, kCols, 404u);

    ops::Nvfp4Matrix w{};
    w.rows = kRows;
    w.cols = kCols;

    uint16_t* d_bf16 = nullptr;
    float* d_x = nullptr;
    float* d_y_row = nullptr;
    float* d_y_col = nullptr;
    uint16_t* d_dq_bf16_a = nullptr;
    uint16_t* d_dq_bf16_b = nullptr;
    uint8_t* d_dq_fp8_a = nullptr;
    uint8_t* d_dq_fp8_b = nullptr;
    float* d_dq_sc_a = nullptr;
    float* d_dq_sc_b = nullptr;

    CHECK_CUDA(cudaMalloc(&d_bf16, h_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&w.data, w.data_bytes()));
    CHECK_CUDA(cudaMalloc(&w.group_scales, w.group_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&w.row_scales, w.row_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_row, static_cast<size_t>(kMaxB) * kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_col, static_cast<size_t>(kMaxB) * kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dq_bf16_a, static_cast<size_t>(kRows) * kCols * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_dq_bf16_b, static_cast<size_t>(kRows) * kCols * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_dq_fp8_a, static_cast<size_t>(kRows) * kCols));
    CHECK_CUDA(cudaMalloc(&d_dq_fp8_b, static_cast<size_t>(kRows) * kCols));
    CHECK_CUDA(cudaMalloc(&d_dq_sc_a, kRows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dq_sc_b, kRows * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    CHECK_OK(ops::quantize_bf16_to_nvfp4_46(d_bf16, w.data, w.group_scales, w.row_scales, kRows, kCols, err));

    ops::BlasContext blas;
    CHECK_OK(blas.init(nullptr, err));
    CHECK_OK(blas.dequant_nvfp4_to_bf16(w, d_dq_bf16_a, nullptr, err));
    CHECK_OK(blas.dequant_nvfp4_to_fp8(w, d_dq_fp8_a, d_dq_sc_a, nullptr, err));
    CHECK_OK(ops::gemv_nvfp4_batch_exact(w, d_x, d_y_row, kMaxB, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_y_row(static_cast<size_t>(kMaxB) * kRows);
    CHECK_CUDA(cudaMemcpy(h_y_row.data(), d_y_row, h_y_row.size() * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK_OK(ops::nvfp4_repack_colmajor_inplace(w, nullptr, err));
    CHECK_COND(ops::nvfp4_is_colmajor(w), "NVFP4 matrix must report colmajor=true after repack");
    CHECK_OK(ops::nvfp4_repack_colmajor_inplace(w, nullptr, err));

    CHECK_OK(blas.dequant_nvfp4_to_bf16(w, d_dq_bf16_b, nullptr, err));
    CHECK_OK(blas.dequant_nvfp4_to_fp8(w, d_dq_fp8_b, d_dq_sc_b, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> bf_a(static_cast<size_t>(kRows) * kCols), bf_b(bf_a.size());
    std::vector<uint8_t> fp8_a(bf_a.size()), fp8_b(bf_a.size());
    std::vector<float> sc_a(kRows), sc_b(kRows);
    CHECK_CUDA(cudaMemcpy(bf_a.data(), d_dq_bf16_a, bf_a.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(bf_b.data(), d_dq_bf16_b, bf_b.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(fp8_a.data(), d_dq_fp8_a, fp8_a.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(fp8_b.data(), d_dq_fp8_b, fp8_b.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sc_a.data(), d_dq_sc_a, sc_a.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(sc_b.data(), d_dq_sc_b, sc_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_COND(bf_a == bf_b, "NVFP4 colmajor dequant BF16 mismatch");
    CHECK_COND(fp8_a == fp8_b, "NVFP4 colmajor dequant FP8 mismatch");
    CHECK_COND(std::memcmp(sc_a.data(), sc_b.data(), sc_a.size() * sizeof(float)) == 0,
               "NVFP4 colmajor dequant FP8 row scale mismatch");

    std::vector<float> h_b1_all(static_cast<size_t>(kMaxB) * kRows);
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        CHECK_OK(ops::gemv_nvfp4_batch_exact(w, d_x + static_cast<size_t>(b) * kCols,
                                             d_y_col + static_cast<size_t>(b) * kRows, 1u, nullptr, err));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_b1_all.data(), d_y_col, h_b1_all.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (size_t i = 0; i < h_b1_all.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(h_b1_all[i] - h_y_row[i]));
    }
    CHECK_COND(max_diff < 1e-3f, "NVFP4 colmajor vs row-major diff too large: %.6g", max_diff);

    const uint32_t batches[] = {2u, 3u, 4u, 5u, 8u, 16u, 32u};
    for (uint32_t B : batches) {
        CHECK_CUDA(cudaMemset(d_y_col, 0, static_cast<size_t>(B) * kRows * sizeof(float)));
        CHECK_OK(ops::gemv_nvfp4_batch_exact(w, d_x, d_y_col, B, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_got(static_cast<size_t>(B) * kRows);
        CHECK_CUDA(cudaMemcpy(h_got.data(), d_y_col, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> h_ref(h_b1_all.begin(), h_b1_all.begin() + static_cast<ptrdiff_t>(B * kRows));
        check_bit_exact_f32(h_ref, h_got, kRows, B, "nvfp4_colmajor_exact_parity");
    }

#if defined(EXTENSA_OPS_NVFP4_MOE)
    // Also verify gemv_nvfp4() and gemv_nvfp4_batch() honor w.colmajor bit-identically.
    {
        CHECK_CUDA(cudaMemset(d_y_col, 0, 4u * kRows * sizeof(float)));
        CHECK_OK(ops::gemv_nvfp4(w, d_x, d_y_col, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_g1(kRows);
        CHECK_CUDA(cudaMemcpy(h_g1.data(), d_y_col, kRows * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> h_r1(h_b1_all.begin(), h_b1_all.begin() + static_cast<ptrdiff_t>(kRows));
        check_bit_exact_f32(h_r1, h_g1, kRows, 1u, "nvfp4_colmajor_gemv_nvfp4");

        CHECK_CUDA(cudaMemset(d_y_col, 0, 4u * kRows * sizeof(float)));
        CHECK_OK(ops::gemv_nvfp4_batch(w, d_x, d_y_col, 4u, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_g4(4u * kRows);
        CHECK_CUDA(cudaMemcpy(h_g4.data(), d_y_col, h_g4.size() * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<float> h_r4(h_b1_all.begin(), h_b1_all.begin() + static_cast<ptrdiff_t>(4u * kRows));
        check_bit_exact_f32(h_r4, h_g4, kRows, 4u, "nvfp4_colmajor_gemv_nvfp4_batch");
    }
#endif

    CHECK_CUDA(cudaFree(d_dq_sc_b));
    CHECK_CUDA(cudaFree(d_dq_sc_a));
    CHECK_CUDA(cudaFree(d_dq_fp8_b));
    CHECK_CUDA(cudaFree(d_dq_fp8_a));
    CHECK_CUDA(cudaFree(d_dq_bf16_b));
    CHECK_CUDA(cudaFree(d_dq_bf16_a));
    CHECK_CUDA(cudaFree(d_y_col));
    CHECK_CUDA(cudaFree(d_y_row));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(w.row_scales));
    CHECK_CUDA(cudaFree(w.group_scales));
    CHECK_CUDA(cudaFree(w.data));
    CHECK_CUDA(cudaFree(d_bf16));
    std::printf("[sparse_down_cs_lmhead] NVFP4 colmajor sparse-down: PASS (max_diff=%.2e, 0-ULP B=1..32)\n", max_diff);
}

void verify_mxfp4_moe_colmajor_eyc2() {
    std::string err;
    ops::MxFp4ExpertLayout layout{};
    layout.latent_dim = 256u;
    layout.expert_hidden_dim = 1024u;
    const uint64_t w1_d = static_cast<uint64_t>(layout.expert_hidden_dim) * (layout.latent_dim >> 1);
    const uint64_t w1_s = static_cast<uint64_t>(layout.expert_hidden_dim) * (layout.latent_dim >> 5);
    const uint64_t w2_d = static_cast<uint64_t>(layout.latent_dim) * (layout.expert_hidden_dim >> 1);
    const uint64_t w2_s = static_cast<uint64_t>(layout.latent_dim) * (layout.expert_hidden_dim >> 5);
    layout.w1_data_off = 0ull;
    layout.w1_scale_off = w1_d;
    layout.w2_data_off = w1_d + w1_s;
    layout.w2_scale_off = w1_d + w1_s + w2_d;
    const uint64_t slot_bytes = layout.w2_scale_off + w2_s;

    constexpr uint32_t kNumExperts = 6u;
    constexpr uint32_t kTopK = 4u;
    constexpr uint32_t kMaxB = 8u;
    constexpr float kClampScale = 16.0f;

    std::mt19937 rng(505u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(121, 126);  // UE8M0 scales in [2^-6, 2^-1]
    std::normal_distribution<float> x_dist(0.0f, 0.5f);

    std::vector<uint8_t> h_slots(static_cast<size_t>(kNumExperts) * slot_bytes);
    for (uint32_t e = 0u; e < kNumExperts; ++e) {
        uint8_t* sp = h_slots.data() + static_cast<size_t>(e) * slot_bytes;
        for (uint64_t i = 0; i < w1_d; ++i) sp[layout.w1_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
        for (uint64_t i = 0; i < w1_s; ++i) sp[layout.w1_scale_off + i] = static_cast<uint8_t>(exp_dist(rng));
        for (uint64_t i = 0; i < w2_d; ++i) sp[layout.w2_data_off + i] = static_cast<uint8_t>(byte_dist(rng));
        for (uint64_t i = 0; i < w2_s; ++i) sp[layout.w2_scale_off + i] = static_cast<uint8_t>(exp_dist(rng));
    }
    std::vector<float> h_x(static_cast<size_t>(kMaxB) * layout.latent_dim);
    for (float& v : h_x) v = x_dist(rng);

    uint8_t* d_slots = nullptr;
    uint8_t** d_all_ptrs = nullptr;
    void* d_turn_scratch = nullptr;
    float* d_x = nullptr;
    void* d_moe_scratch = nullptr;
    float* d_out_row = nullptr;
    float* d_out_col = nullptr;

    const uint64_t turn_scratch_b = ops::mxfp4_turn_down_slot_scratch_bytes(layout) * 2ull;
    const uint64_t moe_scratch_b =
        ops::mxfp4_decode_tc_scratch_bytes(kMaxB, kMaxB * kTopK, layout.latent_dim, layout.expert_hidden_dim);

    CHECK_CUDA(cudaMalloc(&d_slots, h_slots.size()));
    CHECK_CUDA(cudaMalloc(&d_all_ptrs, kNumExperts * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_turn_scratch, turn_scratch_b));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_moe_scratch, moe_scratch_b));
    CHECK_CUDA(cudaMalloc(&d_out_row, static_cast<size_t>(kMaxB) * layout.latent_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_col, static_cast<size_t>(kMaxB) * layout.latent_dim * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<uint8_t*> h_ptrs(kNumExperts);
    for (uint32_t e = 0u; e < kNumExperts; ++e) h_ptrs[e] = d_slots + static_cast<size_t>(e) * slot_bytes;
    CHECK_CUDA(cudaMemcpy(d_all_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    // Verify lossless round-trip turn -> unturn (byte-for-byte identical!).
    CHECK_OK(ops::mxfp4_turn_down_colmajor_inplace(d_all_ptrs, kNumExperts, layout, d_turn_scratch, turn_scratch_b, nullptr, err));
    CHECK_OK(ops::mxfp4_unturn_down_rowmajor_inplace(d_all_ptrs, kNumExperts, layout, d_turn_scratch, turn_scratch_b, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<uint8_t> h_rt(h_slots.size());
    CHECK_CUDA(cudaMemcpy(h_rt.data(), d_slots, h_rt.size(), cudaMemcpyDeviceToHost));
    CHECK_COND(h_rt == h_slots, "MXFP4 turn -> unturn round-trip altered bytes");

    // Build deterministic routing for kMaxB tokens x kTopK experts.
    std::vector<uint32_t> routes(static_cast<size_t>(kMaxB) * kTopK);
    std::vector<float> weights(static_cast<size_t>(kMaxB) * kTopK);
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        for (uint32_t k = 0u; k < kTopK; ++k) {
            routes[b * kTopK + k] = (b + k) % kNumExperts;
            weights[b * kTopK + k] = 0.1f + 0.15f * static_cast<float>(k);
        }
    }

    float* d_weights = nullptr;
    const uint8_t** d_b1_ptrs = nullptr;
    uint8_t* d_b1_flags = nullptr;
    CHECK_CUDA(cudaMalloc(&d_weights, weights.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b1_ptrs, kTopK * sizeof(const uint8_t*)));
    CHECK_CUDA(cudaMalloc(&d_b1_flags, kTopK));
    CHECK_CUDA(cudaMemcpy(d_weights, weights.data(), weights.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Baseline unturned row-major B=1 outputs for all kMaxB tokens.
    std::vector<float> h_row_ref(static_cast<size_t>(kMaxB) * layout.latent_dim);
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        std::vector<const uint8_t*> rp(kTopK);
        for (uint32_t k = 0u; k < kTopK; ++k) rp[k] = h_ptrs[routes[b * kTopK + k]];
        CHECK_CUDA(cudaMemcpy(d_b1_ptrs, rp.data(), kTopK * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
        CHECK_OK(ops::mxfp4_experts_decode_tc(
            d_b1_ptrs, d_weights + b * kTopK, d_x + static_cast<size_t>(b) * layout.latent_dim,
            d_moe_scratch, d_out_row + static_cast<size_t>(b) * layout.latent_dim,
            kTopK, layout, kClampScale, nullptr, err));
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_row_ref.data(), d_out_row, h_row_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // Turn HALF of the experts (even indices 0, 2, 4) to test mixed turned/unturned execution!
    std::vector<uint8_t*> h_turn_even = {h_ptrs[0], h_ptrs[2], h_ptrs[4]};
    uint8_t** d_turn_even = nullptr;
    CHECK_CUDA(cudaMalloc(&d_turn_even, h_turn_even.size() * sizeof(uint8_t*)));
    CHECK_CUDA(cudaMemcpy(d_turn_even, h_turn_even.data(), h_turn_even.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_OK(ops::mxfp4_turn_down_colmajor_inplace(d_turn_even, 3u, layout, d_turn_scratch, turn_scratch_b, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> expert_is_cm = {1u, 0u, 1u, 0u, 1u, 0u};

    auto run_parity_suite = [&](bool all_cm, const char* suite_tag) {
        std::vector<float> h_b1(static_cast<size_t>(kMaxB) * layout.latent_dim);
        for (uint32_t b = 0u; b < kMaxB; ++b) {
            std::vector<const uint8_t*> rp(kTopK);
            std::vector<uint8_t> rf(kTopK);
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const uint32_t e = routes[b * kTopK + k];
                rp[k] = h_ptrs[e];
                rf[k] = all_cm ? 1u : expert_is_cm[e];
            }
            CHECK_CUDA(cudaMemcpy(d_b1_ptrs, rp.data(), kTopK * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_b1_flags, rf.data(), kTopK, cudaMemcpyHostToDevice));
            CHECK_OK(ops::mxfp4_experts_decode_tc(
                d_b1_ptrs, d_weights + b * kTopK, d_x + static_cast<size_t>(b) * layout.latent_dim,
                d_moe_scratch, d_out_col + static_cast<size_t>(b) * layout.latent_dim,
                kTopK, layout, kClampScale, nullptr, err, true, -1,
                all_cm ? nullptr : d_b1_flags, all_cm));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(h_b1.data(), d_out_col, h_b1.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (size_t i = 0; i < h_b1.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(h_b1[i] - h_row_ref[i]));
        }
        CHECK_COND(max_diff < 5e-3f, "%s: colmajor vs unturned f16tc diff too large: %.6g", suite_tag, max_diff);

        // Grouped batched verify across B = 1, 2 (sparse ey_c2) and B = 3, 4, 8 (dense col-major ey_c2).
        const uint32_t batches[] = {1u, 2u, 3u, 4u, 8u};
        for (uint32_t B : batches) {
            std::vector<const uint8_t*> u_slots;
            std::vector<uint8_t> u_flags;
            std::vector<uint32_t> u_off, u_cnt, pair_tok, pair_pos(static_cast<size_t>(B) * kTopK);
            for (uint32_t e = 0u; e < kNumExperts; ++e) {
                uint32_t off = static_cast<uint32_t>(pair_tok.size());
                uint32_t cnt = 0u;
                for (uint32_t b = 0u; b < B; ++b) {
                    for (uint32_t k = 0u; k < kTopK; ++k) {
                        if (routes[b * kTopK + k] == e) {
                            pair_pos[b * kTopK + k] = static_cast<uint32_t>(pair_tok.size());
                            pair_tok.push_back(b);
                            ++cnt;
                        }
                    }
                }
                if (cnt > 0u) {
                    u_slots.push_back(h_ptrs[e]);
                    u_flags.push_back(all_cm ? 1u : expert_is_cm[e]);
                    u_off.push_back(off);
                    u_cnt.push_back(cnt);
                }
            }
            const uint32_t U = static_cast<uint32_t>(u_slots.size());
            const uint8_t** d_us = nullptr;
            uint8_t* d_uf = nullptr;
            uint32_t *d_uo = nullptr, *d_uc = nullptr, *d_pt = nullptr, *d_pp = nullptr;
            CHECK_CUDA(cudaMalloc(&d_us, U * sizeof(const uint8_t*)));
            CHECK_CUDA(cudaMalloc(&d_uf, U));
            CHECK_CUDA(cudaMalloc(&d_uo, U * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_uc, U * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_pt, pair_tok.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMalloc(&d_pp, pair_pos.size() * sizeof(uint32_t)));
            CHECK_CUDA(cudaMemcpy(d_us, u_slots.data(), U * sizeof(const uint8_t*), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_uf, u_flags.data(), U, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_uo, u_off.data(), U * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_uc, u_cnt.data(), U * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pt, pair_tok.data(), pair_tok.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_pp, pair_pos.data(), pair_pos.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

            CHECK_CUDA(cudaMemset(d_out_col, 0, static_cast<size_t>(B) * layout.latent_dim * sizeof(float)));
            CHECK_OK(ops::mxfp4_experts_grouped_decode_tc(
                d_us, d_uo, d_uc, U, d_pt, d_pp, d_weights, d_x, d_moe_scratch, d_out_col,
                B, kTopK, layout, kClampScale, nullptr, err, true, nullptr, -1,
                all_cm ? nullptr : d_uf, all_cm));
            CHECK_CUDA(cudaDeviceSynchronize());

            std::vector<float> h_got(static_cast<size_t>(B) * layout.latent_dim);
            CHECK_CUDA(cudaMemcpy(h_got.data(), d_out_col, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> h_ref(h_b1.begin(), h_b1.begin() + static_cast<ptrdiff_t>(B * layout.latent_dim));
            check_bit_exact_f32(h_ref, h_got, layout.latent_dim, B, suite_tag);

            CHECK_CUDA(cudaFree(d_pp));
            CHECK_CUDA(cudaFree(d_pt));
            CHECK_CUDA(cudaFree(d_uc));
            CHECK_CUDA(cudaFree(d_uo));
            CHECK_CUDA(cudaFree(d_uf));
            CHECK_CUDA(cudaFree(d_us));
        }
        std::printf("[sparse_down_cs_lmhead] MXFP4 MoE %s: PASS (max_diff=%.2e, 0-ULP B=1..8)\n", suite_tag, max_diff);
    };

    run_parity_suite(false, "mixed_turned_unturned");

    // Turn remaining odd experts (1, 3, 5) to verify all_slots_colmajor=true fast path.
    std::vector<uint8_t*> h_turn_odd = {h_ptrs[1], h_ptrs[3], h_ptrs[5]};
    CHECK_CUDA(cudaMemcpy(d_turn_even, h_turn_odd.data(), h_turn_odd.size() * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_OK(ops::mxfp4_turn_down_colmajor_inplace(d_turn_even, 3u, layout, d_turn_scratch, turn_scratch_b, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());
    run_parity_suite(true, "all_turned_colmajor");

    CHECK_CUDA(cudaFree(d_turn_even));
    CHECK_CUDA(cudaFree(d_b1_flags));
    CHECK_CUDA(cudaFree(d_b1_ptrs));
    CHECK_CUDA(cudaFree(d_weights));
    CHECK_CUDA(cudaFree(d_out_col));
    CHECK_CUDA(cudaFree(d_out_row));
    CHECK_CUDA(cudaFree(d_moe_scratch));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_turn_scratch));
    CHECK_CUDA(cudaFree(d_all_ptrs));
    CHECK_CUDA(cudaFree(d_slots));
}

void verify_cauchy_schwarz_lmhead() {
    std::string err;
    constexpr uint32_t kRows = 8192u;
    constexpr uint32_t kCols = 3072u;
    constexpr uint32_t kBatch = 4u;
    constexpr uint32_t kTopK = 64u;

    // Build synthetic lm_head with 20x outlier channels and exact zero columns.
    std::mt19937 rng(707u);
    std::normal_distribution<float> w_dist(0.0f, 0.08f);
    std::vector<uint16_t> h_bf16(static_cast<size_t>(kRows) * kCols);
    for (uint32_t r = 0u; r < kRows; ++r) {
        for (uint32_t c = 0u; c < kCols; ++c) {
            float v = w_dist(rng);
            if (c < 16u) v = 0.0f;            // exact zero columns (tests D[k] clamp)
            else if (c < 32u) v *= 12.0f;     // heavy outlier columns
            h_bf16[static_cast<size_t>(r) * kCols + c] = float_to_bf16(v);
        }
    }

    // Build inputs: rows 0..1 peaked (fewer than kTopK tokens pass min_p=0.005 -> tests seed backfill),
    // rows 2..3 flatter (more than kTopK tokens pass min_p -> tests exact top-K & tail-certificate).
    std::vector<float> h_x(static_cast<size_t>(kBatch) * kCols);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    for (uint32_t b = 0u; b < kBatch; ++b) {
        const float amp = (b < 2u) ? 4.0f : 0.25f;
        for (uint32_t c = 0u; c < kCols; ++c) {
            float v = x_dist(rng) * amp;
            if (c >= 16u && c < 32u) v *= 3.0f;
            h_x[static_cast<size_t>(b) * kCols + c] = v;
        }
    }

    ops::Q6Matrix w{};
    w.rows = kRows;
    w.cols = kCols;

    uint16_t* d_bf16 = nullptr;
    float* d_x = nullptr;
    void* d_scratch = nullptr;
    int32_t* d_ids_ref = nullptr;
    float* d_vals_ref = nullptr;
    int32_t* d_ids_got = nullptr;
    float* d_vals_got = nullptr;
    uint32_t* d_surv = nullptr;

    const uint64_t scratch_b = std::max(
        ops::gemv_q6_lmhead_screen_scratch_bytes(kRows, kCols, kBatch, kTopK),
        ops::gemv_q6_lmhead_topk_scratch_bytes(kCols, kBatch, kTopK));

    CHECK_CUDA(cudaMalloc(&d_bf16, h_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&w.blocks, w.data_bytes()));
    CHECK_CUDA(cudaMalloc(&w.row_scales, w.row_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_scratch, scratch_b));
    CHECK_CUDA(cudaMalloc(&d_ids_ref, static_cast<size_t>(kBatch) * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals_ref, static_cast<size_t>(kBatch) * kTopK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ids_got, static_cast<size_t>(kBatch) * kTopK * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_vals_got, static_cast<size_t>(kBatch) * kTopK * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_surv, sizeof(uint32_t)));

    CHECK_CUDA(cudaMemcpy(d_bf16, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_OK(ops::quantize_bf16_to_q6_32(d_bf16, w.blocks, w.row_scales, kRows, kCols, err));
    CHECK_OK(ops::q6_repack_bitplane_inplace(w, nullptr, err));

    if (!ops::q6_is_bitplane(w)) {
        // sm_61 skips bitplane repack; cleanup and pass cleanly.
        ops::q6_unregister_bitplane(w.blocks);
        CHECK_CUDA(cudaFree(d_surv));
        CHECK_CUDA(cudaFree(d_vals_got));
        CHECK_CUDA(cudaFree(d_ids_got));
        CHECK_CUDA(cudaFree(d_vals_ref));
        CHECK_CUDA(cudaFree(d_ids_ref));
        CHECK_CUDA(cudaFree(d_scratch));
        CHECK_CUDA(cudaFree(d_x));
        CHECK_CUDA(cudaFree(w.row_scales));
        CHECK_CUDA(cudaFree(w.blocks));
        CHECK_CUDA(cudaFree(d_bf16));
        return;
    }
    CHECK_COND(ops::q6_bitplane_has_cs_norms(w), "bitplane repack must build Cauchy-Schwarz en[r]");

    // 1. Greedy T=0 argmax: CS vs unscreened exact (0 mismatches) + tighter survivors than legacy L1!
    CHECK_OK(ops::gemv_q6_lmhead_argmax_batch(w, d_x, kBatch, d_scratch, d_ids_ref, nullptr, err));
    ops::q6_lmhead_cs_screen_set_override(1);
    CHECK_OK(ops::gemv_q6_lmhead_screened_argmax_batch(w, d_x, kBatch, d_scratch, d_ids_got, nullptr, err, d_surv));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> arg_ref(kBatch), arg_cs(kBatch);
    uint32_t surv_cs = 0u, surv_l1 = 0u;
    CHECK_CUDA(cudaMemcpy(arg_ref.data(), d_ids_ref, kBatch * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(arg_cs.data(), d_ids_got, kBatch * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&surv_cs, d_surv, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_COND(arg_ref == arg_cs, "Cauchy-Schwarz screened argmax mismatch vs unscreened");

    ops::q6_lmhead_cs_screen_set_override(0);
    CHECK_OK(ops::gemv_q6_lmhead_screened_argmax_batch(w, d_x, kBatch, d_scratch, d_ids_got, nullptr, err, d_surv));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(&surv_l1, d_surv, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_COND(surv_cs <= surv_l1, "Expected CS survivors (%u) <= L1 survivors (%u)", surv_cs, surv_l1);

    // 2. Unscreened exact top-K reference.
    CHECK_OK(ops::gemv_q6_lmhead_topk_batch(w, d_x, kBatch, kTopK, d_scratch, d_ids_ref, d_vals_ref, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> topk_ids_ref(static_cast<size_t>(kBatch) * kTopK);
    std::vector<float> topk_vals_ref(static_cast<size_t>(kBatch) * kTopK);
    CHECK_CUDA(cudaMemcpy(topk_ids_ref.data(), d_ids_ref, topk_ids_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(topk_vals_ref.data(), d_vals_ref, topk_vals_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    // 3. Certified T=1.0, min_p=0.005 screening: 0 certified mismatches for all tokens >= max + log(0.005)!
    ops::q6_lmhead_cs_screen_set_override(1);
    ops::lmhead_screen_topk_set_override(0);  // Ensure min_p activates CS screening even with EXTENSA_LMHEAD_SCREEN_TOPK=0!
    const float min_p_delta = std::log(0.005f);
    uint32_t surv_minp = 0u;
    CHECK_OK(ops::gemv_q6_lmhead_screened_topk_batch(
        w, d_x, kBatch, kTopK, d_scratch, d_ids_got, d_vals_got, nullptr, err, d_surv, min_p_delta));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int32_t> topk_ids_got(static_cast<size_t>(kBatch) * kTopK);
    std::vector<float> topk_vals_got(static_cast<size_t>(kBatch) * kTopK);
    CHECK_CUDA(cudaMemcpy(topk_ids_got.data(), d_ids_got, topk_ids_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(topk_vals_got.data(), d_vals_got, topk_vals_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&surv_minp, d_surv, sizeof(uint32_t), cudaMemcpyDeviceToHost));

    for (uint32_t b = 0u; b < kBatch; ++b) {
        const float max_ref = topk_vals_ref[b * kTopK];
        const float cutoff = max_ref + min_p_delta;
        std::unordered_set<int32_t> seen;
        for (uint32_t j = 0u; j < kTopK; ++j) {
            const int32_t gid = topk_ids_got[b * kTopK + j];
            const float gval = topk_vals_got[b * kTopK + j];
            CHECK_COND(gid >= 0 && static_cast<uint32_t>(gid) < kRows, "min_p invalid token id %d", gid);
            CHECK_COND(seen.insert(gid).second, "min_p duplicate token id %d at b=%u j=%u", gid, b, j);
            if (j > 0u) {
                CHECK_COND(gval <= topk_vals_got[b * kTopK + j - 1u], "min_p output not sorted descending");
            }
            const int32_t rid = topk_ids_ref[b * kTopK + j];
            const float rval = topk_vals_ref[b * kTopK + j];
            if (rval >= cutoff) {
                CHECK_COND(gid == rid, "min_p certified mismatch at b=%u j=%u: ref=%d(%.6f) got=%d(%.6f) cutoff=%.6f",
                           b, j, rid, rval, gid, gval, cutoff);
                uint32_t ru = 0u, gu = 0u;
                std::memcpy(&ru, &rval, sizeof(ru));
                std::memcpy(&gu, &gval, sizeof(gu));
                CHECK_COND(ru == gu, "min_p logit bit mismatch at b=%u j=%u", b, j);
            }
        }
        // Tail-certificate parity: if reference had >kTopK rows above cutoff, got tail must also stay >= cutoff.
        if (topk_vals_ref[b * kTopK + kTopK - 1u] >= cutoff) {
            CHECK_COND(topk_vals_got[b * kTopK + kTopK - 1u] >= cutoff,
                       "min_p tail-certificate violated at b=%u", b);
        }
    }

    // 4. Auto-fallback when min_p == 0 (-inf) and EXTENSA_LMHEAD_SCREEN_TOPK=0 (DEAD_ENDS #15):
    // must match unscreened top-K bit-for-bit across all kTopK entries.
    CHECK_OK(ops::gemv_q6_lmhead_screened_topk_batch(
        w, d_x, kBatch, kTopK, d_scratch, d_ids_got, d_vals_got, nullptr, err, nullptr,
        -std::numeric_limits<float>::infinity()));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(topk_ids_got.data(), d_ids_got, topk_ids_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(topk_vals_got.data(), d_vals_got, topk_vals_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_COND(topk_ids_got == topk_ids_ref, "min_p==0 auto-fallback IDs mismatch");
    CHECK_COND(std::memcmp(topk_vals_got.data(), topk_vals_ref.data(), topk_vals_ref.size() * sizeof(float)) == 0,
               "min_p==0 auto-fallback vals mismatch");

    // 5. Explicit EXTENSA_LMHEAD_SCREEN_TOPK=1 + CS en[r]: 100% bit-exact top-K vs unscreened!
    ops::lmhead_screen_topk_set_override(1);
    CHECK_OK(ops::gemv_q6_lmhead_screened_topk_batch(
        w, d_x, kBatch, kTopK, d_scratch, d_ids_got, d_vals_got, nullptr, err, nullptr,
        -std::numeric_limits<float>::infinity()));
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(topk_ids_got.data(), d_ids_got, topk_ids_got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(topk_vals_got.data(), d_vals_got, topk_vals_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_COND(topk_ids_got == topk_ids_ref, "CS screened top-K exact IDs mismatch");
    CHECK_COND(std::memcmp(topk_vals_got.data(), topk_vals_ref.data(), topk_vals_ref.size() * sizeof(float)) == 0,
               "CS screened top-K exact vals mismatch");

    ops::lmhead_screen_topk_set_override(-1);
    ops::q6_lmhead_cs_screen_set_override(-1);
    ops::q6_unregister_bitplane(w.blocks);
    CHECK_COND(!ops::q6_bitplane_has_cs_norms(w), "unregister must clear CS norms");

    CHECK_CUDA(cudaFree(d_surv));
    CHECK_CUDA(cudaFree(d_vals_got));
    CHECK_CUDA(cudaFree(d_ids_got));
    CHECK_CUDA(cudaFree(d_vals_ref));
    CHECK_CUDA(cudaFree(d_ids_ref));
    CHECK_CUDA(cudaFree(d_scratch));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(w.row_scales));
    CHECK_CUDA(cudaFree(w.blocks));
    CHECK_CUDA(cudaFree(d_bf16));
    std::printf("[sparse_down_cs_lmhead] Cauchy-Schwarz lm_head: PASS (argmax surv CS=%u vs L1=%u, min_p surv=%u/%u)\n",
                surv_cs, surv_l1, surv_minp, kRows);
}

}  // namespace

void test_mistral5_sparse_down_cs_lmhead() {
    verify_q6_colmajor_sparse_down();
    verify_nvfp4_colmajor_sparse_down();
    verify_mxfp4_moe_colmajor_eyc2();
    verify_cauchy_schwarz_lmhead();
}
