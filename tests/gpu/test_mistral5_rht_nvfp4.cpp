// GPU unit tests for Mistral 5 S2/S3 kernels:
//   - RHT-128 warp-local rotation (standalone + fused into wide_write_dual_read_rmsnorm)
//   - RHT-128 NVFP4 4/6 quantization + 0-ULP bit-exact B=1..32 gemv_nvfp4_batch_exact
//   - Compact Q6Block256 quantization + 0-ULP bit-exact B=1..32 gemv_q6_256_batch_exact
//   - GDP small-decay (|g| < 1/32) FP64 Taylor accuracy under --use_fast_math
//   - DSA split sub-page Fp8_528_Split + host-mapped PCIe UVA (has_host_pages=true, zero cp.async)

#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/models/mistral5/ops_gdp.hpp"
#include "extensa/models/mistral5/ops_wide_res.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv_nvfp4.hpp"
#include "extensa/ops/gemv_q6.hpp"
#include "extensa/ops/rht128.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

namespace ops = extensa::ops;
namespace m5k = extensa::models::mistral5::kernels;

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

void check_rht128_rotate_gpu() {
    constexpr uint32_t kBatch = 4u;
    constexpr uint32_t kDim = 3072u;
    std::mt19937 rng(101u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> h_in(kBatch * kDim);
    for (float& v : h_in) v = dist(rng);
    h_in[13] = 27.5f;
    h_in[kDim + 511] = -33.25f;

    std::vector<float> h_ref(kBatch * kDim);
    for (uint32_t b = 0u; b < kBatch; ++b) {
        ops::rht128_rotate_host(h_in.data() + b * kDim, h_ref.data() + b * kDim, kDim);
    }

    float *d_in = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, h_in.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    CHECK_OK(ops::rht128_rotate_f32(d_in, d_out, kBatch, kDim, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_got(kBatch * kDim);
    CHECK_CUDA(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_err = 0.0f;
    for (size_t i = 0; i < h_got.size(); ++i) {
        CHECK_COND(std::isfinite(h_got[i]), "non-finite rht128 output at %zu", i);
        max_err = std::fmax(max_err, std::fabs(h_got[i] - h_ref[i]));
    }
    CHECK_COND(max_err < 1e-4f, "rht128_rotate_f32 max_err=%g", max_err);

    CHECK_CUDA(cudaFree(d_in));
    CHECK_CUDA(cudaFree(d_out));
    std::printf("[rht_nvfp4] PASS rht128_rotate_f32 (max_err=%g)\n", max_err);
}

void check_wide_res_fused_rht128_gpu(uint32_t dim, uint32_t batch) {
    constexpr uint32_t kStreams = 3u;
    std::mt19937 rng(202u + dim + batch);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    std::vector<uint16_t> h_H(batch * kStreams * dim);
    std::vector<uint16_t> h_delta(batch * dim);
    std::vector<float> h_gamma1(dim), h_gamma2(dim);
    for (auto& v : h_H) v = host_f32_to_bf16(dist(rng));
    for (auto& v : h_delta) v = host_f32_to_bf16(dist(rng));
    for (float& v : h_gamma1) v = 0.8f + 0.4f * dist(rng);
    for (float& v : h_gamma2) v = 0.8f + 0.4f * dist(rng);

    const std::vector<float> h_wl = {0.2f, -0.3f, 0.5f};
    const std::vector<float> h_ret = {2.0f, 1.5f, 2.5f};
    const std::vector<float> h_r1 = {0.1f, -0.2f, 0.4f};
    const std::vector<float> h_r2 = {-0.4f, 0.3f, 0.2f};

    uint16_t *d_H_fused = nullptr, *d_H_ref = nullptr, *d_delta = nullptr;
    float *d_g1 = nullptr, *d_g2 = nullptr, *d_wl = nullptr, *d_ret = nullptr, *d_r1 = nullptr, *d_r2 = nullptr;
    float *d_o1_f = nullptr, *d_o2_f = nullptr, *d_o1_rht = nullptr, *d_o2_rht = nullptr;
    float *d_o1_ref = nullptr, *d_o2_ref = nullptr, *d_o1_rht_ref = nullptr, *d_o2_rht_ref = nullptr;

    CHECK_CUDA(cudaMalloc(&d_H_fused, h_H.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_H_ref, h_H.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_delta, h_delta.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_g1, dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_g2, dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wl, kStreams * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ret, kStreams * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_r1, kStreams * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_r2, kStreams * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o1_f, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o2_f, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o1_rht, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o2_rht, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o1_ref, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o2_ref, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o1_rht_ref, batch * dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_o2_rht_ref, batch * dim * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_H_fused, h_H.data(), h_H.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_H_ref, h_H.data(), h_H.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_delta, h_delta.data(), h_delta.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_g1, h_gamma1.data(), dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_g2, h_gamma2.data(), dim * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wl, h_wl.data(), kStreams * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ret, h_ret.data(), kStreams * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_r1, h_r1.data(), kStreams * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_r2, h_r2.data(), kStreams * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    m5k::WideWriteDualReadParams pf{};
    pf.H_bf16 = d_H_fused;
    pf.delta_a = d_delta;
    pf.delta_is_bf16 = true;
    pf.write_logits = d_wl;
    pf.retention_logits = d_ret;
    pf.read1_logits = d_r1;
    pf.gamma1 = d_g1;
    pf.out1_f32 = d_o1_f;
    pf.out1_rht128_f32 = d_o1_rht;
    pf.read2_logits = d_r2;
    pf.gamma2 = d_g2;
    pf.out2_f32 = d_o2_f;
    pf.out2_rht128_f32 = d_o2_rht;
    pf.dim = dim;
    pf.batch = batch;
    CHECK_OK(m5k::wide_write_dual_read_rmsnorm(pf, nullptr, err));

    m5k::WideWriteDualReadParams pr = pf;
    pr.H_bf16 = d_H_ref;
    pr.out1_f32 = d_o1_ref;
    pr.out2_f32 = d_o2_ref;
    pr.out1_rht128_f32 = nullptr;
    pr.out2_rht128_f32 = nullptr;
    CHECK_OK(m5k::wide_write_dual_read_rmsnorm(pr, nullptr, err));
    CHECK_OK(ops::rht128_rotate_f32(d_o1_ref, d_o1_rht_ref, batch, dim, nullptr, err));
    CHECK_OK(ops::rht128_rotate_f32(d_o2_ref, d_o2_rht_ref, batch, dim, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    const size_t n = static_cast<size_t>(batch) * dim;
    std::vector<float> o1_f(n), o2_f(n), o1_r(n), o2_r(n), o1_rht(n), o2_rht(n), o1_rht_ref(n), o2_rht_ref(n);
    CHECK_CUDA(cudaMemcpy(o1_f.data(), d_o1_f, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o2_f.data(), d_o2_f, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o1_r.data(), d_o1_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o2_r.data(), d_o2_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o1_rht.data(), d_o1_rht, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o2_rht.data(), d_o2_rht, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o1_rht_ref.data(), d_o1_rht_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o2_rht_ref.data(), d_o2_rht_ref, n * sizeof(float), cudaMemcpyDeviceToHost));

    CHECK_COND(count_bit_diffs(o1_f.data(), o1_r.data(), n) == 0, "wide_res out1_f32 bit drift");
    CHECK_COND(count_bit_diffs(o2_f.data(), o2_r.data(), n) == 0, "wide_res out2_f32 bit drift");
    float max_d1 = 0.0f, max_d2 = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        max_d1 = std::fmax(max_d1, std::fabs(o1_rht[i] - o1_rht_ref[i]));
        max_d2 = std::fmax(max_d2, std::fabs(o2_rht[i] - o2_rht_ref[i]));
    }
    CHECK_COND(max_d1 < 1e-4f && max_d2 < 1e-4f,
               "wide_res fused rht128 mismatch dim=%u B=%u: d1=%g d2=%g", dim, batch, max_d1, max_d2);

    CHECK_CUDA(cudaFree(d_H_fused));
    CHECK_CUDA(cudaFree(d_H_ref));
    CHECK_CUDA(cudaFree(d_delta));
    CHECK_CUDA(cudaFree(d_g1));
    CHECK_CUDA(cudaFree(d_g2));
    CHECK_CUDA(cudaFree(d_wl));
    CHECK_CUDA(cudaFree(d_ret));
    CHECK_CUDA(cudaFree(d_r1));
    CHECK_CUDA(cudaFree(d_r2));
    CHECK_CUDA(cudaFree(d_o1_f));
    CHECK_CUDA(cudaFree(d_o2_f));
    CHECK_CUDA(cudaFree(d_o1_rht));
    CHECK_CUDA(cudaFree(d_o2_rht));
    CHECK_CUDA(cudaFree(d_o1_ref));
    CHECK_CUDA(cudaFree(d_o2_ref));
    CHECK_CUDA(cudaFree(d_o1_rht_ref));
    CHECK_CUDA(cudaFree(d_o2_rht_ref));
    std::printf("[rht_nvfp4] PASS wide_res fused rht128 dim=%u B=%u (d1=%g d2=%g)\n", dim, batch, max_d1, max_d2);
}

void check_nvfp4_rht128_gemv_exact_gpu(uint32_t rows, uint32_t cols) {
    constexpr uint32_t kMaxB = 32u;
    std::mt19937 rng(303u + rows + cols);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(rows) * cols);
    std::vector<float> h_w_f32(static_cast<size_t>(rows) * cols);
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < cols; ++c) {
            float v = dist(rng);
            if (c == 7u || c == 257u) v *= 12.0f;  // channel outlier stress test
            const uint16_t b = host_f32_to_bf16(v);
            h_w_bf16[static_cast<size_t>(r) * cols + c] = b;
            h_w_f32[static_cast<size_t>(r) * cols + c] = host_bf16_to_f32(b);
        }
    }

    std::vector<float> h_x(static_cast<size_t>(kMaxB) * cols);
    for (float& v : h_x) v = dist(rng);

    std::vector<float> h_ref_b0(rows, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            acc += static_cast<double>(h_w_f32[static_cast<size_t>(r) * cols + c]) * static_cast<double>(h_x[c]);
        }
        h_ref_b0[r] = static_cast<float>(acc);
    }

    uint16_t* d_w_bf16 = nullptr;
    uint8_t *d_data = nullptr, *d_gs = nullptr;
    float *d_rs = nullptr, *d_x = nullptr, *d_xr = nullptr, *d_y_single = nullptr, *d_y_batch = nullptr;

    ops::Nvfp4Matrix mat{};
    mat.rows = rows;
    mat.cols = cols;
    CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_data, mat.data_bytes()));
    CHECK_CUDA(cudaMalloc(&d_gs, mat.group_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&d_rs, mat.row_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xr, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_single, static_cast<size_t>(kMaxB) * rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_batch, static_cast<size_t>(kMaxB) * rows * sizeof(float)));
    mat.data = d_data;
    mat.group_scales = d_gs;
    mat.row_scales = d_rs;

    CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    CHECK_OK(ops::quantize_bf16_to_nvfp4_46_rht128(d_w_bf16, d_data, d_gs, d_rs, rows, cols, err));
    CHECK_OK(ops::rht128_rotate_f32(d_x, d_xr, kMaxB, cols, nullptr, err));

    // Compute B=1 reference for every token b in 0..kMaxB-1.
    for (uint32_t b = 0u; b < kMaxB; ++b) {
        CHECK_OK(ops::gemv_nvfp4_batch_exact(mat, d_xr + static_cast<size_t>(b) * cols,
                                             d_y_single + static_cast<size_t>(b) * rows, 1u, nullptr, err));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_single(static_cast<size_t>(kMaxB) * rows);
    CHECK_CUDA(cudaMemcpy(h_single.data(), d_y_single, h_single.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> got_b0(h_single.begin(), h_single.begin() + rows);
    const double cos0 = cosine_similarity(got_b0, h_ref_b0);
    CHECK_COND(cos0 >= 0.994, "RHT-128 NVFP4 GEMV rows=%u cols=%u low cosine=%g", rows, cols, cos0);

    // Strict 0-ULP bit-exact parity across B=2, 4, 8, 16, 32!
    for (uint32_t B : {2u, 4u, 8u, 16u, 32u}) {
        CHECK_CUDA(cudaMemset(d_y_batch, 0, static_cast<size_t>(B) * rows * sizeof(float)));
        CHECK_OK(ops::gemv_nvfp4_batch_exact(mat, d_xr, d_y_batch, B, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_batch(static_cast<size_t>(B) * rows);
        CHECK_CUDA(cudaMemcpy(h_batch.data(), d_y_batch, h_batch.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const size_t diffs = count_bit_diffs(h_batch.data(), h_single.data(), static_cast<size_t>(B) * rows);
        CHECK_COND(diffs == 0, "gemv_nvfp4_batch_exact rows=%u cols=%u B=%u had %zu bit diffs vs B=1!",
                   rows, cols, B, diffs);
    }

    CHECK_CUDA(cudaFree(d_w_bf16));
    CHECK_CUDA(cudaFree(d_data));
    CHECK_CUDA(cudaFree(d_gs));
    CHECK_CUDA(cudaFree(d_rs));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xr));
    CHECK_CUDA(cudaFree(d_y_single));
    CHECK_CUDA(cudaFree(d_y_batch));
    std::printf("[rht_nvfp4] PASS gemv_nvfp4_batch_exact RHT-128 [%u x %u] cos=%.6f (0-ULP B=1..32)\n",
                rows, cols, cos0);
}

void check_q6_256_gemv_exact_gpu(uint32_t rows, uint32_t cols) {
    constexpr uint32_t kMaxB = 32u;
    std::mt19937 rng(404u + rows + cols);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(rows) * cols);
    std::vector<float> h_w_f32(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < h_w_bf16.size(); ++i) {
        const uint16_t b = host_f32_to_bf16(dist(rng));
        h_w_bf16[i] = b;
        h_w_f32[i] = host_bf16_to_f32(b);
    }
    std::vector<float> h_x(static_cast<size_t>(kMaxB) * cols);
    for (float& v : h_x) v = dist(rng);

    std::vector<float> h_ref_b0(rows, 0.0f);
    for (uint32_t r = 0u; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            acc += static_cast<double>(h_w_f32[static_cast<size_t>(r) * cols + c]) * static_cast<double>(h_x[c]);
        }
        h_ref_b0[r] = static_cast<float>(acc);
    }

    ops::Q6_256Matrix mat{};
    mat.rows = rows;
    mat.cols = cols;
    uint16_t* d_w_bf16 = nullptr;
    float *d_x = nullptr, *d_y_single = nullptr, *d_y_batch = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w_bf16, h_w_bf16.size() * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&mat.blocks, mat.data_bytes()));
    CHECK_CUDA(cudaMalloc(&mat.row_scales, mat.row_scale_bytes()));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_single, static_cast<size_t>(kMaxB) * rows * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_batch, static_cast<size_t>(kMaxB) * rows * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_w_bf16, h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    CHECK_OK(ops::quantize_bf16_to_q6_256(d_w_bf16, mat.blocks, mat.row_scales, rows, cols, err));

    for (uint32_t b = 0u; b < kMaxB; ++b) {
        CHECK_OK(ops::gemv_q6_256(mat, d_x + static_cast<size_t>(b) * cols,
                                  d_y_single + static_cast<size_t>(b) * rows, nullptr, err));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> h_single(static_cast<size_t>(kMaxB) * rows);
    CHECK_CUDA(cudaMemcpy(h_single.data(), d_y_single, h_single.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> got_b0(h_single.begin(), h_single.begin() + rows);
    const double cos0 = cosine_similarity(got_b0, h_ref_b0);
    CHECK_COND(cos0 >= 0.9995, "Q6_256 GEMV rows=%u cols=%u low cosine=%g", rows, cols, cos0);

    for (uint32_t B : {2u, 4u, 8u, 16u, 32u}) {
        CHECK_CUDA(cudaMemset(d_y_batch, 0, static_cast<size_t>(B) * rows * sizeof(float)));
        CHECK_OK(ops::gemv_q6_256_batch_exact(mat, d_x, d_y_batch, B, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> h_batch(static_cast<size_t>(B) * rows);
        CHECK_CUDA(cudaMemcpy(h_batch.data(), d_y_batch, h_batch.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const size_t diffs = count_bit_diffs(h_batch.data(), h_single.data(), static_cast<size_t>(B) * rows);
        CHECK_COND(diffs == 0, "gemv_q6_256_batch_exact rows=%u cols=%u B=%u had %zu bit diffs vs B=1!",
                   rows, cols, B, diffs);
    }

    CHECK_CUDA(cudaFree(d_w_bf16));
    CHECK_CUDA(cudaFree(mat.blocks));
    CHECK_CUDA(cudaFree(mat.row_scales));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y_single));
    CHECK_CUDA(cudaFree(d_y_batch));
    std::printf("[rht_nvfp4] PASS gemv_q6_256_batch_exact [%u x %u] cos=%.6f (0-ULP B=1..32)\n",
                rows, cols, cos0);
}

void check_gdp_small_decay_accuracy_gpu() {
    // 64 sequential steps with small decay |g| ~ 1e-4 (< 1/32 -> triggers FP64 Taylor gdp_exp_accurate)
    // and zero beta so state evolves purely as S_t = exp(g)^t * S_0, isolating decay exponent accuracy!
    m5k::GdpParams p = m5k::GdpParams::nano();
    p.h_qk = 4u;
    p.h_v = 4u;
    constexpr uint32_t kSteps = 64u;
    const uint32_t qkv_c = p.qkv_channels();

    std::vector<float> h_state(p.state_floats(), 0.25f);
    std::vector<float> h_conv_state(p.conv_state_floats(), 0.0f);
    std::vector<float> h_conv_w(qkv_c * p.conv_k, 0.0f);
    std::vector<float> h_qkv(qkv_c, 0.0f);
    // Set non-zero q on tap 3 so conv output = q_in, k = 0, v = 0 -> pure decay evolution S_t = alpha * S_{t-1}.
    for (uint32_t i = 0u; i < p.q_dim(); ++i) {
        h_conv_w[i * p.conv_k + (p.conv_k - 1u)] = 1.0f;
        h_qkv[i] = 1.0f;
    }
    const std::vector<float> h_alog(p.h_v, -6.0f);     // exp(-6) ~= 0.00247875
    const std::vector<float> h_dt_bias(p.h_v, -3.0f);  // softplus(-3) ~= 0.048587 -> g ~= -1.204e-4
    const std::vector<float> h_a(p.h_v, 0.0f);
    const std::vector<float> h_b(p.n_h * p.h_qk, -40.0f);  // sigmoid(-40) ~= 0 -> zero update, pure decay

    float *d_state = nullptr, *d_cstate = nullptr, *d_cw = nullptr, *d_qkv = nullptr;
    float *d_a = nullptr, *d_b = nullptr, *d_alog = nullptr, *d_dt = nullptr, *d_out = nullptr;
    CHECK_CUDA(cudaMalloc(&d_state, h_state.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cstate, h_conv_state.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_cw, h_conv_w.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_alog, h_alog.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dt, h_dt_bias.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, p.z_dim() * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_state, h_state.data(), h_state.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cstate, h_conv_state.data(), h_conv_state.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cw, h_conv_w.data(), h_conv_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_alog, h_alog.data(), h_alog.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt_bias.data(), h_dt_bias.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    for (uint32_t s = 0u; s < kSteps; ++s) {
        CHECK_OK(m5k::gdp_decode_fused(d_state, d_cstate, d_cw, d_qkv, d_a, d_b, d_alog, d_dt,
                                       nullptr, nullptr, d_out, p, 1u, qkv_c, p.h_v, p.n_h * p.h_qk,
                                       0u, p.z_dim(), /*write_state=*/true, nullptr, err));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> got_state(p.state_floats());
    CHECK_CUDA(cudaMemcpy(got_state.data(), d_state, got_state.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const double g_f64 = -std::exp(-6.0) * std::log1p(std::exp(-3.0));
    const double expected_s = 0.25 * std::exp(g_f64 * static_cast<double>(kSteps));
    double max_err = 0.0;
    for (float v : got_state) {
        CHECK_COND(std::isfinite(v), "non-finite GDP state");
        max_err = std::max(max_err, std::fabs(static_cast<double>(v) - expected_s));
    }
    CHECK_COND(max_err < 1e-5, "GDP small-decay state drift too large: max_err=%g (expected=%.8f got=%.8f)",
               max_err, expected_s, got_state[0]);

    CHECK_CUDA(cudaFree(d_state));
    CHECK_CUDA(cudaFree(d_cstate));
    CHECK_CUDA(cudaFree(d_cw));
    CHECK_CUDA(cudaFree(d_qkv));
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
    CHECK_CUDA(cudaFree(d_alog));
    CHECK_CUDA(cudaFree(d_dt));
    CHECK_CUDA(cudaFree(d_out));
    std::printf("[rht_nvfp4] PASS gdp_exp_accurate small-decay 64 steps (max_err=%g)\n", max_err);
}

void check_dsa_split_host_kv_gpu() {
    constexpr uint32_t kSeq = 64u;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kD = m5k::kDsaHeadDim;
    constexpr uint32_t kPageShift = 10u;  // 1024 tokens/page
    constexpr uint32_t kPageToks = 1u << kPageShift;
    constexpr uint64_t kLayerStride = static_cast<uint64_t>(kPageToks) * sizeof(m5k::DsaFp8KvRow);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    std::mt19937 rng(505u);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> h_k(kSeq * kD), h_v(kSeq * kD);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    std::vector<float> h_q(24u * kHq * kD);
    for (float& x : h_q) x = dist(rng);

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    float *d_out_ref = nullptr, *d_out_split = nullptr;
    uint8_t* d_page_ref = nullptr;
    uint8_t** d_pages_ref = nullptr;
    uint8_t* h_page_split = nullptr;
    uint8_t* d_page_split_uva = nullptr;
    uint8_t** d_pages_split = nullptr;

    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out_split, h_q.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_page_ref, kLayerStride));
    CHECK_CUDA(cudaMalloc(&d_pages_ref, sizeof(uint8_t*)));
    CHECK_CUDA(cudaHostAlloc(&h_page_split, kLayerStride, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&d_page_split_uva, h_page_split, 0));
    CHECK_CUDA(cudaMalloc(&d_pages_split, sizeof(uint8_t*)));

    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pages_ref, &d_page_ref, sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pages_split, &d_page_split_uva, sizeof(uint8_t*), cudaMemcpyHostToDevice));

    m5k::DsaKvView kv_ref{};
    kv_ref.pages = d_pages_ref;
    kv_ref.page_shift = kPageShift;
    kv_ref.page_mask = kPageToks - 1u;
    kv_ref.layer_idx = 0u;
    kv_ref.layer_stride_bytes = kLayerStride;
    kv_ref.format = m5k::DsaKvFormat::Fp8_528;

    m5k::DsaKvView kv_split = kv_ref;
    kv_split.pages = d_pages_split;
    kv_split.format = m5k::DsaKvFormat::Fp8_528_Split;
    kv_split.has_host_pages = true;

    std::string err;
    CHECK_OK(m5k::dsa_kv_append(d_k, d_v, /*bf16=*/false, kv_ref, 0ull, kSeq, nullptr, err));
    CHECK_OK(m5k::dsa_kv_append(d_k, d_v, /*bf16=*/false, kv_split, 0ull, kSeq, nullptr, err));

    // 1. Decode B=1 (warp kernel on split host-mapped KV)
    CHECK_OK(m5k::dsa_mqa_decode(d_q, false, kv_ref, nullptr, d_out_ref, false,
                                 kSeq - 1ull, 1u, kHq, 2048u, scale, nullptr, 1u, nullptr, err));
    CHECK_OK(m5k::dsa_mqa_decode(d_q, false, kv_split, nullptr, d_out_split, false,
                                 kSeq - 1ull, 1u, kHq, 2048u, scale, nullptr, 1u, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> o_ref(kHq * kD), o_split(kHq * kD);
    CHECK_CUDA(cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(o_split.data(), d_out_split, o_split.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_COND(count_bit_diffs(o_ref.data(), o_split.data(), o_ref.size()) == 0,
               "dsa_mqa_decode Fp8_528_Split host-mapped mismatch vs VRAM Fp8_528");

    // 2. Prefill B=4 (host-mapped direct warp path) and B=24 (FP8-TC UseCpAsync=false zero-cp.async path!)
    for (uint32_t B : {4u, 24u}) {
        const size_t n = static_cast<size_t>(B) * kHq * kD;
        CHECK_OK(m5k::dsa_mqa_prefill(d_q, false, kv_ref, nullptr, d_out_ref, false,
                                      kSeq - B, B, kHq, 2048u, scale, nullptr, nullptr, err));
        CHECK_OK(m5k::dsa_mqa_prefill(d_q, false, kv_split, nullptr, d_out_split, false,
                                      kSeq - B, B, kHq, 2048u, scale, nullptr, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<float> pr(n), ps(n);
        CHECK_CUDA(cudaMemcpy(pr.data(), d_out_ref, n * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ps.data(), d_out_split, n * sizeof(float), cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            CHECK_COND(std::isfinite(ps[i]), "non-finite split host prefill output");
            max_diff = std::fmax(max_diff, std::fabs(pr[i] - ps[i]));
        }
        CHECK_COND(max_diff < 5e-4f, "dsa_mqa_prefill host-mapped Fp8_528_Split B=%u max_diff=%g", B, max_diff);
    }

    CHECK_CUDA(cudaFree(d_k));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_q));
    CHECK_CUDA(cudaFree(d_out_ref));
    CHECK_CUDA(cudaFree(d_out_split));
    CHECK_CUDA(cudaFree(d_page_ref));
    CHECK_CUDA(cudaFree(d_pages_ref));
    CHECK_CUDA(cudaFree(d_pages_split));
    CHECK_CUDA(cudaFreeHost(h_page_split));
    std::printf("[rht_nvfp4] PASS DSA Fp8_528_Split + host-mapped UVA (decode + prefill B=4 & B=24)\n");
}

}  // namespace

void test_mistral5_rht_nvfp4() {
    check_rht128_rotate_gpu();
    check_wide_res_fused_rht128_gpu(3072u, 1u);
    check_wide_res_fused_rht128_gpu(3072u, 4u);
    check_wide_res_fused_rht128_gpu(1536u, 2u);
    check_nvfp4_rht128_gemv_exact_gpu(256u, 3072u);
    check_nvfp4_rht128_gemv_exact_gpu(2048u, 1536u);
    check_q6_256_gemv_exact_gpu(256u, 768u);
    check_q6_256_gemv_exact_gpu(2048u, 1536u);
    check_gdp_small_decay_accuracy_gpu();
    check_dsa_split_host_kv_gpu();
    std::printf("PASS: test_mistral5_rht_nvfp4\n");
}
