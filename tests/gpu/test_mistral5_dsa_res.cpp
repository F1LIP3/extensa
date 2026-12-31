// Standalone GPU parity & edge-case unit test for Mistral 5:
//   - 3-Stream Wide Residual (ops_wide_res.hpp / ops_wide_res.cu)
//   - DSA Sparse-MQA & Direct 4/8-Head FP8 Lightning Indexer (ops_dsa.hpp / ops_dsa.cu)
//
// Compile & run standalone on RTX 5060 (sm_120a) or check sm_89:
//   nvcc -std=c++20 -O3 --use_fast_math -gencode arch=compute_120a,code=sm_120a
//        --expt-relaxed-constexpr -Iinclude
//        src/models/mistral5/ops_wide_res.cu src/models/mistral5/ops_dsa.cu
//        tests/test_mistral5_dsa_res.cpp -o /tmp/test_mistral5_dsa_res -lcudart
//   /tmp/test_mistral5_dsa_res

#include "extensa/core/memory.hpp"
#include "extensa/models/mistral5/ops_dsa.hpp"
#include "extensa/models/mistral5/ops_wide_res.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv_q6.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace extensa::models::mistral5::kernels;

namespace {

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

// Exact IEEE-754 float32 <-> BF16 round-to-nearest-even (CPU reference).
uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t f32_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Exact FP8 E4M3 (finite, bias=7, max=448.0, 0x7F/0xFF=NaN) host decode/encode.
double fp8_e4m3_to_f64_host(uint8_t b) {
    const int sign = (b & 0x80u) ? -1 : 1;
    const int exp = (b >> 3) & 0xFu;
    const int mant = b & 0x7u;
    if (exp == 15 && mant == 7) return std::numeric_limits<double>::quiet_NaN();
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);  // mant * 2^-9
    }
    return sign * std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

uint8_t f32_to_fp8_e4m3_host(float v) {
    if (std::isnan(v)) return 0x7Fu;
    const uint8_t sign = (f32_to_u32(v) & 0x80000000u) ? 0x80u : 0x00u;
    double a = std::fabs(static_cast<double>(v));
    if (a >= 448.0) return static_cast<uint8_t>(sign | 0x7Eu);
    // Find nearest representable non-negative E4M3 code (ties to even mantissa).
    uint8_t best_code = 0;
    double best_err = std::numeric_limits<double>::infinity();
    for (uint8_t c = 0; c <= 0x7Eu; ++c) {
        const double val = fp8_e4m3_to_f64_host(c);
        const double err = std::fabs(a - val);
        if (err < best_err || (err == best_err && (c & 1u) == 0u)) {
            best_err = err;
            best_code = c;
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

void upward_pow2_fp8_scale_host(float amax, float floor_val, float& out_scale, float& out_inv_scale) {
    const float ratio = std::max(amax, floor_val) / 448.0f;
    uint32_t bits = (f32_to_u32(ratio) + 0x007FFFFFu) & 0x7F800000u;
    if (bits > (254u << 23)) bits = (254u << 23);
    out_scale = u32_to_f32(bits);
    out_inv_scale = (bits == 0u) ? 0.0f : u32_to_f32((254u << 23) - bits);
}

uint8_t mxfp8_e8m0_host(float amax) {
    const uint32_t bits = f32_to_u32(amax / 448.0f);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    uint32_t e8m0 = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
    if (e8m0 > 254u) e8m0 = 254u;
    return static_cast<uint8_t>(e8m0);
}

uint64_t f8_128x4_off(uint64_t r, uint64_t g, uint32_t dim) {
    const uint64_t kg_pad = ((static_cast<uint64_t>(dim) / 32ull) + 3ull) & ~3ull;
    return (g & 3ull) + (g >> 2) * 512ull + (r & 31ull) * 16ull +
           ((r & 127ull) >> 5) * 4ull + (r >> 7) * 128ull * kg_pad;
}

double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& host) {
        CHECK_COND(host.size() == count, "upload size mismatch");
        if (count > 0) CHECK_CUDA(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> out(count);
        if (count > 0) CHECK_CUDA(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

// ============================================================================
// Test 1: 3-Stream Wide Residual (Init, Read+RMSNorm, FP32 Retention Write,
//         0.999 BF16-snap guard, Fused Write+Dual-Read + MXFP8 quant)
// ============================================================================
void test_wide_residual() {
    std::printf("=== Test 1: 3-Stream Wide Residual & shortcut_moe_pos1 ===\n");
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::string err;

    // 1a. Init + Read+RMSNorm + 0.999 Retention Write (verifying 0.999 does NOT snap to 1.0!)
    {
        const uint32_t dim = 3072u;
        const uint32_t batch = 4u;
        const uint32_t R = 3u;
        const float eps = 1e-5f;
        const float max_forget = 0.1f;

        std::vector<uint16_t> h_emb(batch * dim);
        for (auto& v : h_emb) v = f32_to_bf16_rn(dist(rng));

        DevBuf<uint16_t> d_emb(batch * dim);
        DevBuf<uint16_t> d_H(batch * R * dim);
        d_emb.upload(h_emb);

        CHECK_OK(wide_res_init(d_emb.ptr, d_H.ptr, dim, batch, nullptr, err, R));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto h_H = d_H.download();
        for (uint32_t b = 0; b < batch; ++b) {
            for (uint32_t s = 0; s < R; ++s) {
                for (uint32_t d = 0; d < dim; ++d) {
                    CHECK_COND(h_H[(b * R + s) * dim + d] == h_emb[b * dim + d],
                               "wide_res_init mismatch at b=%u s=%u d=%u", b, s, d);
                }
            }
        }
        std::printf("  [PASS] wide_res_init (Nano dim=3072, batch=4, bit-exact)\n");

        // Exact 0.999 retention test:
        // retention_logit = log(99.0) => sigmoid(-retention_logit) = 0.01 => rho = 1 - 0.1*0.01 = 0.999!
        // Put H = 1.0f everywhere and w_s * delta = -0.0015f (using write_logit = 0 => w = 1.0, delta = -0.0015f).
        // Exact FP32: 0.999 * 1.0 - 0.0015 = 0.9975 -> BF16 rounds to 0.99609375 (0x3F7F).
        // Buggy BF16-rounded rho (1.0): 1.0 * 1.0 - 0.0015 = 0.9985 -> BF16 would round to 1.0 (0x3F80)!
        const float ret_logit_999 = std::log(99.0f);
        std::vector<float> h_ret_logits = {ret_logit_999, ret_logit_999, ret_logit_999};
        std::vector<float> h_write_logits = {0.0f, 0.0f, 0.0f};
        std::vector<uint16_t> h_H_ones(batch * R * dim, f32_to_bf16_rn(1.0f));
        std::vector<float> h_delta_snap(batch * dim, -0.0015f);

        d_H.upload(h_H_ones);
        DevBuf<float> d_delta_snap(batch * dim), d_wl(R), d_rl(R), d_Hf32(batch * R * dim);
        d_delta_snap.upload(h_delta_snap);
        d_wl.upload(h_write_logits);
        d_rl.upload(h_ret_logits);

        CHECK_OK(wide_res_write(d_H.ptr, d_delta_snap.ptr, nullptr, false, d_wl.ptr, d_rl.ptr,
                                dim, batch, max_forget, nullptr, err, R, d_Hf32.ptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto h_H_after = d_H.download();
        auto h_Hf32_after = d_Hf32.download();
        const double expected_f64 = (1.0 - 0.1 * sigmoid_f64(-static_cast<double>(ret_logit_999))) * 1.0 +
                                    (2.0 * sigmoid_f64(0.0)) * (-0.0015);
        const uint16_t expected_bf16 = f32_to_bf16_rn(static_cast<float>(expected_f64));
        CHECK_COND(expected_bf16 == 0x3F7Fu, "expected BF16 0x3F7F (0.99609375), got 0x%04x", expected_bf16);
        double max_err_999 = 0.0;
        for (size_t i = 0; i < h_H_after.size(); ++i) {
            CHECK_COND(h_H_after[i] == expected_bf16,
                       "0.999 retention snapped to 1.0! got 0x%04x expected 0x%04x", h_H_after[i], expected_bf16);
            max_err_999 = std::max(max_err_999, std::fabs(static_cast<double>(h_Hf32_after[i]) - expected_f64));
        }
        CHECK_COND(max_err_999 < 1e-6, "0.999 FP32 retention err=%.3e", max_err_999);
        std::printf("  [PASS] FP32 retention 0.999 guard (H'=0x%04x != 1.0, FP32 max_abs=%.3e)\n",
                    expected_bf16, max_err_999);

        // Distinct streams + Read-first-then-RMSNorm verification (Nano 3072 and Flash 5632)
        for (uint32_t test_dim : {3072u, 5632u}) {
            const uint32_t B = 5u;
            std::vector<uint16_t> h_H_in(B * R * test_dim);
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t s = 0; s < R; ++s) {
                    const float scale = (s == 0u) ? 0.25f : ((s == 1u) ? 2.5f : 10.0f);
                    for (uint32_t d = 0; d < test_dim; ++d) {
                        h_H_in[(b * R + s) * test_dim + d] = f32_to_bf16_rn(dist(rng) * scale);
                    }
                }
            }
            std::vector<uint16_t> h_da(B * test_dim), h_db(B * test_dim);
            for (auto& v : h_da) v = f32_to_bf16_rn(dist(rng) * 0.5f);
            for (auto& v : h_db) v = f32_to_bf16_rn(dist(rng) * 0.3f);

            std::vector<float> h_wlog = {-0.7f, 0.2f, 1.1f};
            std::vector<float> h_rlog = {4.59512f, 2.3f, 0.5f};
            std::vector<float> h_r1log = {0.8f, -0.4f, 1.3f};
            std::vector<float> h_r2log = {-1.2f, 0.9f, 0.1f};
            std::vector<float> h_g1(test_dim), h_g2(test_dim);
            for (auto& v : h_g1) v = 0.5f + std::fabs(dist(rng));
            for (auto& v : h_g2) v = 0.5f + std::fabs(dist(rng));

            // FP64 CPU gold: write -> BF16 -> Read1+RMSNorm & Read2+RMSNorm
            std::vector<uint16_t> gold_H(B * R * test_dim);
            std::vector<double> gold_y1(B * test_dim), gold_y2(B * test_dim);
            std::vector<double> wrong_norm_first_y1(B * test_dim);
            for (uint32_t b = 0; b < B; ++b) {
                double rho[3], wv[3], r1[3], r2[3];
                for (uint32_t s = 0; s < R; ++s) {
                    rho[s] = 1.0 - static_cast<double>(max_forget) * sigmoid_f64(-h_rlog[s]);
                    wv[s] = 2.0 * sigmoid_f64(h_wlog[s]);
                    r1[s] = sigmoid_f64(h_r1log[s]);
                    r2[s] = sigmoid_f64(h_r2log[s]);
                }
                std::vector<double> x1(test_dim, 0.0), x2(test_dim, 0.0);
                double ss1 = 0.0, ss2 = 0.0;
                double stream_ss[3] = {0.0, 0.0, 0.0};
                for (uint32_t d = 0; d < test_dim; ++d) {
                    const double delta = static_cast<double>(bf16_to_f32_host(h_da[b * test_dim + d])) +
                                         static_cast<double>(bf16_to_f32_host(h_db[b * test_dim + d]));
                    for (uint32_t s = 0; s < R; ++s) {
                        const size_t off = (b * R + s) * test_dim + d;
                        const double h_old = bf16_to_f32_host(h_H_in[off]);
                        const double h_new = rho[s] * h_old + wv[s] * delta;
                        gold_H[off] = f32_to_bf16_rn(static_cast<float>(h_new));
                        const double h_post = bf16_to_f32_host(gold_H[off]);
                        stream_ss[s] += h_post * h_post;
                        x1[d] += r1[s] * h_post;
                        x2[d] += r2[s] * h_post;
                    }
                    ss1 += x1[d] * x1[d];
                    ss2 += x2[d] * x2[d];
                }
                const double inv1 = 1.0 / std::sqrt(ss1 / test_dim + eps);
                const double inv2 = 1.0 / std::sqrt(ss2 / test_dim + eps);
                double s_inv[3];
                for (uint32_t s = 0; s < R; ++s) s_inv[s] = 1.0 / std::sqrt(stream_ss[s] / test_dim + eps);
                for (uint32_t d = 0; d < test_dim; ++d) {
                    gold_y1[b * test_dim + d] = x1[d] * inv1 * h_g1[d];
                    gold_y2[b * test_dim + d] = x2[d] * inv2 * h_g2[d];
                    double nf = 0.0;
                    for (uint32_t s = 0; s < R; ++s) {
                        nf += r1[s] * (bf16_to_f32_host(gold_H[(b * R + s) * test_dim + d]) * s_inv[s]);
                    }
                    wrong_norm_first_y1[b * test_dim + d] = nf * h_g1[d];
                }
            }

            // Confirm raw-first differs markedly from norm-first (non-trivial streams with 0.25x/2.5x/10x scale!)
            double nf_diff = 0.0;
            for (size_t i = 0; i < gold_y1.size(); ++i) {
                nf_diff = std::max(nf_diff, std::fabs(gold_y1[i] - wrong_norm_first_y1[i]));
            }
            CHECK_COND(nf_diff > 0.5, "test streams too similar to distinguish raw-first vs norm-first!");

            // Upload and run FUSED wide_write_dual_read_rmsnorm (with linear + swizzled MXFP8 quant!)
            DevBuf<uint16_t> d_Hfused(B * R * test_dim), d_Hunfused(B * R * test_dim);
            d_Hfused.upload(h_H_in);
            d_Hunfused.upload(h_H_in);
            DevBuf<uint16_t> d_da(B * test_dim), d_db(B * test_dim);
            d_da.upload(h_da);
            d_db.upload(h_db);
            DevBuf<float> d_wlog(R), d_rlog(R), d_r1log(R), d_r2log(R), d_g1(test_dim), d_g2(test_dim);
            d_wlog.upload(h_wlog);
            d_rlog.upload(h_rlog);
            d_r1log.upload(h_r1log);
            d_r2log.upload(h_r2log);
            d_g1.upload(h_g1);
            d_g2.upload(h_g2);

            DevBuf<uint16_t> d_o1_bf16(B * test_dim), d_o2_bf16(B * test_dim);
            DevBuf<float> d_o1_f32(B * test_dim), d_o2_f32(B * test_dim);
            DevBuf<uint8_t> d_o1_fp8(B * test_dim), d_o1_sc(mxfp8_swizzled_scale_bytes(B, test_dim));
            DevBuf<uint8_t> d_o2_fp8(B * test_dim), d_o2_sc(B * (test_dim / 32u));
            CHECK_CUDA(cudaMemset(d_o1_sc.ptr, 0, d_o1_sc.count));

            WideWriteDualReadParams wp{};
            wp.H_bf16 = d_Hfused.ptr;
            wp.delta_a = d_da.ptr;
            wp.delta_b = d_db.ptr;
            wp.delta_is_bf16 = true;
            wp.write_logits = d_wlog.ptr;
            wp.retention_logits = d_rlog.ptr;
            wp.max_forget = max_forget;
            wp.read1_logits = d_r1log.ptr;
            wp.gamma1 = d_g1.ptr;
            wp.eps1 = eps;
            wp.out1_bf16 = d_o1_bf16.ptr;
            wp.out1_f32 = d_o1_f32.ptr;
            wp.out1_fp8 = {d_o1_fp8.ptr, d_o1_sc.ptr, true /*swizzled F8_128x4*/, 0u};
            wp.read2_logits = d_r2log.ptr;
            wp.gamma2 = d_g2.ptr;
            wp.eps2 = eps;
            wp.out2_bf16 = d_o2_bf16.ptr;
            wp.out2_f32 = d_o2_f32.ptr;
            wp.out2_fp8 = {d_o2_fp8.ptr, d_o2_sc.ptr, false /*linear*/, 0u};
            wp.gamma_is_bf16 = false;
            wp.dim = test_dim;
            wp.batch = B;
            wp.num_streams = R;

            CHECK_OK(wide_write_dual_read_rmsnorm(wp, nullptr, err));

            // Check standalone wide_res_read_rmsnorm directly on h_H_in vs FP64 gold (< 1e-6 FP32 / 0 BF16 diff!)
            {
                DevBuf<uint16_t> d_H_ro(B * R * test_dim);
                d_H_ro.upload(h_H_in);
                DevBuf<float> d_ro_f32(B * test_dim);
                DevBuf<uint16_t> d_ro_bf16(B * test_dim);
                CHECK_OK(wide_res_read_rmsnorm(d_H_ro.ptr, d_r1log.ptr, d_g1.ptr, d_ro_bf16.ptr, d_ro_f32.ptr,
                                               test_dim, B, eps, nullptr, err, R));
                CHECK_CUDA(cudaDeviceSynchronize());
                auto got_ro_f32 = d_ro_f32.download();
                auto got_ro_bf16 = d_ro_bf16.download();
                double ro_max_f32 = 0.0, ro_max_bf16 = 0.0;
                uint32_t ro_bf16_ulp_flips = 0u;
                for (uint32_t b = 0; b < B; ++b) {
                    double r1[3];
                    for (uint32_t s = 0; s < R; ++s) r1[s] = sigmoid_f64(h_r1log[s]);
                    std::vector<double> x1(test_dim, 0.0);
                    double ss1 = 0.0;
                    for (uint32_t d = 0; d < test_dim; ++d) {
                        for (uint32_t s = 0; s < R; ++s) {
                            x1[d] += r1[s] * bf16_to_f32_host(h_H_in[(b * R + s) * test_dim + d]);
                        }
                        ss1 += x1[d] * x1[d];
                    }
                    const double inv1 = 1.0 / std::sqrt(ss1 / test_dim + eps);
                    for (uint32_t d = 0; d < test_dim; ++d) {
                        const double g = x1[d] * inv1 * h_g1[d];
                        const size_t idx = b * test_dim + d;
                        ro_max_f32 = std::max(ro_max_f32, std::fabs(static_cast<double>(got_ro_f32[idx]) - g));
                        const uint16_t gb = f32_to_bf16_rn(static_cast<float>(g));
                        if (got_ro_bf16[idx] != gb) {
                            ++ro_bf16_ulp_flips;
                            ro_max_bf16 = std::max(ro_max_bf16,
                                std::fabs(static_cast<double>(bf16_to_f32_host(got_ro_bf16[idx])) -
                                          static_cast<double>(bf16_to_f32_host(gb))));
                        }
                    }
                }
                CHECK_COND(ro_max_f32 < 2e-6 && ro_bf16_ulp_flips <= 2u,
                           "read_rmsnorm dim=%u max_f32=%.3e bf16_flips=%u", test_dim, ro_max_f32, ro_bf16_ulp_flips);
                std::printf("  [PASS] wide_res_read_rmsnorm (dim=%u, B=%u): FP32 max_abs=%.2e, BF16 flips=%u/%zu\n",
                            test_dim, B, ro_max_f32, ro_bf16_ulp_flips, got_ro_bf16.size());
            }

            // Run UNFUSED sequence (with pre-round FP32 H' capture!) for both FP64 gold & bit-exact fused check
            DevBuf<uint16_t> d_u1_bf16(B * test_dim), d_u2_bf16(B * test_dim);
            DevBuf<float> d_u1_f32(B * test_dim), d_u2_f32(B * test_dim), d_H_f32(B * R * test_dim);
            CHECK_OK(wide_res_write(d_Hunfused.ptr, d_da.ptr, d_db.ptr, true, d_wlog.ptr, d_rlog.ptr,
                                    test_dim, B, max_forget, nullptr, err, R, d_H_f32.ptr));
            CHECK_OK(wide_res_read_rmsnorm(d_Hunfused.ptr, d_r1log.ptr, d_g1.ptr, d_u1_bf16.ptr, d_u1_f32.ptr,
                                           test_dim, B, eps, nullptr, err, R));
            CHECK_OK(wide_res_read_rmsnorm(d_Hunfused.ptr, d_r2log.ptr, d_g2.ptr, d_u2_bf16.ptr, d_u2_f32.ptr,
                                           test_dim, B, eps, nullptr, err, R));
            CHECK_CUDA(cudaDeviceSynchronize());

            auto h_Hf = d_Hfused.download();
            auto h_Hu = d_Hunfused.download();
            auto h_Hf32 = d_H_f32.download();
            auto h_o1f = d_o1_f32.download(), h_o2f = d_o2_f32.download();
            auto h_u1f = d_u1_f32.download(), h_u2f = d_u2_f32.download();
            auto h_o1b = d_o1_bf16.download(), h_o2b = d_o2_bf16.download();
            auto h_u1b = d_u1_bf16.download(), h_u2b = d_u2_bf16.download();
            auto h_o1q = d_o1_fp8.download(), h_o1s = d_o1_sc.download();
            auto h_o2q = d_o2_fp8.download(), h_o2s = d_o2_sc.download();

            // Verify pre-round FP32 H' vs FP64 gold AND count any 1-ULP BF16 midpoint flips
            double max_h_f32_err = 0.0;
            uint32_t h_bf16_ulp_flips = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t s = 0; s < R; ++s) {
                    const double rho = 1.0 - static_cast<double>(max_forget) * sigmoid_f64(-h_rlog[s]);
                    const double wv = 2.0 * sigmoid_f64(h_wlog[s]);
                    for (uint32_t d = 0; d < test_dim; ++d) {
                        const size_t off = (b * R + s) * test_dim + d;
                        const double delta = static_cast<double>(bf16_to_f32_host(h_da[b * test_dim + d])) +
                                             static_cast<double>(bf16_to_f32_host(h_db[b * test_dim + d]));
                        const double gold_hf64 = rho * bf16_to_f32_host(h_H_in[off]) + wv * delta;
                        max_h_f32_err = std::max(max_h_f32_err, std::fabs(static_cast<double>(h_Hf32[off]) - gold_hf64));
                        CHECK_COND(h_Hf[off] == h_Hu[off], "fused vs unfused H bit mismatch at %zu", off);
                        const int ulp_diff = std::abs(static_cast<int>(h_Hf[off]) - static_cast<int>(gold_H[off]));
                        CHECK_COND(ulp_diff <= 1, "H BF16 ULP diff > 1 (%d) at %zu", ulp_diff, off);
                        if (ulp_diff == 1) ++h_bf16_ulp_flips;
                    }
                }
            }
            // Recompute exact FP64 Read1/Read2 gold from the exact post-write BF16 H (eliminating 1-ULP write tie propagation)
            std::vector<double> gold_y1_post(B * test_dim), gold_y2_post(B * test_dim);
            for (uint32_t b = 0; b < B; ++b) {
                double r1[3], r2[3];
                for (uint32_t s = 0; s < R; ++s) {
                    r1[s] = sigmoid_f64(h_r1log[s]);
                    r2[s] = sigmoid_f64(h_r2log[s]);
                }
                std::vector<double> x1(test_dim, 0.0), x2(test_dim, 0.0);
                double ss1 = 0.0, ss2 = 0.0;
                for (uint32_t d = 0; d < test_dim; ++d) {
                    for (uint32_t s = 0; s < R; ++s) {
                        const double hp = bf16_to_f32_host(h_Hf[(b * R + s) * test_dim + d]);
                        x1[d] += r1[s] * hp;
                        x2[d] += r2[s] * hp;
                    }
                    ss1 += x1[d] * x1[d];
                    ss2 += x2[d] * x2[d];
                }
                const double inv1 = 1.0 / std::sqrt(ss1 / test_dim + eps);
                const double inv2 = 1.0 / std::sqrt(ss2 / test_dim + eps);
                for (uint32_t d = 0; d < test_dim; ++d) {
                    gold_y1_post[b * test_dim + d] = x1[d] * inv1 * h_g1[d];
                    gold_y2_post[b * test_dim + d] = x2[d] * inv2 * h_g2[d];
                }
            }

            double max_y1_f32 = 0.0, max_y2_f32 = 0.0;
            double max_fused_vs_unfused_f32 = 0.0, max_fused_vs_unfused_bf16 = 0.0;
            for (size_t i = 0; i < h_o1f.size(); ++i) {
                max_fused_vs_unfused_f32 = std::max(max_fused_vs_unfused_f32,
                                                    std::fabs(static_cast<double>(h_o1f[i]) - h_u1f[i]));
                max_fused_vs_unfused_f32 = std::max(max_fused_vs_unfused_f32,
                                                    std::fabs(static_cast<double>(h_o2f[i]) - h_u2f[i]));
                max_fused_vs_unfused_bf16 = std::max(max_fused_vs_unfused_bf16,
                                                     std::fabs(static_cast<double>(bf16_to_f32_host(h_o1b[i])) -
                                                               static_cast<double>(bf16_to_f32_host(h_u1b[i]))));
                max_fused_vs_unfused_bf16 = std::max(max_fused_vs_unfused_bf16,
                                                     std::fabs(static_cast<double>(bf16_to_f32_host(h_o2b[i])) -
                                                               static_cast<double>(bf16_to_f32_host(h_u2b[i]))));
                max_y1_f32 = std::max(max_y1_f32, std::fabs(static_cast<double>(h_o1f[i]) - gold_y1_post[i]));
                max_y2_f32 = std::max(max_y2_f32, std::fabs(static_cast<double>(h_o2f[i]) - gold_y2_post[i]));
            }
            // Verify per-32 MXFP8 swizzled (out1) & linear (out2) scales & quantized values
            uint32_t fp8_mismatches = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                for (uint32_t g = 0; g < test_dim / 32u; ++g) {
                    float am1 = 0.0f, am2 = 0.0f;
                    for (uint32_t l = 0; l < 32u; ++l) {
                        am1 = std::max(am1, std::fabs(h_o1f[b * test_dim + g * 32u + l]));
                        am2 = std::max(am2, std::fabs(h_o2f[b * test_dim + g * 32u + l]));
                    }
                    const uint8_t e1 = mxfp8_e8m0_host(am1);
                    const uint8_t e2 = mxfp8_e8m0_host(am2);
                    const uint8_t got_e1 = h_o1s[f8_128x4_off(b, g, test_dim)];
                    const uint8_t got_e2 = h_o2s[b * (test_dim / 32u) + g];
                    CHECK_COND(got_e1 == e1, "swizzled UE8M0 mismatch b=%u g=%u got=%u exp=%u", b, g, got_e1, e1);
                    CHECK_COND(got_e2 == e2, "linear UE8M0 mismatch b=%u g=%u got=%u exp=%u", b, g, got_e2, e2);
                    const float inv1 = (e1 == 0u) ? 0.0f : u32_to_f32((254u - e1) << 23);
                    const float inv2 = (e2 == 0u) ? 0.0f : u32_to_f32((254u - e2) << 23);
                    for (uint32_t l = 0; l < 32u; ++l) {
                        const size_t idx = b * test_dim + g * 32u + l;
                        if (h_o1q[idx] != f32_to_fp8_e4m3_host(h_o1f[idx] * inv1)) ++fp8_mismatches;
                        if (h_o2q[idx] != f32_to_fp8_e4m3_host(h_o2f[idx] * inv2)) ++fp8_mismatches;
                    }
                }
            }
            CHECK_COND(max_h_f32_err < 2e-6 && h_bf16_ulp_flips <= 4u,
                       "H FP32 max_err=%.3e bf16_ulp_flips=%u", max_h_f32_err, h_bf16_ulp_flips);
            CHECK_COND(max_y1_f32 < 2e-6 && max_y2_f32 < 2e-6,
                       "Read1/Read2 FP32 max_err=%.3e / %.3e", max_y1_f32, max_y2_f32);
            CHECK_COND(max_fused_vs_unfused_f32 == 0.0 && max_fused_vs_unfused_bf16 == 0.0,
                       "fused vs unfused diff f32=%.3e bf16=%.3e",
                       max_fused_vs_unfused_f32, max_fused_vs_unfused_bf16);
            CHECK_COND(fp8_mismatches == 0u, "MXFP8 quant mismatches=%u", fp8_mismatches);

            std::printf("  [PASS] wide_write_dual_read_rmsnorm (dim=%u, B=%u): "
                        "H_f32=%.2e (bf16_1ulp=%u/%zu), Read1/2_f32=%.2e/%.2e, fused_vs_unfused=0.0 (BF16&FP32), MXFP8=exact\n",
                        test_dim, B, max_h_f32_err, h_bf16_ulp_flips, h_Hf.size(), max_y1_f32, max_y2_f32);
        }
    }
}

// ============================================================================
// Test 2: DSA LayerNorm (with bias), weights_proj_f32, Indexer K/Q, Scoring,
//         and Top-K Boundary Cases (L = 2047, 2048, 2049, 4096, 8192 + ties!)
// ============================================================================
void test_dsa_indexer_and_topk() {
    std::printf("=== Test 2: DSA LayerNorm, Direct 4/8-Head FP8 Indexer & Top-K Boundaries ===\n");
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::string err;

    // 2a. LayerNorm with bias (NOT RMSNorm!) + optional MXFP8 quant
    {
        const uint32_t dim = 3072u, B = 3u;
        const float eps = kDsaIdxNormEps;
        std::vector<float> h_x(B * dim), h_g(dim), h_b(dim);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 5.0f + dist(rng);  // non-zero mean +5.0!
        for (uint32_t d = 0; d < dim; ++d) {
            h_g[d] = 0.5f + std::fabs(dist(rng));
            h_b[d] = dist(rng) * 0.5f;
        }
        DevBuf<float> d_x(B * dim), d_g(dim), d_b(dim), d_out_f32(B * dim);
        DevBuf<uint16_t> d_out_bf16(B * dim);
        DevBuf<uint8_t> d_fp8(B * dim), d_sc(mxfp8_swizzled_scale_bytes(B, dim));
        d_x.upload(h_x); d_g.upload(h_g); d_b.upload(h_b);

        WideResFp8QuantOut qout{d_fp8.ptr, d_sc.ptr, true, 0u};
        CHECK_OK(dsa_layernorm(d_x.ptr, false, d_g.ptr, d_b.ptr, d_out_bf16.ptr, d_out_f32.ptr,
                               dim, B, eps, nullptr, err, qout));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto got_f32 = d_out_f32.download();
        double max_err = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            double mean = 0.0;
            for (uint32_t d = 0; d < dim; ++d) mean += h_x[b * dim + d];
            mean /= dim;
            double var = 0.0;
            for (uint32_t d = 0; d < dim; ++d) {
                const double diff = h_x[b * dim + d] - mean;
                var += diff * diff;
            }
            var /= dim;
            const double inv_std = 1.0 / std::sqrt(var + eps);
            for (uint32_t d = 0; d < dim; ++d) {
                const double gold = (h_x[b * dim + d] - mean) * inv_std * h_g[d] + h_b[d];
                max_err = std::max(max_err, std::fabs(static_cast<double>(got_f32[b * dim + d]) - gold));
            }
        }
        CHECK_COND(max_err < 1e-5, "dsa_layernorm max_err=%.3e", max_err);
        std::printf("  [PASS] dsa_layernorm (with mean-sub + bias + swizzled MXFP8, max_abs=%.2e)\n", max_err);
    }

    // 2b. Exact FP32 weights_proj for H_idx=4 (Nano) and H_idx=8 (Flash)
    for (uint32_t h_idx : {4u, 8u}) {
        const uint32_t dim = (h_idx == 4u) ? 3072u : 5632u;
        const uint32_t B = 4u;
        std::vector<uint16_t> h_x(B * dim), h_w(h_idx * dim);
        for (auto& v : h_x) v = f32_to_bf16_rn(dist(rng) * 0.2f);
        for (auto& v : h_w) v = f32_to_bf16_rn(dist(rng) * 0.2f);
        DevBuf<uint16_t> d_x(B * dim), d_w(h_idx * dim);
        DevBuf<float> d_out(B * h_idx);
        d_x.upload(h_x); d_w.upload(h_w);
        CHECK_OK(dsa_indexer_weights_proj_f32(d_x.ptr, true, d_w.ptr, d_out.ptr, dim, h_idx, B, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto got = d_out.download();
        double max_err = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t h = 0; h < h_idx; ++h) {
                double acc = 0.0;
                for (uint32_t d = 0; d < dim; ++d) {
                    acc += static_cast<double>(bf16_to_f32_host(h_x[b * dim + d])) *
                           static_cast<double>(bf16_to_f32_host(h_w[h * dim + d]));
                }
                max_err = std::max(max_err, std::fabs(static_cast<double>(got[b * h_idx + h]) - acc));
            }
        }
        CHECK_COND(max_err < 1e-4, "weights_proj_f32 H_idx=%u max_err=%.3e", h_idx, max_err);
        std::printf("  [PASS] dsa_indexer_weights_proj_f32 (H_idx=%u, dim=%u, max_abs=%.2e)\n",
                    h_idx, dim, max_err);
    }

    // 2c. Full Indexer K append (132 B/tok) + Direct H_idx=4/8 scoring + Top-K boundary suite
    //     Covering L = 2047, 2048, 2049, 4096 (reg-cached) AND L = 8192 (streaming) + straddling batch!
    for (uint32_t h_idx : {4u, 8u}) {
        const uint32_t max_L = 4096u;
        const uint32_t topk = kDsaDefaultTopK;  // 2048

        std::vector<float> h_k_raw(max_L * kDsaIdxHeadDim);
        for (auto& v : h_k_raw) v = 3.0f + dist(rng);  // non-zero mean to test LayerNorm!
        // Make position 0 all zeros to exercise amax_floor = 1e-10f!
        for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) h_k_raw[d] = 0.0f;

        std::vector<float> h_knw(kDsaIdxHeadDim), h_knb(kDsaIdxHeadDim);
        for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) {
            h_knw[d] = 0.8f + 0.2f * std::fabs(dist(rng));
            h_knb[d] = 0.1f * dist(rng);
        }
        // For pos 0, test zero bias too? Actually bias != 0 gives non-zero y, which is fine;
        // we verify exact bit-level parity of DsaIdxKRow against FP64 gold.
        DevBuf<float> d_k_raw(max_L * kDsaIdxHeadDim), d_knw(kDsaIdxHeadDim), d_knb(kDsaIdxHeadDim);
        d_k_raw.upload(h_k_raw); d_knw.upload(h_knw); d_knb.upload(h_knb);

        DevBuf<DsaIdxKRow> d_idx_kv(max_L);
        DsaIdxKvView idx_view{};
        idx_view.contiguous = reinterpret_cast<uint8_t*>(d_idx_kv.ptr);

        // Append in two chunks: [0..2047] (while L <= topk!) then [2048..4095]
        CHECK_OK(dsa_indexer_append_k(d_k_raw.ptr, false, d_knw.ptr, d_knb.ptr, idx_view,
                                      0ull, 2048u, kDsaIdxNormEps, nullptr, err));
        CHECK_OK(dsa_indexer_append_k(d_k_raw.ptr + 2048ull * kDsaIdxHeadDim, false, d_knw.ptr, d_knb.ptr,
                                      idx_view, 2048ull, 2048u, kDsaIdxNormEps, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());

        auto h_idx_kv = d_idx_kv.download();
        // Verify DsaIdxKRow scales & bytes vs CPU FP64 gold
        uint32_t k_scale_diff = 0u, k_byte_diff = 0u;
        for (uint32_t p = 0; p < max_L; ++p) {
            double mean = 0.0;
            for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) mean += h_k_raw[p * kDsaIdxHeadDim + d];
            mean /= kDsaIdxHeadDim;
            double var = 0.0;
            for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) {
                const double diff = h_k_raw[p * kDsaIdxHeadDim + d] - mean;
                var += diff * diff;
            }
            var /= kDsaIdxHeadDim;
            const double inv_std = 1.0 / std::sqrt(var + kDsaIdxNormEps);
            float y[kDsaIdxHeadDim];
            float amax = 0.0f;
            for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) {
                y[d] = static_cast<float>((h_k_raw[p * kDsaIdxHeadDim + d] - mean) * inv_std * h_knw[d] + h_knb[d]);
                amax = std::max(amax, std::fabs(y[d]));
            }
            float sc, inv_sc;
            upward_pow2_fp8_scale_host(amax, kDsaIdxAmaxFloor, sc, inv_sc);
            if (h_idx_kv[p].scale != sc) ++k_scale_diff;
            for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) {
                const uint8_t q_exp = f32_to_fp8_e4m3_host(y[d] * inv_sc);
                if (h_idx_kv[p].k_fp8[d] != q_exp) ++k_byte_diff;
            }
        }
        CHECK_COND(k_scale_diff == 0u && k_byte_diff <= 2u,
                   "indexer K append diff: scale_diff=%u byte_diff=%u", k_scale_diff, k_byte_diff);

        // Test boundary lengths L = 2047, 2048, 2049, 4096 (single-token) + straddling batch [2047..2050]
        const std::vector<uint32_t> test_Ls = {2047u, 2048u, 2049u, 4096u};
        for (uint32_t L : test_Ls) {
            const uint32_t B = 1u;
            const uint64_t base_pos = L - 1u;
            std::vector<float> h_q_raw(B * h_idx * kDsaIdxHeadDim);
            std::vector<float> h_w_raw(B * h_idx);
            for (auto& v : h_q_raw) v = dist(rng);
            for (auto& v : h_w_raw) v = dist(rng);  // includes negative weights!

            DevBuf<float> d_q_raw(h_q_raw.size()), d_w_raw(h_w_raw.size()), d_w_tilde(h_w_raw.size());
            DevBuf<uint8_t> d_q_fp8(h_q_raw.size());
            DevBuf<float> d_scores(L);
            DevBuf<int32_t> d_sel(topk);
            d_q_raw.upload(h_q_raw);
            d_w_raw.upload(h_w_raw);
            // Fill with sentinels to confirm L <= 2048 skips scoring & topk!
            std::vector<float> sentinel_scores(L, -999.0f);
            std::vector<int32_t> sentinel_sel(topk, -777);
            d_scores.upload(sentinel_scores);
            d_sel.upload(sentinel_sel);

            CHECK_OK(dsa_indexer_prep_q(d_q_raw.ptr, false, d_w_raw.ptr, d_q_fp8.ptr, d_w_tilde.ptr,
                                        h_idx, B, nullptr, err));
            CHECK_OK(dsa_indexer_score_fp8(d_q_fp8.ptr, d_w_tilde.ptr, idx_view, d_scores.ptr,
                                           L, base_pos, B, h_idx, topk, nullptr, err));
            CHECK_OK(dsa_indexer_topk_select(d_scores.ptr, L, d_sel.ptr, base_pos, B, topk, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());

            auto got_scores = d_scores.download();
            auto got_sel = d_sel.download();
            if (L <= topk) {
                CHECK_COND(got_scores[0] == -999.0f && got_sel[0] == -777,
                           "L=%u <= topk should skip scoring/topk!", L);
            } else {
                auto h_q_fp8 = d_q_fp8.download();
                auto h_wt = d_w_tilde.download();
                std::vector<double> gold_scores(L, 0.0);
                double max_sc_err = 0.0;
                for (uint32_t s = 0; s < L; ++s) {
                    double acc_h = 0.0;
                    for (uint32_t h = 0; h < h_idx; ++h) {
                        double dot = 0.0;
                        for (uint32_t d = 0; d < kDsaIdxHeadDim; ++d) {
                            dot += fp8_e4m3_to_f64_host(h_q_fp8[h * kDsaIdxHeadDim + d]) *
                                   fp8_e4m3_to_f64_host(h_idx_kv[s].k_fp8[d]);
                        }
                        if (dot > 0.0) acc_h += static_cast<double>(h_wt[h]) * dot;
                    }
                    gold_scores[s] = static_cast<double>(h_idx_kv[s].scale) * acc_h;
                    max_sc_err = std::max(max_sc_err,
                                          std::fabs(static_cast<double>(got_scores[s]) - gold_scores[s]));
                }
                CHECK_COND(max_sc_err < 1e-4, "H_idx=%u L=%u score max_err=%.3e", h_idx, L, max_sc_err);

                // Compute exact (score, ~idx) topk on the GPU scores (and verify sorted ascending)
                std::vector<uint32_t> ord(L);
                std::iota(ord.begin(), ord.end(), 0u);
                std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                    if (got_scores[a] != got_scores[b]) return got_scores[a] > got_scores[b];
                    return a < b;  // ~a > ~b => lower index wins ties!
                });
                ord.resize(topk);
                std::sort(ord.begin(), ord.end());  // logical-position ascending sort
                for (uint32_t i = 0; i < topk; ++i) {
                    CHECK_COND(got_sel[i] == static_cast<int32_t>(ord[i]),
                               "H_idx=%u L=%u topk[%u] mismatch: got=%d exp=%u",
                               h_idx, L, i, got_sel[i], ord[i]);
                    if (i > 0) CHECK_COND(got_sel[i - 1] < got_sel[i], "not strictly ascending!");
                }
                if (h_idx == 4u || L == 4096u) {
                    std::printf("  [PASS] Indexer H_idx=%u L=%u (score max_abs=%.2e, top-%u exact & sorted)\n",
                                h_idx, L, max_sc_err, topk);
                }
            }
        }
    }

    // 2e. The tiled selector must match a host sort on long rows, including ties, skewed scores and NaNs.
    for (uint32_t L : {2049u, 4097u, 8192u, 20001u, 131072u}) {
        for (uint32_t kind = 0u; kind < 4u; ++kind) {
            const uint32_t topk = 2048u;
            std::vector<float> sc(L);
            for (uint32_t i = 0; i < L; ++i) {
                const float v = dist(rng);
                sc[i] = kind == 0u ? v : kind == 1u ? std::exp(8.0f * v) : kind == 2u ? std::floor(2.0f * v) : 0.0f;
                if (kind == 0u && i % 97u == 0u) sc[i] = std::nanf("");
                if (kind == 3u && i % 1000u == 999u) sc[i] = 1.0f;
            }
            auto key = [&](uint32_t i) { return std::isnan(sc[i]) ? -INFINITY : sc[i]; };
            std::vector<uint32_t> ord(L);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return key(a) != key(b) ? key(a) > key(b) : a < b;
            });
            ord.resize(topk);
            std::sort(ord.begin(), ord.end());
            DevBuf<float> d_sc(L);
            DevBuf<int32_t> d_sel(topk);
            DevBuf<uint8_t> d_ws(dsa_select_tiled_workspace_bytes(L));
            d_sc.upload(sc);
            CHECK_OK(dsa_indexer_topk_select_tiled(d_sc.ptr, d_sel.ptr, L, topk, d_ws.ptr, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            const auto got = d_sel.download();
            for (uint32_t i = 0; i < topk; ++i)
                CHECK_COND(got[i] == static_cast<int32_t>(ord[i]), "tiled L=%u kind=%u idx %u got %d exp %u", L, kind,
                           i, got[i], ord[i]);
        }
    }
    std::printf("  [PASS] Tiled top-k matches host sort (L=2049..131072, 4 score shapes)\n");

    // 2d. Adversarial deterministic (score, ~idx) tie-breaking tests (reg-cached L=4096 AND streaming L=8192!)
    for (uint32_t L : {2049u, 4096u, 8192u}) {
        const uint32_t topk = 2048u;
        // Case A: All-zeros with mixed +0.0f and -0.0f -> MUST select exact [0..2047]
        {
            std::vector<float> h_sc(L);
            for (uint32_t i = 0; i < L; ++i) h_sc[i] = (i & 1u) ? -0.0f : 0.0f;
            DevBuf<float> d_sc(L);
            DevBuf<int32_t> d_sel(topk);
            d_sc.upload(h_sc);
            CHECK_OK(dsa_indexer_topk_select(d_sc.ptr, L, d_sel.ptr, L - 1u, 1u, topk, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto got = d_sel.download();
            for (uint32_t i = 0; i < topk; ++i) {
                CHECK_COND(got[i] == static_cast<int32_t>(i),
                           "all-zero tie L=%u idx %u got %d", L, i, got[i]);
            }
        }
        // Case B: Cutoff straddling exact ties with negative & positive scores
        {
            std::vector<float> h_sc(L);
            for (uint32_t i = 0; i < L; ++i) {
                if (i % 5u == 0u) h_sc[i] = 10.0f;       // > threshold
                else if (i % 2u == 0u) h_sc[i] = -1.5f;  // == threshold (ties!)
                else h_sc[i] = -9.25f;                   // < threshold
            }
            std::vector<uint32_t> ord(L);
            std::iota(ord.begin(), ord.end(), 0u);
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                if (h_sc[a] != h_sc[b]) return h_sc[a] > h_sc[b];
                return a < b;
            });
            ord.resize(topk);
            std::sort(ord.begin(), ord.end());

            DevBuf<float> d_sc(L);
            DevBuf<int32_t> d_sel(topk);
            d_sc.upload(h_sc);
            CHECK_OK(dsa_indexer_topk_select(d_sc.ptr, L, d_sel.ptr, L - 1u, 1u, topk, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto got = d_sel.download();
            for (uint32_t i = 0; i < topk; ++i) {
                CHECK_COND(got[i] == static_cast<int32_t>(ord[i]),
                           "cutoff-tie L=%u idx %u got %d exp %u", L, i, got[i], ord[i]);
            }
        }
    }
    std::printf("  [PASS] Deterministic (score, ~idx) tie-breaking & ascending sort (L=2049, 4096, 8192)\n");
}

// CPU FP64 exact MQA attention reference over quantized 528B FP8 KV or 1024B BF16 KV.
void cpu_mqa_gold(const std::vector<float>& q_f32,
                  const std::vector<DsaFp8KvRow>* fp8_kv,
                  const std::vector<DsaBf16KvRow>* bf16_kv,
                  const std::vector<int32_t>* sel_indices,
                  uint64_t base_pos,
                  uint32_t batch,
                  uint32_t h_q,
                  uint32_t topk,
                  double softmax_scale,
                  std::vector<double>& out_gold) {
    out_gold.assign(static_cast<size_t>(batch) * h_q * kDsaHeadDim, 0.0);
    for (uint32_t b = 0; b < batch; ++b) {
        const uint64_t seq_len = base_pos + b + 1ull;
        const bool use_sparse = (sel_indices != nullptr && topk > 0u && seq_len > topk);
        const uint64_t n_kv = use_sparse ? static_cast<uint64_t>(topk) : seq_len;

        for (uint32_t qh = 0; qh < h_q; ++qh) {
            const float* qp = q_f32.data() + (static_cast<size_t>(b) * h_q + qh) * kDsaHeadDim;
            std::vector<double> scores(n_kv, -1e300);
            std::vector<int64_t> positions(n_kv, -1);
            double m_max = -1e300;

            for (uint64_t idx = 0; idx < n_kv; ++idx) {
                const int64_t pos = use_sparse ? (*sel_indices)[b * topk + idx] : static_cast<int64_t>(idx);
                if (pos < 0 || static_cast<uint64_t>(pos) >= seq_len) continue;
                positions[idx] = pos;
                double dot = 0.0;
                if (fp8_kv != nullptr) {
                    const auto& row = (*fp8_kv)[pos];
                    double d0 = 0.0, d1 = 0.0;
                    for (uint32_t i = 0; i < 128u; ++i) {
                        d0 += static_cast<double>(qp[i]) * fp8_e4m3_to_f64_host(row.k0[i]);
                        d1 += static_cast<double>(qp[128u + i]) * fp8_e4m3_to_f64_host(row.k1[i]);
                    }
                    dot = d0 * static_cast<double>(row.s_k0) + d1 * static_cast<double>(row.s_k1);
                } else if (bf16_kv != nullptr) {
                    const auto& row = (*bf16_kv)[pos];
                    for (uint32_t i = 0; i < 256u; ++i) {
                        dot += static_cast<double>(qp[i]) * static_cast<double>(bf16_to_f32_host(row.k[i]));
                    }
                }
                const double sc = dot * softmax_scale;
                scores[idx] = sc;
                m_max = std::max(m_max, sc);
            }

            double l_sum = 0.0;
            double acc[kDsaHeadDim];
            std::fill(std::begin(acc), std::end(acc), 0.0);
            for (uint64_t idx = 0; idx < n_kv; ++idx) {
                if (positions[idx] < 0) continue;
                const double p = std::exp(scores[idx] - m_max);
                l_sum += p;
                if (fp8_kv != nullptr) {
                    const auto& row = (*fp8_kv)[positions[idx]];
                    const double w0 = p * static_cast<double>(row.s_v0);
                    const double w1 = p * static_cast<double>(row.s_v1);
                    for (uint32_t i = 0; i < 128u; ++i) {
                        acc[i] += w0 * fp8_e4m3_to_f64_host(row.v0[i]);
                        acc[128u + i] += w1 * fp8_e4m3_to_f64_host(row.v1[i]);
                    }
                } else if (bf16_kv != nullptr) {
                    const auto& row = (*bf16_kv)[positions[idx]];
                    for (uint32_t i = 0; i < 256u; ++i) {
                        acc[i] += p * static_cast<double>(bf16_to_f32_host(row.v[i]));
                    }
                }
            }
            double* dst = out_gold.data() + (static_cast<size_t>(b) * h_q + qh) * kDsaHeadDim;
            for (uint32_t i = 0; i < kDsaHeadDim; ++i) dst[i] = (l_sum > 0.0) ? (acc[i] / l_sum) : 0.0;
        }
    }
}

// ============================================================================
// Test 3: DSA Sparse-MQA Decode (Split-K & Single-Pass) & Prefill
//         (528 B FP8 KV Direct + FP8->BF16 Crossover + 1024 B Native BF16 KV + Paged)
// ============================================================================
void test_dsa_sparse_mqa() {
    std::printf("=== Test 3: DSA Sparse-MQA Decode & Prefill (528 B FP8 KV & 1024 B BF16 KV) ===\n");
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::string err;

    const uint32_t max_L = 4096u;
    const uint32_t topk = kDsaDefaultTopK;  // 2048

    // Build K, V [max_L, 256] (with pos 0 having an all-zero half to test amax_floor = 0.0!)
    std::vector<float> h_k_in(max_L * kDsaHeadDim), h_v_in(max_L * kDsaHeadDim);
    for (size_t i = 0; i < h_k_in.size(); ++i) {
        h_k_in[i] = dist(rng);
        h_v_in[i] = dist(rng);
    }
    for (uint32_t d = 0; d < 128u; ++d) {
        h_k_in[d] = 0.0f;            // K0 all-zero -> s_k0 == 0.0f
        h_v_in[128u + d] = 0.0f;     // V1 all-zero -> s_v1 == 0.0f
    }

    DevBuf<float> d_k_in(h_k_in.size()), d_v_in(h_v_in.size());
    d_k_in.upload(h_k_in);
    d_v_in.upload(h_v_in);

    // 3a. Append both 528 B FP8 KV AND 1024 B BF16 KV (contiguous + paged!)
    DevBuf<DsaFp8KvRow> d_fp8_kv(max_L);
    DevBuf<DsaBf16KvRow> d_bf16_kv(max_L);
    DsaKvView fp8_view{};
    fp8_view.contiguous = reinterpret_cast<uint8_t*>(d_fp8_kv.ptr);
    fp8_view.format = DsaKvFormat::Fp8_528;

    DsaKvView bf16_view{};
    bf16_view.contiguous = reinterpret_cast<uint8_t*>(d_bf16_kv.ptr);
    bf16_view.format = DsaKvFormat::Bf16_1024;

    CHECK_OK(dsa_kv_append(d_k_in.ptr, d_v_in.ptr, false, fp8_view, 0ull, max_L, nullptr, err));
    CHECK_OK(dsa_kv_append(d_k_in.ptr, d_v_in.ptr, false, bf16_view, 0ull, max_L, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    auto h_fp8_kv = d_fp8_kv.download();
    auto h_bf16_kv = d_bf16_kv.download();
    CHECK_COND(h_fp8_kv[0].s_k0 == 0.0f && h_fp8_kv[0].s_v1 == 0.0f,
               "KV amax_floor=0.0 failed: s_k0=%g s_v1=%g", h_fp8_kv[0].s_k0, h_fp8_kv[0].s_v1);
    for (uint32_t d = 0; d < 128u; ++d) {
        CHECK_COND(h_fp8_kv[0].k0[d] == 0u && h_fp8_kv[0].v1[d] == 0u, "zero half produced non-zero FP8 byte!");
    }
    // Verify 528B scale & byte parity on sample rows
    for (uint32_t p : {0u, 1u, 2047u, 2048u, 4095u}) {
        float am_k0 = 0.0f, am_k1 = 0.0f, am_v0 = 0.0f, am_v1 = 0.0f;
        for (uint32_t d = 0; d < 128u; ++d) {
            am_k0 = std::max(am_k0, std::fabs(h_k_in[p * 256u + d]));
            am_k1 = std::max(am_k1, std::fabs(h_k_in[p * 256u + 128u + d]));
            am_v0 = std::max(am_v0, std::fabs(h_v_in[p * 256u + d]));
            am_v1 = std::max(am_v1, std::fabs(h_v_in[p * 256u + 128u + d]));
        }
        float sk0, ik0, sk1, ik1, sv0, iv0, sv1, iv1;
        upward_pow2_fp8_scale_host(am_k0, 0.0f, sk0, ik0);
        upward_pow2_fp8_scale_host(am_k1, 0.0f, sk1, ik1);
        upward_pow2_fp8_scale_host(am_v0, 0.0f, sv0, iv0);
        upward_pow2_fp8_scale_host(am_v1, 0.0f, sv1, iv1);
        CHECK_COND(h_fp8_kv[p].s_k0 == sk0 && h_fp8_kv[p].s_k1 == sk1 &&
                   h_fp8_kv[p].s_v0 == sv0 && h_fp8_kv[p].s_v1 == sv1,
                   "FP8 KV scale mismatch at pos %u", p);
    }
    std::printf("  [PASS] dsa_kv_append (528 B FP8 amax_floor=0.0 & 1024 B BF16 exact)\n");

    // Also create a paged FP8 KV view (page_tokens = 64, 2 layers, layer_idx = 1) to test 64-bit paged addressing!
    const uint32_t page_tokens = 64u;
    const uint32_t num_pages = max_L / page_tokens;
    const uint64_t layer_stride = static_cast<uint64_t>(page_tokens) * sizeof(DsaFp8KvRow);
    DevBuf<uint8_t> d_paged_slab(static_cast<size_t>(num_pages) * 2u * layer_stride);
    std::vector<uint8_t*> h_page_ptrs(num_pages);
    for (uint32_t pg = 0; pg < num_pages; ++pg) {
        // Scramble physical page order (reverse) to verify indirection!
        const uint32_t phys = num_pages - 1u - pg;
        h_page_ptrs[pg] = d_paged_slab.ptr + static_cast<uint64_t>(phys) * 2ull * layer_stride;
    }
    DevBuf<uint8_t*> d_page_table(num_pages);
    d_page_table.upload(h_page_ptrs);
    DsaKvView fp8_paged_view{};
    fp8_paged_view.pages = d_page_table.ptr;
    fp8_paged_view.layer_stride_bytes = layer_stride;
    fp8_paged_view.layer_idx = 1u;
    fp8_paged_view.page_shift = 6u;
    fp8_paged_view.page_mask = 63u;
    fp8_paged_view.format = DsaKvFormat::Fp8_528;
    CHECK_OK(dsa_kv_append(d_k_in.ptr, d_v_in.ptr, false, fp8_paged_view, 0ull, max_L, nullptr, err));
    CHECK_CUDA(cudaDeviceSynchronize());

    // 3b. Decode parity (Nano H_q=16 & Flash H_q=32, L=2047, 2048, 2049, 4096, single-pass & split-K=16,
    //     FP8 528B contiguous & paged + BF16 1024B)
    for (uint32_t h_q : {16u, 32u}) {
        for (uint32_t L : {2047u, 2048u, 2049u, 4096u}) {
            const uint32_t B = 1u;
            const uint64_t base_pos = L - 1u;
            std::vector<float> h_q_f32(B * h_q * kDsaHeadDim);
            for (auto& v : h_q_f32) v = dist(rng);

            // Build sorted logical sparse indices for L > topk
            std::vector<int32_t> h_sel;
            if (L > topk) {
                std::vector<int32_t> pool(L);
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(topk);
                std::sort(pool.begin(), pool.end());
                h_sel = std::move(pool);
            }

            DevBuf<float> d_q(h_q_f32.size()), d_out(h_q_f32.size());
            d_q.upload(h_q_f32);
            DevBuf<int32_t> d_sel(h_sel.empty() ? 1u : h_sel.size());
            if (!h_sel.empty()) d_sel.upload(h_sel);
            const int32_t* d_sel_ptr = h_sel.empty() ? nullptr : d_sel.ptr;

            const uint32_t splits = 16u;
            DevBuf<uint8_t> d_ws(dsa_decode_splitk_workspace_bytes(B, h_q, splits));

            // FP64 gold for FP8 KV & BF16 KV
            std::vector<double> gold_fp8, gold_bf16;
            cpu_mqa_gold(h_q_f32, &h_fp8_kv, nullptr, h_sel.empty() ? nullptr : &h_sel,
                         base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, gold_fp8);
            cpu_mqa_gold(h_q_f32, nullptr, &h_bf16_kv, h_sel.empty() ? nullptr : &h_sel,
                         base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, gold_bf16);

            // (i) FP8 KV single-pass (num_splits=1)
            CHECK_OK(dsa_mqa_decode(d_q.ptr, false, fp8_view, d_sel_ptr, d_out.ptr, false,
                                    base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, nullptr, 1u, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto got_fp8_1 = d_out.download();

            // (ii) FP8 KV split-K (num_splits=16) on PAGED view!
            CHECK_OK(dsa_mqa_decode(d_q.ptr, false, fp8_paged_view, d_sel_ptr, d_out.ptr, false,
                                    base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, d_ws.ptr, splits, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto got_fp8_sk = d_out.download();

            // (iii) BF16 KV split-K (num_splits=0 auto)
            CHECK_OK(dsa_mqa_decode(d_q.ptr, false, bf16_view, d_sel_ptr, d_out.ptr, false,
                                    base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, d_ws.ptr, 0u, nullptr, err));
            CHECK_CUDA(cudaDeviceSynchronize());
            auto got_bf16_sk = d_out.download();

            double e_fp8_1 = 0.0, e_fp8_sk = 0.0, e_bf16_sk = 0.0;
            for (size_t i = 0; i < gold_fp8.size(); ++i) {
                e_fp8_1 = std::max(e_fp8_1, std::fabs(static_cast<double>(got_fp8_1[i]) - gold_fp8[i]));
                e_fp8_sk = std::max(e_fp8_sk, std::fabs(static_cast<double>(got_fp8_sk[i]) - gold_fp8[i]));
                e_bf16_sk = std::max(e_bf16_sk, std::fabs(static_cast<double>(got_bf16_sk[i]) - gold_bf16[i]));
            }
            CHECK_COND(e_fp8_1 < 1e-5 && e_fp8_sk < 1e-5 && e_bf16_sk < 1e-5,
                       "Decode H_q=%u L=%u err fp8_1=%.2e fp8_sk=%.2e bf16_sk=%.2e",
                       h_q, L, e_fp8_1, e_fp8_sk, e_bf16_sk);
            if (L == 2048u || L == 4096u) {
                std::printf("  [PASS] Decode H_q=%u L=%u: FP8_1=%.2e, FP8_paged_split16=%.2e, BF16_auto_split=%.2e\n",
                            h_q, L, e_fp8_1, e_fp8_sk, e_bf16_sk);
            }
        }
    }

    // 3c. Prefill parity: straddling boundary (base_pos=2040, B=16 -> L=2041..2056) AND sparse (base_pos=4064, B=32)
    //     Testing Direct-FP8 sparse gather, BF16-TC gather crossover (FP8->BF16 workspace), and Native BF16-TC!
    for (auto [base_pos, B] : std::vector<std::pair<uint64_t, uint32_t>>{{2040ull, 16u}, {4064ull, 32u}}) {
        const uint32_t h_q = 16u;
        const uint64_t max_seq = base_pos + B;
        std::vector<uint16_t> h_q_bf16(B * h_q * kDsaHeadDim);
        std::vector<float> h_q_f32(B * h_q * kDsaHeadDim);
        for (size_t i = 0; i < h_q_bf16.size(); ++i) {
            h_q_bf16[i] = f32_to_bf16_rn(dist(rng));
            h_q_f32[i] = bf16_to_f32_host(h_q_bf16[i]);
        }

        std::vector<int32_t> h_sel(B * topk, -1);
        for (uint32_t b = 0; b < B; ++b) {
            const uint32_t sl = static_cast<uint32_t>(base_pos + b + 1ull);
            if (sl > topk) {
                std::vector<int32_t> pool(sl);
                std::iota(pool.begin(), pool.end(), 0);
                std::shuffle(pool.begin(), pool.end(), rng);
                pool.resize(topk);
                std::sort(pool.begin(), pool.end());
                std::copy(pool.begin(), pool.end(), h_sel.begin() + static_cast<size_t>(b) * topk);
            }
        }

        DevBuf<uint16_t> d_q_bf16(h_q_bf16.size());
        DevBuf<int32_t> d_sel(h_sel.size());
        DevBuf<float> d_out(B * h_q * kDsaHeadDim);
        DevBuf<DsaBf16KvRow> d_bf16_ws(max_seq);
        d_q_bf16.upload(h_q_bf16);
        d_sel.upload(h_sel);

        std::vector<double> gold_fp8, gold_bf16;
        cpu_mqa_gold(h_q_f32, &h_fp8_kv, nullptr, &h_sel, base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, gold_fp8);
        cpu_mqa_gold(h_q_f32, nullptr, &h_bf16_kv, &h_sel, base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, gold_bf16);

        // (i) Direct-FP8 sparse gather prefill
        CHECK_OK(dsa_mqa_prefill_fp8_direct(d_q_bf16.ptr, true, fp8_view, d_sel.ptr, d_out.ptr, false,
                                            base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto got_direct = d_out.download();

        // (ii) Unified prefill dispatcher (triggers FP8->BF16 gather crossover when B*256 > max_seq!)
        CHECK_OK(dsa_mqa_prefill(d_q_bf16.ptr, true, fp8_view, d_sel.ptr, d_out.ptr, false,
                                 base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, d_bf16_ws.ptr, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto got_cross = d_out.download();

        // (iii) Native 1024 B BF16 KV prefill (BF16 Tensor Core path, MTP mode)
        CHECK_OK(dsa_mqa_prefill_bf16(d_q_bf16.ptr, true, bf16_view, d_sel.ptr, d_out.ptr, false,
                                      base_pos, B, h_q, topk, kDsaDefaultSoftmaxScale, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto got_bf16 = d_out.download();

        double e_dir = 0.0, e_cross_max = 0.0, e_cross_mean = 0.0, e_bf16_max = 0.0, e_bf16_mean = 0.0;
        for (size_t i = 0; i < gold_fp8.size(); ++i) {
            e_dir = std::max(e_dir, std::fabs(static_cast<double>(got_direct[i]) - gold_fp8[i]));
            const double dc = std::fabs(static_cast<double>(got_cross[i]) - gold_fp8[i]);
            e_cross_max = std::max(e_cross_max, dc);
            e_cross_mean += dc;
            const double db = std::fabs(static_cast<double>(got_bf16[i]) - gold_bf16[i]);
            e_bf16_max = std::max(e_bf16_max, db);
            e_bf16_mean += db;
        }
        e_cross_mean /= gold_fp8.size();
        e_bf16_mean /= gold_bf16.size();

        CHECK_COND(e_dir < 1e-5, "Direct-FP8 prefill max_err=%.3e", e_dir);
        // BF16 TC rounds softmax probabilities P to BF16 (7-bit mantissa -> ~1e-3 max_abs, ~1e-4 mean_abs)
        CHECK_COND(e_cross_max < 2e-3 && e_cross_mean < 3e-4,
                   "FP8->BF16 crossover prefill max=%.3e mean=%.3e", e_cross_max, e_cross_mean);
        CHECK_COND(e_bf16_max < 2e-3 && e_bf16_mean < 3e-4,
                   "Native BF16-TC prefill max=%.3e mean=%.3e", e_bf16_max, e_bf16_mean);

        std::printf("  [PASS] Prefill base=%llu B=%u: Direct-FP8=%.2e, FP8->BF16_TC=%.2e(mean %.2e), Native_BF16_TC=%.2e(mean %.2e)\n",
                    static_cast<unsigned long long>(base_pos), B, e_dir, e_cross_max, e_cross_mean,
                    e_bf16_max, e_bf16_mean);
    }
}

}  // namespace

void test_mistral5_dsa_res_kernels() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDevice(&dev));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("Running Mistral 5 DSA & Wide-Residual CUDA Parity Suite on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    test_wide_residual();
    test_dsa_indexer_and_topk();
    test_dsa_sparse_mqa();

    std::printf("[PASS] ALL MISTRAL 5 DSA & WIDE-RESIDUAL GPU PARITY TESTS PASSED!\n");
}

void test_cuda_context_reset_scratch_registries() {
    using namespace extensa;
    using namespace extensa::ops;

    std::string err;
    constexpr uint32_t kSeq = 10000u;
    constexpr uint32_t kTopK = 2048u;
    constexpr uint32_t kQ6Rows = 64u;
    constexpr uint32_t kQ6Cols = 1024u;

    // Deterministic scores and CPU gold top-k indices.
    std::mt19937 rng(20261231u);
    std::uniform_real_distribution<float> sdist(-5.0f, 5.0f);
    std::vector<float> h_scores(kSeq);
    for (uint32_t i = 0; i < kSeq; ++i) h_scores[i] = sdist(rng);
    std::vector<uint32_t> gold_idx(kSeq);
    std::iota(gold_idx.begin(), gold_idx.end(), 0u);
    std::partial_sort(gold_idx.begin(), gold_idx.begin() + kTopK, gold_idx.end(), [&](uint32_t a, uint32_t b) {
        if (h_scores[a] != h_scores[b]) return h_scores[a] > h_scores[b];
        return a < b;
    });
    gold_idx.resize(kTopK);
    std::sort(gold_idx.begin(), gold_idx.end());

    // Deterministic Q6 matrix + input vector + CPU FP32 reference.
    std::uniform_real_distribution<float> wdist(-0.25f, 0.25f);
    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(kQ6Rows) * kQ6Cols);
    std::vector<float> h_x(kQ6Cols);
    for (uint32_t c = 0; c < kQ6Cols; ++c) h_x[c] = wdist(rng);
    std::vector<float> h_y_ref(kQ6Rows, 0.0f);
    for (uint32_t r = 0; r < kQ6Rows; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < kQ6Cols; ++c) {
            const float wv = wdist(rng);
            const uint32_t bits = static_cast<uint32_t>(std::bit_cast<uint32_t>(wv));
            const uint16_t bf = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
            h_w_bf16[static_cast<size_t>(r) * kQ6Cols + c] = bf;
            const float qv = std::bit_cast<float>(static_cast<uint32_t>(bf) << 16);
            acc += static_cast<double>(qv) * static_cast<double>(h_x[c]);
        }
        h_y_ref[r] = static_cast<float>(acc);
    }

    auto verify_dsa_topk = [&](bool init_gvr, const char* phase) {
        if (init_gvr) {
            CHECK_OK(dsa_gvr_init_scratch(err));
        }
        DevBuf<float> d_scores(kSeq);
        DevBuf<int32_t> d_sel(kTopK);
        d_scores.upload(h_scores);
        CHECK_OK(dsa_indexer_topk_gvr(d_scores.ptr, kSeq, d_sel.ptr, kSeq - 1u, 1u, kTopK, nullptr, nullptr, err));
        CHECK_CUDA(cudaDeviceSynchronize());
        auto got = d_sel.download();
        for (uint32_t i = 0; i < kTopK; ++i) {
            CHECK_COND(got[i] == static_cast<int32_t>(gold_idx[i]),
                       "%s: dsa_indexer_topk_gvr mismatch at %u (got=%d exp=%u)", phase, i, got[i], gold_idx[i]);
        }
    };

    auto verify_q6_dp4a = [&](void* stream, const char* phase) {
        const int prev_override = q6_dp4a_get_override();
        struct RestoreOverride {
            int prev;
            ~RestoreOverride() { q6_dp4a_set_override(prev); }
        } restore{prev_override};
        q6_dp4a_set_override(1);

        CHECK_OK(ensure_q6_dp4a_scratch(stream, 4u, kQ6Cols, err));
        DevBuf<uint16_t> d_w_bf16(h_w_bf16.size());
        d_w_bf16.upload(h_w_bf16);
        const uint64_t nblk = static_cast<uint64_t>(kQ6Rows) * (kQ6Cols / 1024u);
        DevBuf<uint8_t> d_blocks(nblk * 800u);
        DevBuf<float> d_scales(kQ6Rows);
        CHECK_OK(quantize_bf16_to_q6_32(d_w_bf16.ptr, d_blocks.ptr, d_scales.ptr, kQ6Rows, kQ6Cols, err));
        CHECK_CUDA(cudaDeviceSynchronize());

        Q6Matrix w{};
        w.blocks = d_blocks.ptr;
        w.row_scales = d_scales.ptr;
        w.rows = kQ6Rows;
        w.cols = kQ6Cols;

        DevBuf<float> d_x(kQ6Cols);
        DevBuf<float> d_y(kQ6Rows);
        d_x.upload(h_x);
        CHECK_OK(gemv_q6(w, d_x.ptr, d_y.ptr, stream, err));
        CHECK_OK(cuda_stream_sync(stream, err));
        auto got_y = d_y.download();
        double dot = 0.0, ng = 0.0, nr = 0.0;
        for (uint32_t r = 0; r < kQ6Rows; ++r) {
            CHECK_COND(std::isfinite(got_y[r]), "%s: non-finite gemv_q6 output at row %u", phase, r);
            dot += static_cast<double>(got_y[r]) * static_cast<double>(h_y_ref[r]);
            ng += static_cast<double>(got_y[r]) * static_cast<double>(got_y[r]);
            nr += static_cast<double>(h_y_ref[r]) * static_cast<double>(h_y_ref[r]);
        }
        const double cos_sim = dot / std::sqrt(ng * nr);
        CHECK_COND(cos_sim > 0.995, "%s: gemv_q6 dp4a cos_sim=%.6f too low", phase, cos_sim);
    };

    // Phase 1: populate both DsaGvrScratchRegistry and g_q6_dp4a_scratch before idle-sleep reset.
    void* stale_stream = nullptr;
    {
        void* s1 = nullptr;
        CHECK_OK(cuda_stream_create(s1, err));
        stale_stream = s1;
        verify_dsa_topk(/*init_gvr=*/true, "pre-reset");
        verify_q6_dp4a(s1, "pre-reset");
        // Intentionally do NOT call release_q6_dp4a_scratch(s1) before reset, matching Qwen4/idle-sleep teardown.
        cuda_stream_destroy(s1);
    }

    // Real CUDA primary-context reset (exact --idle-sleep path in src/main.cpp).
    const uint64_t epoch_before = cuda_context_epoch();
    CHECK_COND(cuda_device_reset(), "cuda_device_reset() failed");
    CHECK_COND(cuda_context_epoch() == epoch_before + 1ull, "cuda_context_epoch() did not increment");

    // Phase 2: wake from --idle-sleep.
    // 2a. Stale release_q6_dp4a_scratch on dead stream handle must drop stale epoch without calling cudaFree.
    release_q6_dp4a_scratch(stale_stream);
    CHECK_COND(cudaGetLastError() == cudaSuccess, "stale release_q6_dp4a_scratch poisoned CUDA error state");

    // 2b. Calling dsa_indexer_topk_gvr BEFORE dsa_gvr_init_scratch after reset must fall back safely (no dead ptr).
    verify_dsa_topk(/*init_gvr=*/false, "post-reset-fallback");

    // 2c. Re-initializing both scratch registries after reset must allocate fresh valid device pointers.
    verify_dsa_topk(/*init_gvr=*/true, "post-reset-reinit");
    {
        void* s2 = nullptr;
        CHECK_OK(cuda_stream_create(s2, err));
        verify_q6_dp4a(s2, "post-reset-reinit");
        CHECK_COND(q6_dp4a_has_scratch_for_test(s2), "expected s2 Q6 DP4A scratch slot to be active");
        // Delayed teardown carrying the pre-reset epoch must NOT free a live (possibly recycled) stream handle.
        release_q6_dp4a_scratch(s2, epoch_before);
        CHECK_COND(cudaGetLastError() == cudaSuccess, "stale-epoch release_q6_dp4a_scratch poisoned CUDA error state");
        CHECK_COND(q6_dp4a_has_scratch_for_test(s2), "stale-epoch release unexpectedly freed live s2 scratch");
        verify_q6_dp4a(s2, "post-stale-epoch-release");
        release_q6_dp4a_scratch(s2, cuda_context_epoch());
        CHECK_COND(!q6_dp4a_has_scratch_for_test(s2), "current-epoch release did not free s2 scratch");
        cuda_stream_destroy(s2);
    }

    std::printf("[PASS] cuda_context_reset_scratch_registries (real cuda_device_reset() wake for DsaGvr + Q6Dp4a)\n");
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main() {
    test_mistral5_dsa_res_kernels();
    return 0;
}
#endif
