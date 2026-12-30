// Standalone GPU unit & parity test for Mistral 5 MXFP4 Latent-Shortcut MoE,
// FP32 Score/Logit Router, Clamped ReLU^2, and Post-Expert RMSNorm Epilogue.
// Compiles directly with nvcc/g++ and runs on RTX 5060 (sm_120a) or older GPUs (sm_61..sm_89).

#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "extensa/ops/gemv_moe_mxfp4_decode_tc.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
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
#include <vector>

namespace {

using namespace extensa::ops;
using namespace extensa::models::mistral5::ops;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(_e));                                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

#define REQUIRE(cond, msg)                                                                         \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// Exact FP64 E2M1 decode table (nibble 0..15).
constexpr double kE2M1Lut[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline double ue8m0_to_f64(uint8_t e) {
    if (e == 0u) return 0.0;
    return std::ldexp(1.0, static_cast<int>(e) - 127);
}

inline double bf16_to_f64(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return static_cast<double>(f);
}

inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(float));
    // Round to nearest even
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline double clamped_relu2_f64(double x, double c = 16.0) {
    const double y = std::max(0.0, c * std::tanh(x / c));
    return y * y;
}

inline double sigmoid_f64(double z) {
    if (z >= 0.0) {
        const double ez = std::exp(-z);
        return 1.0 / (1.0 + ez);
    }
    const double ez = std::exp(z);
    return ez / (1.0 + ez);
}

// Host exact FP8 E4M3 decode (for FP64-W4A8 verification).
inline double fp8_e4m3_to_f64(uint8_t b) {
    const int sign = (b & 0x80u) ? -1 : 1;
    const int exp = (b >> 3) & 0xFu;
    const int mant = b & 0x7u;
    if (exp == 0) {
        return sign * std::ldexp(static_cast<double>(mant), -9);
    }
    if (exp == 15 && mant == 7) return std::numeric_limits<double>::quiet_NaN();
    return sign * std::ldexp(1.0 + static_cast<double>(mant) / 8.0, exp - 7);
}

// Host block-32 MXFP8 quantize mirroring GPU quantize_act_f32_to_mxfp8_kernel.
inline void quantize_f32_to_mxfp8_host(const float* src, uint32_t n_rows, uint32_t cols,
                                       std::vector<uint8_t>& out_fp8, std::vector<uint8_t>& out_ue8m0) {
    const uint32_t ng = cols >> 5;
    out_fp8.assign(static_cast<size_t>(n_rows) * cols, 0u);
    out_ue8m0.assign(static_cast<size_t>(n_rows) * ng, 127u);
    for (uint32_t r = 0; r < n_rows; ++r) {
        for (uint32_t g = 0; g < ng; ++g) {
            float amax = 0.0f;
            for (uint32_t i = 0; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(src[static_cast<size_t>(r) * cols + g * 32u + i]));
            }
            if (amax == 0.0f) continue;
            const float raw_s = amax * (1.0f / 448.0f);
            uint32_t bits = 0;
            std::memcpy(&bits, &raw_s, sizeof(bits));
            const uint32_t exp = (bits >> 23) & 0xFFu;
            const uint32_t mant = bits & 0x7FFFFFu;
            uint32_t e = exp + (((mant != 0u) && ((exp != 0u) || (mant > 0x400000u))) ? 1u : 0u);
            if (e == 0u) e = 1u;
            if (e > 254u) e = 254u;
            out_ue8m0[static_cast<size_t>(r) * ng + g] = static_cast<uint8_t>(e);
            const double inv_s = std::ldexp(1.0, 127 - static_cast<int>(e));
            for (uint32_t i = 0; i < 32u; ++i) {
                const float v = static_cast<float>(static_cast<double>(src[static_cast<size_t>(r) * cols + g * 32u + i]) * inv_s);
                const float vc = std::max(-448.0f, std::min(448.0f, v));
                const __nv_fp8_e4m3 q(vc);
                out_fp8[static_cast<size_t>(r) * cols + g * 32u + i] = q.__x;
            }
        }
    }
}

struct ErrorStats {
    double max_abs{0.0};
    double rel_l2{0.0};
    double cosine{1.0};
};

ErrorStats compare_f32_vs_f64(const float* got, const double* ref, size_t n) {
    double max_abs = 0.0;
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        REQUIRE(std::isfinite(g), "Non-finite GPU output encountered");
        const double d = std::fabs(g - r);
        if (d > max_abs) max_abs = d;
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot += g * r;
    }
    ErrorStats st{};
    st.max_abs = max_abs;
    st.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    st.cosine = (ref2 > 0.0 && got2 > 0.0) ? (dot / (std::sqrt(ref2) * std::sqrt(got2))) : 1.0;
    return st;
}

// Fill one MXFP4 expert slot with deterministic pseudo-random E2M1 nibbles and realistic UE8M0 scales.
void fill_random_mxfp4_slot(std::vector<uint8_t>& buf, uint64_t offset,
                            const MxFp4ExpertLayout& layout, std::mt19937& rng) {
    std::uniform_int_distribution<int> nib_dist(0, 15);
    // Use realistic scale exponents centered around 2^-5 .. 2^-1 (e in [122, 126]) so sums stay well-scaled.
    std::uniform_int_distribution<int> exp_dist(121, 125);
    uint8_t* slot = buf.data() + offset;

    const uint64_t w1_d = static_cast<uint64_t>(layout.expert_hidden_dim) * (layout.latent_dim >> 1);
    const uint64_t w1_s = static_cast<uint64_t>(layout.expert_hidden_dim) * (layout.latent_dim >> 5);
    const uint64_t w2_d = static_cast<uint64_t>(layout.latent_dim) * (layout.expert_hidden_dim >> 1);
    const uint64_t w2_s = static_cast<uint64_t>(layout.latent_dim) * (layout.expert_hidden_dim >> 5);

    for (uint64_t i = 0; i < w1_d; ++i) {
        slot[layout.w1_data_off + i] = static_cast<uint8_t>((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
    }
    for (uint64_t i = 0; i < w1_s; ++i) {
        slot[layout.w1_scale_off + i] = static_cast<uint8_t>(exp_dist(rng));
    }
    for (uint64_t i = 0; i < w2_d; ++i) {
        slot[layout.w2_data_off + i] = static_cast<uint8_t>((nib_dist(rng) & 0xF) | ((nib_dist(rng) & 0xF) << 4));
    }
    for (uint64_t i = 0; i < w2_s; ++i) {
        slot[layout.w2_scale_off + i] = static_cast<uint8_t>(exp_dist(rng));
    }
}

// Exact FP64 CPU reference for one MXFP4 matrix-vector product: y[out_dim] = W_mxfp4[out_dim, in_dim] @ x[in_dim].
void mxfp4_matvec_f64(const uint8_t* w_data, const uint8_t* w_scale,
                      const double* x, double* y,
                      uint32_t out_dim, uint32_t in_dim) {
    const uint32_t row_bytes = in_dim >> 1;
    const uint32_t num_groups = in_dim >> 5;
    for (uint32_t r = 0; r < out_dim; ++r) {
        const uint8_t* wr = w_data + static_cast<size_t>(r) * row_bytes;
        const uint8_t* sr = w_scale + static_cast<size_t>(r) * num_groups;
        double sum = 0.0;
        for (uint32_t g = 0; g < num_groups; ++g) {
            const double sc = ue8m0_to_f64(sr[g]);
            double gsum = 0.0;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t byte = wr[g * 16u + j];
                const double w0 = kE2M1Lut[byte & 0xFu];
                const double w1 = kE2M1Lut[(byte >> 4) & 0xFu];
                gsum += w0 * x[g * 32u + j * 2u] + w1 * x[g * 32u + j * 2u + 1u];
            }
            sum += gsum * sc;
        }
        y[r] = sum;
    }
}

// =============================================================================
// Test 1: Clamped ReLU^2 edge values & random sweep
// =============================================================================
void test_clamped_relu2() {
    std::printf("\n[Test 1] Clamped ReLU^2 edge values & sweep...\n");
    std::vector<float> h_in = {
        -1000.0f, -100.0f, -16.0f, -1.0f, -1e-6f, -0.0f,
        0.0f, 1e-6f, 0.5f, 1.0f, 4.0f, 16.0f, 32.0f, 100.0f, 1000.0f, 1e6f,
    };
    std::mt19937 rng(101);
    std::uniform_real_distribution<float> dist(-40.0f, 40.0f);
    while (h_in.size() < 4096u) h_in.push_back(dist(rng));

    const size_t n = h_in.size();
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    REQUIRE(clamped_relu2_f32(d_in, d_out, n, 16.0f, nullptr, err), err.c_str());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(n);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<double> ref(n);
    for (size_t i = 0; i < n; ++i) {
        ref[i] = clamped_relu2_f64(static_cast<double>(h_in[i]), 16.0);
        REQUIRE(h_out[i] >= 0.0f && h_out[i] <= 256.0f, "Clamped ReLU^2 out of [0, 256] range!");
    }

    const ErrorStats st = compare_f32_vs_f64(h_out.data(), ref.data(), n);
    std::printf("  Edge values: f(-100)=%.6f, f(0)=%.6f, f(1)=%.6f (gold %.6f), f(16)=%.6f (gold %.6f), f(1000)=%.6f\n",
                h_out[1], h_out[6], h_out[9], ref[9], h_out[11], ref[11], h_out[14]);
    std::printf("  FP32 4096-elem sweep: max_abs=%.3e, rel_l2=%.3e\n", st.max_abs, st.rel_l2);

    // Verify specific required edge values: -100, 0, 1, 16, 1000
    // (Under --use_fast_math, hardware MUFU.TANH has ~1e-5 relative accuracy -> ~3e-3 abs at 148.5.)
    REQUIRE(h_out[1] == 0.0f, "clamped_relu2(-100) must be exact 0.0");
    REQUIRE(h_out[6] == 0.0f, "clamped_relu2(0) must be exact 0.0");
    REQUIRE(std::fabs(h_out[9] - ref[9]) < 2e-5, "clamped_relu2(1) mismatch");
    REQUIRE(std::fabs(h_out[11] - ref[11]) < 5e-3, "clamped_relu2(16) mismatch");
    REQUIRE(h_out[14] == 256.0f, "clamped_relu2(1000) must saturate at exact 256.0");
    REQUIRE(st.rel_l2 < 2e-5 && st.max_abs < 5e-3, "clamped_relu2_f32 sweep error too large");

    // Also test BF16 variant
    std::vector<uint16_t> h_bf_in(n), h_bf_out(n);
    for (size_t i = 0; i < n; ++i) h_bf_in[i] = f32_to_bf16_host(h_in[i]);
    uint16_t *d_bf_in = nullptr, *d_bf_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bf_in, n * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_bf_out, n * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpy(d_bf_in, h_bf_in.data(), n * sizeof(uint16_t), cudaMemcpyHostToDevice));
    REQUIRE(clamped_relu2_bf16(d_bf_in, d_bf_out, n, 16.0f, nullptr, err), err.c_str());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_bf_out.data(), d_bf_out, n * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n; ++i) {
        const double got = bf16_to_f64(h_bf_out[i]);
        const double gold = clamped_relu2_f64(bf16_to_f64(h_bf_in[i]), 16.0);
        REQUIRE(got >= 0.0 && got <= 256.0, "BF16 clamped_relu2 out of [0, 256]");
        REQUIRE(std::fabs(got - gold) <= std::max(1e-3, 0.01 * gold), "BF16 clamped_relu2 mismatch");
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_bf_in));
    CUDA_CHECK(cudaFree(d_bf_out));
    std::printf("  PASS\n");
}

// =============================================================================
// Test 2: Router top-10 in BOTH Score (Nano) and Logit (Flash) modes, ties & extremes
// =============================================================================
void router_ref_f64(const float* logits, const float* bias, uint32_t E, uint32_t K,
                    RouterBiasSpace mode, double routed_scale,
                    std::vector<int32_t>& ids_out, std::vector<double>& w_out) {
    struct Entry {
        double key;
        double s;
        int32_t id;
    };
    std::vector<Entry> entries(E);
    for (uint32_t e = 0; e < E; ++e) {
        const double z = static_cast<double>(logits[e]);
        const double s = sigmoid_f64(z);
        const double b = bias ? static_cast<double>(bias[e]) : 0.0;
        const double key = (mode == RouterBiasSpace::Score) ? (s + b) : (z + b);
        entries[e] = Entry{key, s, static_cast<int32_t>(e)};
    }
    std::stable_sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.key != b.key) return a.key > b.key;
        return a.id < b.id;  // lowest index wins ties
    });
    ids_out.resize(K);
    w_out.resize(K);
    double sum_s = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
        ids_out[k] = entries[k].id;
        sum_s += entries[k].s;
    }
    for (uint32_t k = 0; k < K; ++k) {
        w_out[k] = routed_scale * entries[k].s / (sum_s + 1e-20);
    }
}

void test_router() {
    std::printf("\n[Test 2] Mistral 5 FP32 Router (Score & Logit, ties, extremes, BF16 W_gate GEMV)...\n");
    constexpr uint32_t E = 512u;
    constexpr uint32_t K = 10u;
    constexpr uint32_t B = 6u;
    constexpr float kRoutedScale = 3.16f;

    std::mt19937 rng(202);
    std::normal_distribution<float> norm(0.0f, 2.0f);
    std::normal_distribution<float> bdist(0.0f, 0.25f);

    std::vector<float> h_logits(B * E, 0.0f);
    std::vector<float> h_bias(E, 0.0f);
    for (uint32_t e = 0; e < E; ++e) h_bias[e] = bdist(rng);

    // Token 0: Normal random logits
    for (uint32_t e = 0; e < E; ++e) h_logits[0 * E + e] = norm(rng);

    // Token 1: Exact ties (20 experts tied with identical key, plus -0.0f vs +0.0f ties!)
    for (uint32_t e = 0; e < E; ++e) h_logits[1 * E + e] = -5.0f;
    // Construct 15 experts with zero bias (wait: bias is shared across batch, so test ties with bias=nullptr below,
    // and here cancel bias so selection key is identical!).
    for (uint32_t idx : {300u, 200u, 100u, 50u, 10u, 7u, 3u, 511u, 42u, 17u, 88u, 99u, 1u, 0u, 255u}) {
        h_logits[1 * E + idx] = 0.0f;
    }

    // Token 2: Extreme positive & negative logits (+1000, -1000, +100, -50, 0)
    // (Note: z=-50 stays above FP32 expf underflow -87.3 so FP32 & FP64 Score-mode orderings match exactly,
    //  while all remaining experts are -1000 testing underflow/FTZ safety & tie-breaking.)
    for (uint32_t e = 0; e < E; ++e) h_logits[2 * E + e] = -1000.0f;
    h_logits[2 * E + 5] = 1000.0f;
    h_logits[2 * E + 123] = 100.0f;
    h_logits[2 * E + 200] = 50.0f;
    h_logits[2 * E + 310] = -50.0f;
    h_logits[2 * E + 400] = 0.0f;

    // Token 3: ALL extreme negative (-1000 -> all sigmoids = 0, tests +1e-20f denominator safety)
    for (uint32_t e = 0; e < E; ++e) h_logits[3 * E + e] = -1000.0f;

    // Token 4: Decoupled bias-vs-weight check (huge bias selects low-logit expert, weight must use unbiased s!)
    for (uint32_t e = 0; e < E; ++e) h_logits[4 * E + e] = -2.0f + 0.001f * static_cast<float>(e);
    h_logits[4 * E + 77] = -8.0f;  // very small sigmoid, will be boosted by bias in a dedicated pass

    // Token 5: Random normal
    for (uint32_t e = 0; e < E; ++e) h_logits[5 * E + e] = norm(rng);

    float *d_logits = nullptr, *d_bias = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, B * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bias, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ids, B * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_w, B * K * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), B * E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    std::string err;
    for (RouterBiasSpace mode : {RouterBiasSpace::Score, RouterBiasSpace::Logit}) {
        // Test with bias AND with nullptr bias (for exact zero-bias tie-breaking on token 1!)
        for (int use_bias = 0; use_bias < 2; ++use_bias) {
            if (use_bias == 1) {
                // Boost expert 77 with large bias so it is guaranteed selected despite low sigmoid
                h_bias[77] = 50.0f;
                CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));
            }
            REQUIRE(router_topk_m5(d_logits, use_bias ? d_bias : nullptr, d_ids, d_w,
                                   B, E, K, mode, kRoutedScale, nullptr, err),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<int32_t> got_ids(B * K);
            std::vector<float> got_w(B * K);
            CUDA_CHECK(cudaMemcpy(got_ids.data(), d_ids, B * K * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_w.data(), d_w, B * K * sizeof(float), cudaMemcpyDeviceToHost));

            double max_w_err = 0.0;
            for (uint32_t b = 0; b < B; ++b) {
                std::vector<int32_t> ref_ids;
                std::vector<double> ref_w;
                router_ref_f64(h_logits.data() + b * E, use_bias ? h_bias.data() : nullptr,
                               E, K, mode, kRoutedScale, ref_ids, ref_w);
                for (uint32_t k = 0; k < K; ++k) {
                    if (got_ids[b * K + k] != ref_ids[k]) {
                        std::fprintf(stderr, "Router ID mismatch mode=%d bias=%d tok=%u k=%u: got %d vs ref %d\n",
                                     static_cast<int>(mode), use_bias, b, k, got_ids[b * K + k], ref_ids[k]);
                        std::exit(1);
                    }
                    REQUIRE(std::isfinite(got_w[b * K + k]), "Non-finite router weight");
                    max_w_err = std::max(max_w_err, std::fabs(static_cast<double>(got_w[b * K + k]) - ref_w[k]));
                }
            }
            // Check exact lowest-index tie-breaking on token 1 when bias == nullptr
            if (use_bias == 0) {
                const int32_t expected_ties[10] = {0, 1, 3, 7, 10, 17, 42, 50, 88, 99};
                for (uint32_t k = 0; k < K; ++k) {
                    REQUIRE(got_ids[1 * K + k] == expected_ties[k], "Lowest-index tie-breaking failed!");
                }
            }
            // Check unbiased weight on boosted expert 77 (token 4, bias enabled)
            if (use_bias == 1) {
                REQUIRE(got_ids[4 * K + 0] == 77, "Boosted expert 77 must rank #0");
                REQUIRE(got_w[4 * K + 0] < 0.05f, "Weight of low-sigmoid boosted expert must use unbiased sigmoid!");
            }
            std::printf("  mode=%-5s bias=%d: 100%% exact top-10 IDs (ties+extremes), max_weight_err=%.3e\n",
                        mode == RouterBiasSpace::Score ? "Score" : "Logit", use_bias, max_w_err);
            REQUIRE(max_w_err < 1e-5, "Router weight error exceeds 1e-5");
        }
    }

    // Also test full router_gemv_topk_m5 with BF16 W_gate [512, 3072] @ x [4, 3072]
    constexpr uint32_t D = 3072u;
    constexpr uint32_t Bg = 4u;
    std::vector<uint16_t> h_wg(E * D);
    std::vector<float> h_x(Bg * D);
    std::normal_distribution<float> small_n(0.0f, 0.05f);
    for (auto& v : h_wg) v = f32_to_bf16_host(small_n(rng));
    for (auto& v : h_x) v = small_n(rng);

    uint16_t* d_wg = nullptr;
    float *d_x = nullptr, *d_lg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wg, E * D * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_x, Bg * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lg, Bg * E * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), E * D * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), Bg * D * sizeof(float), cudaMemcpyHostToDevice));

    REQUIRE(router_gemv_topk_m5(d_wg, d_bias, d_x, d_lg, d_ids, d_w,
                                Bg, E, K, D, RouterBiasSpace::Score, kRoutedScale, nullptr, err),
            err.c_str());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> got_lg(Bg * E);
    CUDA_CHECK(cudaMemcpy(got_lg.data(), d_lg, Bg * E * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<double> ref_lg(Bg * E, 0.0);
    for (uint32_t b = 0; b < Bg; ++b) {
        for (uint32_t e = 0; e < E; ++e) {
            double acc = 0.0;
            for (uint32_t i = 0; i < D; ++i) {
                acc += bf16_to_f64(h_wg[e * D + i]) * static_cast<double>(h_x[b * D + i]);
            }
            ref_lg[b * E + e] = acc;
        }
    }
    const ErrorStats st_lg = compare_f32_vs_f64(got_lg.data(), ref_lg.data(), Bg * E);
    std::printf("  W_gate BF16 GEMV [512x3072] x [4x3072]: max_abs=%.3e, rel_l2=%.3e\n", st_lg.max_abs, st_lg.rel_l2);
    REQUIRE(st_lg.max_abs < 1e-4, "Router W_gate GEMV error too large");

    CUDA_CHECK(cudaFree(d_wg));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_lg));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_w));
    std::printf("  PASS\n");
}

// =============================================================================
// Test 3 & 4: Single-token decode (Nano 768/4096 & Flash 1536/7168) + Latent Epilogue
// =============================================================================
void run_single_token_decode_test(const char* label, uint32_t L, uint32_t I, uint32_t D, uint32_t topk) {
    std::printf("\n[Test Decode: %s] L=%u I=%u D=%u topK=%u (slot=%llu B)...\n",
                label, L, I, D, topk,
                static_cast<unsigned long long>(MxFp4ExpertLayout::packed(L, I).slot_bytes));

    const MxFp4ExpertLayout layout = MxFp4ExpertLayout::packed(L, I);
    std::mt19937 rng(303 + L);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.05f, 0.6f);

    // Allocate `topk` packed MXFP4 slots in one contiguous buffer
    std::vector<uint8_t> h_slots(topk * layout.slot_bytes);
    for (uint32_t k = 0; k < topk; ++k) {
        fill_random_mxfp4_slot(h_slots, k * layout.slot_bytes, layout, rng);
    }
    std::vector<float> h_x(L), h_weights(topk), h_cpu_lat(L), h_norm_w(L), h_shared(D);
    std::vector<uint16_t> h_norm_bf16(L), h_wup(static_cast<size_t>(D) * L);
    for (auto& v : h_x) v = x_dist(rng);
    float wsum = 0.0f;
    for (auto& v : h_weights) { v = w_dist(rng); wsum += v; }
    for (auto& v : h_weights) v = 3.16f * v / wsum;
    for (uint32_t i = 0; i < L; ++i) {
        h_cpu_lat[i] = x_dist(rng) * 0.25f;
        h_norm_w[i] = 0.8f + 0.4f * w_dist(rng);
        h_norm_bf16[i] = f32_to_bf16_host(h_norm_w[i]);
    }
    for (auto& v : h_shared) v = x_dist(rng);
    for (auto& v : h_wup) v = f32_to_bf16_host(x_dist(rng) * 0.05f);

    // Exact FP64 CPU gold (unquantized activations)
    std::vector<double> x_f64(L);
    for (uint32_t i = 0; i < L; ++i) x_f64[i] = static_cast<double>(h_x[i]);
    std::vector<double> gold_lat(L, 0.0);
    std::vector<double> inter_f64(I), out_k(L);
    for (uint32_t k = 0; k < topk; ++k) {
        const uint8_t* sl = h_slots.data() + k * layout.slot_bytes;
        mxfp4_matvec_f64(sl + layout.w1_data_off, sl + layout.w1_scale_off, x_f64.data(), inter_f64.data(), I, L);
        for (uint32_t r = 0; r < I; ++r) inter_f64[r] = clamped_relu2_f64(inter_f64[r], 16.0);
        mxfp4_matvec_f64(sl + layout.w2_data_off, sl + layout.w2_scale_off, inter_f64.data(), out_k.data(), L, I);
        for (uint32_t r = 0; r < L; ++r) gold_lat[r] += static_cast<double>(h_weights[k]) * out_k[r];
    }

    // Exact FP64-W4A8 gold (mirrors block-32 MXFP8 activation quantization of x and inter)
    std::vector<uint8_t> qx_fp8, qx_sc;
    quantize_f32_to_mxfp8_host(h_x.data(), 1u, L, qx_fp8, qx_sc);
    std::vector<double> x_q_f64(L);
    for (uint32_t i = 0; i < L; ++i) x_q_f64[i] = fp8_e4m3_to_f64(qx_fp8[i]) * ue8m0_to_f64(qx_sc[i >> 5]);
    std::vector<double> gold_w4a8_lat(L, 0.0);
    for (uint32_t k = 0; k < topk; ++k) {
        const uint8_t* sl = h_slots.data() + k * layout.slot_bytes;
        mxfp4_matvec_f64(sl + layout.w1_data_off, sl + layout.w1_scale_off, x_q_f64.data(), inter_f64.data(), I, L);
        std::vector<float> inter_f32(I);
        for (uint32_t r = 0; r < I; ++r) inter_f32[r] = static_cast<float>(clamped_relu2_f64(inter_f64[r], 16.0));
        std::vector<uint8_t> qh_fp8, qh_sc;
        quantize_f32_to_mxfp8_host(inter_f32.data(), 1u, I, qh_fp8, qh_sc);
        std::vector<double> h_q_f64(I);
        for (uint32_t r = 0; r < I; ++r) h_q_f64[r] = fp8_e4m3_to_f64(qh_fp8[r]) * ue8m0_to_f64(qh_sc[r >> 5]);
        mxfp4_matvec_f64(sl + layout.w2_data_off, sl + layout.w2_scale_off, h_q_f64.data(), out_k.data(), L, I);
        for (uint32_t r = 0; r < L; ++r) gold_w4a8_lat[r] += static_cast<double>(h_weights[k]) * out_k[r];
    }

    // Exact FP64 Latent Epilogue gold: sum(GPU + CPU) -> RMSNorm(L, eps=1e-5) -> W_up @ y_norm + shared
    std::vector<double> gold_ynorm(L);
    double ss = 0.0;
    for (uint32_t i = 0; i < L; ++i) {
        const double v = gold_lat[i] + static_cast<double>(h_cpu_lat[i]);
        ss += v * v;
    }
    const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(L) + 1e-5);
    for (uint32_t i = 0; i < L; ++i) {
        gold_ynorm[i] = (gold_lat[i] + static_cast<double>(h_cpu_lat[i])) * inv_rms * bf16_to_f64(h_norm_bf16[i]);
    }
    std::vector<double> gold_final(D, 0.0);
    for (uint32_t r = 0; r < D; ++r) {
        double acc = 0.0;
        for (uint32_t c = 0; c < L; ++c) acc += bf16_to_f64(h_wup[static_cast<size_t>(r) * L + c]) * gold_ynorm[c];
        gold_final[r] = acc + static_cast<double>(h_shared[r]);
    }

    // Device allocations
    uint8_t* d_slots = nullptr;
    const uint8_t** d_ptrs = nullptr;
    float *d_x = nullptr, *d_weights = nullptr, *d_out = nullptr;
    float *d_cpu_lat = nullptr, *d_ynorm = nullptr, *d_shared = nullptr, *d_final = nullptr;
    uint16_t *d_norm_bf16 = nullptr, *d_wup = nullptr;
    void* d_scratch = nullptr;
    const uint64_t scratch_b = mxfp4_decode_scratch_bytes(topk, L, I);

    CUDA_CHECK(cudaMalloc(&d_slots, h_slots.size()));
    CUDA_CHECK(cudaMalloc(&d_ptrs, topk * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_x, L * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights, topk * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, L * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cpu_lat, L * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ynorm, L * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shared, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_final, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm_bf16, L * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_wup, static_cast<size_t>(D) * L * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));

    CUDA_CHECK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> h_ptrs(topk);
    for (uint32_t k = 0; k < topk; ++k) h_ptrs[k] = d_slots + k * layout.slot_bytes;
    CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), topk * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), L * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_weights, h_weights.data(), topk * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cpu_lat, h_cpu_lat.data(), L * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_shared, h_shared.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm_bf16, h_norm_bf16.data(), L * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wup, h_wup.data(), static_cast<size_t>(D) * L * sizeof(uint16_t), cudaMemcpyHostToDevice));

    std::string err;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::vector<float> got_lat(L), got_ynorm(L), got_final(D);

    auto bench_path = [&](const char* pname, MxFp4Path p) {
        REQUIRE(mxfp4_experts_topk_decode(d_ptrs, d_weights, d_x, d_scratch, d_out,
                                          topk, layout, 16.0f, nullptr, err, p, true),
                err.c_str());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(got_lat.data(), d_out, L * sizeof(float), cudaMemcpyDeviceToHost));

        // Warmup + timed 20 iters
        for (int i = 0; i < 5; ++i) {
            REQUIRE(mxfp4_experts_topk_decode(d_ptrs, d_weights, d_x, d_scratch, d_out,
                                              topk, layout, 16.0f, nullptr, err, p, true),
                    err.c_str());
        }
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < 20; ++i) {
            REQUIRE(mxfp4_experts_topk_decode(d_ptrs, d_weights, d_x, d_scratch, d_out,
                                              topk, layout, 16.0f, nullptr, err, p, true),
                    err.c_str());
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        const double us = static_cast<double>(ms) * 1000.0 / 20.0;

        const ErrorStats st_gold = compare_f32_vs_f64(got_lat.data(), gold_lat.data(), L);
        if (p == MxFp4Path::PortableW4A16) {
            std::printf("  %-14s vs FP64 gold: max_abs=%.3e rel_l2=%.3e cos=%.7f | %.1f us\n",
                        pname, st_gold.max_abs, st_gold.rel_l2, st_gold.cosine, us);
            REQUIRE(st_gold.rel_l2 < 1e-5, "PortableW4A16 decode rel_l2 too high!");

            // Test full post-expert RMSNorm + up_proj + shared_experts epilogue on Portable output
            REQUIRE(moe_latent_epilogue_m5(d_out, d_cpu_lat, nullptr, d_norm_bf16,
                                           d_wup, d_shared, d_ynorm, d_final,
                                           1u, L, D, 1e-5f, nullptr, err),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got_ynorm.data(), d_ynorm, L * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_final.data(), d_final, D * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrorStats st_norm = compare_f32_vs_f64(got_ynorm.data(), gold_ynorm.data(), L);
            const ErrorStats st_fin = compare_f32_vs_f64(got_final.data(), gold_final.data(), D);
            std::printf("  Latent Epilogue (sum+RMSNorm(%u)+up_proj+shared): norm_max=%.3e final_max=%.3e rel_l2=%.3e\n",
                        L, st_norm.max_abs, st_fin.max_abs, st_fin.rel_l2);
            REQUIRE(st_norm.max_abs < 1e-4, "Post-expert RMSNorm mismatch!");
            REQUIRE(st_fin.max_abs < 2e-4, "Latent epilogue up_proj+shared mismatch!");
        } else {
            const ErrorStats st_w4a8 = compare_f32_vs_f64(got_lat.data(), gold_w4a8_lat.data(), L);
            std::printf("  %-14s vs FP64-W4A8: max_abs=%.3e rel_l2=%.3e | vs FP64 gold: max_abs=%.3e rel_l2=%.3e cos=%.7f | %.1f us\n",
                        pname, st_w4a8.max_abs, st_w4a8.rel_l2,
                        st_gold.max_abs, st_gold.rel_l2, st_gold.cosine, us);
            // Note: tanh.approx.f32 (~1e-5) can flip a few values across FP8 E4M3 midpoints between W1 & W2 (~1-2e-3 rel_l2).
            REQUIRE(st_w4a8.rel_l2 < 5e-3, "BlackwellW4A8 decode diverges from FP64-W4A8!");
            REQUIRE(st_gold.cosine > 0.998, "BlackwellW4A8 decode cosine vs unquantized FP64 too low!");

            // Also verify bit-exact W1 parity on exact-E4M3 inputs (proves 0 bugs in mxf8f6f4 PTX + UE8M0 scales!).
            std::vector<float> h_x_exact(L);
            std::uniform_int_distribution<int> idist(-4, 4);
            for (uint32_t i = 0; i < L; ++i) h_x_exact[i] = 0.25f * static_cast<float>(idist(rng));
            CUDA_CHECK(cudaMemcpy(d_x, h_x_exact.data(), L * sizeof(float), cudaMemcpyHostToDevice));
            REQUIRE(mxfp4_experts_topk_decode(d_ptrs, d_weights, d_x, d_scratch, d_out,
                                              topk, layout, 16.0f, nullptr, err, MxFp4Path::PortableW4A16, true),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> inter_p(static_cast<size_t>(topk) * I), inter_w(static_cast<size_t>(topk) * I);
            CUDA_CHECK(cudaMemcpy(inter_p.data(), d_scratch, inter_p.size() * sizeof(float), cudaMemcpyDeviceToHost));
            REQUIRE(mxfp4_experts_topk_decode(d_ptrs, d_weights, d_x, d_scratch, d_out,
                                              topk, layout, 16.0f, nullptr, err, MxFp4Path::BlackwellW4A8, true),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(inter_w.data(), d_scratch, inter_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double max_w1_diff = 0.0;
            for (size_t i = 0; i < inter_p.size(); ++i) {
                max_w1_diff = std::max(max_w1_diff, std::fabs(static_cast<double>(inter_p[i] - inter_w[i])));
            }
            std::printf("  BlackwellW4A8 exact-E4M3 W1 parity vs PortableW4A16: max_abs=%.3e\n", max_w1_diff);
            REQUIRE(max_w1_diff < 1e-4, "BlackwellW4A8 W1 PTX/UE8M0 mismatch on exact-E4M3 input!");
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), L * sizeof(float), cudaMemcpyHostToDevice));
        }
    };

    bench_path("PortableW4A16", MxFp4Path::PortableW4A16);
    if (mxfp4_w4a8_supported()) {
        bench_path("BlackwellW4A8", MxFp4Path::BlackwellW4A8);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_cpu_lat));
    CUDA_CHECK(cudaFree(d_ynorm));
    CUDA_CHECK(cudaFree(d_shared));
    CUDA_CHECK(cudaFree(d_final));
    CUDA_CHECK(cudaFree(d_norm_bf16));
    CUDA_CHECK(cudaFree(d_wup));
    CUDA_CHECK(cudaFree(d_scratch));
    std::printf("  PASS\n");
}

// =============================================================================
// Test 5: Batched Grouped Prefill (B = 1, 4, 16, 64) + Post-Expert RMSNorm(768)
// =============================================================================
void test_batched_grouped_prefill() {
    std::printf("\n[Test 5] Batched Grouped Prefill (B = 1, 4, 16, 64, Nano L=768, I=4096, K=10)...\n");
    constexpr uint32_t L = 768u;
    constexpr uint32_t I = 4096u;
    constexpr uint32_t E = 512u;
    constexpr uint32_t K = 10u;
    constexpr uint32_t kPoolExperts = 32u;  // 32 distinct resident MXFP4 slots (~107 MB) mapped across E=512 IDs
    const MxFp4ExpertLayout layout = MxFp4ExpertLayout::packed(L, I);

    std::mt19937 rng(505);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.1f, 0.8f);

    std::vector<uint8_t> h_pool(kPoolExperts * layout.slot_bytes);
    for (uint32_t e = 0; e < kPoolExperts; ++e) {
        fill_random_mxfp4_slot(h_pool, e * layout.slot_bytes, layout, rng);
    }

    uint8_t* d_pool = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pool, h_pool.size()));
    CUDA_CHECK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));

    // Map all 512 expert IDs into the 32 resident slots (so router IDs in [0..511] are all exercised!)
    std::vector<const uint8_t*> h_slot_table(E);
    for (uint32_t e = 0; e < E; ++e) {
        h_slot_table[e] = d_pool + (e % kPoolExperts) * layout.slot_bytes;
    }
    const uint8_t** d_slot_table = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slot_table, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMemcpy(d_slot_table, h_slot_table.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    std::vector<float> h_norm_f32(L);
    for (auto& v : h_norm_f32) v = 0.8f + 0.4f * w_dist(rng);
    float* d_norm_f32 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_norm_f32, L * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_norm_f32, h_norm_f32.data(), L * sizeof(float), cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    std::string err;

    for (uint32_t B : {1u, 4u, 16u, 64u}) {
        const uint32_t total_pairs = B * K;
        std::vector<float> h_x(B * L);
        for (auto& v : h_x) v = x_dist(rng);

        // Route each token to 10 distinct experts across E=512 (with realistic hot-spot clustering so
        // grouped cnt > 1 and cnt > 8 are both exercised at B=16 and B=64!)
        std::vector<int32_t> h_ids(total_pairs);
        std::vector<float> h_w(total_pairs);
        std::uniform_int_distribution<int> hot_dist(0, 15);
        std::uniform_int_distribution<int> cold_dist(0, E - 1);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<int32_t> picked;
            while (picked.size() < K) {
                int32_t cand = (picked.size() < 6u) ? (hot_dist(rng) * 31 % static_cast<int>(E)) : cold_dist(rng);
                if (std::find(picked.begin(), picked.end(), cand) == picked.end()) {
                    picked.push_back(cand);
                }
            }
            float wsum = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                h_ids[b * K + k] = picked[k];
                h_w[b * K + k] = w_dist(rng);
                wsum += h_w[b * K + k];
            }
            for (uint32_t k = 0; k < K; ++k) h_w[b * K + k] = 3.16f * h_w[b * K + k] / wsum;
        }

        // Exact FP64 gold AND exact FP64-W4A8 gold
        std::vector<double> gold_out(B * L, 0.0);
        std::vector<double> gold_w4a8_out(B * L, 0.0);
        std::vector<uint8_t> qx_fp8, qx_sc;
        quantize_f32_to_mxfp8_host(h_x.data(), B, L, qx_fp8, qx_sc);

        std::vector<double> x_f64(L), xq_f64(L), inter_f64(I), out_k(L);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t i = 0; i < L; ++i) {
                x_f64[i] = static_cast<double>(h_x[b * L + i]);
                xq_f64[i] = fp8_e4m3_to_f64(qx_fp8[b * L + i]) * ue8m0_to_f64(qx_sc[b * (L >> 5) + (i >> 5)]);
            }
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[b * K + k]);
                const double w = static_cast<double>(h_w[b * K + k]);
                const uint8_t* sl = h_pool.data() + (e % kPoolExperts) * layout.slot_bytes;

                // Exact FP64
                mxfp4_matvec_f64(sl + layout.w1_data_off, sl + layout.w1_scale_off, x_f64.data(), inter_f64.data(), I, L);
                for (uint32_t r = 0; r < I; ++r) inter_f64[r] = clamped_relu2_f64(inter_f64[r], 16.0);
                mxfp4_matvec_f64(sl + layout.w2_data_off, sl + layout.w2_scale_off, inter_f64.data(), out_k.data(), L, I);
                for (uint32_t r = 0; r < L; ++r) gold_out[b * L + r] += w * out_k[r];

                // Exact FP64-W4A8
                mxfp4_matvec_f64(sl + layout.w1_data_off, sl + layout.w1_scale_off, xq_f64.data(), inter_f64.data(), I, L);
                std::vector<float> inter_f32(I);
                for (uint32_t r = 0; r < I; ++r) inter_f32[r] = static_cast<float>(clamped_relu2_f64(inter_f64[r], 16.0));
                std::vector<uint8_t> qh_fp8, qh_sc;
                quantize_f32_to_mxfp8_host(inter_f32.data(), 1u, I, qh_fp8, qh_sc);
                std::vector<double> hq_f64(I);
                for (uint32_t r = 0; r < I; ++r) hq_f64[r] = fp8_e4m3_to_f64(qh_fp8[r]) * ue8m0_to_f64(qh_sc[r >> 5]);
                mxfp4_matvec_f64(sl + layout.w2_data_off, sl + layout.w2_scale_off, hq_f64.data(), out_k.data(), L, I);
                for (uint32_t r = 0; r < L; ++r) gold_w4a8_out[b * L + r] += w * out_k[r];
            }
        }

        // Gold post-expert RMSNorm(768)
        std::vector<double> gold_norm(B * L);
        for (uint32_t b = 0; b < B; ++b) {
            double ss = 0.0;
            for (uint32_t i = 0; i < L; ++i) ss += gold_out[b * L + i] * gold_out[b * L + i];
            const double inv_rms = 1.0 / std::sqrt(ss / static_cast<double>(L) + 1e-5);
            for (uint32_t i = 0; i < L; ++i) {
                gold_norm[b * L + i] = gold_out[b * L + i] * inv_rms * static_cast<double>(h_norm_f32[i]);
            }
        }

        // Device buffers
        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr, *d_norm_out = nullptr, *d_pair_w = nullptr;
        int32_t* d_ids = nullptr;
        const uint8_t** d_u_slots = nullptr;
        uint32_t *d_u_off = nullptr, *d_u_cnt = nullptr, *d_pair_tok = nullptr, *d_num_u = nullptr;
        void *d_plan_scratch = nullptr, *d_moe_scratch = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, B * L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, total_pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w, total_pairs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, B * L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_norm_out, B * L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u_slots, E * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_u_off, E * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_cnt, E * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_tok, total_pairs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_w, total_pairs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_plan_scratch, routing_plan_scratch_bytes(total_pairs, E)));
        CUDA_CHECK(cudaMalloc(&d_moe_scratch, mxfp4_grouped_scratch_bytes(B, total_pairs, L, I)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * L * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));

        REQUIRE(moe_build_routing_plan_m5(d_ids, d_w, d_slot_table, B, K, E, d_plan_scratch,
                                          d_u_slots, d_u_off, d_u_cnt, d_pair_tok, d_pair_w, d_num_u,
                                          nullptr, err),
                err.c_str());
        uint32_t h_num_u = 0u;
        CUDA_CHECK(cudaMemcpy(&h_num_u, d_num_u, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        REQUIRE(h_num_u > 0u && h_num_u <= E, "Invalid num_unique from routing plan");

        std::vector<float> got_out(B * L), got_norm(B * L);

        auto run_grouped_path = [&](const char* pname, MxFp4Path p) {
            REQUIRE(mxfp4_experts_batch_grouped(d_u_slots, d_u_off, d_u_cnt, h_num_u,
                                                d_pair_tok, d_pair_w, d_x, d_moe_scratch, d_out,
                                                B, total_pairs, layout, 16.0f, nullptr, err, p, true, d_num_u),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, B * L * sizeof(float), cudaMemcpyDeviceToHost));

            // Warmup + timed 10 runs
            for (int it = 0; it < 3; ++it) {
                REQUIRE(mxfp4_experts_batch_grouped(d_u_slots, d_u_off, d_u_cnt, h_num_u,
                                                    d_pair_tok, d_pair_w, d_x, d_moe_scratch, d_out,
                                                    B, total_pairs, layout, 16.0f, nullptr, err, p, true, d_num_u),
                        err.c_str());
            }
            CUDA_CHECK(cudaEventRecord(ev0));
            for (int it = 0; it < 10; ++it) {
                REQUIRE(mxfp4_experts_batch_grouped(d_u_slots, d_u_off, d_u_cnt, h_num_u,
                                                    d_pair_tok, d_pair_w, d_x, d_moe_scratch, d_out,
                                                    B, total_pairs, layout, 16.0f, nullptr, err, p, true, d_num_u),
                        err.c_str());
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            const double us = static_cast<double>(ms) * 1000.0 / 10.0;

            const ErrorStats st_gold = compare_f32_vs_f64(got_out.data(), gold_out.data(), B * L);
            if (p == MxFp4Path::PortableW4A16) {
                REQUIRE(moe_latent_sum_rmsnorm_m5(d_out, nullptr, d_norm_f32, nullptr, d_norm_out,
                                                  B, L, 1e-5f, nullptr, err),
                        err.c_str());
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(got_norm.data(), d_norm_out, B * L * sizeof(float), cudaMemcpyDeviceToHost));
                const ErrorStats st_n = compare_f32_vs_f64(got_norm.data(), gold_norm.data(), B * L);
                std::printf("  B=%2u (U=%3u) %-14s vs FP64 gold: max_abs=%.3e rel_l2=%.3e | RMSNorm max=%.3e | %.1f us\n",
                            B, h_num_u, pname, st_gold.max_abs, st_gold.rel_l2, st_n.max_abs, us);
                REQUIRE(st_gold.rel_l2 < 1e-5, "PortableW4A16 grouped rel_l2 too high!");
                REQUIRE(st_n.max_abs < 1e-4, "Post-expert RMSNorm(768) mismatch!");
            } else {
                const ErrorStats st_w4a8 = compare_f32_vs_f64(got_out.data(), gold_w4a8_out.data(), B * L);
                std::printf("  B=%2u (U=%3u) %-14s vs FP64-W4A8: max_abs=%.3e rel_l2=%.3e | vs FP64: cos=%.7f | %.1f us\n",
                            B, h_num_u, pname, st_w4a8.max_abs, st_w4a8.rel_l2, st_gold.cosine, us);
                REQUIRE(st_w4a8.rel_l2 < 5e-3, "BlackwellW4A8 grouped diverges from FP64-W4A8!");
                REQUIRE(st_gold.cosine > 0.998, "BlackwellW4A8 grouped cosine vs FP64 too low!");
            }
        };

        uint64_t* d_det_acc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_det_acc, B * L * sizeof(uint64_t)));

        auto run_det_check = [&](const char* pname, MxFp4Path p) {
            std::vector<float> det0(B * L), det1(B * L);
            for (int r = 0; r < 2; ++r) {
                REQUIRE(mxfp4_experts_batch_grouped(d_u_slots, d_u_off, d_u_cnt, h_num_u,
                                                    d_pair_tok, d_pair_w, d_x, d_moe_scratch, d_out,
                                                    B, total_pairs, layout, 16.0f, nullptr, err, p, true, d_num_u,
                                                    false, d_det_acc),
                        err.c_str());
                REQUIRE(mxfp4_det_acc_finalize_f32(d_det_acc, d_out, static_cast<size_t>(B) * L, nullptr, err),
                        err.c_str());
                CUDA_CHECK(cudaDeviceSynchronize());
                auto& dst = (r == 0) ? det0 : det1;
                CUDA_CHECK(cudaMemcpy(dst.data(), d_out, B * L * sizeof(float), cudaMemcpyDeviceToHost));
            }
            REQUIRE(std::memcmp(det0.data(), det1.data(), B * L * sizeof(float)) == 0,
                    "Deterministic MXFP4 grouped prefill was not bit-identical across repeat runs!");
            const ErrorStats st = compare_f32_vs_f64(
                det0.data(), (p == MxFp4Path::PortableW4A16) ? gold_out.data() : gold_w4a8_out.data(), B * L);
            const double limit = (p == MxFp4Path::PortableW4A16) ? 1e-5 : 5e-3;
            REQUIRE(st.rel_l2 < limit, "Deterministic MXFP4 grouped prefill accuracy drift!");
            std::printf("  B=%2u (U=%3u) %-14s DET bit-exact (rel_l2=%.3e)\n", B, h_num_u, pname, st.rel_l2);
        };

        run_grouped_path("PortableW4A16", MxFp4Path::PortableW4A16);
        run_det_check("PortableW4A16", MxFp4Path::PortableW4A16);
        if (mxfp4_w4a8_supported()) {
            run_grouped_path("BlackwellW4A8", MxFp4Path::BlackwellW4A8);
            run_det_check("BlackwellW4A8", MxFp4Path::BlackwellW4A8);
        }

        CUDA_CHECK(cudaFree(d_det_acc));

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_norm_out));
        CUDA_CHECK(cudaFree(d_u_slots));
        CUDA_CHECK(cudaFree(d_u_off));
        CUDA_CHECK(cudaFree(d_u_cnt));
        CUDA_CHECK(cudaFree(d_pair_tok));
        CUDA_CHECK(cudaFree(d_pair_w));
        CUDA_CHECK(cudaFree(d_num_u));
        CUDA_CHECK(cudaFree(d_plan_scratch));
        CUDA_CHECK(cudaFree(d_moe_scratch));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_norm_f32));
    CUDA_CHECK(cudaFree(d_slot_table));
    CUDA_CHECK(cudaFree(d_pool));
    std::printf("  PASS\n");
}

// =============================================================================
// Test 6: Decode-TC 2xFP16 (F16Tc) & SimtV2 precision + B=1 vs grouped parity
// =============================================================================
void test_decode_tc_precision_and_parity() {
    std::printf("\n[Test 6] Decode-TC 2xFP16 (F16Tc) & SimtV2 precision + B=1/4/8 parity...\n");
    constexpr uint32_t L = 768u;
    constexpr uint32_t I = 4096u;
    constexpr uint32_t E = 64u;
    constexpr uint32_t K = 10u;
    constexpr uint32_t kPool = 16u;
    const MxFp4ExpertLayout layout = MxFp4ExpertLayout::packed(L, I);

    std::mt19937 rng(606);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.1f, 0.8f);

    std::vector<uint8_t> h_pool(kPool * layout.slot_bytes);
    for (uint32_t e = 0; e < kPool; ++e) {
        fill_random_mxfp4_slot(h_pool, e * layout.slot_bytes, layout, rng);
    }
    uint8_t* d_pool = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pool, h_pool.size()));
    CUDA_CHECK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));

    std::vector<const uint8_t*> h_slot_table(E);
    for (uint32_t e = 0; e < E; ++e) {
        h_slot_table[e] = d_pool + (e % kPool) * layout.slot_bytes;
    }
    const uint8_t** d_slot_table = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slot_table, E * sizeof(uint8_t*)));
    CUDA_CHECK(cudaMemcpy(d_slot_table, h_slot_table.data(), E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

    std::string err;
    for (uint32_t B : {1u, 4u, 8u}) {
        const uint32_t pairs = B * K;
        std::vector<float> h_x(B * L);
        for (auto& v : h_x) v = x_dist(rng);

        std::vector<int32_t> h_ids(pairs);
        std::vector<float> h_w(pairs);
        std::uniform_int_distribution<int> hot(0, 7);
        std::uniform_int_distribution<int> cold(0, E - 1);
        for (uint32_t b = 0; b < B; ++b) {
            std::vector<int32_t> picked;
            while (picked.size() < K) {
                int32_t cand = (picked.size() < 6u) ? hot(rng) : cold(rng);
                if (std::find(picked.begin(), picked.end(), cand) == picked.end()) picked.push_back(cand);
            }
            float wsum = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                h_ids[b * K + k] = picked[k];
                h_w[b * K + k] = w_dist(rng);
                wsum += h_w[b * K + k];
            }
            for (uint32_t k = 0; k < K; ++k) h_w[b * K + k] = 3.16f * h_w[b * K + k] / wsum;
        }

        // Exact FP64 gold
        std::vector<double> gold(B * L, 0.0);
        std::vector<double> x64(L), inter64(I), out_k(L);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t i = 0; i < L; ++i) x64[i] = static_cast<double>(h_x[b * L + i]);
            for (uint32_t k = 0; k < K; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[b * K + k]);
                const uint8_t* sl = h_pool.data() + (e % kPool) * layout.slot_bytes;
                mxfp4_matvec_f64(sl + layout.w1_data_off, sl + layout.w1_scale_off, x64.data(), inter64.data(), I, L);
                for (uint32_t r = 0; r < I; ++r) inter64[r] = clamped_relu2_f64(inter64[r], 16.0);
                mxfp4_matvec_f64(sl + layout.w2_data_off, sl + layout.w2_scale_off, inter64.data(), out_k.data(), L, I);
                for (uint32_t r = 0; r < L; ++r) gold[b * L + r] += static_cast<double>(h_w[b * K + k]) * out_k[r];
            }
        }

        // Build grouped plan + pair_pos inverse map on host (matching moe_resolve_and_group_slots_m5)
        std::vector<std::vector<uint32_t>> by_e(E);
        for (uint32_t p = 0; p < pairs; ++p) by_e[static_cast<uint32_t>(h_ids[p])].push_back(p);
        std::vector<const uint8_t*> h_u_slots;
        std::vector<uint32_t> h_u_off, h_u_cnt, h_pair_tok(pairs), h_pair_pos(pairs);
        uint32_t cur = 0u;
        for (uint32_t e = 0; e < E; ++e) {
            if (by_e[e].empty()) continue;
            h_u_slots.push_back(h_slot_table[e]);
            h_u_off.push_back(cur);
            h_u_cnt.push_back(static_cast<uint32_t>(by_e[e].size()));
            for (uint32_t orig : by_e[e]) {
                h_pair_tok[cur] = orig / K;
                h_pair_pos[orig] = cur;
                ++cur;
            }
        }
        const uint32_t U = static_cast<uint32_t>(h_u_slots.size());

        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr, *d_b1_out = nullptr;
        const uint8_t **d_u_slots = nullptr, **d_row_slots = nullptr;
        uint32_t *d_u_off = nullptr, *d_u_cnt = nullptr, *d_pair_tok = nullptr, *d_pair_pos = nullptr;
        void* d_scratch = nullptr;
        const uint64_t scratch_b = mxfp4_decode_tc_scratch_bytes(B, pairs, L, I);

        CUDA_CHECK(cudaMalloc(&d_x, B * L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, pairs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, B * L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b1_out, B * L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u_slots, U * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_row_slots, K * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_u_off, U * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_cnt, U * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_tok, pairs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_pos, pairs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), B * L * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), pairs * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_slots, h_u_slots.data(), U * sizeof(uint8_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_off, h_u_off.data(), U * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u_cnt, h_u_cnt.data(), U * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_tok, h_pair_tok.data(), pairs * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pair_pos, h_pair_pos.data(), pairs * sizeof(uint32_t), cudaMemcpyHostToDevice));

        for (int mode : {static_cast<int>(MxFp4DecodeMoeMode::F16Tc),
                         static_cast<int>(MxFp4DecodeMoeMode::SimtV2)}) {
            REQUIRE(mxfp4_experts_grouped_decode_tc(d_u_slots, d_u_off, d_u_cnt, U,
                                                    d_pair_tok, d_pair_pos, d_w, d_x, d_scratch, d_out,
                                                    B, K, layout, 16.0f, nullptr, err, true, nullptr, mode),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(B * L);
            CUDA_CHECK(cudaMemcpy(got.data(), d_out, B * L * sizeof(float), cudaMemcpyDeviceToHost));
            const ErrorStats st = compare_f32_vs_f64(got.data(), gold.data(), B * L);

            // Also verify bit-exact B=1 decode_tc vs grouped_decode_tc for every row in the batch.
            std::vector<float> got_b1(B * L);
            for (uint32_t b = 0; b < B; ++b) {
                std::vector<const uint8_t*> rslots(K);
                for (uint32_t k = 0; k < K; ++k) rslots[k] = h_slot_table[static_cast<uint32_t>(h_ids[b * K + k])];
                CUDA_CHECK(cudaMemcpy(d_row_slots, rslots.data(), K * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                REQUIRE(mxfp4_experts_decode_tc(d_row_slots, d_w + b * K, d_x + b * L, d_scratch, d_b1_out + b * L,
                                                K, layout, 16.0f, nullptr, err, true, mode),
                        err.c_str());
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(got_b1.data(), d_b1_out, B * L * sizeof(float), cudaMemcpyDeviceToHost));
            float max_b1_diff = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) {
                max_b1_diff = std::max(max_b1_diff, std::fabs(got[i] - got_b1[i]));
            }
            std::printf("  B=%u %-7s vs FP64: max_abs=%.3e rel_l2=%.3e | vs B=1 max_diff=%.3e\n",
                        B, mxfp4_decode_moe_mode_name(static_cast<MxFp4DecodeMoeMode>(mode)),
                        st.max_abs, st.rel_l2, max_b1_diff);
            REQUIRE(st.rel_l2 < 1e-5, "decode_tc rel_l2 vs FP64 gold exceeds 1e-5!");
            REQUIRE(max_b1_diff == 0.0f, "grouped_decode_tc must be bit-identical to B=1 decode_tc!");
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_b1_out));
        CUDA_CHECK(cudaFree(d_u_slots));
        CUDA_CHECK(cudaFree(d_row_slots));
        CUDA_CHECK(cudaFree(d_u_off));
        CUDA_CHECK(cudaFree(d_u_cnt));
        CUDA_CHECK(cudaFree(d_pair_tok));
        CUDA_CHECK(cudaFree(d_pair_pos));
        CUDA_CHECK(cudaFree(d_scratch));
    }

    CUDA_CHECK(cudaFree(d_slot_table));
    CUDA_CHECK(cudaFree(d_pool));
    std::printf("  PASS\n");
}

// =============================================================================
// Test 7: Grouped PortableW4A16 TC Bulk Tiers (f16tc<4> & bm128_n64 + z_split)
// =============================================================================
void test_grouped_w4a16_tc_bulk_tiers() {
    std::printf("\n[Test 7] Grouped PortableW4A16 TC Bulk Tiers (f16tc<4>, bm128_n64 + z_split, 64-aligned dims)...\n");
    struct BulkCase {
        const char* name;
        uint32_t B;
        uint32_t K;
        uint32_t E;
        uint32_t L;
        uint32_t I;
    };
    const BulkCase cases[] = {
        {"f16tc<4> (avg~11)",            32u,  4u, 12u, 768u, 4096u},
        {"bm128_n64 + z_split (avg~73)", 146u, 2u,  4u, 768u, 4096u},
        {"bm128_n64 non-128-mult dims",  144u, 2u,  4u, 192u,  320u},
    };

    std::mt19937 rng(707);
    std::normal_distribution<float> x_dist(0.0f, 0.5f);
    std::uniform_real_distribution<float> w_dist(0.1f, 0.8f);
    std::string err;

    for (const auto& c : cases) {
        const MxFp4ExpertLayout layout = MxFp4ExpertLayout::packed(c.L, c.I);
        const uint32_t total_pairs = c.B * c.K;

        std::vector<uint8_t> h_pool(c.E * layout.slot_bytes);
        for (uint32_t e = 0; e < c.E; ++e) {
            fill_random_mxfp4_slot(h_pool, e * layout.slot_bytes, layout, rng);
        }
        uint8_t* d_pool = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pool, h_pool.size()));
        CUDA_CHECK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));

        std::vector<const uint8_t*> h_slot_table(c.E);
        for (uint32_t e = 0; e < c.E; ++e) h_slot_table[e] = d_pool + e * layout.slot_bytes;
        const uint8_t** d_slot_table = nullptr;
        CUDA_CHECK(cudaMalloc(&d_slot_table, c.E * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMemcpy(d_slot_table, h_slot_table.data(), c.E * sizeof(uint8_t*), cudaMemcpyHostToDevice));

        std::vector<float> h_x(c.B * c.L);
        for (auto& v : h_x) v = x_dist(rng);

        // Assign distinct experts per token with slightly skewed counts (so some experts exceed 64!)
        std::vector<int32_t> h_ids(total_pairs);
        std::vector<float> h_w(total_pairs);
        for (uint32_t b = 0; b < c.B; ++b) {
            float wsum = 0.0f;
            for (uint32_t k = 0; k < c.K; ++k) {
                uint32_t e = (b + k * 3u + ((b % 5u == 0u) ? 0u : 1u)) % c.E;
                // Ensure distinct experts within token b
                for (uint32_t p = 0; p < k; ++p) {
                    if (h_ids[b * c.K + p] == static_cast<int32_t>(e)) e = (e + 1u) % c.E;
                }
                h_ids[b * c.K + k] = static_cast<int32_t>(e);
                h_w[b * c.K + k] = w_dist(rng);
                wsum += h_w[b * c.K + k];
            }
            for (uint32_t k = 0; k < c.K; ++k) h_w[b * c.K + k] = 3.16f * h_w[b * c.K + k] / wsum;
        }

        // Exact FP64 gold
        std::vector<double> gold(c.B * c.L, 0.0);
        std::vector<double> x64(c.L), inter64(c.I), out_k(c.L);
        for (uint32_t b = 0; b < c.B; ++b) {
            for (uint32_t i = 0; i < c.L; ++i) x64[i] = static_cast<double>(h_x[b * c.L + i]);
            for (uint32_t k = 0; k < c.K; ++k) {
                const uint32_t e = static_cast<uint32_t>(h_ids[b * c.K + k]);
                const uint8_t* sl = h_pool.data() + e * layout.slot_bytes;
                mxfp4_matvec_f64(sl + layout.w1_data_off, sl + layout.w1_scale_off, x64.data(), inter64.data(), c.I, c.L);
                for (uint32_t r = 0; r < c.I; ++r) inter64[r] = clamped_relu2_f64(inter64[r], 16.0);
                mxfp4_matvec_f64(sl + layout.w2_data_off, sl + layout.w2_scale_off, inter64.data(), out_k.data(), c.L, c.I);
                for (uint32_t r = 0; r < c.L; ++r) gold[b * c.L + r] += static_cast<double>(h_w[b * c.K + k]) * out_k[r];
            }
        }

        float *d_x = nullptr, *d_w = nullptr, *d_out = nullptr, *d_pair_w = nullptr;
        int32_t* d_ids = nullptr;
        const uint8_t** d_u_slots = nullptr;
        uint32_t *d_u_off = nullptr, *d_u_cnt = nullptr, *d_pair_tok = nullptr, *d_num_u = nullptr;
        uint64_t* d_det_acc = nullptr;
        void *d_plan_scratch = nullptr, *d_moe_scratch = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, c.B * c.L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ids, total_pairs * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_w, total_pairs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, c.B * c.L * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_u_slots, c.E * sizeof(uint8_t*)));
        CUDA_CHECK(cudaMalloc(&d_u_off, c.E * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_u_cnt, c.E * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_tok, total_pairs * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_pair_w, total_pairs * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_num_u, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_det_acc, c.B * c.L * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_plan_scratch, routing_plan_scratch_bytes(total_pairs, c.E)));
        CUDA_CHECK(cudaMalloc(&d_moe_scratch, mxfp4_grouped_scratch_bytes(c.B, total_pairs, c.L, c.I, MxFp4Path::PortableW4A16)));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), c.B * c.L * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), total_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), total_pairs * sizeof(float), cudaMemcpyHostToDevice));

        REQUIRE(moe_build_routing_plan_m5(d_ids, d_w, d_slot_table, c.B, c.K, c.E, d_plan_scratch,
                                          d_u_slots, d_u_off, d_u_cnt, d_pair_tok, d_pair_w, d_num_u,
                                          nullptr, err),
                err.c_str());
        uint32_t h_num_u = 0u;
        CUDA_CHECK(cudaMemcpy(&h_num_u, d_num_u, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        // Non-DET run
        REQUIRE(mxfp4_experts_batch_grouped(d_u_slots, d_u_off, d_u_cnt, h_num_u,
                                            d_pair_tok, d_pair_w, d_x, d_moe_scratch, d_out,
                                            c.B, total_pairs, layout, 16.0f, nullptr, err,
                                            MxFp4Path::PortableW4A16, true, d_num_u),
                err.c_str());
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got(c.B * c.L);
        CUDA_CHECK(cudaMemcpy(got.data(), d_out, c.B * c.L * sizeof(float), cudaMemcpyDeviceToHost));
        const ErrorStats st = compare_f32_vs_f64(got.data(), gold.data(), c.B * c.L);

        // DET bit-exactness across 2 runs
        std::vector<float> det0(c.B * c.L), det1(c.B * c.L);
        for (int r = 0; r < 2; ++r) {
            REQUIRE(mxfp4_experts_batch_grouped(d_u_slots, d_u_off, d_u_cnt, h_num_u,
                                                d_pair_tok, d_pair_w, d_x, d_moe_scratch, d_out,
                                                c.B, total_pairs, layout, 16.0f, nullptr, err,
                                                MxFp4Path::PortableW4A16, true, d_num_u, false, d_det_acc),
                    err.c_str());
            REQUIRE(mxfp4_det_acc_finalize_f32(d_det_acc, d_out, static_cast<size_t>(c.B) * c.L, nullptr, err),
                    err.c_str());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto& dst = (r == 0) ? det0 : det1;
            CUDA_CHECK(cudaMemcpy(dst.data(), d_out, c.B * c.L * sizeof(float), cudaMemcpyDeviceToHost));
        }
        REQUIRE(std::memcmp(det0.data(), det1.data(), c.B * c.L * sizeof(float)) == 0,
                "Bulk W4A16 TC DET run not bit-identical across repeats!");
        const ErrorStats st_det = compare_f32_vs_f64(det0.data(), gold.data(), c.B * c.L);

        std::printf("  %-30s (B=%3u U=%2u): rel_l2=%.3e cos=%.7f | DET bit-exact rel_l2=%.3e\n",
                    c.name, c.B, h_num_u, st.rel_l2, st.cosine, st_det.rel_l2);
        REQUIRE(st.rel_l2 < 1e-5, "Bulk W4A16 TC rel_l2 vs FP64 gold exceeds 1e-5!");
        REQUIRE(st.cosine > 0.999999, "Bulk W4A16 TC cosine vs FP64 gold too low!");
        REQUIRE(st_det.rel_l2 < 1e-5, "Bulk W4A16 TC DET rel_l2 vs FP64 gold exceeds 1e-5!");

        // Also check direct parity vs decode F16Tc on first 8 tokens when L=768, I=4096
        if (c.L == 768u && c.I == 4096u) {
            const uint8_t** d_row_slots = nullptr;
            float* d_b1_out = nullptr;
            void* d_dec_scratch = nullptr;
            CUDA_CHECK(cudaMalloc(&d_row_slots, c.K * sizeof(uint8_t*)));
            CUDA_CHECK(cudaMalloc(&d_b1_out, 8u * c.L * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dec_scratch, mxfp4_decode_tc_scratch_bytes(1u, c.K, c.L, c.I)));
            for (uint32_t b = 0; b < 8u; ++b) {
                std::vector<const uint8_t*> rslots(c.K);
                for (uint32_t k = 0; k < c.K; ++k) rslots[k] = h_slot_table[static_cast<uint32_t>(h_ids[b * c.K + k])];
                CUDA_CHECK(cudaMemcpy(d_row_slots, rslots.data(), c.K * sizeof(uint8_t*), cudaMemcpyHostToDevice));
                REQUIRE(mxfp4_experts_decode_tc(d_row_slots, d_w + b * c.K, d_x + b * c.L, d_dec_scratch,
                                                d_b1_out + b * c.L, c.K, layout, 16.0f, nullptr, err, true,
                                                static_cast<int>(MxFp4DecodeMoeMode::F16Tc)),
                        err.c_str());
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got_dec(8u * c.L);
            CUDA_CHECK(cudaMemcpy(got_dec.data(), d_b1_out, 8u * c.L * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<double> dec64(got_dec.begin(), got_dec.end());
            const ErrorStats st_dec = compare_f32_vs_f64(got.data(), dec64.data(), 8u * c.L);
            std::printf("    vs decode F16Tc (8 toks): max_abs=%.3e rel_l2=%.3e cos=%.7f\n",
                        st_dec.max_abs, st_dec.rel_l2, st_dec.cosine);
            REQUIRE(st_dec.cosine > 0.999999, "Bulk W4A16 TC vs decode F16Tc cosine too low!");
            CUDA_CHECK(cudaFree(d_row_slots));
            CUDA_CHECK(cudaFree(d_b1_out));
            CUDA_CHECK(cudaFree(d_dec_scratch));
        }

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_ids));
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_u_slots));
        CUDA_CHECK(cudaFree(d_u_off));
        CUDA_CHECK(cudaFree(d_u_cnt));
        CUDA_CHECK(cudaFree(d_pair_tok));
        CUDA_CHECK(cudaFree(d_pair_w));
        CUDA_CHECK(cudaFree(d_num_u));
        CUDA_CHECK(cudaFree(d_det_acc));
        CUDA_CHECK(cudaFree(d_plan_scratch));
        CUDA_CHECK(cudaFree(d_moe_scratch));
        CUDA_CHECK(cudaFree(d_slot_table));
        CUDA_CHECK(cudaFree(d_pool));
    }
    std::printf("  PASS\n");
}

}  // namespace

void test_mistral5_mxfp4_moe_kernels() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Mistral 5 MXFP4 MoE & Ops Unit Test ===\n");
    std::printf("GPU: %s (sm_%d%d), W4A8 supported: %s\n",
                prop.name, prop.major, prop.minor, mxfp4_w4a8_supported() ? "YES" : "NO");

    test_clamped_relu2();
    test_router();
    run_single_token_decode_test("Nano", 768u, 4096u, 3072u, 10u);
    run_single_token_decode_test("Flash", 1536u, 7168u, 5632u, 10u);
    test_batched_grouped_prefill();
    test_decode_tc_precision_and_parity();
    test_grouped_w4a16_tc_bulk_tiers();

    std::printf("[PASS] ALL MISTRAL 5 MXFP4 MOE GPU TESTS PASSED!\n");
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main() {
    test_mistral5_mxfp4_moe_kernels();
    return 0;
}
#endif
