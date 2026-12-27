#include "extensa/models/mistral5/ops_gdp.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifdef EXTENSA_M5_GDP_STANDALONE
namespace extensa {
bool pdl_enabled() {
    static const bool enabled = []() {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            return false;
        }
        return major >= 9;
    }();
    return enabled;
}
}  // namespace extensa
#endif

namespace {

using namespace extensa::models::mistral5::kernels;

#define CHECK_CUDA(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                \
                         cudaGetErrorString(_e));                                                \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_TRUE(cond, msg)                                                                    \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

inline uint16_t host_f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline double sigmoid_f64(double x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

inline double silu_f64(double x) {
    return x * sigmoid_f64(x);
}

inline double softplus_f64(double u) {
    return (u > 20.0) ? u : std::log1p(std::exp(u));
}

struct MaxDiff {
    double max_abs = 0.0;
    double max_rel = 0.0;
    size_t worst_idx = 0;
};

MaxDiff compare_f32_vs_f64(const std::vector<float>& got, const std::vector<double>& gold) {
    CHECK_TRUE(got.size() == gold.size(), "size mismatch in compare_f32_vs_f64");
    MaxDiff md{};
    for (size_t i = 0; i < got.size(); ++i) {
        CHECK_TRUE(std::isfinite(got[i]), "non-finite GPU output");
        const double diff = std::abs(static_cast<double>(got[i]) - gold[i]);
        const double denom = std::max(1e-6, std::abs(gold[i]));
        const double rel = diff / denom;
        if (diff > md.max_abs) {
            md.max_abs = diff;
            md.worst_idx = i;
        }
        if (rel > md.max_rel) {
            md.max_rel = rel;
        }
    }
    return md;
}

MaxDiff compare_f32_vs_f32(const std::vector<float>& a, const std::vector<float>& b) {
    CHECK_TRUE(a.size() == b.size(), "size mismatch in compare_f32_vs_f32");
    MaxDiff md{};
    for (size_t i = 0; i < a.size(); ++i) {
        CHECK_TRUE(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value");
        const double diff = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        const double denom = std::max(1e-6, std::abs(static_cast<double>(b[i])));
        if (diff > md.max_abs) {
            md.max_abs = diff;
            md.worst_idx = i;
        }
        if (diff / denom > md.max_rel) {
            md.max_rel = diff / denom;
        }
    }
    return md;
}

// Exact FP64 CPU reference for Mistral 5 Gated DeltaProduct (sequential token-by-token).
// Uses update-major [n_h, H, d] layout for k, v, beta, and conv weights.
struct GdpCpuRef {
    GdpParams p;
    std::vector<double> state;       // [h_v, 64, 128]
    std::vector<double> conv_state;  // [qkv_channels, 3]

    explicit GdpCpuRef(const GdpParams& params)
        : p(params),
          state(static_cast<size_t>(params.state_floats()), 0.0),
          conv_state(static_cast<size_t>(params.conv_state_floats()), 0.0) {}

    void step(const float* qkv_raw,
              const float* a_raw,
              const float* b_raw,
              const float* z_raw,
              const std::vector<float>& conv_w,
              const std::vector<float>& A_log,
              const std::vector<float>& dt_bias,
              const std::vector<float>& o_norm_w,
              double* out_y,
              double* out_o_raw = nullptr) {
        const uint32_t ch_tot = p.qkv_channels();
        std::vector<double> qkv_conv(ch_tot, 0.0);

        // 1. Separate bias-free width-4 causal conv1d + SiLU on q, k, v.
        for (uint32_t c = 0; c < ch_tot; ++c) {
            double* h = conv_state.data() + static_cast<size_t>(c) * 3u;
            const float* w = conv_w.data() + static_cast<size_t>(c) * 4u;
            const double x = static_cast<double>(qkv_raw[c]);
            const double sum = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + x * w[3];
            qkv_conv[c] = silu_f64(sum);
            h[0] = h[1];
            h[1] = h[2];
            h[2] = x;
        }

        const uint32_t q_dim = p.q_dim();
        const uint32_t k_dim = p.k_dim();
        const double inv_sqrt_dk = 1.0 / std::sqrt(static_cast<double>(p.d_k));

        // 2-5. Per head: L2 norm, FP64 gates, decay ONCE, 3 sequential rank-1 updates,
        //      readout ONCE, Mamba-2 gate-before-RMSNorm.
        for (uint32_t h = 0; h < p.h_v; ++h) {
            const uint32_t qh = h / (p.h_v / p.h_qk);
            std::vector<double> q_hat(p.d_k, 0.0);
            double q_sq = 0.0;
            for (uint32_t d = 0; d < p.d_k; ++d) {
                const double v = qkv_conv[static_cast<size_t>(qh) * p.d_k + d];
                q_sq += v * v;
            }
            const double q_scale = inv_sqrt_dk / std::sqrt(q_sq + static_cast<double>(p.l2_eps));
            for (uint32_t d = 0; d < p.d_k; ++d) {
                q_hat[d] = qkv_conv[static_cast<size_t>(qh) * p.d_k + d] * q_scale;
            }

            // Gates: g = -exp(A_log) * softplus(a + dt_bias), optional clamp >= lower_bound.
            const double u = static_cast<double>(a_raw[h]) + static_cast<double>(dt_bias[h]);
            double g = -std::exp(static_cast<double>(A_log[h])) * softplus_f64(u);
            if (p.has_decay_lower_bound && g < static_cast<double>(p.decay_lower_bound)) {
                g = static_cast<double>(p.decay_lower_bound);
            }
            const double alpha = std::exp(g);

            double* S = state.data() + static_cast<size_t>(h) * p.d_v * p.d_k;

            // Decay ONCE per token.
            for (uint32_t idx = 0; idx < p.d_v * p.d_k; ++idx) {
                S[idx] *= alpha;
            }

            // Apply n_h = 3 ordered rank-1 delta-rule updates.
            for (uint32_t j = 0; j < p.n_h; ++j) {
                const double beta = sigmoid_f64(static_cast<double>(b_raw[j * p.h_v + h]));
                std::vector<double> k_hat(p.d_k, 0.0);
                double k_sq = 0.0;
                const size_t k_off = q_dim + static_cast<size_t>(j * p.h_qk + qh) * p.d_k;
                for (uint32_t d = 0; d < p.d_k; ++d) {
                    const double kv = qkv_conv[k_off + d];
                    k_sq += kv * kv;
                }
                const double k_scale = 1.0 / std::sqrt(k_sq + static_cast<double>(p.l2_eps));
                for (uint32_t d = 0; d < p.d_k; ++d) {
                    k_hat[d] = qkv_conv[k_off + d] * k_scale;
                }

                const size_t v_off = q_dim + k_dim + static_cast<size_t>(j * p.h_v + h) * p.d_v;
                for (uint32_t r = 0; r < p.d_v; ++r) {
                    double sk = 0.0;
                    for (uint32_t d = 0; d < p.d_k; ++d) {
                        sk += S[static_cast<size_t>(r) * p.d_k + d] * k_hat[d];
                    }
                    const double delta = beta * (qkv_conv[v_off + r] - sk);
                    for (uint32_t d = 0; d < p.d_k; ++d) {
                        S[static_cast<size_t>(r) * p.d_k + d] += delta * k_hat[d];
                    }
                }
            }

            // Readout ONCE: o = S^(3) @ q_hat.
            std::vector<double> o(p.d_v, 0.0);
            for (uint32_t r = 0; r < p.d_v; ++r) {
                double acc = 0.0;
                for (uint32_t d = 0; d < p.d_k; ++d) {
                    acc += S[static_cast<size_t>(r) * p.d_k + d] * q_hat[d];
                }
                o[r] = acc;
                if (out_o_raw != nullptr) {
                    out_o_raw[static_cast<size_t>(h) * p.d_v + r] = acc;
                }
            }

            // Mamba-2 Gated Group RMSNorm (norm_before_gate = False, group_size = 64).
            if (out_y != nullptr) {
                if (z_raw != nullptr) {
                    std::vector<double> m(p.d_v, 0.0);
                    double sq_sum = 0.0;
                    for (uint32_t r = 0; r < p.d_v; ++r) {
                        m[r] = o[r] * silu_f64(static_cast<double>(z_raw[static_cast<size_t>(h) * p.d_v + r]));
                        sq_sum += m[r] * m[r];
                    }
                    const double inv_rms =
                        1.0 / std::sqrt(sq_sum / static_cast<double>(p.d_v) + static_cast<double>(p.norm_eps));
                    for (uint32_t r = 0; r < p.d_v; ++r) {
                        out_y[static_cast<size_t>(h) * p.d_v + r] =
                            m[r] * inv_rms * static_cast<double>(o_norm_w[static_cast<size_t>(h) * p.d_v + r]);
                    }
                } else {
                    for (uint32_t r = 0; r < p.d_v; ++r) {
                        out_y[static_cast<size_t>(h) * p.d_v + r] = o[r];
                    }
                }
            }
        }
    }
};

struct RandomFixture {
    GdpParams p;
    uint32_t T;
    uint32_t qkv_gate_stride;  // packed [q, k, v, z] stride (tests non-contiguous z!)
    uint32_t ab_stride;        // packed [a, b] stride (tests fused w_decay_beta layout!)

    std::vector<float> init_state;
    std::vector<float> init_conv_state;
    std::vector<float> conv_w;
    std::vector<float> A_log;
    std::vector<float> dt_bias;
    std::vector<float> o_norm_w;

    std::vector<float> qkv_gate_raw;  // [T, qkv_gate_stride] where z is at +qkv_channels()
    std::vector<float> ab_raw;        // [T, ab_stride] where b is at +h_v

    RandomFixture(const GdpParams& params, uint32_t tokens, uint32_t seed, bool extreme_decay = false)
        : p(params),
          T(tokens),
          qkv_gate_stride(params.qkv_channels() + params.z_dim()),
          ab_stride(params.h_v + params.n_h * params.h_v),
          init_state(static_cast<size_t>(params.state_floats())),
          init_conv_state(static_cast<size_t>(params.conv_state_floats())),
          conv_w(static_cast<size_t>(params.qkv_channels()) * 4u),
          A_log(params.h_v),
          dt_bias(params.h_v),
          o_norm_w(params.z_dim()),
          qkv_gate_raw(static_cast<size_t>(tokens) * qkv_gate_stride),
          ab_raw(static_cast<size_t>(tokens) * ab_stride) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist_small(-0.5f, 0.5f);
        std::uniform_real_distribution<float> dist_w(-0.35f, 0.35f);
        std::uniform_real_distribution<float> dist_a(-2.0f, 2.0f);
        std::uniform_real_distribution<float> dist_b(-3.5f, 3.5f);
        std::uniform_real_distribution<float> dist_alog(-1.5f, 0.5f);
        std::uniform_real_distribution<float> dist_norm(0.6f, 1.4f);

        for (auto& v : init_state) v = dist_small(rng) * 0.25f;
        for (auto& v : init_conv_state) v = dist_small(rng);
        for (auto& v : conv_w) v = dist_w(rng);
        for (auto& v : A_log) v = dist_alog(rng);
        for (auto& v : dt_bias) v = dist_small(rng);
        for (auto& v : o_norm_w) v = dist_norm(rng);
        for (auto& v : qkv_gate_raw) v = dist_small(rng) * 1.4f;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t h = 0; h < p.h_v; ++h) {
                float a_val = dist_a(rng);
                if (extreme_decay && ((t + h) % 5u == 0u)) {
                    // Force strong decay g < -20.0 to exercise Flash lower_bound clamp & unclamped Nano.
                    a_val = 28.0f + static_cast<float>(h % 7u);
                }
                ab_raw[static_cast<size_t>(t) * ab_stride + h] = a_val;
            }
            for (uint32_t jb = 0; jb < p.n_h * p.h_v; ++jb) {
                ab_raw[static_cast<size_t>(t) * ab_stride + p.h_v + jb] = dist_b(rng);
            }
        }
    }
};

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    DevBuf() = default;
    explicit DevBuf(size_t n) : count(n) {
        if (n > 0) CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& host) : DevBuf(host.size()) {
        if (!host.empty()) {
            CHECK_CUDA(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void upload(const std::vector<T>& host) {
        CHECK_TRUE(host.size() <= count, "DevBuf::upload overflow");
        if (!host.empty()) {
            CHECK_CUDA(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
        }
    }
    std::vector<T> download(size_t n = 0) const {
        const size_t k = (n == 0) ? count : n;
        std::vector<T> out(k);
        if (k > 0) {
            CHECK_CUDA(cudaMemcpy(out.data(), ptr, k * sizeof(T), cudaMemcpyDeviceToHost));
        }
        return out;
    }
};

void run_decode_parity_test(const char* label, const GdpParams& p, uint32_t L, uint32_t seed, bool extreme_decay) {
    RandomFixture fx(p, L, seed, extreme_decay);

    // FP64 CPU gold
    GdpCpuRef ref(p);
    for (size_t i = 0; i < fx.init_state.size(); ++i) ref.state[i] = fx.init_state[i];
    for (size_t i = 0; i < fx.init_conv_state.size(); ++i) ref.conv_state[i] = fx.init_conv_state[i];
    std::vector<double> gold_y(static_cast<size_t>(L) * p.z_dim(), 0.0);
    for (uint32_t t = 0; t < L; ++t) {
        const float* qkv_t = fx.qkv_gate_raw.data() + static_cast<size_t>(t) * fx.qkv_gate_stride;
        const float* z_t = qkv_t + p.qkv_channels();
        const float* a_t = fx.ab_raw.data() + static_cast<size_t>(t) * fx.ab_stride;
        const float* b_t = a_t + p.h_v;
        ref.step(qkv_t, a_t, b_t, z_t, fx.conv_w, fx.A_log, fx.dt_bias, fx.o_norm_w,
                 gold_y.data() + static_cast<size_t>(t) * p.z_dim());
    }

    // GPU step-by-step single-token decode (L calls of batch_tokens=1, strided qkv/z/a/b!)
    DevBuf<float> d_state(fx.init_state);
    DevBuf<float> d_conv_state(fx.init_conv_state);
    DevBuf<float> d_conv_w(fx.conv_w);
    DevBuf<float> d_A_log(fx.A_log);
    DevBuf<float> d_dt_bias(fx.dt_bias);
    DevBuf<float> d_o_norm_w(fx.o_norm_w);
    DevBuf<float> d_qkv_gate(fx.qkv_gate_raw);
    DevBuf<float> d_ab(fx.ab_raw);
    DevBuf<float> d_out(static_cast<size_t>(L) * p.z_dim());

    std::string err;
    for (uint32_t t = 0; t < L; ++t) {
        const float* qkv_t = d_qkv_gate.ptr + static_cast<size_t>(t) * fx.qkv_gate_stride;
        const float* z_t = qkv_t + p.qkv_channels();
        const float* a_t = d_ab.ptr + static_cast<size_t>(t) * fx.ab_stride;
        const float* b_t = a_t + p.h_v;
        float* out_t = d_out.ptr + static_cast<size_t>(t) * p.z_dim();
        CHECK_TRUE(gdp_decode_fused(d_state.ptr, d_conv_state.ptr, d_conv_w.ptr, qkv_t, a_t, b_t,
                                    d_A_log.ptr, d_dt_bias.ptr, z_t, d_o_norm_w.ptr, out_t, p, 1u,
                                    fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                    fx.qkv_gate_stride, p.z_dim(), true, nullptr, err),
                   err.c_str());
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    auto got_y = d_out.download();
    auto got_state = d_state.download();
    auto got_conv = d_conv_state.download();

    const MaxDiff dy = compare_f32_vs_f64(got_y, gold_y);
    const MaxDiff ds = compare_f32_vs_f64(got_state, ref.state);
    const MaxDiff dc = compare_f32_vs_f64(got_conv, ref.conv_state);

    std::printf("  [decode %s L=%u] out_max_abs=%.3e state_max_abs=%.3e conv_max_abs=%.3e\n",
                label, L, dy.max_abs, ds.max_abs, dc.max_abs);
    CHECK_TRUE(dy.max_abs < 1e-4, "decode output parity exceeded 1e-4");
    CHECK_TRUE(ds.max_abs < 1e-4, "decode state parity exceeded 1e-4");
    CHECK_TRUE(dc.max_abs < 1e-6, "decode conv_state parity exceeded 1e-6");

    // Also test BF16 I/O decode against FP64 gold computed on the exact BF16-rounded inputs.
    std::vector<uint16_t> qkv_gate_bf16(fx.qkv_gate_raw.size());
    std::vector<uint16_t> ab_bf16(fx.ab_raw.size());
    std::vector<float> qkv_gate_q(fx.qkv_gate_raw.size());
    std::vector<float> ab_q(fx.ab_raw.size());
    for (size_t i = 0; i < fx.qkv_gate_raw.size(); ++i) {
        qkv_gate_bf16[i] = host_f32_to_bf16(fx.qkv_gate_raw[i]);
        qkv_gate_q[i] = host_bf16_to_f32(qkv_gate_bf16[i]);
    }
    for (size_t i = 0; i < fx.ab_raw.size(); ++i) {
        ab_bf16[i] = host_f32_to_bf16(fx.ab_raw[i]);
        ab_q[i] = host_bf16_to_f32(ab_bf16[i]);
    }
    GdpCpuRef ref_bf16(p);
    for (size_t i = 0; i < fx.init_state.size(); ++i) ref_bf16.state[i] = fx.init_state[i];
    for (size_t i = 0; i < fx.init_conv_state.size(); ++i) ref_bf16.conv_state[i] = fx.init_conv_state[i];
    std::vector<double> gold_y_bf16(static_cast<size_t>(L) * p.z_dim(), 0.0);
    for (uint32_t t = 0; t < L; ++t) {
        const float* qkv_t = qkv_gate_q.data() + static_cast<size_t>(t) * fx.qkv_gate_stride;
        const float* z_t = qkv_t + p.qkv_channels();
        const float* a_t = ab_q.data() + static_cast<size_t>(t) * fx.ab_stride;
        const float* b_t = a_t + p.h_v;
        ref_bf16.step(qkv_t, a_t, b_t, z_t, fx.conv_w, fx.A_log, fx.dt_bias, fx.o_norm_w,
                      gold_y_bf16.data() + static_cast<size_t>(t) * p.z_dim());
    }

    d_state.upload(fx.init_state);
    d_conv_state.upload(fx.init_conv_state);
    DevBuf<uint16_t> d_qkv_bf16(qkv_gate_bf16);
    DevBuf<uint16_t> d_ab_bf16(ab_bf16);
    DevBuf<uint16_t> d_out_bf16(static_cast<size_t>(L) * p.z_dim());
    CHECK_TRUE(gdp_decode_fused_bf16(d_state.ptr, d_conv_state.ptr, d_conv_w.ptr, d_qkv_bf16.ptr,
                                     d_ab_bf16.ptr, d_ab_bf16.ptr + p.h_v, d_A_log.ptr, d_dt_bias.ptr,
                                     d_qkv_bf16.ptr + p.qkv_channels(), d_o_norm_w.ptr, d_out_bf16.ptr,
                                     p, L, fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                     fx.qkv_gate_stride, p.z_dim(), true, nullptr, err),
               err.c_str());
    CHECK_CUDA(cudaDeviceSynchronize());

    auto got_y_bf16_u16 = d_out_bf16.download();
    std::vector<float> got_y_bf16(got_y_bf16_u16.size());
    for (size_t i = 0; i < got_y_bf16_u16.size(); ++i) got_y_bf16[i] = host_bf16_to_f32(got_y_bf16_u16[i]);
    auto got_state_bf16 = d_state.download();
    const MaxDiff dy_b = compare_f32_vs_f64(got_y_bf16, gold_y_bf16);
    const MaxDiff ds_b = compare_f32_vs_f64(got_state_bf16, ref_bf16.state);
    // BF16 output rounding is ~4e-3 * |y|, while FP32 internal state stays < 1e-4!
    std::printf("  [decode-bf16 %s L=%u] out_max_abs=%.3e state_max_abs=%.3e\n",
                label, L, dy_b.max_abs, ds_b.max_abs);
    CHECK_TRUE(dy_b.max_abs < 3e-2, "bf16 decode output parity exceeded BF16 tolerance");
    CHECK_TRUE(ds_b.max_abs < 1e-4, "bf16 decode FP32 state parity exceeded 1e-4");
}

void run_prefill_vs_decode_parity_test(const char* label,
                                       const GdpParams& p,
                                       uint32_t T,
                                       uint32_t seed,
                                       bool extreme_decay,
                                       uint32_t max_chunks_per_stripe = 64u) {
    RandomFixture fx(p, T, seed, extreme_decay);

    // 1. FP64 CPU gold
    GdpCpuRef ref(p);
    for (size_t i = 0; i < fx.init_state.size(); ++i) ref.state[i] = fx.init_state[i];
    for (size_t i = 0; i < fx.init_conv_state.size(); ++i) ref.conv_state[i] = fx.init_conv_state[i];
    std::vector<double> gold_y(static_cast<size_t>(T) * p.z_dim(), 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        const float* qkv_t = fx.qkv_gate_raw.data() + static_cast<size_t>(t) * fx.qkv_gate_stride;
        const float* z_t = qkv_t + p.qkv_channels();
        const float* a_t = fx.ab_raw.data() + static_cast<size_t>(t) * fx.ab_stride;
        const float* b_t = a_t + p.h_v;
        ref.step(qkv_t, a_t, b_t, z_t, fx.conv_w, fx.A_log, fx.dt_bias, fx.o_norm_w,
                 gold_y.data() + static_cast<size_t>(t) * p.z_dim());
    }

    DevBuf<float> d_conv_w(fx.conv_w);
    DevBuf<float> d_A_log(fx.A_log);
    DevBuf<float> d_dt_bias(fx.dt_bias);
    DevBuf<float> d_o_norm_w(fx.o_norm_w);
    DevBuf<float> d_qkv_gate(fx.qkv_gate_raw);
    DevBuf<float> d_ab(fx.ab_raw);

    // 2. Step-by-step GPU decode
    DevBuf<float> d_state_dec(fx.init_state);
    DevBuf<float> d_conv_dec(fx.init_conv_state);
    DevBuf<float> d_out_dec(static_cast<size_t>(T) * p.z_dim());
    std::string err;
    for (uint32_t t = 0; t < T; ++t) {
        const float* qkv_t = d_qkv_gate.ptr + static_cast<size_t>(t) * fx.qkv_gate_stride;
        const float* z_t = qkv_t + p.qkv_channels();
        const float* a_t = d_ab.ptr + static_cast<size_t>(t) * fx.ab_stride;
        const float* b_t = a_t + p.h_v;
        float* out_t = d_out_dec.ptr + static_cast<size_t>(t) * p.z_dim();
        CHECK_TRUE(gdp_decode_fused(d_state_dec.ptr, d_conv_dec.ptr, d_conv_w.ptr, qkv_t, a_t, b_t,
                                    d_A_log.ptr, d_dt_bias.ptr, z_t, d_o_norm_w.ptr, out_t, p, 1u,
                                    fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                    fx.qkv_gate_stride, p.z_dim(), true, nullptr, err),
                   err.c_str());
    }

    // 3. 2-Pass Chunkwise Block-WY Prefill (conv1d_prefill + wy_prefill with strided z!)
    DevBuf<float> d_state_pf(fx.init_state);
    DevBuf<float> d_conv_pf(fx.init_conv_state);
    DevBuf<float> d_qkv_conv(static_cast<size_t>(T) * p.qkv_channels());
    DevBuf<float> d_out_pf(static_cast<size_t>(T) * p.z_dim());
    const uint64_t scratch_bytes = gdp_wy_prefill_scratch_bytes(T, p, max_chunks_per_stripe);
    DevBuf<uint8_t> d_scratch(static_cast<size_t>(scratch_bytes));

    CHECK_TRUE(gdp_conv_silu_prefill(d_conv_pf.ptr, d_qkv_gate.ptr, d_conv_w.ptr, d_qkv_conv.ptr, p,
                                     T, fx.qkv_gate_stride, p.qkv_channels(), true, nullptr, err),
               err.c_str());
    CHECK_TRUE(gdp_wy_prefill(d_state_pf.ptr, d_qkv_conv.ptr, d_ab.ptr, d_ab.ptr + p.h_v,
                              d_A_log.ptr, d_dt_bias.ptr, d_qkv_gate.ptr + p.qkv_channels(),
                              d_o_norm_w.ptr, d_out_pf.ptr, d_scratch.ptr, p, T, p.qkv_channels(),
                              fx.ab_stride, fx.ab_stride, fx.qkv_gate_stride, p.z_dim(), true,
                              nullptr, err, max_chunks_per_stripe),
               err.c_str());
    CHECK_CUDA(cudaDeviceSynchronize());

    auto out_dec = d_out_dec.download();
    auto state_dec = d_state_dec.download();
    auto conv_dec = d_conv_dec.download();

    auto out_pf = d_out_pf.download();
    auto state_pf = d_state_pf.download();
    auto conv_pf = d_conv_pf.download();

    const MaxDiff pf_vs_gold_y = compare_f32_vs_f64(out_pf, gold_y);
    const MaxDiff pf_vs_gold_s = compare_f32_vs_f64(state_pf, ref.state);
    const MaxDiff pf_vs_dec_y = compare_f32_vs_f32(out_pf, out_dec);
    const MaxDiff pf_vs_dec_s = compare_f32_vs_f32(state_pf, state_dec);
    const MaxDiff pf_vs_dec_c = compare_f32_vs_f32(conv_pf, conv_dec);

    std::printf("  [prefill %s T=%3u stripe=%u] vs_FP64(y=%.3e, S=%.3e) vs_decode(y=%.3e, S=%.3e, conv=%.3e)\n",
                label, T, max_chunks_per_stripe, pf_vs_gold_y.max_abs, pf_vs_gold_s.max_abs,
                pf_vs_dec_y.max_abs, pf_vs_dec_s.max_abs, pf_vs_dec_c.max_abs);
    CHECK_TRUE(pf_vs_gold_y.max_abs < 1e-3, "prefill vs FP64 gold output error >= 1e-3");
    CHECK_TRUE(pf_vs_gold_s.max_abs < 1e-3, "prefill vs FP64 gold state error >= 1e-3");
    CHECK_TRUE(pf_vs_dec_y.max_abs < 1e-3, "prefill vs decode output error >= 1e-3");
    CHECK_TRUE(pf_vs_dec_s.max_abs < 1e-3, "prefill vs decode state error >= 1e-3");
    CHECK_TRUE(pf_vs_dec_c.max_abs < 1e-6, "prefill vs decode conv_state error >= 1e-6");
}

void run_mamba2_gate_before_norm_and_strided_z_test() {
    const GdpParams p = GdpParams::nano();
    const uint32_t T = 9u;
    const uint32_t qkv_gate_stride = p.qkv_channels() + p.z_dim();  // 18432 (non-contiguous z!)
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> dist_w(0.5f, 1.5f);

    std::vector<float> o_in(static_cast<size_t>(T) * p.z_dim());
    std::vector<float> packed_qkvz(static_cast<size_t>(T) * qkv_gate_stride, -999.0f);  // sentinel padding!
    std::vector<float> o_norm_w(p.z_dim());
    for (auto& v : o_in) v = dist(rng);
    for (auto& v : o_norm_w) v = dist_w(rng);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t i = 0; i < p.z_dim(); ++i) {
            // Vary z magnitude sharply across channels in each 64-group so gate-before-norm != norm-before-gate!
            packed_qkvz[static_cast<size_t>(t) * qkv_gate_stride + p.qkv_channels() + i] =
                dist(rng) * ((i & 1u) ? 3.0f : 0.1f);
        }
    }

    // Exact FP64 gold: gate BEFORE RMSNorm (norm_before_gate = False)
    std::vector<double> gold_y(static_cast<size_t>(T) * p.z_dim(), 0.0);
    double wrong_order_max_diff = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < p.h_v; ++h) {
            double sq_m = 0.0;
            double sq_o = 0.0;
            double m[64];
            for (uint32_t d = 0; d < 64u; ++d) {
                const double ov = o_in[static_cast<size_t>(t) * p.z_dim() + h * 64u + d];
                const double zv =
                    packed_qkvz[static_cast<size_t>(t) * qkv_gate_stride + p.qkv_channels() + h * 64u + d];
                m[d] = ov * silu_f64(zv);
                sq_m += m[d] * m[d];
                sq_o += ov * ov;
            }
            const double inv_rms_m = 1.0 / std::sqrt(sq_m / 64.0 + static_cast<double>(p.norm_eps));
            const double inv_rms_o = 1.0 / std::sqrt(sq_o / 64.0 + static_cast<double>(p.norm_eps));
            for (uint32_t d = 0; d < 64u; ++d) {
                const double w = o_norm_w[h * 64u + d];
                const double y_true = m[d] * inv_rms_m * w;
                const double y_wrong = m[d] * inv_rms_o * w;  // norm_before_gate = True (WRONG!)
                gold_y[static_cast<size_t>(t) * p.z_dim() + h * 64u + d] = y_true;
                wrong_order_max_diff = std::max(wrong_order_max_diff, std::abs(y_true - y_wrong));
            }
        }
    }
    CHECK_TRUE(wrong_order_max_diff > 1.0, "test vectors must strongly distinguish gate-before-norm");

    DevBuf<float> d_o(o_in);
    DevBuf<float> d_packed(packed_qkvz);
    DevBuf<float> d_w(o_norm_w);
    DevBuf<float> d_out(static_cast<size_t>(T) * p.z_dim());
    std::string err;

    CHECK_TRUE(gdp_mamba2_gated_rmsnorm(d_o.ptr, d_packed.ptr + p.qkv_channels(), d_w.ptr, d_out.ptr,
                                        p, T, p.z_dim(), qkv_gate_stride, p.z_dim(), nullptr, err),
               err.c_str());
    CHECK_CUDA(cudaDeviceSynchronize());

    const MaxDiff d_f32 = compare_f32_vs_f64(d_out.download(), gold_y);

    // Also test BF16 strided z + BF16 output
    std::vector<uint16_t> packed_bf16(packed_qkvz.size());
    for (size_t i = 0; i < packed_qkvz.size(); ++i) packed_bf16[i] = host_f32_to_bf16(packed_qkvz[i]);
    DevBuf<uint16_t> d_packed_bf16(packed_bf16);
    DevBuf<uint16_t> d_out_bf16(static_cast<size_t>(T) * p.z_dim());
    CHECK_TRUE(gdp_mamba2_gated_rmsnorm_bf16(d_o.ptr, d_packed_bf16.ptr + p.qkv_channels(), d_w.ptr,
                                             d_out_bf16.ptr, p, T, p.z_dim(), qkv_gate_stride,
                                             p.z_dim(), nullptr, err),
               err.c_str());
    CHECK_CUDA(cudaDeviceSynchronize());
    auto got_bf16_u16 = d_out_bf16.download();
    std::vector<float> got_bf16(got_bf16_u16.size());
    for (size_t i = 0; i < got_bf16_u16.size(); ++i) got_bf16[i] = host_bf16_to_f32(got_bf16_u16[i]);
    const MaxDiff d_bf16 = compare_f32_vs_f64(got_bf16, gold_y);

    std::printf("  [mamba2-gated-rmsnorm strided-z=%u] f32_max_abs=%.3e bf16_max_abs=%.3e (wrong_order_diff=%.2f)\n",
                qkv_gate_stride, d_f32.max_abs, d_bf16.max_abs, wrong_order_max_diff);
    CHECK_TRUE(d_f32.max_abs < 1e-5, "strided Mamba-2 gated RMSNorm FP32 parity failed");
    CHECK_TRUE(d_bf16.max_abs < 5e-2, "strided Mamba-2 gated RMSNorm BF16 parity failed");
}

void run_mtp_verify_replay_and_snapshot_test() {
    const GdpParams p = GdpParams::nano();
    const uint32_t W = 4u;  // 4-token MTP verify window
    RandomFixture fx(p, W, 2026);

    DevBuf<float> d_state_base(fx.init_state);
    DevBuf<float> d_conv_base(fx.init_conv_state);
    DevBuf<float> d_conv_w(fx.conv_w);
    DevBuf<float> d_A_log(fx.A_log);
    DevBuf<float> d_dt_bias(fx.dt_bias);
    DevBuf<float> d_o_norm_w(fx.o_norm_w);
    DevBuf<float> d_qkv_gate(fx.qkv_gate_raw);
    DevBuf<float> d_ab(fx.ab_raw);
    DevBuf<float> d_out_verify(static_cast<size_t>(W) * p.z_dim());
    std::string err;

    // 1. Verify window with write_state=false must NOT mutate live state or conv_state!
    CHECK_TRUE(gdp_decode_fused(d_state_base.ptr, d_conv_base.ptr, d_conv_w.ptr, d_qkv_gate.ptr,
                                d_ab.ptr, d_ab.ptr + p.h_v, d_A_log.ptr, d_dt_bias.ptr,
                                d_qkv_gate.ptr + p.qkv_channels(), d_o_norm_w.ptr, d_out_verify.ptr,
                                p, W, fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                fx.qkv_gate_stride, p.z_dim(), false, nullptr, err),
               err.c_str());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_TRUE(compare_f32_vs_f32(d_state_base.download(), fx.init_state).max_abs == 0.0,
               "write_state=false mutated state!");
    CHECK_TRUE(compare_f32_vs_f32(d_conv_base.download(), fx.init_conv_state).max_abs == 0.0,
               "write_state=false mutated conv_state!");

    // 2. Test zero-snapshot gdp_conv_replay_commit for accepted = 1, 2, 3, 4 vs step-by-step decode!
    for (uint32_t accepted = 1u; accepted <= W; ++accepted) {
        DevBuf<float> d_state_rep(fx.init_state);
        DevBuf<float> d_conv_rep(fx.init_conv_state);
        CHECK_TRUE(gdp_conv_replay_commit(d_state_rep.ptr, d_conv_rep.ptr, d_conv_w.ptr,
                                          d_qkv_gate.ptr, d_ab.ptr, d_ab.ptr + p.h_v, d_A_log.ptr,
                                          d_dt_bias.ptr, p, accepted, fx.qkv_gate_stride,
                                          fx.ab_stride, fx.ab_stride, 0ull, nullptr, err),
                   err.c_str());

        DevBuf<float> d_state_ref(fx.init_state);
        DevBuf<float> d_conv_ref(fx.init_conv_state);
        for (uint32_t t = 0; t < accepted; ++t) {
            const float* qkv_t = d_qkv_gate.ptr + static_cast<size_t>(t) * fx.qkv_gate_stride;
            const float* a_t = d_ab.ptr + static_cast<size_t>(t) * fx.ab_stride;
            CHECK_TRUE(gdp_decode_fused(d_state_ref.ptr, d_conv_ref.ptr, d_conv_w.ptr, qkv_t, a_t,
                                        a_t + p.h_v, d_A_log.ptr, d_dt_bias.ptr, nullptr, nullptr,
                                        nullptr, p, 1u, fx.qkv_gate_stride, fx.ab_stride,
                                        fx.ab_stride, 0u, 0u, true, nullptr, err),
                       err.c_str());
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        const MaxDiff ds = compare_f32_vs_f32(d_state_rep.download(), d_state_ref.download());
        const MaxDiff dc = compare_f32_vs_f32(d_conv_rep.download(), d_conv_ref.download());
        CHECK_TRUE(ds.max_abs < 1e-6, "replay commit state mismatch vs step-by-step decode");
        CHECK_TRUE(dc.max_abs == 0.0, "replay commit conv_state mismatch vs step-by-step decode");
    }

    // 3. Test multi-layer all-layers replay commit with non-contiguous path_packed (rows 0, 2, 3)!
    const uint32_t n_layers = 3u;
    const uint64_t state_stride = p.state_floats();
    const uint64_t conv_stride = p.conv_state_floats();
    std::vector<float> multi_state(static_cast<size_t>(n_layers * state_stride));
    std::vector<float> multi_conv(static_cast<size_t>(n_layers * conv_stride));
    std::vector<float> multi_qkv(static_cast<size_t>(n_layers) * W * fx.qkv_gate_stride);
    std::vector<float> multi_a(static_cast<size_t>(n_layers) * W * fx.ab_stride);
    for (uint32_t g = 0; g < n_layers; ++g) {
        std::copy(fx.init_state.begin(), fx.init_state.end(), multi_state.begin() + g * state_stride);
        std::copy(fx.init_conv_state.begin(), fx.init_conv_state.end(), multi_conv.begin() + g * conv_stride);
        std::copy(fx.qkv_gate_raw.begin(), fx.qkv_gate_raw.end(),
                  multi_qkv.begin() + static_cast<size_t>(g) * W * fx.qkv_gate_stride);
        std::copy(fx.ab_raw.begin(), fx.ab_raw.end(),
                  multi_a.begin() + static_cast<size_t>(g) * W * fx.ab_stride);
    }
    DevBuf<float> d_ms(multi_state);
    DevBuf<float> d_mc(multi_conv);
    DevBuf<float> d_mq(multi_qkv);
    DevBuf<float> d_ma(multi_a);
    std::vector<const float*> cw_ptrs(n_layers, d_conv_w.ptr);
    std::vector<const float*> al_ptrs(n_layers, d_A_log.ptr);
    std::vector<const float*> dt_ptrs(n_layers, d_dt_bias.ptr);
    DevBuf<const float*> d_cw_ptrs(cw_ptrs);
    DevBuf<const float*> d_al_ptrs(al_ptrs);
    DevBuf<const float*> d_dt_ptrs(dt_ptrs);

    // Path: step 0 -> row 0, step 1 -> row 2, step 2 -> row 3.
    const uint64_t path_packed = (0ull) | (2ull << 4) | (3ull << 8);
    CHECK_TRUE(gdp_conv_replay_commit_all_layers(
                   d_ms.ptr, state_stride, d_mc.ptr, conv_stride, d_cw_ptrs.ptr, d_mq.ptr, d_ma.ptr,
                   d_ma.ptr + p.h_v, d_al_ptrs.ptr, d_dt_ptrs.ptr, p, n_layers, W, 3u,
                   fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride, path_packed, nullptr, err),
               err.c_str());

    // Reference: step rows 0, 2, 3 via single-token decode + snapshot save/restore check.
    DevBuf<float> d_snap_s(static_cast<size_t>(state_stride));
    DevBuf<float> d_snap_c(static_cast<size_t>(conv_stride));
    DevBuf<float> d_ref_s(fx.init_state);
    DevBuf<float> d_ref_c(fx.init_conv_state);
    CHECK_TRUE(gdp_state_snapshot_save(d_ref_s.ptr, d_ref_c.ptr, d_snap_s.ptr, d_snap_c.ptr, p, nullptr, err),
               err.c_str());
    const uint32_t rows[3] = {0u, 2u, 3u};
    for (uint32_t k = 0; k < 3u; ++k) {
        const float* qkv_t = d_qkv_gate.ptr + static_cast<size_t>(rows[k]) * fx.qkv_gate_stride;
        const float* a_t = d_ab.ptr + static_cast<size_t>(rows[k]) * fx.ab_stride;
        CHECK_TRUE(gdp_decode_fused(d_ref_s.ptr, d_ref_c.ptr, d_conv_w.ptr, qkv_t, a_t, a_t + p.h_v,
                                    d_A_log.ptr, d_dt_bias.ptr, nullptr, nullptr, nullptr, p, 1u,
                                    fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride, 0u, 0u, true,
                                    nullptr, err),
                   err.c_str());
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    auto got_ms = d_ms.download();
    auto ref_s = d_ref_s.download();
    for (uint32_t g = 0; g < n_layers; ++g) {
        std::vector<float> layer_s(got_ms.begin() + g * state_stride,
                                   got_ms.begin() + (g + 1) * state_stride);
        CHECK_TRUE(compare_f32_vs_f32(layer_s, ref_s).max_abs < 1e-6,
                   "all-layers replay commit path_packed mismatch");
    }

    // Snapshot restore must bring d_ref_s/d_ref_c back to init_state/init_conv_state bit-exact.
    CHECK_TRUE(gdp_state_snapshot_restore(d_ref_s.ptr, d_ref_c.ptr, d_snap_s.ptr, d_snap_c.ptr, p, nullptr, err),
               err.c_str());
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_TRUE(compare_f32_vs_f32(d_ref_s.download(), fx.init_state).max_abs == 0.0,
               "snapshot restore state mismatch");
    CHECK_TRUE(compare_f32_vs_f32(d_ref_c.download(), fx.init_conv_state).max_abs == 0.0,
               "snapshot restore conv_state mismatch");

    std::printf("  [mtp-verify-replay & snapshot] PASS (write_state=false immutable, replay 1..4 & 3-layer path_packed exact)\n");
}

void run_head_to_update_major_helper_test() {
    const uint32_t H = 24u, nh = 3u, d = 128u;
    std::vector<float> src(static_cast<size_t>(H) * nh * d);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i);
    std::vector<float> dst(src.size(), -1.0f);
    gdp_permute_head_to_update_major_host(src.data(), dst.data(), H, nh, d);
    for (uint32_t j = 0; j < nh; ++j) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t i = 0; i < d; ++i) {
                const float got = dst[(static_cast<size_t>(j) * H + h) * d + i];
                const float want = src[(static_cast<size_t>(h) * nh + j) * d + i];
                CHECK_TRUE(got == want, "head->update major permutation mismatch");
            }
        }
    }
    std::printf("  [head->update-major permute] PASS\n");
}

void run_latency_probe() {
    const GdpParams p = GdpParams::nano();
    RandomFixture fx(p, 130u, 999);
    DevBuf<float> d_state(fx.init_state);
    DevBuf<float> d_conv(fx.init_conv_state);
    DevBuf<float> d_conv_w(fx.conv_w);
    DevBuf<float> d_A_log(fx.A_log);
    DevBuf<float> d_dt_bias(fx.dt_bias);
    DevBuf<float> d_o_norm_w(fx.o_norm_w);
    DevBuf<float> d_qkv_gate(fx.qkv_gate_raw);
    DevBuf<float> d_ab(fx.ab_raw);
    DevBuf<float> d_out(static_cast<size_t>(130u) * p.z_dim());
    DevBuf<float> d_qkv_conv(static_cast<size_t>(130u) * p.qkv_channels());
    DevBuf<uint8_t> d_scratch(static_cast<size_t>(gdp_wy_prefill_scratch_bytes(130u, p)));
    std::string err;

    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));

    // Warmup + time single-token fused decode
    for (int i = 0; i < 20; ++i) {
        CHECK_TRUE(gdp_decode_fused(d_state.ptr, d_conv.ptr, d_conv_w.ptr, d_qkv_gate.ptr,
                                    d_ab.ptr, d_ab.ptr + p.h_v, d_A_log.ptr, d_dt_bias.ptr,
                                    d_qkv_gate.ptr + p.qkv_channels(), d_o_norm_w.ptr, d_out.ptr,
                                    p, 1u, fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                    fx.qkv_gate_stride, p.z_dim(), true, nullptr, err),
                   err.c_str());
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < 200; ++i) {
        gdp_decode_fused(d_state.ptr, d_conv.ptr, d_conv_w.ptr, d_qkv_gate.ptr,
                         d_ab.ptr, d_ab.ptr + p.h_v, d_A_log.ptr, d_dt_bias.ptr,
                         d_qkv_gate.ptr + p.qkv_channels(), d_o_norm_w.ptr, d_out.ptr,
                         p, 1u, fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                         fx.qkv_gate_stride, p.z_dim(), true, nullptr, err);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float dec_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&dec_ms, ev0, ev1));

    // Warmup + time 2-pass WY prefill T=130
    for (int i = 0; i < 10; ++i) {
        gdp_conv_silu_prefill(d_conv.ptr, d_qkv_gate.ptr, d_conv_w.ptr, d_qkv_conv.ptr, p, 130u,
                              fx.qkv_gate_stride, p.qkv_channels(), true, nullptr, err);
        gdp_wy_prefill(d_state.ptr, d_qkv_conv.ptr, d_ab.ptr, d_ab.ptr + p.h_v, d_A_log.ptr,
                       d_dt_bias.ptr, d_qkv_gate.ptr + p.qkv_channels(), d_o_norm_w.ptr, d_out.ptr,
                       d_scratch.ptr, p, 130u, p.qkv_channels(), fx.ab_stride, fx.ab_stride,
                       fx.qkv_gate_stride, p.z_dim(), true, nullptr, err);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaEventRecord(ev0));
    for (int i = 0; i < 50; ++i) {
        gdp_conv_silu_prefill(d_conv.ptr, d_qkv_gate.ptr, d_conv_w.ptr, d_qkv_conv.ptr, p, 130u,
                              fx.qkv_gate_stride, p.qkv_channels(), true, nullptr, err);
        gdp_wy_prefill(d_state.ptr, d_qkv_conv.ptr, d_ab.ptr, d_ab.ptr + p.h_v, d_A_log.ptr,
                       d_dt_bias.ptr, d_qkv_gate.ptr + p.qkv_channels(), d_o_norm_w.ptr, d_out.ptr,
                       d_scratch.ptr, p, 130u, p.qkv_channels(), fx.ab_stride, fx.ab_stride,
                       fx.qkv_gate_stride, p.z_dim(), true, nullptr, err);
    }
    CHECK_CUDA(cudaEventRecord(ev1));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float pf_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&pf_ms, ev0, ev1));

    std::printf("  [perf Nano H=24] fused_decode(T=1): %.2f us | 2-pass_wy_prefill(T=130): %.2f us\n",
                (dec_ms * 1000.0f) / 200.0f, (pf_ms * 1000.0f) / 50.0f);
    CHECK_CUDA(cudaEventDestroy(ev0));
    CHECK_CUDA(cudaEventDestroy(ev1));
}

}  // namespace

void test_mistral5_gdp_kernels() {
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Mistral 5 GDP CUDA Kernel Parity Suite (%s, sm_%d%d) ===\n",
                prop.name, prop.major, prop.minor);

    run_head_to_update_major_helper_test();
    run_mamba2_gate_before_norm_and_strided_z_test();

    // 1. Single-step decode vs FP64 gold (L=1..16, Nano unclamped & Flash -20.0 clamped)
    const uint32_t dec_lens[] = {1u, 3u, 7u, 16u};
    for (uint32_t L : dec_lens) {
        run_decode_parity_test("Nano-unclamped", GdpParams::nano(), L, 100u + L, true);
        run_decode_parity_test("Flash-clamp-20", GdpParams::flash(), L, 200u + L, true);
    }

    // Verify decay_lower_bound clamp actually activates when g < -20.0 (and Nano unclamped does not clamp).
    {
        GdpParams p_unclamped = GdpParams::nano();
        GdpParams p_clamped = GdpParams::nano();
        p_clamped.has_decay_lower_bound = true;
        p_clamped.decay_lower_bound = -1.0f;  // visibly distinct from unclamped g << -1.0
        RandomFixture fx(p_unclamped, 1u, 1234, true);
        DevBuf<float> d_s1(fx.init_state), d_c1(fx.init_conv_state);
        DevBuf<float> d_s2(fx.init_state), d_c2(fx.init_conv_state);
        DevBuf<float> d_cw(fx.conv_w), d_al(fx.A_log), d_dt(fx.dt_bias), d_nw(fx.o_norm_w);
        DevBuf<float> d_qkv(fx.qkv_gate_raw), d_ab(fx.ab_raw), d_o1(p_unclamped.z_dim()), d_o2(p_clamped.z_dim());
        std::string err;
        CHECK_TRUE(gdp_decode_fused(d_s1.ptr, d_c1.ptr, d_cw.ptr, d_qkv.ptr, d_ab.ptr,
                                    d_ab.ptr + p_unclamped.h_v, d_al.ptr, d_dt.ptr,
                                    d_qkv.ptr + p_unclamped.qkv_channels(), d_nw.ptr, d_o1.ptr,
                                    p_unclamped, 1u, fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                    fx.qkv_gate_stride, p_unclamped.z_dim(), true, nullptr, err),
                   err.c_str());
        CHECK_TRUE(gdp_decode_fused(d_s2.ptr, d_c2.ptr, d_cw.ptr, d_qkv.ptr, d_ab.ptr,
                                    d_ab.ptr + p_clamped.h_v, d_al.ptr, d_dt.ptr,
                                    d_qkv.ptr + p_clamped.qkv_channels(), d_nw.ptr, d_o2.ptr,
                                    p_clamped, 1u, fx.qkv_gate_stride, fx.ab_stride, fx.ab_stride,
                                    fx.qkv_gate_stride, p_clamped.z_dim(), true, nullptr, err),
                   err.c_str());
        CHECK_CUDA(cudaDeviceSynchronize());
        const MaxDiff clamp_diff = compare_f32_vs_f32(d_s1.download(), d_s2.download());
        CHECK_TRUE(clamp_diff.max_abs > 1e-2, "decay_lower_bound clamp did not alter extreme-decay state");
        std::printf("  [decay_lower_bound active check] state_diff=%.3e PASS\n", clamp_diff.max_abs);
    }

    // 2. 2-Pass Chunkwise Block-WY Prefill vs FP64 gold & step-by-step decode
    const uint32_t pf_lens[] = {1u, 2u, 7u, 32u, 65u, 130u};
    for (uint32_t T : pf_lens) {
        run_prefill_vs_decode_parity_test("Nano-H24", GdpParams::nano(), T, 300u + T, true);
    }
    // Exercise Flash (H=40, decay_lower_bound=-20.0) and multi-stripe prefill (max_chunks=4 -> 64 tok/stripe on T=130)
    run_prefill_vs_decode_parity_test("Flash-H40", GdpParams::flash(), 65u, 465u, true);
    run_prefill_vs_decode_parity_test("Nano-H24-multistripe", GdpParams::nano(), 130u, 530u, true, 4u);

    // 3. Wave 4 MTP verify window + zero-snapshot replay commit + snapshot save/restore
    run_mtp_verify_replay_and_snapshot_test();

    // 4. Latency probe on RTX 5060
    run_latency_probe();

    std::printf("=== ALL MISTRAL 5 GDP PARITY TESTS PASSED ===\n");
}

#ifdef EXTENSA_M5_GDP_STANDALONE
int main() {
    test_mistral5_gdp_kernels();
    return 0;
}
#endif
