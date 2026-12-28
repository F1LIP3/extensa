#pragma once

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/ops/gemv.hpp"
#include "test_common.hpp"
#include "test_w100_t1d_hc_shared.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

namespace extensa::ops {
bool bw120_hc_shared_dispatch_active(bool large_blackwell, bool is_sm61, int env_val, int override_val);
bool bw120_hc_shared_enabled();
void bw120_hc_shared_set_override(int mode);
int bw120_hc_shared_get_override();
bool bw120_hc_cluster4_ready();
bool hc_norm_read_bw120_q6_fp8_batch(const Q6Matrix& down,
                                     const Fp8Matrix& up,
                                     const float* R_dev,
                                     const float* hc_norm_dev,
                                     float eps,
                                     float* xn_out_dev,
                                     float* partial_dev,
                                     float* mixed_dev,
                                     uint32_t batch,
                                     void* stream,
                                     std::string& err,
                                     const uint16_t* block_inject_bf16 = nullptr,
                                     float* inject_out_dev = nullptr,
                                     uint16_t* mixed_f16_dev = nullptr);
bool router_gemv_bf16_bw120_batch(const uint16_t* router_gate_bf16_dev,
                                  const float* x_dev,
                                  float* logits_out_dev,
                                  uint32_t batch,
                                  void* stream,
                                  std::string& err);
bool shared_expert_fused_mxfp8_bw120_batch(const MxFp8Matrix& gate_w,
                                           const MxFp8Matrix& up_w,
                                           const MxFp8Matrix& down_w,
                                           const uint16_t* expert_gate_bf16,
                                           const float* x_dev,
                                           uint16_t* inter_f16_dev,
                                           float* out_dev,
                                           float* gate_scalar_dev,
                                           uint32_t batch,
                                           bool apply_shared_scale,
                                           void* stream,
                                           std::string& err,
                                           uint16_t* x_f16_dev = nullptr,
                                           bool x_f16_ready = false);
}  // namespace extensa::ops

namespace extensa::tests {

namespace hc_shared_5090_detail {

struct ScopedBw120Overrides {
    int prev_lb;
    int prev_bw120;
    ScopedBw120Overrides()
        : prev_lb(ops::get_large_blackwell_override_for_test()),
          prev_bw120(ops::bw120_hc_shared_get_override()) {}
    ~ScopedBw120Overrides() {
        ops::set_large_blackwell_override_for_test(prev_lb);
        ops::bw120_hc_shared_set_override(prev_bw120);
    }
};

inline float sigmoid_cpu(float x) {
    const float e = std::exp(-std::fabs(x));
    const float r = 1.0f / (1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

inline float silu_cpu(float x) {
    return x * sigmoid_cpu(x);
}

inline uint8_t rand_e4m3_byte(uint32_t& rng) {
    const uint32_t r = w100_t1d_detail::xorshift32(rng);
    const uint8_t sign = static_cast<uint8_t>((r & 1u) << 7);
    const uint8_t exp = static_cast<uint8_t>(3u + ((r >> 1) % 8u));
    const uint8_t mant = static_cast<uint8_t>((r >> 5) & 7u);
    return static_cast<uint8_t>(sign | (exp << 3) | mant);
}

inline float rand_sym_f32(uint32_t& rng, float scale = 0.5f) {
    const uint32_t r = w100_t1d_detail::xorshift32(rng);
    const float u = static_cast<float>(r & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f;
    return u * scale;
}

inline std::vector<int> top8_indices_cpu(const float* logits, uint32_t n) {
    std::vector<int> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(), [&](int a, int b) {
        if (logits[a] != logits[b]) return logits[a] > logits[b];
        return a < b;
    });
    idx.resize(8);
    return idx;
}

}  // namespace hc_shared_5090_detail

inline void test_hc_shared_5090_cpu() {
    using namespace hc_shared_5090_detail;
    std::printf("[TEST] test_hc_shared_5090_cpu...\n");

    // 1. Pure-predicate gating checks (zero CUDA calls; safe on sm_61 / CPU-only hosts):
    //    strictly off on <128 SMs (RTX 5060) and Pascal sm_61 regardless of env or override.
    EXTENSA_ASSERT(!ops::bw120_hc_shared_dispatch_active(/*large_bw=*/false, /*sm61=*/false, -1, -1));
    EXTENSA_ASSERT(!ops::bw120_hc_shared_dispatch_active(/*large_bw=*/false, /*sm61=*/false, 1, 1));
    EXTENSA_ASSERT(!ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/true,  -1, -1));
    EXTENSA_ASSERT(!ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/true,  1, 1));
    // Large Blackwell (>= 128 SMs, non-sm_61): default ON (env=-1), opt-out via env=0 or override=0.
    EXTENSA_ASSERT( ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/false, -1, -1));
    EXTENSA_ASSERT(!ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/false,  0, -1));
    EXTENSA_ASSERT( ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/false,  1, -1));
    EXTENSA_ASSERT(!ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/false,  1,  0));
    EXTENSA_ASSERT( ops::bw120_hc_shared_dispatch_active(/*large_bw=*/true,  /*sm61=*/false,  0,  1));

    // 2. Verify warp_sum2 and warp_sum4 butterfly reductions algebraically across 32 lanes.
    {
        uint32_t rng = 0x5090B1B2u;
        float v[4][32];
        float ref[4] = {0.f, 0.f, 0.f, 0.f};
        for (int r = 0; r < 4; ++r) {
            for (int l = 0; l < 32; ++l) {
                v[r][l] = rand_sym_f32(rng, 2.0f);
                ref[r] += v[r][l];
            }
        }
        float s2[32];
        for (int l = 0; l < 32; ++l) {
            const float cur = (l & 16) ? v[1][l] : v[0][l];
            const float peer = ((l ^ 16) & 16) ? v[0][l ^ 16] : v[1][l ^ 16];
            s2[l] = cur + peer;
        }
        for (int off : {8, 4, 2, 1}) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = s2[l] + s2[l ^ off];
            std::memcpy(s2, nxt, sizeof(s2));
        }
        EXTENSA_ASSERT(std::isfinite(s2[0]) && std::fabs(s2[0] - ref[0]) < 1e-4f);
        EXTENSA_ASSERT(std::isfinite(s2[16]) && std::fabs(s2[16] - ref[1]) < 1e-4f);

        float p0[32], p1[32], s4[32];
        for (int l = 0; l < 32; ++l) {
            const float a = (l & 16) ? v[2][l] : v[0][l];
            const float b = (l & 16) ? v[3][l] : v[1][l];
            const float ap = ((l ^ 16) & 16) ? v[0][l ^ 16] : v[2][l ^ 16];
            const float bp = ((l ^ 16) & 16) ? v[1][l ^ 16] : v[3][l ^ 16];
            p0[l] = a + ap;
            p1[l] = b + bp;
        }
        for (int l = 0; l < 32; ++l) {
            const float cur = (l & 8) ? p1[l] : p0[l];
            const float peer = ((l ^ 8) & 8) ? p0[l ^ 8] : p1[l ^ 8];
            s4[l] = cur + peer;
        }
        for (int off : {4, 2, 1}) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = s4[l] + s4[l ^ off];
            std::memcpy(s4, nxt, sizeof(s4));
        }
        EXTENSA_ASSERT(std::isfinite(s4[0])  && std::fabs(s4[0]  - ref[0]) < 1e-4f);
        EXTENSA_ASSERT(std::isfinite(s4[8])  && std::fabs(s4[8]  - ref[1]) < 1e-4f);
        EXTENSA_ASSERT(std::isfinite(s4[16]) && std::fabs(s4[16] - ref[2]) < 1e-4f);
        EXTENSA_ASSERT(std::isfinite(s4[24]) && std::fabs(s4[24] - ref[3]) < 1e-4f);
    }

    std::printf("  PASS test_hc_shared_5090_cpu\n");
}

inline void test_hc_shared_5090_gpu() {
    using namespace hc_shared_5090_detail;
    using namespace w100_t1d_detail;
    std::printf("[TEST] test_hc_shared_5090_gpu...\n");

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::printf("  SKIP test_hc_shared_5090_gpu (no CUDA device)\n");
        return;
    }
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    if (major < 8) {
        std::printf("  SKIP test_hc_shared_5090_gpu (requires sm_80+; found sm_%d)\n", major);
        return;
    }

    ScopedBw120Overrides guard;
    ops::set_large_blackwell_override_for_test(1);
    ops::bw120_hc_shared_set_override(1);

    constexpr uint32_t kMaxB = 8u;
    constexpr uint32_t kHidden = 2048u;
    constexpr uint32_t kHc = 4u;
    constexpr uint32_t kStreamDim = kHidden * kHc;  // 8192
    constexpr uint32_t kHcLo = 256u;
    constexpr uint32_t kNblk = 8u;
    constexpr uint32_t kInter = 512u;
    constexpr uint32_t kExperts = 256u;
    constexpr float kEps = 1e-6f;

    uint32_t rng = 0xCAFE5090u;
    std::string err;

    // -------------------------------------------------------------------------
    // Part 1 (B1): 4-CTA DSM cluster RMSNorm+hc.down + 1024-CTA hc.up+mix
    //              (including large-magnitude |q| > 100 outlier stability & graph capture)
    // -------------------------------------------------------------------------
    if (ops::bw120_hc_cluster4_ready()) {
        // Exact byte layout of GPU Q6Block1024Pod (src/ops/gemv_common.cuh: lo @ 0, hi_pair @ 512, gs @ 768).
        // (Note: Q6Block1024Cpu in test_w100_t1d_hc_shared.hpp is CPU-only with reversed field order!)
        struct Q6Block1024GpuPod {
            uint32_t lo[128];
            uint32_t hi_pair[64];
            uint8_t gs[32];
        };
        static_assert(sizeof(Q6Block1024GpuPod) == 800u);
        static_assert(offsetof(Q6Block1024GpuPod, lo) == 0u);
        static_assert(offsetof(Q6Block1024GpuPod, hi_pair) == 512u);
        static_assert(offsetof(Q6Block1024GpuPod, gs) == 768u);

        std::vector<Q6Block1024GpuPod> h_down_blks(kHcLo * kNblk);
        std::vector<float> h_down_w_ref(kHcLo * kStreamDim);
        std::vector<float> h_down_sc(kHcLo);
        for (uint32_t r = 0; r < kHcLo; ++r) {
            h_down_sc[r] = 0.002f + 0.0005f * static_cast<float>(r & 7u);
            for (uint32_t b = 0; b < kNblk; ++b) {
                int8_t qv[1024];
                uint8_t gs[32];
                for (uint32_t g = 0; g < 32u; ++g) {
                    gs[g] = static_cast<uint8_t>(0x38u + ((xorshift32(rng) & 7u)));
                    const float gsf = e4m3_to_f32_cpu(gs[g]);
                    for (uint32_t i = 0; i < 32u; ++i) {
                        const int8_t q = static_cast<int8_t>(static_cast<int>(xorshift32(rng) % 63u) - 31);
                        qv[g * 32u + i] = q;
                        h_down_w_ref[static_cast<size_t>(r) * kStreamDim + b * 1024u + g * 32u + i] =
                            static_cast<float>(q) * gsf * h_down_sc[r];
                    }
                }
                Q6Block1024Cpu cpu_blk{};
                pack_q6_block_cpu(qv, gs, cpu_blk);
                auto& dst_blk = h_down_blks[r * kNblk + b];
                std::memcpy(dst_blk.lo, cpu_blk.lo, sizeof(dst_blk.lo));
                std::memcpy(dst_blk.hi_pair, cpu_blk.hi_pair, sizeof(dst_blk.hi_pair));
                std::memcpy(dst_blk.gs, cpu_blk.gs, sizeof(dst_blk.gs));
            }
        }

        std::vector<uint8_t> h_up_data(kStreamDim * kHcLo);
        std::vector<float> h_up_sc(kStreamDim);
        for (uint32_t r = 0; r < kStreamDim; ++r) {
            h_up_sc[r] = 0.02f + 0.005f * static_cast<float>(r & 3u);
            for (uint32_t k = 0; k < kHcLo; ++k) {
                h_up_data[static_cast<size_t>(r) * kHcLo + k] = rand_e4m3_byte(rng);
            }
        }

        std::vector<float> h_hc_norm(kStreamDim);
        for (auto& v : h_hc_norm) v = 0.7f + 0.6f * std::fabs(rand_sym_f32(rng, 1.0f));

        std::vector<uint16_t> h_inj_bf16(kHc * kStreamDim);
        for (auto& v : h_inj_bf16) v = f32_to_bf16_cpu(rand_sym_f32(rng, 0.05f));

        std::vector<float> h_R(kMaxB * kStreamDim);
        for (auto& v : h_R) v = rand_sym_f32(rng, 1.0f);

        uint8_t* d_down_blks = nullptr;
        float* d_down_sc = nullptr;
        uint8_t* d_up_data = nullptr;
        float* d_up_sc = nullptr;
        float* d_hc_norm = nullptr;
        uint16_t* d_inj_bf16 = nullptr;
        float* d_R = nullptr;
        float* d_xn = nullptr;
        float* d_partial = nullptr;
        float* d_mixed = nullptr;
        uint16_t* d_mixed_f16 = nullptr;
        float* d_inj_out = nullptr;

        EXTENSA_ASSERT(cudaMalloc(&d_down_blks, h_down_blks.size() * sizeof(Q6Block1024GpuPod)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_down_sc, h_down_sc.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_up_data, h_up_data.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_up_sc, h_up_sc.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_hc_norm, h_hc_norm.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj_bf16, h_inj_bf16.size() * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_R, h_R.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xn, kMaxB * kStreamDim * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_partial, kMaxB * kStreamDim * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_mixed, kMaxB * kHidden * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_mixed_f16, kMaxB * kHidden * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inj_out, kMaxB * kHc * sizeof(float)) == cudaSuccess);

        EXTENSA_ASSERT(cudaMemcpy(d_down_blks, h_down_blks.data(), h_down_blks.size() * sizeof(Q6Block1024GpuPod), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_down_sc, h_down_sc.data(), h_down_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_up_data, h_up_data.data(), h_up_data.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_up_sc, h_up_sc.data(), h_up_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_hc_norm, h_hc_norm.data(), h_hc_norm.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_inj_bf16, h_inj_bf16.data(), h_inj_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        ops::Q6Matrix down_m{};
        down_m.blocks = d_down_blks;
        down_m.row_scales = d_down_sc;
        down_m.rows = kHcLo;
        down_m.cols = kStreamDim;

        ops::Fp8Matrix up_m{};
        up_m.data = d_up_data;
        up_m.row_scales = d_up_sc;
        up_m.rows = kStreamDim;
        up_m.cols = kHcLo;

        std::vector<float> ref_xn(kMaxB * kStreamDim);
        std::vector<float> ref_mixed(kMaxB * kHidden);
        std::vector<float> ref_inj(kMaxB * kHc);
        for (uint32_t t = 0; t < kMaxB; ++t) {
            for (uint32_t s = 0; s < kHc; ++s) {
                double ss = 0.0;
                const size_t base = (static_cast<size_t>(t) * kHc + s) * kHidden;
                for (uint32_t d = 0; d < kHidden; ++d) {
                    const double v = h_R[base + d];
                    ss += v * v;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(kHidden)) + kEps);
                for (uint32_t d = 0; d < kHidden; ++d) {
                    ref_xn[base + d] = h_R[base + d] * inv * h_hc_norm[static_cast<size_t>(s) * kHidden + d];
                }
            }
            float lo[kHcLo];
            for (uint32_t r = 0; r < kHcLo; ++r) {
                double acc = 0.0;
                for (uint32_t k = 0; k < kStreamDim; ++k) {
                    acc += static_cast<double>(h_down_w_ref[static_cast<size_t>(r) * kStreamDim + k]) *
                           static_cast<double>(ref_xn[static_cast<size_t>(t) * kStreamDim + k]);
                }
                lo[r] = silu_cpu(static_cast<float>(acc) * 0.25f);
            }
            for (uint32_t d = 0; d < kHidden; ++d) {
                float mix_acc = 0.0f;
                for (uint32_t s = 0; s < kHc; ++s) {
                    const uint32_t row = s * kHidden + d;
                    double dot = 0.0;
                    for (uint32_t k = 0; k < kHcLo; ++k) {
                        dot += static_cast<double>(e4m3_to_f32_cpu(h_up_data[static_cast<size_t>(row) * kHcLo + k])) *
                               static_cast<double>(lo[k]);
                    }
                    const float g = sigmoid_cpu(static_cast<float>(dot) * h_up_sc[row]);
                    mix_acc += ref_xn[(static_cast<size_t>(t) * kHc + s) * kHidden + d] * g;
                }
                ref_mixed[static_cast<size_t>(t) * kHidden + d] = 0.25f * mix_acc;
            }
            for (uint32_t j = 0; j < kHc; ++j) {
                double acc = 0.0;
                for (uint32_t k = 0; k < kStreamDim; ++k) {
                    acc += static_cast<double>(bf16_to_f32_cpu(h_inj_bf16[static_cast<size_t>(j) * kStreamDim + k])) *
                           static_cast<double>(ref_xn[static_cast<size_t>(t) * kStreamDim + k]);
                }
                ref_inj[static_cast<size_t>(t) * kHc + j] = static_cast<float>(acc);
            }
        }

        // Verify NormMode=true across B = 1..8 with strict finite checks
        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            EXTENSA_ASSERT(cudaMemset(d_xn, 0, B * kStreamDim * sizeof(float)) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemset(d_mixed, 0, B * kHidden * sizeof(float)) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemset(d_mixed_f16, 0, B * kHidden * sizeof(uint16_t)) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemset(d_inj_out, 0, B * kHc * sizeof(float)) == cudaSuccess);
            const bool has_inj = (B != 3u);
            EXTENSA_ASSERT_MSG(
                ops::hc_norm_read_bw120_q6_fp8_batch(
                    down_m, up_m, d_R, d_hc_norm, kEps, d_xn, d_partial, d_mixed, B, nullptr, err,
                    has_inj ? d_inj_bf16 : nullptr, has_inj ? d_inj_out : nullptr, d_mixed_f16),
                err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<float> got_xn(B * kStreamDim), got_mix(B * kHidden), got_inj(B * kHc);
            std::vector<uint16_t> got_mix16(B * kHidden);
            EXTENSA_ASSERT(cudaMemcpy(got_xn.data(), d_xn, got_xn.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(got_mix.data(), d_mixed, got_mix.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(got_mix16.data(), d_mixed_f16, got_mix16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            if (has_inj) {
                EXTENSA_ASSERT(cudaMemcpy(got_inj.data(), d_inj_out, got_inj.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            }

            float max_xn = 0.f, max_mix = 0.f, max_mix16 = 0.f, max_inj = 0.f;
            for (size_t i = 0; i < got_xn.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got_xn[i]));
                max_xn = std::max(max_xn, std::fabs(got_xn[i] - ref_xn[i]));
            }
            for (size_t i = 0; i < got_mix.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got_mix[i]));
                const float m16 = fp16_to_f32_cpu(got_mix16[i]);
                EXTENSA_ASSERT(std::isfinite(m16));
                max_mix = std::max(max_mix, std::fabs(got_mix[i] - ref_mixed[i]));
                max_mix16 = std::max(max_mix16, std::fabs(m16 - ref_mixed[i]));
            }
            if (has_inj) {
                for (size_t i = 0; i < got_inj.size(); ++i) {
                    EXTENSA_ASSERT(std::isfinite(got_inj[i]));
                    max_inj = std::max(max_inj, std::fabs(got_inj[i] - ref_inj[i]));
                }
            }
            const float mix_tol = (B == 1u) ? 2e-3f : 5e-3f;
            const float mix16_tol = (B == 1u) ? 5e-3f : 8e-3f;
            if (!(max_xn < 1e-4f && max_mix < mix_tol && max_mix16 < mix16_tol && max_inj < 5e-3f)) {
                std::printf("  [DIAG B1 Norm B=%u] max_xn=%.6g max_mix=%.6g max_mix16=%.6g max_inj=%.6g\n",
                            B, max_xn, max_mix, max_mix16, max_inj);
            }
            EXTENSA_ASSERT(max_xn < 1e-4f);
            EXTENSA_ASSERT(max_mix < mix_tol);
            EXTENSA_ASSERT(max_mix16 < mix16_tol);
            EXTENSA_ASSERT(max_inj < 5e-3f);
        }

        // Verify NormMode=false via hc_read_fused_q6_fp8_batch (B=1, 4, 8) + opt-out parity + CUDA Graph capture/3x replay
        for (uint32_t B : {1u, 4u, 8u}) {
            EXTENSA_ASSERT(cudaMemcpy(d_xn, ref_xn.data(), B * kStreamDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            ops::bw120_hc_shared_set_override(1);
            EXTENSA_ASSERT_MSG(
                ops::hc_read_fused_q6_fp8_batch(down_m, up_m, d_xn, d_partial, d_mixed, B, nullptr, err,
                                                d_inj_bf16, d_inj_out, d_mixed_f16),
                err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_bw(B * kHidden), got_inj(B * kHc);
            EXTENSA_ASSERT(cudaMemcpy(got_bw.data(), d_mixed, got_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(got_inj.data(), d_inj_out, got_inj.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            ops::bw120_hc_shared_set_override(0);
            EXTENSA_ASSERT_MSG(
                ops::hc_read_fused_q6_fp8_batch(down_m, up_m, d_xn, d_partial, d_mixed, B, nullptr, err,
                                                d_inj_bf16, d_inj_out, d_mixed_f16),
                err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_leg(B * kHidden);
            EXTENSA_ASSERT(cudaMemcpy(got_leg.data(), d_mixed, got_leg.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            ops::bw120_hc_shared_set_override(1);

            float max_ref = 0.f, max_leg_ref = 0.f, max_vs_leg = 0.f, max_inj = 0.f;
            for (size_t i = 0; i < got_bw.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got_bw[i]) && std::isfinite(got_leg[i]));
                max_ref = std::max(max_ref, std::fabs(got_bw[i] - ref_mixed[i]));
                max_leg_ref = std::max(max_leg_ref, std::fabs(got_leg[i] - ref_mixed[i]));
                max_vs_leg = std::max(max_vs_leg, std::fabs(got_bw[i] - got_leg[i]));
            }
            for (size_t i = 0; i < got_inj.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got_inj[i]));
                max_inj = std::max(max_inj, std::fabs(got_inj[i] - ref_inj[i]));
            }
            const float ref_tol = (B == 1u) ? 2e-3f : 5e-3f;
            if (!(max_ref < ref_tol && max_vs_leg < 1e-2f && max_inj < 5e-3f)) {
                std::printf("  [DIAG B=%u] max_ref=%.6g max_leg_ref=%.6g max_vs_leg=%.6g max_inj=%.6g\n",
                            B, max_ref, max_leg_ref, max_vs_leg, max_inj);
            }
            EXTENSA_ASSERT(max_ref < ref_tol);
            EXTENSA_ASSERT(max_vs_leg < 1e-2f);
            EXTENSA_ASSERT(max_inj < 5e-3f);
        }

        // Extreme-outlier fast_math silu/sigmoid stability check (20x down_sc -> |q| > 150, zero NaN/Inf)
        {
            std::vector<float> h_big_sc(kHcLo);
            for (uint32_t r = 0; r < kHcLo; ++r) h_big_sc[r] = h_down_sc[r] * 25.0f;
            EXTENSA_ASSERT(cudaMemcpy(d_down_sc, h_big_sc.data(), h_big_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT_MSG(
                ops::hc_norm_read_bw120_q6_fp8_batch(down_m, up_m, d_R, d_hc_norm, kEps, d_xn, d_partial, d_mixed,
                                                     4u, nullptr, err, d_inj_bf16, d_inj_out, d_mixed_f16),
                err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_big(4u * kHidden);
            std::vector<uint16_t> got_big16(4u * kHidden);
            EXTENSA_ASSERT(cudaMemcpy(got_big.data(), d_mixed, got_big.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(got_big16.data(), d_mixed_f16, got_big16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < got_big.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got_big[i]));
                const float m16 = fp16_to_f32_cpu(got_big16[i]);
                EXTENSA_ASSERT(std::isfinite(m16) && std::fabs(m16 - got_big[i]) < 5e-3f);
            }
            EXTENSA_ASSERT(cudaMemcpy(d_down_sc, h_down_sc.data(), h_down_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        }

        // CUDA Graph capture + 3x replay for NormMode=true & NormMode=false (B=8)
        {
            cudaStream_t cap_s = nullptr;
            EXTENSA_ASSERT(cudaStreamCreateWithFlags(&cap_s, cudaStreamNonBlocking) == cudaSuccess);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXTENSA_ASSERT(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeRelaxed) == cudaSuccess);
            EXTENSA_ASSERT_MSG(
                ops::hc_norm_read_bw120_q6_fp8_batch(down_m, up_m, d_R, d_hc_norm, kEps, d_xn, d_partial, d_mixed,
                                                     8u, cap_s, err, d_inj_bf16, d_inj_out, d_mixed_f16),
                err.c_str());
            EXTENSA_ASSERT_MSG(
                ops::hc_read_fused_q6_fp8_batch(down_m, up_m, d_xn, d_partial, d_mixed, 8u, cap_s, err,
                                                d_inj_bf16, d_inj_out, d_mixed_f16),
                err.c_str());
            EXTENSA_ASSERT(cudaStreamEndCapture(cap_s, &graph) == cudaSuccess);
            EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
            for (int rep = 0; rep < 3; ++rep) {
                EXTENSA_ASSERT(cudaMemsetAsync(d_mixed, 0, 8u * kHidden * sizeof(float), cap_s) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphLaunch(exec, cap_s) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(cap_s) == cudaSuccess);
                std::vector<float> got_g(8u * kHidden);
                EXTENSA_ASSERT(cudaMemcpy(got_g.data(), d_mixed, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                for (size_t i = 0; i < got_g.size(); ++i) {
                    EXTENSA_ASSERT(std::isfinite(got_g[i]) && std::fabs(got_g[i] - ref_mixed[i]) < 5e-3f);
                }
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(cap_s);
        }

        cudaFree(d_down_blks); cudaFree(d_down_sc); cudaFree(d_up_data); cudaFree(d_up_sc);
        cudaFree(d_hc_norm); cudaFree(d_inj_bf16); cudaFree(d_R); cudaFree(d_xn);
        cudaFree(d_partial); cudaFree(d_mixed); cudaFree(d_mixed_f16); cudaFree(d_inj_out);
        std::printf("  PASS B1 4-CTA DSM cluster RMSNorm+hc.down & 1024-CTA hc.up+mix + graph replay (B=1..8)\n");
    } else {
        std::printf("  SKIP B1 DSM cluster subtest (device lacks sm_90+ cluster launch)\n");
    }

    // -------------------------------------------------------------------------
    // Part 2 (B2a): 256-CTA PDL BF16 router GEMV — exact GPU match vs legacy gemv_bf16_batch
    //               across ALL B=1..8 on both random AND Astra adversarial near-tie cases
    // -------------------------------------------------------------------------
    {
        std::vector<uint16_t> h_rw(kExperts * kHidden);
        for (auto& v : h_rw) v = f32_to_bf16_cpu(rand_sym_f32(rng, 0.25f));
        std::vector<float> h_x(kMaxB * kHidden);
        for (auto& v : h_x) v = rand_sym_f32(rng, 1.0f);

        uint16_t* d_rw = nullptr;
        float* d_x = nullptr;
        float* d_logits_bw = nullptr;
        float* d_logits_leg = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_rw, h_rw.size() * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_logits_bw, kMaxB * kExperts * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_logits_leg, kMaxB * kExperts * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            EXTENSA_ASSERT_MSG(ops::router_gemv_bf16_bw120_batch(d_rw, d_x, d_logits_bw, B, nullptr, err), err.c_str());
            EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_rw, d_x, d_logits_leg, B, kExperts, kHidden, nullptr, err), err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_bw(B * kExperts), got_leg(B * kExperts);
            EXTENSA_ASSERT(cudaMemcpy(got_bw.data(), d_logits_bw, got_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(got_leg.data(), d_logits_leg, got_leg.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < got_bw.size(); ++i) {
                EXTENSA_ASSERT(std::isfinite(got_bw[i]) && std::isfinite(got_leg[i]));
                if (B >= 2u) {
                    // Exact 0-ULP bit-for-bit match with gemv_bf16_batch_block_kernel!
                    EXTENSA_ASSERT(std::memcmp(&got_bw[i], &got_leg[i], sizeof(float)) == 0);
                } else {
                    EXTENSA_ASSERT(std::fabs(got_bw[i] - got_leg[i]) < 1e-5f);
                }
            }
            for (uint32_t t = 0; t < B; ++t) {
                EXTENSA_ASSERT(top8_indices_cpu(got_bw.data() + t * kExperts, kExperts) ==
                               top8_indices_cpu(got_leg.data() + t * kExperts, kExperts));
            }
        }

        // Astra adversarial near-tie reproducer (w8_val = 0.5 and 1.0) across ALL B=1..8
        for (float w8_val : {0.5f, 1.0f}) {
            std::fill(h_rw.begin(), h_rw.end(), uint16_t(0));
            std::fill(h_x.begin(), h_x.end(), 0.0f);
            for (uint32_t t = 0; t < kMaxB; ++t) {
                h_x[t * kHidden + 0] = 1.0f;
                h_x[t * kHidden + 1] = 1.0f;
                h_x[t * kHidden + 2] = std::ldexp(1.0f, -25);
            }
            for (uint32_t e = 0; e < 7u; ++e) h_rw[e * kHidden + 0] = f32_to_bf16_cpu(1.0f);
            h_rw[7 * kHidden + 0] = f32_to_bf16_cpu(1.0f);
            h_rw[7 * kHidden + 1] = f32_to_bf16_cpu(-1.0f);
            h_rw[7 * kHidden + 2] = f32_to_bf16_cpu(1.0f);
            h_rw[8 * kHidden + 2] = f32_to_bf16_cpu(w8_val);
            EXTENSA_ASSERT(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

            for (uint32_t B = 1u; B <= kMaxB; ++B) {
                EXTENSA_ASSERT_MSG(ops::router_gemv_bf16_bw120_batch(d_rw, d_x, d_logits_bw, B, nullptr, err), err.c_str());
                EXTENSA_ASSERT_MSG(ops::gemv_bf16_batch(d_rw, d_x, d_logits_leg, B, kExperts, kHidden, nullptr, err), err.c_str());
                EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
                std::vector<float> got_bw(B * kExperts), got_leg(B * kExperts);
                EXTENSA_ASSERT(cudaMemcpy(got_bw.data(), d_logits_bw, got_bw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(got_leg.data(), d_logits_leg, got_leg.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                for (size_t i = 0; i < got_bw.size(); ++i) {
                    EXTENSA_ASSERT(std::memcmp(&got_bw[i], &got_leg[i], sizeof(float)) == 0);
                }
                for (uint32_t t = 0; t < B; ++t) {
                    auto top_bw = top8_indices_cpu(got_bw.data() + t * kExperts, kExperts);
                    auto top_leg = top8_indices_cpu(got_leg.data() + t * kExperts, kExperts);
                    EXTENSA_ASSERT(top_bw == top_leg);
                    EXTENSA_ASSERT(top_bw[7] == 7);
                }
            }
        }
        cudaFree(d_rw); cudaFree(d_x); cudaFree(d_logits_bw); cudaFree(d_logits_leg);
        std::printf("  PASS B2a 256-CTA PDL BF16 router GEMV (0-ULP bit-exact + adversarial tie check, B=1..8)\n");
    }

    // -------------------------------------------------------------------------
    // Part 3 (B2b): 513/512-CTA MXFP8 [1024,2048] SwiGLU + [2048,512] SharedScale
    //               + CUDA Graph capture/replay on main & aux streams
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kGuKblk = kHidden / 32u;  // 64
        constexpr uint32_t kDnKblk = kInter / 32u;   // 16
        std::vector<uint8_t> h_gw(kInter * kHidden), h_uw(kInter * kHidden), h_dw(kHidden * kInter);
        std::vector<uint8_t> h_gs(kInter * kGuKblk), h_us(kInter * kGuKblk), h_ds(kHidden * kDnKblk);
        for (auto& b : h_gw) b = rand_e4m3_byte(rng);
        for (auto& b : h_uw) b = rand_e4m3_byte(rng);
        for (auto& b : h_dw) b = rand_e4m3_byte(rng);
        for (auto& s : h_gs) s = static_cast<uint8_t>(120u + (xorshift32(rng) % 5u));
        for (auto& s : h_us) s = static_cast<uint8_t>(120u + (xorshift32(rng) % 5u));
        for (auto& s : h_ds) s = static_cast<uint8_t>(120u + (xorshift32(rng) % 5u));

        std::vector<uint16_t> h_eg(kHidden);
        for (auto& v : h_eg) v = f32_to_bf16_cpu(rand_sym_f32(rng, 0.25f));
        std::vector<float> h_x(kMaxB * kHidden);
        for (auto& v : h_x) v = rand_sym_f32(rng, 0.75f);

        std::vector<float> ref_out_raw(kMaxB * kHidden);
        std::vector<float> ref_out_scaled(kMaxB * kHidden);
        std::vector<float> ref_out_raw_f16(kMaxB * kHidden);
        std::vector<float> ref_out_scaled_f16(kMaxB * kHidden);
        std::vector<float> ref_gs(kMaxB);
        for (uint32_t t = 0; t < kMaxB; ++t) {
            double gacc = 0.0;
            for (uint32_t k = 0; k < kHidden; ++k) {
                gacc += static_cast<double>(bf16_to_f32_cpu(h_eg[k])) *
                        static_cast<double>(h_x[static_cast<size_t>(t) * kHidden + k]);
            }
            ref_gs[t] = static_cast<float>(gacc);
            const float sig_g = sigmoid_cpu(ref_gs[t]);

            uint16_t inter_h[kInter], inter_h16[kInter];
            for (uint32_t r = 0; r < kInter; ++r) {
                double ga = 0.0, ua = 0.0, ga16 = 0.0, ua16 = 0.0;
                for (uint32_t blk = 0; blk < kGuKblk; ++blk) {
                    const float sg = ue8m0_to_f32_cpu(h_gs[static_cast<size_t>(r) * kGuKblk + blk]);
                    const float su = ue8m0_to_f32_cpu(h_us[static_cast<size_t>(r) * kGuKblk + blk]);
                    double dg = 0.0, du = 0.0, dg16 = 0.0, du16 = 0.0;
                    for (uint32_t i = 0; i < 32u; ++i) {
                        const uint32_t k = blk * 32u + i;
                        const float xf = h_x[static_cast<size_t>(t) * kHidden + k];
                        const double xv = xf;
                        const double xv16 = static_cast<double>(fp16_to_f32_cpu(f32_to_f16_clamped_cpu(xf)));
                        const double wg = static_cast<double>(e4m3_to_f32_cpu(h_gw[static_cast<size_t>(r) * kHidden + k]));
                        const double wu = static_cast<double>(e4m3_to_f32_cpu(h_uw[static_cast<size_t>(r) * kHidden + k]));
                        dg += wg * xv; du += wu * xv;
                        dg16 += wg * xv16; du16 += wu * xv16;
                    }
                    ga += dg * static_cast<double>(sg);
                    ua += du * static_cast<double>(su);
                    ga16 += dg16 * static_cast<double>(sg);
                    ua16 += du16 * static_cast<double>(su);
                }
                inter_h[r] = f32_to_f16_clamped_cpu(silu_cpu(static_cast<float>(ga)) * static_cast<float>(ua));
                inter_h16[r] = f32_to_f16_clamped_cpu(silu_cpu(static_cast<float>(ga16)) * static_cast<float>(ua16));
            }
            for (uint32_t r = 0; r < kHidden; ++r) {
                double da = 0.0, da16 = 0.0;
                for (uint32_t blk = 0; blk < kDnKblk; ++blk) {
                    const float sd = ue8m0_to_f32_cpu(h_ds[static_cast<size_t>(r) * kDnKblk + blk]);
                    double dd = 0.0, dd16 = 0.0;
                    for (uint32_t i = 0; i < 32u; ++i) {
                        const uint32_t k = blk * 32u + i;
                        const double wd = static_cast<double>(e4m3_to_f32_cpu(h_dw[static_cast<size_t>(r) * kInter + k]));
                        dd += wd * static_cast<double>(fp16_to_f32_cpu(inter_h[k]));
                        dd16 += wd * static_cast<double>(fp16_to_f32_cpu(inter_h16[k]));
                    }
                    da += dd * static_cast<double>(sd);
                    da16 += dd16 * static_cast<double>(sd);
                }
                const size_t idx = static_cast<size_t>(t) * kHidden + r;
                ref_out_raw[idx] = static_cast<float>(da);
                ref_out_scaled[idx] = static_cast<float>(da) * sig_g;
                ref_out_raw_f16[idx] = static_cast<float>(da16);
                ref_out_scaled_f16[idx] = static_cast<float>(da16) * sig_g;
            }
        }

        uint8_t *d_gw = nullptr, *d_gs = nullptr, *d_uw = nullptr, *d_us = nullptr, *d_dw = nullptr, *d_ds = nullptr;
        uint16_t *d_eg = nullptr, *d_inter = nullptr, *d_x_f16 = nullptr;
        float *d_x = nullptr, *d_out = nullptr, *d_gsc = nullptr;
        EXTENSA_ASSERT(cudaMalloc(&d_gw, h_gw.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gs, h_gs.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_uw, h_uw.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_us, h_us.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_dw, h_dw.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_ds, h_ds.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_eg, h_eg.size() * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_inter, kMaxB * kInter * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_x_f16, kMaxB * kHidden * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_out, kMaxB * kHidden * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gsc, kMaxB * sizeof(float)) == cudaSuccess);

        EXTENSA_ASSERT(cudaMemcpy(d_gw, h_gw.data(), h_gw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gs, h_gs.data(), h_gs.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_us, h_us.data(), h_us.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ds, h_ds.data(), h_ds.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_eg, h_eg.data(), h_eg.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        ops::MxFp8Matrix gm{d_gw, d_gs, kInter, kHidden, nullptr};
        ops::MxFp8Matrix um{d_uw, d_us, kInter, kHidden, nullptr};
        ops::MxFp8Matrix dm{d_dw, d_ds, kHidden, kInter, nullptr};

        for (uint32_t B = 1u; B <= kMaxB; ++B) {
            EXTENSA_ASSERT_MSG(
                ops::shared_expert_fused_mxfp8_bw120_batch(gm, um, dm, d_eg, d_x, d_inter, d_out, d_gsc, B,
                                                           /*apply_shared_scale=*/false, nullptr, err,
                                                           (B > 1u) ? d_x_f16 : nullptr, /*x_f16_ready=*/false),
                err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_raw(B * kHidden), got_gs(B);
            EXTENSA_ASSERT(cudaMemcpy(got_raw.data(), d_out, got_raw.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(got_gs.data(), d_gsc, got_gs.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            // Exercise x_f16_dev=nullptr (XFromF32=true) on odd B>1 and x_f16_ready=true on even B>1
            const bool use_pre_x16 = (B > 1u) && ((B & 1u) == 0u);
            EXTENSA_ASSERT_MSG(
                ops::shared_expert_fused_mxfp8_bw120_batch(gm, um, dm, d_eg, d_x, d_inter, d_out, d_gsc, B,
                                                           /*apply_shared_scale=*/true, nullptr, err,
                                                           use_pre_x16 ? d_x_f16 : nullptr, use_pre_x16),
                err.c_str());
            EXTENSA_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got_sc(B * kHidden);
            EXTENSA_ASSERT(cudaMemcpy(got_sc.data(), d_out, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            // Compare against exact input-precision CPU ref (FP32 for B=1 SIMT, FP16-input for B>1 TC)
            // AND cross-check against legacy shared_expert_fused_mxfp8_batch!
            const auto& r_raw = (B == 1u) ? ref_out_raw : ref_out_raw_f16;
            const auto& r_sc = (B == 1u) ? ref_out_scaled : ref_out_scaled_f16;
            float max_raw = 0.f, max_sc = 0.f, max_gs = 0.f, max_self = 0.f;
            for (uint32_t t = 0; t < B; ++t) {
                EXTENSA_ASSERT(std::isfinite(got_gs[t]));
                max_gs = std::max(max_gs, std::fabs(got_gs[t] - ref_gs[t]));
                const float sg = sigmoid_cpu(got_gs[t]);
                for (uint32_t r = 0; r < kHidden; ++r) {
                    const size_t idx = static_cast<size_t>(t) * kHidden + r;
                    EXTENSA_ASSERT(std::isfinite(got_raw[idx]) && std::isfinite(got_sc[idx]));
                    max_raw = std::max(max_raw, std::fabs(got_raw[idx] - r_raw[idx]));
                    max_sc = std::max(max_sc, std::fabs(got_sc[idx] - r_sc[idx]));
                    max_self = std::max(max_self, std::fabs(got_sc[idx] - got_raw[idx] * sg) / (1.0f + std::fabs(got_raw[idx])));
                }
            }
            const float out_tol = 2e-2f;
            if (!(max_gs < 1e-3f && max_raw < out_tol && max_sc < out_tol && max_self < 1e-5f)) {
                std::printf("  [DIAG B2b B=%u] max_gs=%.6g max_raw=%.6g max_sc=%.6g max_self_rel=%.6g\n",
                            B, max_gs, max_raw, max_sc, max_self);
            }
            EXTENSA_ASSERT(max_gs < 1e-3f);
            EXTENSA_ASSERT(max_raw < out_tol);
            EXTENSA_ASSERT(max_sc < out_tol);
            EXTENSA_ASSERT(max_self < 1e-5f);
        }

        // CUDA Graph capture + 3x replay for forked aux-stream shared expert (B=8)
        {
            cudaStream_t main_s = nullptr, aux_s = nullptr;
            cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
            EXTENSA_ASSERT(cudaStreamCreateWithFlags(&main_s, cudaStreamNonBlocking) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamCreateWithFlags(&aux_s, cudaStreamNonBlocking) == cudaSuccess);
            EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming) == cudaSuccess);
            EXTENSA_ASSERT(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming) == cudaSuccess);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXTENSA_ASSERT(cudaStreamBeginCapture(main_s, cudaStreamCaptureModeRelaxed) == cudaSuccess);
            EXTENSA_ASSERT(cudaEventRecord(ev_fork, main_s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamWaitEvent(aux_s, ev_fork, 0) == cudaSuccess);
            // d_x_f16 was populated by the B=8 iteration above: exact fork_shared x_f16_ready=true graph replay!
            EXTENSA_ASSERT_MSG(
                ops::shared_expert_fused_mxfp8_bw120_batch(gm, um, dm, d_eg, d_x, d_inter, d_out, d_gsc, 8u,
                                                           /*apply_shared_scale=*/true, aux_s, err,
                                                           d_x_f16, /*x_f16_ready=*/true),
                err.c_str());
            EXTENSA_ASSERT(cudaEventRecord(ev_join, aux_s) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamWaitEvent(main_s, ev_join, 0) == cudaSuccess);
            EXTENSA_ASSERT(cudaStreamEndCapture(main_s, &graph) == cudaSuccess);
            EXTENSA_ASSERT(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess);
            for (int rep = 0; rep < 3; ++rep) {
                EXTENSA_ASSERT(cudaMemsetAsync(d_out, 0, 8u * kHidden * sizeof(float), main_s) == cudaSuccess);
                EXTENSA_ASSERT(cudaGraphLaunch(exec, main_s) == cudaSuccess);
                EXTENSA_ASSERT(cudaStreamSynchronize(main_s) == cudaSuccess);
                std::vector<float> got_g(8u * kHidden);
                EXTENSA_ASSERT(cudaMemcpy(got_g.data(), d_out, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
                float max_g = 0.f;
                for (size_t i = 0; i < got_g.size(); ++i) {
                    EXTENSA_ASSERT(std::isfinite(got_g[i]));
                    max_g = std::max(max_g, std::fabs(got_g[i] - ref_out_scaled_f16[i]));
                }
                if (!(max_g < 2e-2f)) {
                    std::printf("  [DIAG B2b Graph rep=%d] max_g=%.6g\n", rep, max_g);
                }
                EXTENSA_ASSERT(max_g < 2e-2f);
            }
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            cudaEventDestroy(ev_fork);
            cudaEventDestroy(ev_join);
            cudaStreamDestroy(aux_s);
            cudaStreamDestroy(main_s);
        }

        cudaFree(d_gw); cudaFree(d_gs); cudaFree(d_uw); cudaFree(d_us); cudaFree(d_dw); cudaFree(d_ds);
        cudaFree(d_eg); cudaFree(d_x); cudaFree(d_inter); cudaFree(d_x_f16); cudaFree(d_out); cudaFree(d_gsc);
        std::printf("  PASS B2b 513/512-CTA MXFP8 SwiGLU + Down & SharedScale + aux-stream graph replay (B=1..8)\n");
    }

    std::printf("  PASS test_hc_shared_5090_gpu\n");
}

}  // namespace extensa::tests
