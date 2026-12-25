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
    std::printf("[PASS] w100_wave2d_small_bw_cpu (router PDL gate: small-BW + PDL v2 only, off switch, R=1/2)\n");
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

}  // namespace extensa::tests
