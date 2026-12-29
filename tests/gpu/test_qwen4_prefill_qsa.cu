#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "../support/device_buffer.hpp"
#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/qwen4_moe/gdn_prefill_schur.cuh"
#include "extensa/models/qwen4_moe/ops.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace extensa::tests {

namespace prefill_qsa_detail {

struct ErrStats {
    double max_abs{0.0};
    double rel_l2{0.0};
    double cosine{1.0};
};

inline ErrStats compare_f32(const std::vector<float>& ref, const std::vector<float>& got) {
    EXTENSA_ASSERT(ref.size() == got.size());
    double max_abs = 0.0;
    double num = 0.0;
    double den_r = 0.0;
    double den_g = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double g = got[i];
        const double d = std::fabs(r - g);
        if (d > max_abs) max_abs = d;
        num += d * d;
        den_r += r * r;
        den_g += g * g;
        dot += r * g;
    }
    ErrStats st{};
    st.max_abs = max_abs;
    st.rel_l2 = (den_r > 0.0) ? std::sqrt(num / den_r) : 0.0;
    st.cosine = (den_r > 0.0 && den_g > 0.0) ? (dot / std::sqrt(den_r * den_g)) : 1.0;
    return st;
}

template <typename Fn>
inline float time_cuda_ms(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    EXTENSA_ASSERT(cudaEventCreate(&ev0) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventCreate(&ev1) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventRecord(ev0, stream) == cudaSuccess);
    for (int i = 0; i < iters; ++i) fn();
    EXTENSA_ASSERT(cudaEventRecord(ev1, stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaEventSynchronize(ev1) == cudaSuccess);
    float ms = 0.0f;
    EXTENSA_ASSERT(cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
    (void) cudaEventDestroy(ev0);
    (void) cudaEventDestroy(ev1);
    return ms / static_cast<float>(iters);
}

// -----------------------------------------------------------------------------------------------
// 1. Test Fused 12-Bit Radix Indexer: exact parity (ties, all-eq, unaligned stride, L=8400) + bench
// -----------------------------------------------------------------------------------------------
inline void test_fused_radix12_indexer(cudaStream_t stream) {
    namespace K = extensa::models::qwen4_moe::kernels;
    std::string err;

    // 1a. Edge-case + L=8400 exact index parity test (compact_blocks=true and false)
    const int32_t kBudget = 2048;
    const int32_t kBasePos = 7888;       // L = 7888 + 512 = 8400 -> n_blocks = 1972..2100
    const uint32_t kBatch = 512u;
    const uint32_t kStride = 2115u;      // intentionally NOT a multiple of 4 to stress alignment!

    std::vector<float> h_scores(static_cast<size_t>(kBatch) * kStride, 0.0f);
    extensa::tests::Xorshift64 rng(0x123456789abcdef0ull);
    for (uint32_t t = 0; t < kBatch; ++t) {
        const uint32_t seq_len = static_cast<uint32_t>(kBasePos + static_cast<int32_t>(t) + 1);
        const uint32_t nb = seq_len >> 2;
        float* row = h_scores.data() + static_cast<size_t>(t) * kStride;
        if (t == 0u) {
            // All-equal scores (stress exact tie-breaking!)
            for (uint32_t b = 0; b < nb; ++b) row[b] = -3.25f;
        } else if (t == 1u) {
            // Heavy partial ties across positive & negative floats
            for (uint32_t b = 0; b < nb; ++b) row[b] = static_cast<float>((static_cast<int>(b % 17u) - 8)) * 0.5f;
        } else if (t == 2u) {
            // Strictly descending with near-equal mantissa bits (stress 10-bit refinement passes!)
            for (uint32_t b = 0; b < nb; ++b) row[b] = 1.0f + static_cast<float>(b) * 1e-6f;
        } else {
            // Realistic peaked scores with occasional negatives
            for (uint32_t b = 0; b < nb; ++b) row[b] = rng.uniform(-5.0f, 15.0f);
        }
    }

    const size_t sc_bytes = h_scores.size() * sizeof(float);
    const size_t full_bytes = static_cast<size_t>(kBatch) * kBudget * sizeof(int32_t);
    const extensa::tests::DeviceBuffer<float> d_scores_buffer(sc_bytes / sizeof(float));
    auto* const d_scores = d_scores_buffer.get();
    const extensa::tests::DeviceBuffer<int32_t> d_out_v1_buffer(full_bytes / sizeof(int32_t));
    auto* const d_out_v1 = d_out_v1_buffer.get();
    const extensa::tests::DeviceBuffer<int32_t> d_out_v2_buffer(full_bytes / sizeof(int32_t));
    auto* const d_out_v2 = d_out_v2_buffer.get();
    EXTENSA_ASSERT(cudaMemcpy(d_scores, h_scores.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    for (int compact = 0; compact < 2; ++compact) {
        const bool is_compact = (compact == 1);
        const uint32_t out_stride = is_compact ? (static_cast<uint32_t>(kBudget) >> 2)
                                               : static_cast<uint32_t>(kBudget);
        const size_t out_elems = static_cast<size_t>(kBatch) * out_stride;
        EXTENSA_ASSERT(cudaMemset(d_out_v1, 0xCC, out_elems * sizeof(int32_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_out_v2, 0xDD, out_elems * sizeof(int32_t)) == cudaSuccess);

        EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_v1, kBasePos, 0u, kBatch,
                                                           kBudget, 0u, is_compact, false, nullptr, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(d_scores, kStride, d_out_v2, kBasePos, kBatch,
                                                       kBudget, is_compact, stream, err),
                           err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<int32_t> h1(out_elems), h2(out_elems);
        EXTENSA_ASSERT(cudaMemcpy(h1.data(), d_out_v1, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h2.data(), d_out_v2, out_elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        size_t mismatches = 0;
        for (uint32_t t = 0; t < kBatch; ++t) {
            const uint32_t sl = static_cast<uint32_t>(kBasePos + static_cast<int32_t>(t) + 1);
            const uint32_t tail = sl & 3u;
            const uint32_t need = (static_cast<uint32_t>(kBudget) - tail) >> 2;
            const uint32_t check_n = is_compact ? need : ((need << 2) + tail);
            for (uint32_t i = 0; i < check_n; ++i) {
                const int32_t a = h1[static_cast<size_t>(t) * out_stride + i];
                const int32_t b = h2[static_cast<size_t>(t) * out_stride + i];
                if (a != b) {
                    if (mismatches < 5) {
                        std::printf("  [FAIL radix12 compact=%d] t=%u i=%u ref=%d got=%d\n",
                                    compact, t, i, a, b);
                    }
                    ++mismatches;
                }
            }
        }
        EXTENSA_ASSERT(mismatches == 0);
    }

    // 1b. Micro-timing across L=8400 (13 sparse super-tiles of 512 x 10 QSA layers, aligned stride=2112)
    const uint32_t kAlignedStride = 2112u;
    const float t_old_ms = time_cuda_ms(stream, 5, 20, [&]() {
        for (int s = 0; s < 13; ++s) {
            const int32_t bp = 2048 + s * 512;
            const uint32_t b = (bp + 512 <= 8400) ? 512u : static_cast<uint32_t>(8400 - bp);
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kAlignedStride, d_out_v1, bp, 0u, b,
                                                               kBudget, 0u, true, false, nullptr, stream, err),
                               err.c_str());
        }
    }) * 10.0f;  // 10 QSA layers

    const float t_new_ms = time_cuda_ms(stream, 5, 20, [&]() {
        for (int s = 0; s < 13; ++s) {
            const int32_t bp = 2048 + s * 512;
            const uint32_t b = (bp + 512 <= 8400) ? 512u : static_cast<uint32_t>(8400 - bp);
            EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(d_scores, kAlignedStride, d_out_v2, bp, b,
                                                           kBudget, true, stream, err),
                               err.c_str());
        }
    }) * 10.0f;

    std::printf("[PASS] radix12_fused_indexer (L=8400, B=512, compact=0/1, ties/all-eq/unaligned: 100%% BIT-EXACT; "
                "10L 8.4K: %.2f ms -> %.2f ms [%.2fx])\n",
                t_old_ms, t_new_ms, t_old_ms / std::max(1e-4f, t_new_ms));

}

// -----------------------------------------------------------------------------------------------
// Test compact vs expanded Sparse QSA Prefill @ L=8400
// -----------------------------------------------------------------------------------------------
inline void test_qsa_merge16_and_4q_bn64(cudaStream_t stream) {
    namespace K = extensa::models::qwen4_moe::kernels;
    std::string err;

    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kDim = 256u;
    constexpr uint32_t kRot = 64u;
    constexpr int32_t kBudget = 2048;
    constexpr uint32_t kSeq = 8400u;
    constexpr uint32_t kBatch = 512u;
    constexpr int32_t kBasePos = static_cast<int32_t>(kSeq - kBatch);  // 7888
    constexpr uint32_t kBlkStride = static_cast<uint32_t>(kBudget) >> 2;  // 512

    // Allocate paged INT4 KV cache for 1 layer, 9 pages (9 * 1024 = 9216 >= 8400 tokens).
    constexpr uint32_t kPages = 9u;
    K::QsaKvView kv{};
    kv.q4_kv = true;
    kv.idx_fp8 = true;
    kv.layer_idx = 0u;
    const size_t page_bytes = kv.layer_stride();

    std::vector<DeviceBuffer<uint8_t>> page_buffers;
    page_buffers.reserve(kPages);
    std::vector<uint8_t*> h_pages(kPages);
    for (uint32_t p = 0; p < kPages; ++p) {
        h_pages[p] = page_buffers.emplace_back(page_bytes).get();
        EXTENSA_ASSERT(cudaMemset(h_pages[p], 0, page_bytes) == cudaSuccess);
    }
    const extensa::tests::DeviceBuffer<uint8_t*> d_pages_buffer(kPages);
    auto* const d_pages = d_pages_buffer.get();
    EXTENSA_ASSERT(cudaMemcpy(d_pages, h_pages.data(), kPages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
    kv.pages = d_pages;

    // Populate KV cache (all 8400 tokens) + Q/gate for last 512 tokens via qsa_prep_qkv_rope_bf16q_fp8_window.
    extensa::tests::Xorshift64 rng(0x55aa33cc11ee7799ull);
    std::vector<float> h_qn(kDim, 1.0f), h_kn(kDim, 1.0f);
    for (uint32_t d = 0; d < kDim; ++d) {
        h_qn[d] = rng.uniform(0.7f, 1.3f);
        h_kn[d] = rng.uniform(0.7f, 1.3f);
    }
    const extensa::tests::DeviceBuffer<float> d_qn_buffer(kDim);
    auto* const d_qn = d_qn_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_kn_buffer(kDim);
    auto* const d_kn = d_kn_buffer.get();
    EXTENSA_ASSERT(cudaMemcpy(d_qn, h_qn.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_kn, h_kn.data(), kDim * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    constexpr uint32_t kFillChunk = 512u;
    std::vector<uint16_t> h_qf_bf16(static_cast<size_t>(kFillChunk) * kHq * 2u * kDim);
    std::vector<float> h_k_in(static_cast<size_t>(kFillChunk) * kHkv * kDim);
    std::vector<float> h_v_in(static_cast<size_t>(kFillChunk) * kHkv * kDim);
    const extensa::tests::DeviceBuffer<uint16_t> d_qf_bf16_buffer(h_qf_bf16.size());
    auto* const d_qf_bf16 = d_qf_bf16_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_k_in_buffer(h_k_in.size());
    auto* const d_k_in = d_k_in_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_v_in_buffer(h_v_in.size());
    auto* const d_v_in = d_v_in_buffer.get();
    const extensa::tests::DeviceBuffer<uint8_t> d_q_fp8_buffer(static_cast<size_t>(kBatch) * kHq * kDim);
    auto* const d_q_fp8 = d_q_fp8_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_q_sc_buffer(static_cast<size_t>(kBatch) * kHq);
    auto* const d_q_sc = d_q_sc_buffer.get();

    for (uint32_t pos = 0; pos < kSeq; pos += kFillChunk) {
        const uint32_t c = std::min<uint32_t>(kFillChunk, kSeq - pos);
        for (size_t i = 0; i < static_cast<size_t>(c) * kHq * 2u * kDim; ++i) {
            h_qf_bf16[i] = extensa::tests::f32_to_bf16_rn(rng.uniform(-1.5f, 1.5f));
        }
        for (uint32_t t = 0; t < c; ++t) {
            const uint32_t gpos = pos + t;
            const bool salient = ((gpos % 127u) == 0u);  // ~16 salient keys in 2048 budget (realistic QSA!)
            for (uint32_t kh = 0; kh < kHkv; ++kh) {
                for (uint32_t d = 0; d < kDim; ++d) {
                    const size_t idx = (static_cast<size_t>(t) * kHkv + kh) * kDim + d;
                    const float base_k = rng.uniform(-1.0f, 1.0f);
                    h_k_in[idx] = salient ? (base_k + ((d & 1u) ? 2.2f : -2.2f)) : base_k;
                    h_v_in[idx] = rng.uniform(-1.0f, 1.0f);
                }
            }
        }
        EXTENSA_ASSERT(cudaMemcpy(d_qf_bf16, h_qf_bf16.data(),
                                  static_cast<size_t>(c) * kHq * 2u * kDim * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_k_in, h_k_in.data(),
                                  static_cast<size_t>(c) * kHkv * kDim * sizeof(float),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_v_in, h_v_in.data(),
                                  static_cast<size_t>(c) * kHkv * kDim * sizeof(float),
                                  cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT_MSG(K::qsa_prep_qkv_rope_bf16q_fp8_window(
                               d_qf_bf16, d_k_in, d_v_in, d_qn, d_kn, d_q_fp8, d_q_sc,
                               nullptr, nullptr, nullptr, nullptr, static_cast<int32_t>(pos), c,
                               kHq, kHkv, kDim, kRot, 1e-6f, 1e7, stream, err, kv),
                           err.c_str());
    }
    // Re-prepare exact last kBatch=512 tokens at kBasePos=7888 into d_q_fp8/d_q_sc/d_qf_bf16.
    for (uint32_t t = 0; t < kBatch; ++t) {
        for (uint32_t h = 0; h < kHq; ++h) {
            for (uint32_t d = 0; d < kDim; ++d) {
                const size_t q_idx = (static_cast<size_t>(t) * kHq + h) * 2u * kDim + d;
                const size_t g_idx = q_idx + kDim;
                const float qv = rng.uniform(-1.0f, 1.0f) + ((d & 1u) ? 1.5f : -1.5f);
                h_qf_bf16[q_idx] = extensa::tests::f32_to_bf16_rn(qv);
                h_qf_bf16[g_idx] = extensa::tests::f32_to_bf16_rn(rng.uniform(-1.0f, 1.0f));
            }
        }
    }
    EXTENSA_ASSERT(cudaMemcpy(d_qf_bf16, h_qf_bf16.data(), h_qf_bf16.size() * sizeof(uint16_t),
                              cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT_MSG(K::qsa_prep_qkv_rope_bf16q_fp8_window(
                           d_qf_bf16, d_k_in, d_v_in, d_qn, d_kn, d_q_fp8, d_q_sc,
                           nullptr, nullptr, nullptr, nullptr, kBasePos, kBatch,
                           kHq, kHkv, kDim, kRot, 1e-6f, 1e7, stream, err, kv),
                       err.c_str());

    // Build realistic sparse block selections for [kBasePos..kSeq-1]:
    // ~88% consecutive-query block overlap (matching real Qwen4 QSA locality at L=8.4K!).
    std::vector<int32_t> h_blks(static_cast<size_t>(kBatch) * kBlkStride, 0);
    std::vector<int32_t> cur_set;
    {
        std::vector<int32_t> pool(1970);
        for (int i = 0; i < 1970; ++i) pool[i] = i;
        for (int i = 1969; i > 0; --i) {
            int j = static_cast<int>(rng.next_u32() % static_cast<uint32_t>(i + 1));
            std::swap(pool[i], pool[j]);
        }
        cur_set.assign(pool.begin(), pool.begin() + 512);
        std::sort(cur_set.begin(), cur_set.end());
    }
    for (uint32_t t = 0; t < kBatch; ++t) {
        const uint32_t sl = static_cast<uint32_t>(kBasePos + static_cast<int32_t>(t) + 1);
        const uint32_t nb = sl >> 2;
        const uint32_t need = (static_cast<uint32_t>(kBudget) - (sl & 3u)) >> 2;
        // Mutate ~12 blocks (~2.3%) per token -> ~88-93% overlap across 4 consecutive queries.
        for (int m = 0; m < 12; ++m) {
            const uint32_t pos_rep = rng.next_u32() % static_cast<uint32_t>(cur_set.size());
            int32_t cand = static_cast<int32_t>(rng.next_u32() % nb);
            if (!std::binary_search(cur_set.begin(), cur_set.end(), cand)) {
                cur_set[pos_rep] = cand;
                std::sort(cur_set.begin(), cur_set.end());
            }
        }
        int32_t* dst = h_blks.data() + static_cast<size_t>(t) * kBlkStride;
        for (uint32_t i = 0; i < need; ++i) {
            dst[i] = cur_set[i] << 2;
        }
    }

    const size_t out_elems = static_cast<size_t>(kBatch) * kHq * kDim;
    const extensa::tests::DeviceBuffer<int32_t> d_blks_buffer(h_blks.size());
    auto* const d_blks = d_blks_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_out_m1_buffer(out_elems);
    auto* const d_out_m1 = d_out_m1_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_out_v2_buffer(out_elems);
    auto* const d_out_v2 = d_out_v2_buffer.get();
    EXTENSA_ASSERT(cudaMemcpy(d_blks, h_blks.data(), h_blks.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    // Compare the architecture-selected sparse kernel against its expanded cell-list path.
    std::vector<int32_t> cells(h_blks.size() * 4u);
    for (size_t i = 0; i < h_blks.size(); ++i) {
        for (int32_t j = 0; j < 4; ++j) cells[4u * i + j] = h_blks[i] + j;
    }
    const extensa::tests::DeviceBuffer<int32_t> d_cells_buffer(cells.size());
    auto* const d_cells = d_cells_buffer.get();
    EXTENSA_ASSERT(cudaMemcpy(d_cells, cells.data(), cells.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_m1,
                           kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_cells, kBudget, kv, false),
                       err.c_str());

    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_v2,
                           kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                       err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<uint16_t> hm1(out_elems), hv2(out_elems);
    EXTENSA_ASSERT(cudaMemcpy(hm1.data(), d_out_m1, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(hv2.data(), d_out_v2, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    std::vector<float> fm1(out_elems), fv2(out_elems);
    for (size_t i = 0; i < out_elems; ++i) {
        fm1[i] = extensa::tests::bf16_to_f32(hm1[i]);
        fv2[i] = extensa::tests::bf16_to_f32(hv2[i]);
    }
    const ErrStats st_v2 = compare_f32(fm1, fv2);

    // Also test odd tail batch=509 (non-multiple-of-4) using properly offset d_blks + kBlkStride!
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8 + kHq * kDim, d_q_sc + kHq, nullptr, nullptr, nullptr, nullptr,
                           d_qf_bf16 + kHq * 2u * kDim, d_out_m1,
                           kBasePos + 1, 509u, kHq, kHkv, kDim, stream, err, d_cells + kBudget, kBudget, kv, false),
                       err.c_str());
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                           d_q_fp8 + kHq * kDim, d_q_sc + kHq, nullptr, nullptr, nullptr, nullptr,
                           d_qf_bf16 + kHq * 2u * kDim, d_out_v2,
                           kBasePos + 1, 509u, kHq, kHkv, kDim, stream, err, d_blks + kBlkStride, kBudget, kv, true),
                       err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
    const size_t odd_elems = static_cast<size_t>(509u) * kHq * kDim;
    EXTENSA_ASSERT(cudaMemcpy(hm1.data(), d_out_m1, odd_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(hv2.data(), d_out_v2, odd_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    std::vector<float> fm1_odd(odd_elems), fv2_odd(odd_elems);
    for (size_t i = 0; i < odd_elems; ++i) {
        fm1_odd[i] = extensa::tests::bf16_to_f32(hm1[i]);
        fv2_odd[i] = extensa::tests::bf16_to_f32(hv2[i]);
    }
    const ErrStats st_odd = compare_f32(fm1_odd, fv2_odd);

    // Micro-timing at L=8400 (extrapolated to 10 QSA layers x 12.4 sparse 512-tok tiles = 6,352 sparse toks!).
    constexpr float kLayersTiles = 10.0f * (6352.0f / 512.0f);
    const float ms_sparse = time_cuda_ms(stream, 4, 15, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                               d_q_fp8, d_q_sc, nullptr, nullptr, nullptr, nullptr, d_qf_bf16, d_out_v2,
                               kBasePos, kBatch, kHq, kHkv, kDim, stream, err, d_blks, kBudget, kv, true),
                           err.c_str());
    });

    std::printf("[PASS] qsa_sparse_prefill (L=8400, B=512: max_abs=%.4e rel_l2=%.4e cos=%.6f; "
                "odd509: max_abs=%.4e cos=%.6f; tile: %.3f ms; 10L 8.4K est: %.1f ms)\n",
                st_v2.max_abs, st_v2.rel_l2, st_v2.cosine, st_odd.max_abs, st_odd.cosine,
                ms_sparse, ms_sparse * kLayersTiles);
    EXTENSA_ASSERT(st_v2.cosine >= 0.9999);
    EXTENSA_ASSERT(st_odd.cosine >= 0.9999);
    EXTENSA_ASSERT(st_v2.max_abs < 2e-3 || st_v2.rel_l2 < 1.5e-2);

}

// -----------------------------------------------------------------------------------------------
// 4. Test Track D3: Chunk-64 GDN WY V4 Prefill (accuracy vs V3 + 30L L=8400 micro-timing)
// -----------------------------------------------------------------------------------------------
inline void test_gdn_wy_v4_prefill(cudaStream_t stream) {
    namespace K = extensa::models::qwen4_moe::kernels;
    namespace V4 = extensa::models::qwen4_moe::kernels::gdn_v4;
    std::string err;

    constexpr uint32_t kHk = 16u;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kDim = 128u;
    constexpr uint32_t kKeyDim = kHk * kDim;    // 2048
    constexpr uint32_t kQkvDim = 2u * kKeyDim + kHv * kDim;  // 8192
    constexpr uint32_t kBatch = 1024u;          // exact engine_prefill kGdnSuper!
    constexpr float kEps = 1e-6f;

    // Verify scratch size fits engine_prefill's existing 5.00 MiB d_wy_scratch_super budget!
    const uint64_t v4_scratch_bytes = V4::gdn_wy_v4_scratch_bytes(kBatch, kHv, kHk);
    const uint64_t v3_scratch_bytes = K::gdn_wy_prefill_scratch_bytes(kBatch, kHv);
    EXTENSA_ASSERT(v4_scratch_bytes <= (5ull << 20));

    extensa::tests::Xorshift64 rng(0xabcdef0123456789ull);
    std::vector<uint16_t> h_qkv_f16(static_cast<size_t>(kBatch) * kQkvDim);
    std::vector<float> h_qkv_f32(static_cast<size_t>(kBatch) * kQkvDim);
    std::vector<float> h_alpha(static_cast<size_t>(kBatch) * kHv);
    std::vector<float> h_beta(static_cast<size_t>(kBatch) * kHv);
    std::vector<float> h_dt_bias(kHv);
    std::vector<float> h_a_negexp(kHv);
    for (size_t i = 0; i < h_qkv_f32.size(); ++i) {
        const float v = rng.uniform(-1.0f, 1.0f);
        h_qkv_f16[i] = extensa::tests::f32_to_f16_scalar_rn(v);
        h_qkv_f32[i] = extensa::tests::f16_to_f32(h_qkv_f16[i]);
    }
    for (uint32_t h = 0; h < kHv; ++h) {
        h_dt_bias[h] = rng.uniform(-2.0f, 0.5f);
        h_a_negexp[h] = -rng.uniform(0.05f, 0.4f);
    }
    for (size_t i = 0; i < h_alpha.size(); ++i) {
        h_alpha[i] = rng.uniform(-1.5f, 1.5f);
        h_beta[i] = rng.uniform(-2.0f, 2.0f);
    }

    // Initial state (non-zero!) in FP16 transposed [h_v, 128, 128]
    const size_t state_elems = static_cast<size_t>(kHv) * kDim * kDim;
    std::vector<uint16_t> h_state0_f16(state_elems);
    for (size_t i = 0; i < state_elems; ++i) h_state0_f16[i] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(-0.15f, 0.15f));

    const size_t out_elems = static_cast<size_t>(kBatch) * kHv * kDim;

    const extensa::tests::DeviceBuffer<uint16_t> d_qkv_f16_buffer(h_qkv_f16.size());
    auto* const d_qkv_f16 = d_qkv_f16_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_alpha_buffer(h_alpha.size());
    auto* const d_alpha = d_alpha_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_beta_buffer(h_beta.size());
    auto* const d_beta = d_beta_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_dtb_buffer(kHv);
    auto* const d_dtb = d_dtb_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_aneg_buffer(kHv);
    auto* const d_aneg = d_aneg_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_state_v3_buffer(state_elems);
    auto* const d_state_v3 = d_state_v3_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_state_v4_buffer(state_elems);
    auto* const d_state_v4 = d_state_v4_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_out_v3_buffer(out_elems);
    auto* const d_out_v3 = d_out_v3_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_out_v4_buffer(out_elems);
    auto* const d_out_v4 = d_out_v4_buffer.get();
    const extensa::tests::DeviceBuffer<uint8_t> d_scratch_v3_buffer(v3_scratch_bytes);
    auto* const d_scratch_v3 = d_scratch_v3_buffer.get();
    const extensa::tests::DeviceBuffer<uint8_t> d_scratch_v4_buffer(v4_scratch_bytes);
    auto* const d_scratch_v4 = d_scratch_v4_buffer.get();

    EXTENSA_ASSERT(cudaMemcpy(d_qkv_f16, h_qkv_f16.data(), h_qkv_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_alpha, h_alpha.data(), h_alpha.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_dtb, h_dt_bias.data(), kHv * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_aneg, h_a_negexp.data(), kHv * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    // 4a. Full 1024-token + partial 208-token tail accuracy parity vs existing V3!
    for (uint32_t test_b : {1024u, 208u}) {
        EXTENSA_ASSERT(cudaMemcpy(d_state_v3, h_state0_f16.data(), state_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_state_v4, h_state0_f16.data(), state_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_out_v3, 0, out_elems * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_out_v4, 0, out_elems * sizeof(uint16_t)) == cudaSuccess);

        EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                test_b, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                         test_b, kHv, stream, err, true),
                           err.c_str());

        EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                       d_scratch_v4, d_out_v4, test_b, kQkvDim, kKeyDim, kHk, kHv,
                                                       kEps, stream, err, true),
                           err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        const size_t n_o = static_cast<size_t>(test_b) * kHv * kDim;
        std::vector<uint16_t> ho3(n_o), ho4(n_o), hs3(state_elems), hs4(state_elems);
        EXTENSA_ASSERT(cudaMemcpy(ho3.data(), d_out_v3, n_o * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(ho4.data(), d_out_v4, n_o * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(hs3.data(), d_state_v3, state_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(hs4.data(), d_state_v4, state_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<float> fo3(n_o), fo4(n_o), fs3(state_elems), fs4(state_elems);
        for (size_t i = 0; i < n_o; ++i) { fo3[i] = extensa::tests::f16_to_f32(ho3[i]); fo4[i] = extensa::tests::f16_to_f32(ho4[i]); }
        for (size_t i = 0; i < state_elems; ++i) { fs3[i] = extensa::tests::f16_to_f32(hs3[i]); fs4[i] = extensa::tests::f16_to_f32(hs4[i]); }
        const ErrStats so = compare_f32(fo3, fo4);
        const ErrStats ss = compare_f32(fs3, fs4);
        std::printf("[PASS] gdn_wy_v4_parity (B=%u: out max_abs=%.4e cos=%.6f; state max_abs=%.4e cos=%.6f; "
                    "scratch=%.2f MiB <= 5.00 MiB)\n",
                    test_b, so.max_abs, so.cosine, ss.max_abs, ss.cosine,
                    static_cast<double>(v4_scratch_bytes) / (1024.0 * 1024.0));
        EXTENSA_ASSERT(so.max_abs < 1e-3);
        EXTENSA_ASSERT(ss.max_abs < 1e-3);
        EXTENSA_ASSERT(so.cosine >= 0.9999);
        EXTENSA_ASSERT(ss.cosine >= 0.9999);
    }

    // 4b. Micro-timing at L=8400 (30 GDN layers x [8 x 1024 + 208] tokens)
    auto run_v3_8400_1L = [&]() {
        for (int s = 0; s < 8; ++s) {
            EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                    1024u, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                               err.c_str());
            EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                             1024u, kHv, stream, err, true),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                208u, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                         208u, kHv, stream, err, true),
                           err.c_str());
    };
    auto run_v4_8400_1L = [&]() {
        for (int s = 0; s < 8; ++s) {
            EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                           d_scratch_v4, d_out_v4, 1024u, kQkvDim, kKeyDim, kHk, kHv,
                                                           kEps, stream, err, true),
                               err.c_str());
        }
        EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                       d_scratch_v4, d_out_v4, 208u, kQkvDim, kKeyDim, kHk, kHv,
                                                       kEps, stream, err, true),
                           err.c_str());
    };
    const float ms_v3_30L = time_cuda_ms(stream, 3, 10, run_v3_8400_1L) * 30.0f;
    const float ms_v4_30L = time_cuda_ms(stream, 3, 10, run_v4_8400_1L) * 30.0f;

    const float v3_1024 = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(K::gdn_wy_prep_f16in(d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg, d_scratch_v3,
                                                1024u, kQkvDim, kKeyDim, kHk, kHv, kEps, stream, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(K::gdn_wy_state_and_out_f16io(d_state_v3, true, d_scratch_v3, d_out_v3,
                                                         1024u, kHv, stream, err, true),
                           err.c_str());
    });
    const float v4_1024 = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(V4::gdn_wy_v4_prefill_f16io(d_state_v4, true, d_qkv_f16, d_alpha, d_beta, d_dtb, d_aneg,
                                                       d_scratch_v4, d_out_v4, 1024u, kQkvDim, kKeyDim, kHk, kHv,
                                                       kEps, stream, err, true),
                           err.c_str());
    });

    std::printf("[PASS] gdn_wy_v4_bench_8400 (30L 8.4K: V3=%.2f ms -> V4=%.2f ms [%.2fx]; "
                "T=1024 1L: V3=%.3f ms vs V4=%.3f ms [%.2fx])\n",
                ms_v3_30L, ms_v4_30L, ms_v3_30L / std::max(1e-4f, ms_v4_30L),
                v3_1024, v4_1024, v3_1024 / std::max(1e-4f, v4_1024));

}

}  // namespace prefill_qsa_detail

inline void run_prefill_qsa_gdn_v4_suite() {
    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    prefill_qsa_detail::test_fused_radix12_indexer(stream);
    prefill_qsa_detail::test_qsa_merge16_and_4q_bn64(stream);
    prefill_qsa_detail::test_gdn_wy_v4_prefill(stream);
    (void) cudaStreamDestroy(stream);
    std::printf("ALL PREFILL QSA + GDN V4 VERIFICATION TESTS PASSED!\n");
}

}  // namespace extensa::tests

#include <cuda_fp8.h>
#include <limits>
#include <type_traits>

namespace extensa::models::qwen4_moe::kernels::qsa_internal {
decltype(qsa_prefill_i8_tc_window) qsa_prefill_i8_tc_compact_window;
}

namespace {

using namespace extensa::tests::prefill_qsa_detail;
namespace K = extensa::models::qwen4_moe::kernels;

static uint8_t pack_i4_pair_host(int q0, int q1) {
    const uint8_t n0 = static_cast<uint8_t>((q0 < 0) ? (8 | (-q0)) : q0);
    const uint8_t n1 = static_cast<uint8_t>((q1 < 0) ? (8 | (-q1)) : q1);
    return static_cast<uint8_t>((n1 << 4) | (n0 & 0xFu));
}

// -----------------------------------------------------------------------------------------------
// W1-1. QMMA.SF (EXTENSA_QSA_QMMA_SF=1 vs 0): bit-exact parity + micro-timing on 8.4K prefill!
// -----------------------------------------------------------------------------------------------
static void test_qmma_sf(cudaStream_t stream) {
    std::string err;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kD = 256u;
    constexpr uint32_t kBudget = 2048u;
    constexpr uint32_t kBatch = 512u;
    constexpr int32_t kBasePos = 7888;
    constexpr uint32_t kSeqMax = static_cast<uint32_t>(kBasePos) + kBatch;  // 8400
    constexpr uint32_t kNeedBlocks = kBudget >> 2;

    extensa::tests::Xorshift64 rng(0x51a773a001ull);
    std::vector<uint8_t> h_q_fp8(static_cast<size_t>(kBatch) * kHq * kD);
    std::vector<float> h_q_sc(static_cast<size_t>(kBatch) * kHq);
    std::vector<uint16_t> h_qfull_bf16(static_cast<size_t>(kBatch) * kHq * 512u);
    std::vector<int8_t> h_k(static_cast<size_t>(kSeqMax) * kHkv * 128u);
    std::vector<int8_t> h_v(static_cast<size_t>(kSeqMax) * kHkv * 128u);
    std::vector<uint16_t> h_ksc(static_cast<size_t>(kSeqMax) * kHkv * 8u);
    std::vector<uint16_t> h_vsc(static_cast<size_t>(kSeqMax) * kHkv * 8u);
    std::vector<int32_t> h_sel_blk(static_cast<size_t>(kBatch) * kNeedBlocks);

    for (size_t i = 0; i < h_q_fp8.size(); ++i) {
        const float v = rng.uniform(-2.0f, 2.0f);
        h_q_fp8[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
    for (size_t i = 0; i < h_q_sc.size(); ++i) h_q_sc[i] = rng.uniform(0.01f, 0.08f);
    for (size_t i = 0; i < h_qfull_bf16.size(); ++i) h_qfull_bf16[i] = extensa::tests::f32_to_bf16_rn(rng.uniform(-2.0f, 2.0f));
    for (size_t i = 0; i < h_k.size(); ++i) {
        const int a = static_cast<int>(rng.next_u32() % 15u) - 7;
        const int b = static_cast<int>(rng.next_u32() % 15u) - 7;
        h_k[i] = static_cast<int8_t>(pack_i4_pair_host(a, b));
        const int c = static_cast<int>(rng.next_u32() % 15u) - 7;
        const int d = static_cast<int>(rng.next_u32() % 15u) - 7;
        h_v[i] = static_cast<int8_t>(pack_i4_pair_host(c, d));
    }
    for (size_t i = 0; i < h_ksc.size(); ++i) {
        h_ksc[i] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.25f));
        h_vsc[i] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.25f));
    }
    for (uint32_t t = 0; t < kBatch; ++t) {
        const uint32_t nb = (static_cast<uint32_t>(kBasePos) + t + 1u) >> 2;
        // Realistic QSA sparse pattern: shared anchors + local window across adjacent queries (~75% overlap)!
        const uint32_t grp_base = (t >> 2) * 3u;
        for (uint32_t j = 0; j < kNeedBlocks; ++j) {
            const uint32_t blk = (j < 256u)
                ? (j * 2u)
                : ((j < 448u) ? ((grp_base + (j - 256u) * 5u + (t & 3u)) % (nb - 64u))
                              : (nb - 64u + (j - 448u)));
            h_sel_blk[static_cast<size_t>(t) * kNeedBlocks + j] = static_cast<int32_t>(blk << 2);
        }
        std::sort(h_sel_blk.begin() + static_cast<size_t>(t) * kNeedBlocks,
                  h_sel_blk.begin() + static_cast<size_t>(t + 1u) * kNeedBlocks);
        for (uint32_t j = 1; j < kNeedBlocks; ++j) {
            int32_t& cur = h_sel_blk[static_cast<size_t>(t) * kNeedBlocks + j];
            const int32_t prev = h_sel_blk[static_cast<size_t>(t) * kNeedBlocks + j - 1u];
            if (cur <= prev) cur = prev + 4;
        }
    }

    const size_t out_elems = static_cast<size_t>(kBatch) * kHq * kD;

    const extensa::tests::DeviceBuffer<uint8_t> d_q_fp8_buffer(h_q_fp8.size());
    auto* const d_q_fp8 = d_q_fp8_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_q_sc_buffer(h_q_sc.size());
    auto* const d_q_sc = d_q_sc_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_qfull_buffer(h_qfull_bf16.size());
    auto* const d_qfull = d_qfull_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_out_plain_buffer(out_elems);
    auto* const d_out_plain = d_out_plain_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_out_sf_buffer(out_elems);
    auto* const d_out_sf = d_out_sf_buffer.get();
    const extensa::tests::DeviceBuffer<int8_t> d_k_buffer(h_k.size() / sizeof(int8_t));
    auto* const d_k = d_k_buffer.get();
    const extensa::tests::DeviceBuffer<int8_t> d_v_buffer(h_v.size() / sizeof(int8_t));
    auto* const d_v = d_v_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_ksc_buffer(h_ksc.size());
    auto* const d_ksc = d_ksc_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_vsc_buffer(h_vsc.size());
    auto* const d_vsc = d_vsc_buffer.get();
    const extensa::tests::DeviceBuffer<int32_t> d_sel_buffer(h_sel_blk.size());
    auto* const d_sel = d_sel_buffer.get();

    EXTENSA_ASSERT(cudaMemcpy(d_q_fp8, h_q_fp8.data(), h_q_fp8.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_q_sc, h_q_sc.data(), h_q_sc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_qfull, h_qfull_bf16.data(), h_qfull_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_sel, h_sel_blk.data(), h_sel_blk.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

    K::QsaKvView kv{};
    kv.q4_kv = true;

    K::qsa_qmma_sf_set_override(0);
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                             d_qfull, d_out_plain, kBasePos, kBatch,
                                                             kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                       err.c_str());
    K::qsa_qmma_sf_set_override(1);
    EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                             d_qfull, d_out_sf, kBasePos, kBatch,
                                                             kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                       err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<uint16_t> h_p(out_elems), h_s(out_elems);
    EXTENSA_ASSERT(cudaMemcpy(h_p.data(), d_out_plain, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(h_s.data(), d_out_sf, out_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    std::vector<float> fp(out_elems), fs(out_elems);
    for (size_t i = 0; i < out_elems; ++i) {
        fp[i] = extensa::tests::bf16_to_f32(h_p[i]);
        fs[i] = extensa::tests::bf16_to_f32(h_s[i]);
    }
    const ErrStats st = compare_f32(fp, fs);
    EXTENSA_ASSERT_MSG(st.max_abs <= 1e-6, "QMMA.SF vs plain QMMA must be bit-exact!");

    K::qsa_qmma_sf_set_override(0);
    const float ms_plain = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                                 d_qfull, d_out_plain, kBasePos, kBatch,
                                                                 kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                           err.c_str());
    });
    K::qsa_qmma_sf_set_override(1);
    const float ms_sf = time_cuda_ms(stream, 4, 20, [&]() {
        EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                                 d_qfull, d_out_sf, kBasePos, kBatch,
                                                                 kHq, kHkv, kD, stream, err, d_sel, kBudget, kv, true),
                           err.c_str());
    });
    K::qsa_qmma_sf_set_override(-1);

    std::printf("[PASS] w1_qmma_sf_prefill_4q_bn64 (max_abs=%.2e rel_l2=%.2e | plain=%.3f ms -> QMMA.SF=%.3f ms [%.2fx])\n",
                st.max_abs, st.rel_l2, ms_plain, ms_sf, ms_plain / std::max(1e-4f, ms_sf));

    // Also verify QMMA.SF bit-exact parity + TC-bound speedup on 8.4K FP8-TC prefill indexer (16Q x 64B)!
    {
        constexpr uint32_t kIdxPages = 9u;  // 9,216 tokens (>= 8,400)
        constexpr uint32_t kIdxStride = 640u;
        constexpr uint32_t kIdxDim = 128u;
        constexpr uint32_t kScStride = 2112u;
        const size_t pg_bytes = K::QsaKvView::kIdxFp8LayerStride;
        const extensa::tests::DeviceBuffer<uint8_t> d_pool_buffer(kIdxPages * pg_bytes);
        auto* const d_pool = d_pool_buffer.get();
        const extensa::tests::DeviceBuffer<uint8_t*> d_ptrs_buffer(kIdxPages);
        auto* const d_ptrs = d_ptrs_buffer.get();
        const extensa::tests::DeviceBuffer<float> d_qk_buffer(static_cast<size_t>(kBatch) * kIdxStride);
        auto* const d_qk = d_qk_buffer.get();
        const extensa::tests::DeviceBuffer<float> d_ln_buffer(kIdxDim);
        auto* const d_ln = d_ln_buffer.get();
        const extensa::tests::DeviceBuffer<float> d_sc_p_buffer(static_cast<size_t>(kBatch) * kScStride);
        auto* const d_sc_p = d_sc_p_buffer.get();
        const extensa::tests::DeviceBuffer<float> d_sc_s_buffer(static_cast<size_t>(kBatch) * kScStride);
        auto* const d_sc_s = d_sc_s_buffer.get();

        std::vector<uint8_t> h_pg(pg_bytes);
        std::vector<uint8_t*> h_ptrs(kIdxPages);
        for (uint32_t p = 0u; p < kIdxPages; ++p) {
            for (uint32_t i = 0u; i < K::QsaKvView::kIdxFp8DataBytes; ++i) {
                h_pg[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(rng.uniform(-1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));
            }
            auto* sc = reinterpret_cast<uint16_t*>(h_pg.data() + K::QsaKvView::kIdxFp8ScaleOff);
            for (uint32_t b = 0u; b < 256u; ++b) sc[b] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.35f));
            uint8_t* dst = d_pool + static_cast<size_t>(p) * pg_bytes;
            EXTENSA_ASSERT(cudaMemcpy(dst, h_pg.data(), pg_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            h_ptrs[p] = dst;
        }
        EXTENSA_ASSERT(cudaMemcpy(d_ptrs, h_ptrs.data(), kIdxPages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
        std::vector<float> h_qk(static_cast<size_t>(kBatch) * kIdxStride), h_ln(kIdxDim);
        for (auto& x : h_qk) x = rng.uniform(-1.5f, 1.5f);
        for (auto& x : h_ln) x = rng.uniform(0.6f, 1.4f);
        EXTENSA_ASSERT(cudaMemcpy(d_qk, h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ln, h_ln.data(), h_ln.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_sc_p, 0, static_cast<size_t>(kBatch) * kScStride * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(d_sc_s, 0, static_cast<size_t>(kBatch) * kScStride * sizeof(float)) == cudaSuccess);

        K::QsaKvView kv_idx{};
        kv_idx.pages = d_ptrs;
        kv_idx.idx_pages = d_ptrs;
        kv_idx.idx_fp8 = true;
        kv_idx.q4_kv = true;

        K::qsa_qmma_sf_set_override(0);
        EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_p, kScStride,
                                                            kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                            1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        K::qsa_qmma_sf_set_override(1);
        EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_s, kScStride,
                                                            kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                            1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<float> hsp(static_cast<size_t>(kBatch) * kScStride), hss(static_cast<size_t>(kBatch) * kScStride);
        EXTENSA_ASSERT(cudaMemcpy(hsp.data(), d_sc_p, hsp.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(hss.data(), d_sc_s, hss.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const ErrStats sti = compare_f32(hsp, hss);
        EXTENSA_ASSERT_MSG(sti.max_abs <= 1e-6, "QMMA.SF prefill indexer parity failed!");

        K::qsa_qmma_sf_set_override(0);
        const float ms_idx_p = time_cuda_ms(stream, 4, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_p, kScStride,
                                                                kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                                1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        });
        K::qsa_qmma_sf_set_override(1);
        const float ms_idx_s = time_cuda_ms(stream, 4, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(d_qk, kIdxStride, d_ln, d_sc_s, kScStride,
                                                                kBasePos, kBatch, kBudget, 4u, kIdxDim, 64u,
                                                                1e-6f, 1e7, stream, err, kv_idx), err.c_str());
        });
        K::qsa_qmma_sf_set_override(-1);
        std::printf("[PASS] w1_qmma_sf_prefill_indexer (max_abs=%.2e rel_l2=%.2e | plain=%.3f ms -> QMMA.SF=%.3f ms [%.2fx])\n",
                    sti.max_abs, sti.rel_l2, ms_idx_p, ms_idx_s, ms_idx_p / std::max(1e-4f, ms_idx_s));

    }

    // Odd-batch tail parity for the 4q_bn64 single-pass 32-row epilogue: batch = 3 (one partial CTA) and
    // batch = 17 (four full CTAs + a 1-query tail) must reproduce the matching rows of the full 512-query batch
    // (partial groups merge a smaller block union, so parity is numerical, not bit-exact), and must never write
    // past the batch (a 0xFFFF sentinel row right after the tail stays untouched).
    {
        const extensa::tests::DeviceBuffer<uint16_t> d_out_tail_buffer(out_elems);
        auto* const d_out_tail = d_out_tail_buffer.get();
        struct TailCase { uint32_t t0; uint32_t n; };
        const TailCase tails[] = {{8u, 3u}, {64u, 17u}, {493u, 17u}};  // aligned + unaligned tail windows
        for (const int sf_mode : {0, 1}) {
            const char* sf = sf_mode ? "1" : "0";
            K::qsa_qmma_sf_set_override(sf_mode);
            EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(d_q_fp8, d_q_sc, d_k, d_ksc, d_v, d_vsc,
                                                                     d_qfull, d_out_plain, kBasePos, kBatch,
                                                                     kHq, kHkv, kD, stream, err, d_sel, kBudget,
                                                                     kv, true),
                               err.c_str());
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(h_p.data(), d_out_plain, out_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost) == cudaSuccess);
            for (const TailCase& tc : tails) {
                const size_t row = static_cast<size_t>(kHq) * kD;
                EXTENSA_ASSERT(cudaMemset(d_out_tail, 0xFF, out_elems * sizeof(uint16_t)) == cudaSuccess);
                EXTENSA_ASSERT_MSG(K::qsa_prefill_i4_tc_fp8q_bf16_window(
                                       d_q_fp8 + tc.t0 * row, d_q_sc + tc.t0 * kHq, d_k, d_ksc, d_v, d_vsc,
                                       d_qfull + static_cast<size_t>(tc.t0) * kHq * 512u, d_out_tail,
                                       kBasePos + static_cast<int32_t>(tc.t0), tc.n, kHq, kHkv, kD, stream, err,
                                       d_sel + static_cast<size_t>(tc.t0) * kNeedBlocks, kBudget, kv, true),
                                   err.c_str());
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                const size_t n_elems = static_cast<size_t>(tc.n) * row;
                EXTENSA_ASSERT(cudaMemcpy(h_s.data(), d_out_tail, (n_elems + row) * sizeof(uint16_t),
                                          cudaMemcpyDeviceToHost) == cudaSuccess);
                std::vector<float> ref(n_elems), got(n_elems);
                for (size_t i = 0; i < n_elems; ++i) {
                    ref[i] = extensa::tests::bf16_to_f32(h_p[tc.t0 * row + i]);
                    got[i] = extensa::tests::bf16_to_f32(h_s[i]);
                }
                const ErrStats tst = compare_f32(ref, got);
                // The row past the tail must stay untouched (sentinel 0xFFFF): no out-of-batch epilogue writes.
                bool sentinel_ok = true;
                for (size_t i = n_elems; i < n_elems + row; ++i) sentinel_ok &= (h_s[i] == 0xFFFFu);
                std::printf("[INFO] qsa_bn64_odd_tail (QMMA_SF=%s, t0=%u, batch=%u): max_abs=%.2e rel_l2=%.2e "
                            "cos=%.8f\n", sf, tc.t0, tc.n, tst.max_abs, tst.rel_l2, tst.cosine);
                // Partial 4-query CTAs merge a different 64-token union tile, shifting per-tile FP8-P quantization
                // scales by ~1-2 BF16 ULPs on zero-mean random V; aligned full 4-query prefixes stay bit-exact.
                EXTENSA_ASSERT_MSG(tst.cosine >= 0.999 && tst.max_abs < 3e-3,
                                   "4q_bn64 odd-batch tail rows diverge from the full batch");
                if ((tc.t0 & 3u) == 0u && tc.n >= 4u) {
                    const size_t full_elems = static_cast<size_t>(tc.n & ~3u) * row;
                    for (size_t i = 0; i < full_elems; ++i) {
                        EXTENSA_ASSERT_MSG(h_s[i] == h_p[tc.t0 * row + i],
                                           "4q_bn64 aligned full-CTA prefix must stay bit-exact");
                    }
                }
                EXTENSA_ASSERT_MSG(sentinel_ok, "4q_bn64 odd-batch tail wrote past the batch");
            }
        }
        K::qsa_qmma_sf_set_override(-1);
        std::printf("[PASS] qsa_bn64_odd_tail_parity (batch=3 and batch=17 vs full-batch rows, plain + QMMA.SF)\n");
    }

}

// -----------------------------------------------------------------------------------------------
// W1-2 & W1-3. 2-Token Packed Dense QSA Verify + Single-Split Reduce Skip + __any_sync O-Rescale
// -----------------------------------------------------------------------------------------------
static void test_two_token_dense_and_output_rescale(cudaStream_t stream) {
    std::string err;
    constexpr uint32_t kHq = 16u;
    constexpr uint32_t kHkv = 2u;
    constexpr uint32_t kD = 256u;
    constexpr uint32_t kMaxSeq = 2048u;
    constexpr uint32_t kMaxBatch = 8u;
    constexpr uint32_t kSplitFloats = kMaxBatch * kHq * 32u * K::QsaKvView::kSplitStrideFloats;

    extensa::tests::Xorshift64 rng(0x51a773a002ull);
    std::vector<float> h_q(static_cast<size_t>(kMaxBatch) * kHq * kD);
    std::vector<float> h_qfull(static_cast<size_t>(kMaxBatch) * kHq * 512u);
    std::vector<int8_t> h_k(static_cast<size_t>(kMaxSeq) * kHkv * 128u);
    std::vector<int8_t> h_v(static_cast<size_t>(kMaxSeq) * kHkv * 128u);
    std::vector<uint16_t> h_ksc(static_cast<size_t>(kMaxSeq) * kHkv * 8u);
    std::vector<uint16_t> h_vsc(static_cast<size_t>(kMaxSeq) * kHkv * 8u);

    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = rng.uniform(-1.5f, 1.5f);
    for (size_t i = 0; i < h_qfull.size(); ++i) h_qfull[i] = rng.uniform(-2.0f, 2.0f);
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = static_cast<int8_t>(pack_i4_pair_host(static_cast<int>(rng.next_u32() % 15u) - 7,
                                                       static_cast<int>(rng.next_u32() % 15u) - 7));
        h_v[i] = static_cast<int8_t>(pack_i4_pair_host(static_cast<int>(rng.next_u32() % 15u) - 7,
                                                       static_cast<int>(rng.next_u32() % 15u) - 7));
    }
    for (size_t i = 0; i < h_ksc.size(); ++i) {
        h_ksc[i] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.25f));
        h_vsc[i] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.25f));
    }
    // Inject strong sink at token 0 so 90%+ of later tiles have alpha == 1.0f (exercises __any_sync skip!).
    for (uint32_t kh = 0; kh < kHkv; ++kh) {
        for (uint32_t g = 0; g < 8u; ++g) {
            h_ksc[kh * 8u + g] = extensa::tests::f32_to_f16_scalar_rn(1.5f);
        }
    }

    const size_t out_bytes = static_cast<size_t>(kMaxBatch) * kHq * kD * sizeof(float);

    const extensa::tests::DeviceBuffer<float> d_q_buffer(h_q.size());
    auto* const d_q = d_q_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_qfull_buffer(h_qfull.size());
    auto* const d_qfull = d_qfull_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_out_ref_buffer(out_bytes / sizeof(float));
    auto* const d_out_ref = d_out_ref_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_out_2tok_buffer(out_bytes / sizeof(float));
    auto* const d_out_2tok = d_out_2tok_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_split_buffer(static_cast<size_t>(kSplitFloats));
    auto* const d_split = d_split_buffer.get();
    const extensa::tests::DeviceBuffer<int8_t> d_k_buffer(h_k.size() / sizeof(int8_t));
    auto* const d_k = d_k_buffer.get();
    const extensa::tests::DeviceBuffer<int8_t> d_v_buffer(h_v.size() / sizeof(int8_t));
    auto* const d_v = d_v_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_ksc_buffer(h_ksc.size());
    auto* const d_ksc = d_ksc_buffer.get();
    const extensa::tests::DeviceBuffer<uint16_t> d_vsc_buffer(h_vsc.size());
    auto* const d_vsc = d_vsc_buffer.get();

    EXTENSA_ASSERT(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    K::QsaKvView kv{};
    kv.q4_kv = true;

    struct Case { int32_t base_pos; uint32_t batch; uint32_t split_floats; double max_tol; double min_cos; };
    const Case cases[] = {
        {24, 1u, kSplitFloats, 1e-6, 0.9999999},                          // Single-split reduce skip on B=1 (bit-exact!)
        {48, 8u, kHq * 8u * K::QsaKvView::kSplitStrideFloats, 1e-6, 0.9999999},  // 1-split bit-exact 2-tok + reduce skip!
        {48, 8u, kSplitFloats, 2e-2, 0.9999},                             // 1-split vs 2-split cross-boundary FP8 P-quant
        {500, 7u, kHq * 7u * K::QsaKvView::kSplitStrideFloats, 1e-6, 0.9999999}, // 1-split bit-exact odd batch (has_q1=false tail!)
        {1024, 8u, kHq * 8u * K::QsaKvView::kSplitStrideFloats, 1e-6, 0.9999999},// 1-split bit-exact 2-tok vs 1-tok at 1K!
        {1024, 8u, kSplitFloats, 2e-2, 0.9999},                           // Multi-split 2-tok vs 1-tok at 1K
        {2040, 8u, kSplitFloats, 2e-2, 0.9999},                           // Max dense 2048 multi-split 2-tok vs 1-tok
    };

    for (const auto& c : cases) {
        const size_t n_out = static_cast<size_t>(c.batch) * kHq * kD;
        // A single query cannot enter the packed two-token kernel.
        for (uint32_t t = 0; t < c.batch; ++t) {
            const size_t off = static_cast<size_t>(t) * kHq * kD;
            EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(
                d_q + off, d_k, d_ksc, d_v, d_vsc, d_qfull + 2u * off, d_out_ref + off,
                c.base_pos + static_cast<int32_t>(t), 1u, kHq, kHkv, kD, stream, err,
                nullptr, 2048, kv, d_split, 0u, c.split_floats / c.batch), err.c_str());
        }
        EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(d_q, d_k, d_ksc, d_v, d_vsc, d_qfull, d_out_2tok,
                                                             c.base_pos, c.batch, kHq, kHkv, kD, stream, err,
                                                             nullptr, 2048, kv, d_split, 0u, c.split_floats),
                           err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<float> href(n_out), h2t(n_out);
        EXTENSA_ASSERT(cudaMemcpy(href.data(), d_out_ref, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(h2t.data(), d_out_2tok, n_out * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const ErrStats st = compare_f32(href, h2t);
        EXTENSA_ASSERT_MSG(st.max_abs <= c.max_tol && st.cosine >= c.min_cos,
                           "2-tok dense QSA verify parity check failed!");
        if (c.max_tol <= 1e-6) {
            std::printf("[PASS] w1_dense_2tok_exact (pos=%d B=%u: max_abs=%.2e rel_l2=%.2e)\n",
                        c.base_pos, c.batch, st.max_abs, st.rel_l2);
        }
    }

    // Micro-timing at pos=24 (single-split reduce skip), pos=48, pos=1024, pos=2040 (10 QSA layers/round)
    for (int32_t pos : {24, 48, 1024, 2040}) {
        const float ms_new_10L = time_cuda_ms(stream, 10, 50, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_gqa_decode_i8_gated_window(d_q, d_k, d_ksc, d_v, d_vsc, d_qfull, d_out_2tok,
                                                                 pos, 8u, kHq, kHkv, kD, stream, err,
                                                                 nullptr, 2048, kv, d_split, 0u, kSplitFloats),
                               err.c_str());
        }) * 10.0f;
        std::printf("[PASS] w1_dense_2tok_bench (pos=%d B=8 10L: %.3f ms)\n", pos, ms_new_10L);
    }

}

// -----------------------------------------------------------------------------------------------
// W1-4. Vectorized Zero-Barrier gdn_out_norm_gate
// -----------------------------------------------------------------------------------------------
static void test_gdn_norm_v2(cudaStream_t stream) {
    std::string err;
    constexpr uint32_t kHv = 32u;
    constexpr uint32_t kHd = 128u;
    constexpr uint32_t kBatch = 8u;
    constexpr float kEps = 1e-6f;
    const size_t n_elems = static_cast<size_t>(kBatch) * kHv * kHd;

    extensa::tests::Xorshift64 rng(0x51a773a004ull);
    std::vector<float> h_attn(n_elems), h_z(n_elems), h_gamma(kHd);
    for (size_t i = 0; i < n_elems; ++i) {
        h_attn[i] = rng.uniform(-3.0f, 3.0f);
        h_z[i] = rng.uniform(-4.0f, 4.0f);
    }
    for (uint32_t i = 0; i < kHd; ++i) h_gamma[i] = rng.uniform(0.5f, 1.5f);

    const extensa::tests::DeviceBuffer<float> d_attn_buffer(n_elems);
    auto* const d_attn = d_attn_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_z_buffer(n_elems);
    auto* const d_z = d_z_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_gamma_buffer(kHd);
    auto* const d_gamma = d_gamma_buffer.get();
    const extensa::tests::DeviceBuffer<float> d_out_v2_buffer(n_elems);
    auto* const d_out_v2 = d_out_v2_buffer.get();

    EXTENSA_ASSERT(cudaMemcpy(d_attn, h_attn.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_z, h_z.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(d_gamma, h_gamma.data(), kHd * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    for (uint32_t b : {1u, 8u}) {
        const size_t cnt = static_cast<size_t>(b) * kHv * kHd;
        EXTENSA_ASSERT_MSG(K::gdn_out_norm_gate(d_attn, d_z, d_gamma, d_out_v2, kHv, kHd, kEps, stream, err, b), err.c_str());
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

        std::vector<float> h1(cnt), h2(cnt);
        for (size_t off = 0; off < cnt; off += kHd) {
            double sum_sq = 0.0;
            for (size_t i = off; i < off + kHd; ++i) sum_sq += static_cast<double>(h_attn[i]) * h_attn[i];
            const double rms = std::sqrt(sum_sq / kHd + kEps);
            for (size_t i = off; i < off + kHd; ++i) {
                h1[i] = static_cast<float>(h_attn[i] * h_gamma[i - off] / (rms * (1.0 + std::exp(-h_z[i]))));
            }
        }
        EXTENSA_ASSERT(cudaMemcpy(h2.data(), d_out_v2, cnt * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        const ErrStats st = compare_f32(h1, h2);
        EXTENSA_ASSERT_MSG(st.max_abs <= 1e-5 && st.rel_l2 <= 1e-6, "gdn_out_norm_gate V2 parity failed!");

        const float ms_v2_30L = time_cuda_ms(stream, 10, 100, [&]() {
            EXTENSA_ASSERT_MSG(K::gdn_out_norm_gate(d_attn, d_z, d_gamma, d_out_v2, kHv, kHd, kEps, stream, err, b), err.c_str());
        }) * 30.0f;
        std::printf("[PASS] gdn_norm_v2 (B=%u 30L: max_abs=%.2e | %.3f ms)\n", b, st.max_abs, ms_v2_30L);
    }

}

// -----------------------------------------------------------------------------------------------
// W1-5. NVIDIA GVR Exact Top-K + 52-CTA cp.async Indexer
// -----------------------------------------------------------------------------------------------
static void test_gvr_topk_and_52cta_indexer(cudaStream_t stream) {
    std::string err;
    constexpr int32_t kBudget = 2048;
    constexpr uint32_t kBatch = 8u;
    constexpr uint32_t kMaxBlocks = 35000u;  // 140K context (exercises BOTH 64K and >128K radix_par!)
    constexpr uint32_t kStride = kMaxBlocks + 19u;  // Intentionally non-4-aligned!

    extensa::tests::Xorshift64 rng(0x51a773a005ull);
    std::vector<float> h_scores(static_cast<size_t>(kBatch) * kStride, 0.0f);
    for (uint32_t r = 0u; r < kBatch; ++r) {
        float* row = h_scores.data() + static_cast<size_t>(r) * kStride;
        if (r == 1u) {
            // All-equal scores (stress Case 2 massive-tie exact fast path!)
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) row[b] = -3.25f;
        } else if (r == 2u) {
            // Heavy partial ties + negatives + -0.0f + NaNs!
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                const uint32_t m = b % 17u;
                if (m == 0u) row[b] = 4.25f;
                else if (m == 1u) row[b] = -0.0f;
                else if (m == 2u) row[b] = -1.5f;
                else if (m == 3u) row[b] = std::numeric_limits<float>::quiet_NaN();
                else row[b] = static_cast<float>(m) * 0.25f;
            }
            for (uint32_t k = 0u; k < 300u; ++k) row[(k * 997u) % kMaxBlocks] = 9.5f;
        } else if (r == 3u) {
            // Near-equal mantissas (stress full 32-bit refinement!)
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) row[b] = 1.0f + static_cast<float>(b) * 1e-6f;
        } else {
            // Realistic QSA ReLU-sum scores (zeros + exponential tail + exact boundary ties)
            for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
                const float u = rng.uniform(0.0f, 1.0f);
                row[b] = (u < 0.35f) ? 0.0f : (-std::log(std::max(1e-7f, 1.0f - u)) * 2.5f);
            }
            for (uint32_t k = 0u; k < 150u; ++k) row[(k * 211u + r * 17u) % kMaxBlocks] = 12.25f;
        }
    }

    const size_t sc_bytes = h_scores.size() * sizeof(float);
    const size_t out_bytes = static_cast<size_t>(kBatch) * static_cast<uint32_t>(kBudget) * sizeof(int32_t);
    const size_t scratch_bytes = K::qsa_radix_par_scratch_bytes(kBatch);

    const extensa::tests::DeviceBuffer<float> d_scores_buffer(sc_bytes / sizeof(float));
    auto* const d_scores = d_scores_buffer.get();
    const extensa::tests::DeviceBuffer<int32_t> d_out_ref_buffer(out_bytes / sizeof(int32_t));
    auto* const d_out_ref = d_out_ref_buffer.get();
    const extensa::tests::DeviceBuffer<int32_t> d_out_gvr_buffer(out_bytes / sizeof(int32_t));
    auto* const d_out_gvr = d_out_gvr_buffer.get();
    const extensa::tests::DeviceBuffer<uint8_t> d_scratch_buffer(scratch_bytes);
    auto* const d_scratch = d_scratch_buffer.get();
    EXTENSA_ASSERT(cudaMemcpy(d_scores, h_scores.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    // 5a. Bit-exact 0/N block-ID parity across 32K, 64K, and 140K (>128K!) for compact=false & true
    for (int32_t base_pos : {32760, 65528, 139990}) {
        for (int compact = 0; compact < 2; ++compact) {
            const bool is_compact = (compact == 1);
            const uint32_t out_stride = is_compact ? (static_cast<uint32_t>(kBudget) >> 2)
                                                   : static_cast<uint32_t>(kBudget);
            const size_t elems = static_cast<size_t>(kBatch) * out_stride;

            EXTENSA_ASSERT(cudaMemset(d_out_ref, 0xAA, elems * sizeof(int32_t)) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemset(d_out_gvr, 0xBB, elems * sizeof(int32_t)) == cudaSuccess);

            // Reference: single-CTA exact radix (force_parallel = false)
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_ref, base_pos, 0u,
                                                                kBatch, kBudget, 0u, is_compact,
                                                                /*force_parallel=*/false, nullptr, stream, err),
                               err.c_str());
            // GVR exact Top-K (run twice to verify BOTH cold-start and warm-start!)
            for (int rep = 0; rep < 2; ++rep) {
                EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_gvr, base_pos, 0u,
                                                                    kBatch, kBudget, 0u, is_compact,
                                                                    /*force_parallel=*/true, d_scratch, stream, err),
                                   err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            std::vector<int32_t> href(elems), hgvr(elems);
            EXTENSA_ASSERT(cudaMemcpy(href.data(), d_out_ref, elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(hgvr.data(), d_out_gvr, elems * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

            size_t diffs = 0;
            for (uint32_t r = 0u; r < kBatch; ++r) {
                const uint32_t seq_len = static_cast<uint32_t>(base_pos + static_cast<int32_t>(r) + 1);
                const uint32_t tail_len = seq_len & 3u;
                const uint32_t need_blocks = (static_cast<uint32_t>(kBudget) - tail_len) >> 2;
                const uint32_t valid_len = is_compact ? need_blocks : ((need_blocks << 2) + tail_len);
                for (uint32_t i = 0u; i < valid_len; ++i) {
                    if (href[static_cast<size_t>(r) * out_stride + i] !=
                        hgvr[static_cast<size_t>(r) * out_stride + i]) {
                        ++diffs;
                    }
                }
            }
            EXTENSA_ASSERT_MSG(diffs == 0, "GVR Exact Top-K produced block-ID diff vs radix!");
        }
    }

    // 5b. Isolated Top-K micro-timing at 64K (vs 1-CTA radix) and 140K (vs single-CTA radix) on realistic rows!
    // Overwrite rows 1..3 with realistic scores for fair benchmark timing (not all-NaN adversarial rows).
    for (uint32_t r = 1u; r <= 3u; ++r) {
        float* row = h_scores.data() + static_cast<size_t>(r) * kStride;
        for (uint32_t b = 0u; b < kMaxBlocks; ++b) {
            const float u = rng.uniform(0.0f, 1.0f);
            row[b] = (u < 0.35f) ? 0.0f : (-std::log(std::max(1e-7f, 1.0f - u)) * 2.5f);
        }
    }
    EXTENSA_ASSERT(cudaMemcpy(d_scores, h_scores.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

    {
        // 64K: GVR vs single-CTA radix (10 layers/round)
        const float ms_radix_64k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_ref, 65528, 0u,
                                                                kBatch, kBudget, 0u, false, false, nullptr, stream, err),
                               err.c_str());
        }) * 10.0f;
        const float ms_gvr_64k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_gvr, 65528, 0u,
                                                                kBatch, kBudget, 0u, false, true, d_scratch, stream, err),
                               err.c_str());
        }) * 10.0f;

        // 140K (>128K): GVR (2 launches) vs single-CTA radix (10 layers/round)
        const float ms_radix_140k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_ref, 139990, 0u,
                                                                kBatch, kBudget, 0u, false, false, nullptr, stream, err),
                               err.c_str());
        }) * 10.0f;
        const float ms_gvr_140k_10L = time_cuda_ms(stream, 5, 30, [&]() {
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(d_scores, kStride, d_out_gvr, 139990, 0u,
                                                                kBatch, kBudget, 0u, false, true, d_scratch, stream, err),
                               err.c_str());
        }) * 10.0f;

        std::printf("[PASS] w1_gvr_topk_exact (0/N diffs @ 32K/64K/140K | 64K 10L: radix=%.3f ms -> GVR=%.3f ms [%.2fx]; "
                    "140K 10L: radix=%.3f ms -> GVR=%.3f ms [%.2fx])\n",
                    ms_radix_64k_10L, ms_gvr_64k_10L, ms_radix_64k_10L / std::max(1e-4f, ms_gvr_64k_10L),
                    ms_radix_140k_10L, ms_gvr_140k_10L, ms_radix_140k_10L / std::max(1e-4f, ms_gvr_140k_10L));
    }

    // 5c. Full end-to-end 52-CTA cp.async FP8-TC Indexer + GVR Top-K at 64K & 131K (0/N diffs + speedup!)
    {
        constexpr uint32_t kPages = 132u;  // 135,168 tokens (> 131K!)
        constexpr uint32_t kIdxHeads = 4u;
        constexpr uint32_t kIdxDim = 128u;
        constexpr uint32_t kIdxStride = 640u;
        const size_t idx_page_bytes = K::QsaKvView::kIdxFp8LayerStride;  // 33,280 B/page (single test layer 0)

        const extensa::tests::DeviceBuffer<uint8_t> d_idx_pool_buffer(static_cast<size_t>(kPages) * idx_page_bytes);
        auto* const d_idx_pool = d_idx_pool_buffer.get();
        const extensa::tests::DeviceBuffer<uint8_t*> d_idx_ptrs_buffer(kPages);
        auto* const d_idx_ptrs = d_idx_ptrs_buffer.get();
        const extensa::tests::DeviceBuffer<float> d_idx_qk_buffer(static_cast<size_t>(kBatch) * kIdxStride);
        auto* const d_idx_qk = d_idx_qk_buffer.get();
        const extensa::tests::DeviceBuffer<float> d_q_ln_buffer(kIdxDim);
        auto* const d_q_ln = d_q_ln_buffer.get();

        std::vector<uint8_t> h_page(idx_page_bytes);
        for (uint32_t b = 0u; b < 256u; ++b) {
            for (uint32_t d = 0u; d < 128u; ++d) {
                h_page[b * 128u + d] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(rng.uniform(-1.5f, 1.5f), __NV_SATFINITE, __NV_E4M3));
            }
            reinterpret_cast<uint16_t*>(h_page.data() + K::QsaKvView::kIdxFp8ScaleOff)[b] =
                extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.35f));
        }
        std::vector<uint8_t*> h_ptrs(kPages);
        for (uint32_t p = 0u; p < kPages; ++p) {
            auto* sc_p = reinterpret_cast<uint16_t*>(h_page.data() + K::QsaKvView::kIdxFp8ScaleOff);
            for (uint32_t b = 0u; b < 256u; ++b) {
                sc_p[b] = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(0.05f, 0.45f));
            }
            uint8_t* dst = d_idx_pool + static_cast<size_t>(p) * idx_page_bytes;
            EXTENSA_ASSERT(cudaMemcpy(dst, h_page.data(), idx_page_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
            h_ptrs[p] = dst;
        }
        EXTENSA_ASSERT(cudaMemcpy(d_idx_ptrs, h_ptrs.data(), kPages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);

        std::vector<float> h_qk(static_cast<size_t>(kBatch) * kIdxStride);
        std::vector<float> h_ln(kIdxDim);
        for (size_t i = 0; i < h_qk.size(); ++i) h_qk[i] = rng.uniform(-1.5f, 1.5f);
        for (size_t i = 0; i < h_ln.size(); ++i) h_ln[i] = rng.uniform(0.6f, 1.4f);
        EXTENSA_ASSERT(cudaMemcpy(d_idx_qk, h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_q_ln, h_ln.data(), h_ln.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        K::QsaKvView kv{};
        kv.pages = d_idx_ptrs;  // non-null assertion guard
        kv.idx_pages = d_idx_ptrs;
        kv.layer_idx = 0u;
        kv.idx_fp8 = true;
        kv.q4_kv = true;

        // Compare complete and partial 32-query tiles against the independent 8-query scorer.
        constexpr uint32_t max_rows = 64u, pitch = 8224u;
        constexpr int32_t base = 32769;
        constexpr size_t bytes = max_rows * pitch * sizeof(float);
        const extensa::tests::DeviceBuffer<float> queries_buffer(max_rows * kIdxStride);
        auto* const queries = queries_buffer.get();
        const extensa::tests::DeviceBuffer<float> scores32_buffer(bytes / sizeof(float));
        auto* const scores32 = scores32_buffer.get();
        const extensa::tests::DeviceBuffer<float> scores8_buffer(bytes / sizeof(float));
        auto* const scores8 = scores8_buffer.get();
        h_qk.resize(max_rows * kIdxStride);
        for (auto& x : h_qk) x = rng.uniform(-1.5f, 1.5f);
        EXTENSA_ASSERT(cudaMemcpy(queries, h_qk.data(), h_qk.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        for (uint32_t rows : {33u, 37u, max_rows}) for (uint32_t heads : {3u, 4u}) {
            EXTENSA_ASSERT(cudaMemsetAsync(scores32, 0xff, bytes, stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemsetAsync(scores8, 0xff, bytes, stream) == cudaSuccess);
            EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(
                queries, kIdxStride, d_q_ln, scores32, pitch, base, rows, kBudget,
                heads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv, 0, nullptr), err.c_str());
            for (uint32_t off = 0; off < rows; off += kBatch) {
                EXTENSA_ASSERT_MSG(K::qsa_indexer_score_fp8_prefill(
                    queries + off * kIdxStride, kIdxStride, d_q_ln, scores8 + off * pitch, pitch,
                    base + static_cast<int32_t>(off), std::min(kBatch, rows - off), kBudget,
                    heads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv, 0, nullptr), err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            std::vector<float> a(max_rows * pitch), b(max_rows * pitch);
            EXTENSA_ASSERT(cudaMemcpy(a.data(), scores32, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(b.data(), scores8, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(std::memcmp(a.data(), b.data(), bytes) == 0);
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t valid = (base + r + 1u) / 4u;
                EXTENSA_ASSERT(std::isfinite(a[r * pitch + valid - 1]));
            }
        }

        for (int32_t ctx_pos : {65528, 134000}) {
            const uint32_t sc_stride = (static_cast<uint32_t>(ctx_pos) + kBatch) / 4u + 16u;
            EXTENSA_ASSERT_MSG(K::qsa_indexer_select_window(d_idx_qk, kIdxStride, d_q_ln, nullptr,
                                                            d_scores, sc_stride, d_out_gvr, ctx_pos, kBatch, kBudget,
                                                            kIdxHeads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv,
                                                            0u, 0, nullptr, false, false, d_scratch),
                               err.c_str());
            // Run single-CTA radix over the same scores to check the selected cells independently.
            EXTENSA_ASSERT_MSG(K::qsa_indexer_radix_topk_window(
                d_scores, sc_stride, d_out_ref, ctx_pos, 0u, kBatch, kBudget, 0u, false, false, nullptr, stream, err),
                err.c_str());
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);

            const size_t elems = static_cast<size_t>(kBatch) * static_cast<uint32_t>(kBudget);
            std::vector<int32_t> href(elems), hgvr(elems);
            EXTENSA_ASSERT(cudaMemcpy(href.data(), d_out_ref, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(hgvr.data(), d_out_gvr, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            size_t diffs = 0;
            for (uint32_t r = 0u; r < kBatch; ++r) {
                const uint32_t seq_len = static_cast<uint32_t>(ctx_pos + static_cast<int32_t>(r) + 1);
                const uint32_t tail_len = seq_len & 3u;
                const uint32_t need_blocks = (static_cast<uint32_t>(kBudget) - tail_len) >> 2;
                const uint32_t valid_len = (need_blocks << 2) + tail_len;
                for (uint32_t i = 0u; i < valid_len; ++i) {
                    if (href[static_cast<size_t>(r) * static_cast<uint32_t>(kBudget) + i] !=
                        hgvr[static_cast<size_t>(r) * static_cast<uint32_t>(kBudget) + i]) {
                        ++diffs;
                    }
                }
            }
            EXTENSA_ASSERT_MSG(diffs == 0, "52-CTA cp.async Indexer + GVR produced cell-ID diff vs baseline!");

            const float ms_new_10L = time_cuda_ms(stream, 5, 25, [&]() {
                EXTENSA_ASSERT_MSG(K::qsa_indexer_select_window(d_idx_qk, kIdxStride, d_q_ln, nullptr,
                                                                d_scores, sc_stride, d_out_gvr, ctx_pos, kBatch, kBudget,
                                                                kIdxHeads, kIdxDim, 64u, 1e-6f, 1e7, stream, err, kv,
                                                                0u, 0, nullptr, false, false, d_scratch),
                                   err.c_str());
            }) * 10.0f;
            std::printf("[PASS] w1_52cta_idx_gvr_e2e (ctx=%d B=8 10L: 0/N diffs | %.3f ms)\n",
                        ctx_pos + static_cast<int32_t>(kBatch), ms_new_10L);
        }

    }

}

template <class T>
static T* upload_prefill(extensa::VramArena& arena, const std::vector<T>& data) {
    const size_t bytes = data.size() * sizeof(T);
    auto* dst = static_cast<T*>(arena.alloc(bytes));
    EXTENSA_ASSERT(cudaMemcpy(dst, data.data(), bytes, cudaMemcpyHostToDevice) == cudaSuccess);
    return dst;
}

static void test_wide_prefill_topk(cudaStream_t stream) {
    constexpr uint32_t rows = 8, pitch = 32769;
    std::string err;
    extensa::VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());
    extensa::tests::Xorshift64 rng(0x4a13b8ull);
    std::vector<float> scores(rows * pitch);
    for (uint32_t i = 0; i < pitch; ++i) {
        scores[i] = -std::log(std::max(1e-7f, rng.uniform(0, 1)));
        scores[pitch + i] = -3.25f;
        scores[2 * pitch + i] = i < 5000 ? 1.0f + (rng.next_u32() & 0xfffffu) * 0x1p-23f : -1.0f;
        scores[3 * pitch + i] = i < 1024 ? 1.0f + (i % 7) * 0x1p-23f : 0.0f;
        scores[4 * pitch + i] = i % 3 == 0 ? -0.0f : (i % 3 == 1 ? 0.0f : -1.0f);
        scores[5 * pitch + i] = i < 257 ? -std::numeric_limits<float>::infinity()
                                        : std::numeric_limits<float>::quiet_NaN();
        // Row 6: tail 3, budget 2048 -> k=511. Take the entire scattered high bin.
        scores[6 * pitch + i] = i < 511 * 5 && i % 5 == 0 ? 8.0f : 2.0f;
        scores[7 * pitch + i] = rng.uniform(-5, 5);
    }
    auto* ds = upload_prefill(arena, scores);
    auto* out = static_cast<int32_t*>(arena.alloc(rows * 16384 * sizeof(int32_t)));
    for (uint32_t len : {12292u, 16384u, 32768u, 98304u, 131072u}) {
        const uint32_t base = len - rows;
        for (uint32_t budget : {2048u, 2051u, 16380u}) {
            for (bool compact : {false, true}) {
                const uint32_t stride = compact ? budget / 4 : budget;
                std::vector<int32_t> expected(rows * stride, -1), got(expected.size());
                const size_t bytes = got.size() * sizeof(int32_t);
                EXTENSA_ASSERT(cudaMemsetAsync(out, 0xff, bytes, stream) == cudaSuccess);
                EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(ds, pitch, out, base, rows, budget,
                                                               compact, stream, err, nullptr), err.c_str());
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t seq = base + r + 1;
                    if (seq <= budget) continue;
                    const uint32_t tail = seq % 4, k = (budget - tail) / 4;
                    std::vector<uint32_t> ids(seq / 4);
                    for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
                    const float* s = scores.data() + r * pitch;
                    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](uint32_t a, uint32_t b) {
                        if (std::isnan(s[a]) != std::isnan(s[b])) return !std::isnan(s[a]);
                        return s[a] > s[b] || (!(s[a] < s[b]) && a < b);
                    });
                    std::sort(ids.begin(), ids.begin() + k);
                    uint32_t dst = r * stride;
                    for (uint32_t j = 0; j < k; ++j)
                        for (uint32_t a = 0; a < (compact ? 1u : 4u); ++a)
                            expected[dst++] = static_cast<int32_t>(4 * ids[j] + a);
                    if (!compact)
                        for (uint32_t a = seq - tail; a < seq; ++a) expected[dst++] = static_cast<int32_t>(a);
                }
                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(got.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(got == expected);
            }
        }
    }
    // Exactly 32768 blocks, no tail, and budget below one block: leave both cells untouched.
    int32_t cells[2] = {17, 23};
    EXTENSA_ASSERT(cudaMemcpy(out, cells, sizeof(cells), cudaMemcpyHostToDevice) == cudaSuccess);
    EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(ds, pitch, out, 131071, 1, 2, false,
                                                   stream, err, nullptr), err.c_str());
    EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
    EXTENSA_ASSERT(cudaMemcpy(cells, out, sizeof(cells), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXTENSA_ASSERT(cells[0] == 17 && cells[1] == 23);
    std::printf("[PASS] wide prefill top-k vs CPU (block bases and cells)\n");
}

static void test_i8_compact_prefill(cudaStream_t stream) {
    using KV = K::QsaKvView;
    if (!K::qsa_prefill_i8_tc_window_supported(16u, 2u, 256u, {})) return;
    constexpr uint32_t heads = 16, dim = 256, batch = 512, budget = 2048, base = 2047, pitch = 640;
    constexpr size_t elems = batch * heads * dim;
    std::string err;
    extensa::VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(64ull << 20, err), err.c_str());
    extensa::tests::Xorshift64 rng(0x17175e21ull);
    KV kv{};
    kv.idx_fp8 = true;
    std::vector<uint8_t*> pages;
    std::vector<int8_t> k(3 * KV::kPageTokens * 2 * dim), v(k.size());
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255) - 127);
        v[i] = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255) - 127);
    }
    for (uint32_t p = 0; p < 3; ++p) {
        std::vector<uint8_t> page(kv.layer_stride());
        constexpr size_t plane = KV::kPageTokens * 2 * dim;
        std::memcpy(page.data() + KV::kKDataOff, k.data() + p * plane, plane);
        std::memcpy(page.data() + KV::kVDataOff, v.data() + p * plane, plane);
        for (size_t j = 0; j < plane / 64; ++j) {
            const uint16_t scale = extensa::tests::f32_to_f16_scalar_rn(1.0f / 128);
            std::memcpy(page.data() + KV::kKScaleOff + 2 * j, &scale, 2);
            std::memcpy(page.data() + KV::kVScaleOff + 2 * j, &scale, 2);
        }
        pages.push_back(upload_prefill(arena, page));
    }
    kv.pages = upload_prefill(arena, pages);
    std::vector<float> q(elems), gates(2 * elems), scores(batch * pitch);
    for (auto& x : q) x = (static_cast<int>(rng.next_u32() % 33) - 16) / 16.0f;
    for (size_t i = 0; i < elems; i += dim) q[i] = 1.0f;
    for (auto& x : gates) x = rng.uniform(-2.0f, 2.0f);
    for (uint32_t r = 0; r < batch; ++r)
        for (uint32_t b = 0; b < pitch; ++b) scores[r * pitch + b] = float((b * 373 + r * 71) % 1024);
    auto* dq = upload_prefill(arena, q);
    auto* dg = upload_prefill(arena, gates);
    auto* ds = upload_prefill(arena, scores);
    auto* cells = static_cast<int32_t*>(arena.alloc(batch * budget * sizeof(int32_t)));
    auto* blocks = static_cast<int32_t*>(arena.alloc(batch * (budget / 4) * sizeof(int32_t)));
    auto* out = static_cast<float*>(arena.alloc(elems * sizeof(float)));
    std::vector<float> ref(elems), got(elems);
    for (uint32_t n : {17u, batch}) {
        const size_t bytes = n * heads * dim * sizeof(float);
        for (bool compact : {false, true}) {
            auto* selection = compact ? blocks : cells;
            EXTENSA_ASSERT_MSG(K::qsa_indexer_topk_prefill(ds, pitch, selection, base, n, budget,
                                                           compact, stream, err, nullptr), err.c_str());
            auto launch = compact ? K::qsa_internal::qsa_prefill_i8_tc_compact_window : K::qsa_prefill_i8_tc_window;
            EXTENSA_ASSERT(cudaMemsetAsync(out, 0xff, bytes, stream) == cudaSuccess);
            EXTENSA_ASSERT_MSG(launch(dq, nullptr, nullptr, nullptr, nullptr, dg, out, base, n, heads, 2u, dim,
                                      stream, err, selection, budget, kv), err.c_str());
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(compact ? got.data() : ref.data(), out, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            if (compact) EXTENSA_ASSERT(std::memcmp(ref.data(), got.data(), bytes) == 0);
        }
    }
    // Independent FP64 oracle across the mixed dense/sparse CTA and all tail lengths.
    for (uint32_t r : {0u, 1u, 2u, 3u, 16u, batch - 1u}) {
        const uint32_t len = base + r + 1u;
        std::vector<uint32_t> ids(len / 4);
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = i;
        std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
            return scores[r * pitch + a] > scores[r * pitch + b];
        });
        ids.resize((budget - len % 4) / 4);
        for (uint32_t h = 0; h < heads; ++h) {
            const size_t row = r * heads + h;
            double sum = 0, acc[dim]{};
            auto add = [&](uint32_t t) {
                const size_t off = (t * 2 + h / 8) * dim;
                double dot = 0;
                for (uint32_t d = 0; d < dim; ++d) dot += double(q[row * dim + d]) * k[off + d];
                const double w = std::exp(dot / (128.0 * 16));
                sum += w;
                for (uint32_t d = 0; d < dim; ++d) acc[d] += w * v[off + d];
            };
            for (auto id : ids) for (uint32_t j = 0; j < 4; ++j) add(4 * id + j);
            for (uint32_t t = len - len % 4; t < len; ++t) add(t);
            for (uint32_t d = 0; d < dim; ++d) {
                const double gate = gates[(2 * row + 1) * dim + d];
                const double y = acc[d] / (128 * sum * (1 + std::exp(-gate)));
                EXTENSA_ASSERT(std::abs(y - got[row * dim + d]) < 5e-5);
            }
        }
    }
    std::printf("[PASS] INT8 compact prefill vs cells and FP64\n");
}

template <bool HalfState>
static void test_gdn_scan_tiles(cudaStream_t stream) {
    namespace V4 = K::gdn_v4;
    using State = std::conditional_t<HalfState, uint16_t, float>;
    constexpr uint32_t hv = 32, hk = 16, key = hk * 128, stride = 2 * key + hv * 128;
    constexpr uint32_t batch = 129, chunks = (batch + 63) / 64;
    std::string err;
    extensa::VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    extensa::tests::Xorshift64 rng(0xf421561ull);
    std::vector<uint16_t> qkv(batch * stride);
    std::vector<State> initial(hv * 128 * 128);
    std::vector<float> alpha(batch * hv), beta(batch * hv), bias(hv), decay(hv);
    for (auto& x : qkv) x = extensa::tests::f32_to_f16_scalar_rn(rng.uniform(-1, 1));
    for (auto& x : initial) {
        const float v = rng.uniform(-0.15f, 0.15f);
        if constexpr (HalfState) x = extensa::tests::f32_to_f16_scalar_rn(v);
        else x = v;
    }
    for (auto& x : alpha) x = rng.uniform(-1, 1);
    for (auto& x : beta) x = rng.uniform(-2, 2);
    for (auto& x : bias) x = rng.uniform(-1, 1);
    for (auto& x : decay) x = rng.uniform(-0.4f, -0.05f);
    auto* dq = upload_prefill(arena, qkv);
    auto* da = upload_prefill(arena, alpha);
    auto* db = upload_prefill(arena, beta);
    auto* dt = upload_prefill(arena, bias);
    auto* dn = upload_prefill(arena, decay);
    auto* state = upload_prefill(arena, initial);
    const auto layout = V4::GdnWyV4ScratchLayout::compute(batch, hk, hv);
    const auto ws = layout.bind(arena.alloc(layout.total_bytes));
    V4::detail::gdn_wy_prep_v4_kernel<true><<<dim3(chunks, hk), 256, 0, stream>>>(
        dq, da, db, dt, dn, ws, 0, batch, chunks, stride, key, hk, hv, 2, 1e-6f);
    EXTENSA_ASSERT(cudaGetLastError() == cudaSuccess);
    const size_t state_bytes = initial.size() * sizeof(State);
    const size_t out_bytes = batch * hv * 128 * sizeof(uint16_t);
    auto* out = arena.alloc(out_bytes);
    std::vector<State> final_state(initial.size()), reference(initial.size());
    std::vector<uint16_t> y(batch * hv * 128), expected(y.size());
    for (bool narrow : {false, true}) {
        EXTENSA_ASSERT(cudaMemcpyAsync(state, initial.data(), state_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemsetAsync(out, narrow ? 0xff : 0, out_bytes, stream) == cudaSuccess);
        if (narrow) {
            V4::detail::gdn_wy_scan_v4_kernel<HalfState, true, true, 16><<<dim3(8, hv), 128, 0, stream>>>(
                dq, ws, state, out, 0, batch, chunks, stride, key, hv, 2, true);
        } else {
            V4::detail::gdn_wy_scan_v4_kernel<HalfState, true, true, 32><<<dim3(4, hv), 256, 0, stream>>>(
                dq, ws, state, out, 0, batch, chunks, stride, key, hv, 2, true);
        }
        EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(final_state.data(), state, state_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(y.data(), out, out_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
        if (!narrow) {
            expected = y;
            reference = final_state;
        } else {
            EXTENSA_ASSERT(y == expected && final_state == reference && final_state != initial);
        }
    }
    std::printf("[PASS] GDN V4 256 vs 128 CTAs (%s state)\n", HalfState ? "FP16" : "FP32");
}

static void run_prefill_attention_and_gdn() {
    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);
    test_qmma_sf(stream);
    test_two_token_dense_and_output_rescale(stream);
    test_gdn_norm_v2(stream);
    test_gvr_topk_and_52cta_indexer(stream);
    test_wide_prefill_topk(stream);
    test_i8_compact_prefill(stream);
    test_gdn_scan_tiles<true>(stream);
    test_gdn_scan_tiles<false>(stream);
    (void) cudaStreamDestroy(stream);
    std::printf("ALL W1 QSA/GDN SHATTERHORIZON KERNEL TESTS PASSED!\n");
}

}  // namespace

void test_prefill_qsa_gdn_v4() {
    extensa::DeviceInfo dev{};
    std::string err;
    EXTENSA_ASSERT_MSG(extensa::query_device_info(0, dev, err), err.c_str());
    if (dev.cc_major == 6 && dev.cc_minor == 1) {
        std::printf("[SKIP] prefill_qsa_gdn_v4 (sm_61: qsa_prefill_i4_tc_fp8q_bf16_window asserts !is_sm61_qsa())\n");
        return;
    }
    extensa::tests::run_prefill_qsa_gdn_v4_suite();
    run_prefill_attention_and_gdn();
}
#endif
