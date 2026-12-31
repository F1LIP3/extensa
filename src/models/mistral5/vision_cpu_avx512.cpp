// Dedicated AVX-512 BF16 (vdpbf16ps) translation unit for Path 1 Zero-VRAM Pixtral CPU Vision.
// Isolated into its own TU so portable builds never emit AVX-512 instructions outside CPUID-guarded dispatch.

#include "extensa/models/mistral5/vision.hpp"

#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VL__) && defined(__AVX512BF16__)
#include <immintrin.h>
#define EXTENSA_VISION_AVX512_BF16 1
#else
#define EXTENSA_VISION_AVX512_BF16 0
#endif

namespace extensa::models::mistral5::cpu_vision {

bool avx512_bf16_compiled() noexcept {
#if EXTENSA_VISION_AVX512_BF16
    return true;
#else
    return false;
#endif
}

void bf16_gemm_rows_avx512(const uint16_t* a_bf16,
                           const uint16_t* b_bf16,
                           float* c_f32,
                           uint32_t m_start,
                           uint32_t m_end,
                           uint32_t n_cols,
                           uint32_t k_dim,
                           bool accumulate) noexcept {
#if EXTENSA_VISION_AVX512_BF16
    auto bf16_scalar = [](uint16_t bits) -> float {
        const uint32_t u = static_cast<uint32_t>(bits) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    };

    const uint32_t k32 = k_dim & ~31u;
    for (uint32_t m = m_start; m < m_end; ++m) {
        const uint16_t* a_row = a_bf16 + static_cast<size_t>(m) * k_dim;
        float* c_row = c_f32 + static_cast<size_t>(m) * n_cols;
        uint32_t n = 0;
        for (; n + 4u <= n_cols; n += 4u) {
            const uint16_t* b0 = b_bf16 + static_cast<size_t>(n + 0u) * k_dim;
            const uint16_t* b1 = b_bf16 + static_cast<size_t>(n + 1u) * k_dim;
            const uint16_t* b2 = b_bf16 + static_cast<size_t>(n + 2u) * k_dim;
            const uint16_t* b3 = b_bf16 + static_cast<size_t>(n + 3u) * k_dim;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            for (uint32_t k = 0; k < k32; k += 32u) {
                const __m512bh va = reinterpret_cast<__m512bh>(_mm512_loadu_si512(a_row + k));
                const __m512bh vb0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(b0 + k));
                const __m512bh vb1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(b1 + k));
                const __m512bh vb2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(b2 + k));
                const __m512bh vb3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(b3 + k));
                acc0 = _mm512_dpbf16_ps(acc0, va, vb0);
                acc1 = _mm512_dpbf16_ps(acc1, va, vb1);
                acc2 = _mm512_dpbf16_ps(acc2, va, vb2);
                acc3 = _mm512_dpbf16_ps(acc3, va, vb3);
            }

            float s0 = _mm512_reduce_add_ps(acc0);
            float s1 = _mm512_reduce_add_ps(acc1);
            float s2 = _mm512_reduce_add_ps(acc2);
            float s3 = _mm512_reduce_add_ps(acc3);
            for (uint32_t k = k32; k < k_dim; ++k) {
                const float av = bf16_scalar(a_row[k]);
                s0 += av * bf16_scalar(b0[k]);
                s1 += av * bf16_scalar(b1[k]);
                s2 += av * bf16_scalar(b2[k]);
                s3 += av * bf16_scalar(b3[k]);
            }
            if (accumulate) {
                c_row[n + 0u] += s0;
                c_row[n + 1u] += s1;
                c_row[n + 2u] += s2;
                c_row[n + 3u] += s3;
            } else {
                c_row[n + 0u] = s0;
                c_row[n + 1u] = s1;
                c_row[n + 2u] = s2;
                c_row[n + 3u] = s3;
            }
        }
        for (; n < n_cols; ++n) {
            const uint16_t* bn = b_bf16 + static_cast<size_t>(n) * k_dim;
            __m512 acc = _mm512_setzero_ps();
            for (uint32_t k = 0; k < k32; k += 32u) {
                const __m512bh va = reinterpret_cast<__m512bh>(_mm512_loadu_si512(a_row + k));
                const __m512bh vb = reinterpret_cast<__m512bh>(_mm512_loadu_si512(bn + k));
                acc = _mm512_dpbf16_ps(acc, va, vb);
            }
            float s = _mm512_reduce_add_ps(acc);
            for (uint32_t k = k32; k < k_dim; ++k) {
                s += bf16_scalar(a_row[k]) * bf16_scalar(bn[k]);
            }
            if (accumulate) c_row[n] += s;
            else c_row[n] = s;
        }
    }
#else
    (void) a_bf16;
    (void) b_bf16;
    (void) c_f32;
    (void) m_start;
    (void) m_end;
    (void) n_cols;
    (void) k_dim;
    (void) accumulate;
#endif
}

}  // namespace extensa::models::mistral5::cpu_vision
