#pragma once

// Shared 256-bit AVX2 / AVX-VNNI compact MXFP4 microkernel template.
// Included ONLY by src/ops/cpu_mxfp4_avx2.cpp (UseVnni=false) and
// src/ops/cpu_mxfp4_avxvnni.cpp (UseVnni=true), compiled in separate TUs with
// per-TU ISA flags so portable AVX2 binaries never emit illegal AVX-VNNI opcodes.

#include "extensa/ops/detail/cpu_mxfp4_internal.hpp"

#include <algorithm>

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define EXTENSA_MXFP4_AVX2_ENABLED 1
#else
#define EXTENSA_MXFP4_AVX2_ENABLED 0
#endif

namespace extensa::ops::mxfp4_detail {

#if EXTENSA_MXFP4_AVX2_ENABLED

inline uint32_t ctz32_portable(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

inline uint32_t ctz64_portable(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

inline uint32_t popcnt32_portable(uint32_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

inline uint32_t popcnt64_portable(uint64_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

template <bool UseVnni>
inline __m256i dpbusd_ymm(__m256i acc, __m256i u8_w, __m256i i8_x) noexcept {
    if constexpr (UseVnni) {
#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1934
        return _mm256_dpbusd_avx_epi32(acc, u8_w, i8_x);
#elif defined(__AVXVNNI__)
        return _mm256_dpbusd_epi32(acc, u8_w, i8_x);
#else
        const __m256i prod16 = _mm256_maddubs_epi16(u8_w, i8_x);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, _mm256_set1_epi16(1)));
#endif
    } else {
        const __m256i prod16 = _mm256_maddubs_epi16(u8_w, i8_x);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, _mm256_set1_epi16(1)));
    }
}

inline __m256i bcast4_ymm(const int8_t* p) noexcept {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return _mm256_set1_epi32(v);
}

// Vectorized AVX2 UE8M0 palette scale unpacker (w in {0, 1, 2, 3} run 8-wide SIMD, ~10x faster than scalar!).
inline size_t unpack_scale_unit_f32_avx2(const uint8_t* src, uint32_t num_vecs, float* dst_f32) noexcept {
    const uint32_t w = src[0];
    const uint32_t total = num_vecs * 16u;
    if (w == 0u) {
        const __m256 sv = _mm256_set1_ps(kUe8m0Lut.v[src[1]]);
        for (uint32_t i = 0u; i < total; i += 16u) {
            _mm256_store_ps(dst_f32 + i, sv);
            _mm256_store_ps(dst_f32 + i + 8u, sv);
        }
        return 2u;
    }
    if (w == 1u) {
        const __m256 p0 = _mm256_set1_ps(kUe8m0Lut.v[src[1]]);
        const __m256 p1 = _mm256_set1_ps(kUe8m0Lut.v[src[2]]);
        const __m256i sh_lo = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256i sh_hi = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
        const __m256i one = _mm256_set1_epi32(1);
        const uint8_t* idx = src + 3u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint32_t bits = static_cast<uint32_t>(rd16(idx + 2u * v));
            const __m256i bv = _mm256_set1_epi32(static_cast<int32_t>(bits));
            const __m256i m_lo = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srlv_epi32(bv, sh_lo), one), one);
            const __m256i m_hi = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_srlv_epi32(bv, sh_hi), one), one);
            _mm256_store_ps(dst_f32 + 16u * v,      _mm256_blendv_ps(p0, p1, _mm256_castsi256_ps(m_lo)));
            _mm256_store_ps(dst_f32 + 16u * v + 8u, _mm256_blendv_ps(p0, p1, _mm256_castsi256_ps(m_hi)));
        }
        return 3u + static_cast<size_t>(2u) * num_vecs;
    }
    if (w == 2u) {
        alignas(32) float pal8[8]{
            kUe8m0Lut.v[src[1]], kUe8m0Lut.v[src[2]], kUe8m0Lut.v[src[3]], kUe8m0Lut.v[src[4]],
            0.0f, 0.0f, 0.0f, 0.0f,
        };
        const __m256 pal = _mm256_load_ps(pal8);
        const __m256i sh_lo = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i sh_hi = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i m3 = _mm256_set1_epi32(3);
        const uint8_t* idx = src + 5u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint32_t bits = rd32(idx + 4u * v);
            const __m256i bv = _mm256_set1_epi32(static_cast<int32_t>(bits));
            const __m256i i_lo = _mm256_and_si256(_mm256_srlv_epi32(bv, sh_lo), m3);
            const __m256i i_hi = _mm256_and_si256(_mm256_srlv_epi32(bv, sh_hi), m3);
            _mm256_store_ps(dst_f32 + 16u * v,      _mm256_permutevar8x32_ps(pal, i_lo));
            _mm256_store_ps(dst_f32 + 16u * v + 8u, _mm256_permutevar8x32_ps(pal, i_hi));
        }
        return 5u + static_cast<size_t>(4u) * num_vecs;
    }
    if (w == 3u) {
        alignas(32) float pal8[8];
        for (uint32_t i = 0u; i < 8u; ++i) pal8[i] = kUe8m0Lut.v[src[1u + i]];
        const __m256 pal = _mm256_load_ps(pal8);
        const __m256i sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
        const uint8_t* idx = src + 9u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint64_t bits = 0ull;
            std::memcpy(&bits, idx + 6u * v, 6u);
            const __m256i lo_v = _mm256_set1_epi32(static_cast<int32_t>(bits & 0xFFFFFFu));
            const __m256i hi_v = _mm256_set1_epi32(static_cast<int32_t>((bits >> 24) & 0xFFFFFFu));
            _mm256_store_ps(dst_f32 + 16u * v,      _mm256_permutevar8x32_ps(pal, _mm256_srlv_epi32(lo_v, sh)));
            _mm256_store_ps(dst_f32 + 16u * v + 8u, _mm256_permutevar8x32_ps(pal, _mm256_srlv_epi32(hi_v, sh)));
        }
        return 9u + static_cast<size_t>(6u) * num_vecs;
    }
    return unpack_scale_unit_f32(src, num_vecs, dst_f32);
}

inline __m256 fast_rcp_nr_avx2(__m256 d) noexcept {
    const __m256 r = _mm256_rcp_ps(d);
    return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));
}

// Vectorized Padé [5/6] + 2x doubling clamped ReLU^2 using fast rcp+NR (~1e-6 max error, 0 vdivps!).
inline __m256 act_ps_avx2(__m256 z, float clamp_scale) noexcept {
    const __m256 zero = _mm256_setzero_ps();
    const __m256 zp = _mm256_max_ps(z, zero);
    if (!(clamp_scale > 0.0f)) {
        return _mm256_mul_ps(zp, zp);
    }
    const __m256 inv_c = _mm256_set1_ps(1.0f / clamp_scale);
    const __m256 u = _mm256_min_ps(_mm256_mul_ps(zp, inv_c), _mm256_set1_ps(9.0f));
    const __m256 y = _mm256_mul_ps(u, _mm256_set1_ps(0.25f));
    const __m256 y2 = _mm256_mul_ps(y, y);
    const __m256 one = _mm256_set1_ps(1.0f);

    __m256 num = _mm256_fmadd_ps(_mm256_set1_ps(21.0f), y2, _mm256_set1_ps(1260.0f));
    num = _mm256_fmadd_ps(num, y2, _mm256_set1_ps(10395.0f));
    __m256 den = _mm256_add_ps(y2, _mm256_set1_ps(210.0f));
    den = _mm256_fmadd_ps(den, y2, _mm256_set1_ps(4725.0f));
    den = _mm256_fmadd_ps(den, y2, _mm256_set1_ps(10395.0f));

    __m256 t = _mm256_mul_ps(_mm256_mul_ps(y, num), fast_rcp_nr_avx2(den));
    t = _mm256_mul_ps(_mm256_add_ps(t, t), fast_rcp_nr_avx2(_mm256_fmadd_ps(t, t, one)));
    t = _mm256_mul_ps(_mm256_add_ps(t, t), fast_rcp_nr_avx2(_mm256_fmadd_ps(t, t, one)));

    const __m256 act = _mm256_mul_ps(_mm256_set1_ps(clamp_scale), t);
    return _mm256_mul_ps(act, act);
}

inline __m256 decode_e2m1_ymm(const __m256 t_mag, __m256i nib) noexcept {
    const __m256 mag = _mm256_permutevar8x32_ps(t_mag, nib);
    const __m256i sign = _mm256_slli_epi32(_mm256_and_si256(nib, _mm256_set1_epi32(0x08)), 28);
    return _mm256_xor_ps(mag, _mm256_castsi256_ps(sign));
}

// Compute 16 rows (split into lo 0..7 and hi 8..15) of a W1 group for 1 input (Q8 VNNI/AVX2 or exact FP32).
template <bool UseVnni>
inline void w1_group16_one(const uint8_t* gp,
                           uint32_t tile_stride,
                           uint32_t nb1,
                           const float* s1_f32,
                           const XQuantView& xq,
                           bool exact_w1,
                           __m256& z_lo,
                           __m256& z_hi) noexcept {
    z_lo = _mm256_setzero_ps();
    z_hi = _mm256_setzero_ps();
    if (!exact_w1) {
        const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE2m1VnniU8.data()));
        const __m256i m0f = _mm256_set1_epi8(0x0F);
        for (uint32_t b = 0u; b < nb1; ++b) {
            const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
            const __m256i corr = _mm256_set1_epi32(xq.x_corr[b]);
            __m256i a_lo = corr;
            __m256i a_hi = corr;
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t o = 32u * b + 8u * q;
                const __m256i x0 = bcast4_ymm(xq.x_q8 + o);
                const __m256i x1 = bcast4_ymm(xq.x_q8 + o + 4u);
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q + 32u));
                const __m256i w0l = _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, m0f));
                const __m256i w0h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f));
                const __m256i w1l = _mm256_shuffle_epi8(lut, _mm256_and_si256(v1, m0f));
                const __m256i w1h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f));
                a_lo = dpbusd_ymm<UseVnni>(a_lo, w0l, x0);
                a_lo = dpbusd_ymm<UseVnni>(a_lo, w0h, x1);
                a_hi = dpbusd_ymm<UseVnni>(a_hi, w1l, x0);
                a_hi = dpbusd_ymm<UseVnni>(a_hi, w1h, x1);
            }
            const __m256 sx = _mm256_set1_ps(xq.x_half_scale[b]);
            const __m256 sc_lo = _mm256_mul_ps(_mm256_load_ps(s1_f32 + 16u * b), sx);
            const __m256 sc_hi = _mm256_mul_ps(_mm256_load_ps(s1_f32 + 16u * b + 8u), sx);
            z_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo), sc_lo, z_lo);
            z_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi), sc_hi, z_hi);
        }
        return;
    }
    const __m256 t_mag = _mm256_load_ps(kE2m1Mag8F32.data());
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
        __m256 a_lo = _mm256_setzero_ps();
        __m256 a_hi = _mm256_setzero_ps();
        for (uint32_t q = 0u; q < 4u; ++q) {
            const float* xf = xq.x_f32 + 32u * b + 8u * q;
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q + 32u));
            for (int j = 0; j < 4; ++j) {
                const int sh_lo = 8 * j;
                const int sh_hi = 8 * j + 4;
                const __m256 xj_lo = _mm256_set1_ps(xf[j]);
                const __m256 xj_hi = _mm256_set1_ps(xf[j + 4]);
                a_lo = _mm256_fmadd_ps(decode_e2m1_ymm(t_mag, _mm256_srli_epi32(v0, sh_lo)), xj_lo, a_lo);
                a_lo = _mm256_fmadd_ps(decode_e2m1_ymm(t_mag, _mm256_srli_epi32(v0, sh_hi)), xj_hi, a_lo);
                a_hi = _mm256_fmadd_ps(decode_e2m1_ymm(t_mag, _mm256_srli_epi32(v1, sh_lo)), xj_lo, a_hi);
                a_hi = _mm256_fmadd_ps(decode_e2m1_ymm(t_mag, _mm256_srli_epi32(v1, sh_hi)), xj_hi, a_hi);
            }
        }
        z_lo = _mm256_fmadd_ps(a_lo, _mm256_load_ps(s1_f32 + 16u * b), z_lo);
        z_hi = _mm256_fmadd_ps(a_hi, _mm256_load_ps(s1_f32 + 16u * b + 8u), z_hi);
    }
}

// Compute a paired 2x16-row W1 group (32 rows) for 1 input, sharing input broadcasts across both groups!
template <bool UseVnni>
inline void w1_pair32_one(const uint8_t* gp,
                          uint32_t nb1,
                          const float* s1_a,
                          const float* s1_b,
                          const XQuantView& xq,
                          bool exact_w1,
                          __m256& za_lo,
                          __m256& za_hi,
                          __m256& zb_lo,
                          __m256& zb_hi) noexcept {
    if (exact_w1) {
        w1_group16_one<UseVnni>(gp, 512u, nb1, s1_a, xq, true, za_lo, za_hi);
        w1_group16_one<UseVnni>(gp + 256u, 512u, nb1, s1_b, xq, true, zb_lo, zb_hi);
        return;
    }
    za_lo = _mm256_setzero_ps();
    za_hi = _mm256_setzero_ps();
    zb_lo = _mm256_setzero_ps();
    zb_hi = _mm256_setzero_ps();
    const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE2m1VnniU8.data()));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* ta = gp + static_cast<size_t>(b) * 512u;
        const uint8_t* tb = ta + 256u;
        const __m256i corr = _mm256_set1_epi32(xq.x_corr[b]);
        __m256i aa0 = corr, aa1 = corr, ab0 = corr, ab1 = corr;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t o = 32u * b + 8u * q;
            const __m256i x0 = bcast4_ymm(xq.x_q8 + o);
            const __m256i x1 = bcast4_ymm(xq.x_q8 + o + 4u);

            const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ta + 64u * q));
            const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ta + 64u * q + 32u));
            aa0 = dpbusd_ymm<UseVnni>(aa0, _mm256_shuffle_epi8(lut, _mm256_and_si256(va0, m0f)), x0);
            aa0 = dpbusd_ymm<UseVnni>(aa0, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(va0, 4), m0f)), x1);
            aa1 = dpbusd_ymm<UseVnni>(aa1, _mm256_shuffle_epi8(lut, _mm256_and_si256(va1, m0f)), x0);
            aa1 = dpbusd_ymm<UseVnni>(aa1, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(va1, 4), m0f)), x1);

            const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tb + 64u * q));
            const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tb + 64u * q + 32u));
            ab0 = dpbusd_ymm<UseVnni>(ab0, _mm256_shuffle_epi8(lut, _mm256_and_si256(vb0, m0f)), x0);
            ab0 = dpbusd_ymm<UseVnni>(ab0, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vb0, 4), m0f)), x1);
            ab1 = dpbusd_ymm<UseVnni>(ab1, _mm256_shuffle_epi8(lut, _mm256_and_si256(vb1, m0f)), x0);
            ab1 = dpbusd_ymm<UseVnni>(ab1, _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(vb1, 4), m0f)), x1);
        }
        const __m256 sx = _mm256_set1_ps(xq.x_half_scale[b]);
        za_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(aa0), _mm256_mul_ps(_mm256_load_ps(s1_a + 16u * b), sx), za_lo);
        za_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(aa1), _mm256_mul_ps(_mm256_load_ps(s1_a + 16u * b + 8u), sx), za_hi);
        zb_lo = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ab0), _mm256_mul_ps(_mm256_load_ps(s1_b + 16u * b), sx), zb_lo);
        zb_hi = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ab1), _mm256_mul_ps(_mm256_load_ps(s1_b + 16u * b + 8u), sx), zb_hi);
    }
}

// Compute 16 rows of a W1 group across compile-time `NAct` tokens simultaneously (reads & decodes W1 ONCE!).
// For NAct <= 4, all 2*NAct <= 8 accumulators stay in YMM registers; for NAct > 4 (5..8), two 8-row passes keep
// peak live registers <= 13 YMMs (zero stack spills inside the q=0..3 inner loop!).
template <bool UseVnni, uint32_t NAct>
inline void w1_group16_batch_n(const uint8_t* gp,
                               uint32_t tile_stride,
                               uint32_t nb1,
                               const float* s1_f32,
                               const XQuantView* xqs,
                               __m256* z_lo,
                               __m256* z_hi) noexcept {
    for (uint32_t i = 0u; i < NAct; ++i) {
        z_lo[i] = _mm256_setzero_ps();
        z_hi[i] = _mm256_setzero_ps();
    }
    const __m256i lut = _mm256_load_si256(reinterpret_cast<const __m256i*>(kE2m1VnniU8.data()));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
        if constexpr (NAct <= 4u) {
            __m256i a_lo[NAct], a_hi[NAct];
            for (uint32_t i = 0u; i < NAct; ++i) {
                const __m256i corr = _mm256_set1_epi32(xqs[i].x_corr[b]);
                a_lo[i] = corr;
                a_hi[i] = corr;
            }
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t o = 32u * b + 8u * q;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q));
                const __m256i w0l = _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, m0f));
                const __m256i w0h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f));
                for (uint32_t i = 0u; i < NAct; ++i) {
                    a_lo[i] = dpbusd_ymm<UseVnni>(a_lo[i], w0l, bcast4_ymm(xqs[i].x_q8 + o));
                    a_lo[i] = dpbusd_ymm<UseVnni>(a_lo[i], w0h, bcast4_ymm(xqs[i].x_q8 + o + 4u));
                }
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q + 32u));
                const __m256i w1l = _mm256_shuffle_epi8(lut, _mm256_and_si256(v1, m0f));
                const __m256i w1h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f));
                for (uint32_t i = 0u; i < NAct; ++i) {
                    a_hi[i] = dpbusd_ymm<UseVnni>(a_hi[i], w1l, bcast4_ymm(xqs[i].x_q8 + o));
                    a_hi[i] = dpbusd_ymm<UseVnni>(a_hi[i], w1h, bcast4_ymm(xqs[i].x_q8 + o + 4u));
                }
            }
            const __m256 s_lo = _mm256_load_ps(s1_f32 + 16u * b);
            const __m256 s_hi = _mm256_load_ps(s1_f32 + 16u * b + 8u);
            for (uint32_t i = 0u; i < NAct; ++i) {
                const __m256 sx = _mm256_set1_ps(xqs[i].x_half_scale[b]);
                z_lo[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo[i]), _mm256_mul_ps(s_lo, sx), z_lo[i]);
                z_hi[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi[i]), _mm256_mul_ps(s_hi, sx), z_hi[i]);
            }
        } else {
            __m256i a_lo[NAct];
            for (uint32_t i = 0u; i < NAct; ++i) a_lo[i] = _mm256_set1_epi32(xqs[i].x_corr[b]);
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t o = 32u * b + 8u * q;
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q));
                const __m256i w0l = _mm256_shuffle_epi8(lut, _mm256_and_si256(v0, m0f));
                const __m256i w0h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v0, 4), m0f));
                for (uint32_t i = 0u; i < NAct; ++i) {
                    a_lo[i] = dpbusd_ymm<UseVnni>(a_lo[i], w0l, bcast4_ymm(xqs[i].x_q8 + o));
                    a_lo[i] = dpbusd_ymm<UseVnni>(a_lo[i], w0h, bcast4_ymm(xqs[i].x_q8 + o + 4u));
                }
            }
            const __m256 s_lo = _mm256_load_ps(s1_f32 + 16u * b);
            for (uint32_t i = 0u; i < NAct; ++i) {
                const __m256 sx = _mm256_set1_ps(xqs[i].x_half_scale[b]);
                z_lo[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_lo[i]), _mm256_mul_ps(s_lo, sx), z_lo[i]);
            }
            __m256i a_hi[NAct];
            for (uint32_t i = 0u; i < NAct; ++i) a_hi[i] = _mm256_set1_epi32(xqs[i].x_corr[b]);
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t o = 32u * b + 8u * q;
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 64u * q + 32u));
                const __m256i w1l = _mm256_shuffle_epi8(lut, _mm256_and_si256(v1, m0f));
                const __m256i w1h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v1, 4), m0f));
                for (uint32_t i = 0u; i < NAct; ++i) {
                    a_hi[i] = dpbusd_ymm<UseVnni>(a_hi[i], w1l, bcast4_ymm(xqs[i].x_q8 + o));
                    a_hi[i] = dpbusd_ymm<UseVnni>(a_hi[i], w1h, bcast4_ymm(xqs[i].x_q8 + o + 4u));
                }
            }
            const __m256 s_hi = _mm256_load_ps(s1_f32 + 16u * b + 8u);
            for (uint32_t i = 0u; i < NAct; ++i) {
                const __m256 sx = _mm256_set1_ps(xqs[i].x_half_scale[b]);
                z_hi[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(a_hi[i]), _mm256_mul_ps(s_hi, sx), z_hi[i]);
            }
        }
    }
}

template <bool UseVnni>
inline void w1_group16_batch(const uint8_t* gp,
                             uint32_t tile_stride,
                             uint32_t nb1,
                             const float* s1_f32,
                             const XQuantView* xqs,
                             uint32_t n_act,
                             bool exact_w1,
                             __m256* z_lo,
                             __m256* z_hi) noexcept {
    if (exact_w1) {
        for (uint32_t i = 0u; i < n_act; ++i) {
            w1_group16_one<UseVnni>(gp, tile_stride, nb1, s1_f32, xqs[i], true, z_lo[i], z_hi[i]);
        }
        return;
    }
    switch (n_act) {
        case 2u: w1_group16_batch_n<UseVnni, 2u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        case 3u: w1_group16_batch_n<UseVnni, 3u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        case 4u: w1_group16_batch_n<UseVnni, 4u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        case 5u: w1_group16_batch_n<UseVnni, 5u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        case 6u: w1_group16_batch_n<UseVnni, 6u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        case 7u: w1_group16_batch_n<UseVnni, 7u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        case 8u: w1_group16_batch_n<UseVnni, 8u>(gp, tile_stride, nb1, s1_f32, xqs, z_lo, z_hi); break;
        default: w1_group16_one<UseVnni>(gp, tile_stride, nb1, s1_f32, xqs[0], false, z_lo[0], z_hi[0]); break;
    }
}

// Short tail group (1 <= r < 16 rows).
inline void w1_short_one(const uint8_t* gp,
                         uint32_t r,
                         uint32_t nb1,
                         const float* s1_f32,
                         const XQuantView& xq,
                         float* z_out) noexcept {
    const uint32_t tile_stride = 16u * r;
    const uint32_t q_stride = 4u * r;
    for (uint32_t lr = 0u; lr < r; ++lr) z_out[lr] = 0.0f;
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
        for (uint32_t lr = 0u; lr < r; ++lr) {
            float acc = 0.0f;
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint8_t* row4 = t + static_cast<size_t>(q) * q_stride + 4u * lr;
                const float* xf = xq.x_f32 + 32u * b + 8u * q;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint8_t byte = row4[j];
                    acc += (static_cast<float>(kE2m1Doubled[byte & 0x0Fu]) * 0.5f) * xf[j];
                    acc += (static_cast<float>(kE2m1Doubled[byte >> 4]) * 0.5f) * xf[j + 4u];
                }
            }
            z_out[lr] += acc * s1_f32[16u * b + lr];
        }
    }
}

inline void prefetch_step_avx2(const uint8_t*& cur, const uint8_t* end, int lines) noexcept {
    for (; lines > 0 && cur < end; --lines, cur += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(cur), _MM_HINT_T0);
    }
}

// Single-token W2 block pass (N active columns processed per pass over latent_dim outputs).
template <int N, bool First, bool Last>
inline void w2_pass_avx2(float* acc,
                         float* out,
                         const float* s2,
                         float weight,
                         const uint8_t* const* cols,
                         const float* hv,
                         uint32_t latent_dim) noexcept {
    const __m256 t_mag = _mm256_load_ps(kE2m1Mag8F32.data());
    const __m256i m_sgn_lo = _mm256_set1_epi32(0x08);
    const __m256i m_sgn_hi = _mm256_set1_epi32(0x80);
    const __m256 wv = _mm256_set1_ps(weight);
    const uint32_t n_chunks = latent_dim >> 5;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t base = 32u * c;
        __m256 a0, a1, a2, a3;
        if constexpr (First) {
            a0 = _mm256_setzero_ps();
            a1 = a0;
            a2 = a0;
            a3 = a0;
        } else {
            a0 = _mm256_load_ps(acc + base);
            a1 = _mm256_load_ps(acc + base + 8u);
            a2 = _mm256_load_ps(acc + base + 16u);
            a3 = _mm256_load_ps(acc + base + 24u);
        }
        for (int n = 0; n < N; ++n) {
            const uint8_t* cp = cols[n] + 16u * c;
            const __m256 hvn = _mm256_set1_ps(hv[n]);
            const __m256i ix0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cp)));
            const __m256i ix1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cp + 8u)));

            const __m256 w0 = _mm256_xor_ps(_mm256_permutevar8x32_ps(t_mag, ix0),
                                            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix0, m_sgn_lo), 28)));
            const __m256 w1 = _mm256_xor_ps(_mm256_permutevar8x32_ps(t_mag, ix1),
                                            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix1, m_sgn_lo), 28)));
            const __m256 w2 = _mm256_xor_ps(_mm256_permutevar8x32_ps(t_mag, _mm256_srli_epi32(ix0, 4)),
                                            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix0, m_sgn_hi), 24)));
            const __m256 w3 = _mm256_xor_ps(_mm256_permutevar8x32_ps(t_mag, _mm256_srli_epi32(ix1, 4)),
                                            _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix1, m_sgn_hi), 24)));

            a0 = _mm256_fmadd_ps(w0, hvn, a0);
            a1 = _mm256_fmadd_ps(w1, hvn, a1);
            a2 = _mm256_fmadd_ps(w2, hvn, a2);
            a3 = _mm256_fmadd_ps(w3, hvn, a3);
        }
        if constexpr (Last) {
            const __m256 sc0 = _mm256_mul_ps(_mm256_load_ps(s2 + base), wv);
            const __m256 sc1 = _mm256_mul_ps(_mm256_load_ps(s2 + base + 8u), wv);
            const __m256 sc2 = _mm256_mul_ps(_mm256_load_ps(s2 + base + 16u), wv);
            const __m256 sc3 = _mm256_mul_ps(_mm256_load_ps(s2 + base + 24u), wv);
            _mm256_storeu_ps(out + base,       _mm256_fmadd_ps(a0, sc0, _mm256_loadu_ps(out + base)));
            _mm256_storeu_ps(out + base + 8u,  _mm256_fmadd_ps(a1, sc1, _mm256_loadu_ps(out + base + 8u)));
            _mm256_storeu_ps(out + base + 16u, _mm256_fmadd_ps(a2, sc2, _mm256_loadu_ps(out + base + 16u)));
            _mm256_storeu_ps(out + base + 24u, _mm256_fmadd_ps(a3, sc3, _mm256_loadu_ps(out + base + 24u)));
        } else {
            _mm256_store_ps(acc + base,       a0);
            _mm256_store_ps(acc + base + 8u,  a1);
            _mm256_store_ps(acc + base + 16u, a2);
            _mm256_store_ps(acc + base + 24u, a3);
        }
    }
}

template <int N>
inline void w2_pass_n_avx2(bool first, bool last, float* acc, float* out, const float* s2,
                           float weight, const uint8_t* const* cols, const float* hv, uint32_t latent_dim) noexcept {
    if (first) {
        if (last) w2_pass_avx2<N, true, true>(acc, out, s2, weight, cols, hv, latent_dim);
        else      w2_pass_avx2<N, true, false>(acc, out, s2, weight, cols, hv, latent_dim);
    } else {
        if (last) w2_pass_avx2<N, false, true>(acc, out, s2, weight, cols, hv, latent_dim);
        else      w2_pass_avx2<N, false, false>(acc, out, s2, weight, cols, hv, latent_dim);
    }
}

inline void w2_block_one_avx2(float* acc,
                              float* out,
                              const float* s2,
                              float weight,
                              const uint8_t* col_base,
                              size_t col_stride,
                              const float* hg,
                              uint32_t mask,
                              uint32_t latent_dim,
                              const uint8_t*& pf_cur,
                              const uint8_t* pf_end) noexcept {
    if (mask == 0u) return;
    const uint8_t* cols[32];
    float hv[32];
    int n = 0;
    while (mask != 0u) {
        const uint32_t j = ctz32_portable(mask);
        mask &= mask - 1u;
        cols[n] = col_base + col_stride * j;
        hv[n] = hg[j];
        ++n;
    }
    bool first = true;
    for (int k = 0; k < n;) {
        const int rem = n - k;
        const int nc = (rem >= 8) ? 8 : (rem >= 4 ? 4 : (rem >= 2 ? 2 : 1));
        const bool last = (nc == rem);
        prefetch_step_avx2(pf_cur, pf_end, 4 * nc);
        switch (nc) {
            case 8: w2_pass_n_avx2<8>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
            case 4: w2_pass_n_avx2<4>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
            case 2: w2_pass_n_avx2<2>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
            default: w2_pass_n_avx2<1>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
        }
        k += nc;
        first = false;
    }
}

// FUSED multi-token W2 active-column union (`hm_all`) — compile-time unrolled, zero-spill, branchless!
// Because inactive hidden units already store exact 0.0f in scratch.hg[i][hj], unrolling over compile-time
// `NAct` keeps ALL accumulators in YMM registers (<= 14 YMMs for NAct<=4 via 2 halves; <= 13 YMMs for
// NAct=5..8 via 4 quarters) with zero stack traffic and zero branch mispredictions.
template <uint32_t NAct>
inline void w2_block_fused_batch_n_avx2(TaskScratch& scratch,
                                        float* const* outs,
                                        const float* weights,
                                        const float* s2,
                                        const uint8_t* col_base,
                                        size_t col_stride,
                                        uint32_t hg_off,
                                        const uint32_t* tok_masks,
                                        uint32_t union_mask,
                                        uint32_t latent_dim,
                                        const uint8_t*& pf_cur,
                                        const uint8_t* pf_end) noexcept {
    const uint8_t* cols[32];
    uint32_t col_hj[32];
    int n_cols = 0;
    uint32_t m = union_mask;
    while (m != 0u) {
        const uint32_t j = ctz32_portable(m);
        m &= m - 1u;
        cols[n_cols] = col_base + col_stride * j;
        col_hj[n_cols] = hg_off + j;
        ++n_cols;
    }
    if (n_cols == 0) return;

    const __m256 t_mag = _mm256_load_ps(kE2m1Mag8F32.data());
    const __m256i m_sgn_lo = _mm256_set1_epi32(0x08);
    const __m256i m_sgn_hi = _mm256_set1_epi32(0x80);
    const uint32_t n_chunks = latent_dim >> 5;

    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t base = 32u * c;
        if ((c & 3u) == 0u) prefetch_step_avx2(pf_cur, pf_end, 4);

        if constexpr (NAct <= 4u) {
            // Half A: bytes 0..7 -> outputs [base+0..7] (lo nibble) and [base+16..23] (hi nibble).
            __m256 a0[NAct], a2[NAct];
            for (uint32_t i = 0u; i < NAct; ++i) {
                a0[i] = _mm256_setzero_ps();
                a2[i] = _mm256_setzero_ps();
            }
            for (int ci = 0; ci < n_cols; ++ci) {
                const uint8_t* cp = cols[ci] + 16u * c;
                const __m256i ix0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cp)));
                const __m256 w0 = _mm256_xor_ps(
                    _mm256_permutevar8x32_ps(t_mag, ix0),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix0, m_sgn_lo), 28)));
                const __m256 w2 = _mm256_xor_ps(
                    _mm256_permutevar8x32_ps(t_mag, _mm256_srli_epi32(ix0, 4)),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix0, m_sgn_hi), 24)));
                const uint32_t hj = col_hj[ci];
                for (uint32_t i = 0u; i < NAct; ++i) {
                    const __m256 hv = _mm256_set1_ps(scratch.hg[i][hj]);
                    a0[i] = _mm256_fmadd_ps(w0, hv, a0[i]);
                    a2[i] = _mm256_fmadd_ps(w2, hv, a2[i]);
                }
            }
            const __m256 sc0 = _mm256_load_ps(s2 + base);
            const __m256 sc2 = _mm256_load_ps(s2 + base + 16u);
            for (uint32_t i = 0u; i < NAct; ++i) {
                if (tok_masks[i] == 0u) continue;
                const __m256 wi = _mm256_set1_ps(weights[i]);
                float* out = outs[i] + base;
                _mm256_storeu_ps(out,       _mm256_fmadd_ps(a0[i], _mm256_mul_ps(sc0, wi), _mm256_loadu_ps(out)));
                _mm256_storeu_ps(out + 16u, _mm256_fmadd_ps(a2[i], _mm256_mul_ps(sc2, wi), _mm256_loadu_ps(out + 16u)));
            }

            // Half B: bytes 8..15 -> outputs [base+8..15] (lo nibble) and [base+24..31] (hi nibble).
            __m256 a1[NAct], a3[NAct];
            for (uint32_t i = 0u; i < NAct; ++i) {
                a1[i] = _mm256_setzero_ps();
                a3[i] = _mm256_setzero_ps();
            }
            for (int ci = 0; ci < n_cols; ++ci) {
                const uint8_t* cp = cols[ci] + 16u * c + 8u;
                const __m256i ix1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cp)));
                const __m256 w1 = _mm256_xor_ps(
                    _mm256_permutevar8x32_ps(t_mag, ix1),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix1, m_sgn_lo), 28)));
                const __m256 w3 = _mm256_xor_ps(
                    _mm256_permutevar8x32_ps(t_mag, _mm256_srli_epi32(ix1, 4)),
                    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix1, m_sgn_hi), 24)));
                const uint32_t hj = col_hj[ci];
                for (uint32_t i = 0u; i < NAct; ++i) {
                    const __m256 hv = _mm256_set1_ps(scratch.hg[i][hj]);
                    a1[i] = _mm256_fmadd_ps(w1, hv, a1[i]);
                    a3[i] = _mm256_fmadd_ps(w3, hv, a3[i]);
                }
            }
            const __m256 sc1 = _mm256_load_ps(s2 + base + 8u);
            const __m256 sc3 = _mm256_load_ps(s2 + base + 24u);
            for (uint32_t i = 0u; i < NAct; ++i) {
                if (tok_masks[i] == 0u) continue;
                const __m256 wi = _mm256_set1_ps(weights[i]);
                float* out = outs[i] + base;
                _mm256_storeu_ps(out + 8u,  _mm256_fmadd_ps(a1[i], _mm256_mul_ps(sc1, wi), _mm256_loadu_ps(out + 8u)));
                _mm256_storeu_ps(out + 24u, _mm256_fmadd_ps(a3[i], _mm256_mul_ps(sc3, wi), _mm256_loadu_ps(out + 24u)));
            }
        } else {
            // NAct in 5..8: 4 quarters of 8 outputs (NAct <= 8 acc YMMs -> <= 13 YMMs total, ZERO spills!).
            auto run_quarter = [&](uint32_t byte_off, uint32_t out_off, bool hi_nib) {
                __m256 a[NAct];
                for (uint32_t i = 0u; i < NAct; ++i) a[i] = _mm256_setzero_ps();
                for (int ci = 0; ci < n_cols; ++ci) {
                    const uint8_t* cp = cols[ci] + 16u * c + byte_off;
                    const __m256i ix = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cp)));
                    const __m256 w = hi_nib
                        ? _mm256_xor_ps(
                              _mm256_permutevar8x32_ps(t_mag, _mm256_srli_epi32(ix, 4)),
                              _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix, m_sgn_hi), 24)))
                        : _mm256_xor_ps(
                              _mm256_permutevar8x32_ps(t_mag, ix),
                              _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(ix, m_sgn_lo), 28)));
                    const uint32_t hj = col_hj[ci];
                    for (uint32_t i = 0u; i < NAct; ++i) {
                        a[i] = _mm256_fmadd_ps(w, _mm256_set1_ps(scratch.hg[i][hj]), a[i]);
                    }
                }
                const __m256 sc = _mm256_load_ps(s2 + base + out_off);
                for (uint32_t i = 0u; i < NAct; ++i) {
                    if (tok_masks[i] == 0u) continue;
                    float* out = outs[i] + base + out_off;
                    const __m256 sw = _mm256_mul_ps(sc, _mm256_set1_ps(weights[i]));
                    _mm256_storeu_ps(out, _mm256_fmadd_ps(a[i], sw, _mm256_loadu_ps(out)));
                }
            };
            run_quarter(0u,  0u,  false);
            run_quarter(8u,  8u,  false);
            run_quarter(0u,  16u, true);
            run_quarter(8u,  24u, true);
        }
    }
}

inline void w2_block_fused_batch_avx2(TaskScratch& scratch,
                                      float* const* outs,
                                      const float* weights,
                                      uint32_t n_act,
                                      const float* s2,
                                      const uint8_t* col_base,
                                      size_t col_stride,
                                      uint32_t hg_off,
                                      const uint32_t* tok_masks,
                                      uint32_t union_mask,
                                      uint32_t latent_dim,
                                      const uint8_t*& pf_cur,
                                      const uint8_t* pf_end) noexcept {
    if (union_mask == 0u) return;
    if (n_act == 1u) {
        w2_block_one_avx2(scratch.acc, outs[0], s2, weights[0], col_base, col_stride,
                          scratch.hg[0] + hg_off, tok_masks[0], latent_dim, pf_cur, pf_end);
        return;
    }
    switch (n_act) {
        case 2u: w2_block_fused_batch_n_avx2<2u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 3u: w2_block_fused_batch_n_avx2<3u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 4u: w2_block_fused_batch_n_avx2<4u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 5u: w2_block_fused_batch_n_avx2<5u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 6u: w2_block_fused_batch_n_avx2<6u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 7u: w2_block_fused_batch_n_avx2<7u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 8u: w2_block_fused_batch_n_avx2<8u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        default: break;
    }
}

inline void prefetch_w2_cols_avx2(const uint8_t* col_base,
                                  size_t col_stride,
                                  uint64_t hm_union) noexcept {
    while (hm_union != 0ull) {
        const uint32_t k = ctz64_portable(hm_union);
        hm_union &= hm_union - 1ull;
        const uint8_t* c = col_base + col_stride * k;
        for (size_t off = 0u; off < col_stride; off += 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(c + off), _MM_HINT_T0);
        }
    }
}

inline void reduce_add_avx2(float* dst, const float* const* srcs, uint32_t n_srcs, size_t n_floats) {
    if (n_srcs == 0u || n_floats == 0u) {
        if (dst && n_floats > 0u) std::memset(dst, 0, n_floats * sizeof(float));
        return;
    }
    if (n_srcs == 1u) {
        std::memcpy(dst, srcs[0], n_floats * sizeof(float));
        return;
    }
    const size_t n_vec = n_floats & ~size_t{7u};
    // First batch of up to 4 sources overwrites dst directly (avoids separate memcpy!).
    const uint32_t first_k = std::min<uint32_t>(n_srcs, 4u);
    const float* s0 = srcs[0];
    const float* s1 = srcs[1];
    const float* s2 = (first_k > 2u) ? srcs[2] : nullptr;
    const float* s3 = (first_k > 3u) ? srcs[3] : nullptr;
    for (size_t i = 0u; i < n_vec; i += 8u) {
        __m256 sum = _mm256_add_ps(_mm256_loadu_ps(s0 + i), _mm256_loadu_ps(s1 + i));
        if (s2) sum = _mm256_add_ps(sum, _mm256_loadu_ps(s2 + i));
        if (s3) sum = _mm256_add_ps(sum, _mm256_loadu_ps(s3 + i));
        _mm256_storeu_ps(dst + i, sum);
    }
    for (size_t i = n_vec; i < n_floats; ++i) {
        float sum = s0[i] + s1[i];
        if (s2) sum += s2[i];
        if (s3) sum += s3[i];
        dst[i] = sum;
    }
    // Remaining sources accumulated 4 at a time.
    for (uint32_t k = first_k; k < n_srcs; k += 4u) {
        const uint32_t rem = std::min<uint32_t>(n_srcs - k, 4u);
        const float* p0 = srcs[k];
        const float* p1 = (rem > 1u) ? srcs[k + 1u] : nullptr;
        const float* p2 = (rem > 2u) ? srcs[k + 2u] : nullptr;
        const float* p3 = (rem > 3u) ? srcs[k + 3u] : nullptr;
        for (size_t i = 0u; i < n_vec; i += 8u) {
            __m256 sum = _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(p0 + i));
            if (p1) sum = _mm256_add_ps(sum, _mm256_loadu_ps(p1 + i));
            if (p2) sum = _mm256_add_ps(sum, _mm256_loadu_ps(p2 + i));
            if (p3) sum = _mm256_add_ps(sum, _mm256_loadu_ps(p3 + i));
            _mm256_storeu_ps(dst + i, sum);
        }
        for (size_t i = n_vec; i < n_floats; ++i) {
            float sum = dst[i] + p0[i];
            if (p1) sum += p1[i];
            if (p2) sum += p2[i];
            if (p3) sum += p3[i];
            dst[i] = sum;
        }
    }
}

inline void accum_add_avx2(float* dst, const float* src, size_t n_floats) {
    const size_t n_vec = n_floats & ~size_t{7u};
    for (size_t i = 0u; i < n_vec; i += 8u) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (size_t i = n_vec; i < n_floats; ++i) dst[i] += src[i];
}

template <bool UseVnni>
void run_task_one_avx2_impl(TaskScratch& scratch,
                            const XQuantView& xq,
                            const uint8_t* rec,
                            uint32_t task_u,
                            float weight,
                            float* out_f32,
                            float clamp_scale,
                            bool exact_w1,
                            const uint8_t* pf_cur,
                            const uint8_t* pf_end) {
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    const uint32_t latent = hdr.latent_dim;
    const uint32_t nb1 = latent >> 5;
    const size_t col_stride = latent >> 1;

    const uint64_t m = rd64(rec + hdr.mask_off + 8u * task_u);
    const uint32_t p0 = rd16(rec + hdr.prefix_off + 2u * task_u);
    const uint32_t n = popcnt64_portable(m);
    if (n == 0u) return;

    const uint8_t* tc = rec + hdr.w1_off + col_stride * p0;
    const uint8_t* sp = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * task_u);
    const uint8_t* sp_end = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * (task_u + 1u));
    for (const uint8_t* p = sp; p < sp_end; p += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    }

    uint64_t hm = 0ull;
    const __m256 zero = _mm256_setzero_ps();
    const uint32_t full = n >> 4;
    const uint32_t pairs = full >> 1;

    for (uint32_t p = 0u; p < pairs; ++p) {
        sp += unpack_scale_unit_f32_avx2(sp, nb1, scratch.s1[0]);
        sp += unpack_scale_unit_f32_avx2(sp, nb1, scratch.s1[1]);
        __m256 za0, za1, zb0, zb1;
        w1_pair32_one<UseVnni>(tc + static_cast<size_t>(p) * nb1 * 512u, nb1,
                               scratch.s1[0], scratch.s1[1], xq, exact_w1, za0, za1, zb0, zb1);
        const __m256 ha0 = act_ps_avx2(za0, clamp_scale);
        const __m256 ha1 = act_ps_avx2(za1, clamp_scale);
        const __m256 hb0 = act_ps_avx2(zb0, clamp_scale);
        const __m256 hb1 = act_ps_avx2(zb1, clamp_scale);
        _mm256_store_ps(scratch.hg[0] + 32u * p,       ha0);
        _mm256_store_ps(scratch.hg[0] + 32u * p + 8u,  ha1);
        _mm256_store_ps(scratch.hg[0] + 32u * p + 16u, hb0);
        _mm256_store_ps(scratch.hg[0] + 32u * p + 24u, hb1);
        const uint32_t ma0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(ha0, zero, _CMP_GT_OQ)));
        const uint32_t ma1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(ha1, zero, _CMP_GT_OQ)));
        const uint32_t mb0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(hb0, zero, _CMP_GT_OQ)));
        const uint32_t mb1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(hb1, zero, _CMP_GT_OQ)));
        hm |= (static_cast<uint64_t>(ma0 | (ma1 << 8) | (mb0 << 16) | (mb1 << 24))) << (32u * p);
    }

    for (uint32_t gi = 2u * pairs; 16u * gi < n; ++gi) {
        const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
        sp += unpack_scale_unit_f32_avx2(sp, nb1, scratch.s1[0]);
        const uint8_t* gp = tc + static_cast<size_t>(gi) * nb1 * 256u;
        if (r == 16u) {
            __m256 z0, z1;
            w1_group16_one<UseVnni>(gp, 256u, nb1, scratch.s1[0], xq, exact_w1, z0, z1);
            const __m256 h0 = act_ps_avx2(z0, clamp_scale);
            const __m256 h1 = act_ps_avx2(z1, clamp_scale);
            _mm256_store_ps(scratch.hg[0] + 16u * gi,      h0);
            _mm256_store_ps(scratch.hg[0] + 16u * gi + 8u, h1);
            const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(h0, zero, _CMP_GT_OQ)));
            const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(h1, zero, _CMP_GT_OQ)));
            hm |= static_cast<uint64_t>(m0 | (m1 << 8)) << (16u * gi);
        } else {
            float zt[16];
            w1_short_one(gp, r, nb1, scratch.s1[0], xq, zt);
            for (uint32_t lr = 0u; lr < r; ++lr) {
                const float hv = fast_clamped_relu2_scalar(zt[lr], clamp_scale);
                scratch.hg[0][16u * gi + lr] = hv;
                if (hv > 0.0f) hm |= 1ull << (16u * gi + lr);
            }
        }
    }

    if (hm == 0ull) {
        prefetch_step_avx2(pf_cur, pf_end, 16);
        return;
    }

    const uint32_t na = popcnt32_portable(static_cast<uint32_t>(m));
    const uint32_t nb = n - na;
    const uint32_t v2 = latent >> 4;
    const uint32_t ma = (na > 0u) ? static_cast<uint32_t>(hm & ((1ull << na) - 1ull)) : 0u;
    const uint32_t mb = (nb > 0u) ? static_cast<uint32_t>((hm >> na) & ((1ull << nb) - 1ull)) : 0u;

    if (na > 0u) {
        if (ma != 0u) sp += unpack_scale_unit_f32_avx2(sp, v2, scratch.s2[0]);
        else          sp += scale_unit_bytes(sp, v2);
    }
    if (nb > 0u && mb != 0u) {
        sp += unpack_scale_unit_f32_avx2(sp, v2, scratch.s2[1]);
    }

    const uint8_t* c2 = rec + hdr.w2_off + col_stride * p0;
    prefetch_w2_cols_avx2(c2, col_stride, hm);
    w2_block_one_avx2(scratch.acc, out_f32, scratch.s2[0], weight, c2, col_stride,
                      scratch.hg[0], ma, latent, pf_cur, pf_end);
    w2_block_one_avx2(scratch.acc, out_f32, scratch.s2[1], weight, c2 + col_stride * na, col_stride,
                      scratch.hg[0] + na, mb, latent, pf_cur, pf_end);
}

template <bool UseVnni>
void run_task_batch_avx2_impl(TaskScratch& scratch,
                              const XQuantView* xqs,
                              const float* weights,
                              uint32_t n_act,
                              const uint8_t* rec,
                              uint32_t task_u,
                              float* const* outs_f32,
                              float clamp_scale,
                              bool exact_w1,
                              const uint8_t* pf_cur,
                              const uint8_t* pf_end) {
    if (n_act == 1u) {
        run_task_one_avx2_impl<UseVnni>(scratch, xqs[0], rec, task_u, weights[0], outs_f32[0],
                                        clamp_scale, exact_w1, pf_cur, pf_end);
        return;
    }

    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    const uint32_t latent = hdr.latent_dim;
    const uint32_t nb1 = latent >> 5;
    const size_t col_stride = latent >> 1;

    const uint64_t m = rd64(rec + hdr.mask_off + 8u * task_u);
    const uint32_t p0 = rd16(rec + hdr.prefix_off + 2u * task_u);
    const uint32_t n = popcnt64_portable(m);
    if (n == 0u) return;

    const uint8_t* tc = rec + hdr.w1_off + col_stride * p0;
    const uint8_t* sp = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * task_u);
    const uint8_t* sp_end = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * (task_u + 1u));
    for (const uint8_t* p = sp; p < sp_end; p += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    }

    uint64_t hm[kMaxStackBatch]{};
    const __m256 zero = _mm256_setzero_ps();
    const uint32_t full = n >> 4;
    const uint32_t pairs = full >> 1;

    for (uint32_t p = 0u; p < pairs; ++p) {
        sp += unpack_scale_unit_f32_avx2(sp, nb1, scratch.s1[0]);
        sp += unpack_scale_unit_f32_avx2(sp, nb1, scratch.s1[1]);
        const uint8_t* base_p = tc + static_cast<size_t>(p) * nb1 * 512u;
        __m256 za0[kMaxStackBatch], za1[kMaxStackBatch], zb0[kMaxStackBatch], zb1[kMaxStackBatch];
        w1_group16_batch<UseVnni>(base_p, 512u, nb1, scratch.s1[0], xqs, n_act, exact_w1, za0, za1);
        w1_group16_batch<UseVnni>(base_p + 256u, 512u, nb1, scratch.s1[1], xqs, n_act, exact_w1, zb0, zb1);
        for (uint32_t i = 0u; i < n_act; ++i) {
            const __m256 ha0 = act_ps_avx2(za0[i], clamp_scale);
            const __m256 ha1 = act_ps_avx2(za1[i], clamp_scale);
            const __m256 hb0 = act_ps_avx2(zb0[i], clamp_scale);
            const __m256 hb1 = act_ps_avx2(zb1[i], clamp_scale);
            _mm256_store_ps(scratch.hg[i] + 32u * p,       ha0);
            _mm256_store_ps(scratch.hg[i] + 32u * p + 8u,  ha1);
            _mm256_store_ps(scratch.hg[i] + 32u * p + 16u, hb0);
            _mm256_store_ps(scratch.hg[i] + 32u * p + 24u, hb1);
            const uint32_t ma0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(ha0, zero, _CMP_GT_OQ)));
            const uint32_t ma1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(ha1, zero, _CMP_GT_OQ)));
            const uint32_t mb0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(hb0, zero, _CMP_GT_OQ)));
            const uint32_t mb1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(hb1, zero, _CMP_GT_OQ)));
            hm[i] |= (static_cast<uint64_t>(ma0 | (ma1 << 8) | (mb0 << 16) | (mb1 << 24))) << (32u * p);
        }
    }

    for (uint32_t gi = 2u * pairs; 16u * gi < n; ++gi) {
        const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
        sp += unpack_scale_unit_f32_avx2(sp, nb1, scratch.s1[0]);
        const uint8_t* gp = tc + static_cast<size_t>(gi) * nb1 * 256u;
        if (r == 16u) {
            __m256 z0[kMaxStackBatch], z1[kMaxStackBatch];
            w1_group16_batch<UseVnni>(gp, 256u, nb1, scratch.s1[0], xqs, n_act, exact_w1, z0, z1);
            for (uint32_t i = 0u; i < n_act; ++i) {
                const __m256 h0 = act_ps_avx2(z0[i], clamp_scale);
                const __m256 h1 = act_ps_avx2(z1[i], clamp_scale);
                _mm256_store_ps(scratch.hg[i] + 16u * gi,      h0);
                _mm256_store_ps(scratch.hg[i] + 16u * gi + 8u, h1);
                const uint32_t m0 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(h0, zero, _CMP_GT_OQ)));
                const uint32_t m1 = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(h1, zero, _CMP_GT_OQ)));
                hm[i] |= static_cast<uint64_t>(m0 | (m1 << 8)) << (16u * gi);
            }
        } else {
            for (uint32_t i = 0u; i < n_act; ++i) {
                float zt[16];
                w1_short_one(gp, r, nb1, scratch.s1[0], xqs[i], zt);
                for (uint32_t lr = 0u; lr < r; ++lr) {
                    const float hv = fast_clamped_relu2_scalar(zt[lr], clamp_scale);
                    scratch.hg[i][16u * gi + lr] = hv;
                    if (hv > 0.0f) hm[i] |= 1ull << (16u * gi + lr);
                }
            }
        }
    }

    uint64_t hm_all = 0ull;
    for (uint32_t i = 0u; i < n_act; ++i) hm_all |= hm[i];
    if (hm_all == 0ull) {
        prefetch_step_avx2(pf_cur, pf_end, 16);
        return;
    }

    const uint32_t na = popcnt32_portable(static_cast<uint32_t>(m));
    const uint32_t nb = n - na;
    const uint32_t v2 = latent >> 4;
    uint32_t ma_tok[kMaxStackBatch]{};
    uint32_t mb_tok[kMaxStackBatch]{};
    uint32_t ma_union = 0u;
    uint32_t mb_union = 0u;
    for (uint32_t i = 0u; i < n_act; ++i) {
        ma_tok[i] = (na > 0u) ? static_cast<uint32_t>(hm[i] & ((1ull << na) - 1ull)) : 0u;
        mb_tok[i] = (nb > 0u) ? static_cast<uint32_t>((hm[i] >> na) & ((1ull << nb) - 1ull)) : 0u;
        ma_union |= ma_tok[i];
        mb_union |= mb_tok[i];
    }

    if (na > 0u) {
        if (ma_union != 0u) sp += unpack_scale_unit_f32_avx2(sp, v2, scratch.s2[0]);
        else                sp += scale_unit_bytes(sp, v2);
    }
    if (nb > 0u && mb_union != 0u) {
        sp += unpack_scale_unit_f32_avx2(sp, v2, scratch.s2[1]);
    }

    const uint8_t* c2 = rec + hdr.w2_off + col_stride * p0;
    prefetch_w2_cols_avx2(c2, col_stride, hm_all);
    w2_block_fused_batch_avx2(scratch, outs_f32, weights, n_act, scratch.s2[0],
                              c2, col_stride, 0u, ma_tok, ma_union, latent, pf_cur, pf_end);
    w2_block_fused_batch_avx2(scratch, outs_f32, weights, n_act, scratch.s2[1],
                              c2 + col_stride * na, col_stride, na, mb_tok, mb_union, latent, pf_cur, pf_end);
}

// Fast legacy raw canonical row-major task (zero malloc, full 256-bit SIMD dot products + sparse W2 skip).
template <bool UseVnni>
void run_raw_one_avx2_impl(const uint8_t* raw_slot,
                           const XQuantView& xq,
                           uint32_t latent_dim,
                           uint32_t inter_dim,
                           uint32_t task_u,
                           uint32_t num_tasks,
                           float weight,
                           float* out_f32,
                           float clamp_scale,
                           bool exact_w1) {
    // Partition inter_dim into chunks of 32 hidden units across tasks.
    const uint32_t total_blocks = inter_dim >> 5;
    const uint32_t b_start = (total_blocks * task_u) / num_tasks;
    const uint32_t b_end = (total_blocks * (task_u + 1u)) / num_tasks;
    if (b_start >= b_end) return;

    const size_t w1_bytes = static_cast<size_t>(inter_dim) * (latent_dim >> 1);
    const size_t w1_sc_bytes = static_cast<size_t>(inter_dim) * (latent_dim >> 5);
    const size_t w2_bytes = static_cast<size_t>(latent_dim) * (inter_dim >> 1);
    const uint8_t* w1 = raw_slot;
    const uint8_t* w1_sc = w1 + w1_bytes;
    const uint8_t* w2 = w1_sc + w1_sc_bytes;
    const uint8_t* w2_sc = w2 + w2_bytes;

    const uint32_t nb1 = latent_dim >> 5;
    const uint32_t nb2 = inter_dim >> 5;
    const size_t w1_row_bytes = latent_dim >> 1;
    const size_t w2_row_bytes = inter_dim >> 1;
    const __m128i lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(kE2m1VnniU8.data()));
    const __m128i m0f128 = _mm_set1_epi8(0x0F);

    auto dot32_raw = [&](const uint8_t* w16, const int8_t* act32) -> int32_t {
        const __m128i p = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w16));
        const __m128i lo = _mm_shuffle_epi8(lut128, _mm_and_si128(p, m0f128));
        const __m128i hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(p, 4), m0f128));
        const __m256i w = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
        const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(act32));
        const __m256i s = dpbusd_ymm<UseVnni>(_mm256_setzero_si256(), w, x);
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        const __m128i s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        return _mm_cvtsi128_si32(s32);
    };

    alignas(32) float h_f32[32];
    alignas(32) int8_t h_q8[32];

    for (uint32_t hb = b_start; hb < b_end; ++hb) {
        const uint32_t h0 = hb * 32u;
        float h_max = 0.0f;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t row = h0 + r;
            const uint8_t* rw = w1 + static_cast<size_t>(row) * w1_row_bytes;
            const uint8_t* rs = w1_sc + static_cast<size_t>(row) * nb1;
            float sum = 0.0f;
            if (!exact_w1) {
                for (uint32_t g = 0u; g < nb1; ++g) {
                    const int32_t d = dot32_raw(rw + 16u * g, xq.x_q8 + 32u * g) + xq.x_corr[g];
                    sum += static_cast<float>(d) * (xq.x_half_scale[g] * kUe8m0Lut.v[rs[g]]);
                }
            } else {
                for (uint32_t g = 0u; g < nb1; ++g) {
                    float bs = 0.0f;
                    const uint8_t* gw = rw + 16u * g;
                    const float* xf = xq.x_f32 + 32u * g;
                    for (uint32_t k = 0u; k < 16u; ++k) {
                        const uint8_t b = gw[k];
                        bs += (static_cast<float>(kE2m1Doubled[b & 0x0Fu]) * 0.5f) * xf[2u * k];
                        bs += (static_cast<float>(kE2m1Doubled[b >> 4]) * 0.5f) * xf[2u * k + 1u];
                    }
                    sum += bs * kUe8m0Lut.v[rs[g]];
                }
            }
            const float hv = fast_clamped_relu2_scalar(sum, clamp_scale);
            h_f32[r] = hv;
            if (hv > h_max) h_max = hv;
        }
        if (!(h_max > 0.0f)) continue;

        const float h_scale = h_max / 127.0f;
        const float h_inv = 1.0f / h_scale;
        int32_t h_sum = 0;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const int32_t q = static_cast<int32_t>(std::lround(h_f32[r] * h_inv));
            const int8_t qc = static_cast<int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
            h_q8[r] = qc;
            h_sum += qc;
        }
        const int32_t h_corr = -kVnniWeightOffset * h_sum;
        const float w_half_scale = weight * (0.5f * h_scale);

        for (uint32_t o = 0u; o < latent_dim; ++o) {
            const uint8_t* w2_blk = w2 + static_cast<size_t>(o) * w2_row_bytes + 16u * hb;
            const uint8_t sc_byte = w2_sc[static_cast<size_t>(o) * nb2 + hb];
            const int32_t d = dot32_raw(w2_blk, h_q8) + h_corr;
            out_f32[o] += static_cast<float>(d) * (w_half_scale * kUe8m0Lut.v[sc_byte]);
        }
    }
}

#endif  // EXTENSA_MXFP4_AVX2_ENABLED

}  // namespace extensa::ops::mxfp4_detail
