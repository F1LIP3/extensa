// Dedicated 512-bit AVX-512-VNNI (F/BW/VL/VBMI/VNNI) translation unit for CPU MXFP4 compact & raw kernels.
#include "extensa/ops/detail/cpu_mxfp4_internal.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VL__) && (defined(__AVX512VNNI__) || (defined(_MSC_VER) && !defined(__clang__) && _MSC_VER >= 1925))
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define EXTENSA_MXFP4_AVX512_ENABLED 1
#else
#define EXTENSA_MXFP4_AVX512_ENABLED 0
#endif

namespace extensa::ops::mxfp4_detail {

#if EXTENSA_MXFP4_AVX512_ENABLED
namespace {

inline uint32_t ctz32_zmm(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}

inline uint32_t ctz64_zmm(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

inline uint32_t popcnt32_zmm(uint32_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

inline uint32_t popcnt64_zmm(uint64_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

inline __m512i bcast4_zmm(const int8_t* p) noexcept {
    int32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return _mm512_set1_epi32(v);
}

inline void prefetch_step_zmm(const uint8_t*& cur, const uint8_t* end, int lines) noexcept {
    for (; lines > 0 && cur < end; --lines, cur += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(cur), _MM_HINT_T0);
    }
}

// Vectorized 16-wide AVX-512 UE8M0 palette scale unpacker (w in {0, 1, 2, 3, 4} run in 16-wide ZMM!).
inline size_t unpack_scale_unit_f32_avx512(const uint8_t* src, uint32_t num_vecs, float* dst_f32) noexcept {
    const uint32_t w = src[0];
    const uint32_t total = num_vecs * 16u;
    if (w == 0u) {
        const __m512 sv = _mm512_set1_ps(kUe8m0Lut.v[src[1]]);
        for (uint32_t i = 0u; i < total; i += 16u) _mm512_store_ps(dst_f32 + i, sv);
        return 2u;
    }
    if (w == 1u) {
        const __m512 p0 = _mm512_set1_ps(kUe8m0Lut.v[src[1]]);
        const __m512 p1 = _mm512_set1_ps(kUe8m0Lut.v[src[2]]);
        const uint8_t* idx = src + 3u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const __mmask16 mk = static_cast<__mmask16>(rd16(idx + 2u * v));
            _mm512_store_ps(dst_f32 + 16u * v, _mm512_mask_blend_ps(mk, p0, p1));
        }
        return 3u + static_cast<size_t>(2u) * num_vecs;
    }
    if (w == 2u) {
        alignas(64) float pal16[16]{};
        for (uint32_t i = 0u; i < 4u; ++i) pal16[i] = kUe8m0Lut.v[src[1u + i]];
        const __m512 pal = _mm512_load_ps(pal16);
        const __m512i sh = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        const __m512i m3 = _mm512_set1_epi32(3);
        const uint8_t* idx = src + 5u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const __m512i bv = _mm512_set1_epi32(static_cast<int32_t>(rd32(idx + 4u * v)));
            const __m512i iv = _mm512_and_si512(_mm512_srlv_epi32(bv, sh), m3);
            _mm512_store_ps(dst_f32 + 16u * v, _mm512_permutexvar_ps(iv, pal));
        }
        return 5u + static_cast<size_t>(4u) * num_vecs;
    }
    if (w == 3u) {
        alignas(64) float pal16[16]{};
        for (uint32_t i = 0u; i < 8u; ++i) pal16[i] = kUe8m0Lut.v[src[1u + i]];
        const __m512 pal = _mm512_load_ps(pal16);
        const __m512i sh = _mm512_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21);
        const __m512i m7 = _mm512_set1_epi32(7);
        const uint8_t* idx = src + 9u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint64_t bits = 0ull;
            std::memcpy(&bits, idx + 6u * v, 6u);
            const __m256i lo_v = _mm256_set1_epi32(static_cast<int32_t>(bits & 0xFFFFFFu));
            const __m256i hi_v = _mm256_set1_epi32(static_cast<int32_t>((bits >> 24) & 0xFFFFFFu));
            const __m512i bv = _mm512_inserti64x4(_mm512_castsi256_si512(lo_v), hi_v, 1);
            const __m512i iv = _mm512_and_si512(_mm512_srlv_epi32(bv, sh), m7);
            _mm512_store_ps(dst_f32 + 16u * v, _mm512_permutexvar_ps(iv, pal));
        }
        return 9u + static_cast<size_t>(6u) * num_vecs;
    }
    if (w == 4u) {
        alignas(64) float pal16[16];
        for (uint32_t i = 0u; i < 16u; ++i) pal16[i] = kUe8m0Lut.v[src[1u + i]];
        const __m512 pal = _mm512_load_ps(pal16);
        const __m512i sh = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
        const __m512i m15 = _mm512_set1_epi32(15);
        const uint8_t* idx = src + 17u;
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint64_t bits = rd64(idx + 8u * v);
            const __m256i lo_v = _mm256_set1_epi32(static_cast<int32_t>(bits & 0xFFFFFFFFull));
            const __m256i hi_v = _mm256_set1_epi32(static_cast<int32_t>(bits >> 32));
            const __m512i bv = _mm512_inserti64x4(_mm512_castsi256_si512(lo_v), hi_v, 1);
            const __m512i iv = _mm512_and_si512(_mm512_srlv_epi32(bv, sh), m15);
            _mm512_store_ps(dst_f32 + 16u * v, _mm512_permutexvar_ps(iv, pal));
        }
        return 17u + static_cast<size_t>(8u) * num_vecs;
    }
    return unpack_scale_unit_f32(src, num_vecs, dst_f32);
}

inline __m512 fast_rcp_nr_avx512(__m512 d) noexcept {
    const __m512 r = _mm512_rcp14_ps(d);
    return _mm512_mul_ps(r, _mm512_fnmadd_ps(d, r, _mm512_set1_ps(2.0f)));
}

// 16-wide Padé [5/6] + 2x doubling clamped ReLU^2 using fast rcp14+NR (~1e-7 max tanh error, 0 vdivps!).
inline __m512 act_ps_avx512(__m512 z, float clamp_scale) noexcept {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 zp = _mm512_max_ps(z, zero);
    if (!(clamp_scale > 0.0f)) {
        return _mm512_mul_ps(zp, zp);
    }
    const __m512 inv_c = _mm512_set1_ps(1.0f / clamp_scale);
    const __m512 u = _mm512_min_ps(_mm512_mul_ps(zp, inv_c), _mm512_set1_ps(9.0f));
    const __m512 y = _mm512_mul_ps(u, _mm512_set1_ps(0.25f));
    const __m512 y2 = _mm512_mul_ps(y, y);
    const __m512 one = _mm512_set1_ps(1.0f);

    __m512 num = _mm512_fmadd_ps(_mm512_set1_ps(21.0f), y2, _mm512_set1_ps(1260.0f));
    num = _mm512_fmadd_ps(num, y2, _mm512_set1_ps(10395.0f));
    __m512 den = _mm512_add_ps(y2, _mm512_set1_ps(210.0f));
    den = _mm512_fmadd_ps(den, y2, _mm512_set1_ps(4725.0f));
    den = _mm512_fmadd_ps(den, y2, _mm512_set1_ps(10395.0f));

    __m512 t = _mm512_mul_ps(_mm512_mul_ps(y, num), fast_rcp_nr_avx512(den));
    t = _mm512_mul_ps(_mm512_add_ps(t, t), fast_rcp_nr_avx512(_mm512_fmadd_ps(t, t, one)));
    t = _mm512_mul_ps(_mm512_add_ps(t, t), fast_rcp_nr_avx512(_mm512_fmadd_ps(t, t, one)));

    const __m512 act = _mm512_mul_ps(_mm512_set1_ps(clamp_scale), t);
    return _mm512_mul_ps(act, act);
}

// 16-row W1 group (1 ZMM) using masked vpshufb (2/cyc on Zen 5!) + vpdpbusd zmm.
inline __m512 w1_group16_one_zmm(const uint8_t* gp,
                                 uint32_t tile_stride,
                                 uint32_t nb1,
                                 const float* s1_f32,
                                 const XQuantView& xq,
                                 bool exact_w1) noexcept {
    __m512 z = _mm512_setzero_ps();
    if (!exact_w1) {
        const __m512i lut = _mm512_load_si512(reinterpret_cast<const void*>(kE2m1VnniU8.data()));
        const __m512i m0f = _mm512_set1_epi8(0x0F);
        for (uint32_t b = 0u; b < nb1; ++b) {
            const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
            __m512i a0 = _mm512_set1_epi32(xq.x_corr[b]);
            __m512i a1 = _mm512_setzero_si512();
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t o = 32u * b + 8u * q;
                const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(t + 64u * q));
                const __m512i wl = _mm512_shuffle_epi8(lut, _mm512_and_si512(v, m0f));
                const __m512i wh = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f));
                a0 = _mm512_dpbusd_epi32(a0, wl, bcast4_zmm(xq.x_q8 + o));
                a1 = _mm512_dpbusd_epi32(a1, wh, bcast4_zmm(xq.x_q8 + o + 4u));
            }
            const __m512 sc = _mm512_mul_ps(_mm512_load_ps(s1_f32 + 16u * b), _mm512_set1_ps(xq.x_half_scale[b]));
            z = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a0, a1)), sc, z);
        }
        return z;
    }
    const __m512 tbl = _mm512_load_ps(kE2m1F32.data());
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t q = 0u; q < 4u; ++q) {
            const float* xf = xq.x_f32 + 32u * b + 8u * q;
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(t + 64u * q));
            a0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(v, tbl), _mm512_set1_ps(xf[0]), a0);
            a1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 8), tbl), _mm512_set1_ps(xf[1]), a1);
            a2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 16), tbl), _mm512_set1_ps(xf[2]), a2);
            a3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 24), tbl), _mm512_set1_ps(xf[3]), a3);
            a0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 4), tbl), _mm512_set1_ps(xf[4]), a0);
            a1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 12), tbl), _mm512_set1_ps(xf[5]), a1);
            a2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 20), tbl), _mm512_set1_ps(xf[6]), a2);
            a3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(v, 28), tbl), _mm512_set1_ps(xf[7]), a3);
        }
        const __m512 sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
        z = _mm512_fmadd_ps(sum, _mm512_load_ps(s1_f32 + 16u * b), z);
    }
    return z;
}

inline void w1_pair32_one_zmm(const uint8_t* gp,
                              uint32_t nb1,
                              const float* s1_a,
                              const float* s1_b,
                              const XQuantView& xq,
                              bool exact_w1,
                              __m512& za,
                              __m512& zb) noexcept {
    if (exact_w1) {
        za = w1_group16_one_zmm(gp, 512u, nb1, s1_a, xq, true);
        zb = w1_group16_one_zmm(gp + 256u, 512u, nb1, s1_b, xq, true);
        return;
    }
    za = _mm512_setzero_ps();
    zb = _mm512_setzero_ps();
    const __m512i lut = _mm512_load_si512(reinterpret_cast<const void*>(kE2m1VnniU8.data()));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* ta = gp + static_cast<size_t>(b) * 512u;
        const uint8_t* tb = ta + 256u;
        const __m512i corr = _mm512_set1_epi32(xq.x_corr[b]);
        __m512i aa0 = corr, aa1 = _mm512_setzero_si512();
        __m512i ab0 = corr, ab1 = _mm512_setzero_si512();
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t o = 32u * b + 8u * q;
            const __m512i x0 = bcast4_zmm(xq.x_q8 + o);
            const __m512i x1 = bcast4_zmm(xq.x_q8 + o + 4u);
            const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(ta + 64u * q));
            const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(tb + 64u * q));
            aa0 = _mm512_dpbusd_epi32(aa0, _mm512_shuffle_epi8(lut, _mm512_and_si512(va, m0f)), x0);
            aa1 = _mm512_dpbusd_epi32(aa1, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(va, 4), m0f)), x1);
            ab0 = _mm512_dpbusd_epi32(ab0, _mm512_shuffle_epi8(lut, _mm512_and_si512(vb, m0f)), x0);
            ab1 = _mm512_dpbusd_epi32(ab1, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(vb, 4), m0f)), x1);
        }
        const __m512 sx = _mm512_set1_ps(xq.x_half_scale[b]);
        za = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(aa0, aa1)), _mm512_mul_ps(_mm512_load_ps(s1_a + 16u * b), sx), za);
        zb = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(ab0, ab1)), _mm512_mul_ps(_mm512_load_ps(s1_b + 16u * b), sx), zb);
    }
}

template <uint32_t NAct>
inline void w1_group16_batch_zmm_n(const uint8_t* gp,
                                   uint32_t tile_stride,
                                   uint32_t nb1,
                                   const float* s1_f32,
                                   const XQuantView* xqs,
                                   __m512* zs) noexcept {
    for (uint32_t i = 0u; i < NAct; ++i) zs[i] = _mm512_setzero_ps();
    const __m512i lut = _mm512_load_si512(reinterpret_cast<const void*>(kE2m1VnniU8.data()));
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    for (uint32_t b = 0u; b < nb1; ++b) {
        const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
        __m512i a0[NAct], a1[NAct];
        for (uint32_t i = 0u; i < NAct; ++i) {
            a0[i] = _mm512_set1_epi32(xqs[i].x_corr[b]);
            a1[i] = _mm512_setzero_si512();
        }
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t o = 32u * b + 8u * q;
            const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(t + 64u * q));
            const __m512i wl = _mm512_shuffle_epi8(lut, _mm512_and_si512(v, m0f));
            const __m512i wh = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v, 4), m0f));
            for (uint32_t i = 0u; i < NAct; ++i) {
                a0[i] = _mm512_dpbusd_epi32(a0[i], wl, bcast4_zmm(xqs[i].x_q8 + o));
                a1[i] = _mm512_dpbusd_epi32(a1[i], wh, bcast4_zmm(xqs[i].x_q8 + o + 4u));
            }
        }
        const __m512 sb = _mm512_load_ps(s1_f32 + 16u * b);
        for (uint32_t i = 0u; i < NAct; ++i) {
            const __m512 sc = _mm512_mul_ps(sb, _mm512_set1_ps(xqs[i].x_half_scale[b]));
            zs[i] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(a0[i], a1[i])), sc, zs[i]);
        }
    }
}

inline void w1_group16_batch_zmm(const uint8_t* gp,
                                 uint32_t tile_stride,
                                 uint32_t nb1,
                                 const float* s1_f32,
                                 const XQuantView* xqs,
                                 uint32_t n_act,
                                 bool exact_w1,
                                 __m512* zs) noexcept {
    if (exact_w1) {
        for (uint32_t i = 0u; i < n_act; ++i) {
            zs[i] = w1_group16_one_zmm(gp, tile_stride, nb1, s1_f32, xqs[i], true);
        }
        return;
    }
    switch (n_act) {
        case 2u: w1_group16_batch_zmm_n<2u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        case 3u: w1_group16_batch_zmm_n<3u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        case 4u: w1_group16_batch_zmm_n<4u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        case 5u: w1_group16_batch_zmm_n<5u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        case 6u: w1_group16_batch_zmm_n<6u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        case 7u: w1_group16_batch_zmm_n<7u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        case 8u: w1_group16_batch_zmm_n<8u>(gp, tile_stride, nb1, s1_f32, xqs, zs); break;
        default: zs[0] = w1_group16_one_zmm(gp, tile_stride, nb1, s1_f32, xqs[0], false); break;
    }
}

inline void w1_short_one_zmm(const uint8_t* gp, uint32_t r, uint32_t nb1,
                             const float* s1_f32, const XQuantView& xq, float* z_out) noexcept {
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

template <int N, bool First, bool Last>
inline void w2_pass_zmm(float* acc, float* out, const float* s2, float weight,
                        const uint8_t* const* cols, const float* hv, uint32_t latent_dim) noexcept {
    const __m512 tbl = _mm512_load_ps(kE2m1F32.data());
    const __m512 wv = _mm512_set1_ps(weight);
    const uint32_t n_chunks = latent_dim >> 5;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t base = 32u * c;
        __m512 lo, hi;
        if constexpr (First) {
            lo = _mm512_setzero_ps();
            hi = lo;
        } else {
            lo = _mm512_load_ps(acc + base);
            hi = _mm512_load_ps(acc + base + 16u);
        }
        for (int n = 0; n < N; ++n) {
            const __m512 hvn = _mm512_set1_ps(hv[n]);
            const __m512i ix = _mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(cols[n] + 16u * c)));
            const __m512 w_lo = _mm512_permutexvar_ps(ix, tbl);
            const __m512 w_hi = _mm512_permutexvar_ps(_mm512_srli_epi32(ix, 4), tbl);
            lo = _mm512_fmadd_ps(w_lo, hvn, lo);
            hi = _mm512_fmadd_ps(w_hi, hvn, hi);
        }
        if constexpr (Last) {
            const __m512 sc_lo = _mm512_mul_ps(_mm512_load_ps(s2 + base), wv);
            const __m512 sc_hi = _mm512_mul_ps(_mm512_load_ps(s2 + base + 16u), wv);
            _mm512_storeu_ps(out + base,       _mm512_fmadd_ps(lo, sc_lo, _mm512_loadu_ps(out + base)));
            _mm512_storeu_ps(out + base + 16u, _mm512_fmadd_ps(hi, sc_hi, _mm512_loadu_ps(out + base + 16u)));
        } else {
            _mm512_store_ps(acc + base, lo);
            _mm512_store_ps(acc + base + 16u, hi);
        }
    }
}

template <int N>
inline void w2_pass_n_zmm(bool first, bool last, float* acc, float* out, const float* s2,
                          float weight, const uint8_t* const* cols, const float* hv, uint32_t latent_dim) noexcept {
    if (first) {
        if (last) w2_pass_zmm<N, true, true>(acc, out, s2, weight, cols, hv, latent_dim);
        else      w2_pass_zmm<N, true, false>(acc, out, s2, weight, cols, hv, latent_dim);
    } else {
        if (last) w2_pass_zmm<N, false, true>(acc, out, s2, weight, cols, hv, latent_dim);
        else      w2_pass_zmm<N, false, false>(acc, out, s2, weight, cols, hv, latent_dim);
    }
}

inline void w2_block_one_zmm(float* acc, float* out, const float* s2, float weight,
                             const uint8_t* col_base, size_t col_stride, const float* hg,
                             uint32_t mask, uint32_t latent_dim,
                             const uint8_t*& pf_cur, const uint8_t* pf_end) noexcept {
    if (mask == 0u) return;
    const uint8_t* cols[32];
    float hv[32];
    int n = 0;
    while (mask != 0u) {
        const uint32_t j = ctz32_zmm(mask);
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
        prefetch_step_zmm(pf_cur, pf_end, 4 * nc);
        switch (nc) {
            case 8: w2_pass_n_zmm<8>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
            case 4: w2_pass_n_zmm<4>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
            case 2: w2_pass_n_zmm<2>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
            default: w2_pass_n_zmm<1>(first, last, acc, out, s2, weight, cols + k, hv + k, latent_dim); break;
        }
        k += nc;
        first = false;
    }
}

// FUSED multi-token W2 active-column union (`hm_all`) in 512-bit AVX-512 — chunk-OUTER, zero-spill!
// With 32 ZMM registers, ALL `2 * NAct <= 16` accumulators stay in registers across every active column.
template <uint32_t NAct>
inline void w2_block_fused_batch_zmm_n(TaskScratch& scratch, float* const* outs, const float* weights,
                                       const float* s2, const uint8_t* col_base, size_t col_stride,
                                       uint32_t hg_off, const uint32_t* tok_masks, uint32_t union_mask,
                                       uint32_t latent_dim, const uint8_t*& pf_cur, const uint8_t* pf_end) noexcept {
    const uint8_t* cols[32];
    uint32_t col_hj[32];
    int n_cols = 0;
    uint32_t m = union_mask;
    while (m != 0u) {
        const uint32_t j = ctz32_zmm(m);
        m &= m - 1u;
        cols[n_cols] = col_base + col_stride * j;
        col_hj[n_cols] = hg_off + j;
        ++n_cols;
    }
    if (n_cols == 0) return;

    const __m512 tbl = _mm512_load_ps(kE2m1F32.data());
    const uint32_t n_chunks = latent_dim >> 5;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        const uint32_t base = 32u * c;
        if ((c & 3u) == 0u) prefetch_step_zmm(pf_cur, pf_end, 4);
        __m512 lo[NAct], hi[NAct];
        for (uint32_t i = 0u; i < NAct; ++i) {
            lo[i] = _mm512_setzero_ps();
            hi[i] = _mm512_setzero_ps();
        }
        for (int ci = 0; ci < n_cols; ++ci) {
            const __m512i ix = _mm512_cvtepu8_epi32(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(cols[ci] + 16u * c)));
            const __m512 w_lo = _mm512_permutexvar_ps(ix, tbl);
            const __m512 w_hi = _mm512_permutexvar_ps(_mm512_srli_epi32(ix, 4), tbl);
            const uint32_t hj = col_hj[ci];
            for (uint32_t i = 0u; i < NAct; ++i) {
                const __m512 hv = _mm512_set1_ps(scratch.hg[i][hj]);
                lo[i] = _mm512_fmadd_ps(w_lo, hv, lo[i]);
                hi[i] = _mm512_fmadd_ps(w_hi, hv, hi[i]);
            }
        }
        const __m512 sc_lo = _mm512_load_ps(s2 + base);
        const __m512 sc_hi = _mm512_load_ps(s2 + base + 16u);
        for (uint32_t i = 0u; i < NAct; ++i) {
            if (tok_masks[i] == 0u) continue;
            const __m512 wi = _mm512_set1_ps(weights[i]);
            float* out = outs[i] + base;
            _mm512_storeu_ps(out,       _mm512_fmadd_ps(lo[i], _mm512_mul_ps(sc_lo, wi), _mm512_loadu_ps(out)));
            _mm512_storeu_ps(out + 16u, _mm512_fmadd_ps(hi[i], _mm512_mul_ps(sc_hi, wi), _mm512_loadu_ps(out + 16u)));
        }
    }
}

inline void w2_block_fused_batch_zmm(TaskScratch& scratch, float* const* outs, const float* weights,
                                     uint32_t n_act, const float* s2, const uint8_t* col_base,
                                     size_t col_stride, uint32_t hg_off, const uint32_t* tok_masks,
                                     uint32_t union_mask, uint32_t latent_dim,
                                     const uint8_t*& pf_cur, const uint8_t* pf_end) noexcept {
    if (union_mask == 0u) return;
    if (n_act == 1u) {
        w2_block_one_zmm(scratch.acc, outs[0], s2, weights[0], col_base, col_stride,
                         scratch.hg[0] + hg_off, tok_masks[0], latent_dim, pf_cur, pf_end);
        return;
    }
    switch (n_act) {
        case 2u: w2_block_fused_batch_zmm_n<2u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 3u: w2_block_fused_batch_zmm_n<3u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 4u: w2_block_fused_batch_zmm_n<4u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 5u: w2_block_fused_batch_zmm_n<5u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 6u: w2_block_fused_batch_zmm_n<6u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 7u: w2_block_fused_batch_zmm_n<7u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        case 8u: w2_block_fused_batch_zmm_n<8u>(scratch, outs, weights, s2, col_base, col_stride, hg_off, tok_masks, union_mask, latent_dim, pf_cur, pf_end); break;
        default: break;
    }
}

inline void prefetch_w2_cols_zmm(const uint8_t* col_base,
                                 size_t col_stride,
                                 uint64_t hm_union) noexcept {
    while (hm_union != 0ull) {
        const uint32_t k = ctz64_zmm(hm_union);
        hm_union &= hm_union - 1ull;
        const uint8_t* c = col_base + col_stride * k;
        for (size_t off = 0u; off < col_stride; off += 64u) {
            _mm_prefetch(reinterpret_cast<const char*>(c + off), _MM_HINT_T0);
        }
    }
}

inline void reduce_add_avx512(float* dst, const float* const* srcs, uint32_t n_srcs, size_t n_floats) {
    if (n_srcs == 0u || n_floats == 0u) {
        if (dst && n_floats > 0u) std::memset(dst, 0, n_floats * sizeof(float));
        return;
    }
    if (n_srcs == 1u) {
        std::memcpy(dst, srcs[0], n_floats * sizeof(float));
        return;
    }
    const size_t n_vec = n_floats & ~size_t{15u};
    const uint32_t first_k = (n_srcs < 4u) ? n_srcs : 4u;
    const float* s0 = srcs[0];
    const float* s1 = srcs[1];
    const float* s2 = (first_k > 2u) ? srcs[2] : nullptr;
    const float* s3 = (first_k > 3u) ? srcs[3] : nullptr;
    for (size_t i = 0u; i < n_vec; i += 16u) {
        __m512 sum = _mm512_add_ps(_mm512_loadu_ps(s0 + i), _mm512_loadu_ps(s1 + i));
        if (s2) sum = _mm512_add_ps(sum, _mm512_loadu_ps(s2 + i));
        if (s3) sum = _mm512_add_ps(sum, _mm512_loadu_ps(s3 + i));
        _mm512_storeu_ps(dst + i, sum);
    }
    for (size_t i = n_vec; i < n_floats; ++i) {
        float sum = s0[i] + s1[i];
        if (s2) sum += s2[i];
        if (s3) sum += s3[i];
        dst[i] = sum;
    }
    for (uint32_t k = first_k; k < n_srcs; k += 4u) {
        const uint32_t rem = (n_srcs - k < 4u) ? (n_srcs - k) : 4u;
        const float* p0 = srcs[k];
        const float* p1 = (rem > 1u) ? srcs[k + 1u] : nullptr;
        const float* p2 = (rem > 2u) ? srcs[k + 2u] : nullptr;
        const float* p3 = (rem > 3u) ? srcs[k + 3u] : nullptr;
        for (size_t i = 0u; i < n_vec; i += 16u) {
            __m512 sum = _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(p0 + i));
            if (p1) sum = _mm512_add_ps(sum, _mm512_loadu_ps(p1 + i));
            if (p2) sum = _mm512_add_ps(sum, _mm512_loadu_ps(p2 + i));
            if (p3) sum = _mm512_add_ps(sum, _mm512_loadu_ps(p3 + i));
            _mm512_storeu_ps(dst + i, sum);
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

inline void accum_add_avx512(float* dst, const float* src, size_t n_floats) {
    const size_t n_vec = n_floats & ~size_t{15u};
    for (size_t i = 0u; i < n_vec; i += 16u) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
    for (size_t i = n_vec; i < n_floats; ++i) dst[i] += src[i];
}

void run_task_one_avx512(TaskScratch& scratch, const XQuantView& xq, const uint8_t* rec,
                         uint32_t task_u, float weight, float* out_f32, float clamp_scale,
                         bool exact_w1, const uint8_t* pf_cur, const uint8_t* pf_end) {
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    const uint32_t latent = hdr.latent_dim;
    const uint32_t nb1 = latent >> 5;
    const size_t col_stride = latent >> 1;

    const uint64_t m = rd64(rec + hdr.mask_off + 8u * task_u);
    const uint32_t p0 = rd16(rec + hdr.prefix_off + 2u * task_u);
    const uint32_t n = popcnt64_zmm(m);
    if (n == 0u) return;

    const uint8_t* tc = rec + hdr.w1_off + col_stride * p0;
    const uint8_t* sp = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * task_u);
    const uint8_t* sp_end = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * (task_u + 1u));
    for (const uint8_t* p = sp; p < sp_end; p += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    }

    uint64_t hm = 0ull;
    const __m512 zero = _mm512_setzero_ps();
    const uint32_t full = n >> 4;
    const uint32_t pairs = full >> 1;

    for (uint32_t p = 0u; p < pairs; ++p) {
        sp += unpack_scale_unit_f32_avx512(sp, nb1, scratch.s1[0]);
        sp += unpack_scale_unit_f32_avx512(sp, nb1, scratch.s1[1]);
        __m512 za, zb;
        w1_pair32_one_zmm(tc + static_cast<size_t>(p) * nb1 * 512u, nb1,
                          scratch.s1[0], scratch.s1[1], xq, exact_w1, za, zb);
        const __m512 ha = act_ps_avx512(za, clamp_scale);
        const __m512 hb = act_ps_avx512(zb, clamp_scale);
        _mm512_store_ps(scratch.hg[0] + 32u * p,       ha);
        _mm512_store_ps(scratch.hg[0] + 32u * p + 16u, hb);
        const uint32_t ma = static_cast<uint32_t>(_mm512_cmp_ps_mask(ha, zero, _CMP_GT_OQ));
        const uint32_t mb = static_cast<uint32_t>(_mm512_cmp_ps_mask(hb, zero, _CMP_GT_OQ));
        hm |= (static_cast<uint64_t>(ma | (mb << 16))) << (32u * p);
    }

    for (uint32_t gi = 2u * pairs; 16u * gi < n; ++gi) {
        const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
        sp += unpack_scale_unit_f32_avx512(sp, nb1, scratch.s1[0]);
        const uint8_t* gp = tc + static_cast<size_t>(gi) * nb1 * 256u;
        if (r == 16u) {
            const __m512 z = w1_group16_one_zmm(gp, 256u, nb1, scratch.s1[0], xq, exact_w1);
            const __m512 h = act_ps_avx512(z, clamp_scale);
            _mm512_store_ps(scratch.hg[0] + 16u * gi, h);
            hm |= static_cast<uint64_t>(_mm512_cmp_ps_mask(h, zero, _CMP_GT_OQ)) << (16u * gi);
        } else {
            float zt[16];
            w1_short_one_zmm(gp, r, nb1, scratch.s1[0], xq, zt);
            for (uint32_t lr = 0u; lr < r; ++lr) {
                const float hv = fast_clamped_relu2_scalar(zt[lr], clamp_scale);
                scratch.hg[0][16u * gi + lr] = hv;
                if (hv > 0.0f) hm |= 1ull << (16u * gi + lr);
            }
        }
    }

    if (hm == 0ull) {
        prefetch_step_zmm(pf_cur, pf_end, 16);
        return;
    }

    const uint32_t na = popcnt32_zmm(static_cast<uint32_t>(m));
    const uint32_t nb = n - na;
    const uint32_t v2 = latent >> 4;
    const uint32_t ma = (na > 0u) ? static_cast<uint32_t>(hm & ((1ull << na) - 1ull)) : 0u;
    const uint32_t mb = (nb > 0u) ? static_cast<uint32_t>((hm >> na) & ((1ull << nb) - 1ull)) : 0u;

    if (na > 0u) {
        if (ma != 0u) sp += unpack_scale_unit_f32_avx512(sp, v2, scratch.s2[0]);
        else          sp += scale_unit_bytes(sp, v2);
    }
    if (nb > 0u && mb != 0u) {
        sp += unpack_scale_unit_f32_avx512(sp, v2, scratch.s2[1]);
    }

    const uint8_t* c2 = rec + hdr.w2_off + col_stride * p0;
    prefetch_w2_cols_zmm(c2, col_stride, hm);
    w2_block_one_zmm(scratch.acc, out_f32, scratch.s2[0], weight, c2, col_stride,
                     scratch.hg[0], ma, latent, pf_cur, pf_end);
    w2_block_one_zmm(scratch.acc, out_f32, scratch.s2[1], weight, c2 + col_stride * na, col_stride,
                     scratch.hg[0] + na, mb, latent, pf_cur, pf_end);
}

void run_task_batch_avx512(TaskScratch& scratch, const XQuantView* xqs, const float* weights,
                           uint32_t n_act, const uint8_t* rec, uint32_t task_u,
                           float* const* outs_f32, float clamp_scale, bool exact_w1,
                           const uint8_t* pf_cur, const uint8_t* pf_end) {
    if (n_act == 1u) {
        run_task_one_avx512(scratch, xqs[0], rec, task_u, weights[0], outs_f32[0],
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
    const uint32_t n = popcnt64_zmm(m);
    if (n == 0u) return;

    const uint8_t* tc = rec + hdr.w1_off + col_stride * p0;
    const uint8_t* sp = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * task_u);
    const uint8_t* sp_end = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * (task_u + 1u));
    for (const uint8_t* p = sp; p < sp_end; p += 64) {
        _mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
    }

    uint64_t hm[kMaxStackBatch]{};
    const __m512 zero = _mm512_setzero_ps();
    const uint32_t full = n >> 4;
    const uint32_t pairs = full >> 1;

    for (uint32_t p = 0u; p < pairs; ++p) {
        sp += unpack_scale_unit_f32_avx512(sp, nb1, scratch.s1[0]);
        sp += unpack_scale_unit_f32_avx512(sp, nb1, scratch.s1[1]);
        const uint8_t* base_p = tc + static_cast<size_t>(p) * nb1 * 512u;
        __m512 za[kMaxStackBatch], zb[kMaxStackBatch];
        w1_group16_batch_zmm(base_p, 512u, nb1, scratch.s1[0], xqs, n_act, exact_w1, za);
        w1_group16_batch_zmm(base_p + 256u, 512u, nb1, scratch.s1[1], xqs, n_act, exact_w1, zb);
        for (uint32_t i = 0u; i < n_act; ++i) {
            const __m512 ha = act_ps_avx512(za[i], clamp_scale);
            const __m512 hb = act_ps_avx512(zb[i], clamp_scale);
            _mm512_store_ps(scratch.hg[i] + 32u * p,       ha);
            _mm512_store_ps(scratch.hg[i] + 32u * p + 16u, hb);
            const uint32_t ma = static_cast<uint32_t>(_mm512_cmp_ps_mask(ha, zero, _CMP_GT_OQ));
            const uint32_t mb = static_cast<uint32_t>(_mm512_cmp_ps_mask(hb, zero, _CMP_GT_OQ));
            hm[i] |= (static_cast<uint64_t>(ma | (mb << 16))) << (32u * p);
        }
    }

    for (uint32_t gi = 2u * pairs; 16u * gi < n; ++gi) {
        const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
        sp += unpack_scale_unit_f32_avx512(sp, nb1, scratch.s1[0]);
        const uint8_t* gp = tc + static_cast<size_t>(gi) * nb1 * 256u;
        if (r == 16u) {
            __m512 zs[kMaxStackBatch];
            w1_group16_batch_zmm(gp, 256u, nb1, scratch.s1[0], xqs, n_act, exact_w1, zs);
            for (uint32_t i = 0u; i < n_act; ++i) {
                const __m512 h = act_ps_avx512(zs[i], clamp_scale);
                _mm512_store_ps(scratch.hg[i] + 16u * gi, h);
                hm[i] |= static_cast<uint64_t>(_mm512_cmp_ps_mask(h, zero, _CMP_GT_OQ)) << (16u * gi);
            }
        } else {
            for (uint32_t i = 0u; i < n_act; ++i) {
                float zt[16];
                w1_short_one_zmm(gp, r, nb1, scratch.s1[0], xqs[i], zt);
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
        prefetch_step_zmm(pf_cur, pf_end, 16);
        return;
    }

    const uint32_t na = popcnt32_zmm(static_cast<uint32_t>(m));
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
        if (ma_union != 0u) sp += unpack_scale_unit_f32_avx512(sp, v2, scratch.s2[0]);
        else                sp += scale_unit_bytes(sp, v2);
    }
    if (nb > 0u && mb_union != 0u) {
        sp += unpack_scale_unit_f32_avx512(sp, v2, scratch.s2[1]);
    }

    const uint8_t* c2 = rec + hdr.w2_off + col_stride * p0;
    prefetch_w2_cols_zmm(c2, col_stride, hm_all);
    w2_block_fused_batch_zmm(scratch, outs_f32, weights, n_act, scratch.s2[0],
                             c2, col_stride, 0u, ma_tok, ma_union, latent, pf_cur, pf_end);
    w2_block_fused_batch_zmm(scratch, outs_f32, weights, n_act, scratch.s2[1],
                             c2 + col_stride * na, col_stride, na, mb_tok, mb_union, latent, pf_cur, pf_end);
}

void run_raw_one_avx512(const uint8_t* raw_slot, const XQuantView& xq,
                        uint32_t latent_dim, uint32_t inter_dim,
                        uint32_t task_u, uint32_t num_tasks,
                        float weight, float* out_f32, float clamp_scale, bool exact_w1) {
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
        const __m256i s = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x);
        const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        const __m128i s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
        return _mm_cvtsi128_si32(s32);
    };

    alignas(64) float h_f32[32];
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

constexpr KernelOps kOpsAvx512{
    &run_task_one_avx512,
    &run_task_batch_avx512,
    &run_raw_one_avx512,
    &reduce_add_avx512,
    &accum_add_avx512,
};

}  // namespace

const KernelOps& kernel_ops_avx512() { return kOpsAvx512; }
#else
const KernelOps& kernel_ops_avx512() { return kernel_ops_avxvnni(); }
#endif

}  // namespace extensa::ops::mxfp4_detail
