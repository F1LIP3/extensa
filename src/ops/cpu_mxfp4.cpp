// SOTA CPU MXFP4 routed expert engine:
//   - 100% lossless MXC2 compact codec (dead-unit pruning + column-major W2 + UE8M0 scale palettes)
//   - 64-task fine-grained lock-free work-stealing pool with WaitPkg (UMWAIT/TPAUSE), caller-as-worker-0,
//     hybrid P/E-core topology (excluding off-L3 LP-E cores), E-core tail guard, and WarmList L3 pre-warming
//   - Portable 3-ISA dispatch (AVX-512-VNNI / AVX-VNNI / AVX2-FMA / Scalar) on Linux GCC/Clang & Windows MSVC.

#include "extensa/ops/cpu_mxfp4.hpp"
#include "extensa/ops/detail/cpu_mxfp4_internal.hpp"
#include "extensa/ops/detail/cpu_nvfp4_internal.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define EXTENSA_CPU_MXFP4_X86 1
#else
#define EXTENSA_CPU_MXFP4_X86 0
#endif

namespace extensa::ops {

using namespace mxfp4_detail;

struct CpuMxfp4Pool::AlignedScratch {
    TaskScratch scratch{};
    bool touched{false};
    CpuSpinMode spin_mode{CpuSpinMode::Auto};
};

#if EXTENSA_CPU_MXFP4_X86 && (defined(__GNUC__) || defined(__clang__))
#define EXTENSA_CODEC_HAS_AVX2 1
#define EXTENSA_CODEC_AVX2_ATTR __attribute__((target("avx2")))
#define EXTENSA_CODEC_AVX2_ENTRY __attribute__((noinline, target("avx2")))
#elif EXTENSA_CPU_MXFP4_X86 && defined(_MSC_VER) && defined(__AVX2__)
#define EXTENSA_CODEC_HAS_AVX2 1
#define EXTENSA_CODEC_AVX2_ATTR
#define EXTENSA_CODEC_AVX2_ENTRY __declspec(noinline)
#else
#define EXTENSA_CODEC_HAS_AVX2 0
#endif

namespace {

constexpr uint32_t kMaxPoolThreads = 16u;
constexpr uint32_t kMaxTasksPerExpert = 1024u;
constexpr uint32_t kMaxCompactTasks = 1024u;

inline void cpu_pause() noexcept {
#if EXTENSA_CPU_MXFP4_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

#if EXTENSA_CODEC_HAS_AVX2
inline uint32_t ctz32_scalar(uint32_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctz(x));
#endif
}
#endif

inline uint32_t ctz64_scalar(uint64_t x) noexcept {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return static_cast<uint32_t>(idx);
#else
    return static_cast<uint32_t>(__builtin_ctzll(x));
#endif
}

inline uint32_t popcnt32_scalar(uint32_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt(x));
#else
    return static_cast<uint32_t>(__builtin_popcount(x));
#endif
}

inline uint32_t popcnt64_scalar(uint64_t x) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(__popcnt64(x));
#else
    return static_cast<uint32_t>(__builtin_popcountll(x));
#endif
}

#if EXTENSA_CODEC_HAS_AVX2
inline uint64_t spread_bits32(uint32_t x) noexcept {
    uint64_t v = x;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFull;
    v = (v | (v << 8))  & 0x00FF00FF00FF00FFull;
    v = (v | (v << 4))  & 0x0F0F0F0F0F0F0F0Full;
    v = (v | (v << 2))  & 0x3333333333333333ull;
    v = (v | (v << 1))  & 0x5555555555555555ull;
    return v;
}
#endif

inline uint32_t repack_w1_u32_encode(uint32_t w) noexcept {
    const uint32_t t = (w & 0xFF0000FFu) | ((w & 0x0000FF00u) << 8) | ((w & 0x00FF0000u) >> 8);
    return (t & 0xF00FF00Fu) | ((t & 0x00F000F0u) << 4) | ((t & 0x0F000F00u) >> 4);
}

inline uint32_t repack_w1_u32_decode(uint32_t w) noexcept {
    const uint32_t t = (w & 0xF00FF00Fu) | ((w & 0x00F000F0u) << 4) | ((w & 0x0F000F00u) >> 4);
    return (t & 0xFF0000FFu) | ((t & 0x0000FF00u) << 8) | ((t & 0x00FF0000u) >> 8);
}

#if EXTENSA_CODEC_HAS_AVX2
bool codec_cpu_has_avx2() noexcept {
    static const bool supported = []() noexcept -> bool {
        const uint32_t max_leaf = cpu_nvfp4_detail::cpuid_max_leaf();
        if (max_leaf < 7u) return false;
        uint32_t eax1 = 0u, ebx1 = 0u, ecx1 = 0u, edx1 = 0u;
        cpu_nvfp4_detail::query_cpuid(1u, 0u, eax1, ebx1, ecx1, edx1);
        const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
        const bool has_avx = (ecx1 & (1u << 28)) != 0u;
        if (!has_osxsave || !has_avx) return false;
#if defined(_MSC_VER)
        const uint64_t xcr0 = _xgetbv(0);
#else
        uint32_t xlo = 0u, xhi = 0u;
        __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
        const uint64_t xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
        if ((xcr0 & 0x6ull) != 0x6ull) return false;
        uint32_t eax7 = 0u, ebx7 = 0u, ecx7 = 0u, edx7 = 0u;
        cpu_nvfp4_detail::query_cpuid(7u, 0u, eax7, ebx7, ecx7, edx7);
        return (ebx7 & (1u << 5)) != 0u;
    }();
    return supported;
}
#endif

size_t checked_slot_bytes(uint32_t latent_dim, uint32_t inter_dim) {
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 32u) != 0u) {
        throw std::invalid_argument("MXFP4 dimensions must be positive multiples of 32");
    }
    const uint64_t bytes = static_cast<uint64_t>(inter_dim) * (latent_dim / 2u)
                         + static_cast<uint64_t>(inter_dim) * (latent_dim / 32u)
                         + static_cast<uint64_t>(latent_dim) * (inter_dim / 2u)
                         + static_cast<uint64_t>(latent_dim) * (inter_dim / 32u);
    if (bytes > static_cast<uint64_t>(SIZE_MAX)) {
        throw std::overflow_error("MXFP4 expert slot size overflows size_t");
    }
    return static_cast<size_t>(bytes);
}

inline float bf16_to_f32(uint16_t value) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(value) << 16);
}

inline float e2m1_value(uint8_t nibble) noexcept {
    return static_cast<float>(kE2m1Doubled[nibble & 0x0Fu]) * 0.5f;
}

inline uint8_t read_nibble(const uint8_t* ptr, uint32_t idx) noexcept {
    const uint8_t byte = ptr[idx >> 1];
    return (idx & 1u) == 0u ? (byte & 0x0Fu) : (byte >> 4);
}

// Fast width-specialized scalar index packer (inv[vals[i]] must be populated for all values in vals).
inline void pack_scale_indices_scalar(uint8_t* idx_dst,
                                      const uint8_t* vals,
                                      uint32_t num_vecs,
                                      uint32_t w,
                                      const uint8_t* inv) noexcept {
    if (w == 1u) {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint8_t* row = vals + static_cast<size_t>(v) * 16u;
            uint32_t bits = 0u;
            for (uint32_t l = 0u; l < 16u; ++l) bits |= static_cast<uint32_t>(inv[row[l]]) << l;
            const uint16_t out16 = static_cast<uint16_t>(bits);
            std::memcpy(idx_dst + static_cast<size_t>(v) * 2u, &out16, 2u);
        }
    } else if (w == 2u) {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint8_t* row = vals + static_cast<size_t>(v) * 16u;
            uint32_t bits = 0u;
            for (uint32_t l = 0u; l < 16u; ++l) bits |= static_cast<uint32_t>(inv[row[l]]) << (2u * l);
            std::memcpy(idx_dst + static_cast<size_t>(v) * 4u, &bits, 4u);
        }
    } else if (w == 3u) {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint8_t* row = vals + static_cast<size_t>(v) * 16u;
            uint64_t bits = 0ull;
            for (uint32_t l = 0u; l < 16u; ++l) bits |= static_cast<uint64_t>(inv[row[l]]) << (3u * l);
            std::memcpy(idx_dst + static_cast<size_t>(v) * 6u, &bits, 6u);
        }
    } else {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            const uint8_t* row = vals + static_cast<size_t>(v) * 16u;
            uint64_t bits = 0ull;
            for (uint32_t l = 0u; l < 16u; ++l) bits |= static_cast<uint64_t>(inv[row[l]]) << (4u * l);
            std::memcpy(idx_dst + static_cast<size_t>(v) * 8u, &bits, 8u);
        }
    }
}

// Pack `num_vecs` vectors of 16 UE8M0 scale bytes (`vals[0..16*num_vecs-1]`) using optimal palette width
// w in {0, 1, 2, 3, 4, 8}. Returns bytes written and sets `*out_w`. Portable scalar path (zero 256B memsets).
size_t pack_scale_unit_scalar(uint8_t* dst, const uint8_t* vals, uint32_t num_vecs, uint32_t* out_w) noexcept {
    const uint32_t total = num_vecs * 16u;
    if (total == 0u) {
        dst[0] = 0u;
        dst[1] = 0u;
        if (out_w) *out_w = 0u;
        return 2u;
    }
    uint64_t present[4]{0ull, 0ull, 0ull, 0ull};
    for (uint32_t i = 0u; i < total; ++i) {
        const uint8_t v = vals[i];
        present[v >> 6] |= 1ull << (v & 63u);
    }
    const uint32_t n_distinct = popcnt64_scalar(present[0]) + popcnt64_scalar(present[1])
                              + popcnt64_scalar(present[2]) + popcnt64_scalar(present[3]);
    if (n_distinct <= 1u) {
        dst[0] = 0u;
        dst[1] = vals[0];
        if (out_w) *out_w = 0u;
        return 2u;
    }
    if (n_distinct > 16u) {
        dst[0] = 8u;
        std::memcpy(dst + 1u, vals, total);
        if (out_w) *out_w = 8u;
        return 1u + static_cast<size_t>(total);
    }

    uint8_t pal[16];
    uint8_t inv[256];
    uint32_t pi = 0u;
    for (uint32_t word = 0u; word < 4u; ++word) {
        for (uint64_t bits = present[word]; bits != 0ull; bits &= bits - 1ull) {
            const uint8_t val = static_cast<uint8_t>((word << 6) | ctz64_scalar(bits));
            pal[pi] = val;
            inv[val] = static_cast<uint8_t>(pi);
            ++pi;
        }
    }
    uint32_t w = 1u;
    while ((1u << w) < n_distinct) ++w;
    const uint32_t np = 1u << w;

    dst[0] = static_cast<uint8_t>(w);
    std::memcpy(dst + 1u, pal, n_distinct);
    if (np > n_distinct) {
        std::memset(dst + 1u + n_distinct, pal[n_distinct - 1u], np - n_distinct);
    }
    pack_scale_indices_scalar(dst + 1u + np, vals, num_vecs, w, inv);
    if (out_w) *out_w = w;
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(2u * w) * num_vecs;
}

size_t unpack_scale_unit_u8_scalar(const uint8_t* src, uint32_t num_vecs, uint8_t* dst_u8) noexcept {
    const uint32_t w = src[0];
    const uint32_t total = num_vecs * 16u;
    if (w == 0u) {
        std::memset(dst_u8, src[1], total);
        return 2u;
    }
    if (w == 8u) {
        std::memcpy(dst_u8, src + 1u, total);
        return 1u + static_cast<size_t>(total);
    }
    const uint32_t np = 1u << w;
    const uint8_t* pal = src + 1u;
    const uint8_t* idx = pal + np;
    if (w == 1u) {
        const uint8_t p0 = pal[0], p1 = pal[1];
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint16_t bits = 0u;
            std::memcpy(&bits, idx + static_cast<size_t>(v) * 2u, 2u);
            uint8_t* out = dst_u8 + static_cast<size_t>(v) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) out[l] = ((bits >> l) & 1u) ? p1 : p0;
        }
    } else if (w == 2u) {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint32_t bits = 0u;
            std::memcpy(&bits, idx + static_cast<size_t>(v) * 4u, 4u);
            uint8_t* out = dst_u8 + static_cast<size_t>(v) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) out[l] = pal[(bits >> (2u * l)) & 3u];
        }
    } else if (w == 3u) {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint64_t bits = 0ull;
            std::memcpy(&bits, idx + static_cast<size_t>(v) * 6u, 6u);
            uint8_t* out = dst_u8 + static_cast<size_t>(v) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) out[l] = pal[(bits >> (3u * l)) & 7u];
        }
    } else {
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint64_t bits = 0ull;
            std::memcpy(&bits, idx + static_cast<size_t>(v) * 8u, 8u);
            uint8_t* out = dst_u8 + static_cast<size_t>(v) * 16u;
            for (uint32_t l = 0u; l < 16u; ++l) out[l] = pal[(bits >> (4u * l)) & 15u];
        }
    }
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(2u * w) * num_vecs;
}

#if EXTENSA_CODEC_HAS_AVX2

// Dual-lane 16x16 in-lane byte transpose:
// Input:  in[0..15] where lane0 has row i, cols 0..15 and lane1 has row i, cols 16..31.
// Output: out[0..15] where lane0 has col j (rows 0..15) and lane1 has col 16+j (rows 0..15).
EXTENSA_CODEC_AVX2_ATTR inline void transpose_16x32_inlane_avx2(const __m256i* in, __m256i* out) noexcept {
    __m256i t0[16];
    for (int p = 0; p < 8; ++p) {
        t0[2 * p + 0] = _mm256_unpacklo_epi8(in[2 * p], in[2 * p + 1]);
        t0[2 * p + 1] = _mm256_unpackhi_epi8(in[2 * p], in[2 * p + 1]);
    }
    __m256i t1[16];
    for (int g = 0; g < 4; ++g) {
        t1[4 * g + 0] = _mm256_unpacklo_epi16(t0[4 * g + 0], t0[4 * g + 2]);
        t1[4 * g + 1] = _mm256_unpackhi_epi16(t0[4 * g + 0], t0[4 * g + 2]);
        t1[4 * g + 2] = _mm256_unpacklo_epi16(t0[4 * g + 1], t0[4 * g + 3]);
        t1[4 * g + 3] = _mm256_unpackhi_epi16(t0[4 * g + 1], t0[4 * g + 3]);
    }
    __m256i t2[16];
    for (int h = 0; h < 2; ++h) {
        for (int q = 0; q < 4; ++q) {
            t2[8 * h + 2 * q + 0] = _mm256_unpacklo_epi32(t1[8 * h + q], t1[8 * h + 4 + q]);
            t2[8 * h + 2 * q + 1] = _mm256_unpackhi_epi32(t1[8 * h + q], t1[8 * h + 4 + q]);
        }
    }
    for (int m = 0; m < 8; ++m) {
        out[2 * m + 0] = _mm256_unpacklo_epi64(t2[m], t2[8 + m]);
        out[2 * m + 1] = _mm256_unpackhi_epi64(t2[m], t2[8 + m]);
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void transpose_16x16_u8_sse(const __m128i* in, __m128i* out) noexcept {
    __m128i t0[16];
    for (int p = 0; p < 8; ++p) {
        t0[2 * p + 0] = _mm_unpacklo_epi8(in[2 * p], in[2 * p + 1]);
        t0[2 * p + 1] = _mm_unpackhi_epi8(in[2 * p], in[2 * p + 1]);
    }
    __m128i t1[16];
    for (int g = 0; g < 4; ++g) {
        t1[4 * g + 0] = _mm_unpacklo_epi16(t0[4 * g + 0], t0[4 * g + 2]);
        t1[4 * g + 1] = _mm_unpackhi_epi16(t0[4 * g + 0], t0[4 * g + 2]);
        t1[4 * g + 2] = _mm_unpacklo_epi16(t0[4 * g + 1], t0[4 * g + 3]);
        t1[4 * g + 3] = _mm_unpackhi_epi16(t0[4 * g + 1], t0[4 * g + 3]);
    }
    __m128i t2[16];
    for (int h = 0; h < 2; ++h) {
        for (int q = 0; q < 4; ++q) {
            t2[8 * h + 2 * q + 0] = _mm_unpacklo_epi32(t1[8 * h + q], t1[8 * h + 4 + q]);
            t2[8 * h + 2 * q + 1] = _mm_unpackhi_epi32(t1[8 * h + q], t1[8 * h + 4 + q]);
        }
    }
    for (int m = 0; m < 8; ++m) {
        out[2 * m + 0] = _mm_unpacklo_epi64(t2[m], t2[8 + m]);
        out[2 * m + 1] = _mm_unpackhi_epi64(t2[m], t2[8 + m]);
    }
}

EXTENSA_CODEC_AVX2_ATTR inline __m256i repack_w1_32b_encode_avx2(__m256i v) noexcept {
    const __m256i kShuf = _mm256_setr_epi8(
        0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15,
        0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
    const __m256i t = _mm256_shuffle_epi8(v, kShuf);
    const __m256i keep = _mm256_and_si256(t, _mm256_set1_epi16(static_cast<short>(0xF00F)));
    const __m256i up = _mm256_slli_epi16(_mm256_and_si256(t, _mm256_set1_epi16(0x00F0)), 4);
    const __m256i dn = _mm256_srli_epi16(_mm256_and_si256(t, _mm256_set1_epi16(0x0F00)), 4);
    return _mm256_or_si256(keep, _mm256_or_si256(up, dn));
}

EXTENSA_CODEC_AVX2_ATTR inline __m128i repack_w1_16b_encode_avx2(__m128i v) noexcept {
    const __m128i kShuf = _mm_setr_epi8(0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
    const __m128i t = _mm_shuffle_epi8(v, kShuf);
    const __m128i keep = _mm_and_si128(t, _mm_set1_epi16(static_cast<short>(0xF00F)));
    const __m128i up = _mm_slli_epi16(_mm_and_si128(t, _mm_set1_epi16(0x00F0)), 4);
    const __m128i dn = _mm_srli_epi16(_mm_and_si128(t, _mm_set1_epi16(0x0F00)), 4);
    return _mm_or_si128(keep, _mm_or_si128(up, dn));
}

EXTENSA_CODEC_AVX2_ATTR inline __m256i repack_w1_32b_decode_avx2(__m256i v) noexcept {
    const __m256i kShuf = _mm256_setr_epi8(
        0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15,
        0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
    const __m256i keep = _mm256_and_si256(v, _mm256_set1_epi16(static_cast<short>(0xF00F)));
    const __m256i up = _mm256_slli_epi16(_mm256_and_si256(v, _mm256_set1_epi16(0x00F0)), 4);
    const __m256i dn = _mm256_srli_epi16(_mm256_and_si256(v, _mm256_set1_epi16(0x0F00)), 4);
    const __m256i t = _mm256_or_si256(keep, _mm256_or_si256(up, dn));
    return _mm256_shuffle_epi8(t, kShuf);
}

EXTENSA_CODEC_AVX2_ATTR inline __m128i repack_w1_16b_decode_avx2(__m128i v) noexcept {
    const __m128i kShuf = _mm_setr_epi8(0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
    const __m128i keep = _mm_and_si128(v, _mm_set1_epi16(static_cast<short>(0xF00F)));
    const __m128i up = _mm_slli_epi16(_mm_and_si128(v, _mm_set1_epi16(0x00F0)), 4);
    const __m128i dn = _mm_srli_epi16(_mm_and_si128(v, _mm_set1_epi16(0x0F00)), 4);
    const __m128i t = _mm_or_si128(keep, _mm_or_si128(up, dn));
    return _mm_shuffle_epi8(t, kShuf);
}

EXTENSA_CODEC_AVX2_ATTR inline uint8_t hmin_epu8_avx2(__m256i v) noexcept {
    __m128i x = _mm_min_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_min_epu8(x, _mm_srli_si128(x, 8));
    x = _mm_min_epu8(x, _mm_srli_si128(x, 4));
    x = _mm_min_epu8(x, _mm_srli_si128(x, 2));
    x = _mm_min_epu8(x, _mm_srli_si128(x, 1));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(x));
}

EXTENSA_CODEC_AVX2_ATTR inline uint8_t hmax_epu8_avx2(__m256i v) noexcept {
    __m128i x = _mm_max_epu8(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 8));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 4));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 2));
    x = _mm_max_epu8(x, _mm_srli_si128(x, 1));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(x));
}

EXTENSA_CODEC_AVX2_ATTR inline uint8_t hor_u8_avx2(__m256i v) noexcept {
    __m128i x = _mm_or_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_or_si128(x, _mm_srli_si128(x, 8));
    x = _mm_or_si128(x, _mm_srli_si128(x, 4));
    x = _mm_or_si128(x, _mm_srli_si128(x, 2));
    x = _mm_or_si128(x, _mm_srli_si128(x, 1));
    return static_cast<uint8_t>(_mm_cvtsi128_si32(x));
}

EXTENSA_CODEC_AVX2_ATTR size_t pack_scale_unit_avx2(uint8_t* dst,
                                                    const uint8_t* vals,
                                                    uint32_t num_vecs,
                                                    uint32_t* out_w) noexcept {
    const uint32_t total = num_vecs * 16u;
    if (total == 0u) {
        dst[0] = 0u;
        dst[1] = 0u;
        if (out_w) *out_w = 0u;
        return 2u;
    }

    __m256i vmin = _mm256_set1_epi8(static_cast<char>(0xFFu));
    __m256i vmax = _mm256_setzero_si256();
    uint32_t vi = 0u;
    for (; vi + 2u <= num_vecs; vi += 2u) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(vi) * 16u));
        vmin = _mm256_min_epu8(vmin, raw);
        vmax = _mm256_max_epu8(vmax, raw);
    }
    if (vi < num_vecs) {
        const __m128i tail = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + static_cast<size_t>(vi) * 16u));
        const __m256i raw = _mm256_broadcastsi128_si256(tail);
        vmin = _mm256_min_epu8(vmin, raw);
        vmax = _mm256_max_epu8(vmax, raw);
    }
    const uint8_t mn = hmin_epu8_avx2(vmin);
    const uint8_t mx = hmax_epu8_avx2(vmax);
    if (mn == mx) {
        dst[0] = 0u;
        dst[1] = mn;
        if (out_w) *out_w = 0u;
        return 2u;
    }

    const uint32_t span = static_cast<uint32_t>(mx) - static_cast<uint32_t>(mn);
    if (span < 16u) {
        const __m256i v_mn = _mm256_set1_epi8(static_cast<char>(mn));
        const __m256i kBitLo = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u), 0, 0, 0, 0, 0, 0, 0, 0,
            1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u), 0, 0, 0, 0, 0, 0, 0, 0);
        const __m256i kBitHi = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
            0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u));
        __m256i acc_lo = _mm256_setzero_si256();
        __m256i acc_hi = _mm256_setzero_si256();
        vi = 0u;
        for (; vi + 2u <= num_vecs; vi += 2u) {
            const __m256i d = _mm256_sub_epi8(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(vi) * 16u)), v_mn);
            acc_lo = _mm256_or_si256(acc_lo, _mm256_shuffle_epi8(kBitLo, d));
            acc_hi = _mm256_or_si256(acc_hi, _mm256_shuffle_epi8(kBitHi, d));
        }
        if (vi < num_vecs) {
            const __m128i tail = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + static_cast<size_t>(vi) * 16u));
            const __m256i d = _mm256_sub_epi8(_mm256_broadcastsi128_si256(tail), v_mn);
            acc_lo = _mm256_or_si256(acc_lo, _mm256_shuffle_epi8(kBitLo, d));
            acc_hi = _mm256_or_si256(acc_hi, _mm256_shuffle_epi8(kBitHi, d));
        }
        const uint32_t present16 = static_cast<uint32_t>(hor_u8_avx2(acc_lo))
                                 | (static_cast<uint32_t>(hor_u8_avx2(acc_hi)) << 8);
        alignas(16) uint8_t lut16[16]{};
        uint8_t pal[16];
        uint32_t n_distinct = 0u;
        for (uint32_t bits = present16; bits != 0u; bits &= bits - 1u) {
            const uint32_t off = ctz32_scalar(bits);
            pal[n_distinct] = static_cast<uint8_t>(mn + off);
            lut16[off] = static_cast<uint8_t>(n_distinct);
            ++n_distinct;
        }
        uint32_t w = 1u;
        while ((1u << w) < n_distinct) ++w;
        const uint32_t np = 1u << w;
        dst[0] = static_cast<uint8_t>(w);
        std::memcpy(dst + 1u, pal, n_distinct);
        if (np > n_distinct) {
            std::memset(dst + 1u + n_distinct, pal[n_distinct - 1u], np - n_distinct);
        }
        uint8_t* idx_dst = dst + 1u + np;
        const __m128i v_lut128 = _mm_load_si128(reinterpret_cast<const __m128i*>(lut16));
        const __m256i v_lut256 = _mm256_broadcastsi128_si256(v_lut128);
        const __m128i v_mn128 = _mm_set1_epi8(static_cast<char>(mn));

        if (w == 1u) {
            const __m256i v_pal1 = _mm256_set1_epi8(static_cast<char>(pal[1]));
            uint32_t v = 0u;
            for (; v + 2u <= num_vecs; v += 2u) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(v) * 16u));
                const uint32_t mask32 = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(raw, v_pal1)));
                std::memcpy(idx_dst + static_cast<size_t>(v) * 2u, &mask32, 4u);
            }
            if (v < num_vecs) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + static_cast<size_t>(v) * 16u));
                const uint16_t mask16 = static_cast<uint16_t>(_mm_movemask_epi8(_mm_cmpeq_epi8(raw, _mm_set1_epi8(static_cast<char>(pal[1])))));
                std::memcpy(idx_dst + static_cast<size_t>(v) * 2u, &mask16, 2u);
            }
        } else if (w == 2u) {
            const __m256i kMul2a = _mm256_set1_epi16(0x0401);
            const __m256i kMul2b = _mm256_set1_epi32(0x00100001);
            const __m256i kPack32 = _mm256_setr_epi8(
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
            uint32_t v = 0u;
            for (; v + 2u <= num_vecs; v += 2u) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(v) * 16u));
                const __m256i idx = _mm256_shuffle_epi8(v_lut256, _mm256_sub_epi8(raw, v_mn));
                const __m256i p16 = _mm256_maddubs_epi16(idx, kMul2a);
                const __m256i p32 = _mm256_madd_epi16(p16, kMul2b);
                const __m256i packed = _mm256_shuffle_epi8(p32, kPack32);
                const uint32_t lo32 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(packed)));
                const uint32_t hi32 = static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(packed, 1)));
                std::memcpy(idx_dst + static_cast<size_t>(v) * 4u, &lo32, 4u);
                std::memcpy(idx_dst + static_cast<size_t>(v) * 4u + 4u, &hi32, 4u);
            }
            if (v < num_vecs) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + static_cast<size_t>(v) * 16u));
                const __m128i idx = _mm_shuffle_epi8(v_lut128, _mm_sub_epi8(raw, v_mn128));
                const __m128i p16 = _mm_maddubs_epi16(idx, _mm_set1_epi16(0x0401));
                const __m128i p32 = _mm_madd_epi16(p16, _mm_set1_epi32(0x00100001));
                const __m128i packed = _mm_shuffle_epi8(p32, _mm256_castsi256_si128(kPack32));
                const uint32_t lo32 = static_cast<uint32_t>(_mm_cvtsi128_si32(packed));
                std::memcpy(idx_dst + static_cast<size_t>(v) * 4u, &lo32, 4u);
            }
        } else if (w == 3u) {
            const __m128i kMul3a = _mm_set1_epi16(0x0801);
            const __m128i kMul3b = _mm_set1_epi32(0x00400001);
            for (uint32_t v = 0u; v < num_vecs; ++v) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + static_cast<size_t>(v) * 16u));
                const __m128i idx = _mm_shuffle_epi8(v_lut128, _mm_sub_epi8(raw, v_mn128));
                const __m128i p16 = _mm_maddubs_epi16(idx, kMul3a);
                const __m128i q32 = _mm_madd_epi16(p16, kMul3b);
                alignas(16) uint32_t q[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(q), q32);
                const uint64_t bits = static_cast<uint64_t>(q[0])
                                    | (static_cast<uint64_t>(q[1]) << 12)
                                    | (static_cast<uint64_t>(q[2]) << 24)
                                    | (static_cast<uint64_t>(q[3]) << 36);
                std::memcpy(idx_dst + static_cast<size_t>(v) * 6u, &bits, 6u);
            }
        } else {
            const __m256i kMul4 = _mm256_set1_epi16(0x1001);
            uint32_t v = 0u;
            for (; v + 2u <= num_vecs; v += 2u) {
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vals + static_cast<size_t>(v) * 16u));
                const __m256i idx = _mm256_shuffle_epi8(v_lut256, _mm256_sub_epi8(raw, v_mn));
                const __m256i p16 = _mm256_maddubs_epi16(idx, kMul4);
                const __m256i packed = _mm256_packus_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(idx_dst + static_cast<size_t>(v) * 8u),
                                 _mm256_castsi256_si128(packed));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(idx_dst + static_cast<size_t>(v) * 8u + 8u),
                                 _mm256_extracti128_si256(packed, 1));
            }
            if (v < num_vecs) {
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + static_cast<size_t>(v) * 16u));
                const __m128i idx = _mm_shuffle_epi8(v_lut128, _mm_sub_epi8(raw, v_mn128));
                const __m128i p16 = _mm_maddubs_epi16(idx, _mm_set1_epi16(0x1001));
                const __m128i packed = _mm_packus_epi16(p16, p16);
                _mm_storel_epi64(reinterpret_cast<__m128i*>(idx_dst + static_cast<size_t>(v) * 8u), packed);
            }
        }
        if (out_w) *out_w = w;
        return 1u + static_cast<size_t>(np) + static_cast<size_t>(2u * w) * num_vecs;
    }

    // Rare wide-span scale unit (mx - mn >= 16): fall back to bitset + scalar/w=1 AVX2.
    return pack_scale_unit_scalar(dst, vals, num_vecs, out_w);
}

EXTENSA_CODEC_AVX2_ATTR size_t unpack_scale_unit_u8_avx2(const uint8_t* src,
                                                         uint32_t num_vecs,
                                                         uint8_t* dst_u8) noexcept {
    const uint32_t w = src[0];
    const uint32_t total = num_vecs * 16u;
    if (w == 0u) {
        std::memset(dst_u8, src[1], total);
        return 2u;
    }
    if (w == 8u) {
        std::memcpy(dst_u8, src + 1u, total);
        return 1u + static_cast<size_t>(total);
    }
    const uint32_t np = 1u << w;
    const uint8_t* pal = src + 1u;
    const uint8_t* idx = pal + np;

    if (w == 1u) {
        const __m256i v_p0 = _mm256_set1_epi8(static_cast<char>(pal[0]));
        const __m256i v_p1 = _mm256_set1_epi8(static_cast<char>(pal[1]));
        const __m256i kByteSel = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i kBitMask = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
            1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
            1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u),
            1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80u));
        const __m256i kZero = _mm256_setzero_si256();
        uint32_t v = 0u;
        for (; v + 2u <= num_vecs; v += 2u) {
            uint32_t bits32 = 0u;
            std::memcpy(&bits32, idx + static_cast<size_t>(v) * 2u, 4u);
            const __m256i m = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits32)), kByteSel);
            const __m256i cmp = _mm256_cmpeq_epi8(_mm256_and_si256(m, kBitMask), kZero);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                                _mm256_blendv_epi8(v_p1, v_p0, cmp));
        }
        if (v < num_vecs) {
            uint16_t bits16 = 0u;
            std::memcpy(&bits16, idx + static_cast<size_t>(v) * 2u, 2u);
            const __m128i m = _mm_shuffle_epi8(_mm_set1_epi16(static_cast<short>(bits16)),
                                               _mm256_castsi256_si128(kByteSel));
            const __m128i cmp = _mm_cmpeq_epi8(_mm_and_si128(m, _mm256_castsi256_si128(kBitMask)), _mm_setzero_si128());
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                             _mm_blendv_epi8(_mm256_castsi256_si128(v_p1), _mm256_castsi256_si128(v_p0), cmp));
        }
    } else if (w == 2u) {
        uint32_t pal32 = 0u;
        std::memcpy(&pal32, pal, 4u);
        const __m256i v_pal256 = _mm256_set1_epi32(static_cast<int>(pal32));
        const __m256i kByteSel = _mm256_setr_epi8(
            0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        const __m256i kMaskEv = _mm256_set1_epi16(0x0003);
        const __m256i kMaskOd = _mm256_set1_epi16(0x0300);
        uint32_t v = 0u;
        for (; v + 2u <= num_vecs; v += 2u) {
            uint64_t bits64 = 0ull;
            std::memcpy(&bits64, idx + static_cast<size_t>(v) * 4u, 8u);
            const __m256i b = _mm256_shuffle_epi8(_mm256_set1_epi64x(static_cast<long long>(bits64)), kByteSel);
            const __m256i ev = _mm256_blend_epi16(b, _mm256_srli_epi16(b, 4), 0xAA);
            const __m256i od = _mm256_blend_epi16(_mm256_srli_epi16(b, 2), _mm256_srli_epi16(b, 6), 0xAA);
            const __m256i i2 = _mm256_or_si256(_mm256_and_si256(ev, kMaskEv), _mm256_and_si256(od, kMaskOd));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                                _mm256_shuffle_epi8(v_pal256, i2));
        }
        if (v < num_vecs) {
            uint32_t bits32 = 0u;
            std::memcpy(&bits32, idx + static_cast<size_t>(v) * 4u, 4u);
            const __m128i b = _mm_shuffle_epi8(_mm_set1_epi32(static_cast<int>(bits32)),
                                               _mm256_castsi256_si128(kByteSel));
            const __m128i ev = _mm_blend_epi16(b, _mm_srli_epi16(b, 4), 0xAA);
            const __m128i od = _mm_blend_epi16(_mm_srli_epi16(b, 2), _mm_srli_epi16(b, 6), 0xAA);
            const __m128i i2 = _mm_or_si128(_mm_and_si128(ev, _mm_set1_epi16(0x0003)),
                                            _mm_and_si128(od, _mm_set1_epi16(0x0300)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                             _mm_shuffle_epi8(_mm256_castsi256_si128(v_pal256), i2));
        }
    } else if (w == 3u) {
        const __m128i v_pal128 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pal));
        const __m256i kShuf3 = _mm256_setr_epi8(
            0, 1,  0, 1,  0, 1,  1, 2,  1, 2,  1, 2,  2, -1,  2, -1,
            3, 4,  3, 4,  3, 4,  4, 5,  4, 5,  4, 5,  5, -1,  5, -1);
        const __m256i kMul3 = _mm256_setr_epi16(
            static_cast<short>(1u << 13), static_cast<short>(1u << 10), static_cast<short>(1u << 7),
            static_cast<short>(1u << 12), static_cast<short>(1u << 9),  static_cast<short>(1u << 6),
            static_cast<short>(1u << 11), static_cast<short>(1u << 8),
            static_cast<short>(1u << 13), static_cast<short>(1u << 10), static_cast<short>(1u << 7),
            static_cast<short>(1u << 12), static_cast<short>(1u << 9),  static_cast<short>(1u << 6),
            static_cast<short>(1u << 11), static_cast<short>(1u << 8));
        for (uint32_t v = 0u; v < num_vecs; ++v) {
            uint32_t lo32 = 0u;
            uint16_t hi16 = 0u;
            std::memcpy(&lo32, idx + static_cast<size_t>(v) * 6u, 4u);
            std::memcpy(&hi16, idx + static_cast<size_t>(v) * 6u + 4u, 2u);
            const uint64_t w48 = static_cast<uint64_t>(lo32) | (static_cast<uint64_t>(hi16) << 32);
            const __m256i raw = _mm256_set1_epi64x(static_cast<long long>(w48));
            const __m256i i16 = _mm256_srli_epi16(_mm256_mullo_epi16(_mm256_shuffle_epi8(raw, kShuf3), kMul3), 13);
            const __m128i i8 = _mm_packus_epi16(_mm256_castsi256_si128(i16), _mm256_extracti128_si256(i16, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                             _mm_shuffle_epi8(v_pal128, i8));
        }
    } else {
        const __m128i v_pal128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pal));
        const __m256i v_pal256 = _mm256_broadcastsi128_si256(v_pal128);
        const __m256i k0F = _mm256_set1_epi8(0x0F);
        uint32_t v = 0u;
        for (; v + 2u <= num_vecs; v += 2u) {
            const __m128i p0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx + static_cast<size_t>(v) * 8u));
            const __m128i p1 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx + static_cast<size_t>(v) * 8u + 8u));
            const __m256i raw = _mm256_inserti128_si256(_mm256_castsi128_si256(p0), p1, 1);
            const __m256i lo = _mm256_and_si256(raw, k0F);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), k0F);
            const __m256i i4 = _mm256_unpacklo_epi8(lo, hi);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                                _mm256_shuffle_epi8(v_pal256, i4));
        }
        if (v < num_vecs) {
            const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(idx + static_cast<size_t>(v) * 8u));
            const __m128i lo = _mm_and_si128(raw, _mm_set1_epi8(0x0F));
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), _mm_set1_epi8(0x0F));
            const __m128i i4 = _mm_unpacklo_epi8(lo, hi);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u8 + static_cast<size_t>(v) * 16u),
                             _mm_shuffle_epi8(v_pal128, i4));
        }
    }
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(2u * w) * num_vecs;
}

EXTENSA_CODEC_AVX2_ATTR void scan_w2_live_masks_avx2(const uint8_t* w2_nib,
                                                     uint32_t latent_dim,
                                                     uint32_t n_tasks,
                                                     uint64_t* mask_out) {
    const size_t w2_row_bytes = static_cast<size_t>(n_tasks) * 32u;
    alignas(64) uint8_t or_stack[2048];
    std::vector<uint8_t> or_heap;
    uint8_t* or_buf = or_stack;
    if (w2_row_bytes > sizeof(or_stack)) {
        or_heap.resize(w2_row_bytes);
        or_buf = or_heap.data();
    }

    // latent_dim is a positive multiple of 32, so always a multiple of 8 rows.
    for (uint32_t o = 0u; o < latent_dim; o += 8u) {
        const uint8_t* r0 = w2_nib + static_cast<size_t>(o + 0u) * w2_row_bytes;
        const uint8_t* r1 = r0 + w2_row_bytes;
        const uint8_t* r2 = r1 + w2_row_bytes;
        const uint8_t* r3 = r2 + w2_row_bytes;
        const uint8_t* r4 = r3 + w2_row_bytes;
        const uint8_t* r5 = r4 + w2_row_bytes;
        const uint8_t* r6 = r5 + w2_row_bytes;
        const uint8_t* r7 = r6 + w2_row_bytes;
        if (o == 0u) {
            for (size_t i = 0u; i < w2_row_bytes; i += 32u) {
                const __m256i v01 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i)));
                const __m256i v23 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + i)));
                const __m256i v45 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r4 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r5 + i)));
                const __m256i v67 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r6 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r7 + i)));
                const __m256i acc = _mm256_or_si256(_mm256_or_si256(v01, v23), _mm256_or_si256(v45, v67));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(or_buf + i), acc);
            }
        } else {
            for (size_t i = 0u; i < w2_row_bytes; i += 32u) {
                const __m256i prev = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(or_buf + i));
                const __m256i v01 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r1 + i)));
                const __m256i v23 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r2 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r3 + i)));
                const __m256i v45 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r4 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r5 + i)));
                const __m256i v67 = _mm256_or_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r6 + i)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r7 + i)));
                const __m256i acc = _mm256_or_si256(prev, _mm256_or_si256(_mm256_or_si256(v01, v23),
                                                                          _mm256_or_si256(v45, v67)));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(or_buf + i), acc);
            }
        }
    }

    const __m256i k07 = _mm256_set1_epi8(0x07);
    const __m256i k70 = _mm256_set1_epi8(0x70);
    const __m256i kZero = _mm256_setzero_si256();
    for (uint32_t u = 0u; u < n_tasks; ++u) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(or_buf + static_cast<size_t>(u) * 32u));
        const uint32_t ev_dead = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v, k07), kZero)));
        const uint32_t od_dead = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_and_si256(v, k70), kZero)));
        mask_out[u] = spread_bits32(~ev_dead) | (spread_bits32(~od_dead) << 1);
    }
}

EXTENSA_CODEC_AVX2_ATTR void pack_w1_group_avx2(const uint8_t* w1_nib,
                                                const uint8_t* w1_scale,
                                                const uint32_t* group_rows,
                                                uint32_t r,
                                                uint32_t nb1,
                                                size_t w1_row_bytes,
                                                uint8_t* gp,
                                                uint32_t tile_stride,
                                                uint32_t q_stride,
                                                uint8_t* w1_sc_tmp,
                                                bool& used_nt) noexcept {
    // Fast full-group streaming path when r == 16 and output tiles are 32B-aligned:
    // stages two 256B tiles (512B) in L1 and emits contiguous 32B NT stores to avoid RFO DRAM reads.
    const bool can_nt = (r == 16u) && ((reinterpret_cast<uintptr_t>(gp) & 31u) == 0u) && ((tile_stride & 31u) == 0u);
    if (can_nt) {
        used_nt = true;
        alignas(64) uint8_t blk0[256];
        alignas(64) uint8_t blk1[256];
        const uint8_t* rows[16];
        for (uint32_t lr = 0u; lr < 16u; ++lr) {
            rows[lr] = w1_nib + static_cast<size_t>(group_rows[lr]) * w1_row_bytes;
        }
        uint32_t b = 0u;
        for (; b + 2u <= nb1; b += 2u) {
            for (uint32_t lr0 = 0u; lr0 < 16u; lr0 += 4u) {
                const __m256i r0 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[lr0 + 0u] + 16u * b)));
                const __m256i r1 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[lr0 + 1u] + 16u * b)));
                const __m256i r2 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[lr0 + 2u] + 16u * b)));
                const __m256i r3 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows[lr0 + 3u] + 16u * b)));
                const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
                const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
                const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
                const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
                const __m256i q0 = _mm256_unpacklo_epi64(t0, t2);
                const __m256i q1 = _mm256_unpackhi_epi64(t0, t2);
                const __m256i q2 = _mm256_unpacklo_epi64(t1, t3);
                const __m256i q3 = _mm256_unpackhi_epi64(t1, t3);

                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 0u * 64u + 4u * lr0), _mm256_castsi256_si128(q0));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 1u * 64u + 4u * lr0), _mm256_castsi256_si128(q1));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 2u * 64u + 4u * lr0), _mm256_castsi256_si128(q2));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 3u * 64u + 4u * lr0), _mm256_castsi256_si128(q3));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk1 + 0u * 64u + 4u * lr0), _mm256_extracti128_si256(q0, 1));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk1 + 1u * 64u + 4u * lr0), _mm256_extracti128_si256(q1, 1));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk1 + 2u * 64u + 4u * lr0), _mm256_extracti128_si256(q2, 1));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk1 + 3u * 64u + 4u * lr0), _mm256_extracti128_si256(q3, 1));
            }
            uint8_t* dst_t0 = gp + static_cast<size_t>(b) * tile_stride;
            uint8_t* dst_t1 = dst_t0 + tile_stride;
            for (uint32_t off = 0u; off < 256u; off += 32u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_t0 + off),
                                    _mm256_load_si256(reinterpret_cast<const __m256i*>(blk0 + off)));
            }
            for (uint32_t off = 0u; off < 256u; off += 32u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_t1 + off),
                                    _mm256_load_si256(reinterpret_cast<const __m256i*>(blk1 + off)));
            }
        }
        if (b < nb1) {
            for (uint32_t lr0 = 0u; lr0 < 16u; lr0 += 4u) {
                const __m128i r0 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[lr0 + 0u] + 16u * b)));
                const __m128i r1 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[lr0 + 1u] + 16u * b)));
                const __m128i r2 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[lr0 + 2u] + 16u * b)));
                const __m128i r3 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rows[lr0 + 3u] + 16u * b)));
                const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
                const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
                const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
                const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 0u * 64u + 4u * lr0), _mm_unpacklo_epi64(t0, t2));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 1u * 64u + 4u * lr0), _mm_unpackhi_epi64(t0, t2));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 2u * 64u + 4u * lr0), _mm_unpacklo_epi64(t1, t3));
                _mm_store_si128(reinterpret_cast<__m128i*>(blk0 + 3u * 64u + 4u * lr0), _mm_unpackhi_epi64(t1, t3));
            }
            uint8_t* dst_t0 = gp + static_cast<size_t>(b) * tile_stride;
            for (uint32_t off = 0u; off < 256u; off += 32u) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst_t0 + off),
                                    _mm256_load_si256(reinterpret_cast<const __m256i*>(blk0 + off)));
            }
        }
    } else {
        // Pack W1 nibbles: 4 rows x 2 blocks (32B) in-lane 4x4 32-bit transpose -> 16B stores.
        uint32_t lr0 = 0u;
        for (; lr0 + 4u <= r; lr0 += 4u) {
            const uint8_t* src0 = w1_nib + static_cast<size_t>(group_rows[lr0 + 0u]) * w1_row_bytes;
            const uint8_t* src1 = w1_nib + static_cast<size_t>(group_rows[lr0 + 1u]) * w1_row_bytes;
            const uint8_t* src2 = w1_nib + static_cast<size_t>(group_rows[lr0 + 2u]) * w1_row_bytes;
            const uint8_t* src3 = w1_nib + static_cast<size_t>(group_rows[lr0 + 3u]) * w1_row_bytes;
            uint32_t b = 0u;
            for (; b + 2u <= nb1; b += 2u) {
                const __m256i r0 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src0 + 16u * b)));
                const __m256i r1 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src1 + 16u * b)));
                const __m256i r2 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src2 + 16u * b)));
                const __m256i r3 = repack_w1_32b_encode_avx2(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src3 + 16u * b)));
                const __m256i t0 = _mm256_unpacklo_epi32(r0, r1);
                const __m256i t1 = _mm256_unpackhi_epi32(r0, r1);
                const __m256i t2 = _mm256_unpacklo_epi32(r2, r3);
                const __m256i t3 = _mm256_unpackhi_epi32(r2, r3);
                const __m256i q0 = _mm256_unpacklo_epi64(t0, t2);
                const __m256i q1 = _mm256_unpackhi_epi64(t0, t2);
                const __m256i q2 = _mm256_unpacklo_epi64(t1, t3);
                const __m256i q3 = _mm256_unpackhi_epi64(t1, t3);

                uint8_t* tile0 = gp + static_cast<size_t>(b) * tile_stride + 4u * lr0;
                uint8_t* tile1 = tile0 + tile_stride;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 0u * q_stride), _mm256_castsi256_si128(q0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 1u * q_stride), _mm256_castsi256_si128(q1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 2u * q_stride), _mm256_castsi256_si128(q2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 3u * q_stride), _mm256_castsi256_si128(q3));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile1 + 0u * q_stride), _mm256_extracti128_si256(q0, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile1 + 1u * q_stride), _mm256_extracti128_si256(q1, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile1 + 2u * q_stride), _mm256_extracti128_si256(q2, 1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile1 + 3u * q_stride), _mm256_extracti128_si256(q3, 1));
            }
            if (b < nb1) {
                const __m128i r0 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + 16u * b)));
                const __m128i r1 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + 16u * b)));
                const __m128i r2 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src2 + 16u * b)));
                const __m128i r3 = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src3 + 16u * b)));
                const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
                const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
                const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
                const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
                uint8_t* tile0 = gp + static_cast<size_t>(b) * tile_stride + 4u * lr0;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 0u * q_stride), _mm_unpacklo_epi64(t0, t2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 1u * q_stride), _mm_unpackhi_epi64(t0, t2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 2u * q_stride), _mm_unpacklo_epi64(t1, t3));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(tile0 + 3u * q_stride), _mm_unpackhi_epi64(t1, t3));
            }
        }
        for (uint32_t lr = lr0; lr < r; ++lr) {
            const uint8_t* src = w1_nib + static_cast<size_t>(group_rows[lr]) * w1_row_bytes;
            for (uint32_t b = 0u; b < nb1; ++b) {
                const __m128i v = repack_w1_16b_encode_avx2(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16u * b)));
                alignas(16) uint32_t q[4];
                _mm_store_si128(reinterpret_cast<__m128i*>(q), v);
                uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride + 4u * lr;
                std::memcpy(tile + 0u * q_stride, &q[0], 4u);
                std::memcpy(tile + 1u * q_stride, &q[1], 4u);
                std::memcpy(tile + 2u * q_stride, &q[2], 4u);
                std::memcpy(tile + 3u * q_stride, &q[3], 4u);
            }
        }
    }

    // Gather & transpose W1 scales for the group into w1_sc_tmp[16*b + lr], padding [r..15] with lane 0.
    uint32_t b0 = 0u;
    for (; b0 + 16u <= nb1; b0 += 16u) {
        __m128i in16[16];
        in16[0] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
            w1_scale + static_cast<size_t>(group_rows[0]) * nb1 + b0));
        for (uint32_t lr = 1u; lr < r; ++lr) {
            in16[lr] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                w1_scale + static_cast<size_t>(group_rows[lr]) * nb1 + b0));
        }
        for (uint32_t lr = r; lr < 16u; ++lr) in16[lr] = in16[0];
        __m128i out16[16];
        transpose_16x16_u8_sse(in16, out16);
        for (uint32_t db = 0u; db < 16u; ++db) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(w1_sc_tmp + 16u * (b0 + db)), out16[db]);
        }
    }
    if (b0 < nb1) {
        for (uint32_t lr = 0u; lr < r; ++lr) {
            const uint8_t* srow = w1_scale + static_cast<size_t>(group_rows[lr]) * nb1;
            for (uint32_t b = b0; b < nb1; ++b) {
                w1_sc_tmp[16u * b + lr] = srow[b];
            }
        }
        if (r < 16u) {
            for (uint32_t b = b0; b < nb1; ++b) {
                const uint8_t pad_v = w1_sc_tmp[16u * b];
                std::memset(w1_sc_tmp + 16u * b + r, pad_v, 16u - r);
            }
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR void unpack_w1_group_avx2(const uint8_t* gp,
                                                  const uint8_t* w1_sc_tmp,
                                                  const uint32_t* group_rows,
                                                  uint32_t r,
                                                  uint32_t nb1,
                                                  size_t w1_row_bytes,
                                                  uint32_t tile_stride,
                                                  uint32_t q_stride,
                                                  uint8_t* w1_nib,
                                                  uint8_t* w1_scale,
                                                  bool use_nt) noexcept {
    // Unpack W1 nibbles: inverse 4x4 32-bit in-lane transpose -> 32B stores (NT when 32B-aligned).
    uint32_t lr0 = 0u;
    for (; lr0 + 4u <= r; lr0 += 4u) {
        uint8_t* dst0 = w1_nib + static_cast<size_t>(group_rows[lr0 + 0u]) * w1_row_bytes;
        uint8_t* dst1 = w1_nib + static_cast<size_t>(group_rows[lr0 + 1u]) * w1_row_bytes;
        uint8_t* dst2 = w1_nib + static_cast<size_t>(group_rows[lr0 + 2u]) * w1_row_bytes;
        uint8_t* dst3 = w1_nib + static_cast<size_t>(group_rows[lr0 + 3u]) * w1_row_bytes;
        uint32_t b = 0u;
        for (; b + 2u <= nb1; b += 2u) {
            const uint8_t* tile0 = gp + static_cast<size_t>(b) * tile_stride + 4u * lr0;
            const uint8_t* tile1 = tile0 + tile_stride;
            const __m256i q0 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 0u * q_stride))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile1 + 0u * q_stride)), 1);
            const __m256i q1 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 1u * q_stride))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile1 + 1u * q_stride)), 1);
            const __m256i q2 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 2u * q_stride))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile1 + 2u * q_stride)), 1);
            const __m256i q3 = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 3u * q_stride))),
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile1 + 3u * q_stride)), 1);
            const __m256i t0 = _mm256_unpacklo_epi32(q0, q1);
            const __m256i t1 = _mm256_unpackhi_epi32(q0, q1);
            const __m256i t2 = _mm256_unpacklo_epi32(q2, q3);
            const __m256i t3 = _mm256_unpackhi_epi32(q2, q3);
            const __m256i o0 = repack_w1_32b_decode_avx2(_mm256_unpacklo_epi64(t0, t2));
            const __m256i o1 = repack_w1_32b_decode_avx2(_mm256_unpackhi_epi64(t0, t2));
            const __m256i o2 = repack_w1_32b_decode_avx2(_mm256_unpacklo_epi64(t1, t3));
            const __m256i o3 = repack_w1_32b_decode_avx2(_mm256_unpackhi_epi64(t1, t3));
            if (use_nt) {
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst0 + 16u * b), o0);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst1 + 16u * b), o1);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst2 + 16u * b), o2);
                _mm256_stream_si256(reinterpret_cast<__m256i*>(dst3 + 16u * b), o3);
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst0 + 16u * b), o0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst1 + 16u * b), o1);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst2 + 16u * b), o2);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst3 + 16u * b), o3);
            }
        }
        if (b < nb1) {
            const uint8_t* tile0 = gp + static_cast<size_t>(b) * tile_stride + 4u * lr0;
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 0u * q_stride));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 1u * q_stride));
            const __m128i q2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 2u * q_stride));
            const __m128i q3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile0 + 3u * q_stride));
            const __m128i t0 = _mm_unpacklo_epi32(q0, q1);
            const __m128i t1 = _mm_unpackhi_epi32(q0, q1);
            const __m128i t2 = _mm_unpacklo_epi32(q2, q3);
            const __m128i t3 = _mm_unpackhi_epi32(q2, q3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + 16u * b), repack_w1_16b_decode_avx2(_mm_unpacklo_epi64(t0, t2)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + 16u * b), repack_w1_16b_decode_avx2(_mm_unpackhi_epi64(t0, t2)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + 16u * b), repack_w1_16b_decode_avx2(_mm_unpacklo_epi64(t1, t3)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst3 + 16u * b), repack_w1_16b_decode_avx2(_mm_unpackhi_epi64(t1, t3)));
        }
    }
    for (uint32_t lr = lr0; lr < r; ++lr) {
        uint8_t* dst = w1_nib + static_cast<size_t>(group_rows[lr]) * w1_row_bytes;
        for (uint32_t b = 0u; b < nb1; ++b) {
            const uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride + 4u * lr;
            alignas(16) uint32_t q[4];
            std::memcpy(&q[0], tile + 0u * q_stride, 4u);
            std::memcpy(&q[1], tile + 1u * q_stride, 4u);
            std::memcpy(&q[2], tile + 2u * q_stride, 4u);
            std::memcpy(&q[3], tile + 3u * q_stride, 4u);
            const __m128i v = repack_w1_16b_decode_avx2(_mm_load_si128(reinterpret_cast<const __m128i*>(q)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u * b), v);
        }
    }

    // Transpose & scatter W1 scales back to w1_scale[raw_row * nb1 + b].
    uint32_t b0 = 0u;
    for (; b0 + 16u <= nb1; b0 += 16u) {
        __m128i in16[16];
        for (uint32_t db = 0u; db < 16u; ++db) {
            in16[db] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w1_sc_tmp + 16u * (b0 + db)));
        }
        __m128i out16[16];
        transpose_16x16_u8_sse(in16, out16);
        for (uint32_t lr = 0u; lr < r; ++lr) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(
                w1_scale + static_cast<size_t>(group_rows[lr]) * nb1 + b0), out16[lr]);
        }
    }
    if (b0 < nb1) {
        for (uint32_t lr = 0u; lr < r; ++lr) {
            uint8_t* drow = w1_scale + static_cast<size_t>(group_rows[lr]) * nb1;
            for (uint32_t b = b0; b < nb1; ++b) {
                drow[b] = w1_sc_tmp[16u * b + lr];
            }
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void store_w2_chunk_avx2(uint8_t* dst, const uint8_t* src, uint32_t nc, bool use_nt) noexcept {
    if (nc == 4u) {
        const __m256i v0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i v1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + 32u));
        if (use_nt) {
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v0);
            _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32u), v1);
        } else {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32u), v1);
        }
    } else {
        for (uint32_t d = 0u; d < nc; ++d) {
            const __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(src + 16u * d));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16u * d), v);
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void load_w2_chunk_avx2(uint8_t* dst, const uint8_t* src, uint32_t nc) noexcept {
    if (nc == 4u) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32u));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst), v0);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + 32u), v1);
    } else {
        for (uint32_t d = 0u; d < nc; ++d) {
            const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16u * d));
            _mm_store_si128(reinterpret_cast<__m128i*>(dst + 16u * d), v);
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void store_transposed_w2_even_odd_avx2(const __m256i* ev,
                                                                      const __m256i* od,
                                                                      uint8_t (*tile)[64],
                                                                      uint32_t dc) noexcept {
    __m256i tr[16];
    const size_t col_off = static_cast<size_t>(dc) * 16u;
    transpose_16x32_inlane_avx2(ev, tr);
    for (int m = 0; m < 16; ++m) {
        _mm_store_si128(reinterpret_cast<__m128i*>(tile[2 * m] + col_off), _mm256_castsi256_si128(tr[m]));
        _mm_store_si128(reinterpret_cast<__m128i*>(tile[32 + 2 * m] + col_off), _mm256_extracti128_si256(tr[m], 1));
    }
    transpose_16x32_inlane_avx2(od, tr);
    for (int m = 0; m < 16; ++m) {
        _mm_store_si128(reinterpret_cast<__m128i*>(tile[2 * m + 1] + col_off), _mm256_castsi256_si128(tr[m]));
        _mm_store_si128(reinterpret_cast<__m128i*>(tile[32 + 2 * m + 1] + col_off), _mm256_extracti128_si256(tr[m], 1));
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void flush_w2_tile_encode_avx2(uint8_t* dst_w2,
                                                              uint32_t p0,
                                                              uint64_t mu,
                                                              size_t col_stride,
                                                              uint32_t c0,
                                                              uint32_t nc,
                                                              const uint8_t (*tile)[64],
                                                              bool use_nt) noexcept {
    uint8_t* c2 = dst_w2 + static_cast<size_t>(p0) * col_stride + static_cast<size_t>(c0) * 16u;
    if (mu == ~0ull) {
        for (uint32_t j = 0u; j < 64u; ++j) {
            store_w2_chunk_avx2(c2 + static_cast<size_t>(j) * col_stride, tile[j], nc, use_nt);
        }
    } else {
        uint32_t j = 0u;
        for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull, ++j) {
            const uint32_t loc = ctz64_scalar(tmp);
            store_w2_chunk_avx2(c2 + static_cast<size_t>(j) * col_stride, tile[loc], nc, use_nt);
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void encode_w2_single_task_avx2(const uint8_t* w2_nib,
                                                               uint32_t u,
                                                               uint64_t mu,
                                                               uint32_t p0,
                                                               size_t w2_row_bytes,
                                                               size_t col_stride,
                                                               uint32_t c0,
                                                               uint32_t nc,
                                                               uint8_t* dst_w2,
                                                               bool use_nt,
                                                               uint8_t (*tile0)[64],
                                                               __m256i* ev0,
                                                               __m256i* od0) noexcept {
    if (mu == 0ull) return;
    const __m256i k0F = _mm256_set1_epi8(0x0F);
    const __m256i kF0 = _mm256_set1_epi8(static_cast<char>(0xF0u));
    const size_t u_byte_off = static_cast<size_t>(u) * 32u;
    for (uint32_t dc = 0u; dc < nc; ++dc) {
        const uint32_t o_base = 32u * (c0 + dc);
        const uint8_t* row_a = w2_nib + static_cast<size_t>(o_base) * w2_row_bytes + u_byte_off;
        const uint8_t* row_b = row_a + 16u * w2_row_bytes;
        for (int i = 0; i < 16; ++i) {
            const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_a + static_cast<size_t>(i) * w2_row_bytes));
            const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row_b + static_cast<size_t>(i) * w2_row_bytes));
            ev0[i] = _mm256_or_si256(_mm256_and_si256(a, k0F), _mm256_slli_epi16(_mm256_and_si256(b, k0F), 4));
            od0[i] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), k0F), _mm256_and_si256(b, kF0));
        }
        store_transposed_w2_even_odd_avx2(ev0, od0, tile0, dc);
    }
    flush_w2_tile_encode_avx2(dst_w2, p0, mu, col_stride, c0, nc, tile0, use_nt);
}

EXTENSA_CODEC_AVX2_ATTR void pack_w2_nibbles_avx2(const uint8_t* w2_nib,
                                                  uint32_t latent_dim,
                                                  uint32_t n_tasks,
                                                  const uint64_t* mask,
                                                  const uint16_t* prefix,
                                                  uint8_t* dst_w2,
                                                  bool& used_nt) noexcept {
    const uint32_t n_chunks = latent_dim >> 5;
    const size_t w2_row_bytes = static_cast<size_t>(n_tasks) * 32u;
    const size_t col_stride = static_cast<size_t>(latent_dim) >> 1;
    const bool use_nt = ((reinterpret_cast<uintptr_t>(dst_w2) & 31u) == 0u) && ((col_stride & 31u) == 0u);
    if (use_nt && n_chunks >= 4u) used_nt = true;
    const __m256i k0F = _mm256_set1_epi8(0x0F);
    const __m256i kF0 = _mm256_set1_epi8(static_cast<char>(0xF0u));

    alignas(64) uint8_t tile0[64][64];
    alignas(64) uint8_t tile1[64][64];
    alignas(64) __m256i ev0[16], od0[16], ev1[16], od1[16];

    for (uint32_t c0 = 0u; c0 < n_chunks; c0 += 4u) {
        const uint32_t nc = (n_chunks - c0 < 4u) ? (n_chunks - c0) : 4u;
        uint32_t u0 = 0u;
        for (; u0 + 1u < n_tasks; u0 += 2u) {
            const uint64_t m0 = mask[u0];
            const uint64_t m1 = mask[u0 + 1u];
            if (m0 == 0ull && m1 == 0ull) continue;
            if (m0 == 0ull) {
                encode_w2_single_task_avx2(w2_nib, u0 + 1u, m1, prefix[u0 + 1u], w2_row_bytes,
                                           col_stride, c0, nc, dst_w2, use_nt, tile0, ev0, od0);
                continue;
            }
            if (m1 == 0ull) {
                encode_w2_single_task_avx2(w2_nib, u0, m0, prefix[u0], w2_row_bytes,
                                           col_stride, c0, nc, dst_w2, use_nt, tile0, ev0, od0);
                continue;
            }
            const size_t u_byte_off = static_cast<size_t>(u0) * 32u;
            for (uint32_t dc = 0u; dc < nc; ++dc) {
                const uint32_t o_base = 32u * (c0 + dc);
                const uint8_t* row_a = w2_nib + static_cast<size_t>(o_base) * w2_row_bytes + u_byte_off;
                const uint8_t* row_b = row_a + 16u * w2_row_bytes;
                for (int i = 0; i < 16; ++i) {
                    const uint8_t* pa = row_a + static_cast<size_t>(i) * w2_row_bytes;
                    const uint8_t* pb = row_b + static_cast<size_t>(i) * w2_row_bytes;
                    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa));
                    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pa + 32u));
                    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb));
                    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pb + 32u));
                    ev0[i] = _mm256_or_si256(_mm256_and_si256(a0, k0F), _mm256_slli_epi16(_mm256_and_si256(b0, k0F), 4));
                    od0[i] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a0, 4), k0F), _mm256_and_si256(b0, kF0));
                    ev1[i] = _mm256_or_si256(_mm256_and_si256(a1, k0F), _mm256_slli_epi16(_mm256_and_si256(b1, k0F), 4));
                    od1[i] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a1, 4), k0F), _mm256_and_si256(b1, kF0));
                }
                store_transposed_w2_even_odd_avx2(ev0, od0, tile0, dc);
                store_transposed_w2_even_odd_avx2(ev1, od1, tile1, dc);
            }
            flush_w2_tile_encode_avx2(dst_w2, prefix[u0], m0, col_stride, c0, nc, tile0, use_nt);
            flush_w2_tile_encode_avx2(dst_w2, prefix[u0 + 1u], m1, col_stride, c0, nc, tile1, use_nt);
        }
        if (u0 < n_tasks) {
            encode_w2_single_task_avx2(w2_nib, u0, mask[u0], prefix[u0], w2_row_bytes,
                                       col_stride, c0, nc, dst_w2, use_nt, tile0, ev0, od0);
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void gather_w2_tile_decode_avx2(const uint8_t* src_w2,
                                                               uint32_t p0,
                                                               uint64_t mu,
                                                               size_t col_stride,
                                                               uint32_t c0,
                                                               uint32_t nc,
                                                               uint8_t (*tile)[64]) noexcept {
    const uint8_t* c2 = src_w2 + static_cast<size_t>(p0) * col_stride + static_cast<size_t>(c0) * 16u;
    if (mu == ~0ull) {
        for (uint32_t j = 0u; j < 64u; ++j) {
            load_w2_chunk_avx2(tile[j], c2 + static_cast<size_t>(j) * col_stride, nc);
        }
    } else {
        std::memset(tile, 0, 64u * 64u);
        uint32_t j = 0u;
        for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull, ++j) {
            const uint32_t loc = ctz64_scalar(tmp);
            load_w2_chunk_avx2(tile[loc], c2 + static_cast<size_t>(j) * col_stride, nc);
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void decode_w2_tile_slice_avx2(const uint8_t (*tile)[64],
                                                              uint32_t dc,
                                                              __m256i* out_a,
                                                              __m256i* out_b) noexcept {
    const __m256i k0F = _mm256_set1_epi8(0x0F);
    const __m256i kF0 = _mm256_set1_epi8(static_cast<char>(0xF0u));
    const size_t col_off = static_cast<size_t>(dc) * 16u;
    __m256i in_reg[16];
    __m256i ev[16];
    __m256i od[16];
    for (int m = 0; m < 16; ++m) {
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile[2 * m] + col_off));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile[32 + 2 * m] + col_off));
        in_reg[m] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    }
    transpose_16x32_inlane_avx2(in_reg, ev);
    for (int m = 0; m < 16; ++m) {
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile[2 * m + 1] + col_off));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(tile[32 + 2 * m + 1] + col_off));
        in_reg[m] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    }
    transpose_16x32_inlane_avx2(in_reg, od);
    for (int i = 0; i < 16; ++i) {
        out_a[i] = _mm256_or_si256(_mm256_and_si256(ev[i], k0F), _mm256_slli_epi16(_mm256_and_si256(od[i], k0F), 4));
        out_b[i] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ev[i], 4), k0F), _mm256_and_si256(od[i], kF0));
    }
}

EXTENSA_CODEC_AVX2_ATTR inline void store32_maybe_nt_avx2(uint8_t* p, __m256i v, bool use_nt) noexcept {
    if (use_nt) _mm256_stream_si256(reinterpret_cast<__m256i*>(p), v);
    else        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}

EXTENSA_CODEC_AVX2_ATTR void unpack_w2_nibbles_avx2(const uint8_t* compact_record,
                                                    const CompactMxfp4Header& hdr,
                                                    uint8_t* dst_w2,
                                                    bool& used_nt) noexcept {
    const uint32_t latent_dim = hdr.latent_dim;
    const uint32_t n_tasks = hdr.inter_dim / kTaskHiddenUnits;
    const uint32_t n_chunks = latent_dim >> 5;
    const size_t w2_row_bytes = static_cast<size_t>(n_tasks) * 32u;
    const size_t col_stride = static_cast<size_t>(latent_dim) >> 1;
    const uint8_t* src_w2 = compact_record + hdr.w2_off;
    const __m256i kZero = _mm256_setzero_si256();
    const bool use_nt = ((reinterpret_cast<uintptr_t>(dst_w2) & 31u) == 0u);
    if (use_nt) used_nt = true;

    alignas(64) uint8_t tile0[64][64];
    alignas(64) uint8_t tile1[64][64];
    alignas(64) __m256i a0[16], b0[16], a1[16], b1[16];

    for (uint32_t c0 = 0u; c0 < n_chunks; c0 += 4u) {
        const uint32_t nc = (n_chunks - c0 < 4u) ? (n_chunks - c0) : 4u;
        uint32_t u0 = 0u;
        for (; u0 + 1u < n_tasks; u0 += 2u) {
            const uint64_t m0 = rd64(compact_record + hdr.mask_off + 8u * u0);
            const uint64_t m1 = rd64(compact_record + hdr.mask_off + 8u * (u0 + 1u));
            const size_t u_byte_off = static_cast<size_t>(u0) * 32u;
            if (m0 == 0ull && m1 == 0ull) {
                const uint32_t o_start = 32u * c0;
                const uint32_t o_end = o_start + 32u * nc;
                for (uint32_t o = o_start; o < o_end; ++o) {
                    uint8_t* dst_row = dst_w2 + static_cast<size_t>(o) * w2_row_bytes + u_byte_off;
                    store32_maybe_nt_avx2(dst_row, kZero, use_nt);
                    store32_maybe_nt_avx2(dst_row + 32u, kZero, use_nt);
                }
                continue;
            }
            if (m0 != 0ull) {
                const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u0);
                gather_w2_tile_decode_avx2(src_w2, p0, m0, col_stride, c0, nc, tile0);
            }
            if (m1 != 0ull) {
                const uint32_t p1 = rd16(compact_record + hdr.prefix_off + 2u * (u0 + 1u));
                gather_w2_tile_decode_avx2(src_w2, p1, m1, col_stride, c0, nc, tile1);
            }
            for (uint32_t dc = 0u; dc < nc; ++dc) {
                if (m0 != 0ull) decode_w2_tile_slice_avx2(tile0, dc, a0, b0);
                if (m1 != 0ull) decode_w2_tile_slice_avx2(tile1, dc, a1, b1);
                const uint32_t o_base = 32u * (c0 + dc);
                uint8_t* row_a = dst_w2 + static_cast<size_t>(o_base) * w2_row_bytes + u_byte_off;
                uint8_t* row_b = row_a + 16u * w2_row_bytes;
                for (int i = 0; i < 16; ++i) {
                    uint8_t* pa = row_a + static_cast<size_t>(i) * w2_row_bytes;
                    uint8_t* pb = row_b + static_cast<size_t>(i) * w2_row_bytes;
                    store32_maybe_nt_avx2(pa, (m0 != 0ull) ? a0[i] : kZero, use_nt);
                    store32_maybe_nt_avx2(pa + 32u, (m1 != 0ull) ? a1[i] : kZero, use_nt);
                    store32_maybe_nt_avx2(pb, (m0 != 0ull) ? b0[i] : kZero, use_nt);
                    store32_maybe_nt_avx2(pb + 32u, (m1 != 0ull) ? b1[i] : kZero, use_nt);
                }
            }
        }
        if (u0 < n_tasks) {
            const uint64_t m0 = rd64(compact_record + hdr.mask_off + 8u * u0);
            const size_t u_byte_off = static_cast<size_t>(u0) * 32u;
            if (m0 == 0ull) {
                const uint32_t o_start = 32u * c0;
                const uint32_t o_end = o_start + 32u * nc;
                for (uint32_t o = o_start; o < o_end; ++o) {
                    store32_maybe_nt_avx2(dst_w2 + static_cast<size_t>(o) * w2_row_bytes + u_byte_off, kZero, use_nt);
                }
            } else {
                const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u0);
                gather_w2_tile_decode_avx2(src_w2, p0, m0, col_stride, c0, nc, tile0);
                for (uint32_t dc = 0u; dc < nc; ++dc) {
                    decode_w2_tile_slice_avx2(tile0, dc, a0, b0);
                    const uint32_t o_base = 32u * (c0 + dc);
                    uint8_t* row_a = dst_w2 + static_cast<size_t>(o_base) * w2_row_bytes + u_byte_off;
                    uint8_t* row_b = row_a + 16u * w2_row_bytes;
                    for (int i = 0; i < 16; ++i) {
                        store32_maybe_nt_avx2(row_a + static_cast<size_t>(i) * w2_row_bytes, a0[i], use_nt);
                        store32_maybe_nt_avx2(row_b + static_cast<size_t>(i) * w2_row_bytes, b0[i], use_nt);
                    }
                }
            }
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR void transpose_w2_scales_strip_encode_avx2(const uint8_t* w2_scale,
                                                                   uint32_t latent_dim,
                                                                   uint32_t nb2,
                                                                   uint32_t blk0,
                                                                   uint32_t nblk,
                                                                   uint8_t* strip_dst) noexcept {
    if (nblk == 16u) {
        const uint32_t n_chunks = latent_dim >> 5;
        __m256i in_reg[16];
        __m256i out_reg[16];
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            const uint8_t* base_lo = w2_scale + static_cast<size_t>(32u * c) * nb2 + blk0;
            const uint8_t* base_hi = base_lo + 16u * static_cast<size_t>(nb2);
            for (int i = 0; i < 16; ++i) {
                const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base_lo + static_cast<size_t>(i) * nb2));
                const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base_hi + static_cast<size_t>(i) * nb2));
                in_reg[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            transpose_16x32_inlane_avx2(in_reg, out_reg);
            for (uint32_t k = 0u; k < 16u; ++k) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(strip_dst + static_cast<size_t>(k) * latent_dim + 32u * c), out_reg[k]);
            }
        }
    } else {
        for (uint32_t o = 0u; o < latent_dim; ++o) {
            const uint8_t* srow = w2_scale + static_cast<size_t>(o) * nb2 + blk0;
            for (uint32_t k = 0u; k < nblk; ++k) {
                strip_dst[static_cast<size_t>(k) * latent_dim + o] = srow[k];
            }
        }
    }
}

EXTENSA_CODEC_AVX2_ATTR void transpose_w2_scales_strip_decode_avx2(const uint8_t* strip_src,
                                                                   uint32_t latent_dim,
                                                                   uint32_t nb2,
                                                                   uint32_t blk0,
                                                                   uint32_t nblk,
                                                                   uint8_t* w2_scale) noexcept {
    if (nblk == 16u) {
        const uint32_t n_chunks = latent_dim >> 5;
        __m256i in_reg[16];
        __m256i out_reg[16];
        for (uint32_t c = 0u; c < n_chunks; ++c) {
            for (uint32_t k = 0u; k < 16u; ++k) {
                in_reg[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                    strip_src + static_cast<size_t>(k) * latent_dim + 32u * c));
            }
            transpose_16x32_inlane_avx2(in_reg, out_reg);
            uint8_t* base_lo = w2_scale + static_cast<size_t>(32u * c) * nb2 + blk0;
            uint8_t* base_hi = base_lo + 16u * static_cast<size_t>(nb2);
            for (int i = 0; i < 16; ++i) {
                _mm_storeu_si128(reinterpret_cast<__m128i*>(base_lo + static_cast<size_t>(i) * nb2),
                                 _mm256_castsi256_si128(out_reg[i]));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(base_hi + static_cast<size_t>(i) * nb2),
                                 _mm256_extracti128_si256(out_reg[i], 1));
            }
        }
    } else {
        for (uint32_t o = 0u; o < latent_dim; ++o) {
            uint8_t* drow = w2_scale + static_cast<size_t>(o) * nb2 + blk0;
            for (uint32_t k = 0u; k < nblk; ++k) {
                drow[k] = strip_src[static_cast<size_t>(k) * latent_dim + o];
            }
        }
    }
}

#endif  // EXTENSA_CODEC_HAS_AVX2

// ============================================================================
// Scalar Reference Compact & Raw Kernels (0-ULP FP32 Reference)
// ============================================================================

void run_task_one_scalar(TaskScratch& scratch,
                         const XQuantView& xq,
                         const uint8_t* rec,
                         uint32_t task_u,
                         float weight,
                         float* out_f32,
                         float clamp_scale,
                         bool /*exact_w1*/,
                         const uint8_t* /*pf_cur*/,
                         const uint8_t* /*pf_end*/) {
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    const uint32_t latent = hdr.latent_dim;
    const uint32_t nb1 = latent >> 5;
    const size_t col_stride = latent >> 1;

    const uint64_t m = rd64(rec + hdr.mask_off + 8u * task_u);
    const uint32_t p0 = rd16(rec + hdr.prefix_off + 2u * task_u);
    const uint32_t n = popcnt64_scalar(m);
    if (n == 0u) return;

    const uint8_t* tc = rec + hdr.w1_off + col_stride * p0;
    const uint8_t* sp = rec + hdr.scales_off + rd32(rec + hdr.soff_off + 4u * task_u);
    const uint32_t full = n >> 4;
    const uint32_t pairs = full >> 1;

    uint64_t hm = 0ull;
    for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
        const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
        const bool paired = (gi < 2u * pairs);
        const uint8_t* gp = paired
                                ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                                : (tc + static_cast<size_t>(gi) * nb1 * 256u);
        const uint32_t tile_stride = paired ? 512u : (16u * r);
        const uint32_t q_stride = 4u * r;
        sp += unpack_scale_unit_f32(sp, nb1, scratch.s1[0]);
        for (uint32_t lr = 0u; lr < r; ++lr) {
            float sum = 0.0f;
            for (uint32_t b = 0u; b < nb1; ++b) {
                const uint8_t* t = gp + static_cast<size_t>(b) * tile_stride;
                float bsum = 0.0f;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint8_t* row4 = t + static_cast<size_t>(q) * q_stride + 4u * lr;
                    const float* xf = xq.x_f32 + 32u * b + 8u * q;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint8_t byte = row4[j];
                        bsum += e2m1_value(byte & 0x0Fu) * xf[j];
                        bsum += e2m1_value(byte >> 4) * xf[j + 4u];
                    }
                }
                sum += bsum * scratch.s1[0][16u * b + lr];
            }
            const float hv = cpu_mxfp4_clamped_relu2(sum, clamp_scale);
            scratch.hg[0][16u * gi + lr] = hv;
            if (hv > 0.0f) hm |= 1ull << (16u * gi + lr);
        }
    }
    if (hm == 0ull) return;

    const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(m));
    const uint32_t nb = n - na;
    const uint32_t v2 = latent >> 4;
    const uint32_t ma = (na > 0u) ? static_cast<uint32_t>(hm & ((1ull << na) - 1ull)) : 0u;
    const uint32_t mb = (nb > 0u) ? static_cast<uint32_t>((hm >> na) & ((1ull << nb) - 1ull)) : 0u;

    if (na > 0u) sp += unpack_scale_unit_f32(sp, v2, scratch.s2[0]);
    if (nb > 0u) sp += unpack_scale_unit_f32(sp, v2, scratch.s2[1]);

    const uint8_t* c2 = rec + hdr.w2_off + col_stride * p0;
    const uint32_t n_chunks = latent >> 5;
    auto eval_w2 = [&](const uint8_t* cbase, const float* hbase, const float* s2, uint32_t mask) {
        if (mask == 0u) return;
        std::memset(scratch.acc, 0, static_cast<size_t>(latent) * sizeof(float));
        while (mask != 0u) {
            const uint32_t j = ctz64_scalar(mask);
            mask &= mask - 1u;
            const uint8_t* col = cbase + col_stride * j;
            const float hv = hbase[j];
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t base = 32u * c;
                const uint8_t* cp = col + 16u * c;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t byte = cp[i];
                    scratch.acc[base + i] += e2m1_value(byte & 0x0Fu) * hv;
                    scratch.acc[base + 16u + i] += e2m1_value(byte >> 4) * hv;
                }
            }
        }
        for (uint32_t o = 0u; o < latent; ++o) {
            out_f32[o] += (weight * s2[o]) * scratch.acc[o];
        }
    };
    eval_w2(c2, scratch.hg[0], scratch.s2[0], ma);
    eval_w2(c2 + col_stride * na, scratch.hg[0] + na, scratch.s2[1], mb);
}

void run_task_batch_scalar(TaskScratch& scratch,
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
    for (uint32_t i = 0u; i < n_act; ++i) {
        run_task_one_scalar(scratch, xqs[i], rec, task_u, weights[i], outs_f32[i],
                            clamp_scale, exact_w1, pf_cur, pf_end);
    }
}

void run_raw_one_scalar(const uint8_t* raw_slot,
                        const XQuantView& xq,
                        uint32_t latent_dim,
                        uint32_t inter_dim,
                        uint32_t task_u,
                        uint32_t num_tasks,
                        float weight,
                        float* out_f32,
                        float clamp_scale,
                        bool /*exact_w1*/) {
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
    double h_blk[32];
    std::vector<double> acc(latent_dim, 0.0);

    for (uint32_t hb = b_start; hb < b_end; ++hb) {
        const uint32_t h0 = hb * 32u;
        bool any_nz = false;
        for (uint32_t r = 0u; r < 32u; ++r) {
            const uint32_t row = h0 + r;
            const uint8_t* rw = w1 + static_cast<size_t>(row) * w1_row_bytes;
            const uint8_t* rs = w1_sc + static_cast<size_t>(row) * nb1;
            double sum = 0.0;
            for (uint32_t k = 0u; k < latent_dim; ++k) {
                const double scale = static_cast<double>(kUe8m0Lut.v[rs[k >> 5]]);
                sum += (static_cast<double>(e2m1_value(read_nibble(rw, k))) * scale) * static_cast<double>(xq.x_f32[k]);
            }
            const double clamped = (clamp_scale > 0.0f)
                                       ? static_cast<double>(clamp_scale) * std::tanh(sum / static_cast<double>(clamp_scale))
                                       : sum;
            const double pos = (clamped > 0.0) ? clamped : 0.0;
            const double hv = pos * pos;
            h_blk[r] = hv;
            any_nz |= (hv > 0.0);
        }
        if (!any_nz) continue;
        for (uint32_t o = 0u; o < latent_dim; ++o) {
            const uint8_t* w2_blk = w2 + static_cast<size_t>(o) * w2_row_bytes + 16u * hb;
            const double scale = static_cast<double>(kUe8m0Lut.v[w2_sc[static_cast<size_t>(o) * nb2 + hb]]);
            double sum = 0.0;
            for (uint32_t r = 0u; r < 32u; ++r) {
                sum += static_cast<double>(e2m1_value(read_nibble(w2_blk, r))) * h_blk[r];
            }
            acc[o] += sum * scale;
        }
    }
    const double dw = static_cast<double>(weight);
    for (uint32_t o = 0u; o < latent_dim; ++o) {
        out_f32[o] += static_cast<float>(dw * acc[o]);
    }
}

void reduce_add_scalar(float* dst, const float* const* srcs, uint32_t n_srcs, size_t n_floats) {
    if (n_srcs == 0u || n_floats == 0u) {
        if (dst && n_floats > 0u) std::memset(dst, 0, n_floats * sizeof(float));
        return;
    }
    std::memcpy(dst, srcs[0], n_floats * sizeof(float));
    for (uint32_t s = 1u; s < n_srcs; ++s) {
        const float* p = srcs[s];
        for (size_t i = 0u; i < n_floats; ++i) dst[i] += p[i];
    }
}

void accum_add_scalar(float* dst, const float* src, size_t n_floats) {
    for (size_t i = 0u; i < n_floats; ++i) dst[i] += src[i];
}

constexpr KernelOps kOpsScalar{
    &run_task_one_scalar,
    &run_task_batch_scalar,
    &run_raw_one_scalar,
    &reduce_add_scalar,
    &accum_add_scalar,
};

inline const KernelOps& select_ops(CpuMxfp4Isa isa) noexcept {
    switch (isa) {
        case CpuMxfp4Isa::Avx512Vnni: return kernel_ops_avx512();
        case CpuMxfp4Isa::AvxVnni:    return kernel_ops_avxvnni();
        case CpuMxfp4Isa::Avx2Fma:    return kernel_ops_avx2();
        default:                      return kOpsScalar;
    }
}

void quantize_x_row(const float* x, uint32_t latent_dim, int8_t* q8, float* half_scale, int32_t* corr) noexcept {
    const uint32_t nb1 = latent_dim >> 5;
    for (uint32_t b = 0u; b < nb1; ++b) {
        const float* xb = x + 32u * b;
        float amax = 0.0f;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const float a = std::fabs(xb[i]);
            if (a > amax) amax = a;
        }
        const float sc = amax / 127.0f;
        half_scale[b] = 0.5f * sc;
        int8_t* qb = q8 + 32u * b;
        if (!(sc > 0.0f)) {
            std::memset(qb, 0, 32u);
            corr[b] = 0;
            continue;
        }
        const float inv = 1.0f / sc;
        int32_t sum_q = 0;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const long q = std::lround(xb[i] * inv);
            const int8_t qc = static_cast<int8_t>(std::clamp(q, -127l, 127l));
            qb[i] = qc;
            sum_q += qc;
        }
        corr[b] = -kVnniWeightOffset * sum_q;
    }
}

inline size_t align64(size_t x) noexcept { return (x + 63u) & ~size_t{63u}; }

}  // namespace

namespace mxfp4_detail {
const KernelOps& kernel_ops_scalar() { return kOpsScalar; }
}  // namespace mxfp4_detail

// ============================================================================
// Public ISA Detection & Scalar Math Helpers
// ============================================================================

const char* cpu_mxfp4_isa_name(CpuMxfp4Isa isa) {
    switch (isa) {
        case CpuMxfp4Isa::Auto:       return "auto";
        case CpuMxfp4Isa::Scalar:     return "scalar";
        case CpuMxfp4Isa::Avx2Fma:    return "avx2-fma";
        case CpuMxfp4Isa::AvxVnni:    return "avx-vnni";
        case CpuMxfp4Isa::Avx512Vnni: return "avx512-vnni";
    }
    return "unknown";
}

bool cpu_mxfp4_isa_supported(CpuMxfp4Isa isa) {
    if (isa == CpuMxfp4Isa::Scalar || isa == CpuMxfp4Isa::Auto) return true;
#if EXTENSA_CPU_MXFP4_X86
    const uint32_t max_leaf = cpu_nvfp4_detail::cpuid_max_leaf();
    if (max_leaf < 7u) return false;
    uint32_t eax1 = 0, ebx1 = 0, ecx1 = 0, edx1 = 0;
    cpu_nvfp4_detail::query_cpuid(1u, 0u, eax1, ebx1, ecx1, edx1);
    const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
    const bool has_avx = (ecx1 & (1u << 28)) != 0u;
    const bool has_fma = (ecx1 & (1u << 12)) != 0u;
    if (!has_osxsave || !has_avx || !has_fma) return false;
#if defined(_MSC_VER)
    const uint64_t xcr0 = _xgetbv(0);
#else
    uint32_t xlo = 0u, xhi = 0u;
    __asm__ __volatile__("xgetbv" : "=a"(xlo), "=d"(xhi) : "c"(0u));
    const uint64_t xcr0 = (static_cast<uint64_t>(xhi) << 32) | xlo;
#endif
    const bool os_avx = (xcr0 & 0x6ull) == 0x6ull;
    const bool os_avx512 = (xcr0 & 0xE6ull) == 0xE6ull;
    if (!os_avx) return false;

    uint32_t eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
    cpu_nvfp4_detail::query_cpuid(7u, 0u, eax7, ebx7, ecx7, edx7);
    const bool has_avx2 = (ebx7 & (1u << 5)) != 0u;
    const bool has_avx512f = (ebx7 & (1u << 16)) != 0u;
    const bool has_avx512dq = (ebx7 & (1u << 17)) != 0u;
    const bool has_avx512cd = (ebx7 & (1u << 28)) != 0u;
    const bool has_avx512bw = (ebx7 & (1u << 30)) != 0u;
    const bool has_avx512vl = (ebx7 & (1u << 31)) != 0u;
    const bool has_avx512vnni = (ecx7 & (1u << 11)) != 0u;
    bool has_avx_vnni = false;
    if (eax7 >= 1u) {
        uint32_t a71 = 0, b71 = 0, c71 = 0, d71 = 0;
        cpu_nvfp4_detail::query_cpuid(7u, 1u, a71, b71, c71, d71);
        has_avx_vnni = (a71 & (1u << 4)) != 0u;
    }
    switch (isa) {
        case CpuMxfp4Isa::Avx2Fma:
            return has_avx2;
        case CpuMxfp4Isa::AvxVnni:
            return has_avx2 && has_avx_vnni;
        case CpuMxfp4Isa::Avx512Vnni:
            return os_avx512 && has_avx512f && has_avx512dq && has_avx512cd &&
                   has_avx512bw && has_avx512vl && has_avx512vnni;
        default:
            return false;
    }
#else
    return false;
#endif
}

CpuMxfp4Isa cpu_mxfp4_best_isa() {
    if (cpu_mxfp4_isa_supported(CpuMxfp4Isa::Avx512Vnni)) return CpuMxfp4Isa::Avx512Vnni;
    if (cpu_mxfp4_isa_supported(CpuMxfp4Isa::AvxVnni))    return CpuMxfp4Isa::AvxVnni;
    if (cpu_mxfp4_isa_supported(CpuMxfp4Isa::Avx2Fma))    return CpuMxfp4Isa::Avx2Fma;
    return CpuMxfp4Isa::Scalar;
}

size_t cpu_mxfp4_expert_slot_bytes(uint32_t latent_dim, uint32_t inter_dim) {
    return checked_slot_bytes(latent_dim, inter_dim);
}

float cpu_mxfp4_ue8m0_to_f32(uint8_t exponent) {
    return kUe8m0Lut.v[exponent];
}

float cpu_mxfp4_clamped_relu2(float value, float tanh_clamp_scale) {
    const float clamped = tanh_clamp_scale > 0.0f
                              ? tanh_clamp_scale * std::tanh(value / tanh_clamp_scale)
                              : value;
    const float positive = std::max(0.0f, clamped);
    return positive * positive;
}

// ============================================================================
// Lossless MXC2 Compact Codec (Encode / Decode / Validate)
// ============================================================================

size_t compact_mxfp4_max_bytes(uint32_t latent_dim, uint32_t inter_dim) {
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u) {
        return 0u;
    }
    const uint32_t n_tasks = inter_dim / kTaskHiddenUnits;
    const size_t meta_end = align64(sizeof(CompactMxfp4Header)
                                    + static_cast<size_t>(n_tasks) * sizeof(uint64_t)
                                    + static_cast<size_t>(n_tasks + 1u) * sizeof(uint16_t)
                                    + static_cast<size_t>(n_tasks + 1u) * sizeof(uint32_t));
    const size_t w1_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 2u);
    const size_t w2_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 2u);
    // Worst-case w=8 raw scale units: 1 header byte per unit + raw scale bytes.
    const size_t max_w1_units = static_cast<size_t>(n_tasks) * 4u;
    const size_t max_w2_units = static_cast<size_t>(n_tasks) * 2u;
    const size_t max_scales = static_cast<size_t>(inter_dim) * (latent_dim / 32u) + max_w1_units
                            + static_cast<size_t>(latent_dim) * (inter_dim / 32u) + max_w2_units;
    return align64(meta_end + align64(w1_bytes) + align64(w2_bytes) + max_scales + kCompactTailPad);
}

namespace {

#if EXTENSA_CODEC_HAS_AVX2
EXTENSA_CODEC_AVX2_ENTRY size_t compact_mxfp4_encode_parts_avx2(const uint8_t* w1_nib,
                                                                const uint8_t* w1_scale,
                                                                const uint8_t* w2_nib,
                                                                const uint8_t* w2_scale,
                                                                uint32_t latent_dim,
                                                                uint32_t inter_dim,
                                                                uint8_t* dst,
                                                                size_t dst_capacity,
                                                                CompactMxfp4EncodeInfo* info) {
    const uint32_t n_tasks = inter_dim / kTaskHiddenUnits;
    const uint32_t nb1 = latent_dim >> 5;
    const uint32_t nb2 = inter_dim >> 5;
    const uint32_t v2 = latent_dim >> 4;
    const size_t w1_row_bytes = latent_dim >> 1;
    const size_t col_stride = latent_dim >> 1;

    uint64_t mask[kMaxCompactTasks];
    uint16_t prefix[kMaxCompactTasks + 1u];
    uint32_t soff[kMaxCompactTasks + 1u];

    scan_w2_live_masks_avx2(w2_nib, latent_dim, n_tasks, mask);

    uint32_t n_live = 0u;
    for (uint32_t u = 0u; u < n_tasks; ++u) {
        prefix[u] = static_cast<uint16_t>(n_live);
        n_live += popcnt64_scalar(mask[u]);
    }
    prefix[n_tasks] = static_cast<uint16_t>(n_live);

    const uint32_t mask_off = sizeof(CompactMxfp4Header);
    const uint32_t prefix_off = mask_off + n_tasks * 8u;
    const uint32_t soff_off = static_cast<uint32_t>((prefix_off + (n_tasks + 1u) * 2u + 3u) & ~3u);
    const uint32_t w1_off = static_cast<uint32_t>(align64(soff_off + (n_tasks + 1u) * 4u));
    const size_t w1_payload_bytes = static_cast<size_t>(n_live) * col_stride;
    const uint32_t w2_off = static_cast<uint32_t>(align64(w1_off + w1_payload_bytes));
    const uint32_t scales_off = static_cast<uint32_t>(align64(w2_off + w1_payload_bytes));

    std::memset(dst, 0, w1_off);
    if (w2_off > w1_off + w1_payload_bytes) {
        std::memset(dst + w1_off + w1_payload_bytes, 0, w2_off - (w1_off + w1_payload_bytes));
    }
    if (scales_off > w2_off + w1_payload_bytes) {
        std::memset(dst + w2_off + w1_payload_bytes, 0, scales_off - (w2_off + w1_payload_bytes));
    }

    // Run W2 nibble transpose immediately after scan_w2_live_masks_avx2 while w2_nib (1.5 MiB) is L2-hot!
    bool used_nt = false;
    if (n_live > 0u) {
        pack_w2_nibbles_avx2(w2_nib, latent_dim, n_tasks, mask, prefix, dst + w2_off, used_nt);
    }

    CompactMxfp4EncodeInfo local_info{};
    local_info.n_live = n_live;
    local_info.n_dead = inter_dim - n_live;

    uint8_t* sc_base = dst + scales_off;
    size_t sp = 0u;
    alignas(64) uint8_t w1_sc_tmp[16u * kMaxLatentBlocks];
    alignas(64) uint8_t w2_strip_stack[16u * 1024u];
    std::vector<uint8_t> w2_strip_heap;
    uint8_t* w2_sc_strip = w2_strip_stack;
    if (latent_dim > 1024u) {
        w2_strip_heap.resize(16u * static_cast<size_t>(latent_dim));
        w2_sc_strip = w2_strip_heap.data();
    }
    uint32_t live_rows[kTaskHiddenUnits];

    // Pass A: Pack W1 nibbles, W1 scales, and W2 scales in exact task order.
    for (uint32_t u_strip = 0u; u_strip < n_tasks; u_strip += 8u) {
        const uint32_t u_end = (n_tasks - u_strip < 8u) ? n_tasks : (u_strip + 8u);
        const uint32_t blk0 = 2u * u_strip;
        const uint32_t nblk = 2u * (u_end - u_strip);
        bool any_live_in_strip = false;
        for (uint32_t u = u_strip; u < u_end; ++u) {
            if (mask[u] != 0ull) {
                any_live_in_strip = true;
                break;
            }
        }
        if (any_live_in_strip) {
            transpose_w2_scales_strip_encode_avx2(w2_scale, latent_dim, nb2, blk0, nblk, w2_sc_strip);
        }
        for (uint32_t u = u_strip; u < u_end; ++u) {
            soff[u] = static_cast<uint32_t>(sp);
            const uint64_t mu = mask[u];
            const uint32_t n = static_cast<uint32_t>(prefix[u + 1u] - prefix[u]);
            if (n == 0u) continue;

            uint32_t idx = 0u;
            for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull) {
                live_rows[idx++] = u * kTaskHiddenUnits + ctz64_scalar(tmp);
            }

            uint8_t* tc = dst + w1_off + static_cast<size_t>(prefix[u]) * col_stride;
            const uint32_t full = n >> 4;
            const uint32_t pairs = full >> 1;
            for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
                const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
                const bool paired = (gi < 2u * pairs);
                uint8_t* gp = paired
                                  ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                                  : (tc + static_cast<size_t>(gi) * nb1 * 256u);
                const uint32_t tile_stride = paired ? 512u : (16u * r);
                const uint32_t q_stride = 4u * r;

                pack_w1_group_avx2(w1_nib, w1_scale, live_rows + 16u * gi, r, nb1, w1_row_bytes,
                                   gp, tile_stride, q_stride, w1_sc_tmp, used_nt);

                uint32_t w = 0u;
                sp += pack_scale_unit_avx2(sc_base + sp, w1_sc_tmp, nb1, &w);
                local_info.w1_width_hist[w]++;
                local_info.w1_units++;
            }

            const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
            const uint32_t nb = n - na;
            const uint32_t local_blk = 2u * (u - u_strip);
            if (na > 0u) {
                uint32_t w = 0u;
                sp += pack_scale_unit_avx2(sc_base + sp, w2_sc_strip + static_cast<size_t>(local_blk) * latent_dim, v2, &w);
                local_info.w2_width_hist[w]++;
                local_info.w2_units++;
            }
            if (nb > 0u) {
                uint32_t w = 0u;
                sp += pack_scale_unit_avx2(sc_base + sp, w2_sc_strip + static_cast<size_t>(local_blk + 1u) * latent_dim, v2, &w);
                local_info.w2_width_hist[w]++;
                local_info.w2_units++;
            }
        }
    }
    soff[n_tasks] = static_cast<uint32_t>(sp);

    const size_t total = align64(static_cast<size_t>(scales_off) + sp + kCompactTailPad);
    if (total > dst_capacity) {
        if (used_nt) _mm_sfence();
        return 0u;
    }
    if (total > static_cast<size_t>(scales_off) + sp) {
        std::memset(sc_base + sp, 0, total - (static_cast<size_t>(scales_off) + sp));
    }

    CompactMxfp4Header hdr{};
    hdr.magic = kCompactMxfp4Magic;
    hdr.version = kCompactMxfp4Version;
    hdr.header_bytes = sizeof(CompactMxfp4Header);
    hdr.latent_dim = latent_dim;
    hdr.inter_dim = inter_dim;
    hdr.total_bytes = static_cast<uint32_t>(total);
    hdr.n_live = static_cast<uint16_t>(n_live);
    hdr.n_dead = static_cast<uint16_t>(inter_dim - n_live);
    hdr.mask_off = mask_off;
    hdr.prefix_off = prefix_off;
    hdr.soff_off = soff_off;
    hdr.w1_off = w1_off;
    hdr.w2_off = w2_off;
    hdr.scales_off = scales_off;
    hdr.scale_bytes = static_cast<uint32_t>(sp);

    std::memcpy(dst, &hdr, sizeof(hdr));
    std::memcpy(dst + mask_off, mask, static_cast<size_t>(n_tasks) * sizeof(uint64_t));
    std::memcpy(dst + prefix_off, prefix, static_cast<size_t>(n_tasks + 1u) * sizeof(uint16_t));
    std::memcpy(dst + soff_off, soff, static_cast<size_t>(n_tasks + 1u) * sizeof(uint32_t));
    if (used_nt) _mm_sfence();

    local_info.scale_bytes = sp;
    local_info.total_bytes = total;
    if (info) *info = local_info;
    return total;
}

EXTENSA_CODEC_AVX2_ENTRY bool compact_mxfp4_decode_canonical_avx2(const uint8_t* compact_record,
                                                                  const CompactMxfp4Header& hdr,
                                                                  uint8_t* dst_canonical) {
    const uint32_t latent = hdr.latent_dim;
    const uint32_t inter = hdr.inter_dim;
    const uint32_t n_tasks = inter / kTaskHiddenUnits;
    const uint32_t nb1 = latent >> 5;
    const uint32_t nb2 = inter >> 5;
    const uint32_t v2 = latent >> 4;
    const size_t w1_bytes = static_cast<size_t>(inter) * (latent >> 1);
    const size_t w1_sc_bytes = static_cast<size_t>(inter) * nb1;
    const size_t w2_bytes = static_cast<size_t>(latent) * (inter >> 1);
    const size_t w1_row_bytes = latent >> 1;
    const size_t col_stride = latent >> 1;

    uint8_t* w1 = dst_canonical;
    uint8_t* w1_sc = w1 + w1_bytes;
    uint8_t* w2 = w1_sc + w1_sc_bytes;
    uint8_t* w2_sc = w2 + w2_bytes;

    alignas(64) uint8_t w1_sc_tmp[16u * kMaxLatentBlocks];
    alignas(64) uint8_t w2_strip_stack[16u * 1024u];
    std::vector<uint8_t> w2_strip_heap;
    uint8_t* w2_sc_strip = w2_strip_stack;
    if (latent > 1024u) {
        w2_strip_heap.resize(16u * static_cast<size_t>(latent));
        w2_sc_strip = w2_strip_heap.data();
    }
    uint32_t live_rows[kTaskHiddenUnits];
    const bool w1_use_nt = ((reinterpret_cast<uintptr_t>(w1) & 31u) == 0u) && ((w1_row_bytes & 31u) == 0u);
    bool used_nt = w1_use_nt;

    // Pass A: Unpack W1 nibbles, W1 scales, and W2 scales (zeroing only dead rows/blocks).
    for (uint32_t u_strip = 0u; u_strip < n_tasks; u_strip += 8u) {
        const uint32_t u_end = (n_tasks - u_strip < 8u) ? n_tasks : (u_strip + 8u);
        const uint32_t blk0 = 2u * u_strip;
        const uint32_t nblk = 2u * (u_end - u_strip);

        for (uint32_t u = u_strip; u < u_end; ++u) {
            const uint64_t mu = rd64(compact_record + hdr.mask_off + 8u * u);
            const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u);
            const uint32_t n = popcnt64_scalar(mu);
            const uint32_t local_blk = 2u * (u - u_strip);

            if (n == 0u) {
                const uint32_t h0 = u * kTaskHiddenUnits;
                std::memset(w1 + static_cast<size_t>(h0) * w1_row_bytes, 0,
                            static_cast<size_t>(kTaskHiddenUnits) * w1_row_bytes);
                std::memset(w1_sc + static_cast<size_t>(h0) * nb1, 0,
                            static_cast<size_t>(kTaskHiddenUnits) * nb1);
                std::memset(w2_sc_strip + static_cast<size_t>(local_blk) * latent, 0,
                            static_cast<size_t>(2u) * latent);
                continue;
            }
            if (n < kTaskHiddenUnits) {
                for (uint64_t dead = ~mu; dead != 0ull; dead &= dead - 1ull) {
                    const uint32_t h = u * kTaskHiddenUnits + ctz64_scalar(dead);
                    std::memset(w1 + static_cast<size_t>(h) * w1_row_bytes, 0, w1_row_bytes);
                    std::memset(w1_sc + static_cast<size_t>(h) * nb1, 0, nb1);
                }
            }

            uint32_t idx = 0u;
            for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull) {
                live_rows[idx++] = u * kTaskHiddenUnits + ctz64_scalar(tmp);
            }

            const uint8_t* tc = compact_record + hdr.w1_off + col_stride * p0;
            const uint8_t* sp = compact_record + hdr.scales_off + rd32(compact_record + hdr.soff_off + 4u * u);
            const uint32_t full = n >> 4;
            const uint32_t pairs = full >> 1;

            for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
                const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
                const bool paired = (gi < 2u * pairs);
                const uint8_t* gp = paired
                                        ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                                        : (tc + static_cast<size_t>(gi) * nb1 * 256u);
                const uint32_t tile_stride = paired ? 512u : (16u * r);
                const uint32_t q_stride = 4u * r;
                sp += unpack_scale_unit_u8_avx2(sp, nb1, w1_sc_tmp);
                unpack_w1_group_avx2(gp, w1_sc_tmp, live_rows + 16u * gi, r, nb1, w1_row_bytes,
                                     tile_stride, q_stride, w1, w1_sc, w1_use_nt);
            }

            const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
            const uint32_t nb = n - na;
            uint8_t* dst_sa = w2_sc_strip + static_cast<size_t>(local_blk) * latent;
            uint8_t* dst_sb = w2_sc_strip + static_cast<size_t>(local_blk + 1u) * latent;
            if (na > 0u) sp += unpack_scale_unit_u8_avx2(sp, v2, dst_sa);
            else         std::memset(dst_sa, 0, latent);
            if (nb > 0u) sp += unpack_scale_unit_u8_avx2(sp, v2, dst_sb);
            else         std::memset(dst_sb, 0, latent);
        }

        transpose_w2_scales_strip_decode_avx2(w2_sc_strip, latent, nb2, blk0, nblk, w2_sc);
    }

    // Pass B: Cache-blocked AVX2 32x64 W2 nibble inverse transpose (overwrites every byte of w2).
    unpack_w2_nibbles_avx2(compact_record, hdr, w2, used_nt);
    if (used_nt) _mm_sfence();
    return true;
}
#endif  // EXTENSA_CODEC_HAS_AVX2

// Portable cache-blocked scalar codec fallback (MSVC non-AVX2, non-x86, or pre-AVX2 CPUs).
size_t compact_mxfp4_encode_parts_scalar(const uint8_t* w1_nib,
                                         const uint8_t* w1_scale,
                                         const uint8_t* w2_nib,
                                         const uint8_t* w2_scale,
                                         uint32_t latent_dim,
                                         uint32_t inter_dim,
                                         uint8_t* dst,
                                         size_t dst_capacity,
                                         CompactMxfp4EncodeInfo* info) {
    const uint32_t n_tasks = inter_dim / kTaskHiddenUnits;
    const uint32_t nb1 = latent_dim >> 5;
    const uint32_t nb2 = inter_dim >> 5;
    const uint32_t v2 = latent_dim >> 4;
    const uint32_t n_chunks = latent_dim >> 5;
    const size_t w1_row_bytes = latent_dim >> 1;
    const size_t w2_row_bytes = inter_dim >> 1;
    const size_t col_stride = latent_dim >> 1;

    uint64_t mask[kMaxCompactTasks];
    uint16_t prefix[kMaxCompactTasks + 1u];
    uint32_t soff[kMaxCompactTasks + 1u];

    alignas(64) uint8_t or_stack[2048];
    std::vector<uint8_t> or_heap;
    uint8_t* or_buf = or_stack;
    if (w2_row_bytes > sizeof(or_stack)) {
        or_heap.assign(w2_row_bytes, 0u);
        or_buf = or_heap.data();
    } else {
        std::memset(or_buf, 0, w2_row_bytes);
    }

    for (uint32_t o = 0u; o < latent_dim; ++o) {
        const uint8_t* row = w2_nib + static_cast<size_t>(o) * w2_row_bytes;
        for (size_t i = 0u; i < w2_row_bytes; ++i) {
            or_buf[i] |= row[i];
        }
    }

    uint32_t n_live = 0u;
    for (uint32_t u = 0u; u < n_tasks; ++u) {
        uint64_t mu = 0ull;
        const uint8_t* ob = or_buf + static_cast<size_t>(u) * 32u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            if ((ob[i] & 0x07u) != 0u) mu |= 1ull << (2u * i);
            if ((ob[i] & 0x70u) != 0u) mu |= 1ull << (2u * i + 1u);
        }
        mask[u] = mu;
        prefix[u] = static_cast<uint16_t>(n_live);
        n_live += popcnt64_scalar(mu);
    }
    prefix[n_tasks] = static_cast<uint16_t>(n_live);

    const uint32_t mask_off = sizeof(CompactMxfp4Header);
    const uint32_t prefix_off = mask_off + n_tasks * 8u;
    const uint32_t soff_off = static_cast<uint32_t>((prefix_off + (n_tasks + 1u) * 2u + 3u) & ~3u);
    const uint32_t w1_off = static_cast<uint32_t>(align64(soff_off + (n_tasks + 1u) * 4u));
    const size_t w1_payload_bytes = static_cast<size_t>(n_live) * col_stride;
    const uint32_t w2_off = static_cast<uint32_t>(align64(w1_off + w1_payload_bytes));
    const uint32_t scales_off = static_cast<uint32_t>(align64(w2_off + w1_payload_bytes));

    std::memset(dst, 0, w1_off);
    if (w2_off > w1_off + w1_payload_bytes) {
        std::memset(dst + w1_off + w1_payload_bytes, 0, w2_off - (w1_off + w1_payload_bytes));
    }
    if (scales_off > w2_off + w1_payload_bytes) {
        std::memset(dst + w2_off + w1_payload_bytes, 0, scales_off - (w2_off + w1_payload_bytes));
    }

    CompactMxfp4EncodeInfo local_info{};
    local_info.n_live = n_live;
    local_info.n_dead = inter_dim - n_live;

    uint8_t* sc_base = dst + scales_off;
    size_t sp = 0u;
    alignas(64) uint8_t w1_sc_tmp[16u * kMaxLatentBlocks];
    alignas(64) uint8_t w2_sc_tmp[4096];
    uint32_t live_rows[kTaskHiddenUnits];

    for (uint32_t u = 0u; u < n_tasks; ++u) {
        soff[u] = static_cast<uint32_t>(sp);
        const uint64_t mu = mask[u];
        const uint32_t n = static_cast<uint32_t>(prefix[u + 1u] - prefix[u]);
        if (n == 0u) continue;

        uint32_t idx = 0u;
        for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull) {
            live_rows[idx++] = u * kTaskHiddenUnits + ctz64_scalar(tmp);
        }

        uint8_t* tc = dst + w1_off + static_cast<size_t>(prefix[u]) * col_stride;
        const uint32_t full = n >> 4;
        const uint32_t pairs = full >> 1;
        for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
            const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
            const bool paired = (gi < 2u * pairs);
            uint8_t* gp = paired
                              ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                              : (tc + static_cast<size_t>(gi) * nb1 * 256u);
            const uint32_t tile_stride = paired ? 512u : (16u * r);
            const uint32_t q_stride = 4u * r;

            for (uint32_t lr = 0u; lr < r; ++lr) {
                const uint32_t raw_row = live_rows[16u * gi + lr];
                const uint8_t* rw = w1_nib + static_cast<size_t>(raw_row) * w1_row_bytes;
                const uint8_t* rs = w1_scale + static_cast<size_t>(raw_row) * nb1;
                for (uint32_t b = 0u; b < nb1; ++b) {
                    w1_sc_tmp[16u * b + lr] = rs[b];
                    uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride + 4u * lr;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        uint32_t word = 0u;
                        std::memcpy(&word, rw + 16u * b + 4u * q, 4u);
                        word = repack_w1_u32_encode(word);
                        std::memcpy(tile + static_cast<size_t>(q) * q_stride, &word, 4u);
                    }
                }
            }
            if (r < 16u) {
                for (uint32_t b = 0u; b < nb1; ++b) {
                    std::memset(w1_sc_tmp + 16u * b + r, w1_sc_tmp[16u * b], 16u - r);
                }
            }
            uint32_t w = 0u;
            sp += pack_scale_unit_scalar(sc_base + sp, w1_sc_tmp, nb1, &w);
            local_info.w1_width_hist[w]++;
            local_info.w1_units++;
        }

        const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
        const uint32_t nb = n - na;
        if (na > 0u) {
            const uint32_t blk = 2u * u;
            for (uint32_t o = 0u; o < latent_dim; ++o) w2_sc_tmp[o] = w2_scale[static_cast<size_t>(o) * nb2 + blk];
            uint32_t w = 0u;
            sp += pack_scale_unit_scalar(sc_base + sp, w2_sc_tmp, v2, &w);
            local_info.w2_width_hist[w]++;
            local_info.w2_units++;
        }
        if (nb > 0u) {
            const uint32_t blk = 2u * u + 1u;
            for (uint32_t o = 0u; o < latent_dim; ++o) w2_sc_tmp[o] = w2_scale[static_cast<size_t>(o) * nb2 + blk];
            uint32_t w = 0u;
            sp += pack_scale_unit_scalar(sc_base + sp, w2_sc_tmp, v2, &w);
            local_info.w2_width_hist[w]++;
            local_info.w2_units++;
        }
    }
    soff[n_tasks] = static_cast<uint32_t>(sp);

    // Cache-blocked W2 transpose (c0 outer, u inner, 64x64 L1 tile).
    alignas(64) uint8_t tile[64][64];
    uint8_t* dst_w2 = dst + w2_off;
    for (uint32_t c0 = 0u; c0 < n_chunks; c0 += 4u) {
        const uint32_t nc = (n_chunks - c0 < 4u) ? (n_chunks - c0) : 4u;
        for (uint32_t u = 0u; u < n_tasks; ++u) {
            const uint64_t mu = mask[u];
            if (mu == 0ull) continue;
            const size_t u_byte_off = static_cast<size_t>(u) * 32u;
            for (uint32_t dc = 0u; dc < nc; ++dc) {
                const uint32_t o_base = 32u * (c0 + dc);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t* ra = w2_nib + static_cast<size_t>(o_base + i) * w2_row_bytes + u_byte_off;
                    const uint8_t* rb = w2_nib + static_cast<size_t>(o_base + 16u + i) * w2_row_bytes + u_byte_off;
                    const size_t col_i = static_cast<size_t>(dc) * 16u + i;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        const uint8_t a = ra[k];
                        const uint8_t b = rb[k];
                        tile[2u * k][col_i] = static_cast<uint8_t>((a & 0x0Fu) | ((b & 0x0Fu) << 4));
                        tile[2u * k + 1u][col_i] = static_cast<uint8_t>((a >> 4) | (b & 0xF0u));
                    }
                }
            }
            uint8_t* c2 = dst_w2 + static_cast<size_t>(prefix[u]) * col_stride + static_cast<size_t>(c0) * 16u;
            uint32_t j = 0u;
            for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull, ++j) {
                const uint32_t loc = ctz64_scalar(tmp);
                std::memcpy(c2 + static_cast<size_t>(j) * col_stride, tile[loc], static_cast<size_t>(nc) * 16u);
            }
        }
    }

    const size_t total = align64(static_cast<size_t>(scales_off) + sp + kCompactTailPad);
    if (total > dst_capacity) return 0u;
    if (total > static_cast<size_t>(scales_off) + sp) {
        std::memset(sc_base + sp, 0, total - (static_cast<size_t>(scales_off) + sp));
    }

    CompactMxfp4Header hdr{};
    hdr.magic = kCompactMxfp4Magic;
    hdr.version = kCompactMxfp4Version;
    hdr.header_bytes = sizeof(CompactMxfp4Header);
    hdr.latent_dim = latent_dim;
    hdr.inter_dim = inter_dim;
    hdr.total_bytes = static_cast<uint32_t>(total);
    hdr.n_live = static_cast<uint16_t>(n_live);
    hdr.n_dead = static_cast<uint16_t>(inter_dim - n_live);
    hdr.mask_off = mask_off;
    hdr.prefix_off = prefix_off;
    hdr.soff_off = soff_off;
    hdr.w1_off = w1_off;
    hdr.w2_off = w2_off;
    hdr.scales_off = scales_off;
    hdr.scale_bytes = static_cast<uint32_t>(sp);

    std::memcpy(dst, &hdr, sizeof(hdr));
    std::memcpy(dst + mask_off, mask, static_cast<size_t>(n_tasks) * sizeof(uint64_t));
    std::memcpy(dst + prefix_off, prefix, static_cast<size_t>(n_tasks + 1u) * sizeof(uint16_t));
    std::memcpy(dst + soff_off, soff, static_cast<size_t>(n_tasks + 1u) * sizeof(uint32_t));

    local_info.scale_bytes = sp;
    local_info.total_bytes = total;
    if (info) *info = local_info;
    return total;
}

bool compact_mxfp4_decode_canonical_scalar(const uint8_t* compact_record,
                                           const CompactMxfp4Header& hdr,
                                           uint8_t* dst_canonical) noexcept {
    const uint32_t latent = hdr.latent_dim;
    const uint32_t inter = hdr.inter_dim;
    const uint32_t n_tasks = inter / kTaskHiddenUnits;
    const uint32_t nb1 = latent >> 5;
    const uint32_t nb2 = inter >> 5;
    const uint32_t v2 = latent >> 4;
    const uint32_t n_chunks = latent >> 5;
    const size_t w1_bytes = static_cast<size_t>(inter) * (latent >> 1);
    const size_t w1_sc_bytes = static_cast<size_t>(inter) * nb1;
    const size_t w2_bytes = static_cast<size_t>(latent) * (inter >> 1);
    const size_t w1_row_bytes = latent >> 1;
    const size_t w2_row_bytes = inter >> 1;
    const size_t col_stride = latent >> 1;

    uint8_t* w1 = dst_canonical;
    uint8_t* w1_sc = w1 + w1_bytes;
    uint8_t* w2 = w1_sc + w1_sc_bytes;
    uint8_t* w2_sc = w2 + w2_bytes;

    alignas(64) uint8_t w1_sc_tmp[16u * kMaxLatentBlocks];
    alignas(64) uint8_t w2_sc_tmp[4096];
    uint32_t live_rows[kTaskHiddenUnits];

    for (uint32_t u = 0u; u < n_tasks; ++u) {
        const uint64_t mu = rd64(compact_record + hdr.mask_off + 8u * u);
        const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u);
        const uint32_t n = popcnt64_scalar(mu);

        if (n == 0u) {
            const uint32_t h0 = u * kTaskHiddenUnits;
            std::memset(w1 + static_cast<size_t>(h0) * w1_row_bytes, 0,
                        static_cast<size_t>(kTaskHiddenUnits) * w1_row_bytes);
            std::memset(w1_sc + static_cast<size_t>(h0) * nb1, 0,
                        static_cast<size_t>(kTaskHiddenUnits) * nb1);
            const uint32_t blk0 = 2u * u;
            for (uint32_t o = 0u; o < latent; ++o) {
                w2_sc[static_cast<size_t>(o) * nb2 + blk0] = 0u;
                w2_sc[static_cast<size_t>(o) * nb2 + blk0 + 1u] = 0u;
            }
            continue;
        }
        if (n < kTaskHiddenUnits) {
            for (uint64_t dead = ~mu; dead != 0ull; dead &= dead - 1ull) {
                const uint32_t h = u * kTaskHiddenUnits + ctz64_scalar(dead);
                std::memset(w1 + static_cast<size_t>(h) * w1_row_bytes, 0, w1_row_bytes);
                std::memset(w1_sc + static_cast<size_t>(h) * nb1, 0, nb1);
            }
        }

        uint32_t idx = 0u;
        for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull) {
            live_rows[idx++] = u * kTaskHiddenUnits + ctz64_scalar(tmp);
        }

        const uint8_t* tc = compact_record + hdr.w1_off + col_stride * p0;
        const uint8_t* sp = compact_record + hdr.scales_off + rd32(compact_record + hdr.soff_off + 4u * u);
        const uint32_t full = n >> 4;
        const uint32_t pairs = full >> 1;

        for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
            const uint32_t r = (n - 16u * gi < 16u) ? (n - 16u * gi) : 16u;
            const bool paired = (gi < 2u * pairs);
            const uint8_t* gp = paired
                                    ? (tc + static_cast<size_t>(gi >> 1) * nb1 * 512u + 256u * (gi & 1u))
                                    : (tc + static_cast<size_t>(gi) * nb1 * 256u);
            const uint32_t tile_stride = paired ? 512u : (16u * r);
            const uint32_t q_stride = 4u * r;
            sp += unpack_scale_unit_u8_scalar(sp, nb1, w1_sc_tmp);

            for (uint32_t lr = 0u; lr < r; ++lr) {
                const uint32_t raw_row = live_rows[16u * gi + lr];
                uint8_t* rw = w1 + static_cast<size_t>(raw_row) * w1_row_bytes;
                uint8_t* rs = w1_sc + static_cast<size_t>(raw_row) * nb1;
                for (uint32_t b = 0u; b < nb1; ++b) {
                    rs[b] = w1_sc_tmp[16u * b + lr];
                    const uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride + 4u * lr;
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        uint32_t word = 0u;
                        std::memcpy(&word, tile + static_cast<size_t>(q) * q_stride, 4u);
                        word = repack_w1_u32_decode(word);
                        std::memcpy(rw + 16u * b + 4u * q, &word, 4u);
                    }
                }
            }
        }

        const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
        const uint32_t nb = n - na;
        const uint32_t blk_a = 2u * u;
        if (na > 0u) {
            sp += unpack_scale_unit_u8_scalar(sp, v2, w2_sc_tmp);
            for (uint32_t o = 0u; o < latent; ++o) w2_sc[static_cast<size_t>(o) * nb2 + blk_a] = w2_sc_tmp[o];
        } else {
            for (uint32_t o = 0u; o < latent; ++o) w2_sc[static_cast<size_t>(o) * nb2 + blk_a] = 0u;
        }
        const uint32_t blk_b = 2u * u + 1u;
        if (nb > 0u) {
            sp += unpack_scale_unit_u8_scalar(sp, v2, w2_sc_tmp);
            for (uint32_t o = 0u; o < latent; ++o) w2_sc[static_cast<size_t>(o) * nb2 + blk_b] = w2_sc_tmp[o];
        } else {
            for (uint32_t o = 0u; o < latent; ++o) w2_sc[static_cast<size_t>(o) * nb2 + blk_b] = 0u;
        }
    }

    // Cache-blocked W2 inverse transpose (overwrites every byte of w2).
    alignas(64) uint8_t tile[64][64];
    const uint8_t* src_w2 = compact_record + hdr.w2_off;
    for (uint32_t c0 = 0u; c0 < n_chunks; c0 += 4u) {
        const uint32_t nc = (n_chunks - c0 < 4u) ? (n_chunks - c0) : 4u;
        for (uint32_t u = 0u; u < n_tasks; ++u) {
            const uint64_t mu = rd64(compact_record + hdr.mask_off + 8u * u);
            const size_t u_byte_off = static_cast<size_t>(u) * 32u;
            if (mu == 0ull) {
                const uint32_t o_start = 32u * c0;
                const uint32_t o_end = o_start + 32u * nc;
                for (uint32_t o = o_start; o < o_end; ++o) {
                    std::memset(w2 + static_cast<size_t>(o) * w2_row_bytes + u_byte_off, 0, 32u);
                }
                continue;
            }
            if (mu != ~0ull) std::memset(tile, 0, sizeof(tile));
            const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u);
            const uint8_t* c2 = src_w2 + static_cast<size_t>(p0) * col_stride + static_cast<size_t>(c0) * 16u;
            uint32_t j = 0u;
            for (uint64_t tmp = mu; tmp != 0ull; tmp &= tmp - 1ull, ++j) {
                const uint32_t loc = ctz64_scalar(tmp);
                std::memcpy(tile[loc], c2 + static_cast<size_t>(j) * col_stride, static_cast<size_t>(nc) * 16u);
            }
            for (uint32_t dc = 0u; dc < nc; ++dc) {
                const uint32_t o_base = 32u * (c0 + dc);
                for (uint32_t i = 0u; i < 16u; ++i) {
                    uint8_t* da = w2 + static_cast<size_t>(o_base + i) * w2_row_bytes + u_byte_off;
                    uint8_t* db = w2 + static_cast<size_t>(o_base + 16u + i) * w2_row_bytes + u_byte_off;
                    const size_t col_i = static_cast<size_t>(dc) * 16u + i;
                    for (uint32_t k = 0u; k < 32u; ++k) {
                        const uint8_t ev = tile[2u * k][col_i];
                        const uint8_t od = tile[2u * k + 1u][col_i];
                        da[k] = static_cast<uint8_t>((ev & 0x0Fu) | ((od & 0x0Fu) << 4));
                        db[k] = static_cast<uint8_t>((ev >> 4) | (od & 0xF0u));
                    }
                }
            }
        }
    }
    return true;
}

}  // namespace

size_t compact_mxfp4_encode_parts(const uint8_t* w1_nib,
                                  const uint8_t* w1_scale,
                                  const uint8_t* w2_nib,
                                  const uint8_t* w2_scale,
                                  uint32_t latent_dim,
                                  uint32_t inter_dim,
                                  uint8_t* dst,
                                  size_t dst_capacity,
                                  CompactMxfp4EncodeInfo* info) {
    if (!w1_nib || !w1_scale || !w2_nib || !w2_scale || !dst) return 0u;
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u) return 0u;
    if (inter_dim > 65535u || (latent_dim >> 5) > kMaxLatentBlocks) return 0u;
    const size_t max_need = compact_mxfp4_max_bytes(latent_dim, inter_dim);
    if (dst_capacity < max_need) return 0u;

#if EXTENSA_CODEC_HAS_AVX2
    if (codec_cpu_has_avx2()) {
        return compact_mxfp4_encode_parts_avx2(w1_nib, w1_scale, w2_nib, w2_scale,
                                               latent_dim, inter_dim, dst, dst_capacity, info);
    }
#endif
    return compact_mxfp4_encode_parts_scalar(w1_nib, w1_scale, w2_nib, w2_scale,
                                             latent_dim, inter_dim, dst, dst_capacity, info);
}

size_t compact_mxfp4_encode(const uint8_t* raw_canonical_slot,
                            uint32_t latent_dim,
                            uint32_t inter_dim,
                            uint8_t* dst,
                            size_t dst_capacity,
                            CompactMxfp4EncodeInfo* info) {
    if (!raw_canonical_slot) return 0u;
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u) return 0u;
    const size_t w1_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 2u);
    const size_t w1_sc_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent_dim) * (inter_dim / 2u);
    const uint8_t* w1 = raw_canonical_slot;
    const uint8_t* w1_sc = w1 + w1_bytes;
    const uint8_t* w2 = w1_sc + w1_sc_bytes;
    const uint8_t* w2_sc = w2 + w2_bytes;
    return compact_mxfp4_encode_parts(w1, w1_sc, w2, w2_sc, latent_dim, inter_dim, dst, dst_capacity, info);
}

bool compact_mxfp4_validate(const uint8_t* compact_record, size_t buffer_bytes) {
    if (!compact_record || buffer_bytes < sizeof(CompactMxfp4Header)) return false;
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, compact_record, sizeof(hdr));
    if (hdr.magic != kCompactMxfp4Magic || hdr.version != kCompactMxfp4Version ||
        hdr.header_bytes != sizeof(CompactMxfp4Header)) {
        return false;
    }
    if (hdr.latent_dim == 0u || hdr.inter_dim == 0u ||
        (hdr.latent_dim % 32u) != 0u || (hdr.inter_dim % 64u) != 0u) {
        return false;
    }
    if (hdr.inter_dim > 65535u || (hdr.latent_dim >> 5) > kMaxLatentBlocks) return false;
    if (hdr.total_bytes > buffer_bytes || (hdr.total_bytes & 63u) != 0u) return false;
    if (static_cast<uint32_t>(hdr.n_live) + static_cast<uint32_t>(hdr.n_dead) != hdr.inter_dim) return false;

    const uint32_t n_tasks = hdr.inter_dim / kTaskHiddenUnits;
    const uint32_t nb1 = hdr.latent_dim >> 5;
    const uint32_t v2 = hdr.latent_dim >> 4;
    const size_t col_stride = hdr.latent_dim >> 1;

    if (hdr.mask_off < sizeof(CompactMxfp4Header) || hdr.prefix_off < sizeof(CompactMxfp4Header) ||
        hdr.soff_off < sizeof(CompactMxfp4Header)) {
        return false;
    }
    if (static_cast<size_t>(hdr.mask_off) + static_cast<size_t>(n_tasks) * 8u > hdr.w1_off) return false;
    if (static_cast<size_t>(hdr.prefix_off) + static_cast<size_t>(n_tasks + 1u) * 2u > hdr.w1_off) return false;
    if (static_cast<size_t>(hdr.soff_off) + static_cast<size_t>(n_tasks + 1u) * 4u > hdr.w1_off) return false;
    if (static_cast<size_t>(hdr.w1_off) + static_cast<size_t>(hdr.n_live) * col_stride > hdr.w2_off) return false;
    if (static_cast<size_t>(hdr.w2_off) + static_cast<size_t>(hdr.n_live) * col_stride > hdr.scales_off) return false;
    if (static_cast<size_t>(hdr.scales_off) + hdr.scale_bytes + kCompactTailPad > hdr.total_bytes) return false;

    uint32_t running_live = 0u;
    size_t sp = 0u;
    for (uint32_t u = 0u; u < n_tasks; ++u) {
        const uint64_t mu = rd64(compact_record + hdr.mask_off + 8u * u);
        const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u);
        const uint32_t so = rd32(compact_record + hdr.soff_off + 4u * u);
        if (p0 != running_live || so != sp) return false;
        const uint32_t n = popcnt64_scalar(mu);
        running_live += n;
        for (uint32_t gi = 0u; 16u * gi < n; ++gi) {
            if (sp >= hdr.scale_bytes) return false;
            const size_t len = scale_unit_bytes(compact_record + hdr.scales_off + sp, nb1);
            if (len == 0u || sp + len > hdr.scale_bytes) return false;
            sp += len;
        }
        const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
        const uint32_t nb = n - na;
        if (na > 0u) {
            if (sp >= hdr.scale_bytes) return false;
            const size_t len = scale_unit_bytes(compact_record + hdr.scales_off + sp, v2);
            if (len == 0u || sp + len > hdr.scale_bytes) return false;
            sp += len;
        }
        if (nb > 0u) {
            if (sp >= hdr.scale_bytes) return false;
            const size_t len = scale_unit_bytes(compact_record + hdr.scales_off + sp, v2);
            if (len == 0u || sp + len > hdr.scale_bytes) return false;
            sp += len;
        }
    }
    if (rd16(compact_record + hdr.prefix_off + 2u * n_tasks) != hdr.n_live) return false;
    if (running_live != hdr.n_live) return false;
    if (rd32(compact_record + hdr.soff_off + 4u * n_tasks) != hdr.scale_bytes || sp != hdr.scale_bytes) return false;
    return true;
}

bool compact_mxfp4_decode_canonical(const uint8_t* compact_record,
                                    uint8_t* dst_canonical,
                                    size_t dst_capacity) {
    if (!compact_record || !dst_canonical) return false;
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, compact_record, sizeof(hdr));
    if (!compact_mxfp4_validate(compact_record, hdr.total_bytes)) return false;

    const size_t need = checked_slot_bytes(hdr.latent_dim, hdr.inter_dim);
    if (dst_capacity < need) return false;

#if EXTENSA_CODEC_HAS_AVX2
    if (codec_cpu_has_avx2()) {
        return compact_mxfp4_decode_canonical_avx2(compact_record, hdr, dst_canonical);
    }
#endif
    return compact_mxfp4_decode_canonical_scalar(compact_record, hdr, dst_canonical);
}

// ============================================================================
// CpuMxfp4Pool — WaitPkg Hybrid Thread Pool (Caller-as-Worker-0, 64 Tasks/Exp)
// ============================================================================

CpuMxfp4Pool::~CpuMxfp4Pool() {
    shutdown();
}

void CpuMxfp4Pool::init(uint32_t num_threads, CpuMxfp4Isa isa) {
    shutdown();
    if (isa == CpuMxfp4Isa::Auto) {
        isa = (requested_isa_ == CpuMxfp4Isa::Auto) ? cpu_mxfp4_best_isa() : requested_isa_;
    }
    if (!cpu_mxfp4_isa_supported(isa)) {
        throw std::invalid_argument(std::string("unsupported CPU MXFP4 ISA: ") + cpu_mxfp4_isa_name(isa));
    }
    isa_ = isa;
    requested_isa_ = isa;
    exact_w1_ = extensa::env::parse_env_bool("EXTENSA_CPU_MXFP4_EXACT_W1", false);

    const CpuTopologyPlan topo = discover_cpu_topology();
    const uint32_t hw = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.all_cpus.size()));
    worker_cpus_ = topo.all_cpus;
    // Default excludes off-L3 LP-E cores & SMT siblings; on hybrid Intel CPUs (e.g. 6P+8E+2LP-E)
    // prefer hybrid_mid_active (6P+6E=12T) so 2 E-cores + LP-E stay free for OS/CUDA/I/O without straggler tails.
    const uint32_t auto_threads = (topo.hybrid_mid_active > 0u) ? topo.hybrid_mid_active : topo.default_threads;
    const uint32_t target_threads = (num_threads == 0u)
                                        ? std::min(auto_threads, kMaxPoolThreads)
                                        : std::clamp(num_threads, 1u, std::min(hw, kMaxPoolThreads));
    total_threads_ = std::max<uint32_t>(1u, target_threads);
    EXTENSA_ASSERT(total_threads_ <= kMaxPoolThreads);
    num_pcores_ = (topo.p_core_count > 0u && topo.p_core_count < total_threads_) ? topo.p_core_count : 0u;
    tail_guard_ = (num_pcores_ > 0u) ? 4u : 0u;

    // Pin calling thread (worker 0) to first fast P-core so it never drifts onto an E/LP-E core or preempts workers.
    init_thread_id_ = std::this_thread::get_id();
    if (total_threads_ > 1u && worker_cpus_.size() >= total_threads_ && hw >= 4u) {
#ifndef _WIN32
        has_saved_affinity_ = (sched_getaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_) == 0);
        extensa::compat::pin_thread_to_cpu(worker_cpus_[0]);
#else
        if (worker_cpus_[0] < 64u) {
            const DWORD_PTR prev = ::SetThreadAffinityMask(::GetCurrentThread(),
                                                           static_cast<DWORD_PTR>(1ULL << worker_cpus_[0]));
            if (prev != 0) {
                saved_win_affinity_ = static_cast<uintptr_t>(prev);
                has_saved_affinity_ = true;
            }
        } else {
            extensa::compat::pin_thread_to_cpu(worker_cpus_[0]);
        }
#endif
    }

    const CpuSpinMode spin_mode = parse_cpu_spin_mode(std::getenv("EXTENSA_CPU_SPIN_MODE"));
    use_hybrid_spin_ = (spin_mode == CpuSpinMode::Auto || spin_mode == CpuSpinMode::Hybrid);
    use_waitpkg_ = cpu_supports_waitpkg() &&
                   (spin_mode == CpuSpinMode::Auto || spin_mode == CpuSpinMode::Hybrid ||
                    spin_mode == CpuSpinMode::Tpause);
    pcore_spin_us_ = cpu_nvfp4_detail::read_pcore_spin_us_env();
    tsc_per_us_ = cpu_nvfp4_detail::query_tsc_per_us();

    // Allocate 64-byte-aligned per-worker scratch ONCE (zero hot-path heap allocations!).
    scratch_count_ = total_threads_;
    void* mem = extensa::compat::aligned_alloc_bytes(64u, sizeof(AlignedScratch) * scratch_count_);
    if (!mem) throw std::bad_alloc();
    scratch_pool_ = static_cast<AlignedScratch*>(mem);
    for (uint32_t i = 0u; i < scratch_count_; ++i) {
        new (&scratch_pool_[i]) AlignedScratch();
        scratch_pool_[i].spin_mode = spin_mode;
    }

    stop_.store(false, std::memory_order_relaxed);
    epoch_.store(0ull, std::memory_order_relaxed);
    next_task_.store(0u, std::memory_order_relaxed);
    done_workers_.store(0u, std::memory_order_relaxed);
    sleeping_.store(0u, std::memory_order_relaxed);
    pending_ = false;
    warm_count_.store(0u, std::memory_order_relaxed);
    warm_active_.store(0u, std::memory_order_relaxed);
    for (uint32_t i = 0u; i < kMaxWarmRecords; ++i) {
        warm_ptrs_[i].store(nullptr, std::memory_order_relaxed);
    }

    // Worker 0 is the caller thread; spawn background workers 1..total_threads_-1.
    if (total_threads_ > 1u) {
        workers_.reserve(total_threads_ - 1u);
        for (uint32_t tid = 1u; tid < total_threads_; ++tid) {
            workers_.emplace_back(&CpuMxfp4Pool::worker_loop, this, tid);
        }
    }
}

void CpuMxfp4Pool::shutdown() {
    if (pending_) wait();
    clear_warm_list();
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            epoch_.fetch_add(1ull, std::memory_order_release);
        }
        cv_.notify_all();
        for (std::thread& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
    }
    if (scratch_pool_) {
        for (uint32_t i = 0u; i < scratch_count_; ++i) {
            scratch_pool_[i].~AlignedScratch();
        }
        extensa::compat::aligned_free_bytes(scratch_pool_);
        scratch_pool_ = nullptr;
        scratch_count_ = 0u;
    }
    total_threads_ = 0u;
    num_pcores_ = 0u;
    pending_ = false;
    stop_.store(false, std::memory_order_relaxed);
    if (has_saved_affinity_ && std::this_thread::get_id() == init_thread_id_) {
#ifndef _WIN32
        (void) sched_setaffinity(0, sizeof(cpu_set_t), &saved_caller_affinity_);
#else
        if (saved_win_affinity_ != 0u) {
            (void) ::SetThreadAffinityMask(::GetCurrentThread(), static_cast<DWORD_PTR>(saved_win_affinity_));
        }
#endif
        has_saved_affinity_ = false;
    }
}

void CpuMxfp4Pool::ensure_initialized() {
    if (total_threads_ == 0u) init(1u, requested_isa_);
}

void CpuMxfp4Pool::set_warm_list(const uint8_t* const* compact_records, uint32_t count) {
    // Quiesce any active spinning warm-list readers before updating pointers so old buffers
    // can never be read concurrently with pointer replacement or chunk reclamation.
    clear_warm_list();
    const uint32_t n = compact_records ? std::min(count, kMaxWarmRecords) : 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        warm_ptrs_[i].store(compact_records[i], std::memory_order_release);
    }
    for (uint32_t i = n; i < kMaxWarmRecords; ++i) {
        warm_ptrs_[i].store(nullptr, std::memory_order_release);
    }
    warm_count_.store(n, std::memory_order_seq_cst);
    if (n > 0u) {
        warm_gen_.fetch_add(1ull, std::memory_order_release);
    }
}

void CpuMxfp4Pool::clear_warm_list() {
    warm_count_.store(0u, std::memory_order_seq_cst);
    while (warm_active_.load(std::memory_order_seq_cst) != 0u) {
        cpu_pause();
    }
}

void CpuMxfp4Pool::touch_warm_list_step(uint32_t tid, uint64_t seen_epoch) {
    warm_active_.fetch_add(1u, std::memory_order_seq_cst);
    struct ActiveGuard {
        std::atomic<uint32_t>& counter;
        ~ActiveGuard() { counter.fetch_sub(1u, std::memory_order_release); }
    } guard{warm_active_};

    const uint32_t n = warm_count_.load(std::memory_order_seq_cst);
    if (n == 0u || total_threads_ <= 1u) return;
    // Partition predicted records' W1 streams across spinning workers to pull lines into L3.
    const uint32_t rec_idx = tid % n;
    const uint8_t* rec = warm_ptrs_[rec_idx].load(std::memory_order_acquire);
    if (!rec) return;
    CompactMxfp4Header hdr{};
    std::memcpy(&hdr, rec, sizeof(hdr));
    if (hdr.magic != kCompactMxfp4Magic || hdr.w2_off <= hdr.w1_off || hdr.w2_off > hdr.total_bytes) return;
    const size_t w1_len = hdr.w2_off - hdr.w1_off;
    const uint32_t sharers = std::max<uint32_t>(1u, (total_threads_ + n - 1u) / n);
    const uint32_t part = tid / n;
    const size_t start = (w1_len * part) / sharers;
    const size_t end = (w1_len * (part + 1u)) / sharers;
    uint32_t acc = 0u;
    const volatile uint8_t* p = rec + hdr.w1_off;
    size_t step_cnt = 0u;
    for (size_t off = start; off < end; off += 64u) {
        if ((step_cnt++ & 15u) == 0u) {
            if (warm_count_.load(std::memory_order_relaxed) == 0u ||
                epoch_.load(std::memory_order_relaxed) != seen_epoch ||
                stop_.load(std::memory_order_relaxed)) {
                break;
            }
        }
        acc ^= p[off];
    }
    if (scratch_pool_ && tid < scratch_count_) {
        scratch_pool_[tid].scratch.sink ^= acc;
    }
}

void CpuMxfp4Pool::worker_loop(uint32_t tid) {
    if (tid < worker_cpus_.size() && std::thread::hardware_concurrency() >= 4u) {
        extensa::compat::pin_thread_to_cpu(worker_cpus_[tid]);
    }
    uint64_t seen = 0ull;
    uint64_t seen_warm = 0ull;
    const bool is_pcore = (num_pcores_ == 0u) || (tid < num_pcores_);
    const uint64_t tpu = tsc_per_us_;
    const CpuSpinMode spin_mode = (scratch_pool_ && tid < scratch_count_)
                                      ? scratch_pool_[tid].spin_mode
                                      : CpuSpinMode::Auto;

    while (true) {
        uint64_t cur = epoch_.load(std::memory_order_acquire);
        if (cur == seen) {
            const uint64_t wg = warm_gen_.load(std::memory_order_acquire);
            if (wg != seen_warm && warm_count_.load(std::memory_order_relaxed) > 0u) {
                seen_warm = wg;
                touch_warm_list_step(tid, seen);
                cur = epoch_.load(std::memory_order_acquire);
            }
        }
        if (cur == seen) {
            if (spin_mode == CpuSpinMode::Legacy) {
                for (int spin = 0; spin < 400000; ++spin) {
                    cpu_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            } else if (spin_mode == CpuSpinMode::Short) {
                const uint64_t deadline = cpu_nvfp4_detail::read_tsc_fast() + 350ull * tpu;
                while (cpu_nvfp4_detail::read_tsc_fast() < deadline) {
                    cpu_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            } else {
                // Default Auto/Hybrid keeps workers warm across back-to-back MoE layers (~150-350 us)
                // via a short 450 us WaitPkg C0.1 window, then enters true OS futex sleep during multi-ms
                // NVMe/prefill/promotion pauses to preserve laptop shared TDP. Explicit `tpause`/`umwait`
                // retains the longer 15 ms WaitPkg window for ablation benchmarking.
                const bool explicit_long_waitpkg = (spin_mode == CpuSpinMode::Tpause);
                const uint64_t hot_us = explicit_long_waitpkg
                                            ? 25ull
                                            : (is_pcore
                                                   ? (use_waitpkg_ ? static_cast<uint64_t>(pcore_spin_us_)
                                                                   : static_cast<uint64_t>(std::max<uint32_t>(pcore_spin_us_, 400u)))
                                                   : (use_waitpkg_ ? 15ull : 400ull));
                if (hot_us > 0ull) {
                    const uint64_t deadline = cpu_nvfp4_detail::read_tsc_fast() + hot_us * tpu;
                    while (cpu_nvfp4_detail::read_tsc_fast() < deadline) {
                        cpu_pause();
                        cur = epoch_.load(std::memory_order_acquire);
                        if (cur != seen) break;
                    }
                }
                if (cur == seen && use_waitpkg_) {
                    const uint64_t umwait_us = explicit_long_waitpkg ? 15000ull : 450ull;
                    const uint64_t wait_deadline = cpu_nvfp4_detail::read_tsc_fast() + umwait_us * tpu;
                    while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                        if (stop_.load(std::memory_order_acquire)) break;
                        if (cpu_nvfp4_detail::read_tsc_fast() >= wait_deadline) break;
                        cpu_nvfp4_detail::waitpkg_umwait_epoch(&epoch_, seen, wait_deadline);
                    }
                }
            }
        }
        if (cur == seen && !stop_.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            sleeping_.fetch_add(1u, std::memory_order_seq_cst);
            cv_.wait(lk, [&]() {
                return stop_.load(std::memory_order_seq_cst) ||
                       epoch_.load(std::memory_order_seq_cst) != seen;
            });
            sleeping_.fetch_sub(1u, std::memory_order_seq_cst);
            cur = epoch_.load(std::memory_order_acquire);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        execute_tasks(tid);
        done_workers_.fetch_add(1u, std::memory_order_release);
    }
}

void CpuMxfp4Pool::reduce_expert_partials(uint32_t e_idx) {
    const KernelOps& ops = select_ops(isa_);
    const uint32_t tpe = tasks_per_expert_;
    EXTENSA_ASSERT(tpe > 0u && tpe <= kMaxTasksPerExpert);
    const float* srcs[kMaxTasksPerExpert];

    if (job_kind_ == JobKind::CompactWeighted) {
        const uint32_t r = e_idx % kPartialRing;
        const size_t ring_base = static_cast<size_t>(r) * tpe * batch_;
        for (uint32_t b = 0u; b < batch_; ++b) {
            const size_t pair_idx = static_cast<size_t>(e_idx) * batch_ + b;
            for (uint32_t u = 0u; u < tpe; ++u) {
                srcs[u] = task_partials_.data() + (ring_base + static_cast<size_t>(u) * batch_ + b) * latent_dim_;
            }
            ops.reduce_add(expert_outputs_.data() + pair_idx * latent_dim_, srcs, tpe, latent_dim_);
        }
    } else if (job_kind_ == JobKind::CompactGrouped) {
        const uint32_t r = e_idx % kPartialRing;
        const uint32_t p_base = job_u_partial_base_[e_idx];
        const uint32_t cnt = job_u_cnt_[e_idx];
        const size_t ring_base = static_cast<size_t>(r) * tpe * max_u_cnt_;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t out_slot = p_base + k;
            for (uint32_t u = 0u; u < tpe; ++u) {
                srcs[u] = task_partials_.data() + (ring_base + static_cast<size_t>(u) * max_u_cnt_ + k) * latent_dim_;
            }
            ops.reduce_add(expert_outputs_.data() + static_cast<size_t>(out_slot) * latent_dim_, srcs, tpe, latent_dim_);
        }
    }
}

void CpuMxfp4Pool::execute_tasks(uint32_t tid) {
    const KernelOps& ops = select_ops(isa_);
    TaskScratch& scratch = scratch_pool_[tid].scratch;
    const uint32_t nb1 = latent_dim_ >> 5;
    const uint32_t tpe = tasks_per_expert_;
    const uint32_t total = total_tasks_;
    const bool is_ecore = (num_pcores_ > 0u) && (tid >= num_pcores_);

    auto next_w1_range = [&](uint32_t next_t, const uint8_t*& p0, const uint8_t*& pe) noexcept {
        p0 = nullptr;
        pe = nullptr;
        if (next_t >= total) return;
        const uint32_t e_idx = next_t / tpe;
        const uint32_t u = next_t % tpe;
        const uint8_t* rec = job_experts_[e_idx];
        CompactMxfp4Header hdr{};
        std::memcpy(&hdr, rec, sizeof(hdr));
        const uint32_t live0 = rd16(rec + hdr.prefix_off + 2u * u);
        const uint32_t live1 = rd16(rec + hdr.prefix_off + 2u * (u + 1u));
        const size_t col_stride = hdr.latent_dim >> 1;
        p0 = rec + hdr.w1_off + col_stride * live0;
        const size_t span = std::min<size_t>(col_stride * (live1 - live0), 8192u);
        pe = p0 + span;
    };

    while (true) {
        if (is_ecore && tail_guard_ > 0u) {
            const uint32_t peek = next_task_.load(std::memory_order_relaxed);
            if (peek + tail_guard_ >= total) break;
        }
        const uint32_t t = next_task_.fetch_add(1u, std::memory_order_relaxed);
        if (t >= total) break;

        const uint32_t e_idx = t / tpe;
        const uint32_t u = t % tpe;

        if (job_kind_ == JobKind::CompactWeighted) {
            const uint32_t r = e_idx % kPartialRing;
            while (ring_ready_[r].load(std::memory_order_acquire) < e_idx) {
                cpu_pause();
            }
            const uint8_t* rec = job_experts_[e_idx];
            const float w = job_weights_[e_idx];
            const uint8_t* pf_cur = nullptr;
            const uint8_t* pf_end = nullptr;
            next_w1_range(t + 1u, pf_cur, pf_end);
            const size_t task_base = (static_cast<size_t>(r) * tpe + u) * batch_;
            float* task_out = task_partials_.data() + task_base * latent_dim_;
            std::memset(task_out, 0, static_cast<size_t>(batch_) * latent_dim_ * sizeof(float));

            if (batch_ == 1u) {
                const XQuantView xq{input_, input_q8_.data(), input_scale_.data(), input_corr_.data()};
                ops.run_task_one(scratch, xq, rec, u, w, task_out, tanh_clamp_scale_, exact_w1_, pf_cur, pf_end);
            } else {
                for (uint32_t b0 = 0u; b0 < batch_; b0 += kMaxStackBatch) {
                    const uint32_t nb = std::min<uint32_t>(kMaxStackBatch, batch_ - b0);
                    XQuantView xqs[kMaxStackBatch];
                    float ws[kMaxStackBatch];
                    float* outs[kMaxStackBatch];
                    for (uint32_t i = 0u; i < nb; ++i) {
                        const uint32_t b = b0 + i;
                        xqs[i] = XQuantView{
                            input_ + static_cast<size_t>(b) * latent_dim_,
                            input_q8_.data() + static_cast<size_t>(b) * latent_dim_,
                            input_scale_.data() + static_cast<size_t>(b) * nb1,
                            input_corr_.data() + static_cast<size_t>(b) * nb1,
                        };
                        ws[i] = w;
                        outs[i] = task_out + static_cast<size_t>(b) * latent_dim_;
                    }
                    ops.run_task_batch(scratch, xqs, ws, nb, rec, u, outs, tanh_clamp_scale_, exact_w1_,
                                       (b0 + nb >= batch_) ? pf_cur : nullptr,
                                       (b0 + nb >= batch_) ? pf_end : nullptr);
                }
            }
            if (edone_[e_idx].fetch_add(1u, std::memory_order_acq_rel) + 1u == tpe) {
                reduce_expert_partials(e_idx);
                ring_ready_[r].store(e_idx + kPartialRing, std::memory_order_release);
            }
        } else if (job_kind_ == JobKind::CompactGrouped) {
            const uint32_t r = e_idx % kPartialRing;
            while (ring_ready_[r].load(std::memory_order_acquire) < e_idx) {
                cpu_pause();
            }
            const uint8_t* rec = job_experts_[e_idx];
            const uint32_t off = job_u_off_[e_idx];
            const uint32_t cnt = job_u_cnt_[e_idx];
            const uint8_t* pf_cur = nullptr;
            const uint8_t* pf_end = nullptr;
            next_w1_range(t + 1u, pf_cur, pf_end);
            if (cnt > 0u) {
                const size_t task_base = (static_cast<size_t>(r) * tpe + u) * max_u_cnt_;
                float* task_out = task_partials_.data() + task_base * latent_dim_;
                std::memset(task_out, 0, static_cast<size_t>(cnt) * latent_dim_ * sizeof(float));
                if (cnt == 1u) {
                    const uint32_t tok = job_pair_tok_[off];
                    const XQuantView xq{
                        input_ + static_cast<size_t>(tok) * latent_dim_,
                        input_q8_.data() + static_cast<size_t>(tok) * latent_dim_,
                        input_scale_.data() + static_cast<size_t>(tok) * nb1,
                        input_corr_.data() + static_cast<size_t>(tok) * nb1,
                    };
                    ops.run_task_one(scratch, xq, rec, u, job_pair_w_[off], task_out,
                                     tanh_clamp_scale_, exact_w1_, pf_cur, pf_end);
                } else {
                    for (uint32_t c0 = 0u; c0 < cnt; c0 += kMaxStackBatch) {
                        const uint32_t nc = std::min<uint32_t>(kMaxStackBatch, cnt - c0);
                        XQuantView xqs[kMaxStackBatch];
                        float ws[kMaxStackBatch];
                        float* outs[kMaxStackBatch];
                        for (uint32_t i = 0u; i < nc; ++i) {
                            const uint32_t p_idx = off + c0 + i;
                            const uint32_t tok = job_pair_tok_[p_idx];
                            xqs[i] = XQuantView{
                                input_ + static_cast<size_t>(tok) * latent_dim_,
                                input_q8_.data() + static_cast<size_t>(tok) * latent_dim_,
                                input_scale_.data() + static_cast<size_t>(tok) * nb1,
                                input_corr_.data() + static_cast<size_t>(tok) * nb1,
                            };
                            ws[i] = job_pair_w_[p_idx];
                            outs[i] = task_out + static_cast<size_t>(c0 + i) * latent_dim_;
                        }
                        ops.run_task_batch(scratch, xqs, ws, nc, rec, u, outs, tanh_clamp_scale_, exact_w1_,
                                           (c0 + nc >= cnt) ? pf_cur : nullptr,
                                           (c0 + nc >= cnt) ? pf_end : nullptr);
                    }
                }
            }
            if (edone_[e_idx].fetch_add(1u, std::memory_order_acq_rel) + 1u == tpe) {
                reduce_expert_partials(e_idx);
                ring_ready_[r].store(e_idx + kPartialRing, std::memory_order_release);
            }
        } else if (job_kind_ == JobKind::RawWeighted) {
            const uint8_t* raw_slot = job_experts_[e_idx];
            const float w = job_weights_[e_idx];
            for (uint32_t b = 0u; b < batch_; ++b) {
                const size_t slot = (static_cast<size_t>(b) * count_ + e_idx) * tpe + u;
                float* p_out = task_partials_.data() + slot * latent_dim_;
                std::memset(p_out, 0, static_cast<size_t>(latent_dim_) * sizeof(float));
                const XQuantView xq{
                    input_ + static_cast<size_t>(b) * latent_dim_,
                    input_q8_.data() + static_cast<size_t>(b) * latent_dim_,
                    input_scale_.data() + static_cast<size_t>(b) * nb1,
                    input_corr_.data() + static_cast<size_t>(b) * nb1,
                };
                ops.run_raw_one(raw_slot, xq, latent_dim_, inter_dim_, u, tpe, w,
                                p_out, tanh_clamp_scale_, exact_w1_);
                task_dirty_[slot] = 1u;
            }
        }
    }
}

void CpuMxfp4Pool::reduce_job_outputs() {
    const KernelOps& ops = select_ops(isa_);
    const size_t total_out = static_cast<size_t>(batch_) * latent_dim_;
    std::memset(output_, 0, total_out * sizeof(float));

    // Level 2 of canonical two-level reduction: sum per-expert outputs in exact canonical order
    // so 1T == NT, sync == async, and B=1 == B=2..32 grouped verify are 0-ULP bit-exact!
    if (job_kind_ == JobKind::CompactWeighted) {
        for (uint32_t e = 0u; e < count_; ++e) {
            for (uint32_t b = 0u; b < batch_; ++b) {
                const size_t pair_idx = static_cast<size_t>(e) * batch_ + b;
                ops.accum_add(output_ + static_cast<size_t>(b) * latent_dim_,
                              expert_outputs_.data() + pair_idx * latent_dim_, latent_dim_);
            }
        }
        return;
    }
    if (job_kind_ == JobKind::CompactGrouped) {
        for (uint32_t e = 0u; e < count_; ++e) {
            const uint32_t off = job_u_off_[e];
            const uint32_t p_base = job_u_partial_base_[e];
            const uint32_t cnt = job_u_cnt_[e];
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint32_t p = off + k;
                const uint32_t out_slot = p_base + k;
                ops.accum_add(output_ + static_cast<size_t>(job_pair_tok_[p]) * latent_dim_,
                              expert_outputs_.data() + static_cast<size_t>(out_slot) * latent_dim_, latent_dim_);
            }
        }
        return;
    }

    // RawWeighted path (keep FP64 accumulation for Scalar reference parity tests).
    const uint32_t tpe = tasks_per_expert_;
    for (uint32_t b = 0u; b < batch_; ++b) {
        float* dst = output_ + static_cast<size_t>(b) * latent_dim_;
        const size_t b_base = static_cast<size_t>(b) * count_ * tpe;
        if (isa_ == CpuMxfp4Isa::Scalar) {
            std::vector<double> acc_d(latent_dim_, 0.0);
            for (size_t s = 0u; s < static_cast<size_t>(count_) * tpe; ++s) {
                if (!task_dirty_[b_base + s]) continue;
                const float* src = task_partials_.data() + (b_base + s) * latent_dim_;
                for (uint32_t o = 0u; o < latent_dim_; ++o) acc_d[o] += static_cast<double>(src[o]);
            }
            for (uint32_t o = 0u; o < latent_dim_; ++o) dst[o] = static_cast<float>(acc_d[o]);
        } else {
            for (size_t s = 0u; s < static_cast<size_t>(count_) * tpe; ++s) {
                if (!task_dirty_[b_base + s]) continue;
                ops.accum_add(dst, task_partials_.data() + (b_base + s) * latent_dim_, latent_dim_);
            }
        }
    }
}

void CpuMxfp4Pool::dispatch_job(bool sync_on_caller) {
    const size_t num_pairs =
        (job_kind_ == JobKind::CompactGrouped) ? static_cast<size_t>(total_pairs_)
                                               : (static_cast<size_t>(batch_) * count_);
    if (job_kind_ == JobKind::CompactWeighted) {
        const size_t ring_experts = std::min<size_t>(count_, kPartialRing);
        total_partial_slots_ = ring_experts * batch_ * tasks_per_expert_;
    } else if (job_kind_ == JobKind::CompactGrouped) {
        const size_t ring_experts = std::min<size_t>(count_, kPartialRing);
        total_partial_slots_ = ring_experts * max_u_cnt_ * tasks_per_expert_;
    } else {
        total_partial_slots_ = num_pairs * tasks_per_expert_;
    }
    const size_t need_floats = total_partial_slots_ * latent_dim_;
    if (task_partials_.size() < need_floats) task_partials_.resize(need_floats);
    if (job_kind_ == JobKind::RawWeighted) {
        task_dirty_.assign(total_partial_slots_, 0u);
    } else {
        const size_t need_exp_out = num_pairs * latent_dim_;
        if (expert_outputs_.size() < need_exp_out) expert_outputs_.resize(need_exp_out);
        EXTENSA_ASSERT(count_ <= kCpuMxfp4MaxGroupedExperts);
        for (uint32_t e = 0u; e < count_; ++e) {
            edone_[e].store(0u, std::memory_order_relaxed);
        }
        for (uint32_t r = 0u; r < kPartialRing; ++r) {
            ring_ready_[r].store(r, std::memory_order_relaxed);
        }
    }

    next_task_.store(0u, std::memory_order_relaxed);
    done_workers_.store(0u, std::memory_order_relaxed);

    if (total_threads_ <= 1u) {
        if (sync_on_caller) {
            execute_tasks(0u);
            reduce_job_outputs();
            pending_ = false;
        } else {
            pending_ = true;
        }
        return;
    }

    pending_ = true;
    epoch_.fetch_add(1ull, std::memory_order_seq_cst);
    if (sleeping_.load(std::memory_order_seq_cst) > 0u) {
        std::lock_guard<std::mutex> lk(cv_mu_);
        cv_.notify_all();
    }

    if (sync_on_caller) {
        wait();
    }
}

void CpuMxfp4Pool::wait() {
    if (!pending_) return;
    // Caller participates as worker 0 (zero idle spin while tasks remain!).
    execute_tasks(0u);

    const uint32_t expected = (total_threads_ > 1u) ? (total_threads_ - 1u) : 0u;
    if (expected > 0u) {
        if (use_waitpkg_) {
            const uint64_t tpu = tsc_per_us_;
            if (use_hybrid_spin_ && pcore_spin_us_ > 0u) {
                const uint64_t deadline = cpu_nvfp4_detail::read_tsc_fast() +
                                          static_cast<uint64_t>(pcore_spin_us_) * tpu;
                while (done_workers_.load(std::memory_order_acquire) < expected &&
                       cpu_nvfp4_detail::read_tsc_fast() < deadline) {
                    cpu_pause();
                }
            }
            while (done_workers_.load(std::memory_order_acquire) < expected) {
                cpu_nvfp4_detail::waitpkg_umwait_u32_lt(
                    &done_workers_, expected, cpu_nvfp4_detail::read_tsc_fast() + 500ull * tpu);
            }
        } else {
            while (done_workers_.load(std::memory_order_acquire) < expected) {
                cpu_pause();
            }
        }
    }
    reduce_job_outputs();
    pending_ = false;
}

void CpuMxfp4Pool::prepare_inputs(const float* x_batch, const uint16_t* x_batch_bf16,
                                  uint32_t batch, uint32_t latent_dim) {
    const size_t n_elem = static_cast<size_t>(batch) * latent_dim;
    const uint32_t nb1 = latent_dim >> 5;
    if (x_batch_bf16 != nullptr) {
        owned_input_.resize(n_elem);
        for (size_t i = 0u; i < n_elem; ++i) owned_input_[i] = bf16_to_f32(x_batch_bf16[i]);
        input_ = owned_input_.data();
    } else {
        input_ = x_batch;
    }

    input_q8_.resize(n_elem);
    input_scale_.resize(static_cast<size_t>(batch) * nb1);
    input_corr_.resize(static_cast<size_t>(batch) * nb1);
    if (isa_ != CpuMxfp4Isa::Scalar && !exact_w1_) {
        for (uint32_t b = 0u; b < batch; ++b) {
            quantize_x_row(input_ + static_cast<size_t>(b) * latent_dim, latent_dim,
                           input_q8_.data() + static_cast<size_t>(b) * latent_dim,
                           input_scale_.data() + static_cast<size_t>(b) * nb1,
                           input_corr_.data() + static_cast<size_t>(b) * nb1);
        }
    }
}

void CpuMxfp4Pool::submit_raw_impl(const uint8_t* const* expert_ptrs,
                                   size_t slot_bytes,
                                   const float* weights,
                                   uint32_t count,
                                   const float* x_batch,
                                   const uint16_t* x_batch_bf16,
                                   float* y_batch,
                                   uint32_t batch,
                                   uint32_t latent_dim,
                                   uint32_t inter_dim,
                                   float tanh_clamp_scale,
                                   bool sync_on_caller) {
    if (pending_) wait();
    const size_t expected_bytes = checked_slot_bytes(latent_dim, inter_dim);
    if (slot_bytes < expected_bytes) {
        throw std::invalid_argument("MXFP4 expert slot_bytes is smaller than expected");
    }
    if (count > kCpuMxfp4MaxExperts) {
        throw std::invalid_argument("MXFP4 expert count exceeds kCpuMxfp4MaxExperts");
    }
    if (batch == 0u || count == 0u) {
        if (y_batch && batch > 0u) {
            std::memset(y_batch, 0, static_cast<size_t>(batch) * latent_dim * sizeof(float));
        }
        return;
    }
    if (!expert_ptrs || !weights || !y_batch || (!x_batch && !x_batch_bf16)) {
        throw std::invalid_argument("MXFP4 null pointer argument");
    }
    ensure_initialized();
    prepare_inputs(x_batch, x_batch_bf16, batch, latent_dim);

    job_kind_ = JobKind::RawWeighted;
    job_experts_.assign(expert_ptrs, expert_ptrs + count);
    job_weights_.assign(weights, weights + count);
    output_ = y_batch;
    slot_bytes_ = slot_bytes;
    count_ = count;
    batch_ = batch;
    latent_dim_ = latent_dim;
    inter_dim_ = inter_dim;
    tanh_clamp_scale_ = tanh_clamp_scale;

    // Fine-grained tasks over 32-unit inter blocks (16..32 tasks/expert) so even count=1 saturates all cores!
    // For Scalar FP64-reference mode, keep whole-expert tasks when count >= total_threads_ to avoid mid-row FP32 rounding.
    const uint32_t inter_blocks = inter_dim >> 5;
    if (isa_ == CpuMxfp4Isa::Scalar && count >= total_threads_) {
        tasks_per_expert_ = 1u;
    } else {
        tasks_per_expert_ = (total_threads_ <= 1u) ? 1u : std::min<uint32_t>(inter_blocks, 32u);
    }
    total_tasks_ = count * tasks_per_expert_;
    dispatch_job(sync_on_caller);
}

void CpuMxfp4Pool::submit_compact_impl(const uint8_t* const* compact_records,
                                       const float* weights,
                                       uint32_t count,
                                       const float* x_batch,
                                       float* y_batch,
                                       uint32_t batch,
                                       uint32_t latent_dim,
                                       uint32_t inter_dim,
                                       float tanh_clamp_scale,
                                       bool sync_on_caller) {
    if (pending_) wait();
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u ||
        (latent_dim >> 5) > kMaxLatentBlocks || inter_dim > 65535u) {
        throw std::invalid_argument("compact MXFP4 requires latent % 32 == 0 (<=4096) and inter % 64 == 0 (<=65535)");
    }
    if (count > kCpuMxfp4MaxGroupedExperts) {
        throw std::invalid_argument("compact MXFP4 expert count exceeds kCpuMxfp4MaxGroupedExperts");
    }
    if (batch == 0u || count == 0u) {
        if (y_batch && batch > 0u) {
            std::memset(y_batch, 0, static_cast<size_t>(batch) * latent_dim * sizeof(float));
        }
        return;
    }
    if (!compact_records || !weights || !x_batch || !y_batch) {
        throw std::invalid_argument("compact MXFP4 null pointer argument");
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (!compact_records[i]) throw std::invalid_argument("compact MXFP4 null record pointer");
        CompactMxfp4Header hdr{};
        std::memcpy(&hdr, compact_records[i], sizeof(hdr));
        if (hdr.magic != kCompactMxfp4Magic || hdr.version != kCompactMxfp4Version ||
            hdr.latent_dim != latent_dim || hdr.inter_dim != inter_dim) {
            throw std::invalid_argument("compact MXFP4 record header mismatch");
        }
    }
    ensure_initialized();
    prepare_inputs(x_batch, nullptr, batch, latent_dim);

    job_kind_ = JobKind::CompactWeighted;
    job_experts_.assign(compact_records, compact_records + count);
    job_weights_.assign(weights, weights + count);
    output_ = y_batch;
    count_ = count;
    batch_ = batch;
    latent_dim_ = latent_dim;
    inter_dim_ = inter_dim;
    tanh_clamp_scale_ = tanh_clamp_scale;
    tasks_per_expert_ = inter_dim / kTaskHiddenUnits;  // 64 tasks/expert for Mistral 5 Nano
    total_tasks_ = count * tasks_per_expert_;
    dispatch_job(sync_on_caller);
}

void CpuMxfp4Pool::submit_grouped_compact_impl(const uint8_t* const* unique_records,
                                               const uint32_t* unique_off,
                                               const uint32_t* unique_cnt,
                                               uint32_t num_unique,
                                               const uint32_t* pair_tok,
                                               const float* pair_w,
                                               const float* x_batch,
                                               float* y_batch,
                                               uint32_t batch,
                                               uint32_t latent_dim,
                                               uint32_t inter_dim,
                                               float tanh_clamp_scale,
                                               bool sync_on_caller) {
    if (pending_) wait();
    if (latent_dim == 0u || inter_dim == 0u || (latent_dim % 32u) != 0u || (inter_dim % 64u) != 0u ||
        (latent_dim >> 5) > kMaxLatentBlocks || inter_dim > 65535u) {
        throw std::invalid_argument("grouped compact MXFP4 requires latent % 32 == 0 (<=4096) and inter % 64 == 0 (<=65535)");
    }
    if (batch > kCpuMxfp4MaxVerifyBatch || num_unique > kCpuMxfp4MaxGroupedExperts) {
        throw std::invalid_argument("grouped compact MXFP4 exceeds batch or unique expert limits");
    }
    if (batch == 0u || num_unique == 0u) {
        if (y_batch && batch > 0u) {
            std::memset(y_batch, 0, static_cast<size_t>(batch) * latent_dim * sizeof(float));
        }
        return;
    }
    if (!unique_records || !unique_off || !unique_cnt || !pair_tok || !pair_w || !x_batch || !y_batch) {
        throw std::invalid_argument("grouped compact MXFP4 null pointer argument");
    }
    uint64_t max_pair_end64 = 0ull;
    for (uint32_t u = 0u; u < num_unique; ++u) {
        if (!unique_records[u]) throw std::invalid_argument("grouped compact MXFP4 null record pointer");
        CompactMxfp4Header hdr{};
        std::memcpy(&hdr, unique_records[u], sizeof(hdr));
        if (hdr.magic != kCompactMxfp4Magic || hdr.version != kCompactMxfp4Version ||
            hdr.latent_dim != latent_dim || hdr.inter_dim != inter_dim) {
            throw std::invalid_argument("grouped compact MXFP4 record header mismatch");
        }
        const uint64_t end64 = static_cast<uint64_t>(unique_off[u]) + static_cast<uint64_t>(unique_cnt[u]);
        if (end64 > static_cast<uint64_t>(UINT32_MAX)) {
            throw std::invalid_argument("grouped compact MXFP4 unique_off + unique_cnt overflow");
        }
        if (end64 > max_pair_end64) max_pair_end64 = end64;
    }
    const uint32_t max_pair_end = static_cast<uint32_t>(max_pair_end64);
    for (uint32_t p = 0u; p < max_pair_end; ++p) {
        if (pair_tok[p] >= batch) {
            throw std::invalid_argument("grouped compact MXFP4 pair_tok out of range");
        }
    }

    ensure_initialized();
    prepare_inputs(x_batch, nullptr, batch, latent_dim);

    job_kind_ = JobKind::CompactGrouped;
    job_experts_.assign(unique_records, unique_records + num_unique);
    job_u_off_.assign(unique_off, unique_off + num_unique);
    job_u_cnt_.assign(unique_cnt, unique_cnt + num_unique);
    job_u_partial_base_.resize(num_unique);
    uint64_t sum_pairs64 = 0ull;
    uint32_t max_cnt = 1u;
    for (uint32_t u = 0u; u < num_unique; ++u) {
        job_u_partial_base_[u] = static_cast<uint32_t>(sum_pairs64);
        if (unique_cnt[u] > max_cnt) max_cnt = unique_cnt[u];
        sum_pairs64 += static_cast<uint64_t>(unique_cnt[u]);
        if (sum_pairs64 > static_cast<uint64_t>(UINT32_MAX)) {
            throw std::invalid_argument("grouped compact MXFP4 total pair count overflow");
        }
    }
    job_pair_tok_.assign(pair_tok, pair_tok + max_pair_end);
    job_pair_w_.assign(pair_w, pair_w + max_pair_end);
    total_pairs_ = static_cast<uint32_t>(sum_pairs64);
    max_u_cnt_ = max_cnt;
    output_ = y_batch;
    count_ = num_unique;
    batch_ = batch;
    latent_dim_ = latent_dim;
    inter_dim_ = inter_dim;
    tanh_clamp_scale_ = tanh_clamp_scale;
    tasks_per_expert_ = inter_dim / kTaskHiddenUnits;
    total_tasks_ = num_unique * tasks_per_expert_;
    dispatch_job(sync_on_caller);
}

void CpuMxfp4Pool::submit(const uint8_t* const* expert_ptrs, size_t slot_bytes,
                          const float* weights, uint32_t count, const float* x_batch,
                          float* y_batch, uint32_t batch, uint32_t latent_dim,
                          uint32_t inter_dim, float tanh_clamp_scale) {
    submit_raw_impl(expert_ptrs, slot_bytes, weights, count, x_batch, nullptr, y_batch,
                    batch, latent_dim, inter_dim, tanh_clamp_scale, false);
}

void CpuMxfp4Pool::submit_bf16(const uint8_t* const* expert_ptrs, size_t slot_bytes,
                               const float* weights, uint32_t count, const uint16_t* x_batch_bf16,
                               float* y_batch, uint32_t batch, uint32_t latent_dim,
                               uint32_t inter_dim, float tanh_clamp_scale) {
    submit_raw_impl(expert_ptrs, slot_bytes, weights, count, nullptr, x_batch_bf16, y_batch,
                    batch, latent_dim, inter_dim, tanh_clamp_scale, false);
}

void CpuMxfp4Pool::compute_experts(const uint8_t* const* expert_ptrs, size_t slot_bytes,
                                   const float* weights, uint32_t count, const float* x_batch,
                                   float* y_batch, uint32_t batch, uint32_t latent_dim,
                                   uint32_t inter_dim, float tanh_clamp_scale) {
    submit_raw_impl(expert_ptrs, slot_bytes, weights, count, x_batch, nullptr, y_batch,
                    batch, latent_dim, inter_dim, tanh_clamp_scale, true);
}

void CpuMxfp4Pool::compute_experts_bf16(const uint8_t* const* expert_ptrs, size_t slot_bytes,
                                        const float* weights, uint32_t count,
                                        const uint16_t* x_batch_bf16, float* y_batch,
                                        uint32_t batch, uint32_t latent_dim,
                                        uint32_t inter_dim, float tanh_clamp_scale) {
    submit_raw_impl(expert_ptrs, slot_bytes, weights, count, nullptr, x_batch_bf16, y_batch,
                    batch, latent_dim, inter_dim, tanh_clamp_scale, true);
}

void CpuMxfp4Pool::submit_compact(const uint8_t* const* compact_records, const float* weights,
                                  uint32_t count, const float* x_batch, float* y_batch,
                                  uint32_t batch, uint32_t latent_dim, uint32_t inter_dim,
                                  float tanh_clamp_scale) {
    submit_compact_impl(compact_records, weights, count, x_batch, y_batch,
                        batch, latent_dim, inter_dim, tanh_clamp_scale, false);
}

void CpuMxfp4Pool::compute_compact(const uint8_t* const* compact_records, const float* weights,
                                   uint32_t count, const float* x_batch, float* y_batch,
                                   uint32_t batch, uint32_t latent_dim, uint32_t inter_dim,
                                   float tanh_clamp_scale) {
    submit_compact_impl(compact_records, weights, count, x_batch, y_batch,
                        batch, latent_dim, inter_dim, tanh_clamp_scale, true);
}

void CpuMxfp4Pool::submit_grouped_compact(const uint8_t* const* unique_records,
                                          const uint32_t* unique_off, const uint32_t* unique_cnt,
                                          uint32_t num_unique, const uint32_t* pair_tok,
                                          const float* pair_w, const float* x_batch,
                                          float* y_batch, uint32_t batch, uint32_t latent_dim,
                                          uint32_t inter_dim, float tanh_clamp_scale) {
    submit_grouped_compact_impl(unique_records, unique_off, unique_cnt, num_unique,
                                pair_tok, pair_w, x_batch, y_batch, batch, latent_dim,
                                inter_dim, tanh_clamp_scale, false);
}

void CpuMxfp4Pool::compute_grouped_compact(const uint8_t* const* unique_records,
                                           const uint32_t* unique_off, const uint32_t* unique_cnt,
                                           uint32_t num_unique, const uint32_t* pair_tok,
                                           const float* pair_w, const float* x_batch,
                                           float* y_batch, uint32_t batch, uint32_t latent_dim,
                                           uint32_t inter_dim, float tanh_clamp_scale) {
    submit_grouped_compact_impl(unique_records, unique_off, unique_cnt, num_unique,
                                pair_tok, pair_w, x_batch, y_batch, batch, latent_dim,
                                inter_dim, tanh_clamp_scale, true);
}

}  // namespace extensa::ops
