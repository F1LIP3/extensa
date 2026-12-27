#include "extensa/ops/cpu_mxfp4.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define EXTENSA_CPU_MXFP4_X86 1
#define EXTENSA_CPU_MXFP4_GNU 1
#elif defined(_M_X64) && defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#define EXTENSA_CPU_MXFP4_X86 1
#define EXTENSA_CPU_MXFP4_MSVC 1
#else
#define EXTENSA_CPU_MXFP4_X86 0
#endif

// GCC/Clang use per-function target attributes so portable builds without
// -mavx512f still compile; MSVC lacks target attributes, so SIMD functions are
// compiled with the default arch and gated behind __cpuidex runtime dispatch.
#if defined(EXTENSA_CPU_MXFP4_GNU)
#define EXTENSA_TARGET_AVX2 __attribute__((target("avx2,fma")))
#define EXTENSA_TARGET_AVX_VNNI __attribute__((target("avx2,fma,avxvnni")))
#define EXTENSA_TARGET_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni")))
#else
#define EXTENSA_TARGET_AVX2
#define EXTENSA_TARGET_AVX_VNNI
#define EXTENSA_TARGET_AVX512
#endif

namespace extensa::ops {
namespace {

constexpr std::array<int8_t, 16> kE2m1Doubled{
     0,  1,  2,  3,  4,  6,  8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

constexpr int32_t kVnniWeightOffset = 12;
constexpr uint32_t kMaxPoolThreads = 16;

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

float bf16_to_f32(uint16_t value) {
    return std::bit_cast<float>(static_cast<uint32_t>(value) << 16);
}

float e2m1_value(uint8_t nibble) {
    return static_cast<float>(kE2m1Doubled[nibble & 0x0Fu]) * 0.5f;
}

int32_t dot_q8_scalar(const uint8_t* packed_weight, const int8_t* activation) {
    int32_t dot = 0;
    for (uint32_t i = 0; i < 32u; ++i) {
        const uint8_t byte = packed_weight[i >> 1];
        const uint8_t nibble = (i & 1u) == 0u ? (byte & 0x0Fu) : (byte >> 4);
        dot += (static_cast<int32_t>(kE2m1Doubled[nibble]) + kVnniWeightOffset) *
               static_cast<int32_t>(activation[i]);
    }
    return dot;
}

#if EXTENSA_CPU_MXFP4_X86
EXTENSA_TARGET_AVX2
int32_t dot_q8_avx2(const uint8_t* packed_weight, const int8_t* activation) {
    alignas(16) static constexpr int8_t lut_values[16]{
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    };
    alignas(32) uint8_t weight_q[32];
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(lut_values));
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_weight));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(packed, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m128i decoded_lo = _mm_shuffle_epi8(lut, lo);
    const __m128i decoded_hi = _mm_shuffle_epi8(lut, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(weight_q), _mm_unpacklo_epi8(decoded_lo, decoded_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(weight_q + 16), _mm_unpackhi_epi8(decoded_lo, decoded_hi));
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weight_q));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activation));
    const __m256i pairs = _mm256_maddubs_epi16(w, x);
    const __m256i sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sums);
    int32_t dot = 0;
    for (int32_t lane : lanes) dot += lane;
    return dot;
}
#else
int32_t dot_q8_avx2(const uint8_t* packed_weight, const int8_t* activation) {
    return dot_q8_scalar(packed_weight, activation);
}
#endif

#if EXTENSA_CPU_MXFP4_X86
EXTENSA_TARGET_AVX_VNNI
int32_t dot_q8_avx_vnni(const uint8_t* packed_weight, const int8_t* activation) {
    alignas(16) static constexpr int8_t lut_values[16]{
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    };
    alignas(32) uint8_t weight_q[32];
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(lut_values));
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_weight));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(packed, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m128i decoded_lo = _mm_shuffle_epi8(lut, lo);
    const __m128i decoded_hi = _mm_shuffle_epi8(lut, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(weight_q), _mm_unpacklo_epi8(decoded_lo, decoded_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(weight_q + 16), _mm_unpackhi_epi8(decoded_lo, decoded_hi));
    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i*>(weight_q));
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(activation));
    const __m256i sums = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, x);
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sums);
    int32_t dot = 0;
    for (int32_t lane : lanes) dot += lane;
    return dot;
}

// AVX-512 VNNI kernel processing 32 elements (16 bytes packed weight).
// Uses 512-bit dpbusd with the upper half zero-padded; decode uses 128-bit
// shuffles since only 16 packed bytes are loaded. The 512-bit dpbusd and
// reduce-add are genuine AVX-512 instructions, gated behind the target
// attribute so portable builds still compile on AVX2-only machines.
EXTENSA_TARGET_AVX512
int32_t dot_q8_avx512_vnni(const uint8_t* packed_weight, const int8_t* activation) {
    alignas(16) static constexpr int8_t lut_values[16]{
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    };
    alignas(64) uint8_t weight_q[64]{};
    alignas(64) int8_t activation_padded[64]{};
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(lut_values));
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed_weight));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(packed, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    const __m128i decoded_lo = _mm_shuffle_epi8(lut, lo);
    const __m128i decoded_hi = _mm_shuffle_epi8(lut, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(weight_q), _mm_unpacklo_epi8(decoded_lo, decoded_hi));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(weight_q + 16), _mm_unpackhi_epi8(decoded_lo, decoded_hi));
    std::memcpy(activation_padded, activation, 32u);
    const __m512i w = _mm512_load_si512(reinterpret_cast<const void*>(weight_q));
    const __m512i x = _mm512_load_si512(reinterpret_cast<const void*>(activation_padded));
    const __m512i sums = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, x);
    return _mm512_reduce_add_epi32(sums);
}
#endif

int32_t dot_q8(CpuMxfp4Isa isa, const uint8_t* packed_weight, const int8_t* activation) {
    switch (isa) {
        case CpuMxfp4Isa::Avx2Fma: return dot_q8_avx2(packed_weight, activation);
#if EXTENSA_CPU_MXFP4_X86
        case CpuMxfp4Isa::AvxVnni: return dot_q8_avx_vnni(packed_weight, activation);
        case CpuMxfp4Isa::Avx512Vnni: return dot_q8_avx512_vnni(packed_weight, activation);
#endif
        default: return dot_q8_scalar(packed_weight, activation);
    }
}

void quantize_q8(const float* input, uint32_t size, int8_t* output, float* scales) {
    for (uint32_t base = 0, group = 0; base < size; base += 32u, ++group) {
        float maximum = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            maximum = std::max(maximum, std::fabs(input[base + i]));
        }
        const float scale = maximum / 127.0f;
        scales[group] = scale;
        if (scale == 0.0f) {
            std::memset(output + base, 0, 32u * sizeof(int8_t));
            continue;
        }
        const float inverse = 1.0f / scale;
        for (uint32_t i = 0; i < 32u; ++i) {
            const long q = std::lround(input[base + i] * inverse);
            output[base + i] = static_cast<int8_t>(std::clamp(q, -127l, 127l));
        }
    }
}

void compute_one_expert(CpuMxfp4Isa isa,
                        const uint8_t* slot,
                        const float* x,
                        const int8_t* xq,
                        const float* xscale,
                        float* output,
                        uint32_t latent_dim,
                        uint32_t inter_dim,
                        float clamp_scale,
                        int8_t* hidden_q8,
                        float* hidden_scale,
                        float* hidden_f32) {
    const size_t w1_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 2u);
    const size_t w1_scales_bytes = static_cast<size_t>(inter_dim) * (latent_dim / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent_dim) * (inter_dim / 2u);
    const uint8_t* w1 = slot;
    const uint8_t* w1_scale = w1 + w1_bytes;
    const uint8_t* w2 = w1_scale + w1_scales_bytes;
    const uint8_t* w2_scale = w2 + w2_bytes;
    const uint32_t x_groups = latent_dim / 32u;
    const uint32_t h_groups = inter_dim / 32u;

    if (isa == CpuMxfp4Isa::Scalar) {
        for (uint32_t row = 0; row < inter_dim; ++row) {
            float sum = 0.0f;
            float compensation = 0.0f;
            const uint8_t* row_weight = w1 + static_cast<size_t>(row) * (latent_dim / 2u);
            const uint8_t* row_scale = w1_scale + static_cast<size_t>(row) * x_groups;
            for (uint32_t k = 0; k < latent_dim; ++k) {
                const uint8_t packed = row_weight[k >> 1];
                const uint8_t nibble = (k & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
                const float scale = cpu_mxfp4_ue8m0_to_f32(row_scale[k / 32u]);
                const float term = (e2m1_value(nibble) * scale) * x[k];
                const float corrected = term - compensation;
                const float next = sum + corrected;
                compensation = (next - sum) - corrected;
                sum = next;
            }
            hidden_f32[row] = cpu_mxfp4_clamped_relu2(sum, clamp_scale);
        }
        for (uint32_t row = 0; row < latent_dim; ++row) {
            float sum = 0.0f;
            float compensation = 0.0f;
            const uint8_t* row_weight = w2 + static_cast<size_t>(row) * (inter_dim / 2u);
            const uint8_t* row_scale = w2_scale + static_cast<size_t>(row) * h_groups;
            for (uint32_t k = 0; k < inter_dim; ++k) {
                const uint8_t packed = row_weight[k >> 1];
                const uint8_t nibble = (k & 1u) == 0u ? (packed & 0x0Fu) : (packed >> 4);
                const float scale = cpu_mxfp4_ue8m0_to_f32(row_scale[k / 32u]);
                const float term = (e2m1_value(nibble) * scale) * hidden_f32[k];
                const float corrected = term - compensation;
                const float next = sum + corrected;
                compensation = (next - sum) - corrected;
                sum = next;
            }
            output[row] += sum;
        }
        return;
    }

    // Precompute per-group input activation sums once; they depend only on xq,
    // not on the w1 row, so computing them inside the row loop is wasteful.
    std::vector<int32_t> x_group_sum(x_groups, 0);
    for (uint32_t group = 0; group < x_groups; ++group) {
        const int8_t* xg = xq + static_cast<size_t>(group) * 32u;
        int32_t sum_x = 0;
        for (uint32_t i = 0; i < 32u; ++i) sum_x += xg[i];
        x_group_sum[group] = sum_x;
    }
    for (uint32_t base = 0, hidden_group = 0; base < inter_dim; base += 32u, ++hidden_group) {
        for (uint32_t tile_row = 0; tile_row < 32u; ++tile_row) {
            const uint32_t row = base + tile_row;
            float sum = 0.0f;
            const uint8_t* row_weight = w1 + static_cast<size_t>(row) * (latent_dim / 2u);
            const uint8_t* row_scale = w1_scale + static_cast<size_t>(row) * x_groups;
            for (uint32_t group = 0; group < x_groups; ++group) {
                const int32_t dot = dot_q8(isa, row_weight + static_cast<size_t>(group) * 16u,
                                           xq + static_cast<size_t>(group) * 32u);
                const int32_t corrected = dot - kVnniWeightOffset * x_group_sum[group];
                const float scale = cpu_mxfp4_ue8m0_to_f32(row_scale[group]);
                sum += (static_cast<float>(corrected) * (0.5f * scale)) * xscale[group];
            }
            hidden_f32[tile_row] = cpu_mxfp4_clamped_relu2(sum, clamp_scale);
        }
        float maximum = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i) {
            maximum = std::max(maximum, std::fabs(hidden_f32[i]));
        }
        const float scale = maximum / 127.0f;
        hidden_scale[hidden_group] = scale;
        for (uint32_t i = 0; i < 32u; ++i) {
            if (scale == 0.0f) {
                hidden_q8[base + i] = 0;
            } else {
                const long q = std::lround(hidden_f32[i] / scale);
                hidden_q8[base + i] = static_cast<int8_t>(std::clamp(q, -127l, 127l));
            }
        }
    }
    // Precompute per-group sparsity mask and activation sums once per expert,
    // instead of re-scanning all 32 lanes for every output row in w2.
    // A group is skippable when its quantized activations are all zero or its
    // scale is zero (max |hidden_f32| == 0 after Clamped ReLU^2) -- bit-exact
    // because the dot contribution is exactly 0.0f in both cases.
    std::vector<uint64_t> group_nonzero_bits((h_groups + 63u) / 64u, 0u);
    std::vector<int32_t> group_sum(h_groups, 0);
    for (uint32_t group = 0; group < h_groups; ++group) {
        const int8_t* hq = hidden_q8 + static_cast<size_t>(group) * 32u;
        int32_t sum_h = 0;
        bool nonzero = false;
        for (uint32_t i = 0; i < 32u; ++i) {
            sum_h += hq[i];
            nonzero |= (hq[i] != 0);
        }
        group_sum[group] = sum_h;
        if (nonzero && hidden_scale[group] != 0.0f) {
            group_nonzero_bits[group >> 6] |= (1ull << (group & 63u));
        }
    }
    for (uint32_t row = 0; row < latent_dim; ++row) {
        float sum = 0.0f;
        const uint8_t* row_weight = w2 + static_cast<size_t>(row) * (inter_dim / 2u);
        const uint8_t* row_scale = w2_scale + static_cast<size_t>(row) * h_groups;
        for (uint32_t group = 0; group < h_groups; ++group) {
            if ((group_nonzero_bits[group >> 6] & (1ull << (group & 63u))) == 0u) continue;
            const int8_t* hq = hidden_q8 + static_cast<size_t>(group) * 32u;
            const int32_t dot = dot_q8(isa, row_weight + static_cast<size_t>(group) * 16u, hq);
            const int32_t corrected = dot - kVnniWeightOffset * group_sum[group];
            const float scale = cpu_mxfp4_ue8m0_to_f32(row_scale[group]);
            sum += (static_cast<float>(corrected) * (0.5f * scale)) * hidden_scale[group];
        }
        output[row] += sum;
    }
}

}  // namespace

const char* cpu_mxfp4_isa_name(CpuMxfp4Isa isa) {
    switch (isa) {
        case CpuMxfp4Isa::Auto: return "auto";
        case CpuMxfp4Isa::Scalar: return "scalar";
        case CpuMxfp4Isa::Avx2Fma: return "avx2-fma";
        case CpuMxfp4Isa::AvxVnni: return "avx-vnni";
        case CpuMxfp4Isa::Avx512Vnni: return "avx512-vnni";
    }
    return "unknown";
}

bool cpu_mxfp4_isa_supported(CpuMxfp4Isa isa) {
    if (isa == CpuMxfp4Isa::Scalar || isa == CpuMxfp4Isa::Auto) return true;
#if EXTENSA_CPU_MXFP4_X86 && defined(EXTENSA_CPU_MXFP4_GNU)
    __builtin_cpu_init();
    switch (isa) {
        case CpuMxfp4Isa::Avx2Fma:
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        case CpuMxfp4Isa::AvxVnni:
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
                   __builtin_cpu_supports("avxvnni");
        case CpuMxfp4Isa::Avx512Vnni:
            return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                   __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vnni");
        default: return false;
    }
#elif EXTENSA_CPU_MXFP4_X86 && defined(EXTENSA_CPU_MXFP4_MSVC)
    int cpu_info[4]{};
    __cpuidex(cpu_info, 0, 0);
    const int max_leaf = cpu_info[0];
    if (max_leaf < 1) return false;
    __cpuidex(cpu_info, 1, 0);
    const uint32_t ecx1 = static_cast<uint32_t>(cpu_info[2]);
    const bool has_osxsave = (ecx1 & (1u << 27)) != 0u;
    const bool has_avx = (ecx1 & (1u << 28)) != 0u;
    if (!has_osxsave || !has_avx) return false;
    const uint64_t xcr0 = _xgetbv(0);
    const bool os_avx = (xcr0 & 0x6u) == 0x6u;
    const bool os_avx512 = (xcr0 & 0xE6u) == 0xE6u;
    if (!os_avx) return false;
    __cpuidex(cpu_info, 7, 0);
    const uint32_t ebx7 = static_cast<uint32_t>(cpu_info[1]);
    const uint32_t ecx7 = static_cast<uint32_t>(cpu_info[2]);
    const bool has_avx2 = (ebx7 & (1u << 5)) != 0u;
    const bool has_fma = (ecx1 & (1u << 12)) != 0u;
    const bool has_avx512f = (ebx7 & (1u << 16)) != 0u;
    const bool has_avx512bw = (ebx7 & (1u << 30)) != 0u;
    const bool has_avx512vl = (ebx7 & (1u << 31)) != 0u;
    const bool has_avx512vnni = (ecx7 & (1u << 11)) != 0u;
    // AVX-VNNI (AVX-VNNI, not AVX512-VNNI) is CPUID leaf 7 subleaf 1 EAX bit 4.
    bool has_avx_vnni = false;
    if (max_leaf >= 7) {
        __cpuidex(cpu_info, 7, 1);
        has_avx_vnni = (static_cast<uint32_t>(cpu_info[0]) & (1u << 4)) != 0u;
    }
    switch (isa) {
        case CpuMxfp4Isa::Avx2Fma:
            return has_avx2 && has_fma;
        case CpuMxfp4Isa::AvxVnni:
            return has_avx2 && has_fma && has_avx_vnni;
        case CpuMxfp4Isa::Avx512Vnni:
            return os_avx512 && has_avx512f && has_avx512bw && has_avx512vl && has_avx512vnni;
        default: return false;
    }
#else
    return false;
#endif
}

CpuMxfp4Isa cpu_mxfp4_best_isa() {
    if (cpu_mxfp4_isa_supported(CpuMxfp4Isa::Avx512Vnni)) return CpuMxfp4Isa::Avx512Vnni;
    if (cpu_mxfp4_isa_supported(CpuMxfp4Isa::AvxVnni)) return CpuMxfp4Isa::AvxVnni;
    if (cpu_mxfp4_isa_supported(CpuMxfp4Isa::Avx2Fma)) return CpuMxfp4Isa::Avx2Fma;
    return CpuMxfp4Isa::Scalar;
}

size_t cpu_mxfp4_expert_slot_bytes(uint32_t latent_dim, uint32_t inter_dim) {
    return checked_slot_bytes(latent_dim, inter_dim);
}

float cpu_mxfp4_ue8m0_to_f32(uint8_t exponent) {
    if (exponent == 0xFFu) return 0.0f;
    if (exponent == 0u) return std::ldexp(1.0f, -127);
    return std::bit_cast<float>(static_cast<uint32_t>(exponent) << 23);
}

float cpu_mxfp4_clamped_relu2(float value, float tanh_clamp_scale) {
    const float clamped = tanh_clamp_scale > 0.0f
                              ? tanh_clamp_scale * std::tanh(value / tanh_clamp_scale)
                              : value;
    const float positive = std::max(0.0f, clamped);
    return positive * positive;
}

CpuMxfp4Pool::~CpuMxfp4Pool() {
    shutdown();
}

void CpuMxfp4Pool::init(uint32_t num_threads, CpuMxfp4Isa isa) {
    shutdown();
    if (isa == CpuMxfp4Isa::Auto) isa = requested_isa_ == CpuMxfp4Isa::Auto ? cpu_mxfp4_best_isa() : requested_isa_;
    if (!cpu_mxfp4_isa_supported(isa)) {
        throw std::invalid_argument(std::string("unsupported CPU MXFP4 ISA: ") + cpu_mxfp4_isa_name(isa));
    }
    isa_ = isa;
    requested_isa_ = isa;
    if (num_threads == 0u) {
        num_threads = std::thread::hardware_concurrency();
        if (num_threads == 0u) num_threads = 1u;
        num_threads = std::min(num_threads, kMaxPoolThreads);
    }
    num_threads = std::clamp(num_threads, 1u, kMaxPoolThreads);
    scratch_.resize(num_threads);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = false;
        pending_ = false;
        done_ = 0u;
        generation_ = 0u;
    }
    workers_.reserve(num_threads);
    for (uint32_t tid = 0; tid < num_threads; ++tid) {
        workers_.emplace_back(&CpuMxfp4Pool::worker_loop, this, tid);
    }
}

void CpuMxfp4Pool::shutdown() {
    if (workers_.empty()) return;
    if (pending_) wait();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        ++generation_;
    }
    cv_.notify_all();
    for (std::thread& worker : workers_) {
        if (worker.joinable()) worker.join();
    }
    workers_.clear();
    scratch_.clear();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = false;
    }
}

void CpuMxfp4Pool::ensure_initialized() {
    if (workers_.empty()) init(1u, requested_isa_);
}

void CpuMxfp4Pool::submit(const uint8_t* const* expert_ptrs,
                          size_t slot_bytes,
                          const float* weights,
                          uint32_t count,
                          const float* x_batch,
                          float* y_batch,
                          uint32_t batch,
                          uint32_t latent_dim,
                          uint32_t inter_dim,
                          float tanh_clamp_scale) {
    submit_impl(expert_ptrs, slot_bytes, weights, count, x_batch, nullptr, y_batch,
                batch, latent_dim, inter_dim, tanh_clamp_scale);
}

void CpuMxfp4Pool::submit_bf16(const uint8_t* const* expert_ptrs,
                               size_t slot_bytes,
                               const float* weights,
                               uint32_t count,
                               const uint16_t* x_batch_bf16,
                               float* y_batch,
                               uint32_t batch,
                               uint32_t latent_dim,
                               uint32_t inter_dim,
                               float tanh_clamp_scale) {
    if (x_batch_bf16 == nullptr) throw std::invalid_argument("MXFP4 BF16 input is null");
    submit_impl(expert_ptrs, slot_bytes, weights, count, nullptr, x_batch_bf16, y_batch,
                batch, latent_dim, inter_dim, tanh_clamp_scale);
}

void CpuMxfp4Pool::submit_impl(const uint8_t* const* expert_ptrs,
                               size_t slot_bytes,
                               const float* weights,
                               uint32_t count,
                               const float* x_batch,
                               const uint16_t* x_batch_bf16,
                               float* y_batch,
                               uint32_t batch,
                               uint32_t latent_dim,
                               uint32_t inter_dim,
                               float tanh_clamp_scale) {
    ensure_initialized();
    const size_t expected_slot_bytes = checked_slot_bytes(latent_dim, inter_dim);
    if (count > kCpuMxfp4MaxExperts) throw std::invalid_argument("MXFP4 expert count exceeds kMaxExperts");
    if (batch == 0u || y_batch == nullptr || (x_batch == nullptr && x_batch_bf16 == nullptr)) {
        throw std::invalid_argument("MXFP4 batch, input, and output must be valid");
    }
    if (count != 0u && (expert_ptrs == nullptr || weights == nullptr)) {
        throw std::invalid_argument("MXFP4 expert pointers and weights are required");
    }
    if (count != 0u && slot_bytes < expected_slot_bytes) {
        throw std::invalid_argument("MXFP4 expert slot is smaller than the packed matrices and scales");
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (expert_ptrs[i] == nullptr) throw std::invalid_argument("MXFP4 expert slot pointer is null");
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_) throw std::logic_error("wait for the current MXFP4 job before submitting another");
        batch_ = batch;
        latent_dim_ = latent_dim;
        inter_dim_ = inter_dim;
        slot_bytes_ = slot_bytes;
        count_ = count;
        tanh_clamp_scale_ = tanh_clamp_scale;
        output_ = y_batch;
        if (x_batch_bf16 != nullptr) {
            owned_input_.resize(static_cast<size_t>(batch) * latent_dim);
            for (size_t i = 0; i < owned_input_.size(); ++i) {
                owned_input_[i] = bf16_to_f32(x_batch_bf16[i]);
            }
            input_ = owned_input_.data();
        } else {
            owned_input_.clear();
            input_ = x_batch;
        }
        if (count != 0u) {
            job_experts_.assign(expert_ptrs, expert_ptrs + count);
            job_weights_.assign(weights, weights + count);
        } else {
            job_experts_.clear();
            job_weights_.clear();
        }
        partial_output_.assign(workers_.size() * static_cast<size_t>(batch) * latent_dim, 0.0f);
        for (WorkerScratch& scratch : scratch_) {
            scratch.hidden_q8.resize(inter_dim);
            scratch.hidden_scale.resize(inter_dim / 32u);
            scratch.hidden_f32.resize(isa_ == CpuMxfp4Isa::Scalar ? inter_dim : 32u);
            scratch.expert_output.resize(latent_dim);
        }
        input_q8_.resize(static_cast<size_t>(batch) * latent_dim);
        input_scale_.resize(static_cast<size_t>(batch) * (latent_dim / 32u));
        if (isa_ != CpuMxfp4Isa::Scalar) {
            for (uint32_t b = 0; b < batch; ++b) {
                quantize_q8(input_ + static_cast<size_t>(b) * latent_dim, latent_dim,
                            input_q8_.data() + static_cast<size_t>(b) * latent_dim,
                            input_scale_.data() + static_cast<size_t>(b) * (latent_dim / 32u));
            }
        }
        if (count == 0u) {
            std::fill(y_batch, y_batch + static_cast<size_t>(batch) * latent_dim, 0.0f);
            return;
        }
        pending_ = true;
        done_ = 0u;
        ++generation_;
    }
    cv_.notify_all();
}

void CpuMxfp4Pool::worker_loop(uint32_t tid) {
    uint64_t seen = 0u;
    while (true) {
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_.wait(lock, [&]() { return stopping_ || generation_ != seen; });
            if (stopping_) return;
            seen = generation_;
        }
        execute_worker(tid);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            ++done_;
        }
        cv_.notify_all();
    }
}

void CpuMxfp4Pool::execute_worker(uint32_t tid) {
    const uint32_t threads = static_cast<uint32_t>(workers_.size());
    const size_t output_size = static_cast<size_t>(batch_) * latent_dim_;
    float* partial = partial_output_.data() + static_cast<size_t>(tid) * output_size;
    WorkerScratch& scratch = scratch_[tid];
    for (uint32_t expert = tid; expert < count_; expert += threads) {
        for (uint32_t b = 0; b < batch_; ++b) {
            const float* x = input_ + static_cast<size_t>(b) * latent_dim_;
            const int8_t* xq = isa_ == CpuMxfp4Isa::Scalar
                                   ? nullptr
                                   : input_q8_.data() + static_cast<size_t>(b) * latent_dim_;
            const float* xscale = isa_ == CpuMxfp4Isa::Scalar
                                      ? nullptr
                                      : input_scale_.data() + static_cast<size_t>(b) * (latent_dim_ / 32u);
            std::fill(scratch.expert_output.begin(), scratch.expert_output.end(), 0.0f);
            compute_one_expert(isa_, job_experts_[expert], x, xq, xscale,
                               scratch.expert_output.data(),
                               latent_dim_, inter_dim_, tanh_clamp_scale_,
                               scratch.hidden_q8.data(), scratch.hidden_scale.data(),
                               scratch.hidden_f32.data());
            float* out = partial + static_cast<size_t>(b) * latent_dim_;
            for (uint32_t i = 0; i < latent_dim_; ++i) {
                out[i] += scratch.expert_output[i] * job_weights_[expert];
            }
        }
    }
}

void CpuMxfp4Pool::wait() {
    std::unique_lock<std::mutex> lock(mutex_);
    if (!pending_) return;
    cv_.wait(lock, [&]() { return done_ == workers_.size(); });
    const size_t output_size = static_cast<size_t>(batch_) * latent_dim_;
    std::fill(output_, output_ + output_size, 0.0f);
    for (size_t tid = 0; tid < workers_.size(); ++tid) {
        const float* partial = partial_output_.data() + tid * output_size;
        for (size_t i = 0; i < output_size; ++i) output_[i] += partial[i];
    }
    pending_ = false;
    lock.unlock();
    cv_.notify_all();
}

void CpuMxfp4Pool::compute_experts(const uint8_t* const* expert_ptrs,
                                   size_t slot_bytes,
                                   const float* weights,
                                   uint32_t count,
                                   const float* x_batch,
                                   float* y_batch,
                                   uint32_t batch,
                                   uint32_t latent_dim,
                                   uint32_t inter_dim,
                                   float tanh_clamp_scale) {
    submit(expert_ptrs, slot_bytes, weights, count, x_batch, y_batch, batch,
           latent_dim, inter_dim, tanh_clamp_scale);
    wait();
}

void CpuMxfp4Pool::compute_experts_bf16(const uint8_t* const* expert_ptrs,
                                        size_t slot_bytes,
                                        const float* weights,
                                        uint32_t count,
                                        const uint16_t* x_batch_bf16,
                                        float* y_batch,
                                        uint32_t batch,
                                        uint32_t latent_dim,
                                        uint32_t inter_dim,
                                        float tanh_clamp_scale) {
    submit_bf16(expert_ptrs, slot_bytes, weights, count, x_batch_bf16, y_batch, batch,
                latent_dim, inter_dim, tanh_clamp_scale);
    wait();
}

}  // namespace extensa::ops
