#pragma once

// Shared internal interface between cpu_mxfp4.cpp (pool, compact codec, scalar reference)
// and the per-ISA SIMD translation units (cpu_mxfp4_{avx2,avxvnni,avx512}.cpp).

#include "extensa/ops/cpu_mxfp4.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace extensa::ops::mxfp4_detail {

inline constexpr int32_t kVnniWeightOffset = 12;
inline constexpr uint32_t kTaskHiddenUnits = 64u;
inline constexpr uint32_t kCompactTailPad = 64u;
inline constexpr uint32_t kMaxStackBatch = 8u;
inline constexpr uint32_t kMaxLatentBlocks = 128u;  // up to latent_dim = 4096

// Exact 2x E2M1 integer lookup table (signed): value = table[nibble] * 0.5.
inline constexpr std::array<int8_t, 16> kE2m1Doubled{
     0,  1,  2,  3,  4,  6,  8, 12,
     0, -1, -2, -3, -4, -6, -8, -12,
};

// Unsigned offset-12 E2M1 table for VNNI vpdpbusd (u8 * i8 -> i32): entry = 12 + 2 * val.
alignas(64) inline constexpr std::array<uint8_t, 64> kE2m1VnniU8{
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10,  9,  8,  6,  4,  0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10,  9,  8,  6,  4,  0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10,  9,  8,  6,  4,  0,
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10,  9,  8,  6,  4,  0,
};

// Exact float E2M1 lookup tables (16 signed entries for AVX-512 vpermps; 8 magnitudes for AVX2).
alignas(64) inline constexpr std::array<float, 16> kE2m1F32{
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};
alignas(32) inline constexpr std::array<float, 8> kE2m1Mag8F32{
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
};

// Precomputed 256-entry UE8M0 -> FP32 table (1 KiB, L1-resident):
//   0x00 -> 2^-127 (subnormal 0x00400000), 1..254 -> 2^(s-127), 0xFF -> 0.0f (NaN guard).
struct Ue8m0Lut {
    alignas(64) float v[256];
    constexpr Ue8m0Lut() : v() {
        v[0] = std::bit_cast<float>(0x00400000u);  // 2^-127 exact subnormal
        for (uint32_t s = 1u; s < 255u; ++s) {
            v[s] = std::bit_cast<float>(s << 23);
        }
        v[255] = 0.0f;
    }
};
inline constexpr Ue8m0Lut kUe8m0Lut{};

inline uint16_t rd16(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline uint32_t rd32(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline uint64_t rd64(const uint8_t* p) noexcept {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Fast scalar Padé [5/6] + 2x angle-doubling clamped ReLU^2 matching FP64 to ~1.5e-7 max tanh error.
inline float fast_clamped_relu2_scalar(float z, float clamp_scale) noexcept {
    if (!(z > 0.0f)) return 0.0f;
    if (!(clamp_scale > 0.0f)) return z * z;
    const float u = z / clamp_scale;
    const float xc = (u < 9.0f) ? u : 9.0f;
    const float y = xc * 0.25f;
    const float y2 = y * y;
    const float num = (21.0f * y2 + 1260.0f) * y2 + 10395.0f;
    const float den = ((y2 + 210.0f) * y2 + 4725.0f) * y2 + 10395.0f;
    float t = (y * num) / den;
    t = (t + t) / (1.0f + t * t);
    t = (t + t) / (1.0f + t * t);
    const float act = clamp_scale * t;
    return act * act;
}

// Quantized view of one input token vector x[latent_dim] shared across all workers & experts.
struct XQuantView {
    const float* x_f32{nullptr};       // [latent_dim]
    const int8_t* x_q8{nullptr};       // [latent_dim] Q8_0 per 32-element block
    const float* x_half_scale{nullptr}; // [nb1] = 0.5f * (max_abs / 127.0f)
    const int32_t* x_corr{nullptr};    // [nb1] = -12 * sum(x_q8[32*b..+31])
};

// Reusable per-worker cache-line-aligned scratch (zero heap allocations on hot path).
// `acc` is flat [n_act * latent_dim] (strided by latent_dim, e.g. 768 floats = 3 KiB, avoiding
// 4 KiB L1 cache set aliasing across batched tokens).
struct alignas(64) TaskScratch {
    alignas(64) float hg[kMaxStackBatch][kTaskHiddenUnits];
    alignas(64) float acc[kMaxStackBatch * 4096];
    alignas(64) float s1[2][16 * kMaxLatentBlocks];  // Decoded W1 float scales for a pair of 16-row groups
    alignas(64) float s2[2][4096];                   // Decoded W2 float scales for the 2 blocks of 32 units
    uint32_t sink{0u};
};

// Decode one UE8M0 palette-compressed scale unit of `num_vecs * 16` bytes directly into `dst_f32`.
// Returns exact byte length consumed from `src`.
inline size_t unpack_scale_unit_f32(const uint8_t* src, uint32_t num_vecs, float* dst_f32) noexcept {
    const uint32_t w = src[0];
    const uint32_t total = num_vecs * 16u;
    if (w == 0u) {
        const float sv = kUe8m0Lut.v[src[1]];
        for (uint32_t i = 0u; i < total; ++i) dst_f32[i] = sv;
        return 2u;
    }
    if (w == 8u) {
        const uint8_t* raw = src + 1u;
        for (uint32_t i = 0u; i < total; ++i) dst_f32[i] = kUe8m0Lut.v[raw[i]];
        return 1u + static_cast<size_t>(total);
    }
    const uint32_t np = 1u << w;
    float pal[16];
    for (uint32_t i = 0u; i < np; ++i) pal[i] = kUe8m0Lut.v[src[1u + i]];
    const uint8_t* idx = src + 1u + np;
    const uint32_t mask = np - 1u;
    const uint32_t bytes_per_vec = 2u * w;
    for (uint32_t v = 0u; v < num_vecs; ++v) {
        uint64_t bits = 0ull;
        std::memcpy(&bits, idx + static_cast<size_t>(v) * bytes_per_vec, bytes_per_vec);
        float* o = dst_f32 + static_cast<size_t>(v) * 16u;
        for (uint32_t l = 0u; l < 16u; ++l) {
            o[l] = pal[(bits >> (w * l)) & mask];
        }
    }
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(bytes_per_vec) * num_vecs;
}

// Decode one UE8M0 palette-compressed scale unit back into raw uint8_t bytes (exact inverse).
inline size_t unpack_scale_unit_u8(const uint8_t* src, uint32_t num_vecs, uint8_t* dst_u8) noexcept {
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
    const uint32_t mask = np - 1u;
    const uint32_t bytes_per_vec = 2u * w;
    for (uint32_t v = 0u; v < num_vecs; ++v) {
        uint64_t bits = 0ull;
        std::memcpy(&bits, idx + static_cast<size_t>(v) * bytes_per_vec, bytes_per_vec);
        uint8_t* o = dst_u8 + static_cast<size_t>(v) * 16u;
        for (uint32_t l = 0u; l < 16u; ++l) {
            o[l] = pal[(bits >> (w * l)) & mask];
        }
    }
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(bytes_per_vec) * num_vecs;
}

// Return byte length of one packed scale unit without decoding it.
inline size_t scale_unit_bytes(const uint8_t* src, uint32_t num_vecs) noexcept {
    const uint32_t w = src[0];
    if (w == 0u) return 2u;
    if (w == 8u) return 1u + static_cast<size_t>(num_vecs) * 16u;
    if (w <= 4u) return 1u + (static_cast<size_t>(1u) << w) + static_cast<size_t>(2u * w) * num_vecs;
    return 0u;  // invalid width
}

// Per-ISA kernel dispatch table (selected once at CpuMxfp4Pool::init(), zero virtual calls!).
struct KernelOps {
    // Evaluate task `u` (64 hidden units) of compact record `rec` for a single input token,
    // accumulating `weight * task_out` into `out_f32[latent_dim]`.
    void (*run_task_one)(TaskScratch& scratch,
                         const XQuantView& xq,
                         const uint8_t* rec,
                         uint32_t task_u,
                         float weight,
                         float* out_f32,
                         float clamp_scale,
                         bool exact_w1,
                         const uint8_t* pf_next_w1,
                         const uint8_t* pf_next_end);

    // Evaluate task `u` of compact record `rec` for `n_act` tokens (`1 <= n_act <= kMaxStackBatch`)
    // simultaneously: reads W1 once, decodes W1/W2 scale palettes once, and runs FUSED multi-token
    // W2 active-column union (`hm_all`) accumulating `weights[i] * task_out[i]` into `outs_f32[i]`.
    void (*run_task_batch)(TaskScratch& scratch,
                           const XQuantView* xqs,
                           const float* weights,
                           uint32_t n_act,
                           const uint8_t* rec,
                           uint32_t task_u,
                           float* const* outs_f32,
                           float clamp_scale,
                           bool exact_w1,
                           const uint8_t* pf_next_w1,
                           const uint8_t* pf_next_end);

    // Fast legacy canonical row-major task (splits W1/W2 rows across tasks without re-encoding).
    void (*run_raw_one)(const uint8_t* raw_slot,
                        const XQuantView& xq,
                        uint32_t latent_dim,
                        uint32_t inter_dim,
                        uint32_t task_u,
                        uint32_t num_tasks,
                        float weight,
                        float* out_f32,
                        float clamp_scale,
                        bool exact_w1);

    // Vectorized multi-source reduction: dst[i] = sum_{s=0..n_srcs-1} srcs[s][i] (left-to-right).
    void (*reduce_add)(float* dst,
                       const float* const* srcs,
                       uint32_t n_srcs,
                       size_t n_floats);

    // Vectorized in-place accumulation: dst[i] += src[i].
    void (*accum_add)(float* dst, const float* src, size_t n_floats);
};

const KernelOps& kernel_ops_scalar();
const KernelOps& kernel_ops_avx2();
const KernelOps& kernel_ops_avxvnni();
const KernelOps& kernel_ops_avx512();

}  // namespace extensa::ops::mxfp4_detail
