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
};

namespace {

constexpr uint32_t kMaxPoolThreads = 16u;
constexpr uint32_t kMaxTasksPerExpert = 1024u;

inline void cpu_pause() noexcept {
#if EXTENSA_CPU_MXFP4_X86
    _mm_pause();
#else
    std::this_thread::yield();
#endif
}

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

// Pack `num_vecs` vectors of 16 UE8M0 scale bytes (`vals[0..16*num_vecs-1]`) using optimal palette width
// w in {0, 1, 2, 3, 4, 8}. Returns bytes written and sets `*out_w`.
size_t pack_scale_unit(uint8_t* dst, const uint8_t* vals, uint32_t num_vecs, uint32_t* out_w) noexcept {
    const uint32_t total = num_vecs * 16u;
    uint8_t seen[256]{};
    uint8_t pal[17];
    uint32_t n_distinct = 0u;
    for (uint32_t i = 0u; i < total; ++i) {
        const uint8_t v = vals[i];
        if (!seen[v]) {
            seen[v] = 1u;
            if (n_distinct < 17u) pal[n_distinct] = v;
            ++n_distinct;
            if (n_distinct > 16u) break;
        }
    }

    if (n_distinct <= 1u) {
        dst[0] = 0u;
        dst[1] = (total > 0u) ? vals[0] : 0u;
        if (out_w) *out_w = 0u;
        return 2u;
    }
    if (n_distinct > 16u) {
        dst[0] = 8u;
        std::memcpy(dst + 1u, vals, total);
        if (out_w) *out_w = 8u;
        return 1u + static_cast<size_t>(total);
    }

    for (uint32_t i = 1u; i < n_distinct; ++i) {
        const uint8_t key = pal[i];
        uint32_t j = i;
        while (j > 0u && pal[j - 1u] > key) {
            pal[j] = pal[j - 1u];
            --j;
        }
        pal[j] = key;
    }
    uint32_t w = 1u;
    while ((1u << w) < n_distinct) ++w;
    const uint32_t np = 1u << w;

    uint8_t inv[256]{};
    for (uint32_t i = 0u; i < n_distinct; ++i) inv[pal[i]] = static_cast<uint8_t>(i);

    dst[0] = static_cast<uint8_t>(w);
    std::memcpy(dst + 1u, pal, n_distinct);
    if (np > n_distinct) {
        std::memset(dst + 1u + n_distinct, pal[n_distinct - 1u], np - n_distinct);
    }
    uint8_t* idx_dst = dst + 1u + np;
    const uint32_t bytes_per_vec = 2u * w;
    for (uint32_t v = 0u; v < num_vecs; ++v) {
        uint64_t bits = 0ull;
        const uint8_t* row = vals + static_cast<size_t>(v) * 16u;
        for (uint32_t l = 0u; l < 16u; ++l) {
            bits |= static_cast<uint64_t>(inv[row[l]]) << (w * l);
        }
        std::memcpy(idx_dst + static_cast<size_t>(v) * bytes_per_vec, &bits, bytes_per_vec);
    }
    if (out_w) *out_w = w;
    return 1u + static_cast<size_t>(np) + static_cast<size_t>(bytes_per_vec) * num_vecs;
}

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
            return os_avx512 && has_avx512f && has_avx512bw && has_avx512vl && has_avx512vnni;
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

    const uint32_t n_tasks = inter_dim / kTaskHiddenUnits;
    const uint32_t nb1 = latent_dim >> 5;
    const uint32_t nb2 = inter_dim >> 5;
    const size_t w1_row_bytes = latent_dim >> 1;
    const size_t w2_row_bytes = inter_dim >> 1;
    const size_t col_stride = latent_dim >> 1;

    // 1. Identify live hidden units (any W2 column entry with magnitude nibble & 7 != 0).
    std::vector<uint64_t> mask(n_tasks, 0ull);
    std::vector<uint16_t> prefix(n_tasks + 1u, 0u);
    std::vector<uint32_t> soff(n_tasks + 1u, 0u);

    // Scan W2 row-major [latent_dim, inter_dim/2] linearly for great cache locality!
    std::vector<uint8_t> live_flag(inter_dim, 0u);
    for (uint32_t o = 0u; o < latent_dim; ++o) {
        const uint8_t* row = w2_nib + static_cast<size_t>(o) * w2_row_bytes;
        for (size_t i = 0u; i < w2_row_bytes; ++i) {
            const uint8_t b = row[i];
            if ((b & 0x07u) != 0u) live_flag[2u * i] = 1u;
            if ((b & 0x70u) != 0u) live_flag[2u * i + 1u] = 1u;
        }
    }

    uint32_t n_live = 0u;
    for (uint32_t u = 0u; u < n_tasks; ++u) {
        uint64_t mu = 0ull;
        for (uint32_t j = 0u; j < kTaskHiddenUnits; ++j) {
            if (live_flag[u * kTaskHiddenUnits + j]) mu |= (1ull << j);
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
    const uint32_t w2_off = static_cast<uint32_t>(align64(w1_off + static_cast<size_t>(n_live) * col_stride));
    const uint32_t scales_off = static_cast<uint32_t>(align64(w2_off + static_cast<size_t>(n_live) * col_stride));

    std::memset(dst, 0, w1_off);

    CompactMxfp4EncodeInfo local_info{};
    local_info.n_live = n_live;
    local_info.n_dead = inter_dim - n_live;

    uint8_t* sc_base = dst + scales_off;
    size_t sp = 0u;
    std::vector<uint8_t> w1_sc_tmp(static_cast<size_t>(nb1) * 16u);
    std::vector<uint8_t> w2_sc_tmp(latent_dim);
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

        // 2. Pack W1 nibbles into 16-row SIMD tiles (paired 2x16 interleaved by block b).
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

            for (uint32_t b = 0u; b < nb1; ++b) {
                uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride;
                for (uint32_t lr = 0u; lr < r; ++lr) {
                    const uint32_t raw_row = live_rows[16u * gi + lr];
                    const uint8_t* rw = w1_nib + static_cast<size_t>(raw_row) * w1_row_bytes + 16u * b;
                    w1_sc_tmp[16u * b + lr] = w1_scale[static_cast<size_t>(raw_row) * nb1 + b];
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        uint8_t* dst4 = tile + static_cast<size_t>(q) * q_stride + 4u * lr;
                        const uint8_t* src4 = rw + 4u * q;
                        // src4 holds 8 nibbles [0..7] packed as (0,1), (2,3), (4,5), (6,7).
                        // Repack so low nibbles = [0,1,2,3] and high nibbles = [4,5,6,7] for zero-shuffle VNNI!
                        const uint8_t n0 = src4[0] & 0x0Fu;
                        const uint8_t n1 = src4[0] >> 4;
                        const uint8_t n2 = src4[1] & 0x0Fu;
                        const uint8_t n3 = src4[1] >> 4;
                        const uint8_t n4 = src4[2] & 0x0Fu;
                        const uint8_t n5 = src4[2] >> 4;
                        const uint8_t n6 = src4[3] & 0x0Fu;
                        const uint8_t n7 = src4[3] >> 4;
                        dst4[0] = static_cast<uint8_t>(n0 | (n4 << 4));
                        dst4[1] = static_cast<uint8_t>(n1 | (n5 << 4));
                        dst4[2] = static_cast<uint8_t>(n2 | (n6 << 4));
                        dst4[3] = static_cast<uint8_t>(n3 | (n7 << 4));
                    }
                }
                // Pad short group scale lanes [r..15] with lane 0 so palette width doesn't inflate.
                for (uint32_t lr = r; lr < 16u; ++lr) {
                    w1_sc_tmp[16u * b + lr] = w1_sc_tmp[16u * b];
                }
            }
            uint32_t w = 0u;
            sp += pack_scale_unit(sc_base + sp, w1_sc_tmp.data(), nb1, &w);
            local_info.w1_width_hist[w]++;
            local_info.w1_units++;
        }

        // 3. Pack W2 live columns COLUMN-MAJOR (32-output chunks: lo nibble = 0..15, hi nibble = 16..31).
        uint8_t* c2 = dst + w2_off + static_cast<size_t>(prefix[u]) * col_stride;
        const uint32_t n_chunks = latent_dim >> 5;
        for (uint32_t j = 0u; j < n; ++j) {
            const uint32_t h = live_rows[j];
            uint8_t* col = c2 + static_cast<size_t>(j) * col_stride;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t o_base = 32u * c;
                uint8_t* cp = col + 16u * c;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t lo = read_nibble(w2_nib + static_cast<size_t>(o_base + i) * w2_row_bytes, h);
                    const uint8_t hi = read_nibble(w2_nib + static_cast<size_t>(o_base + 16u + i) * w2_row_bytes, h);
                    cp[i] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }

        // 4. Pack W2 scale units for the two 32-unit blocks of task u (only if live units exist in that half).
        const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
        const uint32_t nb = n - na;
        const uint32_t v2 = latent_dim >> 4;
        if (na > 0u) {
            const uint32_t blk = 2u * u;
            for (uint32_t o = 0u; o < latent_dim; ++o) {
                w2_sc_tmp[o] = w2_scale[static_cast<size_t>(o) * nb2 + blk];
            }
            uint32_t w = 0u;
            sp += pack_scale_unit(sc_base + sp, w2_sc_tmp.data(), v2, &w);
            local_info.w2_width_hist[w]++;
            local_info.w2_units++;
        }
        if (nb > 0u) {
            const uint32_t blk = 2u * u + 1u;
            for (uint32_t o = 0u; o < latent_dim; ++o) {
                w2_sc_tmp[o] = w2_scale[static_cast<size_t>(o) * nb2 + blk];
            }
            uint32_t w = 0u;
            sp += pack_scale_unit(sc_base + sp, w2_sc_tmp.data(), v2, &w);
            local_info.w2_width_hist[w]++;
            local_info.w2_units++;
        }
    }
    soff[n_tasks] = static_cast<uint32_t>(sp);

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
    std::memcpy(dst + mask_off, mask.data(), mask.size() * sizeof(uint64_t));
    std::memcpy(dst + prefix_off, prefix.data(), prefix.size() * sizeof(uint16_t));
    std::memcpy(dst + soff_off, soff.data(), soff.size() * sizeof(uint32_t));

    local_info.scale_bytes = sp;
    local_info.total_bytes = total;
    if (info) *info = local_info;
    return total;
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

    const uint32_t latent = hdr.latent_dim;
    const uint32_t inter = hdr.inter_dim;
    const size_t need = checked_slot_bytes(latent, inter);
    if (dst_capacity < need) return false;
    std::memset(dst_canonical, 0, need);

    const uint32_t n_tasks = inter / kTaskHiddenUnits;
    const uint32_t nb1 = latent >> 5;
    const uint32_t nb2 = inter >> 5;
    const uint32_t v2 = latent >> 4;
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

    std::vector<uint8_t> w1_sc_tmp(static_cast<size_t>(nb1) * 16u);
    std::vector<uint8_t> w2_sc_tmp(latent);
    uint32_t live_rows[kTaskHiddenUnits];

    for (uint32_t u = 0u; u < n_tasks; ++u) {
        const uint64_t mu = rd64(compact_record + hdr.mask_off + 8u * u);
        const uint32_t p0 = rd16(compact_record + hdr.prefix_off + 2u * u);
        const uint32_t n = popcnt64_scalar(mu);
        if (n == 0u) continue;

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
            sp += unpack_scale_unit_u8(sp, nb1, w1_sc_tmp.data());

            for (uint32_t b = 0u; b < nb1; ++b) {
                const uint8_t* tile = gp + static_cast<size_t>(b) * tile_stride;
                for (uint32_t lr = 0u; lr < r; ++lr) {
                    const uint32_t raw_row = live_rows[16u * gi + lr];
                    uint8_t* rw = w1 + static_cast<size_t>(raw_row) * w1_row_bytes + 16u * b;
                    w1_sc[static_cast<size_t>(raw_row) * nb1 + b] = w1_sc_tmp[16u * b + lr];
                    for (uint32_t q = 0u; q < 4u; ++q) {
                        const uint8_t* src4 = tile + static_cast<size_t>(q) * q_stride + 4u * lr;
                        uint8_t* dst4 = rw + 4u * q;
                        const uint8_t n0 = src4[0] & 0x0Fu, n4 = src4[0] >> 4;
                        const uint8_t n1 = src4[1] & 0x0Fu, n5 = src4[1] >> 4;
                        const uint8_t n2 = src4[2] & 0x0Fu, n6 = src4[2] >> 4;
                        const uint8_t n3 = src4[3] & 0x0Fu, n7 = src4[3] >> 4;
                        dst4[0] = static_cast<uint8_t>(n0 | (n1 << 4));
                        dst4[1] = static_cast<uint8_t>(n2 | (n3 << 4));
                        dst4[2] = static_cast<uint8_t>(n4 | (n5 << 4));
                        dst4[3] = static_cast<uint8_t>(n6 | (n7 << 4));
                    }
                }
            }
        }

        const uint8_t* c2 = compact_record + hdr.w2_off + col_stride * p0;
        const uint32_t n_chunks = latent >> 5;
        for (uint32_t j = 0u; j < n; ++j) {
            const uint32_t h = live_rows[j];
            const uint8_t* col = c2 + static_cast<size_t>(j) * col_stride;
            const uint32_t byte_idx = h >> 1;
            const bool hi_nib = (h & 1u) != 0u;
            for (uint32_t c = 0u; c < n_chunks; ++c) {
                const uint32_t o_base = 32u * c;
                const uint8_t* cp = col + 16u * c;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t v_lo = cp[i] & 0x0Fu;
                    const uint8_t v_hi = cp[i] >> 4;
                    uint8_t& d_lo = w2[static_cast<size_t>(o_base + i) * w2_row_bytes + byte_idx];
                    uint8_t& d_hi = w2[static_cast<size_t>(o_base + 16u + i) * w2_row_bytes + byte_idx];
                    if (hi_nib) {
                        d_lo = static_cast<uint8_t>((d_lo & 0x0Fu) | (v_lo << 4));
                        d_hi = static_cast<uint8_t>((d_hi & 0x0Fu) | (v_hi << 4));
                    } else {
                        d_lo = static_cast<uint8_t>((d_lo & 0xF0u) | v_lo);
                        d_hi = static_cast<uint8_t>((d_hi & 0xF0u) | v_hi);
                    }
                }
            }
        }

        const uint32_t na = popcnt32_scalar(static_cast<uint32_t>(mu));
        const uint32_t nb = n - na;
        if (na > 0u) {
            sp += unpack_scale_unit_u8(sp, v2, w2_sc_tmp.data());
            const uint32_t blk = 2u * u;
            for (uint32_t o = 0u; o < latent; ++o) w2_sc[static_cast<size_t>(o) * nb2 + blk] = w2_sc_tmp[o];
        }
        if (nb > 0u) {
            sp += unpack_scale_unit_u8(sp, v2, w2_sc_tmp.data());
            const uint32_t blk = 2u * u + 1u;
            for (uint32_t o = 0u; o < latent; ++o) w2_sc[static_cast<size_t>(o) * nb2 + blk] = w2_sc_tmp[o];
        }
    }
    return true;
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
            const uint64_t hot_us = is_pcore
                                        ? (use_waitpkg_ ? pcore_spin_us_ : std::max<uint32_t>(pcore_spin_us_, 500u))
                                        : (use_waitpkg_ ? 15u : 500u);
            if (hot_us > 0ull) {
                const uint64_t deadline = cpu_nvfp4_detail::read_tsc_fast() + hot_us * tpu;
                while (cpu_nvfp4_detail::read_tsc_fast() < deadline) {
                    cpu_pause();
                    cur = epoch_.load(std::memory_order_acquire);
                    if (cur != seen) break;
                }
            }
            if (cur == seen && use_waitpkg_) {
                const uint64_t wait_deadline = cpu_nvfp4_detail::read_tsc_fast() + 15000ull * tpu;
                while ((cur = epoch_.load(std::memory_order_acquire)) == seen) {
                    if (stop_.load(std::memory_order_acquire)) break;
                    if (cpu_nvfp4_detail::read_tsc_fast() >= wait_deadline) break;
                    cpu_nvfp4_detail::waitpkg_umwait_epoch(&epoch_, seen, wait_deadline);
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
        const uint32_t p_base = job_u_partial_base_[e_idx];
        const uint32_t cnt = job_u_cnt_[e_idx];
        const size_t exp_base = static_cast<size_t>(p_base) * tpe;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t out_slot = p_base + k;
            for (uint32_t u = 0u; u < tpe; ++u) {
                srcs[u] = task_partials_.data() + (exp_base + static_cast<size_t>(u) * cnt + k) * latent_dim_;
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
            const uint8_t* rec = job_experts_[e_idx];
            const uint32_t off = job_u_off_[e_idx];
            const uint32_t cnt = job_u_cnt_[e_idx];
            const uint8_t* pf_cur = nullptr;
            const uint8_t* pf_end = nullptr;
            next_w1_range(t + 1u, pf_cur, pf_end);
            if (cnt > 0u) {
                const uint32_t p_base = job_u_partial_base_[e_idx];
                const size_t task_base = static_cast<size_t>(p_base) * tpe + static_cast<size_t>(u) * cnt;
                float* task_out = task_partials_.data() + task_base * latent_dim_;
                std::memset(task_out, 0, static_cast<size_t>(cnt) * latent_dim_ * sizeof(float));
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
            if (edone_[e_idx].fetch_add(1u, std::memory_order_acq_rel) + 1u == tpe) {
                reduce_expert_partials(e_idx);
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
    for (uint32_t u = 0u; u < num_unique; ++u) {
        job_u_partial_base_[u] = static_cast<uint32_t>(sum_pairs64);
        sum_pairs64 += static_cast<uint64_t>(unique_cnt[u]);
        if (sum_pairs64 > static_cast<uint64_t>(UINT32_MAX)) {
            throw std::invalid_argument("grouped compact MXFP4 total pair count overflow");
        }
    }
    job_pair_tok_.assign(pair_tok, pair_tok + max_pair_end);
    job_pair_w_.assign(pair_w, pair_w + max_pair_end);
    total_pairs_ = static_cast<uint32_t>(sum_pairs64);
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
