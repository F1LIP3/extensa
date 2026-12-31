#include "extensa/models/mistral5/vision.hpp"

#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_wide_res.hpp"
#include "extensa/ops/gemm.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace extensa::models::mistral5 {

namespace {

constexpr uint64_t kFadvDontneedThresholdBytes = 12ull << 30;  // 12 GiB MemAvailable

inline uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ull) & ~255ull;
}

inline float bf16_to_f32_scalar(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_scalar(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16u) & 1u;
    const uint32_t rounding_bias = 0x7FFFu + lsb;
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);  // quiet NaN
    }
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

inline float bicubic_weight(float x) noexcept {
    const float ax = std::fabs(x);
    if (ax < 1.0f) {
        return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

RgbImage resize_rgb_bicubic_local(const RgbImage& src, uint32_t dst_w, uint32_t dst_h) {
    if (src.width == dst_w && src.height == dst_h) {
        return src;
    }
    const uint32_t sw = src.width;
    const uint32_t sh = src.height;
    // Separable horizontal -> vertical Catmull-Rom bicubic (matching PIL/PyTorch BICUBIC).
    std::vector<float> tmp(static_cast<size_t>(sh) * dst_w * 3u, 0.0f);
    const float scale_x = static_cast<float>(sw) / static_cast<float>(dst_w);
    const float scale_y = static_cast<float>(sh) / static_cast<float>(dst_h);

    for (uint32_t x = 0; x < dst_w; ++x) {
        const float cx = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
        const int ix0 = static_cast<int>(std::floor(cx));
        float wx[4];
        int sx[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int p = ix0 - 1 + k;
            sx[k] = std::clamp(p, 0, static_cast<int>(sw) - 1);
            wx[k] = bicubic_weight(cx - static_cast<float>(p));
            wsum += wx[k];
        }
        const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k) wx[k] *= inv;

        for (uint32_t y = 0; y < sh; ++y) {
            const uint8_t* srow = src.pixels.data() + static_cast<size_t>(y) * sw * 3u;
            float* dpx = tmp.data() + (static_cast<size_t>(y) * dst_w + x) * 3u;
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const uint8_t* p = srow + static_cast<size_t>(sx[k]) * 3u;
                r += wx[k] * static_cast<float>(p[0]);
                g += wx[k] * static_cast<float>(p[1]);
                b += wx[k] * static_cast<float>(p[2]);
            }
            dpx[0] = r;
            dpx[1] = g;
            dpx[2] = b;
        }
    }

    RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.pixels.resize(static_cast<size_t>(dst_w) * dst_h * 3u);

    for (uint32_t y = 0; y < dst_h; ++y) {
        const float cy = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
        const int iy0 = static_cast<int>(std::floor(cy));
        float wy[4];
        int sy[4];
        float wsum = 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int p = iy0 - 1 + k;
            sy[k] = std::clamp(p, 0, static_cast<int>(sh) - 1);
            wy[k] = bicubic_weight(cy - static_cast<float>(p));
            wsum += wy[k];
        }
        const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < 4; ++k) wy[k] *= inv;

        for (uint32_t x = 0; x < dst_w; ++x) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const float* sp = tmp.data() + (static_cast<size_t>(sy[k]) * dst_w + x) * 3u;
                r += wy[k] * sp[0];
                g += wy[k] * sp[1];
                b += wy[k] * sp[2];
            }
            uint8_t* dp = dst.pixels.data() + (static_cast<size_t>(y) * dst_w + x) * 3u;
            dp[0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(r)), 0, 255));
            dp[1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(g)), 0, 255));
            dp[2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(b)), 0, 255));
        }
    }
    return dst;
}

void compute_128bit_hash(const void* data, size_t len, uint64_t seed_a, uint64_t seed_b,
                         uint64_t& out_lo, uint64_t& out_hi) noexcept {
    // Dual independent FNV/SplitMix64 streams (deterministic, zero external deps).
    uint64_t h1 = 0xCBF29CE484222325ull ^ seed_a;
    uint64_t h2 = 0xAF63DC4C8601EC8Cull ^ seed_b;
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    while (i + 8u <= len) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8u);
        h1 ^= w;
        h1 *= 0x100000001B3ull;
        h1 ^= (h1 >> 33u);
        h2 ^= (w * 0x9E3779B97F4A7C15ull);
        h2 = (h2 << 27u) | (h2 >> 37u);
        h2 *= 0xBF58476D1CE4E5B9ull;
        i += 8u;
    }
    for (; i < len; ++i) {
        h1 ^= p[i];
        h1 *= 0x100000001B3ull;
        h2 ^= static_cast<uint64_t>(p[i]) + 0x9E3779B97F4A7C15ull + (h2 << 6u) + (h2 >> 2u);
    }
    h1 ^= (h1 >> 30u);
    h1 *= 0xBF58476D1CE4E5B9ull;
    h1 ^= (h1 >> 27u);
    h1 *= 0x94D049BB133111EBull;
    h1 ^= (h1 >> 31u);

    h2 ^= (h2 >> 30u);
    h2 *= 0x94D049BB133111EBull;
    h2 ^= (h2 >> 27u);
    h2 *= 0xBF58476D1CE4E5B9ull;
    h2 ^= (h2 >> 31u);

    out_lo = h1;
    out_hi = h2;
}

template <typename Fn>
void parallel_for_range(uint32_t total, uint32_t num_threads, Fn&& fn) {
    if (total == 0u) return;
    const uint32_t nt = std::min<uint32_t>(std::max<uint32_t>(1u, num_threads), total);
    if (nt <= 1u) {
        fn(0u, total);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(nt - 1u);
    const uint32_t chunk = (total + nt - 1u) / nt;
    for (uint32_t t = 1u; t < nt; ++t) {
        const uint32_t begin = t * chunk;
        if (begin >= total) break;
        const uint32_t end = std::min(total, begin + chunk);
        workers.emplace_back([&, begin, end]() { fn(begin, end); });
    }
    fn(0u, std::min(total, chunk));
    for (auto& w : workers) w.join();
}

void bf16_gemm_rows_avx2_or_scalar(const uint16_t* a_bf16,
                                   const uint16_t* b_bf16,
                                   float* c_f32,
                                   uint32_t m_start,
                                   uint32_t m_end,
                                   uint32_t n_cols,
                                   uint32_t k_dim,
                                   bool accumulate) noexcept {
#if defined(__AVX2__)
    const uint32_t k8 = k_dim & ~7u;
    for (uint32_t m = m_start; m < m_end; ++m) {
        const uint16_t* a_row = a_bf16 + static_cast<size_t>(m) * k_dim;
        float* c_row = c_f32 + static_cast<size_t>(m) * n_cols;
        uint32_t n = 0;
        for (; n + 4u <= n_cols; n += 4u) {
            const uint16_t* b0 = b_bf16 + static_cast<size_t>(n + 0u) * k_dim;
            const uint16_t* b1 = b_bf16 + static_cast<size_t>(n + 1u) * k_dim;
            const uint16_t* b2 = b_bf16 + static_cast<size_t>(n + 2u) * k_dim;
            const uint16_t* b3 = b_bf16 + static_cast<size_t>(n + 3u) * k_dim;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (uint32_t k = 0; k < k8; k += 8u) {
                const __m128i a16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_row + k));
                const __m256 af = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(a16), 16));
                const __m256 b0f = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + k))), 16));
                const __m256 b1f = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + k))), 16));
                const __m256 b2f = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + k))), 16));
                const __m256 b3f = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + k))), 16));
                acc0 = _mm256_fmadd_ps(af, b0f, acc0);
                acc1 = _mm256_fmadd_ps(af, b1f, acc1);
                acc2 = _mm256_fmadd_ps(af, b2f, acc2);
                acc3 = _mm256_fmadd_ps(af, b3f, acc3);
            }
            auto hsum256 = [](__m256 v) -> float {
                __m128 lo = _mm256_castps256_ps128(v);
                __m128 hi = _mm256_extractf128_ps(v, 1);
                __m128 s = _mm_add_ps(lo, hi);
                s = _mm_hadd_ps(s, s);
                s = _mm_hadd_ps(s, s);
                return _mm_cvtss_f32(s);
            };
            float s0 = hsum256(acc0);
            float s1 = hsum256(acc1);
            float s2 = hsum256(acc2);
            float s3 = hsum256(acc3);
            for (uint32_t k = k8; k < k_dim; ++k) {
                const float av = bf16_to_f32_scalar(a_row[k]);
                s0 += av * bf16_to_f32_scalar(b0[k]);
                s1 += av * bf16_to_f32_scalar(b1[k]);
                s2 += av * bf16_to_f32_scalar(b2[k]);
                s3 += av * bf16_to_f32_scalar(b3[k]);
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
            __m256 acc = _mm256_setzero_ps();
            for (uint32_t k = 0; k < k8; k += 8u) {
                const __m256 af = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a_row + k))), 16));
                const __m256 bf = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bn + k))), 16));
                acc = _mm256_fmadd_ps(af, bf, acc);
            }
            __m128 lo = _mm256_castps256_ps128(acc);
            __m128 hi = _mm256_extractf128_ps(acc, 1);
            __m128 s4 = _mm_add_ps(lo, hi);
            s4 = _mm_hadd_ps(s4, s4);
            s4 = _mm_hadd_ps(s4, s4);
            float s = _mm_cvtss_f32(s4);
            for (uint32_t k = k8; k < k_dim; ++k) {
                s += bf16_to_f32_scalar(a_row[k]) * bf16_to_f32_scalar(bn[k]);
            }
            if (accumulate) c_row[n] += s;
            else c_row[n] = s;
        }
    }
#else
    for (uint32_t m = m_start; m < m_end; ++m) {
        const uint16_t* a_row = a_bf16 + static_cast<size_t>(m) * k_dim;
        float* c_row = c_f32 + static_cast<size_t>(m) * n_cols;
        for (uint32_t n = 0; n < n_cols; ++n) {
            const uint16_t* bn = b_bf16 + static_cast<size_t>(n) * k_dim;
            float s = 0.0f;
            for (uint32_t k = 0; k < k_dim; ++k) {
                s += bf16_to_f32_scalar(a_row[k]) * bf16_to_f32_scalar(bn[k]);
            }
            if (accumulate) c_row[n] += s;
            else c_row[n] = s;
        }
    }
#endif
}

float dot_f32_fast(const float* a, const float* b, uint32_t n) noexcept {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    uint32_t i = 0;
    const uint32_t n8 = n & ~7u;
    for (; i < n8; i += 8u) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

void axpy_f32_fast(float* dst, const float* src, float alpha, uint32_t n) noexcept {
#if defined(__AVX2__)
    const __m256 va = _mm256_set1_ps(alpha);
    uint32_t i = 0;
    const uint32_t n8 = n & ~7u;
    for (; i < n8; i += 8u) {
        __m256 d = _mm256_loadu_ps(dst + i);
        __m256 s = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, s, d));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
#else
    for (uint32_t i = 0; i < n; ++i) dst[i] += alpha * src[i];
#endif
}

void rmsnorm_cpu_to_bf16(const float* x, const uint16_t* w_bf16, uint16_t* out_bf16,
                         uint32_t rows, uint32_t dim, float eps, uint32_t threads) {
    parallel_for_range(rows, threads, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            const float* xr = x + static_cast<size_t>(r) * dim;
            uint16_t* dst = out_bf16 + static_cast<size_t>(r) * dim;
            const float ss = dot_f32_fast(xr, xr, dim);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            for (uint32_t c = 0; c < dim; ++c) {
                dst[c] = f32_to_bf16_scalar(xr[c] * inv * bf16_to_f32_scalar(w_bf16[c]));
            }
        }
    });
}

void rmsnorm_cpu_inplace_f32(float* x, const uint16_t* w_bf16, uint32_t rows, uint32_t dim,
                             float eps, uint32_t threads) {
    parallel_for_range(rows, threads, [&](uint32_t r0, uint32_t r1) {
        for (uint32_t r = r0; r < r1; ++r) {
            float* xr = x + static_cast<size_t>(r) * dim;
            const float ss = dot_f32_fast(xr, xr, dim);
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dim) + eps);
            for (uint32_t c = 0; c < dim; ++c) {
                xr[c] = xr[c] * inv * bf16_to_f32_scalar(w_bf16[c]);
            }
        }
    });
}

void f32_to_bf16_cpu(const float* src, uint16_t* dst, size_t n, uint32_t threads) {
    if (n <= 4096u || threads <= 1u) {
        for (size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_scalar(src[i]);
        return;
    }
    const uint32_t blocks = static_cast<uint32_t>((n + 1023u) / 1024u);
    parallel_for_range(blocks, threads, [&](uint32_t b0, uint32_t b1) {
        const size_t i0 = static_cast<size_t>(b0) * 1024u;
        const size_t i1 = std::min(n, static_cast<size_t>(b1) * 1024u);
        for (size_t i = i0; i < i1; ++i) dst[i] = f32_to_bf16_scalar(src[i]);
    });
}

struct GpuBumpAllocator {
    uint8_t* base{nullptr};
    uint64_t cap{0};
    uint64_t off{0};

    template <typename T>
    T* alloc(uint64_t count, std::string& err) {
        const uint64_t aligned = align_up_256(off);
        const uint64_t bytes = count * sizeof(T);
        if (aligned + bytes > cap) {
            err = "Pixtral GPU borrowed VRAM exhausted (need " + std::to_string((aligned + bytes) >> 20) +
                  " MiB, have " + std::to_string(cap >> 20) + " MiB)";
            return nullptr;
        }
        off = aligned + bytes;
        return reinterpret_cast<T*>(base + aligned);
    }
};

}  // namespace

VisionDeviceMode resolve_vision_device_mode() noexcept {
    const char* raw = env::get_nonempty_env("EXTENSA_M5_VISION_DEVICE");
    if (!raw) return VisionDeviceMode::Auto;
    std::string s(raw);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "gpu" || s == "cuda") return VisionDeviceMode::Gpu;
    if (s == "cpu") return VisionDeviceMode::Cpu;
    return VisionDeviceMode::Auto;
}

bool load_pixtral_vision_config(const std::string& model_dir,
                                uint32_t text_hidden_size,
                                PixtralVisionConfig& out,
                                std::string& err) {
    out = PixtralVisionConfig{};
    if (text_hidden_size > 0u) out.text_hidden_size = text_hidden_size;

    std::error_code ec;
    const std::string params_path = model_dir + "/params.json";
    if (std::filesystem::exists(params_path, ec) && !ec) {
        const auto parsed = json::parse_file(params_path);
        if (!parsed.ok || !parsed.value.is_object()) {
            err = "failed to parse params.json for vision config: " + parsed.error;
            return false;
        }
        const auto* ve = parsed.value.get("vision_encoder");
        if (ve && ve->is_object()) {
            out.has_vision = true;
            auto u32_or = [&](const char* key, uint32_t def) -> uint32_t {
                const auto* v = ve->get(key);
                return (v && v->is_number() && v->as_f64(0.0) > 0.0)
                           ? static_cast<uint32_t>(v->as_f64(0.0))
                           : def;
            };
            auto i32_or = [&](const char* key, int32_t def) -> int32_t {
                const auto* v = ve->get(key);
                return (v && v->is_number()) ? static_cast<int32_t>(v->as_i64(def)) : def;
            };
            auto bool_or = [&](const char* key, bool def) -> bool {
                const auto* v = ve->get(key);
                return (v && v->is_bool()) ? v->as_bool() : def;
            };
            out.hidden_size = u32_or("hidden_size", out.hidden_size);
            out.intermediate_size = u32_or("intermediate_size", out.intermediate_size);
            out.num_hidden_layers = u32_or("num_hidden_layers", out.num_hidden_layers);
            out.num_attention_heads = u32_or("num_attention_heads", out.num_attention_heads);
            out.head_dim = (out.num_attention_heads > 0u) ? (out.hidden_size / out.num_attention_heads) : 128u;
            out.num_channels = u32_or("num_channels", out.num_channels);
            out.patch_size = u32_or("patch_size", out.patch_size);
            out.spatial_merge_size = u32_or("spatial_merge_size", out.spatial_merge_size);
            out.max_image_size = u32_or("max_image_size", u32_or("image_size", out.max_image_size));
            if (const auto* rt = ve->get("rope_theta"); rt && rt->is_number() && rt->as_f64(0.0) > 0.0) {
                out.rope_theta = rt->as_f64(10000.0);
            }
            out.pre_mm_projector_norm = bool_or("add_pre_mm_projector_layer_norm", true);
            out.gelu_tanh_approximate = bool_or("projector_gelu_tanh_approximate", true);
            out.image_token_id = i32_or("image_token_id", out.image_token_id);
            out.image_break_token_id = i32_or("image_break_token_id", out.image_break_token_id);
            out.image_end_token_id = i32_or("image_end_token_id", out.image_end_token_id);
        }
        if (const auto* eps = parsed.value.get("norm_eps"); eps && eps->is_number() && eps->as_f64(0.0) > 0.0) {
            out.norm_eps = static_cast<float>(eps->as_f64(1e-5));
        }
        if (const auto* dim = parsed.value.get("dim"); dim && dim->is_number() && dim->as_f64(0.0) > 0.0) {
            out.text_hidden_size = static_cast<uint32_t>(dim->as_f64(0.0));
        }
    }
    return true;
}

bool preprocess_pixtral_image(const RgbImage& img,
                              const PixtralVisionConfig& cfg,
                              PixtralPreprocessedImage& out,
                              std::string& err) {
    if (img.width == 0u || img.height == 0u ||
        img.pixels.size() != static_cast<size_t>(img.width) * img.height * 3u) {
        err = "invalid RGB image for Pixtral preprocessing";
        return false;
    }
    const uint32_t factor = std::max<uint32_t>(1u, cfg.patch_size * cfg.spatial_merge_size);
    const uint32_t max_side = std::max<uint32_t>(factor, (cfg.max_image_size / factor) * factor);

    double h = static_cast<double>(img.height);
    double w = static_cast<double>(img.width);
    const double longest = std::max(h, w);
    if (longest > static_cast<double>(max_side)) {
        const double scale = static_cast<double>(max_side) / longest;
        h *= scale;
        w *= scale;
    }
    uint32_t dst_h = static_cast<uint32_t>(std::ceil(h / static_cast<double>(factor))) * factor;
    uint32_t dst_w = static_cast<uint32_t>(std::ceil(w / static_cast<double>(factor))) * factor;
    dst_h = std::clamp<uint32_t>(dst_h, factor, max_side);
    dst_w = std::clamp<uint32_t>(dst_w, factor, max_side);

    const RgbImage resized = resize_rgb_bicubic_local(img, dst_w, dst_h);

    const uint32_t patch = cfg.patch_size;
    const uint32_t gh = dst_h / patch;
    const uint32_t gw = dst_w / patch;
    const uint32_t pdim = cfg.patch_dim();
    const uint32_t num_patches = gh * gw;

    out.grid = PixtralImageGrid{gh, gw, cfg.spatial_merge_size};
    out.patches.resize(static_cast<size_t>(num_patches) * pdim);

    const float inv255 = 1.0f / 255.0f;
    const float inv_std[3] = {
        1.0f / cfg.image_std[0],
        1.0f / cfg.image_std[1],
        1.0f / cfg.image_std[2],
    };

    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            float* dst = out.patches.data() + static_cast<size_t>(py * gw + px) * pdim;
            for (uint32_t c = 0; c < 3u; ++c) {
                float* dst_c = dst + static_cast<size_t>(c) * patch * patch;
                const float mean_c = cfg.image_mean[c];
                const float istd_c = inv_std[c];
                for (uint32_t dy = 0; dy < patch; ++dy) {
                    const uint32_t iy = py * patch + dy;
                    const uint8_t* row = resized.pixels.data() + static_cast<size_t>(iy) * dst_w * 3u;
                    for (uint32_t dx = 0; dx < patch; ++dx) {
                        const uint32_t ix = px * patch + dx;
                        const float norm_v = (static_cast<float>(row[ix * 3u + c]) * inv255 - mean_c) * istd_c;
                        dst_c[dy * patch + dx] = norm_v;
                    }
                }
            }
        }
    }

    const uint64_t seed_a = (static_cast<uint64_t>(gh) << 32u) | static_cast<uint64_t>(gw);
    const uint64_t seed_b = (static_cast<uint64_t>(cfg.spatial_merge_size) << 32u) | static_cast<uint64_t>(patch);
    compute_128bit_hash(out.patches.data(), out.patches.size() * sizeof(float),
                        seed_a, seed_b, out.hash_lo, out.hash_hi);
    return true;
}

bool expand_pixtral_image_tokens(std::vector<int32_t>& token_ids,
                                 const std::vector<PixtralPreprocessedImage>& images,
                                 const PixtralVisionConfig& cfg,
                                 std::vector<ImageSpanKey>& out_spans,
                                 std::string& err) {
    out_spans.clear();
    size_t placeholders = 0;
    for (int32_t id : token_ids) {
        if (id == cfg.image_token_id) ++placeholders;
    }
    if (placeholders != images.size()) {
        err = "Pixtral image placeholder count (" + std::to_string(placeholders) +
              ") does not match image count (" + std::to_string(images.size()) + ")";
        return false;
    }
    if (images.empty()) return true;

    size_t extra_tokens = 0;
    for (const auto& img : images) {
        extra_tokens += img.grid.expanded_tokens();
    }
    std::vector<int32_t> expanded;
    expanded.reserve(token_ids.size() - placeholders + extra_tokens);
    out_spans.reserve(images.size());

    size_t img_idx = 0;
    for (int32_t id : token_ids) {
        if (id != cfg.image_token_id) {
            expanded.push_back(id);
            continue;
        }
        const auto& img = images[img_idx++];
        const uint32_t mh = img.grid.merged_h();
        const uint32_t mw = img.grid.merged_w();
        const uint32_t span_start = static_cast<uint32_t>(expanded.size());
        for (uint32_t row = 0; row < mh; ++row) {
            for (uint32_t col = 0; col < mw; ++col) {
                expanded.push_back(cfg.image_token_id);
            }
            expanded.push_back((row + 1u == mh) ? cfg.image_end_token_id : cfg.image_break_token_id);
        }
        ImageSpanKey span{};
        span.start_pos = span_start;
        span.token_count = img.grid.expanded_tokens();
        span.hash_lo = img.hash_lo;
        span.hash_hi = img.hash_hi;
        out_spans.push_back(span);
    }

    token_ids = std::move(expanded);
    return true;
}

// ============================================================================
// VisionEmbeddingLru (8-entry / 64 MiB LRU)
// ============================================================================

bool VisionEmbeddingLru::lookup(uint64_t hash_lo, uint64_t hash_hi, PixtralEncodedImage& out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(Key{hash_lo, hash_hi});
    if (it == index_.end()) return false;
    lru_.splice(lru_.begin(), lru_, it->second);
    out = it->second->image;
    return true;
}

void VisionEmbeddingLru::insert(const PixtralEncodedImage& encoded) {
    const uint64_t bytes = encoded.byte_size();
    if (bytes > max_bytes_ || max_entries_ == 0u) return;

    std::lock_guard<std::mutex> lk(mu_);
    const Key k{encoded.hash_lo, encoded.hash_hi};
    if (auto it = index_.find(k); it != index_.end()) {
        total_bytes_ -= it->second->bytes;
        lru_.erase(it->second);
        index_.erase(it);
    }
    evict_locked(max_entries_ - 1u, max_bytes_ - bytes);
    lru_.push_front(Entry{k, encoded, bytes});
    index_[k] = lru_.begin();
    total_bytes_ += bytes;
}

void VisionEmbeddingLru::trim_to(uint32_t keep_entries) {
    std::lock_guard<std::mutex> lk(mu_);
    evict_locked(keep_entries, max_bytes_);
}

void VisionEmbeddingLru::clear() {
    std::lock_guard<std::mutex> lk(mu_);
    lru_.clear();
    index_.clear();
    total_bytes_ = 0;
}

uint32_t VisionEmbeddingLru::entries() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<uint32_t>(lru_.size());
}

uint64_t VisionEmbeddingLru::bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return total_bytes_;
}

void VisionEmbeddingLru::evict_locked(uint32_t entry_limit, uint64_t byte_limit) {
    while (!lru_.empty() && (lru_.size() > entry_limit || total_bytes_ > byte_limit)) {
        const auto last = std::prev(lru_.end());
        total_bytes_ -= last->bytes;
        index_.erase(last->key);
        lru_.erase(last);
    }
}

// ============================================================================
// PixtralVisionEncoder
// ============================================================================

struct PixtralVisionEncoder::GpuHostRing {
    PinnedArena pinned;
    std::vector<uint8_t> fallback;
    uint8_t* base{nullptr};
    uint64_t bytes{0};
};

PixtralVisionEncoder::PixtralVisionEncoder() = default;
PixtralVisionEncoder::~PixtralVisionEncoder() = default;

bool PixtralVisionEncoder::init(const std::string& model_dir, uint32_t text_hidden_size, std::string& err) {
    model_dir_ = model_dir;
    device_mode_ = resolve_vision_device_mode();
    archive_.close();
    archive_open_ = false;
    cfg_ = PixtralVisionConfig{};

    if (!load_pixtral_vision_config(model_dir, text_hidden_size, cfg_, err)) {
        return false;
    }
    if (!archive_.open(model_dir, err)) {
        return false;
    }
    archive_open_ = true;

    const bool has_tensors =
        archive_.find("vision_encoder.patch_conv.weight") != nullptr &&
        archive_.find("vision_encoder.ln_pre.weight") != nullptr &&
        archive_.find("vision_encoder.transformer.layers.0.attention.wq.weight") != nullptr &&
        archive_.find("patch_merger.merging_layer.weight") != nullptr &&
        archive_.find("vision_language_adapter.w_in.weight") != nullptr &&
        archive_.find("vision_language_adapter.w_out.weight") != nullptr;

    if (!has_tensors) {
        cfg_.has_vision = false;
        return true;
    }

    cfg_.has_vision = true;
    if (const auto* pc = archive_.find("vision_encoder.patch_conv.weight"); pc && pc->shape.size() == 4u) {
        cfg_.hidden_size = static_cast<uint32_t>(pc->shape[0]);
        cfg_.num_channels = static_cast<uint32_t>(pc->shape[1]);
        cfg_.patch_size = static_cast<uint32_t>(pc->shape[2]);
    }
    if (const auto* w1 = archive_.find("vision_encoder.transformer.layers.0.feed_forward.w1.weight");
        w1 && w1->shape.size() == 2u) {
        cfg_.intermediate_size = static_cast<uint32_t>(w1->shape[0]);
    }
    if (const auto* wout = archive_.find("vision_language_adapter.w_out.weight");
        wout && wout->shape.size() == 2u) {
        cfg_.text_hidden_size = static_cast<uint32_t>(wout->shape[0]);
    }
    uint32_t layers = 0;
    while (archive_.find("vision_encoder.transformer.layers." + std::to_string(layers) + ".attention.wq.weight") !=
           nullptr) {
        ++layers;
    }
    if (layers > 0u) cfg_.num_hidden_layers = layers;
    if (cfg_.num_attention_heads > 0u && cfg_.hidden_size % cfg_.num_attention_heads == 0u) {
        cfg_.head_dim = cfg_.hidden_size / cfg_.num_attention_heads;
    }
    cfg_.pre_mm_projector_norm = archive_.find("pre_mm_projector_norm.weight") != nullptr;
    return true;
}

bool PixtralVisionEncoder::init_preindexed(const std::string& model_dir,
                                           uint32_t text_hidden_size,
                                           const std::vector<std::string>& shard_paths,
                                           std::vector<TensorInfo> vision_tensors,
                                           std::string& err) {
    model_dir_ = model_dir;
    device_mode_ = resolve_vision_device_mode();
    archive_.close();
    archive_open_ = false;
    cfg_ = PixtralVisionConfig{};

    if (!load_pixtral_vision_config(model_dir, text_hidden_size, cfg_, err)) {
        return false;
    }
    if (vision_tensors.empty() || shard_paths.empty()) {
        cfg_.has_vision = false;
        return true;
    }
    if (!archive_.open_preindexed(shard_paths, std::move(vision_tensors), err)) {
        return false;
    }
    archive_open_ = true;

    const bool has_tensors =
        archive_.find("vision_encoder.patch_conv.weight") != nullptr &&
        archive_.find("vision_encoder.ln_pre.weight") != nullptr &&
        archive_.find("vision_encoder.transformer.layers.0.attention.wq.weight") != nullptr &&
        archive_.find("patch_merger.merging_layer.weight") != nullptr &&
        archive_.find("vision_language_adapter.w_in.weight") != nullptr &&
        archive_.find("vision_language_adapter.w_out.weight") != nullptr;

    if (!has_tensors) {
        cfg_.has_vision = false;
        return true;
    }

    cfg_.has_vision = true;
    if (const auto* pc = archive_.find("vision_encoder.patch_conv.weight"); pc && pc->shape.size() == 4u) {
        cfg_.hidden_size = static_cast<uint32_t>(pc->shape[0]);
        cfg_.num_channels = static_cast<uint32_t>(pc->shape[1]);
        cfg_.patch_size = static_cast<uint32_t>(pc->shape[2]);
    }
    if (const auto* w1 = archive_.find("vision_encoder.transformer.layers.0.feed_forward.w1.weight");
        w1 && w1->shape.size() == 2u) {
        cfg_.intermediate_size = static_cast<uint32_t>(w1->shape[0]);
    }
    if (const auto* wout = archive_.find("vision_language_adapter.w_out.weight");
        wout && wout->shape.size() == 2u) {
        cfg_.text_hidden_size = static_cast<uint32_t>(wout->shape[0]);
    }
    uint32_t layers = 0;
    while (archive_.find("vision_encoder.transformer.layers." + std::to_string(layers) + ".attention.wq.weight") !=
           nullptr) {
        ++layers;
    }
    if (layers > 0u) cfg_.num_hidden_layers = layers;
    if (cfg_.num_attention_heads > 0u && cfg_.hidden_size % cfg_.num_attention_heads == 0u) {
        cfg_.head_dim = cfg_.hidden_size / cfg_.num_attention_heads;
    }
    cfg_.pre_mm_projector_norm = archive_.find("pre_mm_projector_norm.weight") != nullptr;
    return true;
}

PixtralVisionStats PixtralVisionEncoder::stats() const {
    PixtralVisionStats st{};
    st.enabled = is_available();
    st.configured_mode = device_mode_;
    st.lru_entries = cache_.entries();
    st.lru_bytes = cache_.bytes();
    std::lock_guard<std::mutex> lk(stats_mu_);
    st.last_device = last_device_;
    st.images_encoded = images_encoded_;
    st.cache_hits = cache_hits_;
    st.last_encode_ms = last_encode_ms_;
    return st;
}

void PixtralVisionEncoder::record_cache_hit() noexcept {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++cache_hits_;
    last_device_ = "cache";
    last_encode_ms_ = 0.0;
}

void PixtralVisionEncoder::record_encode(const char* device_label, double elapsed_ms) noexcept {
    std::lock_guard<std::mutex> lk(stats_mu_);
    ++images_encoded_;
    last_device_ = device_label ? device_label : "unknown";
    last_encode_ms_ = elapsed_ms;
}

VisionDeviceMode PixtralVisionEncoder::select_device(uint32_t unpinned_slots,
                                                     bool ram_backed_restore,
                                                     const GuardrailDecision& gd,
                                                     uint32_t needed_slots) const noexcept {
    if (device_mode_ == VisionDeviceMode::Cpu) return VisionDeviceMode::Cpu;
    const bool gpu_safe = gd.allow_gpu_vision_borrow &&
                          unpinned_slots >= std::max<uint32_t>(120u, needed_slots) &&
                          ram_backed_restore;
    if (device_mode_ == VisionDeviceMode::Gpu) {
        return (gd.allow_gpu_vision_borrow && unpinned_slots >= needed_slots)
                   ? VisionDeviceMode::Gpu
                   : VisionDeviceMode::Cpu;
    }
    return gpu_safe ? VisionDeviceMode::Gpu : VisionDeviceMode::Cpu;
}

uint64_t PixtralVisionEncoder::estimate_gpu_workspace_bytes(uint32_t num_patches) const noexcept {
    const uint64_t S = std::max<uint64_t>(1u, num_patches);
    const uint64_t D = cfg_.hidden_size;
    const uint64_t F = cfg_.intermediate_size;
    const uint64_t TD = cfg_.text_hidden_size;
    const uint64_t M = std::max<uint64_t>(1u, S / (static_cast<uint64_t>(cfg_.spatial_merge_size) * cfg_.spatial_merge_size));

    const uint64_t max_w_elems = std::max<uint64_t>({F * D, D * cfg_.merge_input_dim(), TD * TD, D * cfg_.patch_dim()});
    const uint64_t num_norms = 2ull + 2ull * cfg_.num_hidden_layers + (cfg_.pre_mm_projector_norm ? 1ull : 0ull);
    const uint64_t weight_pingpong =
        2ull * align_up_256(max_w_elems * 2ull) + align_up_256(num_norms * D * 2ull);
    const uint64_t x_bufs = align_up_256(S * D * 4ull) + align_up_256(S * D * 2ull);

    const uint64_t qkv_tile = std::min<uint64_t>(S, 1024ull);
    const uint64_t attn_bq = std::min<uint64_t>(S, 128ull);
    const uint64_t attn_scratch =
        3ull * align_up_256(S * D * 2ull) +                       // q_h, k_h, v_ht
        align_up_256(qkv_tile * D * 4ull) +                       // q/k/v/o projection tile
        align_up_256(attn_bq * S * 4ull) +                        // scores_f32
        align_up_256(attn_bq * S * 2ull) +                        // probs_bf16
        align_up_256(attn_bq * cfg_.head_dim * 4ull) +            // head_out_f32
        align_up_256(S * D * 2ull);                               // attn_out_bf16

    const uint64_t mlp_tile = std::min<uint64_t>(S, 1024ull);
    // Reserve full SwiGLU activation buffer up to 1260x1260 (S <= 8192, covering both 560x560
    // S=1600 and 1008x1008 S=5184!) so w1/w3/w2 are ALWAYS read ONCE (3.11 GiB instead of 13.7 GiB).
    const uint64_t act_rows = (S <= 8192ull) ? S : mlp_tile;
    const uint64_t mlp_scratch =
        2ull * align_up_256(mlp_tile * F * 4ull) +                // gate_f32, up_f32
        align_up_256(act_rows * F * 2ull) +                       // full_act_bf16 / act_bf16
        align_up_256(mlp_tile * D * 4ull);                        // mlp_out_f32

    const uint64_t proj_scratch =
        align_up_256(M * cfg_.merge_input_dim() * 2ull) +
        align_up_256(M * D * 4ull) +
        align_up_256(M * D * 2ull) +
        align_up_256(M * TD * 4ull) +
        align_up_256(M * TD * 2ull);

    const uint64_t shared_scratch = std::max({attn_scratch, mlp_scratch, proj_scratch});
    return weight_pingpong + x_bufs + shared_scratch + (4ull << 20);
}

bool PixtralVisionEncoder::read_tensor_bf16_raw(const std::string& name,
                                                uint64_t expected_elems,
                                                uint16_t* dst,
                                                bool advise_dontneed,
                                                std::string& err) const {
    const TensorInfo* t = archive_.find(name);
    if (!t) {
        err = "missing Pixtral vision tensor: " + name;
        return false;
    }
    if (t->dtype != DType::BF16) {
        err = "Pixtral vision tensor " + name + " has dtype " + dtype_name(t->dtype) + " (expected BF16)";
        return false;
    }
    if (static_cast<uint64_t>(t->numel()) != expected_elems) {
        err = "Pixtral vision tensor " + name + " has " + std::to_string(t->numel()) +
              " elems, expected " + std::to_string(expected_elems);
        return false;
    }
    if (!archive_.read_tensor(*t, dst, err)) {
        return false;
    }
    if (advise_dontneed) {
        archive_.evict_range_dontneed(t->shard_index, t->file_offset, t->nbytes);
    }
    return true;
}

bool PixtralVisionEncoder::encode_image_cpu(const PixtralPreprocessedImage& img,
                                            PixtralEncodedImage& out,
                                            uint32_t num_threads,
                                            std::string& err) {
    if (!is_available()) {
        err = "Pixtral vision encoder not available for this checkpoint";
        return false;
    }
    const uint32_t N = img.grid.num_patches();
    const uint32_t gh = img.grid.patch_h;
    const uint32_t gw = img.grid.patch_w;
    const uint32_t D = cfg_.hidden_size;
    const uint32_t F = cfg_.intermediate_size;
    const uint32_t TD = cfg_.text_hidden_size;
    const uint32_t H = cfg_.num_attention_heads;
    const uint32_t HD = cfg_.head_dim;
    const uint32_t pdim = cfg_.patch_dim();
    const uint32_t M = img.grid.merged_tokens();
    const uint32_t threads = std::max<uint32_t>(1u, num_threads);
    const bool use_avx512 = cpu_vision::avx512_bf16_compiled() && detect_cpu_isa().avx512_bf16;
    const bool advise_dontneed = query_host_mem_available() < kFadvDontneedThresholdBytes;

    auto gemm_bf16 = [&](const uint16_t* a, const uint16_t* b, float* c,
                         uint32_t m_rows, uint32_t n_cols, uint32_t k_dim, bool accum) {
        parallel_for_range(m_rows, threads, [&](uint32_t m0, uint32_t m1) {
            if (use_avx512) {
                cpu_vision::bf16_gemm_rows_avx512(a, b, c, m0, m1, n_cols, k_dim, accum);
            } else {
                bf16_gemm_rows_avx2_or_scalar(a, b, c, m0, m1, n_cols, k_dim, accum);
            }
        });
    };

    const uint64_t max_w_elems = std::max<uint64_t>({static_cast<uint64_t>(F) * D,
                                                     static_cast<uint64_t>(D) * cfg_.merge_input_dim(),
                                                     static_cast<uint64_t>(TD) * TD,
                                                     static_cast<uint64_t>(D) * pdim});
    std::vector<uint16_t> w_buf(max_w_elems);
    std::vector<uint16_t> norm_w(D);
    std::vector<float> x(static_cast<size_t>(N) * D);
    std::vector<uint16_t> x_bf16(static_cast<size_t>(N) * std::max({D, F, pdim}));

    // 1. Patch convolution: X[N, D] = patches_bf16[N, pdim] @ patch_conv[D, pdim]^T
    f32_to_bf16_cpu(img.patches.data(), x_bf16.data(), static_cast<size_t>(N) * pdim, threads);
    if (!read_tensor_bf16_raw("vision_encoder.patch_conv.weight", static_cast<uint64_t>(D) * pdim,
                              w_buf.data(), advise_dontneed, err)) {
        return false;
    }
    gemm_bf16(x_bf16.data(), w_buf.data(), x.data(), N, D, pdim, false);

    // 2. Pre-layer RMSNorm
    if (!read_tensor_bf16_raw("vision_encoder.ln_pre.weight", D, norm_w.data(), advise_dontneed, err)) {
        return false;
    }
    rmsnorm_cpu_inplace_f32(x.data(), norm_w.data(), N, D, cfg_.norm_eps, threads);

    // Precompute exact Pixtral interleaved 2D RoPE cos/sin tables.
    const uint32_t half_hd = HD / 2u;
    const uint32_t quarter_hd = half_hd / 2u;
    std::vector<double> inv_freq(half_hd);
    for (uint32_t k = 0; k < half_hd; ++k) {
        inv_freq[k] = 1.0 / std::pow(cfg_.rope_theta, (2.0 * static_cast<double>(k)) / static_cast<double>(HD));
    }
    std::vector<float> cos_tab(static_cast<size_t>(N) * half_hd);
    std::vector<float> sin_tab(static_cast<size_t>(N) * half_hd);
    for (uint32_t py = 0; py < gh; ++py) {
        for (uint32_t px = 0; px < gw; ++px) {
            const size_t base = static_cast<size_t>(py * gw + px) * half_hd;
            for (uint32_t j = 0; j < quarter_hd; ++j) {
                const double ah = static_cast<double>(py) * inv_freq[2u * j];
                cos_tab[base + j] = static_cast<float>(std::cos(ah));
                sin_tab[base + j] = static_cast<float>(std::sin(ah));
                const double aw = static_cast<double>(px) * inv_freq[2u * j + 1u];
                cos_tab[base + quarter_hd + j] = static_cast<float>(std::cos(aw));
                sin_tab[base + quarter_hd + j] = static_cast<float>(std::sin(aw));
            }
        }
    }

    std::vector<float> q_buf(static_cast<size_t>(N) * D);
    std::vector<float> k_buf(static_cast<size_t>(N) * D);
    std::vector<float> v_buf(static_cast<size_t>(N) * D);
    std::vector<float> kh(static_cast<size_t>(N) * D);
    std::vector<float> vh(static_cast<size_t>(N) * D);
    std::vector<float> attn_out(static_cast<size_t>(N) * D);
    std::vector<float> gate_buf(static_cast<size_t>(N) * F);
    std::vector<float> up_buf(static_cast<size_t>(N) * F);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(HD));

    // 3. 30 Transformer layers (streaming each weight directly from raw safetensors).
    for (uint32_t layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(layer) + ".";
        if (!read_tensor_bf16_raw(pfx + "attention_norm.weight", D, norm_w.data(), advise_dontneed, err)) {
            return false;
        }
        rmsnorm_cpu_to_bf16(x.data(), norm_w.data(), x_bf16.data(), N, D, cfg_.norm_eps, threads);

        if (!read_tensor_bf16_raw(pfx + "attention.wq.weight", static_cast<uint64_t>(D) * D, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), q_buf.data(), N, D, D, false);

        if (!read_tensor_bf16_raw(pfx + "attention.wk.weight", static_cast<uint64_t>(D) * D, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), k_buf.data(), N, D, D, false);

        if (!read_tensor_bf16_raw(pfx + "attention.wv.weight", static_cast<uint64_t>(D) * D, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), v_buf.data(), N, D, D, false);

        // Apply interleaved 2D RoPE on Q/K and pack K/V into head-major [H, N, HD].
        parallel_for_range(N, threads, [&](uint32_t p0, uint32_t p1) {
            for (uint32_t p = p0; p < p1; ++p) {
                const float* ct = cos_tab.data() + static_cast<size_t>(p) * half_hd;
                const float* st = sin_tab.data() + static_cast<size_t>(p) * half_hd;
                for (uint32_t h = 0; h < H; ++h) {
                    float* qp = q_buf.data() + static_cast<size_t>(p) * D + static_cast<size_t>(h) * HD;
                    const float* kp = k_buf.data() + static_cast<size_t>(p) * D + static_cast<size_t>(h) * HD;
                    const float* vp = v_buf.data() + static_cast<size_t>(p) * D + static_cast<size_t>(h) * HD;
                    float* kh_dst = kh.data() + (static_cast<size_t>(h) * N + p) * HD;
                    float* vh_dst = vh.data() + (static_cast<size_t>(h) * N + p) * HD;
                    for (uint32_t j = 0; j < half_hd; ++j) {
                        const float c = ct[j], s = st[j];
                        const float q0 = qp[2u * j], q1 = qp[2u * j + 1u];
                        qp[2u * j] = q0 * c - q1 * s;
                        qp[2u * j + 1u] = q0 * s + q1 * c;
                        const float k0 = kp[2u * j], k1 = kp[2u * j + 1u];
                        kh_dst[2u * j] = k0 * c - k1 * s;
                        kh_dst[2u * j + 1u] = k0 * s + k1 * c;
                    }
                    std::memcpy(vh_dst, vp, static_cast<size_t>(HD) * sizeof(float));
                }
            }
        });

        // Bidirectional self-attention across (head, query_row).
        parallel_for_range(H, threads, [&](uint32_t h0, uint32_t h1) {
            std::vector<float> scores(N);
            std::vector<float> acc(HD);
            for (uint32_t h = h0; h < h1; ++h) {
                const float* kh_h = kh.data() + static_cast<size_t>(h) * N * HD;
                const float* vh_h = vh.data() + static_cast<size_t>(h) * N * HD;
                for (uint32_t qi = 0; qi < N; ++qi) {
                    const float* qrow = q_buf.data() + static_cast<size_t>(qi) * D + static_cast<size_t>(h) * HD;
                    float mmax = -1e38f;
                    for (uint32_t ki = 0; ki < N; ++ki) {
                        const float sc = dot_f32_fast(qrow, kh_h + static_cast<size_t>(ki) * HD, HD) * attn_scale;
                        scores[ki] = sc;
                        if (sc > mmax) mmax = sc;
                    }
                    float sum = 0.0f;
                    for (uint32_t ki = 0; ki < N; ++ki) {
                        const float d = scores[ki] - mmax;
                        const float e = (d > -20.0f) ? std::exp(d) : 0.0f;
                        scores[ki] = e;
                        sum += e;
                    }
                    const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    for (uint32_t ki = 0; ki < N; ++ki) {
                        const float w = scores[ki] * inv_sum;
                        if (w > 0.0f) {
                            axpy_f32_fast(acc.data(), vh_h + static_cast<size_t>(ki) * HD, w, HD);
                        }
                    }
                    std::memcpy(attn_out.data() + static_cast<size_t>(qi) * D + static_cast<size_t>(h) * HD,
                                acc.data(), static_cast<size_t>(HD) * sizeof(float));
                }
            }
        });

        f32_to_bf16_cpu(attn_out.data(), x_bf16.data(), static_cast<size_t>(N) * D, threads);
        if (!read_tensor_bf16_raw(pfx + "attention.wo.weight", static_cast<uint64_t>(D) * D, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), x.data(), N, D, D, true);

        // FFN (RMSNorm -> SwiGLU w1/w3 -> w2 + residual)
        if (!read_tensor_bf16_raw(pfx + "ffn_norm.weight", D, norm_w.data(), advise_dontneed, err)) {
            return false;
        }
        rmsnorm_cpu_to_bf16(x.data(), norm_w.data(), x_bf16.data(), N, D, cfg_.norm_eps, threads);

        if (!read_tensor_bf16_raw(pfx + "feed_forward.w1.weight", static_cast<uint64_t>(F) * D, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), gate_buf.data(), N, F, D, false);

        if (!read_tensor_bf16_raw(pfx + "feed_forward.w3.weight", static_cast<uint64_t>(F) * D, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), up_buf.data(), N, F, D, false);

        parallel_for_range(N, threads, [&](uint32_t r0, uint32_t r1) {
            for (uint32_t r = r0; r < r1; ++r) {
                const float* gr = gate_buf.data() + static_cast<size_t>(r) * F;
                const float* ur = up_buf.data() + static_cast<size_t>(r) * F;
                uint16_t* dst = x_bf16.data() + static_cast<size_t>(r) * F;
                for (uint32_t c = 0; c < F; ++c) {
                    const float g = gr[c];
                    const float act = (g / (1.0f + std::exp(-g))) * ur[c];
                    dst[c] = f32_to_bf16_scalar(act);
                }
            }
        });

        if (!read_tensor_bf16_raw(pfx + "feed_forward.w2.weight", static_cast<uint64_t>(D) * F, w_buf.data(),
                                  advise_dontneed, err)) {
            return false;
        }
        gemm_bf16(x_bf16.data(), w_buf.data(), x.data(), N, D, F, true);
    }

    // Release transformer scratch before projector.
    q_buf.clear(); q_buf.shrink_to_fit();
    k_buf.clear(); k_buf.shrink_to_fit();
    v_buf.clear(); v_buf.shrink_to_fit();
    kh.clear(); kh.shrink_to_fit();
    vh.clear(); vh.shrink_to_fit();
    attn_out.clear(); attn_out.shrink_to_fit();
    gate_buf.clear(); gate_buf.shrink_to_fit();
    up_buf.clear(); up_buf.shrink_to_fit();

    // 4. Optional pre_mm_projector_norm
    if (cfg_.pre_mm_projector_norm && archive_.find("pre_mm_projector_norm.weight") != nullptr) {
        if (!read_tensor_bf16_raw("pre_mm_projector_norm.weight", D, norm_w.data(), advise_dontneed, err)) {
            return false;
        }
        rmsnorm_cpu_inplace_f32(x.data(), norm_w.data(), N, D, cfg_.norm_eps, threads);
    }

    // 5. PatchMerger (2x2 spatial unfold in [D, S, S] channel-first order -> merging_layer)
    const uint32_t S = cfg_.spatial_merge_size;
    const uint32_t mw = img.grid.merged_w();
    const uint32_t unfold_cols = cfg_.merge_input_dim();
    std::vector<uint16_t> unfold_bf16(static_cast<size_t>(M) * unfold_cols);
    parallel_for_range(M, threads, [&](uint32_t mp0, uint32_t mp1) {
        for (uint32_t mp = mp0; mp < mp1; ++mp) {
            const uint32_t my = mp / mw;
            const uint32_t mx = mp - my * mw;
            uint16_t* dst = unfold_bf16.data() + static_cast<size_t>(mp) * unfold_cols;
            for (uint32_t c = 0; c < D; ++c) {
                for (uint32_t kh_i = 0; kh_i < S; ++kh_i) {
                    for (uint32_t kw_i = 0; kw_i < S; ++kw_i) {
                        const uint32_t iy = my * S + kh_i;
                        const uint32_t ix = mx * S + kw_i;
                        dst[(c * S + kh_i) * S + kw_i] =
                            f32_to_bf16_scalar(x[static_cast<size_t>(iy * gw + ix) * D + c]);
                    }
                }
            }
        }
    });

    std::vector<float> merged(static_cast<size_t>(M) * D);
    if (!read_tensor_bf16_raw("patch_merger.merging_layer.weight", static_cast<uint64_t>(D) * unfold_cols,
                              w_buf.data(), advise_dontneed, err)) {
        return false;
    }
    gemm_bf16(unfold_bf16.data(), w_buf.data(), merged.data(), M, D, unfold_cols, false);

    // 6. VisionLanguageAdapter (w_in -> GELU(tanh) -> w_out)
    std::vector<uint16_t> proj_bf16(static_cast<size_t>(M) * std::max(D, TD));
    f32_to_bf16_cpu(merged.data(), proj_bf16.data(), static_cast<size_t>(M) * D, threads);

    std::vector<float> proj(static_cast<size_t>(M) * TD);
    if (!read_tensor_bf16_raw("vision_language_adapter.w_in.weight", static_cast<uint64_t>(TD) * D,
                              w_buf.data(), advise_dontneed, err)) {
        return false;
    }
    gemm_bf16(proj_bf16.data(), w_buf.data(), proj.data(), M, TD, D, false);

    parallel_for_range(M, threads, [&](uint32_t r0, uint32_t r1) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        for (uint32_t r = r0; r < r1; ++r) {
            const float* pr = proj.data() + static_cast<size_t>(r) * TD;
            uint16_t* dst = proj_bf16.data() + static_cast<size_t>(r) * TD;
            for (uint32_t c = 0; c < TD; ++c) {
                const float v = pr[c];
                const float y = cfg_.gelu_tanh_approximate
                                    ? 0.5f * v * (1.0f + std::tanh(kSqrt2OverPi * (v + 0.044715f * v * v * v)))
                                    : 0.5f * v * (1.0f + std::erf(v * 0.7071067811865475f));
                dst[c] = f32_to_bf16_scalar(y);
            }
        }
    });

    if (!read_tensor_bf16_raw("vision_language_adapter.w_out.weight", static_cast<uint64_t>(TD) * TD,
                              w_buf.data(), advise_dontneed, err)) {
        return false;
    }
    gemm_bf16(proj_bf16.data(), w_buf.data(), proj.data(), M, TD, TD, false);

    out.grid = img.grid;
    out.hash_lo = img.hash_lo;
    out.hash_hi = img.hash_hi;
    out.embeddings_bf16.resize(static_cast<size_t>(M) * TD);
    f32_to_bf16_cpu(proj.data(), out.embeddings_bf16.data(), static_cast<size_t>(M) * TD, threads);
    return true;
}

bool PixtralVisionEncoder::encode_image_gpu(const PixtralPreprocessedImage& img,
                                            PixtralEncodedImage& out,
                                            ::extensa::ops::BlasContext* blas,
                                            void* stream,
                                            void* copy_stream,
                                            uint8_t* borrowed_vram,
                                            uint64_t borrowed_vram_bytes,
                                            std::string& err,
                                            uint8_t* external_host_ring,
                                            uint64_t external_host_ring_bytes) {
    if (!is_available() || !blas || !borrowed_vram) {
        err = "Pixtral GPU vision encoder requires initialized archive, BlasContext, and borrowed VRAM";
        return false;
    }
    const uint32_t N = img.grid.num_patches();
    const uint32_t gh = img.grid.patch_h;
    const uint32_t gw = img.grid.patch_w;
    const uint32_t D = cfg_.hidden_size;
    const uint32_t F = cfg_.intermediate_size;
    const uint32_t TD = cfg_.text_hidden_size;
    const uint32_t H = cfg_.num_attention_heads;
    const uint32_t HD = cfg_.head_dim;
    const uint32_t pdim = cfg_.patch_dim();
    const uint32_t M = img.grid.merged_tokens();
    const uint32_t unfold_cols = cfg_.merge_input_dim();
    void* xfer_stream = copy_stream ? copy_stream : stream;

    const uint64_t need_bytes = estimate_gpu_workspace_bytes(N);
    if (borrowed_vram_bytes < need_bytes) {
        err = "insufficient borrowed VRAM for Pixtral GPU encode (need " +
              std::to_string(need_bytes >> 20) + " MiB, got " +
              std::to_string(borrowed_vram_bytes >> 20) + " MiB)";
        return false;
    }

    const uint64_t max_w_elems = std::max<uint64_t>({static_cast<uint64_t>(F) * D,
                                                     static_cast<uint64_t>(D) * unfold_cols,
                                                     static_cast<uint64_t>(TD) * TD,
                                                     static_cast<uint64_t>(D) * pdim});
    const bool has_pre_mm_norm =
        cfg_.pre_mm_projector_norm && archive_.find("pre_mm_projector_norm.weight") != nullptr;
    const uint32_t num_norms = 1u + 2u * cfg_.num_hidden_layers + (has_pre_mm_norm ? 1u : 0u);

    GpuBumpAllocator bump{borrowed_vram, borrowed_vram_bytes, 0u};
    uint16_t* w_dev[2] = {
        bump.alloc<uint16_t>(max_w_elems, err),
        bump.alloc<uint16_t>(max_w_elems, err),
    };
    uint16_t* all_norms_dev = bump.alloc<uint16_t>(static_cast<uint64_t>(num_norms) * D, err);
    float* x_dev = bump.alloc<float>(static_cast<uint64_t>(N) * D, err);
    uint16_t* x_norm_dev = bump.alloc<uint16_t>(static_cast<uint64_t>(N) * D, err);
    if (!w_dev[0] || !w_dev[1] || !all_norms_dev || !x_dev || !x_norm_dev) return false;

    const uint64_t scratch_base_off = align_up_256(bump.off);
    const uint64_t avail_scratch = borrowed_vram_bytes - scratch_base_off;
    const uint32_t qkv_tile = std::min<uint32_t>(N, 1024u);
    const uint32_t mlp_tile = std::min<uint32_t>(N, 1024u);
    const uint64_t full_act_need = align_up_256(static_cast<uint64_t>(N) * F * 2ull) +
                                   2ull * align_up_256(static_cast<uint64_t>(mlp_tile) * F * 4ull) +
                                   align_up_256(static_cast<uint64_t>(mlp_tile) * D * 4ull);
    const bool use_full_act = (full_act_need <= avail_scratch);

    // Choose the widest attn_bq (up to 512) that fits inside existing borrowed scratch (0 extra VRAM slots).
    uint32_t attn_bq = std::min<uint32_t>(N, 128u);
    for (uint32_t cand : {512u, 384u, 256u}) {
        const uint32_t bq = std::min<uint32_t>(N, cand);
        const uint64_t need =
            3ull * align_up_256(static_cast<uint64_t>(N) * D * 2ull) +
            align_up_256(static_cast<uint64_t>(qkv_tile) * D * 4ull) +
            align_up_256(static_cast<uint64_t>(bq) * N * 4ull) +
            align_up_256(static_cast<uint64_t>(bq) * N * 2ull) +
            align_up_256(static_cast<uint64_t>(bq) * HD * 4ull) +
            align_up_256(static_cast<uint64_t>(N) * D * 2ull);
        if (need <= avail_scratch) {
            attn_bq = bq;
            break;
        }
    }

    auto resolve_bf16_tensor = [&](const std::string& name, uint64_t expected_elems, const TensorInfo*& out_t) -> bool {
        const TensorInfo* t = archive_.find(name);
        if (!t) {
            err = "missing Pixtral vision tensor: " + name;
            return false;
        }
        if (t->dtype != DType::BF16) {
            err = "Pixtral vision tensor " + name + " has dtype " + dtype_name(t->dtype) + " (expected BF16)";
            return false;
        }
        if (static_cast<uint64_t>(t->numel()) != expected_elems) {
            err = "Pixtral vision tensor " + name + " has " + std::to_string(t->numel()) +
                  " elems, expected " + std::to_string(expected_elems);
            return false;
        }
        out_t = t;
        return true;
    };

    // 0. Batch-read ALL tiny RMSNorm weights (~250 KiB total) upfront in 1 parallel O_DIRECT pass + 1 H2D copy.
    std::vector<uint16_t> h_all_norms(static_cast<size_t>(num_norms) * D);
    {
        std::vector<std::vector<SafeTensorsCopySpan>> by_shard(archive_.shards().size());
        uint32_t ni = 0u;
        auto add_norm = [&](const std::string& name) -> bool {
            const TensorInfo* t = nullptr;
            if (!resolve_bf16_tensor(name, D, t)) return false;
            by_shard[t->shard_index].push_back(SafeTensorsCopySpan{
                t->file_offset, t->nbytes, reinterpret_cast<uint8_t*>(h_all_norms.data() + static_cast<size_t>(ni) * D)});
            ++ni;
            return true;
        };
        if (!add_norm("vision_encoder.ln_pre.weight")) return false;
        for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
            const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            if (!add_norm(pfx + "attention_norm.weight") || !add_norm(pfx + "ffn_norm.weight")) return false;
        }
        if (has_pre_mm_norm && !add_norm("pre_mm_projector_norm.weight")) return false;
        for (uint32_t si = 0u; si < static_cast<uint32_t>(by_shard.size()); ++si) {
            if (!by_shard[si].empty() &&
                !archive_.read_spans_parallel(si, /*allow_direct=*/true, by_shard[si], 2u, err)) {
                return false;
            }
        }
        if (!cuda_copy_h2d_async(all_norms_dev, h_all_norms.data(),
                                 h_all_norms.size() * sizeof(uint16_t), stream, err)) {
            return false;
        }
    }
    auto norm_ptr = [&](uint32_t idx) -> const uint16_t* {
        return all_norms_dev + static_cast<size_t>(idx) * D;
    };
    const uint32_t pre_mm_norm_idx = 1u + 2u * cfg_.num_hidden_layers;

    // Build ordered heavy-weight stream queue for async O_DIRECT prefetch + copy_stream H2D overlap.
    struct HeavyJob {
        const TensorInfo* ti{nullptr};
        uint64_t bytes{0};
    };
    std::vector<HeavyJob> heavy_jobs;
    heavy_jobs.reserve(4u + 7u * cfg_.num_hidden_layers);
    auto push_heavy = [&](const std::string& name, uint64_t expected_elems) -> bool {
        const TensorInfo* t = nullptr;
        if (!resolve_bf16_tensor(name, expected_elems, t)) return false;
        heavy_jobs.push_back(HeavyJob{t, expected_elems * sizeof(uint16_t)});
        return true;
    };
    if (!push_heavy("vision_encoder.patch_conv.weight", static_cast<uint64_t>(D) * pdim)) return false;
    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        if (!push_heavy(pfx + "attention.wq.weight", static_cast<uint64_t>(D) * D) ||
            !push_heavy(pfx + "attention.wk.weight", static_cast<uint64_t>(D) * D) ||
            !push_heavy(pfx + "attention.wv.weight", static_cast<uint64_t>(D) * D) ||
            !push_heavy(pfx + "attention.wo.weight", static_cast<uint64_t>(D) * D)) {
            return false;
        }
        if (use_full_act) {
            if (!push_heavy(pfx + "feed_forward.w1.weight", static_cast<uint64_t>(F) * D) ||
                !push_heavy(pfx + "feed_forward.w3.weight", static_cast<uint64_t>(F) * D) ||
                !push_heavy(pfx + "feed_forward.w2.weight", static_cast<uint64_t>(D) * F)) {
                return false;
            }
        } else {
            for (uint32_t r0 = 0; r0 < N; r0 += mlp_tile) {
                if (!push_heavy(pfx + "feed_forward.w1.weight", static_cast<uint64_t>(F) * D) ||
                    !push_heavy(pfx + "feed_forward.w3.weight", static_cast<uint64_t>(F) * D) ||
                    !push_heavy(pfx + "feed_forward.w2.weight", static_cast<uint64_t>(D) * F)) {
                    return false;
                }
            }
        }
    }
    if (!push_heavy("patch_merger.merging_layer.weight", static_cast<uint64_t>(D) * unfold_cols) ||
        !push_heavy("vision_language_adapter.w_in.weight", static_cast<uint64_t>(TD) * D) ||
        !push_heavy("vision_language_adapter.w_out.weight", static_cast<uint64_t>(TD) * TD)) {
        return false;
    }

    // Prefer caller-supplied pre-allocated pinned staging ring (e.g. engine bulk_compact_stage_,
    // 204 MiB -> 0 B runtime cudaHostAlloc, 0.0 ms compaction stall even at 18 GiB RSS!).
    // Standalone fallback caches a compaction-safe 64 MiB ring (2 x 32 MiB max_w_aligned) instead
    // of 224 MiB so non-engine callers never trigger Linux memory compaction under high RSS.
    auto align_up_4096 = [](uint64_t n) -> uint64_t { return (n + 4095ull) & ~4095ull; };
    const uint64_t max_w_aligned = align_up_4096(max_w_elems * 2ull);
    const uint64_t min_ring = max_w_aligned;
    const uint64_t want_ring = std::max<uint64_t>(64ull << 20, 2ull * max_w_aligned);

    uint8_t* ring_base = nullptr;
    uint64_t ring_cap = 0ull;
    if (external_host_ring != nullptr &&
        (reinterpret_cast<uintptr_t>(external_host_ring) & 4095ull) == 0ull &&
        external_host_ring_bytes >= min_ring) {
        ring_base = external_host_ring;
        ring_cap = external_host_ring_bytes & ~4095ull;
    } else {
        if (!gpu_host_ring_ || gpu_host_ring_->bytes < min_ring) {
            auto ring = std::make_unique<GpuHostRing>();
            std::string pin_err;
            if (ring->pinned.init(want_ring, /*gpu_mapped=*/false, pin_err)) {
                ring->base = ring->pinned.host_base();
                ring->bytes = want_ring;
            } else if (ring->pinned.init(min_ring, /*gpu_mapped=*/false, pin_err)) {
                ring->base = ring->pinned.host_base();
                ring->bytes = min_ring;
            } else {
                ring->fallback.resize(static_cast<size_t>(min_ring));
                ring->base = ring->fallback.data();
                ring->bytes = min_ring;
            }
            gpu_host_ring_ = std::move(ring);
        }
        ring_base = gpu_host_ring_->base;
        ring_cap = gpu_host_ring_->bytes;
    }

    // CUDA events for zero-sync GPU compute <-> copy_stream H2D <-> host-ring handoff.
    constexpr size_t kHostEvents = 16u;
    void* h2d_done[2] = {nullptr, nullptr};
    void* gemm_done[2] = {nullptr, nullptr};
    void* host_h2d_done[kHostEvents]{};
    bool gemm_pending[2] = {false, false};

    std::vector<uint16_t*> job_host_ptr(heavy_jobs.size(), nullptr);
    std::vector<uint64_t> job_virt_end(heavy_jobs.size(), 0ull);

    std::mutex ring_mu;
    std::condition_variable ring_cv;
    size_t produced = 0u;
    size_t consumed = 0u;
    uint64_t write_head = 0ull;
    uint64_t read_tail = 0ull;
    bool io_abort = false;
    bool io_failed = false;
    std::string io_err;
    std::thread io_thread;

    struct PipelineCleanup {
        std::mutex& mu;
        std::condition_variable& cv;
        bool& abort_flag;
        std::thread& thr;
        void* compute_s;
        void* copy_s;
        void** h2d_ev;
        void** gemm_ev;
        void** host_ev;
        size_t n_host;
        ~PipelineCleanup() {
            {
                std::lock_guard<std::mutex> lk(mu);
                abort_flag = true;
            }
            cv.notify_all();
            if (thr.joinable()) thr.join();
            std::string ign;
            if (copy_s) (void) cuda_stream_sync(copy_s, ign);
            if (compute_s && compute_s != copy_s) (void) cuda_stream_sync(compute_s, ign);
            for (int i = 0; i < 2; ++i) {
                if (h2d_ev[i]) cuda_event_destroy(h2d_ev[i]);
                if (gemm_ev[i]) cuda_event_destroy(gemm_ev[i]);
            }
            for (size_t i = 0; i < n_host; ++i) {
                if (host_ev[i]) cuda_event_destroy(host_ev[i]);
            }
        }
    } cleanup{ring_mu, ring_cv, io_abort, io_thread, stream, xfer_stream,
              h2d_done, gemm_done, host_h2d_done, kHostEvents};

    for (int i = 0; i < 2; ++i) {
        if (!cuda_event_create_disable_timing(h2d_done[i], err) ||
            !cuda_event_create_disable_timing(gemm_done[i], err)) {
            return false;
        }
    }
    for (size_t i = 0; i < kHostEvents; ++i) {
        if (!cuda_event_create_disable_timing(host_h2d_done[i], err)) {
            return false;
        }
    }

    // Background producer: batches up to 7 consecutive same-shard weights (one full 104 MiB Vision
    // transformer layer!) into a single 6-thread persistent O_DIRECT read_spans_parallel() call
    // straight into the 4K-aligned pinned ring (32 calls total vs 214, ~3.2-5.1 GiB/s, 0 page cache).
    const uint32_t io_threads = 6u;
    io_thread = std::thread([&]() {
        size_t idx = 0u;
        std::vector<SafeTensorsCopySpan> spans;
        spans.reserve(7u);
        while (idx < heavy_jobs.size()) {
            const uint64_t need0 = align_up_4096(heavy_jobs[idx].bytes);
            uint64_t cur_wh = 0ull;
            uint64_t cur_rt = 0ull;
            {
                std::unique_lock<std::mutex> lk(ring_mu);
                ring_cv.wait(lk, [&]() {
                    if (io_abort) return true;
                    if (produced == consumed) return true;
                    const uint64_t phys = write_head % ring_cap;
                    const uint64_t pad = (phys + need0 > ring_cap) ? (ring_cap - phys) : 0ull;
                    return (write_head - read_tail) + pad + need0 <= ring_cap;
                });
                if (io_abort) return;
                if (produced == consumed) {
                    write_head = 0ull;
                    read_tail = 0ull;
                }
                cur_wh = write_head;
                cur_rt = read_tail;
            }

            const uint32_t shard0 = heavy_jobs[idx].ti->shard_index;
            // Launch patch_conv (job 0) solo for minimal TTFT, then batch up to 7 same-shard weights
            // capped to half the ring (<= 64 MiB) so producer stays 2-3 batches ahead of copy_stream
            // with full 6-thread O_DIRECT throughput and zero ring-wraparound stalls.
            const size_t max_batch = (idx == 0u) ? 1u : std::min<size_t>(7u, heavy_jobs.size() - idx);
            const uint64_t max_batch_bytes =
                std::max<uint64_t>(max_w_aligned, std::min<uint64_t>(64ull << 20, ring_cap / 2ull));
            spans.clear();
            size_t batch_n = 0u;
            uint64_t batch_bytes = 0ull;
            while (batch_n < max_batch) {
                const auto& j = heavy_jobs[idx + batch_n];
                if (j.ti->shard_index != shard0) break;
                const uint64_t aligned = align_up_4096(j.bytes);
                const uint64_t phys = cur_wh % ring_cap;
                const uint64_t pad = (phys + aligned > ring_cap) ? (ring_cap - phys) : 0ull;
                if ((cur_wh - cur_rt) + pad + aligned > ring_cap) break;
                if (batch_n > 0u && batch_bytes + aligned > max_batch_bytes) break;
                const uint64_t dst_off = (cur_wh + pad) % ring_cap;
                uint8_t* dst_ptr = ring_base + dst_off;
                cur_wh += pad + aligned;
                job_host_ptr[idx + batch_n] = reinterpret_cast<uint16_t*>(dst_ptr);
                job_virt_end[idx + batch_n] = cur_wh;
                spans.push_back(SafeTensorsCopySpan{j.ti->file_offset, j.bytes, dst_ptr});
                batch_bytes += aligned;
                ++batch_n;
            }
            std::string lerr;
            if (!archive_.read_spans_parallel(shard0, /*allow_direct=*/true, spans, io_threads, lerr)) {
                std::lock_guard<std::mutex> lk(ring_mu);
                io_failed = true;
                io_err = std::move(lerr);
                ring_cv.notify_all();
                return;
            }
            idx += batch_n;
            {
                std::lock_guard<std::mutex> lk(ring_mu);
                write_head = cur_wh;
                produced = idx;
            }
            ring_cv.notify_all();
        }
    });

    size_t queued = 0u;
    size_t retired = 0u;
    auto retire_completed_host_slots = [&](bool force_one) -> bool {
        while (retired < queued) {
            const size_t r = retired % kHostEvents;
            if (!force_one && !cuda_event_query_ready(host_h2d_done[r])) break;
            if (force_one && !cuda_event_sync(host_h2d_done[r], err)) return false;
            const uint64_t done_virt_end = job_virt_end[retired];
            ++retired;
            {
                std::lock_guard<std::mutex> lk(ring_mu);
                consumed = retired;
                read_tail = (consumed == produced) ? write_head : done_virt_end;
            }
            ring_cv.notify_all();
            if (force_one) break;
        }
        return true;
    };

    auto stage_next_weight = [&]() -> bool {
        if (queued >= heavy_jobs.size()) return true;
        if (!retire_completed_host_slots(false)) return false;
        while (queued - retired >= kHostEvents) {
            if (!retire_completed_host_slots(true)) return false;
        }
        while (true) {
            {
                std::unique_lock<std::mutex> lk(ring_mu);
                if (io_failed) {
                    err = io_err.empty() ? "Pixtral vision weight prefetch failed" : io_err;
                    return false;
                }
                if (produced > queued) break;
                if (retired == queued) {
                    // All queued host slots are retired (consumed == produced), guaranteeing
                    // the producer has full ring_cap >= max_w_aligned to make progress.
                    ring_cv.wait(lk, [&]() { return io_failed || produced > queued; });
                    if (io_failed) {
                        err = io_err.empty() ? "Pixtral vision weight prefetch failed" : io_err;
                        return false;
                    }
                    break;
                }
            }
            // Producer may be waiting for ring bytes: retire one in-flight H2D slot cleanly.
            if (!retire_completed_host_slots(/*force_one=*/true)) return false;
        }
        const size_t dev_s = queued & 1u;
        const size_t host_ev_s = queued % kHostEvents;
        if (gemm_pending[dev_s]) {
            if (!cuda_stream_wait_event(xfer_stream, gemm_done[dev_s], err)) return false;
            gemm_pending[dev_s] = false;
        }
        if (!cuda_copy_h2d_async(w_dev[dev_s], job_host_ptr[queued], heavy_jobs[queued].bytes, xfer_stream, err) ||
            !cuda_event_record(h2d_done[dev_s], xfer_stream, err) ||
            !cuda_event_record(host_h2d_done[host_ev_s], xfer_stream, err)) {
            return false;
        }
        ++queued;
        return true;
    };

    auto acquire_weight = [&](size_t job_idx, uint16_t*& out_dev_ptr, bool prefetch_next = true) -> bool {
        while (queued <= job_idx) {
            if (!stage_next_weight()) return false;
        }
        const size_t dev_s = job_idx & 1u;
        if (!cuda_stream_wait_event(stream, h2d_done[dev_s], err)) return false;
        out_dev_ptr = w_dev[dev_s];
        // Opportunistically kick off H2D for job_idx + 1 into the OTHER device slot if free.
        if (prefetch_next && queued == job_idx + 1u && queued < heavy_jobs.size()) {
            if (!stage_next_weight()) return false;
        }
        return true;
    };

    auto release_weight = [&](size_t job_idx, bool kick_next = true) -> bool {
        const size_t dev_s = job_idx & 1u;
        if (!cuda_event_record(gemm_done[dev_s], stream, err)) return false;
        gemm_pending[dev_s] = true;
        if (!retire_completed_host_slots(false)) return false;
        if (kick_next && queued < heavy_jobs.size() && (queued - job_idx) <= 2u && (queued & 1u) == dev_s) {
            if (!stage_next_weight()) return false;
        }
        return true;
    };

    size_t cur_job = 0u;

    // 1. Patch convolution
    {
        GpuBumpAllocator sb{borrowed_vram, borrowed_vram_bytes, scratch_base_off};
        uint16_t* patches_bf16_dev = sb.alloc<uint16_t>(static_cast<uint64_t>(N) * pdim, err);
        if (!patches_bf16_dev) return false;
        std::vector<uint16_t> patches_bf16(static_cast<size_t>(N) * pdim);
        f32_to_bf16_cpu(img.patches.data(), patches_bf16.data(), patches_bf16.size(), 1u);
        if (!cuda_copy_h2d_async(patches_bf16_dev, patches_bf16.data(),
                                 patches_bf16.size() * sizeof(uint16_t), stream, err) ||
            !cuda_stream_sync(stream, err)) {
            return false;
        }
        uint16_t* w_patch = nullptr;
        const size_t j_patch = cur_job++;
        if (!acquire_weight(j_patch, w_patch)) return false;
        if (!blas->gemm_bf16_raw(w_patch, patches_bf16_dev, x_dev, N, D, pdim, stream, err)) return false;
        if (!release_weight(j_patch)) return false;
    }

    // 2. Pre-layer RMSNorm
    if (!vision_ops::rmsnorm_bf16w_inplace_f32(x_dev, norm_ptr(0u), N, D, cfg_.norm_eps, stream, err)) {
        return false;
    }

    // Allocate shared Attention and MLP scratch slices (non-overlapping in time on `stream`).
    GpuBumpAllocator attn_alloc{borrowed_vram, borrowed_vram_bytes, scratch_base_off};
    uint16_t* q_h_dev = attn_alloc.alloc<uint16_t>(static_cast<uint64_t>(N) * D, err);
    uint16_t* k_h_dev = attn_alloc.alloc<uint16_t>(static_cast<uint64_t>(N) * D, err);
    uint16_t* v_ht_dev = attn_alloc.alloc<uint16_t>(static_cast<uint64_t>(N) * D, err);
    float* qkv_tile_dev = attn_alloc.alloc<float>(static_cast<uint64_t>(qkv_tile) * D, err);
    float* scores_dev = attn_alloc.alloc<float>(static_cast<uint64_t>(attn_bq) * N, err);
    uint16_t* probs_dev = attn_alloc.alloc<uint16_t>(static_cast<uint64_t>(attn_bq) * N, err);
    float* head_out_dev = attn_alloc.alloc<float>(static_cast<uint64_t>(attn_bq) * HD, err);
    uint16_t* attn_out_bf16_dev = attn_alloc.alloc<uint16_t>(static_cast<uint64_t>(N) * D, err);
    if (!q_h_dev || !k_h_dev || !v_ht_dev || !qkv_tile_dev || !scores_dev || !probs_dev ||
        !head_out_dev || !attn_out_bf16_dev) {
        return false;
    }

    GpuBumpAllocator mlp_alloc{borrowed_vram, borrowed_vram_bytes, scratch_base_off};
    float* gate_dev = mlp_alloc.alloc<float>(static_cast<uint64_t>(mlp_tile) * F, err);
    float* up_dev = mlp_alloc.alloc<float>(static_cast<uint64_t>(mlp_tile) * F, err);
    uint16_t* act_bf16_dev = mlp_alloc.alloc<uint16_t>(static_cast<uint64_t>(mlp_tile) * F, err);
    float* mlp_out_dev = mlp_alloc.alloc<float>(static_cast<uint64_t>(mlp_tile) * D, err);
    if (!gate_dev || !up_dev || !act_bf16_dev || !mlp_out_dev) return false;

    uint16_t* full_act_bf16 = nullptr;
    float* t_gate = nullptr;
    float* t_up = nullptr;
    float* t_out = nullptr;
    if (use_full_act) {
        GpuBumpAllocator ffn_alloc{borrowed_vram, borrowed_vram_bytes, scratch_base_off};
        full_act_bf16 = ffn_alloc.alloc<uint16_t>(static_cast<uint64_t>(N) * F, err);
        t_gate = ffn_alloc.alloc<float>(static_cast<uint64_t>(mlp_tile) * F, err);
        t_up = ffn_alloc.alloc<float>(static_cast<uint64_t>(mlp_tile) * F, err);
        t_out = ffn_alloc.alloc<float>(static_cast<uint64_t>(mlp_tile) * D, err);
        if (!full_act_bf16 || !t_gate || !t_up || !t_out) return false;
    }

    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(HD));
    const float rope_theta = static_cast<float>(cfg_.rope_theta);

    // 3. 30 Transformer blocks (0 stream syncs inside the loop — full O_DIRECT + H2D + GPU overlap!)
    for (uint32_t layer = 0; layer < cfg_.num_hidden_layers; ++layer) {
        const uint32_t attn_norm_idx = 1u + 2u * layer;
        const uint32_t ffn_norm_idx = attn_norm_idx + 1u;
        if (!vision_ops::rmsnorm_bf16w_to_bf16(x_dev, norm_ptr(attn_norm_idx), x_norm_dev, N, D,
                                               cfg_.norm_eps, stream, err)) {
            return false;
        }

        // Q projection + 2D RoPE + head pack
        uint16_t* wq = nullptr;
        const size_t j_wq = cur_job++;
        if (!acquire_weight(j_wq, wq)) return false;
        for (uint32_t r0 = 0; r0 < N; r0 += qkv_tile) {
            const uint32_t rc = std::min(qkv_tile, N - r0);
            if (!blas->gemm_bf16_raw(wq, x_norm_dev + static_cast<size_t>(r0) * D, qkv_tile_dev,
                                     rc, D, D, stream, err) ||
                !vision_ops::apply_rope_2d_pack_q_bf16(qkv_tile_dev, q_h_dev, r0, rc, N, gw,
                                                       H, HD, rope_theta, inv_sqrt_d, stream, err)) {
                return false;
            }
        }
        if (!release_weight(j_wq)) return false;

        // K projection + 2D RoPE + head pack
        uint16_t* wk = nullptr;
        const size_t j_wk = cur_job++;
        if (!acquire_weight(j_wk, wk)) return false;
        for (uint32_t r0 = 0; r0 < N; r0 += qkv_tile) {
            const uint32_t rc = std::min(qkv_tile, N - r0);
            if (!blas->gemm_bf16_raw(wk, x_norm_dev + static_cast<size_t>(r0) * D, qkv_tile_dev,
                                     rc, D, D, stream, err) ||
                !vision_ops::apply_rope_2d_pack_k_bf16(qkv_tile_dev, k_h_dev, r0, rc, N, gw,
                                                       H, HD, rope_theta, stream, err)) {
                return false;
            }
        }
        if (!release_weight(j_wk)) return false;

        // V projection + head transposed pack [H, HD, N]
        uint16_t* wv = nullptr;
        const size_t j_wv = cur_job++;
        if (!acquire_weight(j_wv, wv)) return false;
        for (uint32_t r0 = 0; r0 < N; r0 += qkv_tile) {
            const uint32_t rc = std::min(qkv_tile, N - r0);
            if (!blas->gemm_bf16_raw(wv, x_norm_dev + static_cast<size_t>(r0) * D, qkv_tile_dev,
                                     rc, D, D, stream, err) ||
                !vision_ops::pack_v_head_transposed_bf16(qkv_tile_dev, v_ht_dev, r0, rc, N,
                                                         H, HD, stream, err)) {
                return false;
            }
        }
        if (!release_weight(j_wv)) return false;

        // Bidirectional self-attention via BF16 TC tiled GEMM per head (wo H2D already running on copy_stream!).
        for (uint32_t h = 0; h < H; ++h) {
            const uint16_t* q_h = q_h_dev + static_cast<size_t>(h) * N * HD;
            const uint16_t* k_h = k_h_dev + static_cast<size_t>(h) * N * HD;
            const uint16_t* v_ht = v_ht_dev + static_cast<size_t>(h) * HD * N;
            for (uint32_t q0 = 0; q0 < N; q0 += attn_bq) {
                const uint32_t bq = std::min(attn_bq, N - q0);
                if (!blas->gemm_bf16_raw(k_h, q_h + static_cast<size_t>(q0) * HD, scores_dev,
                                         bq, N, HD, stream, err) ||
                    !vision_ops::softmax_rows_f32_to_bf16(scores_dev, probs_dev, bq, N, stream, err) ||
                    !blas->gemm_bf16_raw(v_ht, probs_dev, head_out_dev, bq, HD, N, stream, err) ||
                    !vision_ops::scatter_head_out_bf16(head_out_dev, attn_out_bf16_dev, q0, bq, h, H, HD,
                                                       stream, err)) {
                    return false;
                }
            }
        }

        // Output projection wo + residual add
        uint16_t* wo = nullptr;
        const size_t j_wo = cur_job++;
        if (!acquire_weight(j_wo, wo)) return false;
        for (uint32_t r0 = 0; r0 < N; r0 += qkv_tile) {
            const uint32_t rc = std::min(qkv_tile, N - r0);
            if (!blas->gemm_bf16_raw(wo, attn_out_bf16_dev + static_cast<size_t>(r0) * D, qkv_tile_dev,
                                     rc, D, D, stream, err) ||
                !vision_ops::add_residual_f32(x_dev + static_cast<size_t>(r0) * D, qkv_tile_dev,
                                              static_cast<uint64_t>(rc) * D, stream, err)) {
                return false;
            }
        }
        if (!release_weight(j_wo)) return false;

        // FFN RMSNorm + SwiGLU
        if (!vision_ops::rmsnorm_bf16w_to_bf16(x_dev, norm_ptr(ffn_norm_idx), x_norm_dev, N, D,
                                               cfg_.norm_eps, stream, err)) {
            return false;
        }

        if (use_full_act) {
            // Hold w1 (slot a) and w3 (slot b) simultaneously so multi-tile N > 1024 reads each weight ONCE.
            // Do NOT prefetch j_w2 until w1 finishes its last tile (otherwise slot a would be overwritten!).
            uint16_t* w1 = nullptr;
            uint16_t* w3 = nullptr;
            uint16_t* w2 = nullptr;
            const size_t j_w1 = cur_job++;
            const size_t j_w3 = cur_job++;
            if (!acquire_weight(j_w1, w1, /*prefetch_next=*/true)) return false;
            if (!acquire_weight(j_w3, w3, /*prefetch_next=*/false)) return false;

            for (uint32_t r0 = 0; r0 < N; r0 += mlp_tile) {
                const uint32_t rc = std::min(mlp_tile, N - r0);
                const bool is_last_tile = (r0 + mlp_tile >= N);
                if (!blas->gemm_bf16_raw(w1, x_norm_dev + static_cast<size_t>(r0) * D, t_gate,
                                         rc, F, D, stream, err)) {
                    return false;
                }
                if (is_last_tile) {
                    // Release w1's device slot immediately so copy_stream starts DMAing w2 during w3+swiglu!
                    if (!release_weight(j_w1, /*kick_next=*/true)) return false;
                }
                if (!blas->gemm_bf16_raw(w3, x_norm_dev + static_cast<size_t>(r0) * D, t_up,
                                         rc, F, D, stream, err) ||
                    !vision_ops::swiglu_f32_to_bf16(t_gate, t_up, full_act_bf16 + static_cast<size_t>(r0) * F,
                                                    static_cast<uint64_t>(rc) * F, stream, err)) {
                    return false;
                }
            }
            if (!release_weight(j_w3, /*kick_next=*/true)) return false;

            const size_t j_w2 = cur_job++;
            if (!acquire_weight(j_w2, w2)) return false;
            for (uint32_t r0 = 0; r0 < N; r0 += mlp_tile) {
                const uint32_t rc = std::min(mlp_tile, N - r0);
                if (!blas->gemm_bf16_raw(w2, full_act_bf16 + static_cast<size_t>(r0) * F, t_out,
                                         rc, D, F, stream, err) ||
                    !vision_ops::add_residual_f32(x_dev + static_cast<size_t>(r0) * D, t_out,
                                                  static_cast<uint64_t>(rc) * D, stream, err)) {
                    return false;
                }
            }
            if (!release_weight(j_w2)) return false;
        } else {
            for (uint32_t r0 = 0; r0 < N; r0 += mlp_tile) {
                const uint32_t rc = std::min(mlp_tile, N - r0);
                uint16_t* w1 = nullptr;
                uint16_t* w3 = nullptr;
                uint16_t* w2 = nullptr;
                const size_t j_w1 = cur_job++;
                const size_t j_w3 = cur_job++;
                if (!acquire_weight(j_w1, w1, /*prefetch_next=*/true) ||
                    !acquire_weight(j_w3, w3, /*prefetch_next=*/false)) {
                    return false;
                }
                if (!blas->gemm_bf16_raw(w1, x_norm_dev + static_cast<size_t>(r0) * D, gate_dev,
                                         rc, F, D, stream, err) ||
                    !release_weight(j_w1, /*kick_next=*/true) ||
                    !blas->gemm_bf16_raw(w3, x_norm_dev + static_cast<size_t>(r0) * D, up_dev,
                                         rc, F, D, stream, err) ||
                    !vision_ops::swiglu_f32_to_bf16(gate_dev, up_dev, act_bf16_dev,
                                                    static_cast<uint64_t>(rc) * F, stream, err) ||
                    !release_weight(j_w3, /*kick_next=*/true)) {
                    return false;
                }
                const size_t j_w2 = cur_job++;
                if (!acquire_weight(j_w2, w2) ||
                    !blas->gemm_bf16_raw(w2, act_bf16_dev, mlp_out_dev, rc, D, F, stream, err) ||
                    !vision_ops::add_residual_f32(x_dev + static_cast<size_t>(r0) * D, mlp_out_dev,
                                                  static_cast<uint64_t>(rc) * D, stream, err) ||
                    !release_weight(j_w2)) {
                    return false;
                }
            }
        }
    }

    // 4. Optional pre_mm_projector_norm
    if (has_pre_mm_norm) {
        if (!vision_ops::rmsnorm_bf16w_inplace_f32(x_dev, norm_ptr(pre_mm_norm_idx), N, D,
                                                   cfg_.norm_eps, stream, err)) {
            return false;
        }
    }

    // 5. PatchMerger + VisionLanguageAdapter
    GpuBumpAllocator proj_alloc{borrowed_vram, borrowed_vram_bytes, scratch_base_off};
    uint16_t* unfold_dev = proj_alloc.alloc<uint16_t>(static_cast<uint64_t>(M) * unfold_cols, err);
    float* merged_f32_dev = proj_alloc.alloc<float>(static_cast<uint64_t>(M) * D, err);
    uint16_t* merged_bf16_dev = proj_alloc.alloc<uint16_t>(static_cast<uint64_t>(M) * D, err);
    float* proj_f32_dev = proj_alloc.alloc<float>(static_cast<uint64_t>(M) * TD, err);
    uint16_t* proj_bf16_dev = proj_alloc.alloc<uint16_t>(static_cast<uint64_t>(M) * TD, err);
    if (!unfold_dev || !merged_f32_dev || !merged_bf16_dev || !proj_f32_dev || !proj_bf16_dev) return false;

    uint16_t* w_merge = nullptr;
    const size_t j_merge = cur_job++;
    if (!vision_ops::patch_merge_unfold_bf16(x_dev, unfold_dev, gh, gw, cfg_.spatial_merge_size, D, stream, err) ||
        !acquire_weight(j_merge, w_merge) ||
        !blas->gemm_bf16_raw(w_merge, unfold_dev, merged_f32_dev, M, D, unfold_cols, stream, err) ||
        !release_weight(j_merge) ||
        !vision_ops::f32_to_bf16_vec(merged_f32_dev, merged_bf16_dev, static_cast<uint64_t>(M) * D, stream, err)) {
        return false;
    }

    uint16_t* w_in = nullptr;
    const size_t j_in = cur_job++;
    if (!acquire_weight(j_in, w_in) ||
        !blas->gemm_bf16_raw(w_in, merged_bf16_dev, proj_f32_dev, M, TD, D, stream, err) ||
        !release_weight(j_in) ||
        !vision_ops::gelu_tanh_f32_to_bf16(proj_f32_dev, proj_bf16_dev, static_cast<uint64_t>(M) * TD, stream, err)) {
        return false;
    }

    uint16_t* w_out = nullptr;
    const size_t j_out = cur_job++;
    if (!acquire_weight(j_out, w_out, /*prefetch_next=*/false) ||
        !blas->gemm_bf16_raw_to_bf16(w_out, proj_bf16_dev, reinterpret_cast<uint16_t*>(proj_f32_dev),
                                     M, TD, TD, stream, err) ||
        !release_weight(j_out, /*kick_next=*/false) ||
        !cuda_stream_sync(stream, err)) {
        return false;
    }

    out.grid = img.grid;
    out.hash_lo = img.hash_lo;
    out.hash_hi = img.hash_hi;
    out.embeddings_bf16.resize(static_cast<size_t>(M) * TD);
    if (!cuda_copy_d2h(out.embeddings_bf16.data(), proj_f32_dev,
                       out.embeddings_bf16.size() * sizeof(uint16_t), err)) {
        return false;
    }
    return true;
}

// ============================================================================
// Mistral5Engine Vision, Cache-Clear & Guardrail Hooks (Zero edits to engine_prefill/decode/init!)
// ============================================================================

bool Mistral5Engine::init_vision(const std::string& model_dir, std::string& err) {
    if (!vision_) {
        vision_ = std::make_unique<PixtralVisionEncoder>();
    }
    bool ok = false;
    if (vision_index_cached_ && model_dir == model_dir_) {
        ok = vision_->init_preindexed(model_dir, cfg_.dim, cached_vision_shards_, cached_vision_tensors_, err);
    } else {
        ok = vision_->init(model_dir, cfg_.dim, err);
    }
    if (!ok) {
        vision_.reset();
        return false;
    }
    return true;
}

bool Mistral5Engine::has_vision() const noexcept {
    return vision_ && vision_->is_available();
}

PixtralVisionStats Mistral5Engine::vision_stats() const {
    if (!vision_) return PixtralVisionStats{};
    return vision_->stats();
}

bool Mistral5Engine::clear_prefix_cache(bool clear_disk, std::string* err) {
    if (vision_) {
        vision_->cache().clear();
    }
    if (cache_adapter_active_) {
        return cache_adapter_.clear(clear_disk, err);
    }
    return true;
}

bool Mistral5Engine::apply_guardrails_pressure(const GuardrailDecision& gd, std::string& err) {
    if (gd.flush_radix_to_disk && cache_adapter_active_) {
        uint32_t flushed = 0u;
        if (!cache_adapter_.flush_for_idle_sleep(err, &flushed)) {
            return false;
        }
    }
    if (gd.drop_non_root_radix && cache_adapter_active_) {
        (void) cache_adapter_.clear(/*clear_disk=*/false);
    }
    if (gd.trim_vision_lru_to_one && vision_) {
        vision_->cache().trim_to(1u);
    }
    return true;
}

bool Mistral5Engine::prefill_multimodal_cached(const std::vector<int32_t>& prompt_ids,
                                               const std::vector<RgbImage>& images,
                                               std::vector<int32_t>& out_expanded_ids,
                                               uint32_t& out_cached_tokens,
                                               std::string& err,
                                               uint32_t sys_prefix_hint,
                                               CancelCheck cancel,
                                               bool* out_cancelled) {
    out_cached_tokens = 0u;
    if (out_cancelled) *out_cancelled = false;
    if (engine_state_ == EngineState::Uninitialized) {
        err = "Mistral5Engine is not initialized";
        return false;
    }
    if (!has_vision()) {
        err = "Mistral 5 vision encoder is not available for this checkpoint";
        return false;
    }
    if (cancel.is_cancelled()) {
        if (out_cancelled) *out_cancelled = true;
        err = "multimodal prefill cancelled";
        return false;
    }

    // 1. Preprocess images and expand Tekken [IMG]/[IMG_BREAK]/[IMG_END] + ImageSpanKeys.
    std::vector<PixtralPreprocessedImage> prep(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
        if (!preprocess_pixtral_image(images[i], vision_->config(), prep[i], err)) {
            return false;
        }
    }
    out_expanded_ids = prompt_ids;
    std::vector<ImageSpanKey> image_spans;
    if (!expand_pixtral_image_tokens(out_expanded_ids, prep, vision_->config(), image_spans, err)) {
        return false;
    }
    if (out_expanded_ids.empty() || out_expanded_ids.size() > max_ctx()) {
        err = "prompt exceeds context length after Pixtral image expansion";
        return false;
    }

    // A Root system-prefix checkpoint is only valid strictly before the first image span
    // (pure text, unexpanded coordinates == expanded coordinates, empty image_spans).
    size_t first_vision_idx = out_expanded_ids.size();
    for (const auto& sp : image_spans) {
        first_vision_idx = std::min<size_t>(first_vision_idx, static_cast<size_t>(sp.start_pos));
    }
    if (sys_prefix_hint > first_vision_idx) {
        sys_prefix_hint = 0u;
    }

    // If a prior turn left live GPU/KV state dirty (error or mid-prefill cancel),
    // wipe live state & invalidate live KV epoch BEFORE prefix lookup so we never
    // match ExactLive, rewind on corrupted live KV, or materialize dirty state.
    if (engine_state_ == EngineState::Dirty) {
        if (!reset(err)) return false;
    }

    MutationGuard mut_guard(engine_state_);

    // 2. Radix / live prefix lookup with ImageSpanKey validation (matching prefill_cached state refresh).
    uint32_t prefix_len = 0u;
    live_lcp_ = -1;
    radix_lcp_ = -1;
    if (cache_adapter_active_) {
        cache_adapter_.note_live_history(history_);
        kit::PrefixLookupResult lres{};
        if (!cache_adapter_.lookup_and_restore(out_expanded_ids, /*allow_exact=*/false, lres, err, image_spans, true)) {
            return false;
        }
        prefix_len = lres.matched_tokens;
        if (lres.mode == kit::PrefixCacheHitMode::ExactLive) {
            live_lcp_ = static_cast<int32_t>(prefix_len);
        } else {
            history_.assign(out_expanded_ids.begin(), out_expanded_ids.begin() + prefix_len);
            logits_valid_ = false;
            lookup_drafter_.clear();
            shadow_sam_.reset();
            sam_skip_greedy_.reset();
            sam_skip_stoch_.reset();
            adaptive_.reset();
            mtp_anchor_cached_ = false;
            if (mtp_hot_quant_active_) {
                mtp_kv_ring_len_ = 0u;
                mtp_kv_ring_base_pos_ = prefix_len;
            } else if (plan_.mtp_enabled && !kv_pager_.mtp_enabled() &&
                       (lres.mode == kit::PrefixCacheHitMode::RadixRam ||
                        lres.mode == kit::PrefixCacheHitMode::RadixNvme)) {
                if ((mtp_.kv.contiguous &&
                     !cuda_memset_zero_async(mtp_.kv.contiguous, sizeof(kernels::DsaBf16KvRow) * max_ctx(), stream_,
                                              err)) ||
                    (mtp_.index.contiguous &&
                     !cuda_memset_zero_async(mtp_.index.contiguous, sizeof(kernels::DsaIdxKRow) * max_ctx(), stream_,
                                              err))) {
                    return false;
                }
            }
            if (dflash2_active_ && dflash2_) {
                dflash2_->reset_supplement();
                if (!history_.empty()) {
                    dflash2_->add_supplement_tokens(history_.data(), static_cast<uint32_t>(history_.size()));
                }
            }
            if (lres.mode == kit::PrefixCacheHitMode::TurnAnchorRewind ||
                lres.mode == kit::PrefixCacheHitMode::RadixRam ||
                lres.mode == kit::PrefixCacheHitMode::RadixNvme) {
                radix_lcp_ = static_cast<int32_t>(prefix_len);
            }
            if (kv_pager_active_) {
                for (size_t j = 0; j < blocks_.size(); ++j) {
                    if (cfg_.blocks[j].mixer == SublayerKind::Dsa) {
                        const uint32_t di = cfg_.blocks[j].dsa_index;
                        blocks_[j].kv = kv_pager_.main_kv_view(di);
                        blocks_[j].index = kv_pager_.main_idx_view(di);
                    }
                }
                if (kv_pager_.mtp_enabled()) {
                    mtp_.kv = kv_pager_.mtp_kv_view();
                    mtp_.index = kv_pager_.mtp_idx_view();
                }
            }
        }
    } else {
        if (!reset(err)) return false;
    }

    out_cached_tokens = prefix_len;
    if (prefix_len >= out_expanded_ids.size()) {
        mut_guard.commit();
        return true;
    }

    // 2b. Split and prefill pure-text system prefix BEFORE multimodal suffix so the Root
    //     checkpoint captures exact GDP/KV state at pos == sys_prefix_hint with empty image_spans
    //     (reusable by both future text and multimodal turns, never storing future post-image state).
    uint32_t start = prefix_len;
    if (cache_adapter_active_ && sys_prefix_hint >= 8u && sys_prefix_hint > start &&
        sys_prefix_hint < out_expanded_ids.size()) {
        if (!prefill_tokens(std::span<const int32_t>(out_expanded_ids).subspan(start, sys_prefix_hint - start),
                            err, cancel, out_cancelled)) {
            return false;
        }
        cache_adapter_.note_live_history(history_);
        if (!cache_adapter_.capture_checkpoint(history_, CheckpointPinRole::Root, err)) {
            return false;
        }
        start = sys_prefix_hint;
    }

    // 3. Determine which images intersect the uncached suffix [start, out_expanded_ids.size()).
    std::vector<PixtralEncodedImage> encoded(images.size());
    std::vector<bool> need_img(images.size(), false);
    for (size_t i = 0; i < image_spans.size(); ++i) {
        const uint32_t span_end = image_spans[i].start_pos + image_spans[i].token_count;
        if (span_end > start) {
            need_img[i] = true;
        }
    }

    const GuardrailSnapshot gsnap = global_guardrail_monitor().sample();
    const uint32_t pinned_count = static_cast<uint32_t>(
        std::count(pinned_slot_.begin(), pinned_slot_.end(), uint8_t{1u}));
    const uint32_t active_slots = three_tier_compact_ ? tier_mgr_.active_vram_slots() : active_expert_slots();
    const uint32_t unpinned_slots = (active_slots > pinned_count) ? (active_slots - pinned_count) : 0u;
    uint32_t max_borrow_slots = unpinned_slots;
    if (!three_tier_compact_ && !cold_index_.empty()) {
        max_borrow_slots = lender_.has_host_parking()
                               ? std::min<uint32_t>(unpinned_slots, lender_.host_parking_capacity())
                               : 0u;
    }
    const bool ram_backed_restore = three_tier_compact_ || !host_ram_experts_disabled();

    // 4. Encode any uncached images (8-entry 64 MiB LRU -> Path 2 Borrowed-VRAM GPU -> Path 1 Zero-VRAM CPU).
    for (size_t i = 0; i < images.size(); ++i) {
        if (!need_img[i]) continue;
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "multimodal prefill cancelled";
            return false;
        }
        if (vision_->cache().lookup(prep[i].hash_lo, prep[i].hash_hi, encoded[i])) {
            vision_->record_cache_hit();
            continue;
        }

        const uint64_t ws_bytes = vision_->estimate_gpu_workspace_bytes(prep[i].grid.num_patches());
        const uint32_t need_slots =
            layout_.slot_bytes > 0u
                ? static_cast<uint32_t>((ws_bytes + layout_.slot_bytes - 1ull) / layout_.slot_bytes)
                : 0u;
        const VisionDeviceMode dev =
            vision_->select_device(max_borrow_slots, ram_backed_restore, gsnap.decision, need_slots);

        const auto t0 = std::chrono::steady_clock::now();
        bool ok = false;
        if (dev == VisionDeviceMode::Gpu && need_slots > 0u && need_slots <= max_borrow_slots) {
            if (three_tier_compact_) {
                // Flush any pending deferred bulk refill before borrowing unpinned prefix slots.
                if (pending_post_ingest_refill_ || tier_mgr_.vacated_vram_count() > 0u) {
                    if (!finish_3tier_bulk_refill(err)) return false;
                }
                if (!cuda_stream_sync(stream_, err) || !cuda_stream_sync(moe_aux_stream_, err) ||
                    !cuda_stream_sync(copy_stream_, err) || !cuda_stream_sync(evict_stream_, err)) {
                    return false;
                }
                const uint32_t vacated = tier_mgr_.vacate_vram_prefix(need_slots, /*vacate_drop=*/true);
                if (vacated > 0u) {
                    uint8_t* borrow_base = cache_.base() + static_cast<uint64_t>(pinned_count) * layout_.slot_bytes;
                    uint8_t* borrow_end = borrow_base + static_cast<uint64_t>(vacated) * layout_.slot_bytes;
                    for (size_t id = 0; id < slots_.size(); ++id) {
                        if (slots_[id] >= borrow_base && slots_[id] < borrow_end) slots_[id] = nullptr;
                    }
                    slots_dirty_ = true;

                    // RAII RAM-only restore (max_ssd = 0 -> 4-7 ms, 0 SSD stall, never clobbers prefill_prompt_hits_!).
                    // Runs on BOTH full vacation AND partial vacation (< need_slots) so zero slots ever leak empty.
                    auto restore_3tier = [&]() {
                        std::string rerr;
                        (void) cuda_stream_sync(stream_, rerr);
                        (void) cuda_stream_sync(copy_stream_, rerr);
                        std::vector<uint32_t> empty_hits;
                        std::vector<extensa::kit::PostIngestRefillItem> plan;
                        tier_mgr_.plan_post_ingest_refill(empty_hits, /*max_ssd=*/0u, plan);
                        uint8_t* stage_base = bulk_compact_stage_.host_base();
                        const uint32_t stage_cap = stage_base ? kBulkStage : 1u;
                        if (!stage_base) {
                            if (promo_expand_buf_.size() < layout_.slot_bytes) promo_expand_buf_.resize(layout_.slot_bytes);
                            stage_base = promo_expand_buf_.data();
                        }
                        std::vector<uint8_t> expanded(stage_cap, 0u);
                        for (size_t off = 0; off < plan.size(); off += stage_cap) {
                            const size_t batch_n = std::min<size_t>(stage_cap, plan.size() - off);
                            std::fill_n(expanded.data(), batch_n, uint8_t{0u});
                            cold_reader_.parallel_for(static_cast<uint32_t>(batch_n), [&](uint32_t k) {
                                const auto& item = plan[off + k];
                                if (!item.from_ram) return;
                                uint8_t* dst_host = stage_base + static_cast<size_t>(k) * layout_.slot_bytes;
                                if (tier_mgr_.ram_arena().expand_to_canonical(item.ram_handle, dst_host,
                                                                              layout_.slot_bytes)) {
                                    expanded[k] = 1u;
                                }
                            });
                            size_t copied = 0;
                            for (size_t k = 0; k < batch_n; ++k) {
                                if (!expanded[k]) continue;
                                const auto& item = plan[off + k];
                                uint8_t* dst_host = stage_base + k * layout_.slot_bytes;
                                uint8_t* dst_vram = cache_.base() + static_cast<uint64_t>(item.vram_slot) * layout_.slot_bytes;
                                if (!cuda_copy_h2d_async(dst_vram, dst_host, layout_.slot_bytes, copy_stream_, rerr)) {
                                    break;
                                }
                                copied = k + 1u;
                            }
                            if (copied > 0u && cuda_stream_sync(copy_stream_, rerr)) {
                                for (size_t k = 0; k < copied; ++k) {
                                    if (!expanded[k]) continue;
                                    const auto& item = plan[off + k];
                                    uint8_t* dst_vram =
                                        cache_.base() + static_cast<uint64_t>(item.vram_slot) * layout_.slot_bytes;
                                    if (tier_mgr_.commit_post_ingest_refill(item) && item.gid < slots_.size()) {
                                        slots_[item.gid] = dst_vram;
                                    }
                                }
                            }
                        }
                        tier_mgr_.finish_post_ingest_refill();
                        slots_dirty_ = true;
                    };
                    struct Guard {
                        decltype(restore_3tier)& fn;
                        ~Guard() { fn(); }
                    } restore_guard{restore_3tier};

                    if (vacated >= need_slots) {
                        // Reuse already-allocated idle `bulk_compact_stage_` (204 MiB pinned) as the
                        // Vision host ring -> 0 B runtime cudaHostAlloc (0 ms stall even at 18 GiB RSS!).
                        // All streams were synced above and `encode_image_gpu()` joins its I/O thread
                        // and syncs streams before returning (strictly before `restore_3tier()`).
                        uint8_t* ext_ring = bulk_compact_stage_.is_pinned() ? bulk_compact_stage_.host_base() : nullptr;
                        const uint64_t ext_ring_bytes = ext_ring ? bulk_compact_stage_.capacity() : 0ull;
                        ok = vision_->encode_image_gpu(prep[i], encoded[i], &blas_, stream_, copy_stream_,
                                                       borrow_base, static_cast<uint64_t>(vacated) * layout_.slot_bytes,
                                                       err, ext_ring, ext_ring_bytes);
                    }
                } else {
                    tier_mgr_.finish_post_ingest_refill();
                }
            } else {
                if (lend_slots(need_slots, err)) {
                    struct Guard {
                        Mistral5Engine* eng;
                        ~Guard() {
                            std::string rerr;
                            (void) eng->reclaim_slots(rerr);
                        }
                    } restore_guard{this};
                    ok = vision_->encode_image_gpu(prep[i], encoded[i], &blas_, stream_, copy_stream_,
                                                   lender_.lent_base(),
                                                   static_cast<uint64_t>(need_slots) * layout_.slot_bytes, err);
                }
            }
            if (ok) {
                const double ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
                vision_->record_encode("gpu", ms);
            }
        }

        if (!ok) {
            // Log why GPU Path 2 was skipped or failed before falling back to Path 1 Zero-VRAM CPU.
            if (dev != VisionDeviceMode::Gpu) {
                std::fprintf(stderr,
                             "[vision] Path 2 GPU skipped (unpinned=%u borrow_cap=%u need=%u ram_restore=%d vram_borrow_ok=%d); using CPU\n",
                             unpinned_slots, max_borrow_slots, need_slots, ram_backed_restore ? 1 : 0,
                             gsnap.decision.allow_gpu_vision_borrow ? 1 : 0);
            } else {
                std::fprintf(stderr, "[vision] Path 2 GPU failed (%s); falling back to CPU\n",
                             err.empty() ? "insufficient borrowed slots" : err.c_str());
            }
            err.clear();
            const auto t_cpu = std::chrono::steady_clock::now();
            if (!vision_->encode_image_cpu(prep[i], encoded[i], gsnap.decision.recommended_cpu_threads, err)) {
                return false;
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t_cpu)
                                  .count();
            vision_->record_encode("cpu", ms);
        }

        vision_->cache().insert(encoded[i]);
    }

    // 5. Build position -> (image_idx, embedding_row) lookup for [IMG] tokens in the uncached suffix.
    struct ImgEmbRef {
        uint32_t img_idx{0};
        uint32_t emb_row{0};
    };
    const uint32_t total_len = static_cast<uint32_t>(out_expanded_ids.size());
    std::unordered_map<uint32_t, ImgEmbRef> img_pos_map;
    const int32_t img_tok = vision_->config().image_token_id;
    for (size_t i = 0; i < image_spans.size(); ++i) {
        if (!need_img[i]) continue;
        uint32_t row = 0u;
        const uint32_t s0 = image_spans[i].start_pos;
        const uint32_t s1 = s0 + image_spans[i].token_count;
        for (uint32_t pos = s0; pos < s1; ++pos) {
            if (out_expanded_ids[pos] == img_tok) {
                if (pos >= start) {
                    img_pos_map[pos] = ImgEmbRef{static_cast<uint32_t>(i), row};
                }
                ++row;
            }
        }
    }

    // 6. Sync dev_slots_ on GPU after any borrowed-VRAM restore and run uncached suffix:
    //    Demand-allocate KV/Indexer pages BEFORE any bulk vacation (matching prefill_tokens()),
    //    then use 3-tier bulk_experts() (run_bulk) for suffixes > kBulkMinTokens (e.g. 560x560 =
    //    449 tok runs 448 tok in 1 single GPU bulk pass -> ~1-2 s instead of ~38 s!), leaving the
    //    final 1 token for the regular path so device_logits_ / logits_valid_ are populated cleanly.
    if (!upload_slots(err)) return false;

    const uint32_t d = cfg_.dim;
    uint32_t pos = start;
    if (pos < total_len && !ensure_kv_pages_for(total_len, err)) return false;

    bool ran_bulk = false;
    struct BulkFailGuard {
        Mistral5Engine* self;
        bool* ran_bulk;
        bool armed{true};
        ~BulkFailGuard() {
            if (armed && *ran_bulk && self->three_tier_compact_) {
                std::string rerr;
                self->tier_mgr_.set_refill_ssd_cap_override(0u);
                (void)self->finish_3tier_bulk_refill(rerr);
            }
        }
    } bulk_fail_guard{this, &ran_bulk, true};

    uint32_t step_chunk = std::max<uint32_t>(1u, chunk_);
    if (dflash2_active_ && dflash2_) {
        step_chunk = std::min<uint32_t>(step_chunk, extensa::kit::DFlash2Drafter::kMaxTapBatch);
    }

    // Last complete image-span boundary strictly before total_len so pre-tail TurnAnchor capture
    // never straddles an incomplete image span and never silently skips capture on straddle.
    auto last_complete_boundary_before = [&](uint32_t limit) -> uint32_t {
        uint32_t b = limit;
        for (;;) {
            bool moved = false;
            for (const auto& sp : image_spans) {
                const uint64_t sp_end = static_cast<uint64_t>(sp.start_pos) + sp.token_count;
                if (sp.start_pos < b && static_cast<uint64_t>(b) < sp_end) {
                    b = sp.start_pos;
                    moved = true;
                    break;
                }
            }
            if (!moved) break;
        }
        return b;
    };
    const uint32_t pre_tail_target = (total_len > 1u) ? last_complete_boundary_before(total_len - 1u) : 0u;
    bool pre_tail_captured = false;
    auto try_capture_pre_tail_anchor = [&]() {
        if (pre_tail_captured || !cache_adapter_active_ || history_.empty() || history_.size() >= total_len) {
            return;
        }
        std::vector<ImageSpanKey> pre_tail_spans;
        for (const auto& sp : image_spans) {
            const uint64_t sp_end = static_cast<uint64_t>(sp.start_pos) + sp.token_count;
            if (sp_end <= history_.size()) {
                pre_tail_spans.push_back(sp);
            } else if (sp.start_pos < history_.size()) {
                return;  // Mid-image boundary; wait for a complete span boundary.
            }
        }
        cache_adapter_.note_live_history(history_);
        std::string anchor_err;
        if (!cache_adapter_.capture_turn_anchor(history_, anchor_err, pre_tail_spans)) {
            std::fprintf(stderr, "[vision] warning: pre-tail TurnAnchor capture failed (%s)\n",
                         anchor_err.c_str());
        }
        pre_tail_captured = true;
    };

    auto run_mm_chunk = [&](uint32_t n) -> bool {
        if (n == 0u) return true;
        if (cancel.is_cancelled()) {
            if (out_cancelled) *out_cancelled = true;
            err = "multimodal prefill cancelled";
            return false;
        }
        if (!ensure_kv_pages_for(static_cast<uint32_t>(history_.size()) + n, err) ||
            !upload_slots(err)) {
            return false;
        }

        ++decode_round_id_;
        if (three_tier_compact_) {
            tier_mgr_.begin_round(decode_round_id_);
            round_ssd_misses_ = 0u;
        }

        for (uint32_t j = 0; j < n; ++j) {
            const uint32_t gpos = pos + j;
            uint16_t* dst = input_.data() + static_cast<size_t>(j) * d;
            if (auto it = img_pos_map.find(gpos); it != img_pos_map.end()) {
                const auto& enc = encoded[it->second.img_idx];
                const uint16_t* src = enc.embeddings_bf16.data() + static_cast<size_t>(it->second.emb_row) * d;
                std::memcpy(dst, src, static_cast<size_t>(d) * sizeof(uint16_t));
            } else {
                if (!fetch_embed_row(out_expanded_ids[gpos], dst, err)) return false;
            }
        }

        logits_valid_ = false;
        // Sync stream_ after H2D copy so input_ is never overwritten on the next chunk while DMA is in flight.
        if (!cuda_copy_h2d_async(emb_, input_.data(), 2ull * n * d, stream_, err) ||
            !cuda_stream_sync(stream_, err) ||
            !kernels::wide_res_init(emb_, h_, d, n, stream_, err)) {
            return false;
        }

        if (!blocks_.empty()) {
            const auto& b0 = blocks_[0];
            const bool moe0 = (cfg_.blocks[0].ffn == FfnKind::Moe);
            const bool emit_q8 = !bulk_n_ && x_q8_buf_ && route_x_q8_buf_ && extensa::ops::q6_dp4a_enabled() &&
                                 (n == 1u || (verifying_ && n <= 8u));
            const bool rht0 = x_rht_ && !bulk_n_ &&
                              (b0.qkv_gate.rht128 || b0.wq.rht128 || b0.wk.rht128 || b0.wv.rht128);
            kernels::WideWriteDualReadParams p{};
            p.H_bf16 = h_;
            p.read1_logits = b0.mix.read;
            p.gamma1 = b0.mix.norm;
            p.eps1 = cfg_.norm_eps;
            p.out1_f32 = x_;
            if (rht0) p.out1_rht128_f32 = x_rht_;
            if (emit_q8) {
                auto xq = extensa::ops::q8_1_vec_from_buf(x_q8_buf_, n, d, false);
                p.out1_q8 = xq.q;
                p.out1_q8_sc = xq.sc;
            }
            if (moe0) {
                p.read2_logits = b0.shortcut;
                p.gamma2 = b0.pre_norm;
                p.eps2 = cfg_.norm_eps;
                p.out2_f32 = route_x_;
                if (route_x_rht_ && !bulk_n_ && b0.down.rht128) p.out2_rht128_f32 = route_x_rht_;
                if (emit_q8) {
                    auto rq = extensa::ops::q8_1_vec_from_buf(route_x_q8_buf_, n, d, false);
                    p.out2_q8 = rq.q;
                    p.out2_q8_sc = rq.sc;
                }
            }
            p.dim = d;
            p.batch = n;
            if (!kernels::wide_write_dual_read_rmsnorm(p, stream_, err)) {
                return false;
            }
        }

        for (size_t b = 0; b < blocks_.size(); ++b) {
            if (!run_block(b, n, err) || !serve_routes(0, false, err)) {
                abort_routes();
                return false;
            }
        }

        // Compute readout / final norm / logits on the last chunk so sample_next() works immediately.
        const bool is_last_chunk = (pos + n == total_len);
        const std::span<const int32_t> chunk_span(out_expanded_ids.data() + pos, n);
        if (mtp_active() || dflash2_active_) {
            if (!kernels::wide_res_read_rmsnorm(h_, readout_, final_norm_, nullptr, trunk_, d, n,
                                                cfg_.norm_eps, stream_, err)) {
                abort_routes();
                return false;
            }
            if (dflash2_active_ && !record_dflash2_final_tap(trunk_, n, err)) {
                abort_routes();
                return false;
            }
            if (dflash2_active_ && dflash2_) {
                if (n <= extensa::kit::DFlash2Drafter::kMaxTapBatch &&
                    !dflash2_->defer_commit(n, current_pos(), stream_, err)) {
                    abort_routes();
                    return false;
                }
                if (is_last_chunk && !linear(head_, trunk_ + static_cast<size_t>(n - 1u) * d,
                                             device_logits_, 1u, err)) {
                    abort_routes();
                    return false;
                }
            } else if (mtp_active()) {
                if (!catchup(chunk_span, err) ||
                    (is_last_chunk && !linear(head_, last_hidden_, device_logits_, 1u, err))) {
                    abort_routes();
                    return false;
                }
            }
        } else if (is_last_chunk) {
            if (!kernels::wide_res_read_rmsnorm(h_ + 3ull * d * (n - 1u), readout_, final_norm_, nullptr,
                                                x_, d, 1u, cfg_.norm_eps, stream_, err) ||
                !linear(head_, x_, device_logits_, 1u, err)) {
                abort_routes();
                return false;
            }
        }
        if (!serve_routes(0, true, err)) {
            abort_routes();
            return false;
        }
        if (dflash2_active_ && dflash2_) {
            dflash2_->add_supplement_tokens(chunk_span.data(), n);
        }

        history_.insert(history_.end(), out_expanded_ids.begin() + pos, out_expanded_ids.begin() + pos + n);
        stats_.tokens_processed += n;
        logits_valid_ = is_last_chunk;
        pos += n;
        return true;
    };

    auto advance_non_bulk_to = [&](uint32_t target_pos) -> bool {
        while (pos < target_pos) {
            const uint32_t n = std::min<uint32_t>(step_chunk, target_pos - pos);
            if (!run_mm_chunk(n)) return false;
        }
        return true;
    };

    if (pre_tail_target > 0u && pos == pre_tail_target) {
        try_capture_pre_tail_anchor();
    }

    if (total_len - pos > kBulkMinTokens) {
        uint32_t eff_bulk_max = bulk_max_;
        if (eff_bulk_max && three_tier_compact_) {
            const uint32_t cur_pinned = static_cast<uint32_t>(
                std::count(pinned_slot_.begin(), pinned_slot_.end(), uint8_t{1u}));
            const uint32_t cur_active = tier_mgr_.active_vram_slots();
            const uint32_t cur_avail = cur_active > cur_pinned ? (cur_active - cur_pinned) : 0u;
            while (eff_bulk_max >= kBulkMinTokens && bulk_slots(eff_bulk_max) > cur_avail) {
                eff_bulk_max >>= 1;
            }
            if (eff_bulk_max < kBulkMinTokens) eff_bulk_max = 0u;
        }
        if (eff_bulk_max >= kBulkMinTokens) {
            struct MmBulkCtx {
                uint32_t base_pos;
                uint32_t dim;
                const std::unordered_map<uint32_t, ImgEmbRef>* pos_map;
                const std::vector<PixtralEncodedImage>* enc;
            };
            while (total_len - pos > kBulkMinTokens) {
                uint32_t bn = std::min<uint32_t>(eff_bulk_max, total_len - pos - 1u);
                if (!pre_tail_captured && cache_adapter_active_ &&
                    pre_tail_target > pos && pre_tail_target < total_len - 1u &&
                    pos + bn > pre_tail_target) {
                    const uint32_t dist = pre_tail_target - pos;
                    if (dist < kBulkMinTokens) {
                        if (ran_bulk && !upload_slots(err)) return false;
                        if (!advance_non_bulk_to(pre_tail_target)) return false;
                        try_capture_pre_tail_anchor();
                        continue;
                    }
                    bn = dist;
                }
                if (bn % bulk_dense_rows() == 1u) --bn;
                if (bn < kBulkMinTokens) {
                    if (!pre_tail_captured && cache_adapter_active_ &&
                        pre_tail_target > pos && pre_tail_target < total_len - 1u) {
                        if (ran_bulk && !upload_slots(err)) return false;
                        if (!advance_non_bulk_to(pre_tail_target)) return false;
                        try_capture_pre_tail_anchor();
                        continue;
                    }
                    break;
                }
                MmBulkCtx ctx{pos, d, &img_pos_map, &encoded};
                BulkEmbedOverride ov{};
                ov.ctx = &ctx;
                ov.get_row = [](void* raw_ctx, uint32_t rel_idx) -> const uint16_t* {
                    const auto* c = static_cast<const MmBulkCtx*>(raw_ctx);
                    if (auto it = c->pos_map->find(c->base_pos + rel_idx); it != c->pos_map->end()) {
                        const auto& e = (*c->enc)[it->second.img_idx];
                        return e.embeddings_bf16.data() + static_cast<size_t>(it->second.emb_row) * c->dim;
                    }
                    return nullptr;
                };
                if (!run_bulk(std::span<const int32_t>(out_expanded_ids.data() + pos, bn), err, cancel,
                              out_cancelled, &ov)) {
                    return false;
                }
                ran_bulk = true;
                pos += bn;
                if (!pre_tail_captured && pos == pre_tail_target) {
                    try_capture_pre_tail_anchor();
                }
            }
            // Refresh device slot table after bulk vacation before running the final tail token(s).
            if (!upload_slots(err)) return false;
            try_capture_pre_tail_anchor();
        }
    }

    for (; pos < total_len;) {
        uint32_t n = std::min<uint32_t>(step_chunk, total_len - pos);
        if (!pre_tail_captured && cache_adapter_active_ &&
            pre_tail_target > pos && pos + n > pre_tail_target) {
            n = pre_tail_target - pos;
        }
        if (!run_mm_chunk(n)) return false;
        if (!pre_tail_captured && pos == pre_tail_target) {
            try_capture_pre_tail_anchor();
        }
    }
    if (!finish_sync(err)) return false;
    bulk_fail_guard.armed = false;
    const char* defer_env = std::getenv("EXTENSA_M5_DEFER_REFILL");
    const bool defer_refill = (!defer_env || !*defer_env || std::atoi(defer_env) != 0);
    if (ran_bulk && three_tier_compact_ && !defer_refill && !finish_3tier_bulk_refill(err)) {
        return false;
    }

    if (cache_adapter_active_) {
        cache_adapter_.note_live_history(history_);
        std::string anchor_err;
        if (!cache_adapter_.capture_turn_anchor(history_, anchor_err, image_spans)) {
            std::fprintf(stderr, "[vision] warning: end-of-prompt TurnAnchor capture failed (%s)\n",
                         anchor_err.c_str());
        }
    }
    mut_guard.commit();
    return true;
}

bool Mistral5Engine::host_ram_experts_disabled() const noexcept {
    return host_.host_base() == nullptr && !three_tier_compact_;
}

}  // namespace extensa::models::mistral5
