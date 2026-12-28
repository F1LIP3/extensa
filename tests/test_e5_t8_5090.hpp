#pragma once

#include "extensa/models/qwen4_moe/ops.hpp"
#include "test_hc_shared_5090.hpp"

namespace extensa::tests {

inline void test_e5_t8_5090_cpu() {
    using ops::bw120_e5_t8_dispatch_active;
    for (int env : {-1, 0, 1}) {
        for (int forced : {-1, 0, 1}) {
            // Small Blackwell (including 8 GB), Ampere, Ada, Pascal, and hybrid.
            EXTENSA_ASSERT(!bw120_e5_t8_dispatch_active(false, 120, true, env, forced));
            for (int cc : {61, 86, 89}) {
                EXTENSA_ASSERT(!bw120_e5_t8_dispatch_active(true, cc, true, env, forced));
            }
            EXTENSA_ASSERT(!bw120_e5_t8_dispatch_active(true, 120, false, env, forced));
            EXTENSA_ASSERT(bw120_e5_t8_dispatch_active(true, 120, true, env, forced) ==
                           (forced < 0 ? env != 0 : forced == 1));
        }
    }
    // No CUDA device lookup is needed when the engine is hybrid.
    ops::E5VerifyScope hybrid(false, 1);
    EXTENSA_ASSERT(!ops::bw120_e5_t8_enabled());
    std::puts("[PASS] e5_t8_5090_cpu");
}

namespace e5_detail {
namespace kernels = models::qwen4_moe::kernels;

struct Fixture {
    VramArena arena;
    std::string err;
    uint32_t seed = 0xe5509001u;

    Fixture() { EXTENSA_ASSERT_MSG(arena.init(96ull << 20, err), err.c_str()); }

    template<class T> T* buffer(size_t n) {
        auto* p = static_cast<T*>(arena.alloc(n * sizeof(T)));
        EXTENSA_ASSERT(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& data) {
        auto* p = buffer<T>(data.size());
        EXTENSA_ASSERT(cudaMemcpy(p, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice) == cudaSuccess);
        return p;
    }
    template<class T> std::vector<T> read(const T* p, size_t n) {
        std::vector<T> host(n);
        EXTENSA_ASSERT(cudaMemcpy(host.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
        return host;
    }
    float* random(size_t n, float scale, float bias = 0.f) {
        std::vector<float> data(n);
        for (auto& x : data) x = bias + hc_shared_5090_detail::rand_sym_f32(seed, scale);
        return upload(data);
    }
    ops::Q6Matrix weights(uint32_t rows, uint32_t cols) {
        ops::Q6Matrix w{};
        w.rows = rows;
        w.cols = cols;
        std::vector<uint8_t> bytes(w.data_bytes());
        // Each 800-byte block has 768 packed data bytes and 32 finite E4M3 scales.
        for (size_t i = 0; i < bytes.size(); ++i) {
            const auto v = w100_t1d_detail::xorshift32(seed);
            bytes[i] = i % 800 < 768 ? uint8_t(v) : uint8_t(0x28u + (v & 7u));
        }
        w.blocks = upload(bytes);
        w.row_scales = random(rows, 0.0004f, 0.001f);
        return w;
    }
    template<class Run> void compare(float* out, size_t n, float tol, Run run) {
        std::vector<float> ref;
        for (int mode : {0, 1}) {
            ops::E5VerifyScope scope(true, mode);
            EXTENSA_ASSERT(ops::bw120_e5_t8_enabled() == (mode == 1));
            EXTENSA_ASSERT(cudaMemset(out, 0xff, n * sizeof(float)) == cudaSuccess);
            run(mode == 1);
            auto result = read(out, n);
            if (!mode) ref = result;
            if (mode && tol == 0.f) EXTENSA_ASSERT(std::memcmp(ref.data(), result.data(), n * sizeof(float)) == 0);
            for (size_t i = 0; i < n; ++i) {
                EXTENSA_ASSERT(std::isfinite(result[i]));
                EXTENSA_ASSERT(std::fabs(ref[i] - result[i]) <= tol * (1.f + std::fabs(ref[i])));
            }
        }
    }

    void hc() {
        auto down = weights(256, 8192);
        ops::Fp8Matrix up{};
        up.rows = 8192;
        up.cols = 256;
        std::vector<uint8_t> data(8192 * 256);
        for (auto& x : data) x = hc_shared_5090_detail::rand_e4m3_byte(seed);
        up.data = upload(data);
        up.row_scales = random(8192, 0.005f, 0.02f);
        auto* r = random(8 * 8192, 1.f);
        auto* gamma = random(8192, .2f, 1.f);
        auto* xn = buffer<float>(8 * 8192);
        auto* partial = buffer<float>(8 * 8192);
        auto* out = buffer<float>(8 * (2048 + 4));
        std::vector<uint16_t> inject(4 * 8192);
        for (auto& x : inject) x = w100_t1d_detail::f32_to_bf16_cpu(hc_shared_5090_detail::rand_sym_f32(seed, .04f));
        auto* inj = upload(inject);
        for (unsigned b = 1; b <= 8; ++b) {
            compare(out, b * (2048 + 4), 1e-6f, [&](bool) {
                EXTENSA_ASSERT_MSG(ops::hc_norm_read_bw120_q6_fp8_batch(
                    down, up, r, gamma, 1e-6f, xn, partial, out, b, nullptr, err, inj, out + b * 2048), err.c_str());
            });
        }
    }

    void gdn() {
        auto w = weights(2048, 4096);
        auto* state = upload(std::vector<uint16_t>(32 * 128 * 128, 0x2000u));
        auto* qkv = random(8 * 8192, .12f);
        auto* gate = random(8 * 32, .1f, -.2f);
        auto* beta = random(8 * 32, .3f, .5f);
        auto* z = random(8 * 4096, 2.f);
        auto* gamma = random(128, .25f, 1.f);
        auto* raw = buffer<float>(8 * 4096);
        auto* norm = buffer<float>(8 * 4096);
        auto* out = buffer<float>(4 * 8 * 2048);
        for (unsigned b = 1; b <= 8; ++b) {
            compare(out, 4 * b * 2048, 1e-5f, [&](bool enabled) {
                const bool fuse = enabled && b > 1;
                EXTENSA_ASSERT_MSG(kernels::gdn_recurrent_window_f16(
                    state, qkv, gate, beta, fuse ? raw : norm, b, 8192, 2048, 16, 32, nullptr, err,
                    fuse ? nullptr : z, fuse ? nullptr : gamma, 1e-6f, false, fuse ? nullptr : raw,
                    b >= 4 ? 3u : 0u), err.c_str());
                if (fuse) {
                    EXTENSA_ASSERT_MSG(ops::gemv_q6_splitk4_gdn_norm_gate_batch(
                        w, raw, z, gamma, out, b, 1e-6f, nullptr, err), err.c_str());
                } else {
                    EXTENSA_ASSERT_MSG(ops::gemv_q6_splitk4_batch(w, norm, out, b, nullptr, err), err.c_str());
                }
            });
        }
    }

    void qsa() {
        auto* q = random(8 * 4096, 1.f);
        auto* full = random(8 * 8192, 2.f);
        auto* out = buffer<float>(8 * 4096);
        std::vector<int8_t> kv(2 * 256 * 512);
        for (auto& x : kv) x = int8_t(int(w100_t1d_detail::xorshift32(seed) % 255) - 127);
        auto* k = upload(kv);
        std::vector<uint16_t> scales(2 * 256 * 8);
        for (auto& x : scales) x = uint16_t(0x1c00u + (w100_t1d_detail::xorshift32(seed) & 1023u));
        auto* ks = upload(scales);
        constexpr unsigned capacity = 8 * 16 * 8 * kernels::QsaKvView::kSplitStrideFloats;
        auto* scratch = buffer<float>(capacity);
        auto* device_pos = upload(std::vector<int32_t>{193});
        for (unsigned b = 1; b <= 8; ++b) {
            // Short single-token kernel, packed single split, then packed multi-split with causal tails.
            for (int pos : {15, 39, 193}) {
                compare(out, b * 4096, pos < 64 ? 2e-6f : 2e-4f, [&](bool enabled) {
                    EXTENSA_ASSERT(cudaMemset(scratch, 0xff, sizeof(float)) == cudaSuccess);
                    EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                        q, k, ks, k + 256 * 512, ks + 256 * 8, full, out, pos, b, 16, 2, 256,
                        nullptr, err, nullptr, 0, {}, scratch, 0, capacity), err.c_str());
                    // Single-split fusion bypasses the reducer and leaves scratch untouched.
                    EXTENSA_ASSERT(std::isnan(read(scratch, 1)[0]) == (enabled && pos < 64));
                });
            }
            // Graph-style device position must override the short capture position.
            compare(out, b * 4096, 3e-4f, [&](bool enabled) {
                EXTENSA_ASSERT_MSG(kernels::qsa_gqa_decode_i8_gated_window(
                    q, k, ks, k + 256 * 512, ks + 256 * 8, full, out, enabled ? 1 : 193, b, 16, 2, 256,
                    nullptr, err, nullptr, 0, {}, scratch, 0, capacity, {}, enabled ? device_pos : nullptr), err.c_str());
            });
        }
    }

    void lmhead() {
        // Tail warp and >128 candidates per CTA. Zero input also forces a vocabulary-wide tie.
        auto w = weights(43523, 2048);
        // Strong positive rows separate the 64th lower bound from the background for B=1.
        std::vector<uint8_t> hot(73 * 1600, 0xff);
        for (size_t i = 768; i < hot.size(); i += 800) std::fill_n(hot.begin() + i, 32, 0x38);
        EXTENSA_ASSERT(cudaMemcpy(w.blocks, hot.data(), hot.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(w, nullptr, err), err.c_str());
        EXTENSA_ASSERT(ops::q6_is_bitplane(w));
        auto* x = random(8 * 2048, 1.f);
        std::vector<float> ones(2048, 1.f);
        EXTENSA_ASSERT(cudaMemcpy(x, ones.data(), 2048 * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemset(x + 7 * 2048, 0, 2048 * sizeof(float)) == cudaSuccess);
        auto* ids = buffer<int32_t>(8 * 64);
        auto* vals = buffer<float>(8 * 64);
        auto* ws = buffer<uint8_t>(ops::gemv_q6_lmhead_topk_scratch_bytes(w.cols, 8, 64));
        const auto bytes = ops::gemv_q6_lmhead_screened_topk_scratch_bytes(w.rows, w.cols, 8, 64);
        auto* screen = buffer<uint8_t>(bytes);
        for (unsigned b = 1; b <= 8; ++b) {
            std::vector<int32_t> ref;
            compare(vals, b * 64, 0.f, [&](bool enabled) {
                EXTENSA_ASSERT(cudaMemset(screen, 0, bytes) == cudaSuccess);
                EXTENSA_ASSERT_MSG(ops::gemv_q6_lmhead_topk_batch(
                    w, x, b, 64, ws, ids, vals, nullptr, err, screen, bytes), err.c_str());
                // First FP16 activation distinguishes opt-in screening from the default full-head path.
                const bool screen_opt_in = []() {
                    const char* e = std::getenv("EXTENSA_BW120_E5_LMHEAD_SCREEN");
                    return e != nullptr && (e[0] == '1' || e[0] == 't' || e[0] == 'T' || e[0] == 'y' || e[0] == 'Y');
                }();
                EXTENSA_ASSERT(read(reinterpret_cast<uint16_t*>(screen), 1)[0] ==
                               ((enabled && screen_opt_in) ? 0x3c00u : 0u));
                auto got = read(ids, b * 64);
                if (b == 8) {
                    for (int i = 0; i < 64; ++i) EXTENSA_ASSERT(got[7 * 64 + i] == i);
                }
                if (!enabled) ref = got;
                EXTENSA_ASSERT(got == ref);
            });
        }
        ops::q6_unregister_bitplane(w.blocks);
    }
};
}  // namespace e5_detail

inline void test_e5_t8_5090_gpu() {
    ops::cache_decode_grid_hint();
    ops::E5VerifyScope probe(true, 1);
    if (!ops::bw120_e5_t8_enabled()) {
        std::puts("[SKIP] e5_t8_5090_gpu requires large Blackwell");
        return;
    }
    e5_detail::Fixture f;
    f.hc();
    f.arena.reset();
    f.gdn();
    f.arena.reset();
    f.qsa();
    f.arena.reset();
    f.lmhead();
    std::puts("[PASS] e5_t8_5090_gpu B=1..8");
}
}  // namespace extensa::tests
