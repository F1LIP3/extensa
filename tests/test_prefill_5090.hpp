#pragma once

#include "test_common.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace extensa::models::qwen4_moe::kernels::qsa_internal {
decltype(qsa_prefill_i8_tc_window) qsa_prefill_i8_tc_compact_window;
}  // namespace extensa::models::qwen4_moe::kernels::qsa_internal

namespace {

struct ScopedPrefill5090Env {
    std::string key;
    bool had_old{false};
    std::string old_val;

    ScopedPrefill5090Env(const char* k, const char* v) : key(k) {
        if (const char* cur = std::getenv(k); cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
        set(v);
    }
    ~ScopedPrefill5090Env() {
        if (had_old) {
            set(old_val.c_str());
        } else {
            unset();
        }
    }
    void set(const char* v) {
#ifdef _WIN32
        _putenv_s(key.c_str(), v ? v : "");
#else
        if (v) setenv(key.c_str(), v, 1);
        else unsetenv(key.c_str());
#endif
    }
    void unset() {
#ifdef _WIN32
        _putenv_s(key.c_str(), "");
#else
        unsetenv(key.c_str());
#endif
    }
};

uint16_t pf5090_f32_to_f16(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float pf5090_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = sign;
    if (exp == 0u) {
        if (mant != 0u) {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits |= 0x7F800000u | (mant << 13);
    } else {
        bits |= ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t pf5090_f32_to_bf16(float x) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

uint32_t pf5090_lcg(uint32_t& st) {
    st = st * 1664525u + 1013904223u;
    return st;
}

float pf5090_randf(uint32_t& st, float scale) {
    const uint32_t r = pf5090_lcg(st) >> 8;
    const float u = static_cast<float>(r) * (1.0f / 8388608.0f) - 1.0f;
    return u * scale;
}

}  // namespace

void test_prefill_5090_parity() {
    namespace K = extensa::models::qwen4_moe::kernels;
    std::string err;

    // 1. Verify all 3 Track D v3 env toggles honor explicit 0/1 overrides cleanly.
    {
        ScopedPrefill5090Env e1("EXTENSA_PREFILL_QSA_WAVE_OPT", "0");
        ScopedPrefill5090Env e2("EXTENSA_PREFILL_AUX_OVERLAP", "0");
        ScopedPrefill5090Env e3("EXTENSA_PREFILL_FUSE_NEXT_HC", "0");
        EXTENSA_ASSERT(!K::qsa_prefill_wave_opt_enabled());
        EXTENSA_ASSERT(!K::prefill_aux_overlap_enabled());
        EXTENSA_ASSERT(!K::prefill_fuse_next_hc_enabled());
        e1.set("1");
        e2.set("1");
        e3.set("1");
        EXTENSA_ASSERT(K::qsa_prefill_wave_opt_enabled());
        EXTENSA_ASSERT(K::prefill_aux_overlap_enabled());
        EXTENSA_ASSERT(K::prefill_fuse_next_hc_enabled());
        const uint32_t win = K::qsa_prefill_wave_opt_window(1024u);
        EXTENSA_ASSERT(win >= 32u && win <= 1024u && (win & 15u) == 0u);
    }

    cudaStream_t stream = nullptr;
    EXTENSA_ASSERT(cudaStreamCreate(&stream) == cudaSuccess);

    // 2. Lever 2b parity: gr_rmsnorm_fp8_inject with fused shared_out/shared_gate vs separate add_gated_shared_batch
    //    + gr_rmsnorm_fp8_inject across has_routed={true,false} x streaming_r={false,true}.
    double hc_max_r_diff = 0.0;
    double hc_max_sc_diff = 0.0;
    double hc_max_inj_diff = 0.0;
    {
        constexpr uint32_t kBatch = 128u;
        constexpr uint32_t kHidden = 2048u;
        constexpr uint32_t kHc = 4u;
        constexpr uint32_t kStreamDim = kHidden * kHc;
        constexpr float kEps = 1e-6f;
        uint32_t rng = 0x5090BEEFu;

        std::vector<float> h_R(static_cast<size_t>(kBatch) * kStreamDim);
        std::vector<float> h_bo(static_cast<size_t>(kBatch) * kHidden);
        std::vector<float> h_sh(static_cast<size_t>(kBatch) * kHidden);
        std::vector<float> h_sg(kBatch);
        std::vector<float> h_pinj(static_cast<size_t>(kBatch) * kHc);
        std::vector<float> h_gamma(kStreamDim);
        std::vector<uint16_t> h_binj(static_cast<size_t>(kHc) * kStreamDim);

        for (auto& v : h_R) v = pf5090_randf(rng, 1.5f);
        for (auto& v : h_bo) v = pf5090_randf(rng, 0.8f);
        for (auto& v : h_sh) v = pf5090_randf(rng, 0.6f);
        for (auto& v : h_sg) v = pf5090_randf(rng, 2.0f);
        for (auto& v : h_pinj) v = pf5090_randf(rng, 2.5f);
        for (auto& v : h_gamma) v = 0.8f + pf5090_randf(rng, 0.3f);
        for (auto& v : h_binj) v = pf5090_f32_to_bf16(pf5090_randf(rng, 0.25f));

        float *d_R_ref = nullptr, *d_R_fus = nullptr, *d_bo_ref = nullptr, *d_bo_fus = nullptr;
        float *d_sh = nullptr, *d_sg = nullptr, *d_pinj = nullptr, *d_gamma = nullptr;
        uint16_t *d_binj = nullptr, *d_xn_ref = nullptr, *d_xn_fus = nullptr;
        uint8_t *d_fp8_ref = nullptr, *d_fp8_fus = nullptr;
        float *d_sc_ref = nullptr, *d_sc_fus = nullptr, *d_ninj_ref = nullptr, *d_ninj_fus = nullptr;

        const size_t r_bytes = h_R.size() * sizeof(float);
        const size_t bo_bytes = h_bo.size() * sizeof(float);
        const size_t xn_bytes = static_cast<size_t>(kBatch) * kStreamDim * sizeof(uint16_t);
        const size_t fp8_bytes = static_cast<size_t>(kBatch) * kStreamDim;
        const size_t sc_bytes = kBatch * sizeof(float);
        const size_t inj_bytes = static_cast<size_t>(kBatch) * kHc * sizeof(float);

        EXTENSA_ASSERT(cudaMalloc(&d_R_ref, r_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_R_fus, r_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_bo_ref, bo_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_bo_fus, bo_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sh, bo_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sg, sc_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_pinj, inj_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_binj, h_binj.size() * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xn_ref, xn_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_xn_fus, xn_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_fp8_ref, fp8_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_fp8_fus, fp8_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sc_ref, sc_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sc_fus, sc_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_ninj_ref, inj_bytes) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_ninj_fus, inj_bytes) == cudaSuccess);

        EXTENSA_ASSERT(cudaMemcpy(d_sh, h_sh.data(), bo_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_sg, h_sg.data(), sc_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_pinj, h_pinj.data(), inj_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_binj, h_binj.data(), h_binj.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

        std::vector<float> out_R_ref(h_R.size()), out_R_fus(h_R.size());
        std::vector<uint16_t> out_xn_ref(static_cast<size_t>(kBatch) * kStreamDim), out_xn_fus(static_cast<size_t>(kBatch) * kStreamDim);
        std::vector<uint8_t> out_fp8_ref(fp8_bytes), out_fp8_fus(fp8_bytes);
        std::vector<float> out_sc_ref(kBatch), out_sc_fus(kBatch);
        std::vector<float> out_ninj_ref(static_cast<size_t>(kBatch) * kHc), out_ninj_fus(static_cast<size_t>(kBatch) * kHc);

        for (bool has_routed : {true, false}) {
            for (bool streaming_r : {false, true}) {
                EXTENSA_ASSERT(cudaMemcpy(d_R_ref, h_R.data(), r_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(d_R_fus, h_R.data(), r_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(d_bo_ref, h_bo.data(), bo_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(d_bo_fus, h_bo.data(), bo_bytes, cudaMemcpyHostToDevice) == cudaSuccess);

                EXTENSA_ASSERT_MSG(
                    K::add_gated_shared_batch(d_bo_ref, d_sh, d_sg, nullptr,
                                              has_routed ? 0xFFFFFFFFu : 0u, 0u, kHidden, kBatch, stream, err),
                    err.c_str());
                EXTENSA_ASSERT_MSG(
                    K::gr_rmsnorm_fp8_inject(d_R_ref, d_bo_ref, d_pinj, d_gamma, d_xn_ref, d_fp8_ref, d_sc_ref,
                                             d_binj, d_ninj_ref, kHidden, kHc, kEps, stream, err, kBatch, streaming_r),
                    err.c_str());

                EXTENSA_ASSERT_MSG(
                    K::gr_rmsnorm_fp8_inject(d_R_fus, d_bo_fus, d_pinj, d_gamma, d_xn_fus, d_fp8_fus, d_sc_fus,
                                             d_binj, d_ninj_fus, kHidden, kHc, kEps, stream, err, kBatch, streaming_r,
                                             d_sh, d_sg, has_routed),
                    err.c_str());

                EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_R_ref.data(), d_R_ref, r_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_R_fus.data(), d_R_fus, r_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_xn_ref.data(), d_xn_ref, xn_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_xn_fus.data(), d_xn_fus, xn_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_fp8_ref.data(), d_fp8_ref, fp8_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_fp8_fus.data(), d_fp8_fus, fp8_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_sc_ref.data(), d_sc_ref, sc_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_sc_fus.data(), d_sc_fus, sc_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_ninj_ref.data(), d_ninj_ref, inj_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(out_ninj_fus.data(), d_ninj_fus, inj_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);

                for (size_t i = 0; i < out_R_ref.size(); ++i) {
                    hc_max_r_diff = std::max(hc_max_r_diff, static_cast<double>(std::fabs(out_R_ref[i] - out_R_fus[i])));
                }
                for (size_t i = 0; i < out_sc_ref.size(); ++i) {
                    hc_max_sc_diff = std::max(hc_max_sc_diff, static_cast<double>(std::fabs(out_sc_ref[i] - out_sc_fus[i])));
                }
                for (size_t i = 0; i < out_ninj_ref.size(); ++i) {
                    hc_max_inj_diff = std::max(hc_max_inj_diff, static_cast<double>(std::fabs(out_ninj_ref[i] - out_ninj_fus[i])));
                }
                EXTENSA_ASSERT(std::memcmp(out_xn_ref.data(), out_xn_fus.data(), xn_bytes) == 0);
                EXTENSA_ASSERT(std::memcmp(out_fp8_ref.data(), out_fp8_fus.data(), fp8_bytes) == 0);
            }
        }
        EXTENSA_ASSERT(hc_max_r_diff <= 1e-6);
        EXTENSA_ASSERT(hc_max_sc_diff <= 1e-7);
        EXTENSA_ASSERT(hc_max_inj_diff <= 1e-6);

        cudaFree(d_R_ref); cudaFree(d_R_fus); cudaFree(d_bo_ref); cudaFree(d_bo_fus);
        cudaFree(d_sh); cudaFree(d_sg); cudaFree(d_pinj); cudaFree(d_gamma);
        cudaFree(d_binj); cudaFree(d_xn_ref); cudaFree(d_xn_fus);
        cudaFree(d_fp8_ref); cudaFree(d_fp8_fus); cudaFree(d_sc_ref); cudaFree(d_sc_fus);
        cudaFree(d_ninj_ref); cudaFree(d_ninj_fus);
    }

    // 3. Lever 1 parity: qsa_prefill_sparse_i8_tc_2q_opt_kernel (EXTENSA_PREFILL_QSA_WAVE_OPT=1) vs
    //    qsa_prefill_sparse_i8_tc_2q_kernel (=0) AND vs FP64 reference across dense, mixed boundary,
    //    sparse expanded, and sparse compact (odd batch, non-4-aligned tails, multi-refill s_sel).
    double qsa_max_opt_vs_base = 0.0;
    double qsa_max_opt_vs_f64 = 0.0;
    double qsa_max_base_vs_f64 = 0.0;
    double qsa_paged_opt_vs_base = 0.0;
    K::QsaKvView kv{};
    if (K::qsa_prefill_i8_tc_window_supported(16u, 2u, 256u, kv)) {
        constexpr uint32_t kHq = 16u;
        constexpr uint32_t kHkv = 2u;
        constexpr uint32_t kD = 256u;
        constexpr int32_t kBudget = 2048;
        constexpr uint32_t kKvLen = 4352u;
        constexpr uint32_t kMaxBatch = 131u;
        uint32_t rng = 0x120A5090u;

        std::vector<int8_t> h_k(static_cast<size_t>(kKvLen) * kHkv * kD);
        std::vector<int8_t> h_v(static_cast<size_t>(kKvLen) * kHkv * kD);
        std::vector<uint16_t> h_ks(static_cast<size_t>(kKvLen) * kHkv * 4u);
        std::vector<uint16_t> h_vs(static_cast<size_t>(kKvLen) * kHkv * 4u);
        for (auto& x : h_k) x = static_cast<int8_t>(static_cast<int32_t>(pf5090_lcg(rng) % 255u) - 127);
        for (auto& x : h_v) x = static_cast<int8_t>(static_cast<int32_t>(pf5090_lcg(rng) % 255u) - 127);
        for (auto& s : h_ks) s = pf5090_f32_to_f16(0.002f + std::fabs(pf5090_randf(rng, 0.006f)));
        for (auto& s : h_vs) s = pf5090_f32_to_f16(0.001f + std::fabs(pf5090_randf(rng, 0.004f)));

        std::vector<float> h_q(static_cast<size_t>(kMaxBatch) * kHq * kD);
        std::vector<float> h_qfull(static_cast<size_t>(kMaxBatch) * kHq * 2u * kD);
        for (auto& x : h_q) {
            // Exact FP16-representable dyadic Q (matches test_qwen4_phases_vision_lora.cpp) so FP64 parity < 5e-5.
            const uint32_t b = pf5090_lcg(rng);
            const float mag = static_cast<float>(8u + (b & 7u)) * (1.0f / 16.0f);
            x = (b & 0x80u) ? -mag : mag;
        }
        for (auto& x : h_qfull) x = pf5090_randf(rng, 1.2f);

        int8_t *d_k = nullptr, *d_v = nullptr;
        uint16_t *d_ks = nullptr, *d_vs = nullptr;
        float *d_q = nullptr, *d_qfull = nullptr, *d_out_base = nullptr, *d_out_opt = nullptr;
        int32_t *d_sel_exp = nullptr, *d_sel_cmp = nullptr;

        EXTENSA_ASSERT(cudaMalloc(&d_k, h_k.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_v, h_v.size()) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_ks, h_ks.size() * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_vs, h_vs.size() * sizeof(uint16_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_qfull, h_qfull.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_out_base, h_q.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_out_opt, h_q.size() * sizeof(float)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sel_exp, static_cast<size_t>(kMaxBatch) * kBudget * sizeof(int32_t)) == cudaSuccess);
        EXTENSA_ASSERT(cudaMalloc(&d_sel_cmp, static_cast<size_t>(kMaxBatch) * (kBudget / 4) * sizeof(int32_t)) == cudaSuccess);

        EXTENSA_ASSERT(cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXTENSA_ASSERT(cudaMemcpy(d_qfull, h_qfull.data(), h_qfull.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        struct CaseCfg { int32_t base_pos; uint32_t batch; bool use_sel; bool compact; bool check_f64; };
        const CaseCfg cases[] = {
            {0, 64u, false, false, true},
            {2030, 64u, true, false, false},
            {4097, 131u, true, false, false},
            {4097, 131u, true, true, true},
        };

        std::vector<int32_t> h_sel_exp(static_cast<size_t>(kMaxBatch) * kBudget, -1);
        std::vector<int32_t> h_sel_cmp(static_cast<size_t>(kMaxBatch) * (kBudget / 4), -1);
        std::vector<float> out_base(h_q.size()), out_opt(h_q.size());

        for (const auto& tc : cases) {
            if (tc.use_sel) {
                for (uint32_t st = 0u; st < tc.batch; ++st) {
                    const int32_t sl = tc.base_pos + static_cast<int32_t>(st) + 1;
                    const int32_t tail = sl & 3;
                    const int32_t n_full_blks = sl >> 2;
                    const int32_t n_sel = (kBudget - tail) >> 2;
                    std::vector<int32_t> blks;
                    if (sl > kBudget && n_full_blks >= n_sel) {
                        blks.reserve(static_cast<size_t>(n_sel));
                        // Deterministic pseudo-random distinct sorted 4-token block bases (exercises non-trivial unions + refills).
                        const int32_t stride_blk = std::max(1, n_full_blks / n_sel);
                        int32_t cur = static_cast<int32_t>(st % 5u);
                        for (int32_t bi = 0; bi < n_sel; ++bi) {
                            const int32_t rem = n_sel - bi;
                            if (cur + rem > n_full_blks) cur = n_full_blks - rem;
                            blks.push_back(cur * 4);
                            cur += ((bi + static_cast<int32_t>(st)) % 3 == 0 && cur + stride_blk + rem <= n_full_blks)
                                       ? stride_blk
                                       : 1;
                        }
                    }
                    int32_t* dst_e = h_sel_exp.data() + static_cast<size_t>(st) * kBudget;
                    int32_t* dst_c = h_sel_cmp.data() + static_cast<size_t>(st) * (kBudget / 4);
                    for (int32_t bi = 0; bi < kBudget / 4; ++bi) {
                        const int32_t bval = (bi < static_cast<int32_t>(blks.size())) ? blks[static_cast<size_t>(bi)] : -1;
                        dst_c[bi] = bval;
                        for (int32_t j = 0; j < 4; ++j) dst_e[bi * 4 + j] = (bval >= 0) ? (bval + j) : -1;
                    }
                }
                EXTENSA_ASSERT(cudaMemcpy(d_sel_exp, h_sel_exp.data(),
                                          static_cast<size_t>(tc.batch) * kBudget * sizeof(int32_t),
                                          cudaMemcpyHostToDevice) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(d_sel_cmp, h_sel_cmp.data(),
                                          static_cast<size_t>(tc.batch) * (kBudget / 4) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice) == cudaSuccess);
            }

            const int32_t* d_sel = tc.use_sel ? (tc.compact ? d_sel_cmp : d_sel_exp) : nullptr;
            const int32_t bud = tc.use_sel ? kBudget : 0;
            const size_t n_elems = static_cast<size_t>(tc.batch) * kHq * kD;

            {
                ScopedPrefill5090Env env_off("EXTENSA_PREFILL_QSA_WAVE_OPT", "0");
                if (tc.compact) {
                    EXTENSA_ASSERT_MSG(
                        K::qsa_internal::qsa_prefill_i8_tc_compact_window(
                            d_q, d_k, d_ks, d_v, d_vs, d_qfull, d_out_base,
                            tc.base_pos, tc.batch, kHq, kHkv, kD, stream, err, d_sel, bud, kv, K::QsaColdMirrorView{}),
                        err.c_str());
                } else {
                    EXTENSA_ASSERT_MSG(
                        K::qsa_prefill_i8_tc_window(
                            d_q, d_k, d_ks, d_v, d_vs, d_qfull, d_out_base,
                            tc.base_pos, tc.batch, kHq, kHkv, kD, stream, err, d_sel, bud, kv, K::QsaColdMirrorView{}),
                        err.c_str());
                }
            }
            {
                ScopedPrefill5090Env env_on("EXTENSA_PREFILL_QSA_WAVE_OPT", "1");
                if (tc.compact) {
                    EXTENSA_ASSERT_MSG(
                        K::qsa_internal::qsa_prefill_i8_tc_compact_window(
                            d_q, d_k, d_ks, d_v, d_vs, d_qfull, d_out_opt,
                            tc.base_pos, tc.batch, kHq, kHkv, kD, stream, err, d_sel, bud, kv, K::QsaColdMirrorView{}),
                        err.c_str());
                } else {
                    EXTENSA_ASSERT_MSG(
                        K::qsa_prefill_i8_tc_window(
                            d_q, d_k, d_ks, d_v, d_vs, d_qfull, d_out_opt,
                            tc.base_pos, tc.batch, kHq, kHkv, kD, stream, err, d_sel, bud, kv, K::QsaColdMirrorView{}),
                        err.c_str());
                }
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(out_base.data(), d_out_base, n_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(out_opt.data(), d_out_opt, n_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

            for (size_t i = 0; i < n_elems; ++i) {
                const double d = std::fabs(static_cast<double>(out_base[i]) - static_cast<double>(out_opt[i]));
                qsa_max_opt_vs_base = std::max(qsa_max_opt_vs_base, d);
            }

            // Spot-check exact FP64 reference on first + last tokens of dense and sparse-compact regimes (< 5e-5).
            if (tc.check_f64) {
                const uint32_t check_steps[] = {0u, 1u, tc.batch - 1u};
                for (uint32_t st : check_steps) {
                    const int32_t sl = tc.base_pos + static_cast<int32_t>(st) + 1;
                    std::vector<int32_t> toks;
                    if (!tc.use_sel || sl <= kBudget) {
                        toks.resize(static_cast<size_t>(sl));
                        for (int32_t t = 0; t < sl; ++t) toks[static_cast<size_t>(t)] = t;
                    } else {
                        const int32_t tail = sl & 3;
                        const int32_t n_sel = (kBudget - tail) >> 2;
                        const int32_t* sc_ptr = h_sel_cmp.data() + static_cast<size_t>(st) * (kBudget / 4);
                        for (int32_t bi = 0; bi < n_sel; ++bi) {
                            for (int32_t j = 0; j < 4; ++j) toks.push_back(sc_ptr[bi] + j);
                        }
                        for (int32_t j = 0; j < tail; ++j) toks.push_back((sl & ~3) + j);
                    }
                    for (uint32_t h = 0u; h < kHq; ++h) {
                        const uint32_t kvh = h / 8u;
                        const float* qp = h_q.data() + (static_cast<size_t>(st) * kHq + h) * kD;
                        const float* gp = h_qfull.data() + (static_cast<size_t>(st) * kHq + h) * 2u * kD + kD;
                        std::vector<double> scores(toks.size(), 0.0);
                        double smax = -1e30;
                        for (size_t ti = 0; ti < toks.size(); ++ti) {
                            const size_t ridx = static_cast<size_t>(toks[ti]) * kHkv + kvh;
                            const int8_t* kp = h_k.data() + ridx * kD;
                            const uint16_t* ksp = h_ks.data() + ridx * 4u;
                            double dot = 0.0;
                            for (uint32_t g = 0u; g < 4u; ++g) {
                                const double ks = static_cast<double>(pf5090_f16_to_f32(ksp[g]));
                                double p = 0.0;
                                for (uint32_t d = 0u; d < 64u; ++d) {
                                    p += static_cast<double>(qp[g * 64u + d]) * static_cast<double>(kp[g * 64u + d]);
                                }
                                dot += p * ks;
                            }
                            scores[ti] = dot * 0.0625;
                            smax = std::max(smax, scores[ti]);
                        }
                        double sum_e = 0.0;
                        for (double& s : scores) {
                            s = std::exp(s - smax);
                            sum_e += s;
                        }
                        std::vector<double> ref_o(kD, 0.0);
                        for (size_t ti = 0; ti < toks.size(); ++ti) {
                            const double w = scores[ti] / sum_e;
                            const size_t ridx = static_cast<size_t>(toks[ti]) * kHkv + kvh;
                            const int8_t* vp = h_v.data() + ridx * kD;
                            const uint16_t* vsp = h_vs.data() + ridx * 4u;
                            for (uint32_t g = 0u; g < 4u; ++g) {
                                const double vs = static_cast<double>(pf5090_f16_to_f32(vsp[g])) * w;
                                for (uint32_t d = 0u; d < 64u; ++d) {
                                    ref_o[g * 64u + d] += vs * static_cast<double>(vp[g * 64u + d]);
                                }
                            }
                        }
                        const float* got = out_opt.data() + (static_cast<size_t>(st) * kHq + h) * kD;
                        const float* got_b = out_base.data() + (static_cast<size_t>(st) * kHq + h) * kD;
                        for (uint32_t d = 0u; d < kD; ++d) {
                            const double gate = 1.0 / (1.0 + std::exp(-static_cast<double>(gp[d])));
                            const double expected = ref_o[d] * gate;
                            qsa_max_opt_vs_f64 = std::max(qsa_max_opt_vs_f64, std::fabs(expected - static_cast<double>(got[d])));
                            qsa_max_base_vs_f64 = std::max(qsa_max_base_vs_f64, std::fabs(expected - static_cast<double>(got_b[d])));
                        }
                    }
                }
            }
        }

        if (qsa_max_opt_vs_base > 1e-6 || qsa_max_opt_vs_f64 >= 5e-5) {
            std::fprintf(stderr,
                         "[FAIL] prefill_5090_parity QSA flat: opt_vs_base=%.3e opt_vs_f64=%.3e base_vs_f64=%.3e\n",
                         qsa_max_opt_vs_base, qsa_max_opt_vs_f64, qsa_max_base_vs_f64);
        }
        EXTENSA_ASSERT(qsa_max_opt_vs_base <= 1e-6);
        EXTENSA_ASSERT(qsa_max_opt_vs_f64 < 5e-5);

        // 4. Paged INT8 KV sparse compact parity across multiple KV pages (base_pos=4097, batch=131, budget=2048).
        {
            constexpr uint32_t kPageToks = (1u << K::QsaKvView::kPageShift);
            const uint32_t n_pages = (kKvLen + kPageToks - 1u) / kPageToks;
            K::QsaKvView pkv{};
            pkv.q4_kv = false;
            pkv.idx_fp8 = true;
            pkv.layer_idx = 1u;
            const size_t lstride = pkv.layer_stride();
            const size_t pbytes = 2u * lstride;
            std::vector<uint8_t*> d_page_ptrs(n_pages, nullptr);
            std::vector<uint8_t> h_page(pbytes, 0u);
            for (uint32_t p = 0u; p < n_pages; ++p) {
                std::fill(h_page.begin(), h_page.end(), uint8_t{0});
                uint8_t* lbase = h_page.data() + static_cast<size_t>(pkv.layer_idx) * lstride;
                const uint32_t t0 = p * kPageToks;
                const uint32_t t1 = std::min<uint32_t>(kKvLen, t0 + kPageToks);
                for (uint32_t t = t0; t < t1; ++t) {
                    const uint32_t loc = t - t0;
                    for (uint32_t kh = 0u; kh < kHkv; ++kh) {
                        const size_t src_row = static_cast<size_t>(t) * kHkv + kh;
                        const size_t dst_row = static_cast<size_t>(loc) * kHkv + kh;
                        std::memcpy(lbase + K::QsaKvView::kKDataOff + dst_row * kD, h_k.data() + src_row * kD, kD);
                        std::memcpy(lbase + K::QsaKvView::kVDataOff + dst_row * kD, h_v.data() + src_row * kD, kD);
                        std::memcpy(lbase + K::QsaKvView::kKScaleOff + dst_row * 4u * sizeof(uint16_t),
                                    h_ks.data() + src_row * 4u, 4u * sizeof(uint16_t));
                        std::memcpy(lbase + K::QsaKvView::kVScaleOff + dst_row * 4u * sizeof(uint16_t),
                                    h_vs.data() + src_row * 4u, 4u * sizeof(uint16_t));
                    }
                }
                EXTENSA_ASSERT(cudaMalloc(&d_page_ptrs[p], pbytes) == cudaSuccess);
                EXTENSA_ASSERT(cudaMemcpy(d_page_ptrs[p], h_page.data(), pbytes, cudaMemcpyHostToDevice) == cudaSuccess);
            }
            uint8_t** d_ptable = nullptr;
            EXTENSA_ASSERT(cudaMalloc(&d_ptable, n_pages * sizeof(uint8_t*)) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(d_ptable, d_page_ptrs.data(), n_pages * sizeof(uint8_t*), cudaMemcpyHostToDevice) == cudaSuccess);
            pkv.pages = d_ptable;

            const uint32_t pbatch = 131u;
            const int32_t pbase = 4097;
            const size_t pn_elems = static_cast<size_t>(pbatch) * kHq * kD;
            {
                ScopedPrefill5090Env env_off("EXTENSA_PREFILL_QSA_WAVE_OPT", "0");
                EXTENSA_ASSERT_MSG(
                    K::qsa_internal::qsa_prefill_i8_tc_compact_window(
                        d_q, nullptr, nullptr, nullptr, nullptr, d_qfull, d_out_base,
                        pbase, pbatch, kHq, kHkv, kD, stream, err, d_sel_cmp, kBudget, pkv, K::QsaColdMirrorView{}),
                    err.c_str());
            }
            {
                ScopedPrefill5090Env env_on("EXTENSA_PREFILL_QSA_WAVE_OPT", "1");
                EXTENSA_ASSERT_MSG(
                    K::qsa_internal::qsa_prefill_i8_tc_compact_window(
                        d_q, nullptr, nullptr, nullptr, nullptr, d_qfull, d_out_opt,
                        pbase, pbatch, kHq, kHkv, kD, stream, err, d_sel_cmp, kBudget, pkv, K::QsaColdMirrorView{}),
                    err.c_str());
            }
            EXTENSA_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(out_base.data(), d_out_base, pn_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXTENSA_ASSERT(cudaMemcpy(out_opt.data(), d_out_opt, pn_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < pn_elems; ++i) {
                qsa_paged_opt_vs_base = std::max(qsa_paged_opt_vs_base,
                                                 std::fabs(static_cast<double>(out_base[i]) - static_cast<double>(out_opt[i])));
            }
            EXTENSA_ASSERT(qsa_paged_opt_vs_base <= 1e-6);
            cudaFree(d_ptable);
            for (auto* p : d_page_ptrs) cudaFree(p);
        }

        cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs);
        cudaFree(d_q); cudaFree(d_qfull); cudaFree(d_out_base); cudaFree(d_out_opt);
        cudaFree(d_sel_exp); cudaFree(d_sel_cmp);
    }

    cudaStreamDestroy(stream);
    std::printf("[PASS] prefill_5090_parity (hc_fused_shared: R=%.2e sc=%.2e inj=%.2e xn/fp8=exact; "
                "qsa_2q_opt_4cta: flat_vs_base=%.2e paged_vs_base=%.2e opt_vs_f64=%.2e base_vs_f64=%.2e; env_toggles=ok)\n",
                hc_max_r_diff, hc_max_sc_diff, hc_max_inj_diff,
                qsa_max_opt_vs_base, qsa_paged_opt_vs_base, qsa_max_opt_vs_f64, qsa_max_base_vs_f64);
}
