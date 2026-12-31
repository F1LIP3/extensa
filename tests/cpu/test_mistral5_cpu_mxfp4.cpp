#include "extensa/ops/cpu_mxfp4.hpp"
#include "extensa/core/win_compat.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using extensa::ops::CpuMxfp4Isa;
using extensa::ops::CpuMxfp4Pool;
using extensa::ops::cpu_mxfp4_clamped_relu2;
using extensa::ops::cpu_mxfp4_expert_slot_bytes;
using extensa::ops::cpu_mxfp4_isa_name;
using extensa::ops::cpu_mxfp4_isa_supported;
using extensa::ops::cpu_mxfp4_ue8m0_to_f32;

constexpr std::array<int, 16> kE2m1Doubled{
     0,  1,  2,  3,  4,  6,  8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// Portable Gaussian draw from raw mt19937 words (identical across libstdc++, libc++, and MSVC STL).
float portable_normal(std::mt19937& rng) {
    const double u1 = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
    const double u2 = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
    return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
}

double ue8m0_to_double(uint8_t exponent) {
    if (exponent == 0xFFu) return 0.0;
    if (exponent == 0u) return std::ldexp(1.0, -127);
    return std::ldexp(1.0, static_cast<int>(exponent) - 127);
}

double e2m1_to_double(uint8_t nibble) {
    return static_cast<double>(kE2m1Doubled[nibble & 0x0Fu]) * 0.5;
}

uint8_t pack_nibbles(uint8_t low, uint8_t high) {
    return static_cast<uint8_t>((low & 0x0Fu) | ((high & 0x0Fu) << 4));
}

struct ExpertSet {
    uint32_t latent{};
    uint32_t inter{};
    size_t slot_bytes{};
    std::vector<std::vector<uint8_t>> storage;
    std::vector<const uint8_t*> pointers;
    std::vector<float> weights;
};

ExpertSet make_experts(uint32_t latent, uint32_t inter, uint32_t count, uint32_t seed,
                       bool include_scale_edges = false) {
    ExpertSet set;
    set.latent = latent;
    set.inter = inter;
    set.slot_bytes = cpu_mxfp4_expert_slot_bytes(latent, inter);
    set.storage.resize(count);
    set.pointers.resize(count);
    set.weights.resize(count);
    std::mt19937 rng(seed);
    constexpr std::array<uint8_t, 5> exponents{0u, 1u, 127u, 140u, 255u};
    const size_t w1_bytes = static_cast<size_t>(inter) * (latent / 2u);
    const size_t w1_scale_bytes = static_cast<size_t>(inter) * (latent / 32u);
    const size_t w2_bytes = static_cast<size_t>(latent) * (inter / 2u);
    const size_t w2_scale_bytes = static_cast<size_t>(latent) * (inter / 32u);
    for (uint32_t e = 0; e < count; ++e) {
        auto& slot = set.storage[e];
        slot.resize(set.slot_bytes);
        for (size_t i = 0; i < w1_bytes; ++i) {
            slot[i] = pack_nibbles(static_cast<uint8_t>(rng() & 0x0Fu), static_cast<uint8_t>(rng() & 0x0Fu));
        }
        for (size_t i = 0; i < w1_scale_bytes; ++i) {
            slot[w1_bytes + i] = include_scale_edges ? exponents[(i + e) % exponents.size()] : 127u;
        }
        const size_t w2_offset = w1_bytes + w1_scale_bytes;
        for (size_t i = 0; i < w2_bytes; ++i) {
            slot[w2_offset + i] =
                pack_nibbles(static_cast<uint8_t>(rng() & 0x0Fu), static_cast<uint8_t>(rng() & 0x0Fu));
        }
        const size_t w2_scale_offset = w2_offset + w2_bytes;
        for (size_t i = 0; i < w2_scale_bytes; ++i) {
            slot[w2_scale_offset + i] =
                include_scale_edges ? exponents[(i + 2u * e + 1u) % exponents.size()] : 127u;
        }
        set.pointers[e] = slot.data();
        set.weights[e] = (static_cast<float>((e * 7u) % 11u) - 5.0f) / 7.0f;
    }
    return set;
}

void set_all_positive(ExpertSet& set) {
    for (auto& slot : set.storage) {
        const size_t w1_bytes = static_cast<size_t>(set.inter) * (set.latent / 2u);
        std::fill(slot.begin(), slot.begin() + static_cast<std::ptrdiff_t>(w1_bytes), pack_nibbles(1u, 1u));
        std::fill(slot.begin() + static_cast<std::ptrdiff_t>(w1_bytes),
                  slot.begin() + static_cast<std::ptrdiff_t>(w1_bytes +
                      static_cast<size_t>(set.inter) * (set.latent / 32u)), 127u);
    }
}

std::vector<double> fp64_reference(const ExpertSet& set,
                                   const float* inputs,
                                   uint32_t batch,
                                   uint32_t count,
                                   float clamp_scale) {
    std::vector<double> result(static_cast<size_t>(batch) * set.latent, 0.0);
    const size_t w1_bytes = static_cast<size_t>(set.inter) * (set.latent / 2u);
    const size_t w1_scale_bytes = static_cast<size_t>(set.inter) * (set.latent / 32u);
    const size_t w2_bytes = static_cast<size_t>(set.latent) * (set.inter / 2u);
    for (uint32_t b = 0; b < batch; ++b) {
        std::vector<double> hidden(set.inter);
        for (uint32_t e = 0; e < count; ++e) {
            const uint8_t* slot = set.pointers[e];
            const uint8_t* w1 = slot;
            const uint8_t* w1_scale = w1 + w1_bytes;
            const uint8_t* w2 = w1_scale + w1_scale_bytes;
            const uint8_t* w2_scale = w2 + w2_bytes;
            const float* x = inputs + static_cast<size_t>(b) * set.latent;
            for (uint32_t row = 0; row < set.inter; ++row) {
                double sum = 0.0;
                const uint8_t* row_weight = w1 + static_cast<size_t>(row) * (set.latent / 2u);
                const uint8_t* row_scale = w1_scale + static_cast<size_t>(row) * (set.latent / 32u);
                for (uint32_t k = 0; k < set.latent; ++k) {
                    const uint8_t packed = row_weight[k / 2u];
                    const uint8_t code = (k & 1u) == 0u ? packed & 0x0Fu : packed >> 4;
                    sum += e2m1_to_double(code) * ue8m0_to_double(row_scale[k / 32u]) *
                           static_cast<double>(x[k]);
                }
                double activation = sum;
                if (clamp_scale > 0.0f) {
                    const double c = clamp_scale;
                    activation = c * std::tanh(sum / c);
                }
                hidden[row] = std::max(0.0, activation);
                hidden[row] *= hidden[row];
            }
            for (uint32_t row = 0; row < set.latent; ++row) {
                double sum = 0.0;
                const uint8_t* row_weight = w2 + static_cast<size_t>(row) * (set.inter / 2u);
                const uint8_t* row_scale = w2_scale + static_cast<size_t>(row) * (set.inter / 32u);
                for (uint32_t k = 0; k < set.inter; ++k) {
                    const uint8_t packed = row_weight[k / 2u];
                    const uint8_t code = (k & 1u) == 0u ? packed & 0x0Fu : packed >> 4;
                    sum += e2m1_to_double(code) * ue8m0_to_double(row_scale[k / 32u]) * hidden[k];
                }
                result[static_cast<size_t>(b) * set.latent + row] +=
                    static_cast<double>(set.weights[e]) * sum;
            }
        }
    }
    return result;
}

struct ErrorStats {
    double max_relative{};
    double cosine{};
};

ErrorStats compare(const std::vector<float>& actual, const std::vector<double>& expected) {
    require(actual.size() == expected.size(), "result shape mismatch");
    double max_abs = 0.0;
    for (double value : expected) max_abs = std::max(max_abs, std::fabs(value));
    double max_relative = 0.0;
    double dot = 0.0;
    double actual_norm = 0.0;
    double expected_norm = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i];
        const double e = expected[i];
        const double abs_error = std::fabs(a - e);
        const double denominator = std::max(std::fabs(e), max_abs * 1.0e-2);
        if (denominator > 0.0) max_relative = std::max(max_relative, abs_error / denominator);
        dot += a * e;
        actual_norm += a * a;
        expected_norm += e * e;
    }
    const double cosine = (actual_norm == 0.0 || expected_norm == 0.0)
                              ? ((actual_norm == expected_norm) ? 1.0 : 0.0)
                              : dot / std::sqrt(actual_norm * expected_norm);
    return {max_relative, cosine};
}

std::vector<float> make_inputs(uint32_t latent, uint32_t batch, uint32_t seed, bool negative = false) {
    std::vector<float> inputs(static_cast<size_t>(latent) * batch);
    std::mt19937 rng(seed);
    for (float& value : inputs) {
        const float z = portable_normal(rng);
        value = negative ? -1.0f - std::fabs(z) : z;
    }
    return inputs;
}

void run_case(uint32_t latent, uint32_t inter, uint32_t count, uint32_t batch) {
    auto set = make_experts(latent, inter, count, latent + inter + count);
    auto inputs = make_inputs(latent, batch, 812u + latent + count);
    const auto gold = fp64_reference(set, inputs.data(), batch, count, 16.0f);
    const std::array<CpuMxfp4Isa, 4> candidates{
        CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma, CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni,
    };
    for (CpuMxfp4Isa isa : candidates) {
        if (!cpu_mxfp4_isa_supported(isa)) continue;
        CpuMxfp4Pool pool(isa);
        pool.init(1u, isa);
        std::vector<float> result(gold.size());
        const auto start = std::chrono::steady_clock::now();
        pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), count,
                             inputs.data(), result.data(), batch, latent, inter);
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const ErrorStats stats = compare(result, gold);
        const double throughput = static_cast<double>(set.slot_bytes) * count / elapsed / 1.0e9;
        const double ms_per_expert = elapsed * 1000.0 / count;
        std::cout << "shape=" << latent << "x" << inter << " K=" << count << " B=" << batch
                  << " isa=" << cpu_mxfp4_isa_name(isa)
                  << " max_rel=" << stats.max_relative << " cosine=" << stats.cosine
                  << " GB/s=" << throughput << " ms/expert=" << ms_per_expert << '\n';
        require(stats.cosine > 0.999, "MXFP4 cosine parity below 0.999");
        if (isa == CpuMxfp4Isa::Scalar) {
            require(stats.max_relative < 1.0e-5, "scalar FP32 max relative error exceeds 1e-5");
        }
        if (batch == 1u && count == 10u) {
            const std::vector<float> synchronous = result;
            pool.submit(set.pointers.data(), set.slot_bytes, set.weights.data(), count,
                        inputs.data(), result.data(), batch, latent, inter);
            pool.wait();
            require(result == synchronous, "async and synchronous MXFP4 results are not deterministic");
        }
    }
}

void test_scale_and_activation_edges() {
    require(cpu_mxfp4_ue8m0_to_f32(0u) == std::ldexp(1.0f, -127), "UE8M0 exponent zero is wrong");
    require(cpu_mxfp4_ue8m0_to_f32(1u) == std::ldexp(1.0f, -126), "UE8M0 exponent one is wrong");
    require(cpu_mxfp4_ue8m0_to_f32(127u) == 1.0f, "UE8M0 exponent 127 is wrong");
    require(cpu_mxfp4_ue8m0_to_f32(140u) == 8192.0f, "UE8M0 exponent 140 is wrong");
    require(cpu_mxfp4_ue8m0_to_f32(255u) == 0.0f, "UE8M0 NaN guard is wrong");
    require(cpu_mxfp4_clamped_relu2(-4.0f) == 0.0f, "negative clamped ReLU2 is nonzero");
    require(cpu_mxfp4_clamped_relu2(1000.0f) > 255.99f, "clamped ReLU2 fails to saturate");
    require(cpu_mxfp4_clamped_relu2(3.0f, 0.0f) == 9.0f, "unclamped ReLU2 path is wrong");

    auto edge_set = make_experts(64u, 128u, 1u, 5u, true);
    auto edge_input = make_inputs(64u, 1u, 73u);
    const auto edge_gold = fp64_reference(edge_set, edge_input.data(), 1u, 1u, 16.0f);
    // Extreme 8192x scale jumps inside W1 can flip a near-zero ReLU^2 unit under Q8_0 input
    // quantization; verify strict >0.9999 parity under exact FP32 W1 and finite >0.98 under Q8_0.
    const char* prev_exact = std::getenv("EXTENSA_CPU_MXFP4_EXACT_W1");
    const std::string saved_exact = prev_exact ? prev_exact : "";
    const bool had_exact = prev_exact != nullptr;
    struct RestoreExactEnv {
        bool had;
        std::string val;
        ~RestoreExactEnv() {
            if (had) extensa::compat::set_env("EXTENSA_CPU_MXFP4_EXACT_W1", val.c_str());
            else extensa::compat::unset_env("EXTENSA_CPU_MXFP4_EXACT_W1");
        }
    } exact_guard{had_exact, saved_exact};
    for (bool exact_w1 : {false, true}) {
        extensa::compat::set_env("EXTENSA_CPU_MXFP4_EXACT_W1", exact_w1 ? "1" : "0");
        for (CpuMxfp4Isa isa : {CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma,
                                CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni}) {
            if (!cpu_mxfp4_isa_supported(isa)) continue;
            CpuMxfp4Pool edge_pool(isa);
            edge_pool.init(1u, isa);
            std::vector<float> edge_result(64u);
            edge_pool.compute_experts(edge_set.pointers.data(), edge_set.slot_bytes, edge_set.weights.data(), 1u,
                                      edge_input.data(), edge_result.data(), 1u, 64u, 128u);
            for (float v : edge_result) require(std::isfinite(v), "UE8M0 edge-scale produced non-finite output");
            const ErrorStats edge_stats = compare(edge_result, edge_gold);
            const double min_cos = (isa == CpuMxfp4Isa::Scalar || exact_w1) ? 0.9999 : 0.98;
            require(edge_stats.cosine > min_cos,
                    std::string("UE8M0 edge-scale MXFP4 parity below ") + std::to_string(min_cos) +
                        " (got " + std::to_string(edge_stats.cosine) + ")");
            if (isa == CpuMxfp4Isa::Scalar) {
                require(edge_stats.max_relative < 1.0e-5, "scalar UE8M0 edge-scale error exceeds 1e-5");
            }
        }
    }
    if (had_exact) extensa::compat::set_env("EXTENSA_CPU_MXFP4_EXACT_W1", saved_exact.c_str());
    else extensa::compat::unset_env("EXTENSA_CPU_MXFP4_EXACT_W1");

    auto set = make_experts(64u, 128u, 1u, 5u, true);
    set_all_positive(set);
    auto negative_input = make_inputs(64u, 1u, 1u, true);
    std::vector<float> output(64u);
    CpuMxfp4Pool pool(CpuMxfp4Isa::Scalar);
    pool.init(1u, CpuMxfp4Isa::Scalar);
    pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 1u,
                         negative_input.data(), output.data(), 1u, 64u, 128u);
    for (float value : output) require(value == 0.0f, "negative-only W1 did not produce zero ReLU2");

    auto large_input = make_inputs(64u, 1u, 2u);
    std::fill(large_input.begin(), large_input.end(), 100.0f);
    pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 1u,
                         large_input.data(), output.data(), 1u, 64u, 128u);
    for (float value : output) require(std::isfinite(value), "large-input clamp produced a non-finite output");

    const auto gold_unclamped = fp64_reference(set, large_input.data(), 1u, 1u, 0.0f);
    for (CpuMxfp4Isa isa : {CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma,
                            CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni}) {
        if (!cpu_mxfp4_isa_supported(isa)) continue;
        CpuMxfp4Pool unclamped_pool(isa);
        unclamped_pool.init(1u, isa);
        unclamped_pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 1u,
                                       large_input.data(), output.data(), 1u, 64u, 128u, 0.0f);
        const ErrorStats stats = compare(output, gold_unclamped);
        require(stats.cosine > 0.999, "unclamped MXFP4 cosine parity below 0.999");
        if (isa == CpuMxfp4Isa::Scalar) {
            require(stats.max_relative < 1.0e-5, "scalar unclamped ReLU2 differs from FP64 gold");
        }
    }
}

void test_batch_bf16_and_pool() {
    auto set = make_experts(64u, 128u, 10u, 91u);
    auto inputs = make_inputs(64u, 4u, 17u);
    const auto gold = fp64_reference(set, inputs.data(), 4u, 10u, 16.0f);
    CpuMxfp4Pool pool(CpuMxfp4Isa::Scalar);
    pool.init(4u, CpuMxfp4Isa::Scalar);
    std::vector<float> synchronous(gold.size());
    std::vector<float> asynchronous(gold.size());
    pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 10u,
                         inputs.data(), synchronous.data(), 4u, 64u, 128u);
    pool.submit(set.pointers.data(), set.slot_bytes, set.weights.data(), 10u,
                inputs.data(), asynchronous.data(), 4u, 64u, 128u);
    pool.wait();
    require(synchronous == asynchronous, "async and synchronous pool results are not deterministic");
    require(compare(synchronous, gold).max_relative < 1.0e-5, "B=4 scalar result differs from FP64 gold");

    const CpuMxfp4Isa fast_isa = extensa::ops::cpu_mxfp4_best_isa();
    if (fast_isa != CpuMxfp4Isa::Scalar) {
        CpuMxfp4Pool fast_pool(fast_isa);
        fast_pool.init(4u, fast_isa);
        fast_pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 10u,
                                  inputs.data(), synchronous.data(), 4u, 64u, 128u);
        fast_pool.submit(set.pointers.data(), set.slot_bytes, set.weights.data(), 10u,
                         inputs.data(), asynchronous.data(), 4u, 64u, 128u);
        fast_pool.wait();
        require(synchronous == asynchronous, "fast async and sync pool results are not deterministic");
        require(compare(synchronous, gold).cosine > 0.999,
                "fast multi-threaded MXFP4 cosine parity below 0.999");
    }

    std::vector<uint16_t> bf16(inputs.size());
    std::vector<float> rounded(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        uint32_t bits = std::bit_cast<uint32_t>(inputs[i]);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        bf16[i] = static_cast<uint16_t>(bits >> 16);
        rounded[i] = std::bit_cast<float>(static_cast<uint32_t>(bf16[i]) << 16);
    }
    const auto bf16_gold = fp64_reference(set, rounded.data(), 4u, 10u, 16.0f);
    pool.compute_experts_bf16(set.pointers.data(), set.slot_bytes, set.weights.data(), 10u,
                              bf16.data(), asynchronous.data(), 4u, 64u, 128u);
    require(compare(asynchronous, bf16_gold).max_relative < 1.0e-5, "BF16 input conversion differs from gold");
}

// Benchmark sparse w2 zero-block skipping at controlled ReLU^2 sparsity levels.
// W1 rows are filled with all-positive (nibble=1, +0.5) or all-negative
// (nibble=9, -0.5) E2M1 weights; with positive inputs, negative rows produce
// negative pre-activations that Clamped ReLU^2 zeroes exactly, giving precise
// group-level sparsity control.
void test_sparse_mxfp4_benchmark() {
    constexpr uint32_t kLatent = 768u;
    constexpr uint32_t kInter = 4096u;
    constexpr uint32_t kGroups = kInter / 32u;  // 128 groups

    std::cout << "\nSparse w2 benchmark (shape=" << kLatent << "x" << kInter << "):\n";
    std::cout << "  sparsity  isa        us/expert  (relative to 0%)\n";

    for (CpuMxfp4Isa isa : {CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma,
                            CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni}) {
        if (!cpu_mxfp4_isa_supported(isa)) continue;
        double baseline_us = 0.0;
        for (uint32_t sparse_pct : {0u, 50u, 70u, 85u}) {
            const uint32_t zero_groups = (kGroups * sparse_pct) / 100u;
            ExpertSet set;
            set.latent = kLatent;
            set.inter = kInter;
            set.slot_bytes = cpu_mxfp4_expert_slot_bytes(kLatent, kInter);
            set.storage.resize(1u);
            set.pointers.resize(1u);
            set.weights.resize(1u, 1.0f);
            auto& slot = set.storage[0];
            slot.resize(set.slot_bytes);
            const size_t w1_bytes = static_cast<size_t>(kInter) * (kLatent / 2u);
            const size_t w1_scale_bytes = static_cast<size_t>(kInter) * (kLatent / 32u);
            const size_t w2_bytes = static_cast<size_t>(kLatent) * (kInter / 2u);
            // W1: first (kGroups - zero_groups) groups all-positive, rest all-negative.
            for (uint32_t row = 0; row < kInter; ++row) {
                const bool positive = (row / 32u) < (kGroups - zero_groups);
                const uint8_t nib = positive ? 1u : 9u;  // +0.5 or -0.5
                uint8_t* row_ptr = slot.data() + static_cast<size_t>(row) * (kLatent / 2u);
                std::memset(row_ptr, pack_nibbles(nib, nib), kLatent / 2u);
            }
            std::memset(slot.data() + w1_bytes, 127u, w1_scale_bytes);
            // W2: random nibbles, scale 127.
            std::mt19937 rng(1234u + sparse_pct);
            std::uniform_int_distribution<uint32_t> nibble(0u, 15u);
            uint8_t* w2_ptr = slot.data() + w1_bytes + w1_scale_bytes;
            for (size_t i = 0; i < w2_bytes; ++i) {
                w2_ptr[i] = pack_nibbles(static_cast<uint8_t>(nibble(rng)),
                                          static_cast<uint8_t>(nibble(rng)));
            }
            std::memset(w2_ptr + w2_bytes, 127u,
                        static_cast<size_t>(kLatent) * (kInter / 32u));
            set.pointers[0] = slot.data();

            // Positive inputs so negative W1 rows clamp to zero.
            std::vector<float> inputs(kLatent, 0.5f);
            std::vector<float> output(kLatent, 0.0f);

            CpuMxfp4Pool pool(isa);
            pool.init(1u, isa);
            // Warmup.
            pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 1u,
                                 inputs.data(), output.data(), 1u, kLatent, kInter);
            constexpr int kIters = 20;
            const auto start = std::chrono::steady_clock::now();
            for (int it = 0; it < kIters; ++it) {
                pool.compute_experts(set.pointers.data(), set.slot_bytes, set.weights.data(), 1u,
                                     inputs.data(), output.data(), 1u, kLatent, kInter);
            }
            const double elapsed_us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                    .count() / kIters;
            if (sparse_pct == 0u) baseline_us = elapsed_us;
            const double rel = baseline_us > 0.0 ? elapsed_us / baseline_us : 1.0;
            std::cout << "  " << sparse_pct << "%       " << cpu_mxfp4_isa_name(isa);
            if (std::string(cpu_mxfp4_isa_name(isa)).size() < 10) std::cout << " ";
            std::cout << "   " << elapsed_us << " us   (" << rel << "x)\n";
        }
    }
}

}  // namespace

void test_mistral5_cpu_mxfp4() {
    std::cout << "CPU MXFP4 available:";
    for (CpuMxfp4Isa isa : {CpuMxfp4Isa::Scalar, CpuMxfp4Isa::Avx2Fma,
                            CpuMxfp4Isa::AvxVnni, CpuMxfp4Isa::Avx512Vnni}) {
        if (cpu_mxfp4_isa_supported(isa)) std::cout << ' ' << cpu_mxfp4_isa_name(isa);
    }
    std::cout << '\n';
    test_scale_and_activation_edges();
    run_case(768u, 4096u, 1u, 1u);
    run_case(768u, 4096u, 10u, 1u);
    run_case(1536u, 7168u, 1u, 1u);
    run_case(1536u, 7168u, 10u, 1u);
    run_case(64u, 128u, 10u, 4u);
    test_batch_bf16_and_pool();
    test_sparse_mxfp4_benchmark();
    std::cout << "[PASS] All CPU MXFP4 tests passed\n";
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main() {
    try {
        test_mistral5_cpu_mxfp4();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "CPU MXFP4 test failure: " << error.what() << '\n';
        return 1;
    }
}
#endif
