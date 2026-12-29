// CPU-only Mistral 5 MTP and LoRA reference tests.
// Standalone: g++ -O2 -std=c++20 -pthread -Iinclude tests/test_mistral5_mtp_lora.cpp src/models/mistral5/{config,weights,mtp,lora}.cpp src/core/{json,safetensors,expert_store}.cpp -o /tmp/m5_mtp_lora

#include "extensa/core/safetensors.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/mistral5/lora.hpp"
#include "extensa/ops/tensor_views.hpp"
#include "extensa/models/mistral5/mtp.hpp"
#include "extensa/models/mistral5/weights.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace m5 = extensa::models::mistral5;
using extensa::DType;

int g_failures = 0;

#define CHECK(condition)                                                                                  \
    do {                                                                                                  \
        if (!(condition)) {                                                                               \
            std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #condition);                   \
            ++g_failures;                                                                                 \
        }                                                                                                 \
    } while (false)

void check_near(double actual, double expected, double tolerance, const char* label) {
    if (std::fabs(actual - expected) <= tolerance) return;
    std::fprintf(stderr, "  FAIL %s: got %.12g expected %.12g (tol %.3g)\n",
                 label, actual, expected, tolerance);
    ++g_failures;
}

uint16_t to_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

float rms(std::span<const float> x, std::span<const float> gamma, size_t i, double eps) {
    double squares = 0.0;
    for (float value : x) squares += static_cast<double>(value) * value;
    return static_cast<float>(static_cast<double>(x[i]) / std::sqrt(squares / x.size() + eps) * gamma[i]);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() /
               ("extensa-m5-mtp-lora-" + std::to_string(std::rand()) + "-" + std::to_string(std::rand()));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

struct FixtureTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> f32;
};

void write_adapter(const std::filesystem::path& dir,
                   const std::string& config,
                   const std::vector<FixtureTensor>& tensors) {
    std::ofstream(dir / "adapter_config.json", std::ios::binary) << config;
    std::string header = "{";
    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const FixtureTensor& tensor = tensors[i];
        uint64_t elements = 1;
        header += i ? "," : "";
        header += "\"" + tensor.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t j = 0; j < tensor.shape.size(); ++j) {
            if (j) header += ",";
            header += std::to_string(tensor.shape[j]);
            elements *= static_cast<uint64_t>(tensor.shape[j]);
        }
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
                  std::to_string(offset + elements * sizeof(float)) + "]}";
        offset += elements * sizeof(float);
    }
    header += "}";
    std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
    const uint64_t header_size = header.size();
    out.write(reinterpret_cast<const char*>(&header_size), sizeof(header_size));
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const FixtureTensor& tensor : tensors) {
        out.write(reinterpret_cast<const char*>(tensor.f32.data()),
                  static_cast<std::streamsize>(tensor.f32.size() * sizeof(float)));
    }
}

FixtureTensor f32_tensor(std::string name, std::vector<int64_t> shape, std::vector<float> values) {
    return {std::move(name), std::move(shape), std::move(values)};
}

void test_mtp_math_and_cache() {
    constexpr size_t dim = 4;
    const std::array<float, dim> embed{1.0f, -2.0f, 0.5f, 3.0f};
    const std::array<float, dim> hidden{-0.25f, 1.5f, 2.0f, -1.0f};
    const std::array<float, dim> norm_e{1.0f, 0.5f, 1.5f, 0.75f};
    const std::array<float, dim> norm_h{0.25f, 1.25f, 0.5f, 2.0f};
    std::vector<float> concat;
    std::string err;
    CHECK(m5::mtp_concat_norm_cpu(embed, hidden, norm_e, norm_h, 1e-5f, concat, err));
    std::vector<double> gold(2 * dim);
    for (size_t i = 0; i < dim; ++i) {
        gold[i] = rms(embed, norm_e, i, 1e-5);
        gold[dim + i] = rms(hidden, norm_h, i, 1e-5);
        check_near(concat[i], gold[i], 1e-6, "MTP embedding-first concat");
        check_near(concat[dim + i], gold[dim + i], 1e-6, "MTP hidden-second concat");
    }

    std::vector<float> linear(dim * 2 * dim);
    for (size_t row = 0; row < dim; ++row) {
        for (size_t col = 0; col < 2 * dim; ++col) {
            linear[row * 2 * dim + col] = static_cast<float>((row + 1) * (col + 1)) / 7.0f;
        }
    }
    std::array<float, dim * 256> wk{};
    std::array<float, dim * 256> wv{};
    std::array<float, dim * 128> indexer_wk{};
    std::array<float, dim> attention_norm{1.0f, 0.8f, 1.2f, 0.9f};
    std::array<float, 128> indexer_norm_weight{};
    std::array<float, 128> indexer_norm_bias{};
    std::fill(indexer_norm_weight.begin(), indexer_norm_weight.end(), 1.0f);
    for (size_t i = 0; i < wk.size(); ++i) {
        wk[i] = static_cast<float>(i % 11) * 0.002f;
        wv[i] = static_cast<float>(i % 7) * -0.003f;
    }
    for (size_t i = 0; i < indexer_wk.size(); ++i) indexer_wk[i] = static_cast<float>(i % 13) * 0.004f;
    const m5::MtpReferenceInput input{
        embed, hidden, norm_e, norm_h, linear, attention_norm, wk, wv, indexer_wk,
        indexer_norm_weight, indexer_norm_bias, 1e-5f, 1e-6f, 0};

    m5::Mistral5MtpDrafter keys_only;
    m5::Mistral5MtpDrafter full_draft;
    m5::MtpReferenceResult key_result;
    m5::MtpReferenceResult full_result;
    uint32_t attention_calls = 0;
    uint32_t moe_calls = 0;
    uint32_t lm_calls = 0;
    const m5::MtpPostOps post_ops{
        [&](std::span<const float>, std::string&) { ++attention_calls; return true; },
        [&](std::span<const float>, std::string&) { ++moe_calls; return true; },
        [&](std::span<const float>, std::string&) { ++lm_calls; return true; }};
    CHECK(keys_only.single_step_reference(input, m5::MtpStepMode::KeysOnly, key_result, err));
    CHECK(attention_calls == 0 && moe_calls == 0 && lm_calls == 0);
    CHECK(!key_result.attention_and_wo_ran && !key_result.moe_ran && !key_result.lm_head_ran);
    CHECK(full_draft.single_step_reference(input, m5::MtpStepMode::FullDraft, full_result, err, post_ops));
    CHECK(attention_calls == 1 && moe_calls == 1 && lm_calls == 1);
    CHECK(full_result.attention_and_wo_ran && full_result.moe_ran && full_result.lm_head_ran);
    CHECK(std::memcmp(&key_result.kv_row, &full_result.kv_row, sizeof(m5::MtpKvRow)) == 0);
    CHECK(keys_only.kv_len() == 1 && full_draft.kv_len() == 1);

    std::array<double, dim> gold_x{};
    for (size_t row = 0; row < dim; ++row) {
        for (size_t col = 0; col < 2 * dim; ++col) {
            gold_x[row] += static_cast<double>(linear[row * 2 * dim + col]) * gold[col];
        }
        check_near(key_result.x_mtp[row], gold_x[row], 1e-6, "MTP linear FP64 gold");
    }
    std::array<double, dim> swapped{};
    for (size_t row = 0; row < dim; ++row) {
        for (size_t col = 0; col < 2 * dim; ++col) {
            swapped[row] += static_cast<double>(linear[row * 2 * dim + col]) * gold[(col + dim) % (2 * dim)];
        }
    }
    double swapped_distance = 0.0;
    for (size_t i = 0; i < dim; ++i) swapped_distance += std::fabs(gold_x[i] - swapped[i]);
    CHECK(swapped_distance > 0.1);

    for (uint32_t accepted = 0; accepted <= 3; ++accepted) {
        m5::Mistral5MtpDrafter rollback;
        for (uint64_t pos = 0; pos < 4; ++pos) {
            m5::MtpKvRow row{};
            row.kv.k[0] = static_cast<uint16_t>(pos + 1);
            CHECK(rollback.append_kv(pos, row, err));
        }
        CHECK(rollback.rollback_kv(accepted, err));
        CHECK(rollback.kv_len() == accepted);
        CHECK(!rollback.rollback_kv(5, err));
    }

    m5::Mistral5MtpDrafter adaptive;
    CHECK(adaptive.set_min_draft_prob(0.25f, err));
    CHECK(adaptive.set_max_depth(3, err));
    const std::array<float, 3> confidence{0.8f, 0.2f, 0.9f};
    CHECK(adaptive.accepted_confident_drafts(confidence) == 1);
    CHECK(adaptive.set_max_depth(1, err));
    CHECK(adaptive.accepted_confident_drafts(confidence) == 1);
    CHECK(!adaptive.set_min_draft_prob(1.1f, err));
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram(8ull << 30) == 0);
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram(12ull << 30) == 0);
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram(16ull << 30) == 2);
    CHECK(m5::Mistral5MtpDrafter::default_depth_for_vram(32ull << 30) == 3);

    CHECK(m5::MtpSpecCostModel::cold_expert_union(2) == 560);
    CHECK(m5::MtpSpecCostModel::cold_expert_union(60) == 14336);
    m5::MtpSpecCost cost{10.0, 1.0, 1.0, 0.001, 0.5, 512, 10, 28};
    const std::array<double, 4> accepted_tokens{0.0, 1.0, 2.0, 2.5};
    CHECK(m5::MtpSpecCostModel::recommend_depth(3, accepted_tokens, cost) == 3);
    cost.miss_per_expert_ms = 1.0;
    CHECK(m5::MtpSpecCostModel::recommend_depth(3, accepted_tokens, cost) == 0);
}

void test_suffix_drafter() {
    m5::SuffixDrafter drafter;
    std::vector<int32_t> out(5);
    std::vector<int32_t> history{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3};
    CHECK(drafter.draft(history, 9, out) == 0);
    CHECK(drafter.draft(history, 4, out) == 5);
    CHECK((out == std::vector<int32_t>{5, 6, 7, 8, 9}));
    CHECK(drafter.draft(history, 4, std::span(out).first(2)) == 2);
    CHECK(drafter.draft(history, 4, {}) == 0);
    // A rejected draft asks for a longer match, full acceptance forgives it.
    drafter.report(5, 0);
    CHECK(drafter.draft(history, 4, out) == 0);
    drafter.report(5, 5);
    CHECK(drafter.draft(history, 4, out) == 5);
    // The latest occurrence wins, and a draft never runs past the anchor.
    history.insert(history.end(), {4, 7, 1, 2, 3});
    CHECK(drafter.draft(history, 4, out) == 5);
    CHECK((out == std::vector<int32_t>{7, 1, 2, 3, 4}));
    drafter.clear();
    history = {1, 2};
    CHECK(drafter.draft(history, 3, out) == 0);
    history = {5, 5, 5, 5, 5};
    CHECK(drafter.draft(history, 5, out) == 1 && out[0] == 5);
}

void test_lora_mapping_merge_and_scales() {
    TempDir dir;
    const std::string config =
        R"({"peft_type":"LORA","r":1,"lora_alpha":1,"target_modules":["q_proj","in_proj"],)"
        R"("rank_pattern":{"attention.wq":1},"alpha_pattern":{"attention.wq":2}})";
    std::vector<float> ones32(32, 1.0f);
    std::vector<float> scale300(32, 300.0f);
    std::vector<float> fused_b{1, 2, 3, 4, 5, 6};
    std::vector<FixtureTensor> tensors{
        f32_tensor("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", {1, 32}, ones32),
        f32_tensor("base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", {2, 1}, {2, 3}),
        f32_tensor("base_model.model.model.layers.1.attention.in_proj.lora_A.weight", {1, 32}, ones32),
        f32_tensor("base_model.model.model.layers.1.attention.in_proj.lora_B.weight", {6, 1}, fused_b),
        f32_tensor("base_model.model.model.layers.2.self_attn.v_proj.lora_A.weight", {1, 32}, scale300),
        f32_tensor("base_model.model.model.layers.2.self_attn.v_proj.lora_B.weight", {1, 1}, {1.0f}),
        f32_tensor("base_model.model.model.layers.4.mlp.experts.0.w1.lora_A.weight", {1, 32}, ones32),
        f32_tensor("base_model.model.model.layers.4.mlp.experts.0.w1.lora_B.weight", {2, 1}, {1, 1}),
    };
    write_adapter(dir.path, config, tensors);

    m5::Mistral5Config model_config;
    model_config.gdp.n_qk_heads = 1;
    model_config.gdp.n_v_heads = 1;
    model_config.gdp.qk_head_dim = 1;
    model_config.gdp.v_head_dim = 1;
    model_config.gdp.num_householder = 1;

    m5::Mistral5LoraAdapter adapter;
    std::string err;
    CHECK(!adapter.load(dir.path.string(), 1.0f, err, false, &model_config));
    CHECK(err.find("routed-expert") != std::string::npos);
    CHECK(adapter.load(dir.path.string(), 1.0f, err, true, &model_config));
    CHECK(adapter.skipped_tensor_count() == 2);
    CHECK(adapter.pair_count() == 8);  // q projection, six fused slices, and the scaled V projection
    CHECK(adapter.config().r == 1 && adapter.config().lora_alpha == 1.0f);
    CHECK(adapter.config().target_modules.size() == 2);
    CHECK(adapter.config().rank_pattern.contains("attention.wq"));
    CHECK(adapter.config().alpha_pattern.contains("attention.wq"));
    CHECK(adapter.find("layers.0.attention.wq.weight") != nullptr);
    CHECK(adapter.find("layers.0.attention.wq.weight")->scale == 2.0f);
    CHECK(m5::map_mistral5_lora_target("base_model.model.model.layers.7.self_attn.k_proj") ==
          "layers.7.attention.wk.weight");
    CHECK(m5::map_mistral5_lora_target("model.layers.7.mlp.shared_experts.up_proj") ==
          "layers.7.shared_experts.w1.weight");
    CHECK(m5::map_mistral5_lora_target("layers.7.mlp.linear_fc2") == "layers.7.ffn.ffn.w2.weight");
    CHECK(m5::map_mistral5_lora_target("mtp_layers.0.self_attn.q_proj") ==
          "mtp_layers.0.attention.wq.weight");
    CHECK(m5::map_mistral5_lora_target("layers.7.mlp.routed_expert.down_proj") ==
          "layers.7.routed_expert_down_proj.weight");

    std::array<uint16_t, 64> base_q{};
    std::vector<float> merged_q;
    CHECK(adapter.merge_to_fp32("layers.0.attention.wq.weight", base_q, 2, 32, merged_q, err));
    for (size_t i = 0; i < 32; ++i) {
        check_near(merged_q[i], 4.0, 1e-6, "FP32 q LoRA merge");
        check_near(merged_q[32 + i], 6.0, 1e-6, "FP32 q LoRA merge");
    }
    CHECK(adapter.was_merged("layers.0.attention.wq.weight"));

    const char* names[] = {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"};
    for (size_t section = 0; section < std::size(names); ++section) {
        const std::string target = "layers.1.attention." + std::string(names[section]) + ".weight";
        std::array<uint16_t, 32> base{};
        std::vector<float> merged;
        CHECK(adapter.merge_to_fp32(target, base, 1, 32, merged, err));
        const double fused_gold = static_cast<double>(fused_b[section]) * (section == 0 ? 2.0 : 1.0);
        check_near(merged[0], fused_gold, 1e-6, "fused B-slicer FP64 gold");
        check_near(merged[31], fused_gold, 1e-6, "fused B-slicer final column");
        CHECK(adapter.was_merged(target));
    }

    std::array<uint16_t, 32> base_v{};
    base_v.fill(to_bf16(0.4f));
    m5::Mistral5MxFp8Matrix quantized;
    CHECK(adapter.quantize_merged_mxfp8("layers.2.attention.wv.weight", base_v, 1, 32, quantized, err));
    const float old_scale = 0.5f;
    const float merged_value = m5::bf16_to_f32(base_v[0]) + 300.0f;
    const float old_reconstructed =
        extensa::models::mistral5::e4m3_to_f32(extensa::models::mistral5::f32_to_e4m3(merged_value / old_scale)) *
        old_scale;
    const float new_scale = extensa::models::mistral5::ue8m0_to_f32(quantized.ue8m0[0]);
    const float new_reconstructed =
        extensa::models::mistral5::e4m3_to_f32(quantized.e4m3[0]) * new_scale;
    CHECK(quantized.ue8m0[0] == 127);  // fresh block scale is 1.0, not the stale 0.5
    check_near(new_reconstructed, merged_value, 16.0, "fresh merged MXFP8 scale");
    CHECK(std::fabs(old_reconstructed - merged_value) > 70.0f);
    CHECK(!adapter.quantize_merged_mxfp8("layers.3.attention.wq.weight", base_v, 1, 32, quantized, err));

    // Verify Mistral 5 inherits kit::LoraMerger fail-fast PEFT guards (use_dora, fan_in_fan_out, modules_to_save).
    for (const char* bad_cfg : {
             R"({"peft_type":"LORA","r":1,"lora_alpha":1,"use_dora":true})",
             R"({"peft_type":"LORA","r":1,"lora_alpha":1,"fan_in_fan_out":true})",
             R"({"peft_type":"LORA","r":1,"lora_alpha":1,"modules_to_save":["lm_head"]})",
         }) {
        TempDir bad_dir;
        write_adapter(bad_dir.path, bad_cfg,
                      {f32_tensor("layers.0.attention.wq.lora_A.weight", {1, 32}, ones32),
                       f32_tensor("layers.0.attention.wq.lora_B.weight", {2, 1}, {1, 1})});
        m5::Mistral5LoraAdapter bad_adapter;
        std::string bad_err;
        CHECK(!bad_adapter.load(bad_dir.path.string(), 1.0f, bad_err, false, &model_config));
        CHECK(bad_err.find("unsupported LoRA feature") != std::string::npos);
    }

    // Verify fused-key rank_pattern / alpha_pattern fallback (pre-slice fused key `attention.in_proj`).
    {
        TempDir fused_dir;
        const std::string fcfg = R"({
            "peft_type": "LORA",
            "r": 2,
            "lora_alpha": 2.0,
            "rank_pattern": {"attention.in_proj": 1},
            "alpha_pattern": {"attention.in_proj": 4.0}
        })";
        write_adapter(fused_dir.path, fcfg, {
            f32_tensor("layers.1.attention.in_proj.lora_A.weight", {1, 32}, ones32),
            f32_tensor("layers.1.attention.in_proj.lora_B.weight", {6, 1}, fused_b),
        });
        m5::Mistral5LoraAdapter fadapter;
        std::string ferr;
        CHECK(fadapter.load(fused_dir.path.string(), 1.0f, ferr, false, &model_config));
        CHECK(fadapter.pair_count() == 6);
        const auto* wk = fadapter.find("layers.1.attention.wk.weight");
        CHECK(wk != nullptr && wk->rank == 1 && wk->alpha == 4.0f && wk->scale == 4.0f);
    }

    // Zero-LoRA (B=0) Q6 host packer identity & EXTENSA_Q6_CEIL_SCALE=0 vs 1 verification.
    {
        std::vector<uint16_t> base_bf(2048);
        std::vector<float> base_fp(2048);
        for (size_t j = 0; j < base_bf.size(); ++j) {
            // Include non-exact values between FP8 E4M3 grid points so ceil vs nearest differs cleanly.
            const float v = static_cast<float>(static_cast<int>((j * 97u) % 63u) - 31) *
                            std::ldexp(1.0f, -static_cast<int>((j / 32u) % 5u)) +
                            ((j % 32u == 0u) ? 0.37f : 0.0f);
            base_bf[j] = to_bf16(v);
            base_fp[j] = m5::bf16_to_f32(base_bf[j]);
        }
        std::vector<float> zeros_b(2, 0.0f);
        std::vector<float> ones_1024(1024, 1.0f);
        TempDir zdir;
        write_adapter(zdir.path, R"({"peft_type":"LORA","r":1,"lora_alpha":1.0})", {
            f32_tensor("layers.0.attention.wo.lora_A.weight", {1, 1024}, ones_1024),
            f32_tensor("layers.0.attention.wo.lora_B.weight", {2, 1}, zeros_b),
        });
        const char* prev_ceil = std::getenv("EXTENSA_Q6_CEIL_SCALE");
        const std::string saved_ceil = prev_ceil ? prev_ceil : "";
        const bool had_ceil = prev_ceil != nullptr;

        std::vector<uint8_t> qb_rn_base, qb_rn_zero, qb_ceil_base, qb_ceil_zero;
        std::vector<float> qs_rn_base, qs_rn_zero, qs_ceil_base, qs_ceil_zero;
        std::string qerr;

        extensa::compat::set_env("EXTENSA_Q6_CEIL_SCALE", "0");
        {
            m5::Mistral5LoraAdapter zad;
            std::vector<float> merged;
            CHECK(zad.load(zdir.path.string(), 1.0f, qerr, false, &model_config));
            CHECK(zad.merge_to_fp32("layers.0.attention.wo.weight", base_bf, 2, 1024, merged, qerr));
            CHECK(m5::pack_merged_q6(base_fp, 2, 1024, qb_rn_base, qs_rn_base, qerr));
            CHECK(m5::pack_merged_q6(merged, 2, 1024, qb_rn_zero, qs_rn_zero, qerr));
            CHECK(qb_rn_base == qb_rn_zero && qs_rn_base == qs_rn_zero);
        }

        extensa::compat::set_env("EXTENSA_Q6_CEIL_SCALE", "1");
        {
            m5::Mistral5LoraAdapter zad;
            std::vector<float> merged;
            CHECK(zad.load(zdir.path.string(), 1.0f, qerr, false, &model_config));
            CHECK(zad.merge_to_fp32("layers.0.attention.wo.weight", base_bf, 2, 1024, merged, qerr));
            CHECK(m5::pack_merged_q6(base_fp, 2, 1024, qb_ceil_base, qs_ceil_base, qerr));
            CHECK(m5::pack_merged_q6(merged, 2, 1024, qb_ceil_zero, qs_ceil_zero, qerr));
            CHECK(qb_ceil_base == qb_ceil_zero && qs_ceil_base == qs_ceil_zero);
            // Verify ceil mode produces non-clipping group scales >= nearest mode on every group.
            bool saw_ceil_up = false;
            for (size_t blk = 0; blk < 2; ++blk) {
                for (size_t g = 0; g < 32; ++g) {
                    const uint8_t s_rn = qb_rn_base[blk * 800 + 768 + g];
                    const uint8_t s_cl = qb_ceil_base[blk * 800 + 768 + g];
                    CHECK(s_cl >= s_rn && s_cl <= 0x7Eu);
                    if (s_cl > s_rn) saw_ceil_up = true;
                }
            }
            CHECK(saw_ceil_up);
        }

        if (had_ceil) extensa::compat::set_env("EXTENSA_Q6_CEIL_SCALE", saved_ceil.c_str());
        else extensa::compat::unset_env("EXTENSA_Q6_CEIL_SCALE");
    }

    // Exercise POD ops::tensor_views construction & tagging on CPU.
    {
        using namespace extensa::ops;
        DenseWeightView empty_v;
        CHECK(empty_v.empty() && empty_v.format == WeightFormat::Empty);
        uint16_t dummy_bf16 = 0;
        const auto bf_v = DenseWeightView::from_bf16(&dummy_bf16, 16, 32);
        CHECK(!bf_v.empty() && bf_v.format == WeightFormat::Bf16 && bf_v.rows == 16 && bf_v.cols == 32);
        uint8_t dummy_u8 = 0;
        float dummy_f32 = 1.0f;
        Q6Matrix q6{&dummy_u8, &dummy_f32, 64, 1024, nullptr, nullptr};
        const auto q6_v = DenseWeightView::from_q6(q6);
        CHECK(!q6_v.empty() && q6_v.format == WeightFormat::Q6_32 && q6_v.q6.blocks == &dummy_u8);
        MxFp8Matrix mx{&dummy_u8, &dummy_u8, 32, 64, nullptr, nullptr};
        const auto mx_v = DenseWeightView::from_mxfp8(mx);
        CHECK(!mx_v.empty() && mx_v.format == WeightFormat::MxFp8 && mx_v.mxfp8.data == &dummy_u8);
        MoeRoutePlanView plan{};
        Nvfp4ExpertLayout layout{};
        LinearScratch scratch{};
        std::string lerr;
        CHECK(!linear_dispatch(empty_v, nullptr, nullptr, 1, LinearMode::Decode, scratch, nullptr, lerr));
        CHECK(plan.max_unique == 0 && layout.slot_bytes == 0);
    }
}

int run_tests() {
    test_mtp_math_and_cache();
    test_suffix_drafter();
    test_lora_mapping_merge_and_scales();
    if (g_failures == 0) {
        std::printf("Mistral 5 MTP/LoRA tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "Mistral 5 MTP/LoRA tests failed: %d checks\n", g_failures);
    return 1;
}

}  // namespace

void test_mistral5_mtp_lora() {
    if (run_tests() != 0) std::abort();
}

#if !defined(EXTENSA_TEST_NO_MAIN) && !defined(EXTENSA_MODEL_MISTRAL5)
int main() { return run_tests(); }
#endif
