// CPU-only Mistral 5 MTP and LoRA reference tests.
// Standalone: g++ -O2 -std=c++20 -pthread -Iinclude tests/test_mistral5_mtp_lora.cpp src/models/mistral5/{config,weights,mtp,lora}.cpp src/core/{json,safetensors,expert_store}.cpp -o /tmp/m5_mtp_lora

#include "extensa/core/safetensors.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/kit/cuda_graph_manager.hpp"
#include "extensa/kit/model_runner.hpp"
#include "extensa/kit/moe_cache.hpp"
#include "extensa/kit/moe_mailbox.hpp"
#include "extensa/kit/workspace_binder.hpp"
#include "extensa/models/mistral5/hidden_dump.hpp"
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
    CHECK(m5::map_mistral5_lora_target("base_model.model.model.layers.5.mlp.latent_down_proj") ==
          "layers.5.routed_expert_down_proj.weight");
    CHECK(m5::map_mistral5_lora_target("base_model.model.model.layers.5.mlp.latent_up_proj") ==
          "layers.5.routed_expert_up_proj.weight");
    CHECK(m5::map_mistral5_lora_target("layers.5.latent_down_proj") ==
          "layers.5.routed_expert_down_proj.weight");
    CHECK(m5::map_mistral5_lora_target("layers.5.latent_up_proj") ==
          "layers.5.routed_expert_up_proj.weight");
    CHECK(m5::map_mistral5_lora_target("mtp_layers.0.mlp.latent_down_proj") ==
          "mtp_layers.0.routed_expert_down_proj.weight");
    CHECK(m5::map_mistral5_lora_target("mtp_layers.0.mlp.latent_up_proj") ==
          "mtp_layers.0.routed_expert_up_proj.weight");

    // Verify Unsloth mlp.latent_{down,up}_proj adapters load and merge cleanly with 0 skipped experts.
    {
        TempDir latent_dir;
        const std::string lcfg = R"({"peft_type":"LORA","r":1,"lora_alpha":2.0})";
        write_adapter(latent_dir.path, lcfg, {
            f32_tensor("base_model.model.layers.5.mlp.latent_down_proj.lora_A.weight", {1, 32}, ones32),
            f32_tensor("base_model.model.layers.5.mlp.latent_down_proj.lora_B.weight", {2, 1}, {1.5f, -0.5f}),
            f32_tensor("base_model.model.layers.5.mlp.latent_up_proj.lora_A.weight", {1, 32}, ones32),
            f32_tensor("base_model.model.layers.5.mlp.latent_up_proj.lora_B.weight", {2, 1}, {0.25f, 0.75f}),
        });
        m5::Mistral5LoraAdapter ladapter;
        std::string lerr;
        CHECK(ladapter.load(latent_dir.path.string(), 1.0f, lerr, false, &model_config));
        CHECK(ladapter.skipped_tensor_count() == 0);
        CHECK(ladapter.pair_count() == 2);
        CHECK(ladapter.find("layers.5.routed_expert_down_proj.weight") != nullptr);
        CHECK(ladapter.find("layers.5.routed_expert_up_proj.weight") != nullptr);
        std::array<uint16_t, 64> base_lat{};
        std::vector<float> merged_lat;
        CHECK(ladapter.merge_to_fp32("layers.5.routed_expert_down_proj.weight", base_lat, 2, 32, merged_lat, lerr));
        check_near(merged_lat[0], 3.0, 1e-6, "latent_down_proj alias merge row 0");
        check_near(merged_lat[32], -1.0, 1e-6, "latent_down_proj alias merge row 1");
        CHECK(ladapter.merge_to_fp32("layers.5.routed_expert_up_proj.weight", base_lat, 2, 32, merged_lat, lerr));
        check_near(merged_lat[0], 0.5, 1e-6, "latent_up_proj alias merge row 0");
        check_near(merged_lat[32], 1.5, 1e-6, "latent_up_proj alias merge row 1");
        CHECK(ladapter.verify_all_applied(lerr));
    }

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

struct MockKitEngine {
    uint32_t ctx{64};
    bool drafter{false};
    int32_t next_tok{10};
    std::vector<int32_t> scripted_spec;
    size_t spec_idx{0};
    int32_t last_fwd_tok{-1};
    uint32_t fwd_calls{0};
    uint32_t logits_requested{0};
    uint32_t prefill_calls{0};
    struct MockStats {
        uint64_t prefill_gpu_tokens{0};
        uint64_t chunk_forward_tokens{0};
    };
    MockStats st{};

    uint32_t max_ctx() const { return ctx; }
    bool has_drafter() const { return drafter; }
    const MockStats& stats() const { return st; }

    bool reset(std::string&) {
        last_fwd_tok = -1;
        return true;
    }
    bool forward_token(int32_t tok, bool compute_logits, std::string&) {
        last_fwd_tok = tok;
        ++fwd_calls;
        if (compute_logits) ++logits_requested;
        return true;
    }
    bool copy_logits_to_host(std::vector<float>& out_logits, std::string&) {
        out_logits = {static_cast<float>(last_fwd_tok), static_cast<float>(fwd_calls), 3.5f, -1.25f};
        return true;
    }
    bool sample_next(const extensa::SamplingParams&,
                     const std::vector<int32_t>&,
                     int32_t& out_tok,
                     std::string&,
                     const extensa::server::JsonGrammarRunner* = nullptr) {
        out_tok = next_tok++;
        return true;
    }
    bool forward_token_and_sample(int32_t tok,
                                  const extensa::SamplingParams&,
                                  const std::vector<int32_t>&,
                                  int32_t& out_tok,
                                  std::string&,
                                  const extensa::server::JsonGrammarRunner* = nullptr) {
        last_fwd_tok = tok;
        ++fwd_calls;
        out_tok = next_tok++;
        return true;
    }
    bool speculative_step(int32_t anchor,
                          uint32_t max_new,
                          const extensa::SamplingParams&,
                          const std::vector<int32_t>&,
                          std::vector<int32_t>& out_toks,
                          std::string&,
                          extensa::server::JsonGrammarRunner* = nullptr) {
        last_fwd_tok = anchor;
        out_toks.clear();
        for (uint32_t i = 0; i < std::min<uint32_t>(2u, max_new) && spec_idx < scripted_spec.size(); ++i) {
            out_toks.push_back(scripted_spec[spec_idx++]);
        }
        return true;
    }
};
static_assert(extensa::kit::ModelBackendConcept<MockKitEngine>);

void test_kit_workspace_graph_runner() {
    using namespace extensa::kit;

    // 1. WorkspaceBinder: deterministic two-pass sizing vs binding parity, 256B alignment, zero-count & conditional slices.
    {
        float* a = reinterpret_cast<float*>(0x1);
        uint16_t* b = nullptr;
        void* c = reinterpret_cast<void*>(0x2);
        int32_t* d = reinterpret_cast<int32_t*>(0x3);
        void* e = nullptr;

        auto bind_layout = [&](WorkspaceBinder& wb, bool want_d) {
            wb.bind(a, 17);          // 68 B -> aligned to 256
            wb.bind(b, 0);           // 0 B -> nullptr, no advance
            wb.bind_raw(c, 513);     // 513 B -> aligned to 768
            wb.bind_if(want_d, d, 3);
            wb.bind_raw_if(!want_d, e, 100);
        };

        WorkspaceBinder sizing(nullptr);
        CHECK(!sizing.is_binding());
        bind_layout(sizing, /*want_d=*/true);
        const uint64_t total_bytes = sizing.bytes();
        CHECK(total_bytes == 256ull + 768ull + 256ull);
        CHECK(a == nullptr && b == nullptr && c == nullptr && d == nullptr && e == nullptr);

        alignas(256) std::vector<uint8_t> backing(total_bytes + 256u, 0u);
        const uintptr_t raw = reinterpret_cast<uintptr_t>(backing.data());
        uint8_t* aligned_base = reinterpret_cast<uint8_t*>((raw + 255u) & ~uintptr_t(255u));

        WorkspaceBinder binding(aligned_base);
        CHECK(binding.is_binding());
        bind_layout(binding, /*want_d=*/true);
        CHECK(binding.bytes() == total_bytes);
        CHECK(reinterpret_cast<uint8_t*>(a) == aligned_base);
        CHECK(b == nullptr);
        CHECK(static_cast<uint8_t*>(c) == aligned_base + 256u);
        CHECK(reinterpret_cast<uint8_t*>(d) == aligned_base + 256u + 768u);
        CHECK(e == nullptr);
        CHECK((reinterpret_cast<uintptr_t>(a) & 255u) == 0u);
        CHECK((reinterpret_cast<uintptr_t>(c) & 255u) == 0u);
        CHECK((reinterpret_cast<uintptr_t>(d) & 255u) == 0u);
    }

    // 2. CudaGraphManager: POD params size, CPU-only state checks (zero CUDA runtime calls when uninitialized).
    {
        struct TestKey {
            uint32_t batch{0};
            uint8_t mode{0};
            bool operator==(const TestKey&) const = default;
        };
        static_assert(sizeof(StandardGraphParams) == 64u);
        CudaGraphManager<TestKey, StandardGraphParams, 4u, 2u> gm;
        CHECK(!gm.is_initialized());
        CHECK(gm.device_params() == nullptr);
        CHECK(gm.cached_bucket_count() == 0u && gm.total_captures() == 0u && gm.total_replays() == 0u);

        const TestKey k1{1u, 0u}, k2{4u, 2u};
        CHECK(!gm.is_failed(k1));
        gm.mark_failed(k1);
        CHECK(gm.is_failed(k1) && !gm.is_failed(k2));

        std::string gerr;
        StandardGraphParams gp{};
        CHECK(!gm.update_params(gp, nullptr, gerr) && !gerr.empty());
        gerr.clear();
        CHECK(!gm.run_or_capture(k2, 0u, 0u, nullptr, [](std::string&) { return true; }, gerr) && !gerr.empty());
        gm.invalidate_graphs();
        gm.release();
        CHECK(!gm.is_failed(k1));
    }

    // 3. ModelRunner: load_prompt_ids_file, load_api_key_file, run_dump_logits_loop, run_generate_loop.
    {
        TempDir dir;
        std::string err;

        // Prompt IDs file: valid + malformed.
        const auto ids_path = dir.path / "ids.txt";
        {
            std::ofstream ofs(ids_path);
            ofs << "  1, 2,\n3\t42   99\r\n";
        }
        std::vector<int32_t> parsed_ids;
        CHECK(load_prompt_ids_file(ids_path.string(), parsed_ids, err));
        CHECK((parsed_ids == std::vector<int32_t>{1, 2, 3, 42, 99}));

        const auto bad_ids_path = dir.path / "bad_ids.txt";
        {
            std::ofstream ofs(bad_ids_path);
            ofs << "1, abc, 3";
        }
        CHECK(!load_prompt_ids_file(bad_ids_path.string(), parsed_ids, err) && !err.empty());

        // API key file: skips blanks & comments, trims whitespace, rejects empty.
        const auto keys_path = dir.path / "keys.txt";
        {
            std::ofstream ofs(keys_path);
            ofs << "# header comment\n\n  sk-alpha-1  \r\n\t# second comment\nsk-beta-2\t\n";
        }
        std::vector<std::string> keys;
        CHECK(load_api_key_file(keys_path.string(), keys, err));
        CHECK((keys == std::vector<std::string>{"sk-alpha-1", "sk-beta-2"}));

        const auto empty_keys_path = dir.path / "empty_keys.txt";
        {
            std::ofstream ofs(empty_keys_path);
            ofs << "# only comment\n   \n";
        }
        CHECK(!load_api_key_file(empty_keys_path.string(), keys, err));

        // run_dump_logits_loop: decode mode (skip_unwritten_logits=true) & prefill_stride mode.
        const auto dump_path = dir.path / "logits.f32";
        const std::vector<int32_t> prompt = {11, 22, 33, 44, 55};
        {
            MockKitEngine eng;
            DumpLogitsResult res;
            CHECK(run_dump_logits_loop(
                eng, prompt, dump_path.string(), /*rows_from=*/2u, /*prefill_stride=*/0u,
                /*skip_unwritten_logits=*/true,
                [](uint32_t, std::string&) { return true; },
                res, err));
            CHECK(res.rows_written == 3u && res.row_floats == 4u);
            CHECK(eng.fwd_calls == 5u && eng.logits_requested == 3u);
            std::ifstream ifs(dump_path, std::ios::binary);
            std::vector<float> dumped(3u * 4u, 0.0f);
            ifs.read(reinterpret_cast<char*>(dumped.data()), static_cast<std::streamsize>(dumped.size() * sizeof(float)));
            CHECK(ifs.good() && dumped[0] == 33.0f && dumped[4] == 44.0f && dumped[8] == 55.0f);
        }
        {
            MockKitEngine eng;
            DumpLogitsResult res;
            std::vector<uint32_t> counts;
            CHECK(run_dump_logits_loop(
                eng, prompt, dump_path.string(), /*rows_from=*/1u, /*prefill_stride=*/2u,
                /*skip_unwritten_logits=*/false,
                [&](uint32_t count, std::string&) {
                    counts.push_back(count);
                    eng.last_fwd_tok = static_cast<int32_t>(count);
                    eng.st.prefill_gpu_tokens += count;
                    return true;
                },
                res, err));
            CHECK((counts == std::vector<uint32_t>{3u, 5u}));
            CHECK(res.rows_written == 2u && res.prefill_pure_gpu == 2u && res.prefill_gpu_tokens == 8u);
        }

        // run_generate_loop: non-speculative (EOS stop & max_tokens cap) + speculative (EOS stop).
        extensa::SamplingParams sp{};
        {
            MockKitEngine eng;
            eng.drafter = false;
            eng.next_tok = 10;
            std::vector<int32_t> gen, emitted;
            double dec_sec = -1.0;
            CHECK(run_generate_loop(
                eng, /*max_tokens=*/5u, sp, /*eos_id=*/13, /*eot_id=*/99, nullptr,
                [&](int32_t t) { emitted.push_back(t); },
                gen, dec_sec, err));
            CHECK((gen == std::vector<int32_t>{10, 11, 12}));
            CHECK(emitted == gen && dec_sec >= 0.0);
        }
        {
            MockKitEngine eng;
            eng.drafter = true;
            eng.next_tok = 20;
            eng.scripted_spec = {21, 22, 23, 99, 25};
            std::vector<int32_t> gen, emitted;
            double dec_sec = -1.0;
            CHECK(run_generate_loop(
                eng, /*max_tokens=*/10u, sp, /*eos_id=*/98, /*eot_id=*/99, nullptr,
                [&](int32_t t) { emitted.push_back(t); },
                gen, dec_sec, err));
            CHECK((gen == std::vector<int32_t>{20, 21, 22, 23}));
            CHECK(emitted == gen && dec_sec >= 0.0);
        }
        {
            MockKitEngine eng;
            std::vector<int32_t> gen;
            double dec_sec = -1.0;
            CHECK(run_generate_loop(
                eng, /*max_tokens=*/0u, sp, 1, 2, nullptr, [](int32_t) {}, gen, dec_sec, err));
            CHECK(gen.empty() && dec_sec >= 0.0);
        }
    }
}

void test_kit_moe_cache_and_mailbox() {
    using namespace extensa::kit;

    // 1. LruListPolicy: O(1) touch/evict/dump order + pinned immunity + MoeCache<LruListPolicy>.
    {
        LruListPolicy lru;
        lru.reset(/*total_experts=*/16u, /*active_slots=*/8u);
        std::vector<uint8_t> pin_mask(16u, 0u);
        pin_mask[14] = 1u;
        pin_mask[15] = 1u;
        lru.set_pinned_mask(pin_mask);
        lru.insert_mru(2u);
        lru.insert_mru(5u);
        lru.insert_mru(7u);
        lru.insert_mru(14u);  // pinned -> ignored
        CHECK(lru.peek_lru() == 2);
        lru.touch(2u);        // order now: 5, 7, 2
        lru.touch(14u);       // pinned -> no-op
        std::vector<uint32_t> order;
        lru.dump_lru_order(order);
        CHECK((order == std::vector<uint32_t>{5u, 7u, 2u}));
        CHECK(lru.evict_lru() == 5);
        CHECK(lru.peek_lru() == 7);
        lru.insert_mru(9u);
        lru.dump_lru_order(order);
        CHECK((order == std::vector<uint32_t>{7u, 2u, 9u}));

        MoeCache<LruListPolicy> cache;
        MoeCacheGeometry geom{4u, 4u, 2u, 4096ull, 4096ull};
        uint8_t dummy_base[8 * 4096]{};
        cache.init_metadata(geom, 8u, dummy_base);
        cache.pin_layer(3u);  // experts 12..15 permanently pinned
        CHECK(cache.is_layer_pinned(3u) && !cache.is_layer_pinned(0u));
        CHECK(cache.is_expert_pinned(12u) && cache.is_expert_pinned(15u) && !cache.is_expert_pinned(11u));
        CHECK(cache.unpinned_slots() == 4u);
        cache.bind_slot(0u, 1u);
        cache.bind_slot(1u, 3u);
        cache.bind_slot(4u, 12u);  // pinned layer expert
        CHECK(cache.slot_of(1u) == 0 && cache.expert_at(0u) == 1);
        CHECK(cache.vram_ptr(1u) == dummy_base + 4096u);
        cache.record_hit(1u);
        CHECK(cache.policy().peek_lru() == 3);
    }

    // 2. LrfuMinHeapPolicy: indexed min-heap ordering, 4-round victim lock, earlier-layer filter, decay rescale.
    {
        LrfuMinHeapPolicy hp;
        hp.reset(/*total_experts=*/16u, /*active_slots=*/4u);
        std::vector<int32_t> slot_to_exp = {1, 5, 9, 13};  // layers 0, 1, 2, 3 (E=4)
        hp.expert_lrfu[1] = 2.0f;
        hp.expert_lrfu[5] = 1.0f;
        hp.expert_lrfu[9] = 3.0f;
        hp.expert_lrfu[13] = 0.5f;
        hp.rebuild_with(slot_to_exp, 4u, hp.expert_lrfu);
        CHECK(hp.size() == 4u && hp.top_slot() == 3u);
        check_near(hp.min_score(slot_to_exp, hp.expert_lrfu), 0.5, 1e-6, "lrfu min");

        // Lock slot 3 (layer 3) and slot 1 (layer 1) at round 10 -> locked through round 14.
        hp.touch_slot_round(3u, 10u);
        hp.touch_slot_round(1u, 10u);
        // At round 12: slots 3 (0.5) and 1 (1.0) are locked -> next unlocked is slot 0 (2.0).
        const int32_t v_locked = hp.pop_victim_with_lock(2.5f, /*round=*/12u, 1.15f, slot_to_exp, hp.expert_lrfu);
        CHECK(v_locked == 0);
        // Re-push slot 0 and verify earlier-layer filter at layer 2 rejects layer 3 (slot 3) & picks layer 1 (slot 1) once unlocked.
        hp.push(0u, slot_to_exp, hp.expert_lrfu);
        const int32_t v_early = hp.pop_victim_earlier_layer(
            /*cur_layer=*/2u, /*E=*/4u, /*cand_score=*/2.0f, /*round=*/20u, /*hyst=*/1.15f, slot_to_exp, hp.expert_lrfu);
        CHECK(v_early == 1);  // slot 3 (score 0.5) is layer 3 >= 2, so skipped; slot 1 (layer 1, score 1.0) wins!
        CHECK(hp.size() == 3u && hp.top_slot() == 3u);  // skipped slot 3 was restored to heap!

        // Rescale lazy decay multiplier when > 1e12.
        hp.inv_decay = 2e12;
        hp.expert_lrfu[9] = 4e12f;
        hp.maybe_rescale_decay();
        CHECK(hp.inv_decay == 1.0);
        check_near(hp.expert_lrfu[9], 2.0, 1e-4, "lrfu rescale");

        // Exercise MoeCache<LrfuMinHeapPolicy> concept path.
        MoeCache<LrfuMinHeapPolicy> lrfu_cache;
        lrfu_cache.init_metadata(MoeCacheGeometry{2u, 4u, 2u, 4096ull, 4096ull}, 3u);
        lrfu_cache.policy().expert_lrfu[0] = 5.0f;
        lrfu_cache.policy().expert_lrfu[1] = 1.0f;
        lrfu_cache.policy().expert_lrfu[2] = 3.0f;
        lrfu_cache.bind_slot(0u, 0u, /*round=*/1u);
        lrfu_cache.bind_slot(1u, 1u, /*round=*/1u);
        lrfu_cache.bind_slot(2u, 2u, /*round=*/1u);
        CHECK(lrfu_cache.policy().select_victim(/*cand_score=*/2.0f, /*round=*/10u) == 1);
    }

    // 3. WarmProfileV2: EXWP0002, legacy EXWP0001, legacy M5LW round-trips + decay + corruption guard.
    {
        TempDir dir;
        std::string err;

        // EXWP0002 round-trip + history decay merge.
        const auto p_v2 = (dir.path / "warm_v2.bin").string();
        const std::vector<double> hits1 = {10.0, 20.0, 0.0, 5.0};
        const std::vector<uint32_t> lru1 = {3u, 0u, 1u};
        CHECK(WarmProfileV2::save_atomic_v2(p_v2, 4u, hits1, lru1, 0.9f, err));
        WarmProfileV2::Loaded ld;
        CHECK(WarmProfileV2::load(p_v2, 4u, ld));
        CHECK(ld.format == WarmProfileV2::Format::Exwp0002 && ld.total_samples == 35ull);
        check_near(ld.scores[1], 20.0, 1e-5, "v2 score[1]");
        CHECK(ld.lru_order == lru1);

        const std::vector<double> hits2 = {0.0, 4.0, 8.0, 0.0};
        const std::vector<uint32_t> lru2 = {0u, 2u, 1u};
        CHECK(WarmProfileV2::save_atomic_v2(p_v2, 4u, hits2, lru2, 0.5f, err));
        CHECK(WarmProfileV2::load(p_v2, 4u, ld));
        check_near(ld.scores[0], 5.0, 1e-5, "v2 decayed[0]");
        check_near(ld.scores[1], 14.0, 1e-5, "v2 decayed[1]");
        check_near(ld.scores[2], 8.0, 1e-5, "v2 decayed[2]");
        CHECK(ld.lru_order == lru2);

        // Legacy EXWP0001 round-trip + min_session_sum threshold.
        const auto p_v1 = (dir.path / "warm_v1.bin").string();
        const std::vector<double> small_hits = {1.0, 2.0, 0.0, 0.0};
        CHECK(WarmProfileV2::save_atomic_exwp0001(p_v1, 4u, small_hits, 0.9f, 100.0, err));
        CHECK(!std::filesystem::exists(p_v1));
        const std::vector<double> big_hits = {60.0, 50.0, 10.0, 0.0};
        CHECK(WarmProfileV2::save_atomic_exwp0001(p_v1, 4u, big_hits, 0.9f, 100.0, err));
        CHECK(WarmProfileV2::load(p_v1, 4u, ld));
        CHECK(ld.format == WarmProfileV2::Format::Exwp0001 && ld.total_samples == 120ull);
        check_near(ld.scores[0], 60.0, 1e-5, "v1 score[0]");

        // Legacy M5LW round-trip (exact 4*(2+N) size) + cross-format load.
        const auto p_m5 = (dir.path / "warm_m5.bin").string();
        const std::vector<uint32_t> m5_lru = {2u, 0u, 3u};
        CHECK(WarmProfileV2::save_atomic_m5lw(p_m5, m5_lru, err));
        CHECK(std::filesystem::file_size(p_m5) == 4u * (2u + m5_lru.size()));
        CHECK(WarmProfileV2::load(p_m5, 4u, ld));
        CHECK(ld.format == WarmProfileV2::Format::M5Lw && ld.lru_order == m5_lru);
        CHECK(ld.scores[3] > ld.scores[0] && ld.scores[0] > ld.scores[2]);

        // Damaged profile rejected cleanly.
        const auto p_bad = (dir.path / "damaged.bin").string();
        {
            std::ofstream ofs(p_bad, std::ios::binary);
            ofs << "damaged";
        }
        CHECK(!WarmProfileV2::load(p_bad, 4u, ld));
    }

    // 4. SlotLender CPU planning: captures unpinned prefix slots only, ignores pinned tail slots.
    {
        SlotLender lender;
        lender.init_host_parking(3u);
        CHECK(lender.has_host_parking() && lender.host_parking_capacity() == 3u && !lender.is_lending());
        uint8_t base[6 * 64]{};
        std::vector<const uint8_t*> slots(8u, nullptr);
        slots[2] = base + 0 * 64;   // inside prefix [0, 3) -> j=0
        slots[5] = base + 2 * 64;   // inside prefix [0, 3) -> j=2
        slots[7] = base + 4 * 64;   // pinned tail >= 3 -> untouched
        lender.plan_lend(base, /*count=*/3u, /*slot_bytes=*/64ull, slots);
        CHECK(lender.is_lending() && lender.lent_count() == 3u && lender.lent_base() == base);
        const auto lg = lender.lent_gids();
        CHECK(lg[0] == 2u && lg[1] == SlotLender::kEmptySlot && lg[2] == 5u);
        lender.reset();
        CHECK(!lender.is_lending() && !lender.has_host_parking());
    }

    // 5. RouteGuard RAII + GpuRouteMailbox CPU-only queue bookkeeping (zero CUDA calls when uninitialized).
    {
        int aborts = 0;
        {
            RouteGuard g{[&] { ++aborts; }};
            CHECK(g.finish(true));
        }
        CHECK(aborts == 0);
        {
            RouteGuard g{[&] { ++aborts; }};
            CHECK(!g.finish(false));
        }
        CHECK(aborts == 1);
        {
            RouteGuard g{[&] { ++aborts; }};
            (void) g;
        }
        CHECK(aborts == 2);

        GpuRouteMailbox mb;
        CHECK(!mb.is_initialized() && !mb.has_pending() && !mb.gpu_timed_out());
        mb.push_route(0u, 1u);
        mb.push_route(1u, 1u);
        mb.push_route(2u, 1u);
        CHECK(mb.pending_count() == 3u);
        CHECK(mb.keep_budget_for_layer(0u, 10u) == 2u);
        CHECK(mb.keep_budget_for_layer(1u, 10u) == 1u);
        CHECK(mb.keep_budget_for_layer(7u, 10u) == 10u);
        mb.release();
        CHECK(!mb.has_pending());
    }

    // 6. PrefillHybridPacer closed-loop pacing.
    {
        PrefillHybridPacer pacer;
        CHECK(pacer.pace_scale == 1.0f && pacer.samples == 0u);
        const float slower = pacer.observe(/*cpu_ms=*/2.0, /*gpu_ms=*/1.0);
        CHECK(slower < 1.0f && pacer.samples == 1u);
        pacer.reset();
        CHECK(pacer.pace_scale == 1.0f && pacer.samples == 0u);
        const float faster = pacer.observe(/*cpu_ms=*/0.4, /*gpu_ms=*/1.0);
        CHECK(faster > 1.0f && pacer.samples == 1u);
    }
}

void test_mtp_hidden_dump_format() {
    using namespace extensa::models::mistral5;
    TempDir dir;
    const auto path = (dir.path / "hidden_shard.extmtp").string();
    std::string err;

    // Verify BF16 round-to-nearest-even encoding matches bit-level expectation.
    CHECK(f32_to_bf16_rne(1.0f) == 0x3F80u);
    CHECK(f32_to_bf16_rne(-2.5f) == 0xC020u);
    CHECK(f32_to_bf16_rne(0.0f) == 0x0000u);

    constexpr uint32_t kDim = 8;
    constexpr uint32_t kTopK = 4;
    constexpr uint32_t kVocab = 128;
    {
        MtpHiddenWriter writer;
        CHECK(writer.open(path, kDim, kTopK, kVocab, kMtpHiddenFlagTopK | kMtpHiddenFlagPostNorm, err));
        const std::vector<int32_t> seq0_toks = {1, 42, 99};
        std::vector<uint16_t> seq0_h(3 * kDim);
        for (size_t i = 0; i < seq0_h.size(); ++i) seq0_h[i] = f32_to_bf16_rne(0.25f * static_cast<float>(i + 1));
        const std::vector<int32_t> seq0_ids = {10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33};
        const std::vector<float> seq0_logits = {4.0f, 3.0f, 2.0f, 1.0f, 5.0f, 2.5f, 1.5f, 0.5f, 6.0f, 3.5f, 2.5f, 1.0f};
        CHECK(writer.write_rows(seq0_toks, 0u, seq0_h, seq0_ids, seq0_logits, err));

        // Second document starts at seq_pos = 0.
        const std::vector<int32_t> seq1_toks = {1, 7};
        std::vector<uint16_t> seq1_h(2 * kDim, f32_to_bf16_rne(-1.5f));
        const std::vector<int32_t> seq1_ids = {5, 6, 7, 8, 9, 10, 11, 12};
        const std::vector<float> seq1_logits = {2.0f, 1.0f, 0.0f, -1.0f, 3.0f, 2.0f, 1.0f, 0.0f};
        CHECK(writer.write_rows(seq1_toks, 0u, seq1_h, seq1_ids, seq1_logits, err));
        CHECK(writer.flush_header(err));
        CHECK(writer.num_tokens() == 5ull);
    }

    MtpHiddenHeader hdr{};
    CHECK(read_mtp_hidden_header(path, hdr, err));
    CHECK(hdr.version == kMtpHiddenVersion);
    CHECK(hdr.hidden_dim == kDim && hdr.top_k == kTopK && hdr.vocab_size == kVocab);
    CHECK(hdr.flags == (kMtpHiddenFlagTopK | kMtpHiddenFlagPostNorm));
    CHECK(hdr.num_tokens == 5ull);

    const uint64_t expected_size = sizeof(MtpHiddenHeader) + 5ull * mtp_hidden_record_bytes(kDim, kTopK);
    CHECK(std::filesystem::file_size(path) == expected_size);

    // Read back record #3 (first token of second document: token_id=1, seq_pos=0, h=-1.5).
    std::ifstream ifs(path, std::ios::binary);
    CHECK(ifs.good());
    ifs.seekg(static_cast<std::streamoff>(sizeof(MtpHiddenHeader) + 3ull * mtp_hidden_record_bytes(kDim, kTopK)));
    int32_t tid = -1;
    uint32_t pos = 999u;
    std::vector<uint16_t> h_back(kDim);
    std::vector<int32_t> ids_back(kTopK);
    std::vector<float> logits_back(kTopK);
    ifs.read(reinterpret_cast<char*>(&tid), sizeof(tid));
    ifs.read(reinterpret_cast<char*>(&pos), sizeof(pos));
    ifs.read(reinterpret_cast<char*>(h_back.data()), static_cast<std::streamsize>(kDim * sizeof(uint16_t)));
    ifs.read(reinterpret_cast<char*>(ids_back.data()), static_cast<std::streamsize>(kTopK * sizeof(int32_t)));
    ifs.read(reinterpret_cast<char*>(logits_back.data()), static_cast<std::streamsize>(kTopK * sizeof(float)));
    CHECK(tid == 1 && pos == 0u);
    CHECK(h_back[0] == f32_to_bf16_rne(-1.5f) && ids_back[0] == 5 && logits_back[0] == 2.0f);

    // Corrupt magic must be rejected.
    const auto bad_path = (dir.path / "bad.extmtp").string();
    {
        std::ofstream ofs(bad_path, std::ios::binary);
        std::string zeros(64, '\0');
        ofs.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
    }
    MtpHiddenHeader bad_hdr{};
    CHECK(!read_mtp_hidden_header(bad_path, bad_hdr, err));
}

int run_tests() {
    test_mtp_math_and_cache();
    test_suffix_drafter();
    test_lora_mapping_merge_and_scales();
    test_kit_workspace_graph_runner();
    test_kit_moe_cache_and_mailbox();
    test_mtp_hidden_dump_format();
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
