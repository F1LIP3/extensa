// GPU unit tests for Mistral 5 Hot-K Q2/Q3 MTP kernels, lossless Sun Block Verification with min_p,
// and model-agnostic kit::DFlash2Drafter (synthetic tlwu-schema checkpoint + pruned Q6 head + OOV supplement).

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/kit/dflash2_drafter.hpp"
#include "extensa/models/mistral5/mtp.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv_moe_mxfp4.hpp"
#include "../support/quant_helpers.hpp"
#include "../support/temp_dir.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kit = extensa::kit;
namespace m5 = extensa::models::mistral5;

struct Bf16Fixture {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> data;
};

void write_safetensors_dir(const std::filesystem::path& dir,
                           const std::string& config_json,
                           const std::vector<Bf16Fixture>& tensors) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg_out(dir / "config.json", std::ios::binary);
        cfg_out << config_json;
    }
    std::string hdr = "{";
    uint64_t offset = 0ull;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * sizeof(uint16_t);
        if (i > 0) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < t.shape.size(); ++j) {
            if (j > 0) hdr += ",";
            hdr += std::to_string(t.shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    hdr += "}";

    std::ofstream out(dir / "model.safetensors", std::ios::binary);
    const uint64_t hdr_len = hdr.size();
    out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
    out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : tensors) {
        out.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size() * sizeof(uint16_t)));
    }
}

Bf16Fixture make_bf16_tensor(std::string name,
                             std::vector<int64_t> shape,
                             std::mt19937& rng,
                             float stddev,
                             float bias = 0.0f) {
    uint64_t numel = 1ull;
    for (int64_t d : shape) numel *= static_cast<uint64_t>(d);
    Bf16Fixture f{std::move(name), std::move(shape), std::vector<uint16_t>(numel)};
    std::normal_distribution<float> nd(bias, stddev);
    for (uint64_t i = 0; i < numel; ++i) {
        f.data[i] = extensa::tests::f32_to_bf16_rn(nd(rng));
    }
    return f;
}

void test_mtp_hot_q2_q3_gpu_parity() {
    using namespace extensa;
    constexpr uint32_t kBatch = 2u;
    constexpr uint32_t kTopK = 4u;
    constexpr uint32_t kL = 128u;
    constexpr uint32_t kH = 256u;
    constexpr float kClamp = 7.0f;

    std::mt19937 rng(777u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::string err;

    const auto layout = ops::MxFp4ExpertLayout::packed(kL, kH);
    const uint64_t q2_bytes = m5::MtpHotExpertPolicy::expert_record_bytes(m5::MtpExpertQuantFormat::Q2_32, kL, kH);
    const uint64_t q3_bytes = m5::MtpHotExpertPolicy::expert_record_bytes(m5::MtpExpertQuantFormat::Q3_32, kL, kH);

    // Create 3 distinct hot experts and leave 1 routed slot per token as nullptr (cold skipped).
    std::vector<std::vector<uint8_t>> h_q2(3, std::vector<uint8_t>(q2_bytes));
    std::vector<std::vector<uint8_t>> h_q3(3, std::vector<uint8_t>(q3_bytes));
    std::uniform_int_distribution<int> nib(0, 15);
    for (size_t e = 0; e < 3; ++e) {
        std::vector<uint8_t> mx(layout.slot_bytes, 0u);
        for (uint64_t i = 0; i < layout.w1_scale_off; ++i) mx[i] = static_cast<uint8_t>((nib(rng) << 4) | nib(rng));
        for (uint64_t i = layout.w1_scale_off; i < layout.w2_data_off; ++i) mx[i] = 123u;
        for (uint64_t i = layout.w2_data_off; i < layout.w2_scale_off; ++i) mx[i] = static_cast<uint8_t>((nib(rng) << 4) | nib(rng));
        for (uint64_t i = layout.w2_scale_off; i < layout.slot_bytes; ++i) mx[i] = 123u;
        EXTENSA_ASSERT_MSG(m5::pack_mxfp4_expert_to_mtp_quant(mx.data(), layout, m5::MtpExpertQuantFormat::Q2_32, h_q2[e].data(), err), err.c_str());
        EXTENSA_ASSERT_MSG(m5::pack_mxfp4_expert_to_mtp_quant(mx.data(), layout, m5::MtpExpertQuantFormat::Q3_32, h_q3[e].data(), err), err.c_str());
    }

    std::vector<float> h_x(kBatch * kL);
    for (float& v : h_x) v = nd(rng);
    const std::vector<float> h_rw = {0.4f, 0.3f, 0.2f, 0.1f, 0.5f, 0.25f, 0.15f, 0.1f};

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());
    auto* d_x = static_cast<float*>(arena.alloc(h_x.size() * sizeof(float), 256));
    auto* d_rw = static_cast<float*>(arena.alloc(h_rw.size() * sizeof(float), 256));
    auto* d_inter = static_cast<float*>(arena.alloc(kBatch * kTopK * kH * sizeof(float), 256));
    auto* d_out = static_cast<float*>(arena.alloc(kBatch * kL * sizeof(float), 256));
    auto** d_ptrs = static_cast<const uint8_t**>(arena.alloc(kBatch * kTopK * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_x, h_x.data(), h_x.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_rw, h_rw.data(), h_rw.size() * sizeof(float), err));

    auto run_format = [&](m5::MtpExpertQuantFormat fmt, const std::vector<std::vector<uint8_t>>& recs, uint64_t rec_sz) {
        std::vector<uint8_t*> d_recs(3);
        for (size_t e = 0; e < 3; ++e) {
            d_recs[e] = static_cast<uint8_t*>(arena.alloc(rec_sz, 256));
            EXTENSA_ASSERT(cuda_copy_h2d(d_recs[e], recs[e].data(), rec_sz, err));
        }
        const uint8_t* h_dev_ptrs[kBatch * kTopK] = {
            d_recs[0], nullptr, d_recs[1], d_recs[2],
            d_recs[2], d_recs[0], nullptr, nullptr,
        };
        const uint8_t* h_cpu_ptrs[kBatch * kTopK] = {
            recs[0].data(), nullptr, recs[1].data(), recs[2].data(),
            recs[2].data(), recs[0].data(), nullptr, nullptr,
        };
        EXTENSA_ASSERT(cuda_copy_h2d(d_ptrs, h_dev_ptrs, sizeof(h_dev_ptrs), err));

        const bool ok = (fmt == m5::MtpExpertQuantFormat::Q2_32)
            ? m5::mtp_hot_experts_q2_gpu(d_ptrs, d_rw, d_x, d_inter, d_out, kBatch, kTopK, kL, kH, kClamp, nullptr, err)
            : m5::mtp_hot_experts_q3_gpu(d_ptrs, d_rw, d_x, d_inter, d_out, kBatch, kTopK, kL, kH, kClamp, nullptr, err);
        EXTENSA_ASSERT_MSG(ok, err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> gpu_out(kBatch * kL);
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), err));

        for (uint32_t b = 0u; b < kBatch; ++b) {
            std::vector<float> cpu_out(kL);
            EXTENSA_ASSERT_MSG(m5::eval_mtp_hot_experts_cpu(
                h_cpu_ptrs + b * kTopK, h_rw.data() + b * kTopK, kTopK,
                h_x.data() + b * kL, cpu_out.data(), kL, kH, kClamp, fmt, err), err.c_str());
            float max_diff = 0.0f;
            for (uint32_t i = 0u; i < kL; ++i) {
                max_diff = std::max(max_diff, std::fabs(gpu_out[b * kL + i] - cpu_out[i]));
            }
            EXTENSA_ASSERT(max_diff < 1e-4f);
        }
    };

    run_format(m5::MtpExpertQuantFormat::Q2_32, h_q2, q2_bytes);
    run_format(m5::MtpExpertQuantFormat::Q3_32, h_q3, q3_bytes);

    // Non-positive or non-finite clamp_scale must be rejected cleanly before kernel launch.
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    EXTENSA_ASSERT(!m5::mtp_hot_experts_q2_gpu(d_ptrs, d_rw, d_x, d_inter, d_out, kBatch, kTopK, kL, kH, 0.0f, nullptr, err));
    EXTENSA_ASSERT(!m5::mtp_hot_experts_q2_gpu(d_ptrs, d_rw, d_x, d_inter, d_out, kBatch, kTopK, kL, kH, -1.0f, nullptr, err));
    EXTENSA_ASSERT(!m5::mtp_hot_experts_q3_gpu(d_ptrs, d_rw, d_x, d_inter, d_out, kBatch, kTopK, kL, kH, kNan, nullptr, err));
    std::printf("[PASS] mtp_hot_experts_q2_q3_gpu_parity\n");
}

void test_block_verify_min_p_gpu_parity() {
    using namespace extensa;
    constexpr uint32_t kV = 8u;
    constexpr uint32_t kK = 32u;
    std::string err;

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(4ull << 20, err), err.c_str());
    auto* d_tk_ids = static_cast<int32_t*>(arena.alloc(kV * kK * sizeof(int32_t), 256));
    auto* d_tk_vals = static_cast<float*>(arena.alloc(kV * kK * sizeof(float), 256));
    auto* d_draft = static_cast<int32_t*>(arena.alloc(kV * sizeof(int32_t), 256));
    auto* d_dists = static_cast<kit::DraftPosDist*>(arena.alloc(kV * sizeof(kit::DraftPosDist), 256));
    auto* d_res = static_cast<kit::BlockVerifyResult*>(arena.alloc(sizeof(kit::BlockVerifyResult), 256));

    std::mt19937 rng(9911u);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    for (uint32_t round = 0u; round < 32u; ++round) {
        std::vector<int32_t> h_ids(kV * kK);
        std::vector<float> h_vals(kV * kK);
        std::vector<int32_t> h_draft(kV - 1u);
        std::vector<kit::DraftPosDist> h_dists(kV - 1u);
        for (uint32_t r = 0u; r < kV; ++r) {
            std::vector<std::pair<float, int32_t>> row(kK);
            for (uint32_t k = 0u; k < kK; ++k) row[k] = {nd(rng), static_cast<int32_t>(k)};
            std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            });
            for (uint32_t k = 0u; k < kK; ++k) {
                h_ids[r * kK + k] = row[k].second;
                h_vals[r * kK + k] = row[k].first;
            }
        }
        for (uint32_t j = 0u; j < kV - 1u; ++j) {
            auto& d = h_dists[j];
            d.count = kK;
            float sum = 0.0f;
            for (uint32_t k = 0u; k < kK; ++k) {
                d.ids[k] = static_cast<int32_t>(k);
                d.probs[k] = std::exp(nd(rng) * 0.5f);
                sum += d.probs[k];
            }
            for (uint32_t k = 0u; k < kK; ++k) d.probs[k] /= sum;
            h_draft[j] = h_ids[j * kK + (round + j) % 4u];
        }

        const bool greedy = (round % 4u == 0u);
        const bool use_bv = ((round & 1u) == 0u);
        const float temp = greedy ? 0.0f : 1.0f;
        const float min_p = greedy ? 0.0f : 0.005f;
        const float top_p = (round % 3u == 0u) ? 0.95f : 1.0f;

        EXTENSA_ASSERT(cuda_copy_h2d(d_tk_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_tk_vals, h_vals.data(), h_vals.size() * sizeof(float), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_draft, h_draft.data(), h_draft.size() * sizeof(int32_t), err));
        EXTENSA_ASSERT(cuda_copy_h2d(d_dists, h_dists.data(), h_dists.size() * sizeof(kit::DraftPosDist), err));

        EXTENSA_ASSERT_MSG(kit::verify_accept_block_min_p_gpu(
            d_tk_ids, d_tk_vals, kV, kK, d_draft, d_dists, true, use_bv,
            temp, top_p, min_p, 1000ull + round, static_cast<int32_t>(round * 5u), 30, 31, d_res, nullptr, err),
            err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        kit::BlockVerifyResult gpu_res{};
        EXTENSA_ASSERT(cuda_copy_d2h(&gpu_res, d_res, sizeof(gpu_res), err));
        const auto cpu_res = kit::verify_accept_block_min_p_cpu(
            h_ids.data(), h_vals.data(), kV, kK, h_draft.data(), h_dists.data(), true, use_bv,
            temp, top_p, min_p, 1000ull + round, static_cast<int32_t>(round * 5u), 30, 31);

        EXTENSA_ASSERT(gpu_res.matched_drafts == cpu_res.matched_drafts);
        EXTENSA_ASSERT(gpu_res.accepted == cpu_res.accepted);
        EXTENSA_ASSERT(gpu_res.bonus_tok == cpu_res.bonus_tok);
        EXTENSA_ASSERT(gpu_res.stopped_on_eos == cpu_res.stopped_on_eos);
        for (uint32_t i = 0u; i < cpu_res.accepted; ++i) {
            EXTENSA_ASSERT(gpu_res.emitted_tokens[i] == cpu_res.emitted_tokens[i]);
        }
    }

    // V > 1 with nullptr draft_ids_dev must be rejected cleanly; V == 1 with nullptr draft_ids_dev succeeds.
    EXTENSA_ASSERT(!kit::verify_accept_block_min_p_gpu(
        d_tk_ids, d_tk_vals, kV, kK, nullptr, nullptr, false, true,
        0.0f, 1.0f, 0.005f, 42ull, 0, 30, 31, d_res, nullptr, err));
    EXTENSA_ASSERT_MSG(kit::verify_accept_block_min_p_gpu(
        d_tk_ids, d_tk_vals, 1u, kK, nullptr, nullptr, false, true,
        0.0f, 1.0f, 0.005f, 42ull, 0, 30, 31, d_res, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    std::printf("[PASS] verify_accept_block_min_p_gpu_parity (32 rounds greedy + T=1.0 min_p=0.005 Sun Block Verify)\n");
}

void test_kit_dflash2_end_to_end() {
    using namespace extensa;
    // Synthetic tlwu-schema checkpoint (H=1024 so real Q6_32 lm_head + pruned prefix + OOV supplement run live!).
    constexpr uint32_t kL = 2u;
    constexpr uint32_t kH = 1024u;
    constexpr uint32_t kFF = 2048u;
    constexpr uint32_t kV = 4096u;
    constexpr uint32_t kNQ = 8u;
    constexpr uint32_t kNKV = 2u;
    constexpr uint32_t kHD = 128u;
    constexpr uint32_t kNT = 2u;
    constexpr uint32_t kRank = 256u;
    constexpr uint32_t kTopK = 32u;  // Exact tlwu selector_top_k=32!
    constexpr uint32_t kConvG = 16u;
    constexpr uint32_t kGroups = kH / kConvG;

    std::mt19937 rng(20261230u);
    extensa::tests::TempDir td("extensa-kit-df2-gpu");
    const auto ckpt_dir = td.path() / "tlwu_synth";

    const std::string cfg_json = R"({
      "architectures": ["DFlash2DraftModel"],
      "model_type": "qwen3",
      "hidden_size": 1024,
      "intermediate_size": 2048,
      "num_hidden_layers": 2,
      "num_attention_heads": 8,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000.0,
      "vocab_size": 4096,
      "is_causal": true,
      "num_target_layers": 72,
      "sliding_window": 256,
      "dflash_config": {
        "block_size": 16,
        "mask_token_id": 999,
        "target_layer_ids": [5, 72],
        "tap_mode": "readout",
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 32
      }
    })";

    std::vector<Bf16Fixture> tensors;
    tensors.push_back(make_bf16_tensor("fc.weight", {kH, kH * kNT}, rng, 0.04f));
    tensors.push_back(make_bf16_tensor("hidden_norm.weight", {kH}, rng, 0.05f, 1.0f));
    tensors.push_back(make_bf16_tensor("norm.weight", {kH}, rng, 0.05f, 1.0f));
    tensors.push_back(make_bf16_tensor("candidate_selector.hidden_projection.weight", {kRank, kH}, rng, 0.04f));
    tensors.push_back(make_bf16_tensor("candidate_selector.predecessor_codebook", {kV, kRank}, rng, 0.05f));
    tensors.push_back(make_bf16_tensor("candidate_selector.successor_codebook", {kV, kRank}, rng, 0.05f));
    for (uint32_t l = 0u; l < kL; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        tensors.push_back(make_bf16_tensor(p + "self_attn.q_proj.weight", {kNQ * kHD, kH}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "self_attn.k_proj.weight", {kNKV * kHD, kH}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "self_attn.v_proj.weight", {kNKV * kHD, kH}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "self_attn.o_proj.weight", {kH, kNQ * kHD}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "mlp.gate_proj.weight", {kFF, kH}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "mlp.up_proj.weight", {kFF, kH}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "mlp.down_proj.weight", {kH, kFF}, rng, 0.04f));
        tensors.push_back(make_bf16_tensor(p + "attention_conv.kernel_projection.weight", {4u * kGroups, kH}, rng, 0.03f));
        tensors.push_back(make_bf16_tensor(p + "mlp_conv.kernel_projection.weight", {4u * kGroups, kH}, rng, 0.03f));
        tensors.push_back(make_bf16_tensor(p + "input_layernorm.weight", {kH}, rng, 0.05f, 1.0f));
        tensors.push_back(make_bf16_tensor(p + "post_attention_layernorm.weight", {kH}, rng, 0.05f, 1.0f));
        tensors.push_back(make_bf16_tensor(p + "self_attn.q_norm.weight", {kHD}, rng, 0.05f, 1.0f));
        tensors.push_back(make_bf16_tensor(p + "self_attn.k_norm.weight", {kHD}, rng, 0.05f, 1.0f));
        tensors.push_back(make_bf16_tensor(p + "attention_conv.base_kernel", {2, 2, kH}, rng, 0.05f, 0.5f));
        tensors.push_back(make_bf16_tensor(p + "mlp_conv.base_kernel", {2, 2, kH}, rng, 0.05f, 0.5f));
    }
    write_safetensors_dir(ckpt_dir, cfg_json, tensors);

    std::string err;
    kit::DFlash2Drafter drafter;
    EXTENSA_ASSERT_MSG(drafter.load(ckpt_dir.string(), err, /*force_nvfp4_all=*/1, /*force_kv_int8=*/1), err.c_str());
    EXTENSA_ASSERT(drafter.is_loaded() && drafter.nvfp4_all_active() && drafter.kv_ring_int8_active());
    EXTENSA_ASSERT(drafter.active_block_size() == 8u && drafter.num_draft_tokens() == 7u);

    // Prepare real Q6_32 target lm_head [4096, 1024] + BF16 host embeddings + tap buffer.
    VramArena target_arena;
    EXTENSA_ASSERT_MSG(target_arena.init(32ull << 20, err), err.c_str());
    std::vector<uint16_t> h_lm_bf16(static_cast<size_t>(kV) * kH);
    std::vector<uint16_t> h_embed(static_cast<size_t>(kV) * kH);
    std::normal_distribution<float> nd(0.0f, 0.1f);
    for (auto& v : h_lm_bf16) v = extensa::tests::f32_to_bf16_rn(nd(rng));
    for (auto& v : h_embed) v = extensa::tests::f32_to_bf16_rn(nd(rng));

    auto* d_lm_bf16 = static_cast<uint16_t*>(target_arena.alloc(h_lm_bf16.size() * sizeof(uint16_t), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_lm_bf16, h_lm_bf16.data(), h_lm_bf16.size() * sizeof(uint16_t), err));
    ops::Q6Matrix lm_head{};
    lm_head.rows = kV;
    lm_head.cols = kH;
    lm_head.blocks = static_cast<uint8_t*>(target_arena.alloc(lm_head.data_bytes(), 256));
    lm_head.row_scales = static_cast<float*>(target_arena.alloc(lm_head.row_scale_bytes(), 256));
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_lm_bf16, lm_head.blocks, lm_head.row_scales, kV, kH, err), err.c_str());
    auto* d_logits = static_cast<float*>(target_arena.alloc(static_cast<uint64_t>(16u) * kV * sizeof(float), 256));
    auto* d_tap_src = static_cast<float*>(target_arena.alloc(static_cast<uint64_t>(4u) * kH * sizeof(float), 256));
    std::vector<float> h_tap_src(4u * kH, 0.25f);
    EXTENSA_ASSERT(cuda_copy_h2d(d_tap_src, h_tap_src.data(), h_tap_src.size() * sizeof(float), err));

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    // 1. Record 4 context taps and commit into INT8 KV ring.
    EXTENSA_ASSERT_MSG(drafter.record_tap(d_tap_src, 4u, 0u, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(drafter.record_tap(d_tap_src, 4u, 1u, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(drafter.commit(4u, 0, stream, err), err.c_str());

    // 2. Greedy draft (B_exec = 8 -> 7 draft tokens) with full 4096-row Q6 head.
    kit::DFlash2TargetView target{};
    target.lm_head = &lm_head;
    target.host_embed_table = h_embed.data();
    target.embed_vocab_size = kV;

    int32_t draft_eager[7]{};
    float probs_eager[7]{};
    float conf_eager[7]{};
    kit::DFlash2DraftRequest req{};
    req.anchor_tok = 42;
    req.pos = 4;
    req.temperature = 0.0f;
    kit::DFlash2DraftOutput out{};
    out.draft_tokens = draft_eager;
    out.draft_probs = probs_eager;
    out.draft_conf = conf_eager;
    EXTENSA_ASSERT_MSG(drafter.draft(req, target, d_logits, stream, out, err), err.c_str());
    for (int i = 0; i < 7; ++i) {
        EXTENSA_ASSERT(draft_eager[i] >= 0 && draft_eager[i] < static_cast<int32_t>(kV));
        EXTENSA_ASSERT(std::isfinite(probs_eager[i]) && probs_eager[i] > 0.0f && probs_eager[i] <= 1.0f);
        EXTENSA_ASSERT(std::isfinite(conf_eager[i]) && conf_eager[i] > 0.0f && conf_eager[i] <= 1.0f);
    }

    // 3. Lazy fetch_embed_row callback path MUST produce 100% identical draft tokens!
    struct FetchCtx {
        const uint16_t* tbl;
        uint32_t H;
    } fctx{h_embed.data(), kH};
    kit::DFlash2TargetView lazy_target{};
    lazy_target.lm_head = &lm_head;
    lazy_target.fetch_ctx = &fctx;
    lazy_target.fetch_embed_row = [](void* ctx, int32_t tok_id, uint16_t* dst) -> bool {
        const auto* fc = static_cast<const FetchCtx*>(ctx);
        std::memcpy(dst, fc->tbl + static_cast<size_t>(tok_id) * fc->H, static_cast<size_t>(fc->H) * sizeof(uint16_t));
        return true;
    };
    int32_t draft_lazy[7]{};
    kit::DFlash2DraftOutput out_lazy{};
    out_lazy.draft_tokens = draft_lazy;
    EXTENSA_ASSERT_MSG(drafter.draft(req, lazy_target, d_logits, stream, out_lazy, err), err.c_str());
    for (int i = 0; i < 7; ++i) EXTENSA_ASSERT(draft_lazy[i] == draft_eager[i]);

    // 4. Pruned prefix head (2048 rows) + OOV supplement + deferred commit + stochastic T=1.0, min_p=0.005!
    drafter.set_draft_vocab_limit(2048u);
    const int32_t oov_toks[3] = {3001, 3500, 4095};
    drafter.add_supplement_tokens(oov_toks, 3u);
    EXTENSA_ASSERT(drafter.in_supplement(3001) && drafter.in_supplement(4095) && !drafter.in_supplement(100));

    EXTENSA_ASSERT_MSG(drafter.record_tap(d_tap_src, 2u, 0u, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(drafter.record_tap(d_tap_src, 2u, 1u, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(drafter.defer_commit(2u, 4, stream, err), err.c_str());
    EXTENSA_ASSERT(drafter.has_pending_commit());

    int32_t stoch_toks[7]{};
    kit::DraftPosDist host_dists[7]{};
    kit::DFlash2DraftRequest sreq{};
    sreq.anchor_tok = 42;
    sreq.pos = 6;
    sreq.temperature = 1.0f;
    sreq.top_p = 1.0f;
    sreq.min_p = 0.005f;
    sreq.target_top_k = kTopK;
    sreq.seed = 2026ull;
    kit::DFlash2DraftOutput sout{};
    sout.draft_tokens = stoch_toks;
    sout.host_dists = host_dists;
    EXTENSA_ASSERT_MSG(drafter.draft(sreq, target, d_logits, stream, sout, err), err.c_str());
    EXTENSA_ASSERT(!drafter.has_pending_commit());
    for (int i = 0; i < 7; ++i) {
        EXTENSA_ASSERT(stoch_toks[i] >= 0 && stoch_toks[i] < static_cast<int32_t>(kV));
        EXTENSA_ASSERT(host_dists[i].count > 0u && host_dists[i].count <= kTopK);
    }

    // 5. Ring checkpoint save & restore round-trip.
    std::vector<uint8_t> ckpt_bytes;
    EXTENSA_ASSERT_MSG(drafter.save_ring_checkpoint(ckpt_bytes, stream, err), err.c_str());
    EXTENSA_ASSERT(ckpt_bytes.size() == drafter.ring_checkpoint_bytes() && !ckpt_bytes.empty());
    EXTENSA_ASSERT_MSG(drafter.reset(stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(drafter.restore_ring_checkpoint(ckpt_bytes, stream, err), err.c_str());

    drafter.release();
    cuda_stream_destroy(stream);
    std::printf("[PASS] kit_dflash2_end_to_end (synthetic tlwu H=1024 top_k=32, NVFP4-all + INT8 KV, lazy embed, pruned+OOV, T=1.0)\n");
}

void test_sliding_window_gqa_non_causal_ring_wrap() {
    using namespace extensa;
    // Regression test for non-causal (and causal) full_attention ring-buffer wrap when pos0 >= ring_cap - T
    // (e.g. TensorFold L4: window == 0, causal == false). qk_rope_ring_write overwrites ring cells [0..3] with
    // positions [64..67]; sliding_window_gqa must clamp lo >= pos0 + T - ring_cap so [64..67] are never read twice.
    constexpr uint32_t kRingCap = 64u;
    constexpr uint32_t kT = 8u;
    constexpr int32_t kPos0 = 60;  // block_end = 68 > ring_cap = 64 => cells [0..3] overwritten by pos [64..67]
    constexpr uint32_t kNQ = 4u;
    constexpr uint32_t kNKV = 2u;
    constexpr uint32_t kHD = 128u;
    constexpr float kEps = 1e-6f;

    std::string err;
    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(16ull << 20, err), err.c_str());

    const std::vector<float> h_ones(kHD, 1.0f);
    const std::vector<float> h_q(static_cast<size_t>(kT) * kNQ * kHD, 1.0f);
    std::vector<float> h_k_hist(static_cast<size_t>(kPos0) * kNKV * kHD, 0.0f);
    std::vector<float> h_v_hist(static_cast<size_t>(kPos0) * kNKV * kHD, 1.0f);
    for (int32_t p = 0; p < kPos0; ++p) {
        for (uint32_t h = 0u; h < kNKV; ++h) {
            float* kp = h_k_hist.data() + (static_cast<size_t>(p) * kNKV + h) * kHD;
            for (uint32_t d = 0u; d < kHD; ++d) kp[d] = (d & 1u) ? -1.0f : 1.0f;  // dot(q, k) == 0
        }
    }
    std::vector<float> h_k_blk(static_cast<size_t>(kT) * kNKV * kHD, 0.0f);
    std::vector<float> h_v_blk(static_cast<size_t>(kT) * kNKV * kHD, 1.0f);
    for (uint32_t t = 0u; t < kT; ++t) {
        const int32_t pos = kPos0 + static_cast<int32_t>(t);
        const bool wrapped = (pos >= static_cast<int32_t>(kRingCap));
        for (uint32_t h = 0u; h < kNKV; ++h) {
            float* kp = h_k_blk.data() + (static_cast<size_t>(t) * kNKV + h) * kHD;
            float* vp = h_v_blk.data() + (static_cast<size_t>(t) * kNKV + h) * kHD;
            for (uint32_t d = 0u; d < kHD; ++d) {
                if (wrapped) {
                    kp[d] = (d < 68u) ? 1.0f : -1.0f;  // dot(q, k) = +8 -> score = +8 / sqrt(128) = +1/sqrt(2)
                    vp[d] = 10.0f;
                } else {
                    kp[d] = (d & 1u) ? -1.0f : 1.0f;   // dot(q, k) = 0
                    vp[d] = 1.0f;
                }
            }
        }
    }

    auto* d_norm = static_cast<float*>(arena.alloc(kHD * sizeof(float), 256));
    auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * sizeof(float), 256));
    auto* d_qo = static_cast<float*>(arena.alloc(h_q.size() * sizeof(float), 256));
    auto* d_k_hist = static_cast<float*>(arena.alloc(h_k_hist.size() * sizeof(float), 256));
    auto* d_v_hist = static_cast<float*>(arena.alloc(h_v_hist.size() * sizeof(float), 256));
    auto* d_k_blk = static_cast<float*>(arena.alloc(h_k_blk.size() * sizeof(float), 256));
    auto* d_v_blk = static_cast<float*>(arena.alloc(h_v_blk.size() * sizeof(float), 256));
    auto* d_ring_k = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(kRingCap) * kNKV * kHD * sizeof(uint16_t), 256));
    auto* d_ring_v = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(kRingCap) * kNKV * kHD * sizeof(uint16_t), 256));
    auto* d_ring_k_sc = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(kRingCap) * kNKV * sizeof(uint16_t), 256));
    auto* d_ring_v_sc = static_cast<uint16_t*>(arena.alloc(static_cast<size_t>(kRingCap) * kNKV * sizeof(uint16_t), 256));
    auto* d_out = static_cast<float*>(arena.alloc(h_q.size() * sizeof(float), 256));

    EXTENSA_ASSERT(cuda_copy_h2d(d_norm, h_ones.data(), h_ones.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_k_hist, h_k_hist.data(), h_k_hist.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_v_hist, h_v_hist.data(), h_v_hist.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_k_blk, h_k_blk.data(), h_k_blk.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_v_blk, h_v_blk.data(), h_v_blk.size() * sizeof(float), err));

    // Exact expected scalar value for non-causal full attention over live ring [4..67]:
    // 60 slots with (score=0, v=1) + 4 wrapped slots with (score=8/sqrt(128)/(1+eps), v=10).
    const double inv_rms = 1.0 / std::sqrt(1.0 + static_cast<double>(kEps));
    const double w_wrap = std::exp((8.0 * inv_rms * inv_rms) / std::sqrt(static_cast<double>(kHD)));
    const float expected_non_causal = static_cast<float>((60.0 * 1.0 + 4.0 * w_wrap * 10.0) / (60.0 + 4.0 * w_wrap));

    auto run_mode = [&](bool int8_ring) {
        uint16_t* ksc = int8_ring ? d_ring_k_sc : nullptr;
        uint16_t* vsc = int8_ring ? d_ring_v_sc : nullptr;
        const float tol = int8_ring ? 0.05f : 0.01f;

        EXTENSA_ASSERT_MSG(kit::dflash2_ops::qk_rope_ring_write(
            nullptr, d_k_hist, d_v_hist, nullptr, d_norm, nullptr,
            d_ring_k, d_ring_v, static_cast<uint32_t>(kPos0), 0, kRingCap,
            0u, kNKV, kHD, kEps, 10000.0, /*apply_rope=*/false, nullptr, err,
            nullptr, 0u, ksc, vsc), err.c_str());
        EXTENSA_ASSERT_MSG(kit::dflash2_ops::qk_rope_ring_write(
            d_q, d_k_blk, d_v_blk, d_norm, d_norm, d_qo,
            d_ring_k, d_ring_v, kT, kPos0, kRingCap,
            kNQ, kNKV, kHD, kEps, 10000.0, /*apply_rope=*/false, nullptr, err,
            nullptr, 0u, ksc, vsc), err.c_str());

        // Non-causal full_attention (window == 0, causal == false): every t in [0..7] must attend to [4..67] once!
        EXTENSA_ASSERT_MSG(kit::dflash2_ops::sliding_window_gqa(
            d_qo, d_ring_k, d_ring_v, d_out, kT, kPos0, /*window=*/0u, kRingCap, /*causal=*/false,
            kNQ, kNKV, kHD, nullptr, err, nullptr, ksc, vsc), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

        std::vector<float> h_out(h_q.size());
        EXTENSA_ASSERT(cuda_copy_d2h(h_out.data(), d_out, h_out.size() * sizeof(float), err));
        for (uint32_t t = 0u; t < kT; ++t) {
            for (uint32_t h = 0u; h < kNQ; ++h) {
                for (uint32_t d = 0u; d < kHD; ++d) {
                    const float got = h_out[(static_cast<size_t>(t) * kNQ + h) * kHD + d];
                    EXTENSA_ASSERT(std::isfinite(got));
                    EXTENSA_ASSERT(std::fabs(got - expected_non_causal) < tol);
                }
            }
        }

        // Causal full_attention (window == 0, causal == true): t=0 attends strictly to [4..60] (all V=1.0),
        // never reading overwritten cells [0..3] (V=10.0), while t=7 attends to [4..67].
        EXTENSA_ASSERT_MSG(kit::dflash2_ops::sliding_window_gqa(
            d_qo, d_ring_k, d_ring_v, d_out, kT, kPos0, /*window=*/0u, kRingCap, /*causal=*/true,
            kNQ, kNKV, kHD, nullptr, err, nullptr, ksc, vsc), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        EXTENSA_ASSERT(cuda_copy_d2h(h_out.data(), d_out, h_out.size() * sizeof(float), err));
        for (uint32_t h = 0u; h < kNQ; ++h) {
            for (uint32_t d = 0u; d < kHD; ++d) {
                const float got_t0 = h_out[(0u * kNQ + h) * kHD + d];
                const float got_t7 = h_out[(7u * kNQ + h) * kHD + d];
                EXTENSA_ASSERT(std::fabs(got_t0 - 1.0f) < tol);
                EXTENSA_ASSERT(std::fabs(got_t7 - expected_non_causal) < tol);
            }
        }
    };

    run_mode(/*int8_ring=*/false);
    run_mode(/*int8_ring=*/true);
    std::printf("[PASS] sliding_window_gqa_non_causal_ring_wrap (BF16 + INT8 ring, non-causal + causal full_attention wrap)\n");
}

}  // namespace

void test_mistral5_dflash2_kit() {
    test_mtp_hot_q2_q3_gpu_parity();
    test_block_verify_min_p_gpu_parity();
    test_sliding_window_gqa_non_causal_ring_wrap();
    test_kit_dflash2_end_to_end();
}
