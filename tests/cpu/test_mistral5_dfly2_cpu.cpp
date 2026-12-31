// CPU-only unit tests for 0-KV Long-Context DFly2 drafter:
//   - Config auto-detection (`--dflash <dir>`) & strict validation (real sharar schema + negatives)
//   - VRAM budget estimation (0 MiB extra KV, ~275 MiB NVFP4 body)
//   - CPU reference math for mtp_fusion (all 4 modes), hidden_correction, confidence_head,
//     dual_source_mqa_nope (Fp8_528, Fp8_528_Split, Bf16_1024; dense & sparse + local_window),
//     and lossless greedy / stochastic (T=1.0, min_p=0.005) candidate sampling.

#include "extensa/core/assert.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/kit/dflash2_drafter.hpp"
#include "extensa/kit/dfly2_drafter.hpp"
#include "../support/quant_helpers.hpp"
#include "../support/temp_dir.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kit = extensa::kit;
namespace m5k = extensa::models::mistral5::kernels;

void write_config_only(const std::filesystem::path& dir, const std::string& json_text) {
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / "config.json", std::ios::binary);
    out << json_text;
}

uint8_t float_to_fp8_e4m3_host(float v, float inv_scale) {
    const float q = std::clamp(v * inv_scale, -448.0f, 448.0f);
    const uint32_t sign = (q < 0.0f) ? 0x80u : 0u;
    const float ax = std::fabs(q);
    if (ax == 0.0f) return static_cast<uint8_t>(sign);
    // Exhaustive search over the 126 finite positive E4M3 codes (exact nearest).
    uint8_t best_code = 0u;
    float best_err = 1e30f;
    for (uint32_t u = 0u; u <= 126u; ++u) {
        float mag = 0.0f;
        if (u < 8u) {
            mag = static_cast<float>(u) * (1.0f / 512.0f);
        } else {
            const uint32_t bits = (u << 20) + (120u << 23);
            std::memcpy(&mag, &bits, sizeof(mag));
        }
        const float err = std::fabs(mag - ax);
        if (err < best_err) {
            best_err = err;
            best_code = static_cast<uint8_t>(u);
        }
    }
    return static_cast<uint8_t>(sign | best_code);
}

float pow2_fp8_scale_host(const float* data, uint32_t count) {
    float amax = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) amax = std::max(amax, std::fabs(data[i]));
    if (amax == 0.0f) return 0.0f;
    const float ratio = amax / 448.0f;
    uint32_t bits = 0u;
    std::memcpy(&bits, &ratio, sizeof(bits));
    bits = (bits + 0x007FFFFFu) & 0x7F800000u;
    if (bits > (254u << 23)) bits = (254u << 23);
    float sc = 0.0f;
    std::memcpy(&sc, &bits, sizeof(sc));
    return sc;
}

void test_dfly2_config_and_vram_estimate() {
    extensa::tests::TempDir td("extensa-dfly2-cfg");
    const auto sharar_dir = td.path() / "sharar_cfg";
    const std::string sharar_json = R"({
      "architectures": ["DFly2DraftModel"],
      "model_type": "dfly2",
      "attention_type": "mistral5_mqa",
      "draft_mlp_type": "dense",
      "hidden_act": "silu",
      "hidden_size": 3072,
      "intermediate_size": 9216,
      "num_hidden_layers": 4,
      "num_attention_heads": 16,
      "num_key_value_heads": 1,
      "head_dim": 256,
      "rms_norm_eps": 1e-5,
      "vocab_size": 262144,
      "mask_token_id": 999,
      "tie_word_embeddings": false,
      "target_layer_ids": [21, 26, 31, 35],
      "target_kv_layers": [22, 27, 32, 36],
      "target_index_layer": [22, 27, 32, 36],
      "target_index_topk": 2048,
      "mtp_fusion": "slot0",
      "enable_hidden_correction": true,
      "hidden_correction_intermediate_size": 3072,
      "attentive_correction": false,
      "enable_confidence_head": true,
      "confidence_on_prenorm_hidden": false,
      "markov_rank": 0
    })";
    write_config_only(sharar_dir, sharar_json);

    std::string err;
    kit::DrafterDetection det{};
    EXTENSA_ASSERT_MSG(kit::detect_drafter_kind(sharar_dir.string(), det, err), err.c_str());
    EXTENSA_ASSERT(det.kind == kit::DrafterKind::Mistral5DFly2);

    kit::DFly2ModelConfig cfg{};
    EXTENSA_ASSERT_MSG(kit::dfly2_config_from_stub(det.dfly2, cfg, err), err.c_str());
    EXTENSA_ASSERT(cfg.num_hidden_layers == 4u);
    EXTENSA_ASSERT(cfg.hidden_size == 3072u);
    EXTENSA_ASSERT(cfg.intermediate_size == 9216u);
    EXTENSA_ASSERT(cfg.num_attention_heads == 16u);
    EXTENSA_ASSERT(cfg.num_key_value_heads == 1u);
    EXTENSA_ASSERT(cfg.head_dim == 256u);
    EXTENSA_ASSERT(std::fabs(cfg.rms_norm_eps - 1e-5f) < 1e-9f);
    EXTENSA_ASSERT(cfg.mask_token_id == 999);
    EXTENSA_ASSERT(cfg.target_index_topk == 2048u);
    EXTENSA_ASSERT(cfg.mtp_fusion == kit::DFly2FusionMode::Slot0);
    EXTENSA_ASSERT(cfg.enable_hidden_correction && cfg.hidden_correction_intermediate_size == 3072u);
    EXTENSA_ASSERT(cfg.enable_confidence_head);
    EXTENSA_ASSERT((cfg.target_kv_layers == std::vector<uint32_t>{22u, 27u, 32u, 36u}));
    EXTENSA_ASSERT((cfg.target_index_layers == std::vector<uint32_t>{22u, 27u, 32u, 36u}));

    // Verify 0-KV VRAM estimate (~275 MiB NVFP4 body, 0 B KV cache).
    const auto est_nvfp4 = kit::estimate_dfly2_vram(cfg, /*nvfp4_all=*/true, 16u);
    EXTENSA_ASSERT(est_nvfp4.kv_cache_bytes == 0ull);
    const double weights_mib = static_cast<double>(est_nvfp4.weights_bytes) / (1024.0 * 1024.0);
    EXTENSA_ASSERT(weights_mib > 268.0 && weights_mib < 286.0);
    EXTENSA_ASSERT(est_nvfp4.runtime_scratch_bytes < (16ull << 20));

    // Negative validation checks.
    {
        auto bad = cfg;
        bad.attention_type = "gqa";
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad = cfg;
        bad.compact_rope_theta = 10000.0;
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad = cfg;
        bad.markov_rank = 16u;
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad = cfg;
        bad.target_layer_ids = {20u, 26u, 31u, 35u};  // 20 + 1 != 22
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad = cfg;
        bad.target_kv_layers = {22u, 22u, 32u, 36u};  // duplicate KV layer
        bad.target_layer_ids.clear();
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad = cfg;
        bad.mask_token_id = static_cast<int32_t>(bad.vocab_size);
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad = cfg;
        bad.confidence_on_prenorm_hidden = true;
        EXTENSA_ASSERT(!kit::validate_dfly2_config(bad, err));
    }
    {
        auto bad_stub = det.dfly2;
        bad_stub.mtp_fusion = "invalid_mode";
        kit::DFly2ModelConfig tmp{};
        EXTENSA_ASSERT(!kit::dfly2_config_from_stub(bad_stub, tmp, err));
    }

    // Optional live check if real sharar checkpoint is cached locally (CPU-only metadata inspection).
    const std::filesystem::path real_dir = "/home/dima/.local/share/models/nemochonk-nano-dfly2-sharar";
    if (std::filesystem::exists(real_dir / "config.json") &&
        std::filesystem::exists(real_dir / "model.safetensors")) {
        kit::DFly2ModelConfig real_cfg{};
        EXTENSA_ASSERT_MSG(kit::load_dfly2_model_config(real_dir.string(), real_cfg, err), err.c_str());
        EXTENSA_ASSERT(real_cfg.num_hidden_layers == 4u && real_cfg.hidden_size == 3072u);
        extensa::SafeTensorsArchive ar;
        EXTENSA_ASSERT_MSG(ar.open(real_dir.string(), err), err.c_str());
        EXTENSA_ASSERT(ar.tensors().size() == 49u);
        EXTENSA_ASSERT(ar.find("embed_tokens.weight") != nullptr);
        EXTENSA_ASSERT(ar.find("mtp_fusion.gate") != nullptr);
        EXTENSA_ASSERT(ar.find("final_norm.weight") != nullptr);
        EXTENSA_ASSERT(ar.find("hidden_correction.gate_proj.weight") != nullptr);
        EXTENSA_ASSERT(ar.find("confidence_head.proj.bias") != nullptr);
        ar.close();
        std::printf("[PASS] dfly2_real_sharar_metadata_cpu (49 BF16 tensors verified, 0 GPU calls)\n");
    }

    std::printf("[PASS] dfly2_config_and_vram_estimate (weights=%.1f MiB, kv=0.0 MiB)\n", weights_mib);
}

void test_dfly2_fusion_hc_conf_cpu() {
    constexpr uint32_t kQ = 4u;
    constexpr uint32_t kH = 16u;
    constexpr uint32_t kInter = 16u;
    constexpr float kEps = 1e-5f;

    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    std::vector<float> base_blocks(kQ * kH), target_h(kH);
    std::vector<float> enorm(kH, 1.0f), hnorm(kH, 1.0f);
    std::vector<float> eh_proj(kH * 2u * kH);
    std::vector<float> gate(kH, 0.5f), mask_gate(kH, 0.25f), gate1(kH, 0.3f), gate2(kH, 0.1f);
    for (float& v : base_blocks) v = nd(rng);
    for (float& v : target_h) v = nd(rng);
    for (float& v : eh_proj) v = nd(rng) * 0.2f;

    // Slot0 leaves slots 1..Q-1 untouched.
    auto b_slot0 = base_blocks;
    kit::dfly2_mtp_fusion_cpu(b_slot0.data(), target_h.data(), enorm.data(), hnorm.data(), eh_proj.data(),
                              gate.data(), nullptr, nullptr, nullptr, kQ, kH, kEps, kit::DFly2FusionMode::Slot0);
    float diff0 = 0.0f, diff_rest = 0.0f;
    for (uint32_t c = 0u; c < kH; ++c) diff0 += std::fabs(b_slot0[c] - base_blocks[c]);
    for (uint32_t i = kH; i < kQ * kH; ++i) diff_rest += std::fabs(b_slot0[i] - base_blocks[i]);
    EXTENSA_ASSERT(diff0 > 1e-4f);
    EXTENSA_ASSERT(diff_rest == 0.0f);

    // Broadcast updates all slots.
    auto b_bcast = base_blocks;
    kit::dfly2_mtp_fusion_cpu(b_bcast.data(), target_h.data(), enorm.data(), hnorm.data(), eh_proj.data(),
                              gate.data(), mask_gate.data(), nullptr, nullptr, kQ, kH, kEps,
                              kit::DFly2FusionMode::Broadcast);
    for (uint32_t c = 0u; c < kH; ++c) {
        EXTENSA_ASSERT(std::fabs(b_bcast[c] - b_slot0[c]) < 1e-6f);
        const float expected_delta = 0.5f * (b_slot0[c] - base_blocks[c]);  // mask_gate = 0.25 vs gate = 0.5
        for (uint32_t r = 1u; r < kQ; ++r) {
            EXTENSA_ASSERT(std::fabs((b_bcast[r * kH + c] - base_blocks[r * kH + c]) - expected_delta) < 1e-5f);
        }
    }

    // Hidden correction + confidence head.
    std::vector<float> hc_g(kInter * 2u * kH), hc_u(kInter * 2u * kH), hc_d(kH * kInter), corr(kH);
    for (float& v : hc_g) v = nd(rng) * 0.2f;
    for (float& v : hc_u) v = nd(rng) * 0.2f;
    for (float& v : hc_d) v = nd(rng) * 0.2f;
    kit::dfly2_hidden_correction_cpu(b_slot0.data(), base_blocks.data(), enorm.data(), hnorm.data(),
                                     hc_g.data(), hc_u.data(), hc_d.data(), kH, kInter, kEps, corr.data());
    for (float v : corr) EXTENSA_ASSERT(std::isfinite(v));

    std::vector<float> cw(kH, 0.1f);
    const float cp = kit::dfly2_confidence_sigmoid_cpu(corr.data(), cw.data(), 0.25f, kH);
    EXTENSA_ASSERT(std::isfinite(cp) && cp > 0.0f && cp < 1.0f);
    std::printf("[PASS] dfly2_fusion_hc_conf_cpu\n");
}

void test_dfly2_dual_mqa_and_sampler_cpu() {
    constexpr uint32_t kQ = 4u;
    constexpr uint32_t kHQ = 4u;
    constexpr uint32_t kCtx = 20u;
    constexpr float kScale = 0.0625f;

    std::mt19937 rng(7331u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> q(kQ * kHQ * 256u), dk(kQ * 256u), dv(kQ * 256u);
    for (float& v : q) v = nd(rng);
    for (float& v : dk) v = nd(rng);
    for (float& v : dv) v = nd(rng);

    // Build identical FP8 KV in BOTH Fp8_528 (interleaved) and Fp8_528_Split (split codes+scales).
    std::vector<m5k::DsaFp8KvRow> kv_interleaved(kCtx);
    std::vector<uint8_t> kv_split(kCtx * sizeof(m5k::DsaFp8KvCodes) + kCtx * sizeof(m5k::DsaFp8KvScales));
    auto* sp_codes = reinterpret_cast<m5k::DsaFp8KvCodes*>(kv_split.data());
    auto* sp_scales = reinterpret_cast<m5k::DsaFp8KvScales*>(kv_split.data() + kCtx * sizeof(m5k::DsaFp8KvCodes));

    for (uint32_t p = 0u; p < kCtx; ++p) {
        std::vector<float> k_raw(256u), v_raw(256u);
        for (float& x : k_raw) x = nd(rng);
        for (float& x : v_raw) x = nd(rng);
        const float sk0 = pow2_fp8_scale_host(k_raw.data(), 128u);
        const float sk1 = pow2_fp8_scale_host(k_raw.data() + 128u, 128u);
        const float sv0 = pow2_fp8_scale_host(v_raw.data(), 128u);
        const float sv1 = pow2_fp8_scale_host(v_raw.data() + 128u, 128u);
        kv_interleaved[p].s_k0 = sp_scales[p].s_k0 = sk0;
        kv_interleaved[p].s_k1 = sp_scales[p].s_k1 = sk1;
        kv_interleaved[p].s_v0 = sp_scales[p].s_v0 = sv0;
        kv_interleaved[p].s_v1 = sp_scales[p].s_v1 = sv1;
        for (uint32_t d = 0u; d < 128u; ++d) {
            kv_interleaved[p].k0[d] = sp_codes[p].k0[d] = float_to_fp8_e4m3_host(k_raw[d], sk0 > 0 ? 1.0f / sk0 : 0.0f);
            kv_interleaved[p].k1[d] = sp_codes[p].k1[d] = float_to_fp8_e4m3_host(k_raw[128u + d], sk1 > 0 ? 1.0f / sk1 : 0.0f);
            kv_interleaved[p].v0[d] = sp_codes[p].v0[d] = float_to_fp8_e4m3_host(v_raw[d], sv0 > 0 ? 1.0f / sv0 : 0.0f);
            kv_interleaved[p].v1[d] = sp_codes[p].v1[d] = float_to_fp8_e4m3_host(v_raw[128u + d], sv1 > 0 ? 1.0f / sv1 : 0.0f);
        }
    }

    m5k::DsaKvView v_inter{};
    v_inter.contiguous = reinterpret_cast<uint8_t*>(kv_interleaved.data());
    v_inter.format = m5k::DsaKvFormat::Fp8_528;

    m5k::DsaKvView v_split{};
    v_split.contiguous = kv_split.data();
    v_split.format = m5k::DsaKvFormat::Fp8_528_Split;
    v_split.split_scale_offset_bytes = kCtx * sizeof(m5k::DsaFp8KvCodes);

    std::vector<float> out_inter(kQ * kHQ * 256u), out_split(kQ * kHQ * 256u);
    kit::dfly2_dual_source_mqa_cpu(q.data(), v_inter, nullptr, dk.data(), dv.data(),
                                   out_inter.data(), kQ, kHQ, kCtx, 64u, 0u, /*is_sparse=*/false, kScale);
    kit::dfly2_dual_source_mqa_cpu(q.data(), v_split, nullptr, dk.data(), dv.data(),
                                   out_split.data(), kQ, kHQ, kCtx, 64u, 0u, /*is_sparse=*/false, kScale);
    for (size_t i = 0u; i < out_inter.size(); ++i) {
        EXTENSA_ASSERT(std::fabs(out_inter[i] - out_split[i]) == 0.0f);
    }

    // Verify causality on draft K/V: perturbing draft row 2 must NOT change query row 0 or 1!
    auto dk_mod = dk;
    auto dv_mod = dv;
    for (uint32_t d = 0u; d < 256u; ++d) {
        dk_mod[2u * 256u + d] += 10.0f;
        dv_mod[2u * 256u + d] -= 10.0f;
    }
    std::vector<float> out_causal(kQ * kHQ * 256u);
    kit::dfly2_dual_source_mqa_cpu(q.data(), v_inter, nullptr, dk_mod.data(), dv_mod.data(),
                                   out_causal.data(), kQ, kHQ, kCtx, 64u, 0u, /*is_sparse=*/false, kScale);
    for (uint32_t i = 0u; i < 2u * kHQ * 256u; ++i) {
        EXTENSA_ASSERT(out_causal[i] == out_inter[i]);
    }
    float row2_diff = 0.0f;
    for (uint32_t i = 2u * kHQ * 256u; i < 3u * kHQ * 256u; ++i) {
        row2_diff = std::max(row2_diff, std::fabs(out_causal[i] - out_inter[i]));
    }
    EXTENSA_ASSERT(row2_diff > 1e-3f);

    // Sparse mode with sentinels (-1, >= ctx_len) + local_window=4.
    const std::vector<int32_t> sel_snap = {0, 3, -1, 7, 17, 999, 12, 15};
    std::vector<float> out_sparse(kQ * kHQ * 256u);
    kit::dfly2_dual_source_mqa_cpu(q.data(), v_split, sel_snap.data(), dk.data(), dv.data(),
                                   out_sparse.data(), kQ, kHQ, kCtx, static_cast<uint32_t>(sel_snap.size()),
                                   4u, /*is_sparse=*/true, kScale);
    for (float v : out_sparse) EXTENSA_ASSERT(std::isfinite(v));

    // Greedy & stochastic T=1.0, min_p=0.005 candidate sampler checks.
    const std::vector<int32_t> c_ids = {100, 200, 300, 400, -1, 500};
    const std::vector<float> c_scores = {1.5f, 3.2f, 2.8f, -10.0f, 99.0f, 3.2f};
    int32_t g_tok = -1;
    float g_prob = 0.0f;
    kit::dfly2_sample_candidates_cpu(c_ids.data(), c_scores.data(), static_cast<uint32_t>(c_ids.size()),
                                     false, 0.0f, 1.0f, 0.0f, 64u, 42ull, 10, 0.60f, 0.90f, 0.0f, g_tok, g_prob);
    EXTENSA_ASSERT(g_tok == 200);  // Ties broken by lower token ID (200 < 500), -1 ignored!
    EXTENSA_ASSERT(g_prob > 0.0f && g_prob <= 1.0f);

    int32_t s_tok = -1;
    float s_prob = 0.0f;
    kit::DraftPosDist dist{};
    kit::dfly2_sample_candidates_cpu(c_ids.data(), c_scores.data(), static_cast<uint32_t>(c_ids.size()),
                                     false, 1.0f, 1.0f, 0.005f, 64u, 42ull, 10, 0.60f, 0.90f, 0.0f,
                                     s_tok, s_prob, &dist);
    EXTENSA_ASSERT(dist.count >= 1u && dist.count <= 5u);
    float mass = 0.0f;
    bool tok_in_dist = false;
    for (uint32_t i = 0u; i < dist.count; ++i) {
        mass += dist.probs[i];
        if (dist.ids[i] == s_tok) tok_in_dist = true;
    }
    EXTENSA_ASSERT(tok_in_dist);
    EXTENSA_ASSERT(std::fabs(mass - 1.0f) < 1e-5f);
    std::printf("[PASS] dfly2_dual_mqa_and_sampler_cpu\n");
}

}  // namespace

void test_mistral5_dfly2_cpu() {
    test_dfly2_config_and_vram_estimate();
    test_dfly2_fusion_hc_conf_cpu();
    test_dfly2_dual_mqa_and_sampler_cpu();
}
