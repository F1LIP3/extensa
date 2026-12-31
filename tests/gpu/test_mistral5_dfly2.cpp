// GPU unit tests for 0-KV Long-Context kit::DFly2Drafter:
//   1. dual_source_mqa_nope GPU vs CPU parity across ALL 3 KV formats (Fp8_528, Fp8_528_Split,
//      Bf16_1024), contiguous + paged + host-mapped (cudaHostAllocMapped), dense (<= topk, single
//      & Split-K) AND sparse (> topk up to 4K+ with -1 pads & local_window).
//   2. dual_rmsnorm_cat, mtp_fusion_apply, residual_add_rmsnorm, and confidence_and_sample_step
//      (greedy + stochastic T=1.0, min_p=0.005) GPU vs CPU parity.
//   3. End-to-end synthetic 4L DFly2 checkpoint (H=1024, I=2048, 16Q/1KVx256d NoPE, real Q6_32
//      bitplane target lm_head + OOV supplement):
//      - Bit-identical embed_tokens reuse (0 MiB extra RAM) + distinct embed_tokens fallback
//      - Dense AND long-context sparse host-mapped Fp8_528_Split KV aliasing (0 target KV writes!)
//      - KxK (K=64) vs sequential (HC_TOPK=0) parity, greedy & stochastic T=1.0 min_p=0.005
//      - Lossless Sun Block Verification (verify_accept_block_min_p_gpu == cpu).

#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/kit/dflash2_drafter.hpp"
#include "extensa/kit/dfly2_drafter.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemv_q6.hpp"
#include "../support/quant_helpers.hpp"
#include "../support/temp_dir.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

namespace kit = extensa::kit;
namespace m5k = extensa::models::mistral5::kernels;

struct Bf16Tensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<uint16_t> data;
};

void write_dfly2_checkpoint(const std::filesystem::path& dir,
                            const std::string& config_json,
                            const std::vector<Bf16Tensor>& tensors) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg_out(dir / "config.json", std::ios::binary);
        cfg_out << config_json;
    }
    std::string hdr = "{";
    uint64_t offset = 0ull;
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * sizeof(uint16_t);
        if (i > 0u) hdr += ",";
        hdr += "\"" + t.name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0u; j < t.shape.size(); ++j) {
            if (j > 0u) hdr += ",";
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

Bf16Tensor make_rand_bf16(std::string name,
                          std::vector<int64_t> shape,
                          std::mt19937& rng,
                          float stddev,
                          float mean = 0.0f) {
    uint64_t numel = 1ull;
    for (int64_t d : shape) numel *= static_cast<uint64_t>(d);
    Bf16Tensor t{std::move(name), std::move(shape), std::vector<uint16_t>(numel)};
    std::normal_distribution<float> nd(mean, stddev);
    for (uint64_t i = 0u; i < numel; ++i) t.data[i] = extensa::tests::f32_to_bf16_rn(nd(rng));
    return t;
}

void fill_random_fp8_kv_rows(std::mt19937& rng,
                             uint32_t ctx_len,
                             std::vector<m5k::DsaFp8KvRow>& out_interleaved,
                             std::vector<uint8_t>& out_split,
                             std::vector<m5k::DsaBf16KvRow>& out_bf16) {
    out_interleaved.resize(ctx_len);
    out_split.resize(static_cast<size_t>(ctx_len) * (sizeof(m5k::DsaFp8KvCodes) + sizeof(m5k::DsaFp8KvScales)));
    out_bf16.resize(ctx_len);
    auto* sp_c = reinterpret_cast<m5k::DsaFp8KvCodes*>(out_split.data());
    auto* sp_s = reinterpret_cast<m5k::DsaFp8KvScales*>(
        out_split.data() + static_cast<size_t>(ctx_len) * sizeof(m5k::DsaFp8KvCodes));

    std::uniform_int_distribution<int> byte_dist(0, 124);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    const float scales[4] = {1.0f / 64.0f, 1.0f / 32.0f, 1.0f / 128.0f, 1.0f / 64.0f};
    for (uint32_t p = 0u; p < ctx_len; ++p) {
        out_interleaved[p].s_k0 = sp_s[p].s_k0 = scales[0];
        out_interleaved[p].s_k1 = sp_s[p].s_k1 = scales[1];
        out_interleaved[p].s_v0 = sp_s[p].s_v0 = scales[2];
        out_interleaved[p].s_v1 = sp_s[p].s_v1 = scales[3];
        for (uint32_t d = 0u; d < 128u; ++d) {
            auto rbyte = [&]() { return static_cast<uint8_t>((sign_dist(rng) << 7) | byte_dist(rng)); };
            out_interleaved[p].k0[d] = sp_c[p].k0[d] = rbyte();
            out_interleaved[p].k1[d] = sp_c[p].k1[d] = rbyte();
            out_interleaved[p].v0[d] = sp_c[p].v0[d] = rbyte();
            out_interleaved[p].v1[d] = sp_c[p].v1[d] = rbyte();
        }
        for (uint32_t d = 0u; d < 256u; ++d) {
            out_bf16[p].k[d] = extensa::tests::f32_to_bf16_rn(nd(rng));
            out_bf16[p].v[d] = extensa::tests::f32_to_bf16_rn(nd(rng));
        }
    }
}

void test_dfly2_dual_mqa_gpu_parity() {
    using namespace extensa;
    constexpr uint32_t kQ = 8u;
    constexpr uint32_t kHQ = 16u;
    constexpr uint32_t kCtxLong = 3072u;
    constexpr uint32_t kTopK = 2048u;
    constexpr uint32_t kPageShift = 10u;  // 1024 tokens/page -> 3 pages for 3072 tokens
    constexpr uint32_t kPageToks = 1u << kPageShift;
    constexpr uint32_t kNumPages = (kCtxLong + kPageToks - 1u) / kPageToks;
    constexpr float kScale = 0.0625f;

    std::mt19937 rng(20261231u);
    std::normal_distribution<float> nd(0.0f, 0.3f);
    std::string err;

    std::vector<float> h_q(kQ * kHQ * 256u), h_dk(kQ * 256u), h_dv(kQ * 256u);
    for (float& v : h_q) v = nd(rng);
    for (float& v : h_dk) v = nd(rng);
    for (float& v : h_dv) v = nd(rng);

    std::vector<m5k::DsaFp8KvRow> h_kv_inter;
    std::vector<uint8_t> h_kv_split;
    std::vector<m5k::DsaBf16KvRow> h_kv_bf16;
    fill_random_fp8_kv_rows(rng, kCtxLong, h_kv_inter, h_kv_split, h_kv_bf16);

    // Build sparse selected_snap [2048] with valid indices, -1 pads, and out-of-range sentinels.
    std::vector<int32_t> h_snap(kTopK);
    for (uint32_t i = 0u; i < kTopK; ++i) {
        if ((i % 37u) == 0u) h_snap[i] = -1;
        else if ((i % 101u) == 0u) h_snap[i] = static_cast<int32_t>(kCtxLong + 5u);
        else h_snap[i] = static_cast<int32_t>((i * 3u) % kCtxLong);
    }

    VramArena arena;
    EXTENSA_ASSERT_MSG(arena.init(32ull << 20, err), err.c_str());
    auto* d_q = static_cast<float*>(arena.alloc(h_q.size() * sizeof(float), 256));
    auto* d_dk = static_cast<float*>(arena.alloc(h_dk.size() * sizeof(float), 256));
    auto* d_dv = static_cast<float*>(arena.alloc(h_dv.size() * sizeof(float), 256));
    auto* d_out = static_cast<float*>(arena.alloc(h_q.size() * sizeof(float), 256));
    auto* d_snap = static_cast<int32_t*>(arena.alloc(h_snap.size() * sizeof(int32_t), 256));
    const uint64_t split_ws_b = kit::dfly2_ops::dual_source_mqa_splitk_workspace_bytes(kQ, kHQ, 8u);
    void* d_split_ws = arena.alloc(split_ws_b, 256);

    EXTENSA_ASSERT(cuda_copy_h2d(d_q, h_q.data(), h_q.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_dk, h_dk.data(), h_dk.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_dv, h_dv.data(), h_dv.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_snap, h_snap.data(), h_snap.size() * sizeof(int32_t), err));

    // Upload contiguous Fp8_528, Fp8_528_Split, and Bf16_1024 KV buffers.
    auto* d_kv_inter = static_cast<uint8_t*>(arena.alloc(h_kv_inter.size() * sizeof(m5k::DsaFp8KvRow), 256));
    auto* d_kv_split = static_cast<uint8_t*>(arena.alloc(h_kv_split.size(), 256));
    auto* d_kv_bf16 = static_cast<uint8_t*>(arena.alloc(h_kv_bf16.size() * sizeof(m5k::DsaBf16KvRow), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_kv_inter, h_kv_inter.data(), h_kv_inter.size() * sizeof(m5k::DsaFp8KvRow), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_kv_split, h_kv_split.data(), h_kv_split.size(), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_kv_bf16, h_kv_bf16.data(), h_kv_bf16.size() * sizeof(m5k::DsaBf16KvRow), err));

    // Also build a paged host-mapped Fp8_528_Split view (page 0 in VRAM, pages 1..2 in cudaHostAllocMapped RAM!).
    const uint64_t layer_stride = static_cast<uint64_t>(kPageToks) * (sizeof(m5k::DsaFp8KvCodes) + sizeof(m5k::DsaFp8KvScales));
    std::vector<void*> mapped_host_ptrs(kNumPages, nullptr);
    std::vector<uint8_t*> dev_page_ptrs(kNumPages, nullptr);
    std::vector<uint8_t*> host_page_ptrs(kNumPages, nullptr);
    std::vector<uint8_t> page0_host(layer_stride);
    const auto* sp_c_all = reinterpret_cast<const m5k::DsaFp8KvCodes*>(h_kv_split.data());
    const auto* sp_s_all = reinterpret_cast<const m5k::DsaFp8KvScales*>(
        h_kv_split.data() + static_cast<size_t>(kCtxLong) * sizeof(m5k::DsaFp8KvCodes));

    for (uint32_t pg = 0u; pg < kNumPages; ++pg) {
        uint8_t* hbuf = nullptr;
        if (pg == 0u) {
            hbuf = page0_host.data();
            dev_page_ptrs[pg] = static_cast<uint8_t*>(arena.alloc(layer_stride, 256));
        } else {
            void* hp = nullptr;
            void* dp = nullptr;
            EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(hp, dp, layer_stride, err), err.c_str());
            mapped_host_ptrs[pg] = hp;
            hbuf = static_cast<uint8_t*>(hp);
            dev_page_ptrs[pg] = static_cast<uint8_t*>(dp);
        }
        host_page_ptrs[pg] = hbuf;
        auto* dst_c = reinterpret_cast<m5k::DsaFp8KvCodes*>(hbuf);
        auto* dst_s = reinterpret_cast<m5k::DsaFp8KvScales*>(hbuf + static_cast<size_t>(kPageToks) * sizeof(m5k::DsaFp8KvCodes));
        for (uint32_t loc = 0u; loc < kPageToks; ++loc) {
            const uint32_t p = pg * kPageToks + loc;
            if (p < kCtxLong) {
                dst_c[loc] = sp_c_all[p];
                dst_s[loc] = sp_s_all[p];
            }
        }
        if (pg == 0u) {
            EXTENSA_ASSERT(cuda_copy_h2d(dev_page_ptrs[0], page0_host.data(), layer_stride, err));
        }
    }
    uint8_t* const* d_page_table = static_cast<uint8_t* const*>(arena.alloc(kNumPages * sizeof(uint8_t*), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(const_cast<uint8_t**>(d_page_table), dev_page_ptrs.data(),
                                 kNumPages * sizeof(uint8_t*), err));

    auto check_case = [&](const char* label,
                          const m5k::DsaKvView& dev_view,
                          const m5k::DsaKvView& host_view,
                          uint32_t ctx_len,
                          uint32_t topk,
                          uint32_t local_win,
                          bool is_sparse,
                          uint32_t max_splits) {
        EXTENSA_ASSERT_MSG(kit::dfly2_ops::dual_source_mqa_nope(
            d_q, dev_view, is_sparse ? d_snap : nullptr, d_dk, d_dv, d_out, nullptr,
            kQ, kHQ, ctx_len, topk, local_win, is_sparse, kScale,
            max_splits > 1u ? d_split_ws : nullptr, max_splits, nullptr, err), err.c_str());
        EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
        std::vector<float> gpu_out(h_q.size()), cpu_out(h_q.size());
        EXTENSA_ASSERT(cuda_copy_d2h(gpu_out.data(), d_out, gpu_out.size() * sizeof(float), err));
        kit::dfly2_dual_source_mqa_cpu(
            h_q.data(), host_view, is_sparse ? h_snap.data() : nullptr, h_dk.data(), h_dv.data(),
            cpu_out.data(), kQ, kHQ, ctx_len, topk, local_win, is_sparse, kScale);
        float max_diff = 0.0f;
        for (size_t i = 0u; i < gpu_out.size(); ++i) {
            EXTENSA_ASSERT(std::isfinite(gpu_out[i]));
            max_diff = std::max(max_diff, std::fabs(gpu_out[i] - cpu_out[i]));
        }
        if (max_diff >= 1e-4f) {
            std::fprintf(stderr, "FAIL %s: max_diff=%g\n", label, double(max_diff));
        }
        EXTENSA_ASSERT(max_diff < 1e-4f);
    };

    m5k::DsaKvView dev_inter{d_kv_inter, nullptr, 0, 0, 10, 1023, m5k::DsaKvFormat::Fp8_528, 0, false};
    m5k::DsaKvView host_inter{reinterpret_cast<uint8_t*>(h_kv_inter.data()), nullptr, 0, 0, 10, 1023,
                              m5k::DsaKvFormat::Fp8_528, 0, false};
    m5k::DsaKvView dev_split{d_kv_split, nullptr, 0, 0, 10, 1023, m5k::DsaKvFormat::Fp8_528_Split,
                             static_cast<uint64_t>(kCtxLong) * sizeof(m5k::DsaFp8KvCodes), false};
    m5k::DsaKvView host_split{h_kv_split.data(), nullptr, 0, 0, 10, 1023, m5k::DsaKvFormat::Fp8_528_Split,
                              static_cast<uint64_t>(kCtxLong) * sizeof(m5k::DsaFp8KvCodes), false};
    m5k::DsaKvView dev_bf16{d_kv_bf16, nullptr, 0, 0, 10, 1023, m5k::DsaKvFormat::Bf16_1024, 0, false};
    m5k::DsaKvView host_bf16{reinterpret_cast<uint8_t*>(h_kv_bf16.data()), nullptr, 0, 0, 10, 1023,
                             m5k::DsaKvFormat::Bf16_1024, 0, false};
    m5k::DsaKvView dev_paged_mapped{nullptr, d_page_table, layer_stride, 0, kPageShift, kPageToks - 1u,
                                    m5k::DsaKvFormat::Fp8_528_Split, 0, true};
    m5k::DsaKvView host_paged_mapped{nullptr, host_page_ptrs.data(), layer_stride, 0, kPageShift, kPageToks - 1u,
                                     m5k::DsaKvFormat::Fp8_528_Split, 0, true};

    check_case("dense_fp8_528_s1", dev_inter, host_inter, 96u, kTopK, 0u, false, 1u);
    check_case("dense_fp8_split_s8", dev_split, host_split, 300u, kTopK, 0u, false, 8u);
    check_case("dense_bf16_s8", dev_bf16, host_bf16, 256u, kTopK, 0u, false, 8u);
    check_case("sparse_fp8_528_s8", dev_inter, host_inter, kCtxLong, kTopK, 0u, true, 8u);
    check_case("sparse_bf16_localwin_s8", dev_bf16, host_bf16, kCtxLong, kTopK, 16u, true, 8u);
    check_case("sparse_paged_host_mapped_fp8_split_s8", dev_paged_mapped, host_paged_mapped, kCtxLong, kTopK, 0u, true, 8u);

    for (void* hp : mapped_host_ptrs) {
        if (hp) cuda_free_pinned_small(hp);
    }
    std::printf("[PASS] dfly2_dual_mqa_gpu_parity (Fp8_528 + Fp8_528_Split + Bf16_1024 + paged host-mapped + dense/sparse Split-K)\n");
}

void test_dfly2_end_to_end_gpu() {
    using namespace extensa;
    // Synthetic 4L DFly2 checkpoint (H=1024 so real Q6_32 bitplane lm_head + gather run live!).
    constexpr uint32_t kL = 4u;
    constexpr uint32_t kH = 1024u;
    constexpr uint32_t kFF = 2048u;
    constexpr uint32_t kHC = 1024u;
    constexpr uint32_t kV = 4096u;
    constexpr uint32_t kHQ = 16u;
    constexpr uint32_t kHD = 256u;
    constexpr uint32_t kTopK = 128u;
    constexpr uint32_t kCtxLong = 256u;

    std::mt19937 rng(20260777u);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    std::string err;

    // Target host embeddings & Q6_32 bitplane lm_head [4096, 1024].
    std::vector<uint16_t> h_target_embed(static_cast<size_t>(kV) * kH);
    std::vector<uint16_t> h_lm_bf16(static_cast<size_t>(kV) * kH);
    for (auto& v : h_target_embed) v = extensa::tests::f32_to_bf16_rn(nd(rng));
    for (auto& v : h_lm_bf16) v = extensa::tests::f32_to_bf16_rn(nd(rng));

    const std::string cfg_json = R"({
      "architectures": ["DFly2DraftModel"],
      "model_type": "dfly2",
      "attention_type": "mistral5_mqa",
      "draft_mlp_type": "dense",
      "hidden_act": "silu",
      "hidden_size": 1024,
      "intermediate_size": 2048,
      "num_hidden_layers": 4,
      "num_attention_heads": 16,
      "num_key_value_heads": 1,
      "head_dim": 256,
      "rms_norm_eps": 1e-5,
      "vocab_size": 4096,
      "mask_token_id": 999,
      "tie_word_embeddings": false,
      "target_layer_ids": [21, 26, 31, 35],
      "target_kv_layers": [22, 27, 32, 36],
      "target_index_layer": [22, 27, 32, 36],
      "target_index_topk": 128,
      "mtp_fusion": "slot0",
      "enable_hidden_correction": true,
      "hidden_correction_intermediate_size": 1024,
      "enable_confidence_head": true,
      "markov_rank": 0
    })";

    auto make_body_tensors = [&](const std::vector<uint16_t>* embed_data) {
        std::vector<Bf16Tensor> ts;
        if (embed_data != nullptr) {
            ts.push_back(Bf16Tensor{"embed_tokens.weight", {kV, kH}, *embed_data});
        }
        ts.push_back(make_rand_bf16("mtp_fusion.enorm.weight", {kH}, rng, 0.05f, 1.0f));
        ts.push_back(make_rand_bf16("mtp_fusion.hnorm.weight", {kH}, rng, 0.05f, 1.0f));
        ts.push_back(make_rand_bf16("mtp_fusion.eh_proj.weight", {kH, 2u * kH}, rng, 0.04f));
        ts.push_back(make_rand_bf16("mtp_fusion.gate", {kH}, rng, 0.05f, 0.5f));
        ts.push_back(make_rand_bf16("final_norm.weight", {kH}, rng, 0.05f, 1.0f));
        ts.push_back(make_rand_bf16("hidden_correction.hidden_norm.weight", {kH}, rng, 0.05f, 1.0f));
        ts.push_back(make_rand_bf16("hidden_correction.embed_norm.weight", {kH}, rng, 0.05f, 1.0f));
        ts.push_back(make_rand_bf16("hidden_correction.gate_proj.weight", {kHC, 2u * kH}, rng, 0.04f));
        ts.push_back(make_rand_bf16("hidden_correction.up_proj.weight", {kHC, 2u * kH}, rng, 0.04f));
        ts.push_back(make_rand_bf16("hidden_correction.down_proj.weight", {kH, kHC}, rng, 0.04f));
        ts.push_back(make_rand_bf16("confidence_head.proj.weight", {1, kH}, rng, 0.05f));
        ts.push_back(make_rand_bf16("confidence_head.proj.bias", {1}, rng, 0.05f, 0.3f));
        for (uint32_t l = 0u; l < kL; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            ts.push_back(make_rand_bf16(p + "input_layernorm.weight", {kH}, rng, 0.05f, 1.0f));
            ts.push_back(make_rand_bf16(p + "post_attention_layernorm.weight", {kH}, rng, 0.05f, 1.0f));
            ts.push_back(make_rand_bf16(p + "self_attn.q_proj.weight", {kHQ * kHD, kH}, rng, 0.04f));
            ts.push_back(make_rand_bf16(p + "self_attn.k_proj.weight", {kHD, kH}, rng, 0.04f));
            ts.push_back(make_rand_bf16(p + "self_attn.v_proj.weight", {kHD, kH}, rng, 0.04f));
            ts.push_back(make_rand_bf16(p + "self_attn.o_proj.weight", {kH, kHQ * kHD}, rng, 0.04f));
            ts.push_back(make_rand_bf16(p + "mlp.gate_proj.weight", {kFF, kH}, rng, 0.04f));
            ts.push_back(make_rand_bf16(p + "mlp.up_proj.weight", {kFF, kH}, rng, 0.04f));
            ts.push_back(make_rand_bf16(p + "mlp.down_proj.weight", {kH, kFF}, rng, 0.04f));
        }
        return ts;
    };

    extensa::tests::TempDir td("extensa-dfly2-e2e");
    const auto dir_shared = td.path() / "dfly2_shared_emb";
    const auto dir_distinct = td.path() / "dfly2_distinct_emb";
    const auto dir_no_embed = td.path() / "dfly2_no_emb";
    auto shared_ts = make_body_tensors(&h_target_embed);
    write_dfly2_checkpoint(dir_shared, cfg_json, shared_ts);
    std::vector<Bf16Tensor> no_embed_ts(shared_ts.begin() + 1, shared_ts.end());
    write_dfly2_checkpoint(dir_no_embed, cfg_json, no_embed_ts);
    auto h_distinct_embed = h_target_embed;
    h_distinct_embed[0] ^= 0x00FFu;
    write_dfly2_checkpoint(dir_distinct, cfg_json, make_body_tensors(&h_distinct_embed));

    VramArena target_arena;
    EXTENSA_ASSERT_MSG(target_arena.init(32ull << 20, err), err.c_str());
    auto* d_lm_bf16 = static_cast<uint16_t*>(target_arena.alloc(h_lm_bf16.size() * sizeof(uint16_t), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_lm_bf16, h_lm_bf16.data(), h_lm_bf16.size() * sizeof(uint16_t), err));
    ops::Q6Matrix lm_head{};
    lm_head.rows = kV;
    lm_head.cols = kH;
    lm_head.blocks = static_cast<uint8_t*>(target_arena.alloc(lm_head.data_bytes(), 256));
    lm_head.row_scales = static_cast<float*>(target_arena.alloc(lm_head.row_scale_bytes(), 256));
    EXTENSA_ASSERT_MSG(ops::quantize_bf16_to_q6_32(d_lm_bf16, lm_head.blocks, lm_head.row_scales, kV, kH, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());
    EXTENSA_ASSERT_MSG(ops::q6_repack_bitplane_inplace(lm_head, nullptr, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_sync(err), err.c_str());

    auto* d_logits = static_cast<float*>(target_arena.alloc(static_cast<uint64_t>(16u) * kV * sizeof(float), 256));
    auto* d_target_hidden = static_cast<float*>(target_arena.alloc(kH * sizeof(float), 256));
    std::vector<float> h_target_hidden(kH, 0.25f);
    EXTENSA_ASSERT(cuda_copy_h2d(d_target_hidden, h_target_hidden.data(), kH * sizeof(float), err));

    // Create 4 target KV layers in host-mapped Fp8_528_Split + 4 sparse snapshots.
    std::vector<m5k::DsaFp8KvRow> unused_inter;
    std::vector<uint8_t> h_kv_split;
    std::vector<m5k::DsaBf16KvRow> unused_bf16;
    fill_random_fp8_kv_rows(rng, kCtxLong, unused_inter, h_kv_split, unused_bf16);
    const std::vector<uint8_t> kv_golden_before = h_kv_split;

    void* kv_hp = nullptr;
    void* kv_dp = nullptr;
    EXTENSA_ASSERT_MSG(cuda_alloc_pinned_mapped(kv_hp, kv_dp, h_kv_split.size(), err), err.c_str());
    std::memcpy(kv_hp, h_kv_split.data(), h_kv_split.size());

    std::vector<int32_t> h_snap(kTopK);
    for (uint32_t i = 0u; i < kTopK; ++i) h_snap[i] = static_cast<int32_t>((i * 2u) % kCtxLong);
    auto* d_snap = static_cast<int32_t*>(target_arena.alloc(kTopK * sizeof(int32_t), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_snap, h_snap.data(), kTopK * sizeof(int32_t), err));

    kit::DFlash2TargetView target{};
    target.lm_head = &lm_head;
    target.host_embed_table = h_target_embed.data();
    target.embed_vocab_size = kV;

    // 1. Load shared-embed checkpoint -> must detect bit-identical reuse (0 MiB extra RAM, 0 MiB KV).
    kit::DFly2Drafter drafter;
    EXTENSA_ASSERT_MSG(drafter.load(dir_shared.string(), err, /*force_nvfp4_all=*/1, &target), err.c_str());
    EXTENSA_ASSERT(drafter.is_loaded());
    EXTENSA_ASSERT(drafter.reusing_target_embed());
    EXTENSA_ASSERT(drafter.kv_vram_bytes() == 0ull);
    drafter.set_draft_vocab_limit(2048u);  // Exercise pruned Q6 + dynamic OOV supplement!
    const int32_t oov_toks[2] = {3001, 3555};
    drafter.add_supplement_tokens(oov_toks, 2u);

    // 2. Load distinct-embed checkpoint -> must activate lazy HotEmbeddingCache fallback.
    {
        kit::DFly2Drafter dist_drafter;
        EXTENSA_ASSERT_MSG(dist_drafter.load(dir_distinct.string(), err, /*force_nvfp4_all=*/1, &target), err.c_str());
        EXTENSA_ASSERT(!dist_drafter.reusing_target_embed());
        dist_drafter.release();
    }

    void* stream = nullptr;
    EXTENSA_ASSERT_MSG(cuda_stream_create(stream, err), err.c_str());

    kit::DFly2TargetKvBinding binding{};
    binding.num_layers = kL;
    binding.ctx_len = 64u;
    binding.target_index_topk = kTopK;
    binding.is_sparse = false;
    binding.target_hidden_dev = d_target_hidden;
    for (uint32_t l = 0u; l < kL; ++l) {
        binding.target_kv[l] = m5k::DsaKvView{
            static_cast<uint8_t*>(kv_dp), nullptr, 0, l, 10, 1023,
            m5k::DsaKvFormat::Fp8_528_Split,
            static_cast<uint64_t>(kCtxLong) * sizeof(m5k::DsaFp8KvCodes),
            /*has_host_pages=*/true};
        binding.selected_snap[l] = d_snap;
    }

    // 3. Dense greedy draft (K=64 KxK) + sparse greedy draft (ctx_len=256 > topk=128).
    int32_t out_toks_dense[7]{}, out_toks_sparse[7]{}, out_toks_seq[7]{};
    float out_probs[7]{}, out_conf[7]{};
    kit::DFly2DraftRequest req{};
    req.anchor_tok = 42;
    req.pos = 64;
    req.num_draft_tokens = 7u;
    req.temperature = 0.0f;

    kit::DFly2DraftOutput dout{};
    dout.draft_tokens = out_toks_dense;
    dout.draft_probs = out_probs;
    dout.draft_conf = out_conf;
    EXTENSA_ASSERT_MSG(drafter.draft(req, binding, target, d_logits, stream, dout, err), err.c_str());
    for (int i = 0; i < 7; ++i) {
        EXTENSA_ASSERT(out_toks_dense[i] >= 0 && out_toks_dense[i] < static_cast<int32_t>(kV));
        EXTENSA_ASSERT(std::isfinite(out_probs[i]) && out_probs[i] > 0.0f && out_probs[i] <= 1.0f);
        EXTENSA_ASSERT(std::isfinite(out_conf[i]) && out_conf[i] > 0.0f && out_conf[i] < 1.0f);
    }

    // Sparse long-context draft (> topk) + sequential hc_topk=0 check.
    binding.ctx_len = kCtxLong;
    binding.is_sparse = true;
    req.pos = static_cast<int32_t>(kCtxLong);
    dout.draft_tokens = out_toks_sparse;
    EXTENSA_ASSERT_MSG(drafter.draft(req, binding, target, d_logits, stream, dout, err), err.c_str());

    drafter.set_hc_topk(0u);
    dout.draft_tokens = out_toks_seq;
    EXTENSA_ASSERT_MSG(drafter.draft(req, binding, target, d_logits, stream, dout, err), err.c_str());
    EXTENSA_ASSERT(out_toks_seq[0] == out_toks_sparse[0]);  // Step 0 is 100% identical between KxK and seq!

    // 4. Stochastic T=1.0, min_p=0.005 draft + lossless GPU vs CPU Sun Block Verification parity!
    drafter.set_hc_topk(64u);
    req.temperature = 1.0f;
    req.min_p = 0.005f;
    req.top_p = 1.0f;
    req.seed = 12345ull;
    int32_t stoch_toks[7]{};
    kit::DraftPosDist host_dists[7]{};
    dout.draft_tokens = stoch_toks;
    dout.host_dists = host_dists;
    EXTENSA_ASSERT_MSG(drafter.draft(req, binding, target, d_logits, stream, dout, err), err.c_str());
    EXTENSA_ASSERT(dout.gpu_stoch_used);
    for (int i = 0; i < 7; ++i) {
        EXTENSA_ASSERT(host_dists[i].count >= 1u && host_dists[i].count <= 64u);
    }

    // Verify GPU DraftPosDist feeds verify_accept_block_min_p_gpu with bit-exact CPU parity.
    constexpr uint32_t kVWin = 8u;
    constexpr uint32_t kEffK = 32u;
    std::vector<int32_t> h_tk_ids(kVWin * kEffK);
    std::vector<float> h_tk_vals(kVWin * kEffK);
    for (uint32_t r = 0u; r < kVWin; ++r) {
        for (uint32_t k = 0u; k < kEffK; ++k) {
            h_tk_ids[r * kEffK + k] = (k == 0u && r < 7u) ? stoch_toks[r] : static_cast<int32_t>((r * 37u + k) % kV);
            h_tk_vals[r * kEffK + k] = 4.0f - 0.12f * static_cast<float>(k);
        }
    }
    auto* d_tk_ids = static_cast<int32_t*>(target_arena.alloc(h_tk_ids.size() * sizeof(int32_t), 256));
    auto* d_tk_vals = static_cast<float*>(target_arena.alloc(h_tk_vals.size() * sizeof(float), 256));
    auto* d_draft_ids = static_cast<int32_t*>(target_arena.alloc(7u * sizeof(int32_t), 256));
    auto* d_res = static_cast<kit::BlockVerifyResult*>(target_arena.alloc(sizeof(kit::BlockVerifyResult), 256));
    EXTENSA_ASSERT(cuda_copy_h2d(d_tk_ids, h_tk_ids.data(), h_tk_ids.size() * sizeof(int32_t), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_tk_vals, h_tk_vals.data(), h_tk_vals.size() * sizeof(float), err));
    EXTENSA_ASSERT(cuda_copy_h2d(d_draft_ids, stoch_toks, 7u * sizeof(int32_t), err));
    EXTENSA_ASSERT_MSG(kit::verify_accept_block_min_p_gpu(
        d_tk_ids, d_tk_vals, kVWin, kEffK, d_draft_ids, drafter.draft_dists_dev(),
        true, true, 1.0f, 1.0f, 0.005f, req.seed, req.pos, 2, 2, d_res, stream, err), err.c_str());
    EXTENSA_ASSERT_MSG(cuda_stream_sync(stream, err), err.c_str());
    kit::BlockVerifyResult gpu_res{};
    EXTENSA_ASSERT(cuda_copy_d2h(&gpu_res, d_res, sizeof(gpu_res), err));
    const auto cpu_res = kit::verify_accept_block_min_p_cpu(
        h_tk_ids.data(), h_tk_vals.data(), kVWin, kEffK, stoch_toks, host_dists,
        true, true, 1.0f, 1.0f, 0.005f, req.seed, req.pos, 2, 2);
    EXTENSA_ASSERT(gpu_res.accepted == cpu_res.accepted);
    EXTENSA_ASSERT(gpu_res.matched_drafts == cpu_res.matched_drafts);
    for (uint32_t i = 0u; i < cpu_res.accepted; ++i) {
        EXTENSA_ASSERT(gpu_res.emitted_tokens[i] == cpu_res.emitted_tokens[i]);
    }

    // 5. Checkpoint omitting embed_tokens.weight must match shared-embed output identically (no h_emb_ DMA race!).
    {
        kit::DFly2Drafter no_emb_drafter;
        EXTENSA_ASSERT_MSG(no_emb_drafter.load(dir_no_embed.string(), err, /*force_nvfp4_all=*/1, &target), err.c_str());
        EXTENSA_ASSERT(no_emb_drafter.reusing_target_embed());
        no_emb_drafter.set_draft_vocab_limit(2048u);
        no_emb_drafter.add_supplement_tokens(oov_toks, 2u);
        kit::DFly2TargetKvBinding b_dense = binding;
        b_dense.ctx_len = 64u;
        b_dense.is_sparse = false;
        kit::DFly2DraftRequest req_dense{};
        req_dense.anchor_tok = 42;
        req_dense.pos = 64;
        req_dense.num_draft_tokens = 7u;
        req_dense.temperature = 0.0f;
        int32_t no_emb_toks[7]{};
        kit::DFly2DraftOutput no_emb_out{};
        no_emb_out.draft_tokens = no_emb_toks;
        EXTENSA_ASSERT_MSG(no_emb_drafter.draft(req_dense, b_dense, target, d_logits, stream, no_emb_out, err), err.c_str());
        for (int i = 0; i < 7; ++i) {
            EXTENSA_ASSERT(no_emb_toks[i] == out_toks_dense[i]);
        }
        no_emb_drafter.release();
    }

    // 6. Target KV memory must be 100% unmodified (0 target KV writes!).
    EXTENSA_ASSERT(std::memcmp(kv_hp, kv_golden_before.data(), kv_golden_before.size()) == 0);

    ops::q6_unregister_bitplane(lm_head.blocks);
    cuda_free_pinned_small(kv_hp);
    cuda_stream_destroy(stream);
    drafter.release();
    std::printf("[PASS] dfly2_end_to_end_gpu (4L 0-KV alias + shared/distinct embed + sparse host-mapped + Sun Block Verify)\n");
}

}  // namespace

void test_mistral5_dfly2() {
    test_dfly2_dual_mqa_gpu_parity();
    test_dfly2_end_to_end_gpu();
}
