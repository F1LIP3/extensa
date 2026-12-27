#include "extensa/core/assert.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/models/mistral5/engine.hpp"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>

namespace {
using namespace extensa;
using namespace extensa::models::mistral5;
namespace fs = std::filesystem;
constexpr char params[] = R"({
"dim":256,"hidden_dim":512,"vocab_size":256,"max_position_embeddings":2048,
"norm_eps":0.00001,"nope":"nope","unemb_logits_in_fp32":true,"tied_embeddings":false,
"n_layers":5,"hybrid_layer_pattern":"M-M*E","layer_naming_convention":"megatron",
"ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16,
"gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":128,"v_head_dim":64,"num_householder":3,
"conv_kernel_size":4,"output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
"n_heads":4,"n_kv_heads":1,"head_dim":256,
"dsa":{"topk":8,"n_heads":4,"head_dim":128,"norm_eps":0.000001,"fp8_indexer":true,"fp8_kv_cache":true,
"sharing":["off","off","off","full","off"]},
"moe":{"num_experts":16,"num_experts_per_tok":4,"expert_latent_dim":64,"expert_hidden_dim":128,
"num_shared_experts":1,"routed_scale":3.16,"shortcut_moe_pos1":true,"renorm_strategy":"NORMALIZED_SIGMOID",
"experts_fake_quant":"mxfp4","router_bias_space":"score","use_load_balancing_bias":true,"expert_latent_rms_norm":true},
"residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":1,
"retention":{"init":0.999,"max_forget":0.1}}},
"quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BLOCK","block_size_in":32,"block_size_out":1,
"use_ue8m0_for_qscales":true,"quantize_attn_projections":true,"quantize_indexer_q_projection":true}
})";

void checkpoint(const fs::path& dir, bool q6 = false) {
    std::string json = params;
    if (q6)
        json.replace(json.find("256"), 3, "1024");
    std::ofstream(dir / "params.json") << json;
    Mistral5Config cfg;
    std::string err;
    EXTENSA_ASSERT_MSG(load_config(dir.string(), cfg, err), err.c_str());
    CheckpointKeyMap keys(cfg);
    std::map<std::string, CheckpointKeyMap::Entry> sorted(keys.entries().begin(), keys.entries().end());
    std::mt19937 rng(438);
    std::string header = "{";
    std::vector<uint8_t> data;
    for (auto& [name, t] : sorted) {
        auto start = data.size();
        bool bytes = t.dtype == DType::U8, f32 = t.dtype == DType::F32;
        for (uint32_t j = 0; j < t.rows * std::max(1u, t.cols); j++) {
            if (bytes) {
                data.push_back(name.ends_with("scale") ? 121 : rng() & 255);
                continue;
            }
            float r = (int(rng() % 2001) - 1000) * 0.001f;
            float v = r * 0.016f;
            if (name == "tok_embeddings.weight")
                v = r;
            if (name.ends_with("qscale_weight"))
                v = 1.f / 16384;
            if (name.find("norm") != std::string::npos && name.ends_with("weight"))
                v = 1 + r * 0.05f;
            if (name.find("conv1d") != std::string::npos)
                v = 0.5f * r;
            if (name.ends_with("router_biases"))
                v = j == 0 || j == 9 ? 1.f : 0.f;
            uint32_t bits = std::bit_cast<uint32_t>(v);
            for (int byte = f32 ? 0 : 2; byte < 4; byte++)
                data.push_back(bits >> (8 * byte));
        }
        if (start)
            header += ",";
        header += "\"" + name + "\":{\"dtype\":\"" +
                  (bytes ? "U8"
                   : f32 ? "F32"
                         : "BF16") +
                  "\",\"shape\":[" + std::to_string(t.rows);
        if (t.cols)
            header += "," + std::to_string(t.cols);
        header += "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size()) + "]}";
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    uint64_t len = header.size();
    std::ofstream f(dir / "consolidated-00001-of-00001.safetensors", std::ios::binary);
    f.write(reinterpret_cast<char*>(&len), 8);
    f << header;
    f.write(reinterpret_cast<char*>(data.data()), data.size());
    f.close();
    EXTENSA_ASSERT(f);
    SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(dir.string(), err), err.c_str());
    auto inv = validate_checkpoint_tensors(ar, cfg);
    EXTENSA_ASSERT(inv.ok() && inv.mapped_text() == keys.size());
    std::printf("M5 miniature mapped=%zu missing=0 unmapped=0\n", keys.size());
}

struct Env {
    const char* key;
    std::optional<std::string> saved;
    explicit Env(const char* k) : key(k) {
        if (auto v = std::getenv(k))
            saved = v;
    }
    ~Env() {
        if (saved)
            compat::set_env(key, saved->c_str());
        else
            compat::unset_env(key);
    }
};
using Rows = std::vector<std::vector<float>>;
Rows exercise(const fs::path& dir, EngineOptions opt, bool serial) {
    compat::set_env("EXTENSA_M5_SERIAL_MOE", serial ? "1" : "0");
    Mistral5Engine engine;
    std::string err;
    EXTENSA_ASSERT_MSG(engine.init(dir.string(), opt, err), err.c_str());
    auto se = server::bind_serve_engine(&engine);
    EXTENSA_ASSERT(se.valid() && se.max_ctx() == opt.ctx_tokens && !se.has_drafter());
    Rows rows;
    for (uint32_t n : {4, 7, 8, 9, 12}) {
        std::vector<int32_t> ids;
        for (uint32_t j = 0; j < n; j++)
            ids.push_back(13 * j + 7);
        std::vector<float> batched, decoded;
        EXTENSA_ASSERT_MSG(engine.prefill(ids, err) && engine.copy_logits_to_host(batched, err), err.c_str());
        EXTENSA_ASSERT_MSG(engine.prefill({ids.data(), 1}, err), err.c_str());
        for (uint32_t j = 1; j < n; j++)
            EXTENSA_ASSERT_MSG(se.forward_token(ids[j], j + 1 == n, err), err.c_str());
        EXTENSA_ASSERT_MSG(engine.copy_logits_to_host(decoded, err), err.c_str());
        double xx = 0, yy = 0, xy = 0;
        float diff = 0;
        for (size_t j = 0; j < decoded.size(); j++) {
            float x = batched[j], y = decoded[j];
            xx += x * x;
            yy += y * y;
            xy += x * y;
            diff = std::max(diff, std::abs(x - y));
        }
        auto top = [](auto& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
        double cos = xy / std::sqrt(xx * yy);
        std::printf("M5 slots=%u serial=%d L=%u cos=%.9f max_abs=%.9g top=%td/%td\n", se.active_expert_slots(), serial,
                    n, cos, diff, top(batched), top(decoded));
        EXTENSA_ASSERT(cos > 0.9999 && diff < 0.002f && top(batched) == top(decoded));
        rows.push_back(decoded);
        uint32_t cached = 0;
        int32_t token = -1;
        EXTENSA_ASSERT(se.current_pos() == int32_t(n) && se.prefill_cached(ids, cached, err) && cached == n &&
                       se.sample_next({}, ids, token, err) && token == top(decoded));
    }
    auto stats = se.stats();
    EXTENSA_ASSERT(stats.decode_expert_hits > 0 && ((stats.decode_expert_misses > 0) == (opt.cache_slots < 16)));
    EXTENSA_ASSERT(se.reset(err) && se.current_pos() == 0);
    return rows;
}
} // namespace

void test_mistral5_engine() {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK");
    compat::set_env(dma.key, "0");
    auto dir = fs::temp_directory_path() /
               ("extensa-m5-engine-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    EXTENSA_ASSERT(fs::create_directory(dir));
    checkpoint(dir);
    EngineOptions opt;
    opt.ctx_tokens = 64;
    for (uint32_t slots : {16, 8}) {
        opt.cache_slots = slots;
        auto a = exercise(dir, opt, false), b = exercise(dir, opt, true);
        float diff = 0;
        for (size_t j = 0; j < a.size(); j++)
            for (size_t k = 0; k < a[j].size(); k++)
                diff = std::max(diff, std::abs(a[j][k] - b[j][k]));
        std::printf("M5 slots=%u overlap vs serial max_abs=%.9g\n", slots, diff);
        EXTENSA_ASSERT(diff < 1e-5f);
    }
    opt.bf16_kv = true;
    opt.chunk_tokens = 5;
    opt.dense_mode = DenseQuantMode::CheckpointNative;
#ifndef _WIN32
    opt.expert_store = {ExpertStoreMode::Mmap, (dir / "experts.bin").string()};
#endif
    compat::set_env(dma.key, "1");
    exercise(dir, opt, false);
    // Also cover the 1024-column Q6 path, including the screened greedy head.
    auto wide = dir / "wide";
    EXTENSA_ASSERT(fs::create_directory(wide));
    checkpoint(wide, true);
    {
        Mistral5Engine engine;
        std::string err;
        EngineOptions hybrid;
        hybrid.ctx_tokens = 64;
        hybrid.dense_mode = DenseQuantMode::HybridQ6MxFp8;
        EXTENSA_ASSERT_MSG(engine.init(wide.string(), hybrid, err), err.c_str());
        std::vector<int32_t> ids{7, 20, 33};
        int32_t screened = -1, full = -1;
        EXTENSA_ASSERT_MSG(engine.prefill(ids, err) && engine.forward_token_and_sample(46, {}, ids, screened, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(engine.prefill(ids, err) && engine.forward_token(46, true, err) &&
                               engine.sample_next({}, ids, full, err),
                           err.c_str());
        EXTENSA_ASSERT(screened == full);
        std::printf("M5 Q6 screened/full top=%d/%d\n", screened, full);
    }
    fs::remove_all(dir);
}
