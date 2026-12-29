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

namespace extensa::models::mistral5 {
struct MtpEngineTest {
    static bool force(Mistral5Engine& e, std::span<const int32_t> window, std::vector<int32_t>& out, std::string& err) {
        return e.verify(window, {}, {}, out, err);
    }
    static std::vector<uint8_t> cache(Mistral5Engine& e, uint32_t rows) {
        std::string err;
        std::vector<uint8_t> bytes(rows * sizeof(MtpKvRow));
        EXTENSA_ASSERT_MSG(cuda_stream_sync(e.stream_, err) &&
                               cuda_copy_d2h(bytes.data(), e.mtp_.kv.contiguous, rows * 1024, err) &&
                               cuda_copy_d2h(bytes.data() + rows * 1024, e.mtp_.index.contiguous, rows * 132, err),
                           err.c_str());
        return bytes;
    }
    static void keys(Mistral5Engine& e, int32_t token) {
        std::string err;
        auto pos = e.current_pos() - 1;
        EXTENSA_ASSERT_MSG(e.mtp_step(token, pos, e.last_hidden_, MtpStepMode::FullDraft, err), err.c_str());
        auto full = cache(e, pos + 1);
        EXTENSA_ASSERT_MSG(cuda_memset_zero_async(e.mtp_.kv.contiguous + pos * 1024, 1024, e.stream_, err) &&
                               cuda_memset_zero_async(e.mtp_.index.contiguous + pos * 132, 132, e.stream_, err) &&
                               e.mtp_step(token, pos, e.last_hidden_, MtpStepMode::KeysOnly, err),
                           err.c_str());
        EXTENSA_ASSERT(full == cache(e, pos + 1));
    }
};
} // namespace extensa::models::mistral5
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
"mtp":{"n_layers":1,"depth":3,"is_moe":true,"shortcut_moe":true,
"dsa":{"topk":8,"n_heads":4,"head_dim":128,"fp8_indexer":true,"fp8_kv_cache":false}},
"quantization":{"qformat_weight":"fp8_e4m3","qscheme_weight":"BLOCK","block_size_in":32,"block_size_out":1,
"use_ue8m0_for_qscales":true,"quantize_attn_projections":true,"quantize_indexer_q_projection":true}
})";

const std::map<std::string, std::pair<int, int>> targets{
    {"layers.3.attention.wq", {1024, 256}},          {"layers.3.attention.wo", {256, 1024}},
    {"layers.3.routed_expert_down_proj", {64, 256}}, {"layers.3.routed_expert_up_proj", {256, 64}},
    {"layers.3.shared_experts.w1", {128, 256}},      {"layers.0.attention.wk", {768, 256}}};
// Offsets in the second GDP block's six-way, head-major in_proj B.
const std::map<std::string, uint32_t> fused_offsets{
    {"layers.2.attention.wq", 0},         {"layers.2.attention.wk", 256},       {"layers.2.attention.wv", 1024},
    {"layers.2.attention.wo_gate", 1408}, {"layers.2.attention.w_decay", 1536}, {"layers.2.attention.w_beta", 1538}};
float sign(uint32_t j) { return ((j * 2654435761u) >> 31) ? 1.f : -1.f; }
void checkpoint(const fs::path& dir, bool q6 = false, bool merged = false) {
    std::string json = params;
    if (q6) {
        json.replace(json.find("256"), 3, "1024");
        json.replace(json.find("true", json.find("\"shortcut_moe\"")), 4, "false");
    }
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
        auto module = name.substr(0, name.rfind('.'));
        bool target = !q6 && (targets.contains(module) || fused_offsets.contains(module));
        uint32_t offset = fused_offsets.contains(module) ? fused_offsets.at(module) : 0;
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
            if (target && name.ends_with(".weight")) {
                v = std::round(v * 1024) / 1024;
                if (merged)
                    v += sign(j / t.cols + offset) * sign(j % t.cols) / 16;
            }
            if (target && merged && name.ends_with(".qscale_weight"))
                v = 1.f / 4096;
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
void spec_test(const fs::path& dir) {
    EngineOptions opt;
    opt.ctx_tokens = 64;
    opt.draft_k = 3;
    opt.min_draft_prob = 0;
    Mistral5Engine spec, plain, mirror;
    std::string err;
    EXTENSA_ASSERT_MSG(spec.init(dir.string(), opt, err), err.c_str());
    EXTENSA_ASSERT_MSG(mirror.init(dir.string(), opt, err), err.c_str());
    opt.draft_k = 0;
    EXTENSA_ASSERT_MSG(plain.init(dir.string(), opt, err), err.c_str());
    auto se = server::bind_serve_engine(&spec);
    EXTENSA_ASSERT(se.has_drafter() && spec.active_expert_slots() == 32 && !plain.has_drafter());
    std::vector<int32_t> prompt{7, 20, 33, 46};
    EXTENSA_ASSERT_MSG(spec.prefill(prompt, err) && plain.prefill(prompt, err) && mirror.prefill(prompt, err),
                       err.c_str());
    int32_t anchor = 12;
    std::vector<int32_t> out;
    auto compare = [&] {
        std::vector<float> x, y;
        EXTENSA_ASSERT(spec.current_pos() == plain.current_pos());
        auto rows = spec.current_pos() - 1;
        EXTENSA_ASSERT(MtpEngineTest::cache(spec, rows) == MtpEngineTest::cache(mirror, rows));
        EXTENSA_ASSERT_MSG(spec.copy_logits_to_host(x, err) && plain.copy_logits_to_host(y, err), err.c_str());
        double xx = 0, yy = 0, xy = 0;
        float diff = 0;
        for (size_t j = 0; j < x.size(); ++j) {
            xx += x[j] * x[j];
            yy += y[j] * y[j];
            xy += x[j] * y[j];
            diff = std::max(diff, std::abs(x[j] - y[j]));
        }
        double cos = xy / std::sqrt(xx * yy);
        std::printf("M5 MTP pos=%d emitted=%zu max_abs=%.9g cos=%.10f\n", spec.current_pos(), out.size(), diff, cos);
        EXTENSA_ASSERT(diff < 1e-4 && cos > 0.99999);
        anchor = out.back();
    };
    for (unsigned accept : {0, 1, 2, 3, 0, 1, 2, 3}) {
        MtpEngineTest::keys(spec, anchor);
        std::array<int32_t, 4> window{anchor};
        std::vector<int32_t> expected;
        for (unsigned j = 0; j <= accept; ++j) {
            int32_t next;
            EXTENSA_ASSERT_MSG(mirror.forward_token(window[j], false, err) &&
                                   plain.forward_token(window[j], true, err) && plain.sample_next({}, {}, next, err),
                               err.c_str());
            expected.push_back(next);
            if (j < 3)
                window[j + 1] = (next + (j == accept)) % 256;
        }
        EXTENSA_ASSERT_MSG(MtpEngineTest::force(spec, window, out, err), err.c_str());
        EXTENSA_ASSERT(expected == out);
        compare();
    }
    EXTENSA_ASSERT(se.stats().spec_rounds == 8 && se.stats().spec_drafted == 24 && se.stats().spec_accepted == 12);
    std::vector<int32_t> recent{anchor};
    SamplingParams p;
    for (int round = 0; round < 6; ++round) {
        if (round == 2) {
            p.temperature = 0.8f;
            p.repetition_penalty = 1.1f;
        }
        EXTENSA_ASSERT_MSG(se.speculative_step(anchor, 4, p, recent, out, err), err.c_str());
        for (auto t : out) {
            int32_t next;
            EXTENSA_ASSERT_MSG(mirror.forward_token(anchor, false, err) && plain.forward_token(anchor, true, err) &&
                                   plain.sample_next(p, recent, next, err),
                               err.c_str());
            EXTENSA_ASSERT(t == next);
            recent.push_back(t);
            anchor = t;
        }
        compare();
    }
    EXTENSA_ASSERT(se.stats().spec_drafted == 42);
    std::printf("M5 MTP keys_only and committed KV/indexer rows bit-exact through %d tokens\n", spec.current_pos());
    EXTENSA_ASSERT_MSG(se.speculative_step(anchor, 1, p, recent, out, err) && out.size() == 1, err.c_str());
}

void lora_test(const fs::path& dir) {
    auto adapter = dir / "adapter", merged = dir / "merged";
    EXTENSA_ASSERT(fs::create_directory(adapter) && fs::create_directory(merged));
    checkpoint(merged, false, true);
    std::ofstream(adapter / "adapter_config.json")
        << R"({"peft_type":"LORA","r":1,"lora_alpha":2,"target_modules":["wq","wo","wk","w1","routed_expert_down_proj","routed_expert_up_proj"]})";
    auto modules = targets;
    modules["layers.2.attention.in_proj"] = {1544, 256};
    modules["layers.3.experts.0.w1"] = {128, 64};
    std::vector<float> data;
    std::string header = "{";
    for (auto& [name, shape] : modules) {
        for (bool a : {true, false}) {
            if (data.size())
                header += ",";
            auto start = data.size() * 4;
            int rows = a ? 1 : shape.first, cols = a ? shape.second : 1;
            for (int j = 0; j < rows * cols; ++j)
                data.push_back(sign(j) * 0.25f);
            header += "\"base_model.model." + name + (a ? ".lora_A" : ".lora_B") +
                      ".weight\":{\"dtype\":\"F32\",\"shape\":[" + std::to_string(rows) + "," + std::to_string(cols) +
                      "],\"data_offsets\":[" + std::to_string(start) + "," + std::to_string(data.size() * 4) + "]}";
        }
    }
    header += "}";
    while (header.size() % 8)
        header += " ";
    uint64_t len = header.size();
    std::ofstream f(adapter / "adapter_model.safetensors", std::ios::binary);
    f.write(reinterpret_cast<char*>(&len), 8);
    f << header;
    f.write(reinterpret_cast<char*>(data.data()), 4 * data.size());
    f.close();
    EngineOptions opt;
    opt.ctx_tokens = 64;
    opt.draft_k = 0;
    opt.dense_mode = DenseQuantMode::AllMxFp8;
    opt.lora_dir = adapter.string();
    opt.lora_scale = 0.5f;
    std::string err;
    Mistral5Engine strict;
    EXTENSA_ASSERT(!strict.init(dir.string(), opt, err) && err.find("routed-expert") != std::string::npos);
    auto eval = [&](auto path) {
        Mistral5Engine engine;
        std::vector<float> row;
        std::vector<int32_t> ids{7, 20, 33, 46, 59, 72, 85, 98, 111};
        std::string error;
        EXTENSA_ASSERT_MSG(engine.init(path.string(), opt, error) && engine.prefill(ids, error) &&
                               engine.copy_logits_to_host(row, error),
                           error.c_str());
        return row;
    };
    opt.lora_partial = true;
    auto actual = eval(dir);
    opt.lora_dir.clear();
    auto gold = eval(merged), base = eval(dir);
    double xx = 0, yy = 0, xy = 0;
    float diff = 0, change = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        xx += actual[i] * actual[i];
        yy += gold[i] * gold[i];
        xy += actual[i] * gold[i];
        diff = std::max(diff, std::abs(actual[i] - gold[i]));
        change = std::max(change, std::abs(actual[i] - base[i]));
    }
    auto top = [](auto& v) { return std::max_element(v.begin(), v.end()) - v.begin(); };
    double cos = xy / std::sqrt(xx * yy);
    std::printf("M5 LoRA cos=%.10f max_abs=%.9g top=%td/%td change=%.9g\n", cos, diff, top(actual), top(gold), change);
    EXTENSA_ASSERT(cos > 0.9999 && top(actual) == top(gold) && change > 0.001f);
    // Compare the FP32 host packer with the existing GPU packer on arbitrary non-dyadic BF16 inputs
    // (catches --use_fast_math div.approx drift vs CPU IEEE division in pack_merged_q6_host).
    std::vector<float> fp(4096);
    std::vector<uint16_t> bf(fp.size());
    for (size_t j = 0; j < fp.size(); ++j) {
        const float raw = (j < 2048)
                              ? float(int((j * 97) % 63) - 31) * std::ldexp(1.f, -int(j / 32 % 5))
                              : std::sin(float(j) * 0.137f) * (0.07f + 0.003f * float((j * 53) % 97));
        bf[j] = static_cast<uint16_t>((std::bit_cast<uint32_t>(raw) + 0x7FFFu +
                                       ((std::bit_cast<uint32_t>(raw) >> 16) & 1u)) >>
                                      16);
        fp[j] = std::bit_cast<float>(static_cast<uint32_t>(bf[j]) << 16);
    }
    VramArena arena;
    EXTENSA_ASSERT(arena.init(16384, err));
    auto src = arena.alloc(8192);
    auto packed = static_cast<uint8_t*>(arena.alloc(3200));
    auto scales = static_cast<float*>(arena.alloc(8));
    std::vector<uint8_t> qb, reference(3200);
    std::vector<float> qs, reference_scales(2);
    Env ceil_env("EXTENSA_Q6_CEIL_SCALE");
    for (const char* mode : {"0", "1"}) {
        compat::set_env(ceil_env.key, mode);
        EXTENSA_ASSERT_MSG(pack_merged_q6(fp, 2, 2048, qb, qs, err) && cuda_copy_h2d(src, bf.data(), 8192, err) &&
                               extensa::ops::quantize_bf16_to_q6_32(src, packed, scales, 2, 2048, err) &&
                               cuda_copy_d2h(reference.data(), packed, 3200, err) &&
                               cuda_copy_d2h(reference_scales.data(), scales, 8, err),
                           err.c_str());
        EXTENSA_ASSERT(qb == reference && qs == reference_scales);
    }
}
} // namespace

void test_mistral5_engine() {
    Env serial("EXTENSA_M5_SERIAL_MOE"), dma("EXTENSA_CPU_OFF_ON_FAST_LINK"), graph("EXTENSA_DECODE_GRAPH");
    compat::set_env(dma.key, "0");
    auto dir = fs::temp_directory_path() /
               ("extensa-m5-engine-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    EXTENSA_ASSERT(fs::create_directory(dir));
    checkpoint(dir);
    spec_test(dir);
    lora_test(dir);
    EngineOptions opt;
    opt.ctx_tokens = 64;
    opt.draft_k = 0;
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
    // Runtime LRU admission over DMA: the resident set changes, the decoded logits must not.
    compat::set_env(dma.key, "1");
    for (uint32_t slots : {8, 12}) {
        opt.cache_slots = slots;
        auto a = exercise(dir, opt, false), b = exercise(dir, opt, true);
        // Graph replay and eager launches of the same kernels must agree exactly, including on misses.
        compat::set_env(graph.key, "0");
        EXTENSA_ASSERT(exercise(dir, opt, false) == a);
        compat::set_env(graph.key, "1");
        EXTENSA_ASSERT(exercise(dir, opt, false) == a);
        opt.cache_slots = 16;
        auto full = exercise(dir, opt, true);
        float diff = 0;
        for (size_t j = 0; j < a.size(); j++)
            for (size_t k = 0; k < a[j].size(); k++)
                diff = std::max({diff, std::abs(a[j][k] - b[j][k]), std::abs(a[j][k] - full[j][k])});
        std::printf("M5 LRU slots=%u vs serial and fully resident max_abs=%.9g\n", slots, diff);
        EXTENSA_ASSERT(diff < 1e-5f);
    }
    // A saved profile restores the resident set; a damaged one is ignored. Neither changes logits.
    opt.cache_slots = 8;
    auto cold = exercise(dir, opt, false);
    auto profile = dir / "warm.bin";
    opt.warm_profile_in = opt.warm_profile_out = profile.string();
    EXTENSA_ASSERT(exercise(dir, opt, false) == cold && fs::file_size(profile) == 4 * (2 + 8));
    auto saved = [&] {
        std::vector<uint32_t> v(10);
        std::ifstream(profile, std::ios::binary).read(reinterpret_cast<char*>(v.data()), 40);
        return v;
    };
    auto ids = saved();
    {
        Mistral5Engine restored;
        std::string err;
        EXTENSA_ASSERT_MSG(restored.init(dir.string(), opt, err), err.c_str());
    }
    EXTENSA_ASSERT(saved() == ids && exercise(dir, opt, false) == cold);
    std::ofstream(profile, std::ios::binary) << "damaged";
    EXTENSA_ASSERT(exercise(dir, opt, false) == cold);
    opt.warm_profile_in.clear();
    opt.warm_profile_out.clear();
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
        std::vector<int32_t> wide_ids{7, 20, 33};
        int32_t screened = -1, full = -1;
        EXTENSA_ASSERT_MSG(engine.prefill(wide_ids, err) && engine.forward_token_and_sample(46, {}, wide_ids, screened, err),
                           err.c_str());
        EXTENSA_ASSERT_MSG(engine.prefill(wide_ids, err) && engine.forward_token(46, true, err) &&
                               engine.sample_next({}, wide_ids, full, err),
                           err.c_str());
        EXTENSA_ASSERT(screened == full);
        EXTENSA_ASSERT(engine.has_drafter());
        std::vector<int32_t> step;
        EXTENSA_ASSERT_MSG(engine.speculative_step(full, 3, {}, wide_ids, step, err) && !step.empty(), err.c_str());
        std::printf("M5 Q6 screened/full top=%d/%d\n", screened, full);
    }
    fs::remove_all(dir);
}
