#include "extensa/core/assert.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/models/mistral5/vision.hpp"
#include "extensa/ops/gemm.hpp"

#include "../support/temp_dir.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using extensa::tests::TempDir;

uint16_t f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

float bf16_bits_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void write_synthetic_pixtral_gpu_ckpt(const std::filesystem::path& dir,
                                      uint32_t hidden_size,
                                      uint32_t inter_size,
                                      uint32_t num_layers,
                                      uint32_t num_heads,
                                      uint32_t patch_size,
                                      uint32_t merge_size,
                                      uint32_t text_dim) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream pf(dir / "params.json");
        pf << "{\n"
           << "  \"dim\": " << text_dim << ",\n"
           << "  \"norm_eps\": 1e-5,\n"
           << "  \"vision_encoder\": {\n"
           << "    \"hidden_size\": " << hidden_size << ",\n"
           << "    \"intermediate_size\": " << inter_size << ",\n"
           << "    \"num_hidden_layers\": " << num_layers << ",\n"
           << "    \"num_attention_heads\": " << num_heads << ",\n"
           << "    \"num_channels\": 3,\n"
           << "    \"patch_size\": " << patch_size << ",\n"
           << "    \"spatial_merge_size\": " << merge_size << ",\n"
           << "    \"max_image_size\": 64,\n"
           << "    \"rope_theta\": 10000.0,\n"
           << "    \"add_pre_mm_projector_layer_norm\": true,\n"
           << "    \"projector_gelu_tanh_approximate\": true,\n"
           << "    \"image_token_id\": 10,\n"
           << "    \"image_break_token_id\": 12,\n"
           << "    \"image_end_token_id\": 13\n"
           << "  }\n"
           << "}\n";
    }

    struct TensorSpec {
        std::string name;
        std::vector<int64_t> shape;
        std::vector<uint16_t> data;
    };
    std::vector<TensorSpec> specs;
    auto add_tensor = [&](const std::string& name, std::vector<int64_t> shape, float scale, uint32_t seed) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        std::vector<uint16_t> vals(static_cast<size_t>(n));
        uint64_t st = 0x9E3779B97F4A7C15ull ^ seed;
        for (int64_t i = 0; i < n; ++i) {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            const float u = static_cast<float>((st * 0x2545F4914F6CDD1Dull) >> 40) / 16777216.0f;
            const float v = (2.0f * u - 1.0f) * scale;
            vals[static_cast<size_t>(i)] = f32_to_bf16_bits(v);
        }
        specs.push_back({name, std::move(shape), std::move(vals)});
    };

    const int64_t D = hidden_size;
    const int64_t F = inter_size;
    const int64_t P = patch_size;
    const int64_t M = merge_size;
    const int64_t TD = text_dim;

    add_tensor("vision_encoder.patch_conv.weight", {D, 3, P, P}, 0.08f, 1u);
    add_tensor("vision_encoder.ln_pre.weight", {D}, 0.2f, 2u);
    for (uint32_t l = 0; l < num_layers; ++l) {
        const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        add_tensor(pfx + "attention_norm.weight", {D}, 0.2f, 10u + l * 20u);
        add_tensor(pfx + "attention.wq.weight", {D, D}, 0.06f, 11u + l * 20u);
        add_tensor(pfx + "attention.wk.weight", {D, D}, 0.06f, 12u + l * 20u);
        add_tensor(pfx + "attention.wv.weight", {D, D}, 0.06f, 13u + l * 20u);
        add_tensor(pfx + "attention.wo.weight", {D, D}, 0.06f, 14u + l * 20u);
        add_tensor(pfx + "ffn_norm.weight", {D}, 0.2f, 15u + l * 20u);
        add_tensor(pfx + "feed_forward.w1.weight", {F, D}, 0.05f, 16u + l * 20u);
        add_tensor(pfx + "feed_forward.w2.weight", {D, F}, 0.05f, 17u + l * 20u);
        add_tensor(pfx + "feed_forward.w3.weight", {F, D}, 0.05f, 18u + l * 20u);
    }
    add_tensor("pre_mm_projector_norm.weight", {D}, 0.2f, 90u);
    add_tensor("patch_merger.merging_layer.weight", {D, D * M * M}, 0.04f, 91u);
    add_tensor("vision_language_adapter.w_in.weight", {TD, D}, 0.05f, 92u);
    add_tensor("vision_language_adapter.w_out.weight", {TD, TD}, 0.05f, 93u);

    std::string header = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (i) header += ",";
        const uint64_t nbytes = specs[i].data.size() * sizeof(uint16_t);
        header += "\"" + specs[i].name + "\":{\"dtype\":\"BF16\",\"shape\":[";
        for (size_t j = 0; j < specs[i].shape.size(); ++j) {
            if (j) header += ",";
            header += std::to_string(specs[i].shape[j]);
        }
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + nbytes) + "]}";
        off += nbytes;
    }
    header += "}";

    std::ofstream sf(dir / "model.safetensors", std::ios::binary);
    const uint64_t hlen = header.size();
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& sp : specs) {
        sf.write(reinterpret_cast<const char*>(sp.data.data()),
                 static_cast<std::streamsize>(sp.data.size() * sizeof(uint16_t)));
    }
}

}  // namespace

void test_mistral5_vision_gpu_parity() {
    using namespace extensa;
    using namespace extensa::models::mistral5;

    TempDir tmp("pixtral_gpu_parity");
    write_synthetic_pixtral_gpu_ckpt(tmp.path(), 128u, 256u, 2u, 2u, 4u, 2u, 128u);

    std::string err;
    PixtralVisionEncoder encoder;
    EXTENSA_ASSERT(encoder.init(tmp.path().string(), 128u, err));
    EXTENSA_ASSERT(encoder.is_available());

    RgbImage img;
    img.width = 24u;
    img.height = 16u;
    img.pixels.resize(24u * 16u * 3u);
    for (size_t i = 0; i < img.pixels.size(); ++i) {
        img.pixels[i] = static_cast<uint8_t>((i * 53u + 17u) & 0xFFu);
    }

    PixtralPreprocessedImage prep;
    EXTENSA_ASSERT(preprocess_pixtral_image(img, encoder.config(), prep, err));

    PixtralEncodedImage cpu_out;
    EXTENSA_ASSERT(encoder.encode_image_cpu(prep, cpu_out, 2u, err));

    // Allocate transient borrowed VRAM arena (0 permanent VRAM after test returns).
    const uint64_t need_bytes = encoder.estimate_gpu_workspace_bytes(prep.grid.num_patches());
    VramArena borrowed;
    EXTENSA_ASSERT(borrowed.init(need_bytes, err));

    ops::BlasContext blas;
    EXTENSA_ASSERT(blas.init(nullptr, err));

    PixtralEncodedImage gpu_out;
    EXTENSA_ASSERT(encoder.encode_image_gpu(prep, gpu_out, &blas, nullptr, nullptr,
                                            borrowed.base(), need_bytes, err));
    EXTENSA_ASSERT(gpu_out.embeddings_bf16.size() == cpu_out.embeddings_bf16.size());

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < cpu_out.embeddings_bf16.size(); ++i) {
        const double a = static_cast<double>(bf16_bits_to_f32(cpu_out.embeddings_bf16[i]));
        const double b = static_cast<double>(bf16_bits_to_f32(gpu_out.embeddings_bf16[i]));
        EXTENSA_ASSERT(std::isfinite(a) && std::isfinite(b));
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    std::printf("[PASS] test_mistral5_vision_gpu_parity (CPU vs Borrowed-VRAM GPU cos_sim=%.6f, elems=%zu)\n",
                cos_sim, cpu_out.embeddings_bf16.size());
    EXTENSA_ASSERT(cos_sim >= 0.9999);
}
