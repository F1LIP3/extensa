#define EXTENSA_WIN_COMPAT_NET
#include "extensa/core/win_compat.hpp"
#include "extensa/cli_args.hpp"
#include "extensa/cli_top.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/guardrails.hpp"
#include "extensa/core/image_codec.hpp"
#include "extensa/core/json.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"
#ifdef EXTENSA_MODEL_MISTRAL5
#include "extensa/models/mistral5/vision.hpp"
#endif

#include "../support/http_test_client.hpp"
#include "../support/temp_dir.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using extensa::tests::http_body_of;
using extensa::tests::http_headers_of;
using extensa::tests::send_loopback_http;
using extensa::tests::TempDir;

#ifdef EXTENSA_MODEL_MISTRAL5
uint16_t f32_to_bf16_u16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

void write_tiny_pixtral_checkpoint(const std::filesystem::path& dir,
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
    auto add_tensor = [&](const std::string& name, std::vector<int64_t> shape, float base_val) {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        std::vector<uint16_t> vals(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            const float v = base_val + 0.01f * static_cast<float>((i % 13) - 6);
            vals[static_cast<size_t>(i)] = f32_to_bf16_u16(v);
        }
        specs.push_back({name, std::move(shape), std::move(vals)});
    };

    const int64_t D = hidden_size;
    const int64_t F = inter_size;
    const int64_t P = patch_size;
    const int64_t M = merge_size;
    const int64_t TD = text_dim;

    add_tensor("vision_encoder.patch_conv.weight", {D, 3, P, P}, 0.03f);
    add_tensor("vision_encoder.ln_pre.weight", {D}, 1.0f);
    for (uint32_t l = 0; l < num_layers; ++l) {
        const std::string pfx = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        add_tensor(pfx + "attention_norm.weight", {D}, 1.0f);
        add_tensor(pfx + "attention.wq.weight", {D, D}, 0.02f);
        add_tensor(pfx + "attention.wk.weight", {D, D}, -0.02f);
        add_tensor(pfx + "attention.wv.weight", {D, D}, 0.015f);
        add_tensor(pfx + "attention.wo.weight", {D, D}, 0.01f);
        add_tensor(pfx + "ffn_norm.weight", {D}, 1.0f);
        add_tensor(pfx + "feed_forward.w1.weight", {F, D}, 0.02f);
        add_tensor(pfx + "feed_forward.w2.weight", {D, F}, 0.015f);
        add_tensor(pfx + "feed_forward.w3.weight", {F, D}, -0.01f);
    }
    add_tensor("pre_mm_projector_norm.weight", {D}, 1.0f);
    add_tensor("patch_merger.merging_layer.weight", {D, D * M * M}, 0.02f);
    add_tensor("vision_language_adapter.w_in.weight", {TD, D}, 0.02f);
    add_tensor("vision_language_adapter.w_out.weight", {TD, TD}, 0.02f);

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
#endif

std::string b64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2u) / 3u) * 4u);
    for (size_t i = 0; i < len; i += 3u) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1u < len) ? data[i + 1u] : 0u;
        const uint32_t b2 = (i + 2u < len) ? data[i + 2u] : 0u;
        const uint32_t tri = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTab[(tri >> 18) & 63u]);
        out.push_back(kTab[(tri >> 12) & 63u]);
        out.push_back((i + 1u < len) ? kTab[(tri >> 6) & 63u] : '=');
        out.push_back((i + 2u < len) ? kTab[tri & 63u] : '=');
    }
    return out;
}

void write_minimal_tokenizer(const std::filesystem::path& dir) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream mf(dir / "tiktoken.model", std::ios::binary);
        for (int b = 0; b < 256; ++b) {
            const uint8_t ch = static_cast<uint8_t>(b);
            mf << b64_encode(&ch, 1u) << ' ' << b << '\n';
        }
    }
    {
        std::ofstream cf(dir / "tokenizer_config.json", std::ios::binary);
        cf << R"({
  "added_tokens_decoder": {
    "260": {"content": "<|im_start|>", "special": true},
    "261": {"content": "<|im_end|>", "special": true},
    "262": {"content": "<|endoftext|>", "special": true}
  }
})";
    }
}

void test_guardrails_synthetic_pressure() {
    using namespace extensa;
    GuardrailConfig cfg{};
    cfg.enabled = true;

    // 1. Healthy baseline (8 GiB GPU with 1 GiB free, 16 GiB RAM avail, 2.0 load on 8 cores).
    {
        GuardrailProbes p{};
        p.has_vram = true;
        p.vram_total_bytes = 8ull << 30;
        p.vram_free_bytes = 1024ull << 20;
        p.has_ram = true;
        p.ram_available_bytes = 16ull << 30;
        p.has_cpu = true;
        p.physical_cores = 8u;
        p.cpu_loadavg_1m = 2.0;

        const auto d = evaluate_guardrails(cfg, p, 7u);
        EXTENSA_ASSERT(d.vram_state == PressureLevel::Ok);
        EXTENSA_ASSERT(d.ram_state == PressureLevel::Ok);
        EXTENSA_ASSERT(d.cpu_state == PressureLevel::Ok);
        EXTENSA_ASSERT(d.allow_vram_kv_expand);
        EXTENSA_ASSERT(!d.shed_hot_kv_to_host);
        EXTENSA_ASSERT(d.allow_gpu_vision_borrow);
        EXTENSA_ASSERT(!d.flush_radix_to_disk);
        EXTENSA_ASSERT(!d.drop_non_root_radix);
        EXTENSA_ASSERT(!d.trim_vision_lru_to_one);
        EXTENSA_ASSERT(!d.cpu_throttled);
        EXTENSA_ASSERT(d.recommended_cpu_threads == 7u);
    }

    // 2. Soft VRAM floor differs between <=8 GiB (352 MiB) and 16 GiB (512 MiB).
    {
        GuardrailProbes p8{};
        p8.has_vram = true;
        p8.vram_total_bytes = 8ull << 30;
        p8.vram_free_bytes = 400ull << 20;  // > 352 MiB -> Ok on 8 GiB
        EXTENSA_ASSERT(evaluate_guardrails(cfg, p8, 6u).vram_state == PressureLevel::Ok);

        p8.vram_free_bytes = 320ull << 20;  // 300..352 MiB -> Soft on 8 GiB
        const auto d8s = evaluate_guardrails(cfg, p8, 6u);
        EXTENSA_ASSERT(d8s.vram_state == PressureLevel::Soft);
        EXTENSA_ASSERT(!d8s.allow_vram_kv_expand);
        EXTENSA_ASSERT(!d8s.shed_hot_kv_to_host);
        EXTENSA_ASSERT(d8s.allow_gpu_vision_borrow);

        GuardrailProbes p16{};
        p16.has_vram = true;
        p16.vram_total_bytes = 16ull << 30;
        p16.vram_free_bytes = 400ull << 20;  // < 512 MiB -> Soft on 16 GiB
        EXTENSA_ASSERT(evaluate_guardrails(cfg, p16, 6u).vram_state == PressureLevel::Soft);
    }

    // 3. Hard VRAM floor (< 300 MiB) sheds hot KV while STILL allowing 0-MiB borrowed-VRAM GPU vision
    //    down to the 24 MiB driver safety floor (fixing 8 GB RTX 5060 false-ban at ~96 MiB free).
    {
        GuardrailProbes p{};
        p.has_vram = true;
        p.vram_total_bytes = 8ull << 30;
        p.vram_free_bytes = 96ull << 20;
        const auto d = evaluate_guardrails(cfg, p, 6u);
        EXTENSA_ASSERT(d.vram_state == PressureLevel::Hard);
        EXTENSA_ASSERT(!d.allow_vram_kv_expand);
        EXTENSA_ASSERT(d.shed_hot_kv_to_host);
        EXTENSA_ASSERT(d.allow_gpu_vision_borrow);

        p.vram_free_bytes = 16ull << 20;  // < 24 MiB driver floor -> blocks GPU vision borrow
        const auto d_oom = evaluate_guardrails(cfg, p, 6u);
        EXTENSA_ASSERT(d_oom.vram_state == PressureLevel::Hard);
        EXTENSA_ASSERT(!d_oom.allow_gpu_vision_borrow);
    }

    // 4. RAM Soft (< 4.0 GiB) vs Hard (< 3.0 GiB).
    {
        GuardrailProbes ps{};
        ps.has_ram = true;
        ps.ram_available_bytes = 3584ull << 20;  // 3.5 GiB
        const auto ds = evaluate_guardrails(cfg, ps, 6u);
        EXTENSA_ASSERT(ds.ram_state == PressureLevel::Soft);
        EXTENSA_ASSERT(ds.flush_radix_to_disk);
        EXTENSA_ASSERT(!ds.drop_non_root_radix);
        EXTENSA_ASSERT(!ds.trim_vision_lru_to_one);

        GuardrailProbes ph{};
        ph.has_ram = true;
        ph.ram_available_bytes = 2560ull << 20;  // 2.5 GiB
        const auto dh = evaluate_guardrails(cfg, ph, 6u);
        EXTENSA_ASSERT(dh.ram_state == PressureLevel::Hard);
        EXTENSA_ASSERT(dh.flush_radix_to_disk);
        EXTENSA_ASSERT(dh.drop_non_root_radix);
        EXTENSA_ASSERT(dh.trim_vision_lru_to_one);
        EXTENSA_ASSERT(dh.reject_unbounded_scratch);
    }

    // 5. CPU Load Soft (80%) and Hard (90%) thread step-down.
    {
        GuardrailProbes p{};
        p.has_cpu = true;
        p.physical_cores = 12u;
        p.cpu_loadavg_1m = 10.0;  // 83.3% -> Soft (floor(0.75 * 12) = 9)
        const auto ds = evaluate_guardrails(cfg, p, 11u);
        EXTENSA_ASSERT(ds.cpu_state == PressureLevel::Soft);
        EXTENSA_ASSERT(ds.cpu_throttled);
        EXTENSA_ASSERT(ds.recommended_cpu_threads == 9u);

        p.cpu_loadavg_1m = 11.4;  // 95% -> Hard (floor(0.50 * 12) = 6)
        const auto dh = evaluate_guardrails(cfg, p, 11u);
        EXTENSA_ASSERT(dh.cpu_state == PressureLevel::Hard);
        EXTENSA_ASSERT(dh.cpu_throttled);
        EXTENSA_ASSERT(dh.recommended_cpu_threads == 6u);
    }

    // 6. Disabled guardrails stay passive under extreme pressure.
    {
        GuardrailConfig off = cfg;
        off.enabled = false;
        GuardrailProbes p{};
        p.has_vram = true;
        p.vram_total_bytes = 8ull << 30;
        p.vram_free_bytes = 64ull << 20;
        p.has_ram = true;
        p.ram_available_bytes = 512ull << 20;
        p.has_cpu = true;
        p.physical_cores = 8u;
        p.cpu_loadavg_1m = 16.0;
        const auto d = evaluate_guardrails(off, p, 7u);
        EXTENSA_ASSERT(d.vram_state == PressureLevel::Ok);
        EXTENSA_ASSERT(d.ram_state == PressureLevel::Ok);
        EXTENSA_ASSERT(d.cpu_state == PressureLevel::Ok);
        EXTENSA_ASSERT(d.allow_gpu_vision_borrow);
        EXTENSA_ASSERT(!d.cpu_throttled);
    }

    const auto isa_str = format_cpu_isa(detect_cpu_isa());
    EXTENSA_ASSERT(!isa_str.empty());
    const auto load = query_cpu_load_info();
    EXTENSA_ASSERT(load.physical_cores >= 1u && load.logical_cores >= 1u);
}

void test_exif_orientation_and_webp() {
    using namespace extensa;

    // 1. Parse little-endian ("II") and big-endian ("MM") EXIF APP1 headers with tag 0x0112.
    {
        const uint8_t le_app1[] = {
            'E', 'x', 'i', 'f', 0x00, 0x00,
            'I', 'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00,
            0x01, 0x00,
            0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00,
        };
        EXTENSA_ASSERT(parse_exif_orientation_app1(le_app1, sizeof(le_app1)) == 6u);

        const uint8_t be_app1[] = {
            'E', 'x', 'i', 'f', 0x00, 0x00,
            'M', 'M', 0x00, 0x2A, 0x00, 0x00, 0x00, 0x08,
            0x00, 0x01,
            0x01, 0x12, 0x00, 0x03, 0x00, 0x00, 0x00, 0x01, 0x00, 0x08, 0x00, 0x00,
        };
        EXTENSA_ASSERT(parse_exif_orientation_app1(be_app1, sizeof(be_app1)) == 8u);

        const uint8_t bad_app1[] = {'N', 'o', 'p', 'e', 0, 0, 0, 0};
        EXTENSA_ASSERT(parse_exif_orientation_app1(bad_app1, sizeof(bad_app1)) == 1u);
    }

    // 2. Verify all 8 EXIF transforms on a 3x2 image with unique RGB per pixel.
    auto make_img = []() {
        RgbImage img;
        img.width = 3u;
        img.height = 2u;
        img.pixels = {
            10, 0, 0,   20, 0, 0,   30, 0, 0,
            40, 0, 0,   50, 0, 0,   60, 0, 0,
        };
        return img;
    };
    auto px_r = [](const RgbImage& img, uint32_t x, uint32_t y) {
        return img.pixels[(static_cast<size_t>(y) * img.width + x) * 3u];
    };

    // Orientation 3 (180 deg): (0,0) gets old (2,1)=60
    {
        auto img = make_img();
        apply_exif_orientation(img, 3u);
        EXTENSA_ASSERT(img.width == 3u && img.height == 2u);
        EXTENSA_ASSERT(px_r(img, 0, 0) == 60u && px_r(img, 2, 1) == 10u);
    }
    // Orientation 6 (90 deg CW): dims 2x3; old (0,0)=10 -> (1,0), old (0,1)=40 -> (0,0)
    {
        auto img = make_img();
        apply_exif_orientation(img, 6u);
        EXTENSA_ASSERT(img.width == 2u && img.height == 3u);
        EXTENSA_ASSERT(px_r(img, 0, 0) == 40u && px_r(img, 1, 0) == 10u && px_r(img, 1, 2) == 30u);
    }
    // Orientation 8 (270 deg CW): dims 2x3; old (2,0)=30 -> (0,0), old (0,1)=40 -> (1,2)
    {
        auto img = make_img();
        apply_exif_orientation(img, 8u);
        EXTENSA_ASSERT(img.width == 2u && img.height == 3u);
        EXTENSA_ASSERT(px_r(img, 0, 0) == 30u && px_r(img, 1, 2) == 40u);
    }
    // Orientation 2 (flip H) and 4 (flip V)
    {
        auto img2 = make_img();
        apply_exif_orientation(img2, 2u);
        EXTENSA_ASSERT(px_r(img2, 0, 0) == 30u && px_r(img2, 2, 0) == 10u);
        auto img4 = make_img();
        apply_exif_orientation(img4, 4u);
        EXTENSA_ASSERT(px_r(img4, 0, 0) == 40u && px_r(img4, 0, 1) == 10u);
    }

    // 3. Corrupt RIFF/WEBP payload fails cleanly (never crashes, whether or not libwebp is installed).
    {
        const uint8_t fake_webp[] = {'R', 'I', 'F', 'F', 12, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' '};
        RgbImage out;
        std::string err;
        EXTENSA_ASSERT(!decode_image_bytes(fake_webp, sizeof(fake_webp), out, err));
        EXTENSA_ASSERT(!err.empty());
    }
}

#ifdef EXTENSA_MODEL_MISTRAL5
void test_pixtral_vision_cpu_and_cache() {
    using namespace extensa;
    using namespace extensa::models::mistral5;

    PixtralVisionConfig cfg{};
    cfg.has_vision = true;
    cfg.hidden_size = 64u;
    cfg.intermediate_size = 128u;
    cfg.num_hidden_layers = 2u;
    cfg.num_attention_heads = 2u;
    cfg.head_dim = 32u;
    cfg.patch_size = 4u;
    cfg.spatial_merge_size = 2u;
    cfg.max_image_size = 64u;
    cfg.text_hidden_size = 64u;

    // 1. Preprocessing & deterministic 128-bit content hash.
    RgbImage img;
    img.width = 16u;
    img.height = 16u;
    img.pixels.resize(16u * 16u * 3u);
    for (size_t i = 0; i < img.pixels.size(); ++i) img.pixels[i] = static_cast<uint8_t>((i * 37u) & 0xFFu);

    PixtralPreprocessedImage prep1, prep2;
    std::string err;
    EXTENSA_ASSERT(preprocess_pixtral_image(img, cfg, prep1, err));
    EXTENSA_ASSERT(prep1.grid.patch_h == 4u && prep1.grid.patch_w == 4u);
    EXTENSA_ASSERT(prep1.grid.merged_tokens() == 4u && prep1.grid.expanded_tokens() == 6u);
    EXTENSA_ASSERT(preprocess_pixtral_image(img, cfg, prep2, err));
    EXTENSA_ASSERT(prep1.hash_lo == prep2.hash_lo && prep1.hash_hi == prep2.hash_hi);

    img.pixels[0] ^= 0xFFu;
    PixtralPreprocessedImage prep3;
    EXTENSA_ASSERT(preprocess_pixtral_image(img, cfg, prep3, err));
    EXTENSA_ASSERT(prep3.hash_lo != prep1.hash_lo || prep3.hash_hi != prep1.hash_hi);

    // 2. Tekken [IMG]/[IMG_BREAK]/[IMG_END] expansion + ImageSpanKey generation.
    std::vector<int32_t> toks = {1, 10, 42};
    std::vector<ImageSpanKey> spans;
    EXTENSA_ASSERT(expand_pixtral_image_tokens(toks, {prep1}, cfg, spans, err));
    // Expected: [1, 10, 10, 12, 10, 10, 13, 42]
    const std::vector<int32_t> expect_toks = {1, 10, 10, 12, 10, 10, 13, 42};
    EXTENSA_ASSERT(toks == expect_toks);
    EXTENSA_ASSERT(spans.size() == 1u);
    EXTENSA_ASSERT(spans[0].start_pos == 1u && spans[0].token_count == 6u);
    EXTENSA_ASSERT(spans[0].hash_lo == prep1.hash_lo && spans[0].hash_hi == prep1.hash_hi);

    // 3. 8-entry / 64 MiB VisionEmbeddingLru eviction & trim_to(1).
    VisionEmbeddingLru lru(8u, 64ull << 20);
    for (uint64_t i = 0; i < 10u; ++i) {
        PixtralEncodedImage enc;
        enc.grid = prep1.grid;
        enc.hash_lo = i + 1u;
        enc.hash_hi = 100u + i;
        enc.embeddings_bf16.assign(256u, static_cast<uint16_t>(i));
        lru.insert(enc);
    }
    EXTENSA_ASSERT(lru.entries() == 8u);
    PixtralEncodedImage hit;
    EXTENSA_ASSERT(!lru.lookup(1u, 100u, hit));  // evicted
    EXTENSA_ASSERT(lru.lookup(10u, 109u, hit));  // present
    lru.trim_to(1u);
    EXTENSA_ASSERT(lru.entries() == 1u);

    // 4. End-to-end Path 1 Zero-VRAM CPU forward on synthetic raw safetensors checkpoint.
    TempDir tmp("pixtral_cpu");
    write_tiny_pixtral_checkpoint(tmp.path(), 64u, 128u, 2u, 2u, 4u, 2u, 64u);

    PixtralVisionEncoder encoder;
    EXTENSA_ASSERT(encoder.init(tmp.path().string(), 64u, err));
    EXTENSA_ASSERT(encoder.is_available());

    GuardrailDecision gd_ok{};
    gd_ok.allow_gpu_vision_borrow = true;
    EXTENSA_ASSERT(encoder.select_device(200u, true, gd_ok, 60u) == VisionDeviceMode::Gpu);
    EXTENSA_ASSERT(encoder.select_device(80u, true, gd_ok, 60u) == VisionDeviceMode::Cpu);
    GuardrailDecision gd_hard{};
    gd_hard.allow_gpu_vision_borrow = false;
    EXTENSA_ASSERT(encoder.select_device(200u, true, gd_hard, 60u) == VisionDeviceMode::Cpu);

    PixtralEncodedImage enc_out;
    EXTENSA_ASSERT(encoder.encode_image_cpu(prep1, enc_out, 2u, err));
    EXTENSA_ASSERT(enc_out.embeddings_bf16.size() == static_cast<size_t>(prep1.grid.merged_tokens()) * 64u);
    bool any_nonzero = false;
    for (uint16_t bits : enc_out.embeddings_bf16) {
        const uint32_t u = static_cast<uint32_t>(bits) << 16u;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        EXTENSA_ASSERT(std::isfinite(f));
        if (std::fabs(f) > 1e-6f) any_nonzero = true;
    }
    EXTENSA_ASSERT(any_nonzero);

    // 5. Verify estimate_gpu_workspace_bytes budgets full SwiGLU activations (single-pass weight I/O)
    //    for both 560x560 (N=1600) and 1008x1008 (N=5184) Pixtral resolutions!
    {
        auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
        const auto& vc = encoder.config();
        const uint64_t D = vc.hidden_size;
        const uint64_t F = vc.intermediate_size;
        const uint64_t TD = vc.text_hidden_size;
        const uint64_t max_w = std::max<uint64_t>(
            {F * D, D * vc.merge_input_dim(), TD * TD, D * vc.patch_dim()});
        const uint64_t num_norms = 2ull + 2ull * vc.num_hidden_layers + (vc.pre_mm_projector_norm ? 1ull : 0ull);
        const uint64_t fixed_base = 2ull * align256(max_w * 2ull) + align256(num_norms * D * 2ull);
        for (uint32_t N : {1600u, 5184u}) {
            const uint64_t est = encoder.estimate_gpu_workspace_bytes(N);
            const uint64_t x_bufs = align256(uint64_t(N) * D * 4ull) + align256(uint64_t(N) * D * 2ull);
            const uint64_t avail_scratch = est - fixed_base - x_bufs;
            const uint64_t mlp_tile = std::min<uint64_t>(N, 1024ull);
            const uint64_t full_act_need = align256(uint64_t(N) * F * 2ull) +
                                           2ull * align256(mlp_tile * F * 4ull) +
                                           align256(mlp_tile * D * 4ull);
            EXTENSA_ASSERT(full_act_need <= avail_scratch);
        }
    }
}
#endif

void test_additive_endpoints_and_top_tui() {
    using namespace extensa;
    using namespace extensa::server;

    TempDir tmp("srv_ux");
    write_minimal_tokenizer(tmp.path());
    tokenizer::TiktokenTokenizer tok;
    std::string err;
    EXTENSA_ASSERT(tok.load(tmp.path().string(), err));

    struct DummyEngine {
        uint32_t max_ctx() const { return 4096u; }
        int32_t current_pos() const { return 0; }
        uint32_t active_expert_slots() const { return 128u; }
        bool has_drafter() const { return false; }
        bool reset(std::string&) {
            reset_calls.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }
        bool healthy() const { return true; }
        const ServeEngineStats& stats() const { return st; }
        RadixCacheStats radix_cache_stats() const { return {}; }
        bool prefill_cached(const std::vector<int32_t>&, uint32_t& c, std::string&, uint32_t,
                            const std::vector<uint32_t>&, CancelCheck, bool*) {
            reset_calls_at_prefill.store(reset_calls.load(std::memory_order_relaxed), std::memory_order_release);
            c = 0;
            return true;
        }
        bool forward_token(int32_t, bool, std::string&) { return true; }
        bool sample_next(const SamplingParams&, const std::vector<int32_t>&, int32_t& out, std::string&,
                         const JsonGrammarRunner*, ToolChoiceRunner*) {
            out = 261;  // <|im_end|>
            return true;
        }
        std::atomic<uint32_t> reset_calls{0};
        std::atomic<uint32_t> reset_calls_at_prefill{0};
        ServeEngineStats st{};
    };

    DummyEngine dummy;
    ServeEngine facade = bind_serve_engine(&dummy);
    std::atomic<uint32_t> flush_calls{0};
    std::atomic<uint32_t> clear_calls{0};
    std::atomic<bool> last_clear_disk{false};
    std::atomic<bool> fail_next_clear{false};
    std::atomic<uint16_t> bound_port{0};

    ServerHooks hooks;
    hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &facade; };
    hooks.is_awake = []() { return true; };
    hooks.peek_engine = [&]() -> ServeEngine* { return &facade; };
    hooks.on_listening = [&](uint16_t p) { bound_port.store(p, std::memory_order_release); };
    hooks.flush_cache = [&](uint32_t& out_flushed, std::string&) -> bool {
        flush_calls.fetch_add(1u);
        out_flushed = 3u;
        return true;
    };
    hooks.clear_cache = [&](bool clear_disk, std::string& cerr) -> bool {
        clear_calls.fetch_add(1u);
        last_clear_disk.store(clear_disk);
        if (fail_next_clear.exchange(false)) {
            cerr = "simulated half-reset clear failure";
            return false;
        }
        return true;
    };

    ServerConfig cfg;
    cfg.host = "127.0.0.1";
    cfg.port = 0;
    cfg.model_id = "test-ux-model";
    cfg.api_key = "secret-ux-key";

    std::string srv_err;
    std::thread srv_th([&]() { (void) run_openai_server(hooks, tok, cfg, srv_err); });

    for (int i = 0; i < 200 && bound_port.load(std::memory_order_acquire) == 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    const uint16_t port = bound_port.load(std::memory_order_acquire);
    EXTENSA_ASSERT(port != 0u);

    auto req = [&](const std::string& method, const std::string& path, const std::string& body, bool authed) {
        std::string r = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) + "\r\n";
        if (authed) r += "Authorization: Bearer secret-ux-key\r\n";
        if (!body.empty()) {
            r += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
        }
        r += "Connection: close\r\n\r\n" + body;
        return send_loopback_http(port, r);
    };

    // 1. Auth enforcement on additive endpoints (STABILITY.md contract).
    EXTENSA_ASSERT(http_headers_of(req("POST", "/v1/tokenize", R"({"prompt":"hello"})", false)).find("401") !=
                   std::string::npos);
    EXTENSA_ASSERT(http_headers_of(req("POST", "/v1/cache/flush", "{}", false)).find("401") != std::string::npos);
    EXTENSA_ASSERT(http_headers_of(req("POST", "/v1/cache/clear", "{}", false)).find("401") != std::string::npos);

    // 2. POST /v1/tokenize (prompt and messages).
    {
        const std::string raw = req("POST", "/v1/tokenize", R"({"prompt":"hello world"})", true);
        EXTENSA_ASSERT(http_headers_of(raw).find("200 OK") != std::string::npos);
        const auto parsed = json::parse(http_body_of(raw));
        EXTENSA_ASSERT(parsed.ok && parsed.value.is_object());
        const auto* toks = parsed.value.get("tokens");
        const auto* cnt = parsed.value.get("count");
        EXTENSA_ASSERT(toks && toks->is_array() && !toks->as_array().empty());
        EXTENSA_ASSERT(cnt && cnt->is_number() && static_cast<size_t>(cnt->as_i64(0)) == toks->as_array().size());
    }
    {
        const std::string raw = req("POST", "/v1/tokenize",
                                    R"({"messages":[{"role":"user","content":"hello"}]})", true);
        EXTENSA_ASSERT(http_headers_of(raw).find("200 OK") != std::string::npos);
        const auto parsed = json::parse(http_body_of(raw));
        EXTENSA_ASSERT(parsed.ok && parsed.value.get("count")->as_i64(0) > 0);
    }

    // 3. POST /v1/cache/flush & POST /v1/cache/clear.
    {
        const std::string raw = req("POST", "/v1/cache/flush", "{}", true);
        EXTENSA_ASSERT(http_headers_of(raw).find("200 OK") != std::string::npos);
        const auto parsed = json::parse(http_body_of(raw));
        EXTENSA_ASSERT(parsed.ok && parsed.value.get("ok")->as_bool());
        EXTENSA_ASSERT(parsed.value.get("flushed_checkpoints")->as_i64(0) == 3);
        EXTENSA_ASSERT(flush_calls.load() == 1u);
    }
    {
        const std::string raw = req("POST", "/v1/cache/clear", R"({"disk":true})", true);
        EXTENSA_ASSERT(http_headers_of(raw).find("200 OK") != std::string::npos);
        const auto parsed = json::parse(http_body_of(raw));
        EXTENSA_ASSERT(parsed.ok && parsed.value.get("cleared")->as_bool());
        EXTENSA_ASSERT(parsed.value.get("disk")->as_bool());
        EXTENSA_ASSERT(clear_calls.load() == 1u && last_clear_disk.load());
    }

    // 3b. Failed POST /v1/cache/clear marks engine dirty so next inference triggers recovery reset().
    {
        const uint32_t resets_before = dummy.reset_calls.load(std::memory_order_relaxed);
        fail_next_clear.store(true);
        const std::string raw = req("POST", "/v1/cache/clear", R"({"disk":true})", true);
        EXTENSA_ASSERT(http_headers_of(raw).find("500") != std::string::npos);

        const std::string gen_raw = req(
            "POST", "/v1/chat/completions",
            R"({"model":"test-ux-model","messages":[{"role":"user","content":"hi"}],"max_tokens":1})",
            true);
        EXTENSA_ASSERT(http_headers_of(gen_raw).find("200 OK") != std::string::npos);
        EXTENSA_ASSERT(dummy.reset_calls_at_prefill.load(std::memory_order_acquire) == resets_before + 1u);

        // Subsequent request must NOT redundantly reset once recovery succeeded.
        const std::string gen_raw2 = req(
            "POST", "/v1/chat/completions",
            R"({"model":"test-ux-model","messages":[{"role":"user","content":"hi"}],"max_tokens":1})",
            true);
        EXTENSA_ASSERT(http_headers_of(gen_raw2).find("200 OK") != std::string::npos);
        EXTENSA_ASSERT(dummy.reset_calls_at_prefill.load(std::memory_order_acquire) == resets_before + 1u);
    }

    // 4. GET /metrics carries frozen keys + additive gpu/guardrails/vision/kv_pager/recent_requests.
    {
        const std::string raw = req("GET", "/metrics", "", true);
        EXTENSA_ASSERT(http_headers_of(raw).find("200 OK") != std::string::npos);
        const std::string_view body = http_body_of(raw);
        const auto parsed = json::parse(body);
        EXTENSA_ASSERT(parsed.ok && parsed.value.is_object());
        EXTENSA_ASSERT(parsed.value.get("status")->as_string() == "awake");
        EXTENSA_ASSERT(parsed.value.get("model")->as_string() == "test-ux-model");
        EXTENSA_ASSERT(parsed.value.get("capabilities")->is_object());
        EXTENSA_ASSERT(parsed.value.get("gpu")->is_object());
        EXTENSA_ASSERT(parsed.value.get("guardrails")->is_object());
        EXTENSA_ASSERT(parsed.value.get("vision")->is_object());
        EXTENSA_ASSERT(parsed.value.get("kv_pager")->is_object());
        EXTENSA_ASSERT(parsed.value.get("recent_requests")->is_array());

        // Render live /metrics through extensa top's pure renderer.
        const std::string frame = render_top_frame(body, "http://127.0.0.1:" + std::to_string(port) + "/metrics", false);
        EXTENSA_ASSERT(frame.find("EXTENSA TOP") != std::string::npos);
        EXTENSA_ASSERT(frame.find("VRAM :") != std::string::npos);
        EXTENSA_ASSERT(frame.find("RAM  :") != std::string::npos);
        EXTENSA_ASSERT(frame.find("Radix:") != std::string::npos);
        EXTENSA_ASSERT(frame.find("Vis  :") != std::string::npos);
    }

    // 5. extensa top CLI argument parsing, control-char sanitization, HTTP != 200 exit code, and interruptible sleep.
    {
        const char* argv[] = {"extensa", "top", "--url", "http://localhost:9090", "--interval-ms", "250", "--once"};
        TopOptions topts;
        std::string terr;
        EXTENSA_ASSERT(parse_top_args(static_cast<int>(std::size(argv)), argv, topts, terr));
        EXTENSA_ASSERT(topts.host == "127.0.0.1" && topts.port == 9090u && topts.interval_ms == 250u && topts.once);
    }
    {
        // Control characters (ESC, BEL, CR, LF, TAB, DEL, UTF-8 C1 CSI, and raw single-byte 0x80..0x9F)
        // must be stripped while valid multi-byte UTF-8 is preserved intact.
        const std::string hostile_json =
            "{\"status\":\"awake\\u001b[31m\",\"model\":\"qwen\\u001b]0;title\\u0007\\r\\n\\u007f4-caf\xC3\xA9\xE4\xB8\xAD\","
            "\"guardrails\":{\"ram_total_mib\":16384,\"ram_avail_mib\":8192,"
            "\"vram_state\":\"ok\\u001b[2J\",\"ram_state\":\"ok\\t\",\"cpu_state\":\"ok\\u0008\"},"
            "\"vision\":{\"device_mode\":\"gpu\\u001b[0m\",\"last_device\":\"cpu\\u007f\"},"
            "\"recent_requests\":[{\"protocol\":\"openai\\u001b[32m\",\"prompt_toks\":10,\"cached_toks\":5,"
            "\"cache_mode\":\"radix\xC2\x9B" "31m\",\"gen_toks\":2,\"ttft_ms\":1.5,\"decode_tps\":50.0}]}";
        const std::string hostile_ep = "http://127.0.0.1:8087/metrics\x1b[31m\x07\x9B" "31m\x85";
        const std::string frame = render_top_frame(hostile_json, hostile_ep, /*use_ansi=*/false);
        EXTENSA_ASSERT(frame.find("qwen") != std::string::npos);
        EXTENSA_ASSERT(frame.find("4-caf\xC3\xA9\xE4\xB8\xAD") != std::string::npos);
        EXTENSA_ASSERT(frame.find("openai") != std::string::npos);
        EXTENSA_ASSERT(frame.find("radix") != std::string::npos);
        EXTENSA_ASSERT(frame.find("\xC2\x9B") == std::string::npos);
        for (size_t i = 0; i < frame.size();) {
            const unsigned char c = static_cast<unsigned char>(frame[i]);
            if (c < 0x80u) {
                EXTENSA_ASSERT(c == '\n' || (c >= 0x20u && c != 0x7Fu));
                ++i;
            } else if (c >= 0xC2u && c <= 0xDFu) {
                EXTENSA_ASSERT(i + 1u < frame.size());
                const unsigned char c1 = static_cast<unsigned char>(frame[i + 1u]);
                EXTENSA_ASSERT(c1 >= 0x80u && c1 <= 0xBFu);
                EXTENSA_ASSERT(!(c == 0xC2u && c1 <= 0x9Fu));
                i += 2u;
            } else if (c >= 0xE0u && c <= 0xEFu) {
                EXTENSA_ASSERT(i + 2u < frame.size());
                i += 3u;
            } else if (c >= 0xF0u && c <= 0xF4u) {
                EXTENSA_ASSERT(i + 3u < frame.size());
                i += 4u;
            } else {
                EXTENSA_ASSERT(false);  // Raw 0x80..0x9F or invalid UTF-8 lead must never appear.
            }
        }
        // Direct sanitize_terminal_text checks: strip raw 0x80..0x9F & UTF-8 C1, preserve valid UTF-8,
        // and never split a multi-byte UTF-8 sequence across max_len.
        EXTENSA_ASSERT(sanitize_terminal_text("a\x80\x9B""b\xC2\x9B""c\xC3\xA9") == "abc\xC3\xA9");
        EXTENSA_ASSERT(sanitize_terminal_text("abc\xE4\xB8\xAD", 4u) == "abc");
        EXTENSA_ASSERT(sanitize_terminal_text("abc\xE4\xB8\xAD", 5u) == "abc");
        EXTENSA_ASSERT(sanitize_terminal_text("abc\xE4\xB8\xAD", 6u) == "abc\xE4\xB8\xAD");
        EXTENSA_ASSERT(sanitize_terminal_text("a\xF0\x9F\x9A\x80z", 4u) == "a");
        EXTENSA_ASSERT(sanitize_terminal_text("a\xF0\x9F\x9A\x80z", 5u) == "a\xF0\x9F\x9A\x80");
    }
    {
        // --once must exit 1 on HTTP 401 (no key / bad key) and exit 0 on HTTP 200 (valid key).
        const std::string url = "http://127.0.0.1:" + std::to_string(port);
        const char* no_key_argv[] = {"extensa", "top", "--url", url.c_str(), "--once"};
        EXTENSA_ASSERT(run_top_cli(static_cast<int>(std::size(no_key_argv)), no_key_argv) == 1);

        const auto bad_key_path = tmp.path() / "bad.key";
        {
            std::ofstream kf(bad_key_path);
            kf << "wrong-secret\n";
        }
        const std::string bad_key_str = bad_key_path.string();
        const char* bad_key_argv[] = {"extensa", "top", "--url", url.c_str(), "--api-key-file", bad_key_str.c_str(), "--once"};
        EXTENSA_ASSERT(run_top_cli(static_cast<int>(std::size(bad_key_argv)), bad_key_argv) == 1);

        const auto good_key_path = tmp.path() / "good.key";
        {
            std::ofstream kf(good_key_path);
            kf << "secret-ux-key\n";
        }
        const std::string good_key_str = good_key_path.string();
        const char* good_key_argv[] = {"extensa", "top", "--url", url.c_str(), "--api-key-file", good_key_str.c_str(), "--once"};
        EXTENSA_ASSERT(run_top_cli(static_cast<int>(std::size(good_key_argv)), good_key_argv) == 0);
    }

    request_server_stop();
    if (srv_th.joinable()) srv_th.join();

    // 5b. Missing clear_cache hook (e.g. standalone Vulkan) must return honest HTTP 501 Not Implemented,
    //     never 200 {"cleared":true}.
    {
        std::atomic<uint16_t> noclear_port{0};
        ServerHooks noclear_hooks;
        noclear_hooks.ensure_awake = [&](std::string&) -> ServeEngine* { return &facade; };
        noclear_hooks.is_awake = []() { return true; };
        noclear_hooks.peek_engine = [&]() -> ServeEngine* { return &facade; };
        noclear_hooks.on_listening = [&](uint16_t p) { noclear_port.store(p, std::memory_order_release); };
        // Intentionally leave noclear_hooks.clear_cache empty!

        ServerConfig noclear_cfg = cfg;
        noclear_cfg.port = 0;
        std::string noclear_err;
        std::thread noclear_th([&]() { (void) run_openai_server(noclear_hooks, tok, noclear_cfg, noclear_err); });

        for (int i = 0; i < 200 && noclear_port.load(std::memory_order_acquire) == 0; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        const uint16_t np = noclear_port.load(std::memory_order_acquire);
        EXTENSA_ASSERT(np != 0u);

        auto req_nc = [&](const std::string& body) {
            std::string r = "POST /v1/cache/clear HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(np) + "\r\n" +
                            "Authorization: Bearer secret-ux-key\r\n" +
                            "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) +
                            "\r\nConnection: close\r\n\r\n" + body;
            return send_loopback_http(np, r);
        };
        for (const char* body : {"{}", R"({"disk":true})"}) {
            const std::string raw = req_nc(body);
            EXTENSA_ASSERT(http_headers_of(raw).find("501 Not Implemented") != std::string::npos);
            const auto parsed = json::parse(http_body_of(raw));
            EXTENSA_ASSERT(parsed.ok && parsed.value.is_object());
            const auto* err_obj = parsed.value.get("error");
            EXTENSA_ASSERT(err_obj && err_obj->is_object());
            const auto* msg = err_obj->get("message");
            EXTENSA_ASSERT(msg && msg->is_string() &&
                           msg->as_string().find("cache clear is not supported for this backend") != std::string::npos);
        }

        request_server_stop();
        if (noclear_th.joinable()) noclear_th.join();
    }

    // 6. Verify extensa top --once exits 1 on HTTP 503 and continuous --interval-ms 60000 exits promptly on SIGINT.
    {
        auto start_stub_server = [](const std::string& raw_response, std::atomic<bool>& served,
                                    uint16_t& out_port, std::thread& out_thread) {
#ifdef _WIN32
            using sock_t = SOCKET;
            using socklen_arg_t = int;
            constexpr sock_t kBad = INVALID_SOCKET;
#else
            using sock_t = int;
            using socklen_arg_t = socklen_t;
            constexpr sock_t kBad = -1;
#endif
            const sock_t sfd = ::socket(AF_INET, SOCK_STREAM, 0);
            EXTENSA_ASSERT(sfd != kBad);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            addr.sin_port = 0;
            EXTENSA_ASSERT(::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
            socklen_arg_t alen = sizeof(addr);
            EXTENSA_ASSERT(::getsockname(sfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
            out_port = ntohs(addr.sin_port);
            EXTENSA_ASSERT(::listen(sfd, 4) == 0);
            out_thread = std::thread([sfd, raw_response, &served]() {
                const sock_t cfd = ::accept(sfd, nullptr, nullptr);
                if (cfd != kBad) {
                    char req_buf[1024];
                    (void) ::recv(cfd, req_buf, sizeof(req_buf), 0);
                    (void) ::send(cfd, raw_response.data(), static_cast<int>(raw_response.size()), 0);
                    compat::close_socket(cfd);
                    served.store(true, std::memory_order_release);
                }
                compat::close_socket(sfd);
            });
        };

        // 6a. HTTP 503 -> exit 1 under --once.
        {
            std::atomic<bool> served{false};
            uint16_t stub_port = 0;
            std::thread stub_th;
            const std::string resp503 =
                "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 42\r\n"
                "Connection: close\r\n\r\n{\"error\":{\"message\":\"engine unavailable\"}}";
            start_stub_server(resp503, served, stub_port, stub_th);
            const std::string url503 = "http://127.0.0.1:" + std::to_string(stub_port);
            const char* argv503[] = {"extensa", "top", "--url", url503.c_str(), "--once"};
            EXTENSA_ASSERT(run_top_cli(static_cast<int>(std::size(argv503)), argv503) == 1);
            if (stub_th.joinable()) stub_th.join();
            EXTENSA_ASSERT(served.load(std::memory_order_acquire));
        }

        // 6b. Interruptible sleep: --interval-ms 60000 exits promptly upon SIGINT.
        {
            std::atomic<bool> served{false};
            uint16_t stub_port = 0;
            std::thread stub_th;
            const std::string resp200 =
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 35\r\n"
                "Connection: close\r\n\r\n{\"status\":\"awake\",\"model\":\"m-test\"}";
            start_stub_server(resp200, served, stub_port, stub_th);
            const std::string url200 = "http://127.0.0.1:" + std::to_string(stub_port);
            std::atomic<int> top_rc{-1};
            const auto t0 = std::chrono::steady_clock::now();
            std::thread top_th([&]() {
                const char* argv_loop[] = {"extensa", "top", "--url", url200.c_str(), "--interval-ms", "60000"};
                top_rc.store(run_top_cli(static_cast<int>(std::size(argv_loop)), argv_loop), std::memory_order_release);
            });
            for (int i = 0; i < 200 && !served.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            EXTENSA_ASSERT(served.load(std::memory_order_acquire));
            std::this_thread::sleep_for(std::chrono::milliseconds(40));
            std::raise(SIGINT);
            if (top_th.joinable()) top_th.join();
            if (stub_th.joinable()) stub_th.join();
            std::signal(SIGINT, SIG_DFL);
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            EXTENSA_ASSERT(top_rc.load(std::memory_order_acquire) == 0);
            EXTENSA_ASSERT(elapsed_ms < 3000);
        }
    }
}

}  // namespace

void test_guardrails_vision_ux() {
    test_guardrails_synthetic_pressure();
    test_exif_orientation_and_webp();
#ifdef EXTENSA_MODEL_MISTRAL5
    test_pixtral_vision_cpu_and_cache();
#endif
    test_additive_endpoints_and_top_tui();
    std::puts("[PASS] test_guardrails_vision_ux");
}
