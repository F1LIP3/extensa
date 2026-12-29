#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <vector>

namespace extensa::models::qwen4_moe {
namespace {

inline uint8_t clamp_u8(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}
inline uint8_t clamp_f_u8(float v) {
    const int iv = static_cast<int>(std::lround(v));
    return clamp_u8(iv);
}
inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float cubic_weight(float x) {
    x = std::fabs(x);
    if (x < 1.0f) return (1.5f * x - 2.5f) * x * x + 1.0f;
    if (x < 2.0f) return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
    return 0.0f;
}

}  // namespace

bool smart_resize(uint32_t height,
                  uint32_t width,
                  uint32_t factor,
                  uint64_t min_pixels,
                  uint64_t max_pixels,
                  uint32_t& out_h,
                  uint32_t& out_w,
                  std::string& err) {
    if (height == 0 || width == 0 || factor == 0) {
        err = "smart_resize requires positive dimensions and factor";
        return false;
    }
    const double hi = static_cast<double>(std::max(height, width));
    const double lo = static_cast<double>(std::min(height, width));
    if (hi / lo > 200.0) {
        err = "image aspect ratio exceeds 200:1";
        return false;
    }
    const double df = static_cast<double>(factor);
    int64_t h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::llround(static_cast<double>(height) / df)) * factor);
    int64_t w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::llround(static_cast<double>(width) / df)) * factor);

    const uint64_t prod = static_cast<uint64_t>(h_bar) * static_cast<uint64_t>(w_bar);
    if (prod > max_pixels) {
        const double beta = std::sqrt((static_cast<double>(height) * static_cast<double>(width)) / static_cast<double>(max_pixels));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(height) / beta / df)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::floor(static_cast<double>(width) / beta / df)) * factor);
    } else if (prod < min_pixels) {
        const double beta = std::sqrt(static_cast<double>(min_pixels) / (static_cast<double>(height) * static_cast<double>(width)));
        h_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::ceil(static_cast<double>(height) * beta / df)) * factor);
        w_bar = std::max<int64_t>(factor, static_cast<int64_t>(std::ceil(static_cast<double>(width) * beta / df)) * factor);
    }
    out_h = static_cast<uint32_t>(h_bar);
    out_w = static_cast<uint32_t>(w_bar);
    return true;
}

RgbImage resize_rgb_bicubic(const RgbImage& src, uint32_t dst_w, uint32_t dst_h) {
    if (src.width == dst_w && src.height == dst_h) return src;
    if (dst_w == 0 || dst_h == 0 || src.width == 0 || src.height == 0) return {};
    RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.pixels = std::vector<uint8_t>(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3u, uint8_t{0});

    // Separable horizontal pass -> float intermediate [src.height, dst_w, 3]
    std::vector<float> tmp(static_cast<size_t>(src.height) * dst_w * 3u, 0.0f);
    {
        const float scale = static_cast<float>(src.width) / static_cast<float>(dst_w);
        const float filter_scale = std::max(1.0f, scale);
        const float support = 2.0f * filter_scale;
        const int max_taps = static_cast<int>(std::ceil(support * 2.0f)) + 2;
        std::vector<float> wts(static_cast<size_t>(max_taps));

        for (uint32_t dx = 0; dx < dst_w; ++dx) {
            const float center = (static_cast<float>(dx) + 0.5f) * scale - 0.5f;
            const int x0 = std::max(0, static_cast<int>(std::floor(center - support)));
            const int x1 = std::min(static_cast<int>(src.width) - 1, static_cast<int>(std::ceil(center + support)));
            float wsum = 0.0f;
            const int n = x1 - x0 + 1;
            for (int i = 0; i < n; ++i) {
                const float w = cubic_weight((static_cast<float>(x0 + i) - center) / filter_scale);
                wts[static_cast<size_t>(i)] = w;
                wsum += w;
            }
            const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
            for (int i = 0; i < n; ++i) wts[static_cast<size_t>(i)] *= inv;

            for (uint32_t y = 0; y < src.height; ++y) {
                const uint8_t* srow = src.pixels.data() + static_cast<size_t>(y) * src.width * 3u;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float w = wts[static_cast<size_t>(i)];
                    const uint8_t* sp = srow + static_cast<size_t>(x0 + i) * 3u;
                    r += sp[0] * w;
                    g += sp[1] * w;
                    b += sp[2] * w;
                }
                float* dp = tmp.data() + (static_cast<size_t>(y) * dst_w + dx) * 3u;
                dp[0] = r; dp[1] = g; dp[2] = b;
            }
        }
    }

    // Separable vertical pass -> RGB8 [dst_h, dst_w, 3]
    {
        const float scale = static_cast<float>(src.height) / static_cast<float>(dst_h);
        const float filter_scale = std::max(1.0f, scale);
        const float support = 2.0f * filter_scale;
        const int max_taps = static_cast<int>(std::ceil(support * 2.0f)) + 2;
        std::vector<float> wts(static_cast<size_t>(max_taps));

        for (uint32_t dy = 0; dy < dst_h; ++dy) {
            const float center = (static_cast<float>(dy) + 0.5f) * scale - 0.5f;
            const int y0 = std::max(0, static_cast<int>(std::floor(center - support)));
            const int y1 = std::min(static_cast<int>(src.height) - 1, static_cast<int>(std::ceil(center + support)));
            float wsum = 0.0f;
            const int n = y1 - y0 + 1;
            for (int i = 0; i < n; ++i) {
                const float w = cubic_weight((static_cast<float>(y0 + i) - center) / filter_scale);
                wts[static_cast<size_t>(i)] = w;
                wsum += w;
            }
            const float inv = (wsum != 0.0f) ? (1.0f / wsum) : 1.0f;
            for (int i = 0; i < n; ++i) wts[static_cast<size_t>(i)] *= inv;

            uint8_t* drow = dst.pixels.data() + static_cast<size_t>(dy) * dst_w * 3u;
            for (uint32_t x = 0; x < dst_w; ++x) {
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float w = wts[static_cast<size_t>(i)];
                    const float* sp = tmp.data() + (static_cast<size_t>(y0 + i) * dst_w + x) * 3u;
                    r += sp[0] * w;
                    g += sp[1] * w;
                    b += sp[2] * w;
                }
                drow[x * 3u + 0u] = clamp_f_u8(r);
                drow[x * 3u + 1u] = clamp_f_u8(g);
                drow[x * 3u + 2u] = clamp_f_u8(b);
            }
        }
    }
    return dst;
}

bool preprocess_image(const RgbImage& img,
                      const VisionConfig& cfg,
                      PreprocessedImage& out,
                      std::string& err,
                      uint64_t max_pixels_override) {
    const uint32_t factor = cfg.patch_size * cfg.spatial_merge_size;
    const uint64_t max_px = (max_pixels_override > 0) ? std::min(cfg.max_pixels, max_pixels_override) : cfg.max_pixels;
    uint32_t rh = 0, rw = 0;
    if (!smart_resize(img.height, img.width, factor, cfg.min_pixels, max_px, rh, rw, err)) return false;

    const RgbImage resized = resize_rgb_bicubic(img, rw, rh);
    const uint32_t grid_h = rh / cfg.patch_size;
    const uint32_t grid_w = rw / cfg.patch_size;
    const uint32_t ms = cfg.spatial_merge_size;
    const uint32_t ps = cfg.patch_size;
    const uint32_t tp = cfg.temporal_patch_size;
    const uint32_t patch_dim = cfg.patch_input_dim();

    out.grid = ImageGridTHW{1u, grid_h, grid_w};
    out.patches.resize(static_cast<size_t>(grid_h) * grid_w * patch_dim);

    const float inv255 = 1.0f / 255.0f;
    size_t patch_idx = 0;
    // Exact spatial-merge-block patch order: [grid_h/ms, grid_w/ms, ms, ms]
    // Each patch flattened as [C=3, T=temporal_patch_size, P=patch_size, P=patch_size] matching Conv3d weight layout.
    for (uint32_t bh = 0; bh < grid_h / ms; ++bh) {
        for (uint32_t bw = 0; bw < grid_w / ms; ++bw) {
            for (uint32_t ih = 0; ih < ms; ++ih) {
                for (uint32_t iw = 0; iw < ms; ++iw) {
                    const uint32_t r0 = (bh * ms + ih) * ps;
                    const uint32_t c0 = (bw * ms + iw) * ps;
                    float* dst = out.patches.data() + patch_idx * patch_dim;
                    for (uint32_t ch = 0; ch < 3u; ++ch) {
                        const float mean = cfg.image_mean[ch];
                        const float inv_std = 1.0f / cfg.image_std[ch];
                        for (uint32_t t = 0; t < tp; ++t) {
                            float* plane = dst + (ch * tp + t) * (ps * ps);
                            for (uint32_t py = 0; py < ps; ++py) {
                                const uint8_t* srow = resized.pixels.data() + static_cast<size_t>(r0 + py) * rw * 3u;
                                for (uint32_t px = 0; px < ps; ++px) {
                                    const float v = static_cast<float>(srow[(c0 + px) * 3u + ch]) * inv255;
                                    plane[py * ps + px] = (v - mean) * inv_std;
                                }
                            }
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return true;
}

bool expand_image_pads(std::vector<int32_t>& token_ids,
                       const std::vector<ImageGridTHW>& grids,
                       const VisionConfig& cfg,
                       std::string& err) {
    size_t n_pads = 0;
    for (int32_t id : token_ids) {
        if (id == cfg.image_token_id) ++n_pads;
    }
    if (n_pads != grids.size()) {
        err = "image placeholder count (" + std::to_string(n_pads) + ") does not match provided images (" +
              std::to_string(grids.size()) + ")";
        return false;
    }
    if (grids.empty()) return true;

    std::vector<int32_t> expanded;
    size_t extra = 0;
    for (const auto& g : grids) extra += g.merged_tokens(cfg.spatial_merge_size);
    expanded.reserve(token_ids.size() + extra);

    size_t img_i = 0;
    for (int32_t id : token_ids) {
        if (id == cfg.image_token_id) {
            const uint32_t cnt = grids[img_i++].merged_tokens(cfg.spatial_merge_size);
            expanded.insert(expanded.end(), cnt, cfg.image_token_id);
        } else {
            expanded.push_back(id);
        }
    }
    token_ids.swap(expanded);
    return true;
}

bool compute_mrope_positions(const std::vector<int32_t>& token_ids,
                             const std::vector<ImageGridTHW>& grids,
                             const VisionConfig& cfg,
                             std::vector<RopePos3D>& out_pos3d,
                             int32_t& out_rope_delta,
                             std::string& err) {
    const size_t seq_len = token_ids.size();
    out_pos3d.resize(seq_len);
    const uint32_t ms = cfg.spatial_merge_size;

    int32_t current_pos = 0;
    size_t img_idx = 0;
    size_t i = 0;
    int32_t max_pos = -1;

    while (i < seq_len) {
        if (token_ids[i] != cfg.image_token_id) {
            out_pos3d[i] = RopePos3D{current_pos, current_pos, current_pos};
            max_pos = std::max(max_pos, current_pos);
            ++current_pos;
            ++i;
        } else {
            if (img_idx >= grids.size()) {
                err = "more <|image_pad|> spans than image_grid_thw entries";
                return false;
            }
            const ImageGridTHW& g = grids[img_idx++];
            const uint32_t llm_t = g.t;
            const uint32_t llm_h = g.h / ms;
            const uint32_t llm_w = g.w / ms;
            const uint32_t need = llm_t * llm_h * llm_w;
            if (i + need > seq_len) {
                err = "<|image_pad|> run shorter than grid merged tokens";
                return false;
            }
            for (uint32_t k = 0; k < need; ++k) {
                if (token_ids[i + k] != cfg.image_token_id) {
                    err = "non-contiguous <|image_pad|> span";
                    return false;
                }
            }
            size_t k = 0;
            for (uint32_t it = 0; it < llm_t; ++it) {
                for (uint32_t ih = 0; ih < llm_h; ++ih) {
                    for (uint32_t iw = 0; iw < llm_w; ++iw) {
                        const int32_t pt = current_pos + static_cast<int32_t>(it);
                        const int32_t ph = current_pos + static_cast<int32_t>(ih);
                        const int32_t pw = current_pos + static_cast<int32_t>(iw);
                        out_pos3d[i + k] = RopePos3D{pt, ph, pw};
                        max_pos = std::max({max_pos, pt, ph, pw});
                        ++k;
                    }
                }
            }
            current_pos += static_cast<int32_t>(std::max(llm_h, llm_w));
            i += need;
        }
    }

    if (img_idx != grids.size()) {
        err = "unused image_grid_thw entries (" + std::to_string(img_idx) + "/" + std::to_string(grids.size()) + ")";
        return false;
    }
    out_rope_delta = (seq_len > 0) ? (max_pos + 1 - static_cast<int32_t>(seq_len)) : 0;
    return true;
}

bool load_vision_config(const std::string& model_dir, VisionConfig& out, std::string& err) {
    out = VisionConfig{};
    const auto cfg_res = json::parse_file(model_dir + "/config.json");
    if (!cfg_res.ok || !cfg_res.value.is_object()) {
        err = "failed to parse config.json: " + cfg_res.error;
        return false;
    }
    const auto& root = cfg_res.value;
    if (const auto* v = root.get("vision_start_token_id"); v && v->is_number())
        out.vision_start_token_id = static_cast<int32_t>(v->as_i64(248053));
    if (const auto* v = root.get("vision_end_token_id"); v && v->is_number())
        out.vision_end_token_id = static_cast<int32_t>(v->as_i64(248054));
    if (const auto* v = root.get("image_token_id"); v && v->is_number())
        out.image_token_id = static_cast<int32_t>(v->as_i64(248056));
    if (const auto* v = root.get("video_token_id"); v && v->is_number())
        out.video_token_id = static_cast<int32_t>(v->as_i64(248057));

    const auto* vc = root.get("vision_config");
    if (!vc || !vc->is_object()) {
        out.has_vision = false;
        return true;
    }
    out.has_vision = true;
    auto u32 = [&](const char* k, uint32_t def) {
        const auto* v = vc->get(k);
        return (v && v->is_number()) ? static_cast<uint32_t>(v->as_i64(def)) : def;
    };
    out.depth = u32("depth", 27);
    out.hidden_size = u32("hidden_size", 1152);
    out.intermediate_size = u32("intermediate_size", 4304);
    out.num_heads = u32("num_heads", 16);
    out.head_dim = out.hidden_size / std::max(1u, out.num_heads);
    out.in_channels = u32("in_channels", 3);
    out.patch_size = u32("patch_size", 16);
    out.temporal_patch_size = u32("temporal_patch_size", 2);
    out.spatial_merge_size = u32("spatial_merge_size", 2);
    out.out_hidden_size = u32("out_hidden_size", 2048);
    out.num_position_embeddings = u32("num_position_embeddings", 2304);
    if (const auto* rp = vc->get("rope_parameters"); rp && rp->is_object()) {
        if (const auto* rt = rp->get("rope_theta"); rt && rt->is_number()) {
            out.rope_theta = rt->as_f64(10000.0);
        }
    }

    // Optional preprocessor_config.json
    const auto pp_res = json::parse_file(model_dir + "/preprocessor_config.json");
    if (pp_res.ok && pp_res.value.is_object()) {
        const auto& pp = pp_res.value;
        if (const auto* sz = pp.get("size"); sz && sz->is_object()) {
            if (const auto* lo = sz->get("shortest_edge"); lo && lo->is_number())
                out.min_pixels = static_cast<uint64_t>(lo->as_i64(65536));
            if (const auto* hi = sz->get("longest_edge"); hi && hi->is_number())
                out.max_pixels = static_cast<uint64_t>(hi->as_i64(16777216));
        }
        if (const auto* mn = pp.get("image_mean"); mn && mn->is_array() && mn->as_array().size() == 3) {
            for (int c = 0; c < 3; ++c) out.image_mean[c] = static_cast<float>(mn->as_array()[c].as_f64(0.5));
        }
        if (const auto* sd = pp.get("image_std"); sd && sd->is_array() && sd->as_array().size() == 3) {
            for (int c = 0; c < 3; ++c) out.image_std[c] = static_cast<float>(sd->as_array()[c].as_f64(0.5));
        }
    }
    return true;
}

// The Vulkan build has its own encoder, VkLayers::encode_image().
#ifndef EXTENSA_NO_CUDA
// ============================================================================
// Qwen4VisionEncoder (On-Demand Host Loader + Borrowed/Transient GPU Forward)
// ============================================================================
void Qwen4VisionEncoder::compute_layouts() {
    auto bump = [](uint64_t& off, uint64_t bytes) -> uint64_t {
        off = align_up(off, 256ull);
        const uint64_t r = off;
        off += bytes;
        return r;
    };
    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;

    uint64_t off = 0;
    patch_pos_layout_.patch_w_off = bump(off, H * P * sizeof(uint16_t));
    patch_pos_layout_.patch_b_off = bump(off, H * sizeof(float));
    patch_pos_layout_.pos_w_off = bump(off, static_cast<uint64_t>(cfg_.num_position_embeddings) * H * sizeof(uint16_t));
    patch_pos_layout_.total_bytes = align_up(off, 256ull);

    off = 0;
    block_layout_.norm1_w_off = bump(off, H * sizeof(float));
    block_layout_.norm1_b_off = bump(off, H * sizeof(float));
    block_layout_.qkv_w_off = bump(off, (3ull * H) * H * sizeof(uint16_t));
    block_layout_.qkv_b_off = bump(off, (3ull * H) * sizeof(float));
    block_layout_.proj_w_off = bump(off, H * H * sizeof(uint16_t));
    block_layout_.proj_b_off = bump(off, H * sizeof(float));
    block_layout_.norm2_w_off = bump(off, H * sizeof(float));
    block_layout_.norm2_b_off = bump(off, H * sizeof(float));
    block_layout_.fc1_w_off = bump(off, I * H * sizeof(uint16_t));
    block_layout_.fc1_b_off = bump(off, I * sizeof(float));
    block_layout_.fc2_w_off = bump(off, H * I * sizeof(uint16_t));
    block_layout_.fc2_b_off = bump(off, H * sizeof(float));
    block_layout_.total_bytes = align_up(off, 256ull);

    off = 0;
    merger_layout_.norm_w_off = bump(off, H * sizeof(float));
    merger_layout_.norm_b_off = bump(off, H * sizeof(float));
    merger_layout_.fc1_w_off = bump(off, M * M * sizeof(uint16_t));
    merger_layout_.fc1_b_off = bump(off, M * sizeof(float));
    merger_layout_.fc2_w_off = bump(off, O * M * sizeof(uint16_t));
    merger_layout_.fc2_b_off = bump(off, O * sizeof(float));
    merger_layout_.total_bytes = align_up(off, 256ull);
}

Qwen4VisionEncoder::Qwen4VisionEncoder() = default;
Qwen4VisionEncoder::~Qwen4VisionEncoder() { release(); }

bool Qwen4VisionEncoder::init(const std::string& model_dir, std::string& err) {
    release();
    model_dir_ = model_dir;
    if (!load_vision_config(model_dir, cfg_, err)) return false;
    if (cfg_.has_vision) {
        compute_layouts();
        if (npu_vision_env_enabled()) {
            auto backend = std::make_unique<Qwen4NpuVisionBackend>();
            std::string nerr;
            if (backend->init(model_dir_, cfg_, nerr)) {
                std::fprintf(stderr,
                             "[extensa] npu-vision: enabled on %s (prec=%s, max_patches=%u, 0 MiB VRAM)\n",
                             backend->device_name().c_str(),
                             (backend->precision() == NpuVisionPrecision::FP16) ? "fp16" : "w8a16",
                             backend->max_patches());
                npu_ = std::move(backend);
            } else {
                std::fprintf(stderr,
                             "[extensa] npu-vision: unavailable (%s); falling back to CUDA GPU vision\n",
                             nerr.c_str());
            }
        }
    }
    return true;
}

void Qwen4VisionEncoder::release() {
    if (npu_) {
        npu_->release();
        npu_.reset();
    }
    host_patch_pos_.clear();
    host_patch_pos_.shrink_to_fit();
    host_blocks_.clear();
    host_blocks_.shrink_to_fit();
    host_merger_.clear();
    host_merger_.shrink_to_fit();
    pos_loaded_ = false;
    loaded_ = false;
}

bool Qwen4VisionEncoder::npu_available() const { return npu_ != nullptr && npu_->is_ready(); }

bool Qwen4VisionEncoder::can_encode_on_npu(const std::vector<PreprocessedImage>& images) const {
    return npu_ != nullptr && npu_->can_encode(images);
}

bool Qwen4VisionEncoder::ensure_pos_weights_loaded(std::string& err) {
    if (pos_loaded_) return true;
    if (!cfg_.has_vision) {
        err = "checkpoint has no vision_config";
        return false;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir_, err)) return false;

    auto read_bf16 = [&](const std::string& name, uint8_t* dst, uint64_t expected_elems) -> bool {
        const TensorInfo* ti = ar.find(name);
        if (!ti) { err = "missing vision tensor: " + name; return false; }
        if (static_cast<uint64_t>(ti->numel()) != expected_elems) {
            err = "vision tensor shape mismatch for " + name;
            return false;
        }
        if (ti->dtype != DType::BF16) { err = "vision tensor expected BF16 for " + name; return false; }
        return ar.read_tensor(*ti, dst, err);
    };
    auto read_f32_from_any = [&](const std::string& name, float* dst, uint64_t expected_elems) -> bool {
        const TensorInfo* ti = ar.find(name);
        if (!ti) { err = "missing vision tensor: " + name; return false; }
        if (static_cast<uint64_t>(ti->numel()) != expected_elems) {
            err = "vision tensor shape mismatch for " + name;
            return false;
        }
        if (ti->dtype == DType::F32) return ar.read_tensor(*ti, dst, err);
        if (ti->dtype == DType::BF16) {
            std::vector<uint16_t> tmp(expected_elems);
            if (!ar.read_tensor(*ti, tmp.data(), err)) return false;
            for (uint64_t i = 0; i < expected_elems; ++i) dst[i] = bf16_to_f32_host(tmp[i]);
            return true;
        }
        err = "unsupported dtype for vision 1D tensor " + name;
        return false;
    };

    const uint64_t H = cfg_.hidden_size;
    const uint64_t P = cfg_.patch_input_dim();
    host_patch_pos_.assign(patch_pos_layout_.total_bytes, 0);
    if (!read_bf16("model.visual.patch_embed.proj.weight", host_patch_pos_.data() + patch_pos_layout_.patch_w_off, H * P))
        return false;
    if (!read_f32_from_any("model.visual.patch_embed.proj.bias",
                           reinterpret_cast<float*>(host_patch_pos_.data() + patch_pos_layout_.patch_b_off), H))
        return false;
    if (!read_bf16("model.visual.pos_embed.weight", host_patch_pos_.data() + patch_pos_layout_.pos_w_off,
                   static_cast<uint64_t>(cfg_.num_position_embeddings) * H))
        return false;
    pos_loaded_ = true;
    return true;
}

bool Qwen4VisionEncoder::encode_images_npu(const std::vector<PreprocessedImage>& images,
                                           VisionEmbeddingBatch& out,
                                           NpuVisionStats* stats,
                                           std::string& err) {
    if (!npu_ || !npu_->is_ready()) {
        err = "NPU vision backend is not active";
        return false;
    }
    NpuVisionWeightProvider provider;
    provider.ensure_pos_loaded = [this](std::string& e) { return this->ensure_pos_weights_loaded(e); };
    provider.ensure_full_loaded = [this](std::string& e) { return this->ensure_weights_loaded(e); };
    provider.patch_bias_f32 = [this]() {
        return reinterpret_cast<const float*>(host_patch_pos_.data() + patch_pos_layout_.patch_b_off);
    };
    provider.pos_embed_bf16 = [this]() {
        return reinterpret_cast<const uint16_t*>(host_patch_pos_.data() + patch_pos_layout_.pos_w_off);
    };
    provider.patch_weight_bf16 = [this]() {
        return reinterpret_cast<const uint16_t*>(host_patch_pos_.data() + patch_pos_layout_.patch_w_off);
    };
    provider.block_ptrs = [this](uint32_t l) {
        const uint8_t* base = host_blocks_[l].data();
        NpuVisionWeightProvider::BlockPtrs bp{};
        bp.norm1_w = reinterpret_cast<const float*>(base + block_layout_.norm1_w_off);
        bp.norm1_b = reinterpret_cast<const float*>(base + block_layout_.norm1_b_off);
        bp.qkv_w = reinterpret_cast<const uint16_t*>(base + block_layout_.qkv_w_off);
        bp.qkv_b = reinterpret_cast<const float*>(base + block_layout_.qkv_b_off);
        bp.proj_w = reinterpret_cast<const uint16_t*>(base + block_layout_.proj_w_off);
        bp.proj_b = reinterpret_cast<const float*>(base + block_layout_.proj_b_off);
        bp.norm2_w = reinterpret_cast<const float*>(base + block_layout_.norm2_w_off);
        bp.norm2_b = reinterpret_cast<const float*>(base + block_layout_.norm2_b_off);
        bp.fc1_w = reinterpret_cast<const uint16_t*>(base + block_layout_.fc1_w_off);
        bp.fc1_b = reinterpret_cast<const float*>(base + block_layout_.fc1_b_off);
        bp.fc2_w = reinterpret_cast<const uint16_t*>(base + block_layout_.fc2_w_off);
        bp.fc2_b = reinterpret_cast<const float*>(base + block_layout_.fc2_b_off);
        return bp;
    };
    provider.merger_ptrs = [this]() {
        const uint8_t* base = host_merger_.data();
        NpuVisionWeightProvider::MergerPtrs mp{};
        mp.norm_w = reinterpret_cast<const float*>(base + merger_layout_.norm_w_off);
        mp.norm_b = reinterpret_cast<const float*>(base + merger_layout_.norm_b_off);
        mp.fc1_w = reinterpret_cast<const uint16_t*>(base + merger_layout_.fc1_w_off);
        mp.fc1_b = reinterpret_cast<const float*>(base + merger_layout_.fc1_b_off);
        mp.fc2_w = reinterpret_cast<const uint16_t*>(base + merger_layout_.fc2_w_off);
        mp.fc2_b = reinterpret_cast<const float*>(base + merger_layout_.fc2_b_off);
        return mp;
    };
    return npu_->encode_images(images, provider, out, stats, err);
}

bool Qwen4VisionEncoder::ensure_weights_loaded(std::string& err) {
    if (loaded_) return true;
    if (!cfg_.has_vision) {
        err = "checkpoint has no vision_config";
        return false;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir_, err)) return false;

    auto read_bf16 = [&](const std::string& name, uint8_t* dst, uint64_t expected_elems) -> bool {
        const TensorInfo* ti = ar.find(name);
        if (!ti) {
            err = "missing vision tensor: " + name;
            return false;
        }
        if (static_cast<uint64_t>(ti->numel()) != expected_elems) {
            err = "vision tensor shape mismatch for " + name;
            return false;
        }
        if (ti->dtype != DType::BF16) {
            err = "vision tensor expected BF16 for " + name;
            return false;
        }
        return ar.read_tensor(*ti, dst, err);
    };

    auto read_f32_from_any = [&](const std::string& name, float* dst, uint64_t expected_elems) -> bool {
        const TensorInfo* ti = ar.find(name);
        if (!ti) {
            err = "missing vision tensor: " + name;
            return false;
        }
        if (static_cast<uint64_t>(ti->numel()) != expected_elems) {
            err = "vision tensor shape mismatch for " + name;
            return false;
        }
        if (ti->dtype == DType::F32) {
            return ar.read_tensor(*ti, dst, err);
        }
        if (ti->dtype == DType::BF16) {
            std::vector<uint16_t> tmp(expected_elems);
            if (!ar.read_tensor(*ti, tmp.data(), err)) return false;
            for (uint64_t i = 0; i < expected_elems; ++i) dst[i] = bf16_to_f32_host(tmp[i]);
            return true;
        }
        err = "unsupported dtype for vision 1D tensor " + name;
        return false;
    };

    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;

    // 1. PatchEmbed + PosEmbed (reuse if already loaded by NPU warm path)
    if (!pos_loaded_) {
        host_patch_pos_.assign(patch_pos_layout_.total_bytes, 0);
        if (!read_bf16("model.visual.patch_embed.proj.weight",
                       host_patch_pos_.data() + patch_pos_layout_.patch_w_off, H * P))
            return false;
        if (!read_f32_from_any("model.visual.patch_embed.proj.bias",
                               reinterpret_cast<float*>(host_patch_pos_.data() + patch_pos_layout_.patch_b_off), H))
            return false;
        if (!read_bf16("model.visual.pos_embed.weight", host_patch_pos_.data() + patch_pos_layout_.pos_w_off,
                       static_cast<uint64_t>(cfg_.num_position_embeddings) * H))
            return false;
        pos_loaded_ = true;
    }

    // 2. 27 ViT blocks
    host_blocks_.resize(cfg_.depth);
    for (uint32_t l = 0; l < cfg_.depth; ++l) {
        const std::string pfx = "model.visual.blocks." + std::to_string(l) + ".";
        auto& slab = host_blocks_[l];
        slab.assign(block_layout_.total_bytes, 0);
        uint8_t* base = slab.data();
        if (!read_f32_from_any(pfx + "norm1.weight", reinterpret_cast<float*>(base + block_layout_.norm1_w_off), H)) return false;
        if (!read_f32_from_any(pfx + "norm1.bias", reinterpret_cast<float*>(base + block_layout_.norm1_b_off), H)) return false;
        if (!read_bf16(pfx + "attn.qkv.weight", base + block_layout_.qkv_w_off, 3ull * H * H)) return false;
        if (!read_f32_from_any(pfx + "attn.qkv.bias", reinterpret_cast<float*>(base + block_layout_.qkv_b_off), 3ull * H)) return false;
        if (!read_bf16(pfx + "attn.proj.weight", base + block_layout_.proj_w_off, H * H)) return false;
        if (!read_f32_from_any(pfx + "attn.proj.bias", reinterpret_cast<float*>(base + block_layout_.proj_b_off), H)) return false;
        if (!read_f32_from_any(pfx + "norm2.weight", reinterpret_cast<float*>(base + block_layout_.norm2_w_off), H)) return false;
        if (!read_f32_from_any(pfx + "norm2.bias", reinterpret_cast<float*>(base + block_layout_.norm2_b_off), H)) return false;
        if (!read_bf16(pfx + "mlp.linear_fc1.weight", base + block_layout_.fc1_w_off, I * H)) return false;
        if (!read_f32_from_any(pfx + "mlp.linear_fc1.bias", reinterpret_cast<float*>(base + block_layout_.fc1_b_off), I)) return false;
        if (!read_bf16(pfx + "mlp.linear_fc2.weight", base + block_layout_.fc2_w_off, H * I)) return false;
        if (!read_f32_from_any(pfx + "mlp.linear_fc2.bias", reinterpret_cast<float*>(base + block_layout_.fc2_b_off), H)) return false;
    }

    // 3. PatchMerger
    host_merger_.assign(merger_layout_.total_bytes, 0);
    {
        uint8_t* base = host_merger_.data();
        if (!read_f32_from_any("model.visual.merger.norm.weight", reinterpret_cast<float*>(base + merger_layout_.norm_w_off), H)) return false;
        if (!read_f32_from_any("model.visual.merger.norm.bias", reinterpret_cast<float*>(base + merger_layout_.norm_b_off), H)) return false;
        if (!read_bf16("model.visual.merger.linear_fc1.weight", base + merger_layout_.fc1_w_off, M * M)) return false;
        if (!read_f32_from_any("model.visual.merger.linear_fc1.bias", reinterpret_cast<float*>(base + merger_layout_.fc1_b_off), M)) return false;
        if (!read_bf16("model.visual.merger.linear_fc2.weight", base + merger_layout_.fc2_w_off, O * M)) return false;
        if (!read_f32_from_any("model.visual.merger.linear_fc2.bias", reinterpret_cast<float*>(base + merger_layout_.fc2_b_off), O)) return false;
    }

    loaded_ = true;
    return true;
}

uint64_t Qwen4VisionEncoder::estimate_workspace_bytes(uint32_t total_patches) const {
    const uint64_t N = std::max<uint64_t>(4ull, total_patches);
    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;
    const uint64_t ms2 = static_cast<uint64_t>(cfg_.spatial_merge_size) * cfg_.spatial_merge_size;
    const uint64_t N_merged = std::max<uint64_t>(1ull, N / ms2);
    const uint64_t tile_p = std::min<uint64_t>(N, 512ull);
    const uint64_t tile_m = std::min<uint64_t>(N_merged, 256ull);

    uint64_t off = 0;
    auto bump = [&](uint64_t b) { off = align_up(off, 256ull) + b; };
    const uint64_t w_a_bytes = std::max({patch_pos_layout_.total_bytes, block_layout_.total_bytes, merger_layout_.total_bytes});
    bump(w_a_bytes);                                     // w_buf_a
    bump(block_layout_.total_bytes);                     // w_buf_b (double-buffered block staging)
    bump(N * H * sizeof(float));                         // d_hidden
    bump(N * H * sizeof(float));                         // d_normed
    bump(N * 3ull * H * sizeof(float));                  // d_qkv
    bump(N * H * sizeof(float));                         // d_attn_out
    bump(std::max({tile_p * P, tile_p * I, tile_m * M}) * sizeof(float));  // d_tile_f32
    bump(tile_m * O * sizeof(float));                    // d_merger_out_f32
    bump(std::max({N * H, tile_p * P, tile_p * I, tile_m * M}) * sizeof(uint16_t));  // d_x_bf16
    bump(N * 3ull * H * sizeof(uint16_t));               // d_qkv_heads_bf16 (for Tensor Core tiled attention)
    bump(24ull << 20);                                   // d_attn_scores_scratch (S_f32 + P_bf16 + O_tile_f32)
    bump(N_merged * O * sizeof(uint16_t));               // d_out_bf16
    bump(16ull << 20);                                   // cuBLAS workspace (16 MiB)
    return align_up(off, 256ull);
}

bool Qwen4VisionEncoder::encode_images(const std::vector<PreprocessedImage>& images,
                                       VisionEmbeddingBatch& out,
                                       ops::BlasContext* blas,
                                       void* stream,
                                       void* copy_stream,
                                       uint8_t* borrowed_vram,
                                       uint64_t borrowed_vram_bytes,
                                       std::string& err) {
    out = VisionEmbeddingBatch{};
    if (images.empty()) return true;
    if (!ensure_weights_loaded(err)) return false;

    uint32_t total_patches = 0;
    uint32_t total_merged = 0;
    const uint32_t ms = cfg_.spatial_merge_size;
    for (const auto& im : images) {
        if (im.grid.h == 0 || im.grid.w == 0 || (im.grid.h % ms) != 0 || (im.grid.w % ms) != 0) {
            err = "vision image grid dimensions must be non-zero multiples of spatial_merge_size";
            return false;
        }
        const uint32_t np = im.grid.num_patches();
        if (im.patches.size() != static_cast<size_t>(np) * cfg_.patch_input_dim()) {
            err = "vision preprocessed patch buffer size mismatch";
            return false;
        }
        total_patches += np;
        total_merged += im.grid.merged_tokens(ms);
        out.grids.push_back(im.grid);
    }

    const uint64_t need_bytes = estimate_workspace_bytes(total_patches);
    VramArena transient_arena;
    uint8_t* ws_base = borrowed_vram;
    if (ws_base != nullptr) {
        if (borrowed_vram_bytes < need_bytes) {
            err = "borrowed VRAM too small for vision encoder (" + std::to_string(borrowed_vram_bytes >> 20) +
                  " MiB < " + std::to_string(need_bytes >> 20) + " MiB needed)";
            return false;
        }
    } else {
        if (!transient_arena.init(need_bytes, err)) return false;
        ws_base = transient_arena.base();
    }

    ops::BlasContext local_blas;
    ops::BlasContext* active_blas = blas;
    void* owned_stream = nullptr;
    void* active_stream = stream;
    void* owned_copy_stream = nullptr;
    void* active_copy_stream = copy_stream;

    auto cleanup = [&]() {
        std::string ignored;
        if (active_blas) (void) active_blas->set_workspace(nullptr, 0, ignored);
        if (owned_copy_stream) cuda_stream_destroy(owned_copy_stream);
        if (owned_stream) cuda_stream_destroy(owned_stream);
    };

    if (!active_stream) {
        if (!cuda_stream_create(owned_stream, err)) return false;
        active_stream = owned_stream;
    }
    if (!active_copy_stream) {
        if (!cuda_stream_create(owned_copy_stream, err)) { cleanup(); return false; }
        active_copy_stream = owned_copy_stream;
    }
    if (!active_blas) {
        if (!local_blas.init(active_stream, err)) { cleanup(); return false; }
        active_blas = &local_blas;
    }

    // Carve workspace buffers (all 256-byte aligned)
    uint64_t off = 0;
    auto alloc = [&](uint64_t b) -> uint8_t* {
        off = align_up(off, 256ull);
        uint8_t* p = ws_base + off;
        off += b;
        return p;
    };
    const uint64_t N = total_patches;
    const uint64_t H = cfg_.hidden_size;
    const uint64_t I = cfg_.intermediate_size;
    const uint64_t P = cfg_.patch_input_dim();
    const uint64_t M = cfg_.merge_hidden_size();
    const uint64_t O = cfg_.out_hidden_size;
    const uint32_t tile_p = static_cast<uint32_t>(std::min<uint64_t>(N, 512ull));
    const uint32_t tile_m = static_cast<uint32_t>(std::min<uint64_t>(total_merged, 256ull));

    const uint64_t w_a_bytes = std::max({patch_pos_layout_.total_bytes, block_layout_.total_bytes, merger_layout_.total_bytes});
    uint8_t* d_w_a = alloc(w_a_bytes);
    uint8_t* d_w_b = alloc(block_layout_.total_bytes);
    auto* d_hidden = reinterpret_cast<float*>(alloc(N * H * sizeof(float)));
    auto* d_normed = reinterpret_cast<float*>(alloc(N * H * sizeof(float)));
    auto* d_qkv = reinterpret_cast<float*>(alloc(N * 3ull * H * sizeof(float)));
    auto* d_attn_out = reinterpret_cast<float*>(alloc(N * H * sizeof(float)));
    auto* d_tile_f32 = reinterpret_cast<float*>(alloc(std::max({static_cast<uint64_t>(tile_p) * P,
                                                                 static_cast<uint64_t>(tile_p) * I,
                                                                 static_cast<uint64_t>(tile_m) * M}) * sizeof(float)));
    auto* d_merger_out = reinterpret_cast<float*>(alloc(static_cast<uint64_t>(tile_m) * O * sizeof(float)));
    auto* d_x_bf16 = reinterpret_cast<uint16_t*>(alloc(std::max({N * H, static_cast<uint64_t>(tile_p) * P,
                                                                  static_cast<uint64_t>(tile_p) * I,
                                                                  static_cast<uint64_t>(tile_m) * M}) * sizeof(uint16_t)));
    auto* d_qkv_heads_bf16 = reinterpret_cast<uint16_t*>(alloc(N * 3ull * H * sizeof(uint16_t)));
    constexpr uint64_t kAttnScratchBytes = 24ull << 20;
    uint8_t* d_attn_scratch = alloc(kAttnScratchBytes);
    auto* d_out_bf16 = reinterpret_cast<uint16_t*>(alloc(static_cast<uint64_t>(total_merged) * O * sizeof(uint16_t)));
    uint8_t* d_blas_ws = alloc(16ull << 20);
    EXTENSA_ASSERT(off <= need_bytes);

    if (!active_blas->set_workspace(d_blas_ws, 16ull << 20, err)) { cleanup(); return false; }

    // 1. PatchEmbed + Learned 2D Bilinear PosEmbed
    if (!cuda_copy_h2d_async(d_w_a, host_patch_pos_.data(), patch_pos_layout_.total_bytes, active_stream, err)) {
        cleanup(); return false;
    }
    const auto* d_patch_w = reinterpret_cast<const uint16_t*>(d_w_a + patch_pos_layout_.patch_w_off);
    const auto* d_patch_b = reinterpret_cast<const float*>(d_w_a + patch_pos_layout_.patch_b_off);
    const auto* d_pos_w = reinterpret_cast<const uint16_t*>(d_w_a + patch_pos_layout_.pos_w_off);

    uint32_t seg_off = 0;
    const uint32_t pos_side = cfg_.pos_grid_side();
    for (const auto& im : images) {
        const uint32_t np = im.grid.num_patches();
        for (uint32_t local = 0; local < np; local += tile_p) {
            const uint32_t tc = std::min<uint32_t>(tile_p, np - local);
            const float* src = im.patches.data() + static_cast<size_t>(local) * P;
            if (!cuda_copy_h2d_async(d_tile_f32, src, static_cast<uint64_t>(tc) * P * sizeof(float), active_stream, err)) {
                cleanup(); return false;
            }
            float* dst_h = d_hidden + static_cast<size_t>(seg_off + local) * H;
            if (!active_blas->gemm_bf16_batch(d_patch_w, d_tile_f32, dst_h, tc, static_cast<uint32_t>(H),
                                              static_cast<uint32_t>(P), d_x_bf16, active_stream, err)) {
                cleanup(); return false;
            }
            if (!vision_kernels::add_bias_f32(dst_h, d_patch_b, tc, static_cast<uint32_t>(H), active_stream, err)) {
                cleanup(); return false;
            }
        }
        if (!vision_kernels::add_pos_embed_bilinear(d_hidden + static_cast<size_t>(seg_off) * H, d_pos_w, pos_side,
                                                    im.grid.t, im.grid.h, im.grid.w, ms, static_cast<uint32_t>(H),
                                                    active_stream, err)) {
            cleanup(); return false;
        }
        seg_off += np;
    }

    // 2. 27 ViT Blocks with double-buffered async weight prefetching on copy_stream
    void* ev_ready[2]{nullptr, nullptr};
    void* ev_free[2]{nullptr, nullptr};
    auto destroy_events = [&]() {
        for (int i = 0; i < 2; ++i) {
            if (ev_ready[i]) cuda_event_destroy(ev_ready[i]);
            if (ev_free[i]) cuda_event_destroy(ev_free[i]);
        }
    };
    for (int i = 0; i < 2; ++i) {
        if (!cuda_event_create(ev_ready[i], err) || !cuda_event_create(ev_free[i], err)) {
            destroy_events(); cleanup(); return false;
        }
    }

    // Wait for patch/pos stage to finish reading d_w_a before staging block 0 into d_w_a
    if (!cuda_event_record(ev_free[0], active_stream, err) ||
        !cuda_stream_wait_event(active_copy_stream, ev_free[0], err)) {
        destroy_events(); cleanup(); return false;
    }
    if (cfg_.depth > 0) {
        if (!cuda_copy_h2d_async(d_w_a, host_blocks_[0].data(), block_layout_.total_bytes, active_copy_stream, err) ||
            !cuda_event_record(ev_ready[0], active_copy_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
    }

    uint8_t* w_bufs[2] = {d_w_a, d_w_b};
    for (uint32_t l = 0; l < cfg_.depth; ++l) {
        const int cur = static_cast<int>(l & 1u);
        const int nxt = cur ^ 1;
        if (!cuda_stream_wait_event(active_stream, ev_ready[cur], err)) {
            destroy_events(); cleanup(); return false;
        }
        if (l + 1u < cfg_.depth) {
            if (l > 0u) {
                if (!cuda_stream_wait_event(active_copy_stream, ev_free[nxt], err)) {
                    destroy_events(); cleanup(); return false;
                }
            }
            if (!cuda_copy_h2d_async(w_bufs[nxt], host_blocks_[l + 1u].data(), block_layout_.total_bytes,
                                     active_copy_stream, err) ||
                !cuda_event_record(ev_ready[nxt], active_copy_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
        }

        uint8_t* wb = w_bufs[cur];
        const auto* norm1_w = reinterpret_cast<const float*>(wb + block_layout_.norm1_w_off);
        const auto* norm1_b = reinterpret_cast<const float*>(wb + block_layout_.norm1_b_off);
        const auto* qkv_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.qkv_w_off);
        const auto* qkv_b = reinterpret_cast<const float*>(wb + block_layout_.qkv_b_off);
        const auto* proj_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.proj_w_off);
        const auto* proj_b = reinterpret_cast<const float*>(wb + block_layout_.proj_b_off);
        const auto* norm2_w = reinterpret_cast<const float*>(wb + block_layout_.norm2_w_off);
        const auto* norm2_b = reinterpret_cast<const float*>(wb + block_layout_.norm2_b_off);
        const auto* fc1_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.fc1_w_off);
        const auto* fc1_b = reinterpret_cast<const float*>(wb + block_layout_.fc1_b_off);
        const auto* fc2_w = reinterpret_cast<const uint16_t*>(wb + block_layout_.fc2_w_off);
        const auto* fc2_b = reinterpret_cast<const float*>(wb + block_layout_.fc2_b_off);

        // Norm1 -> QKV GEMM
        if (!vision_kernels::layernorm_f32(d_hidden, norm1_w, norm1_b, d_normed, total_patches,
                                           static_cast<uint32_t>(H), 1e-6f, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
        if (!active_blas->gemm_bf16_batch(qkv_w, d_normed, d_qkv, total_patches, static_cast<uint32_t>(3u * H),
                                          static_cast<uint32_t>(H), d_x_bf16, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }

        // Per-image 2D axial RoPE + bidirectional self-attention
        // Uses Blackwell BF16 Tensor Core tiled attention for large images (N > 256) -> ~25x faster than scalar!
        uint32_t s_off = 0;
        for (const auto& im : images) {
            const uint32_t np = im.grid.num_patches();
            float* seg_qkv = d_qkv + static_cast<size_t>(s_off) * (3u * H);
            float* seg_out = d_attn_out + static_cast<size_t>(s_off) * H;
            if (!vision_kernels::apply_rope_2d_qkv(seg_qkv, qkv_b, im.grid.t, im.grid.h, im.grid.w, ms,
                                                   cfg_.num_heads, cfg_.head_dim,
                                                   static_cast<float>(cfg_.rope_theta), active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (np <= 256u) {
                if (!vision_kernels::flash_attn_bidir_f32(seg_qkv, seg_out, np, cfg_.num_heads, cfg_.head_dim,
                                                          active_stream, err)) {
                    destroy_events(); cleanup(); return false;
                }
            } else {
                const uint32_t nh = cfg_.num_heads;
                const uint32_t hd = cfg_.head_dim;
                uint16_t* q_h_all = d_qkv_heads_bf16;
                uint16_t* k_h_all = q_h_all + static_cast<size_t>(nh) * np * hd;
                uint16_t* v_ht_all = k_h_all + static_cast<size_t>(nh) * np * hd;
                if (!vision_kernels::pack_qkv_heads_bf16(seg_qkv, q_h_all, k_h_all, v_ht_all, np, nh, hd,
                                                         active_stream, err)) {
                    destroy_events(); cleanup(); return false;
                }
                // Carve S_f32 [bq, np], P_bf16 [bq, np], O_tile_f32 [bq, hd] inside kAttnScratchBytes (24 MiB)
                const uint64_t bytes_per_q = static_cast<uint64_t>(np) * 6ull + static_cast<uint64_t>(hd) * 4ull + 64ull;
                const uint32_t max_bq = static_cast<uint32_t>(std::clamp<uint64_t>(
                    (kAttnScratchBytes - 1024ull) / std::max<uint64_t>(1ull, bytes_per_q), 16ull, 512ull));
                const uint32_t bq_tile = std::min<uint32_t>(np, max_bq);
                const uint64_t s_bytes = align_up(static_cast<uint64_t>(bq_tile) * np * sizeof(float), 256ull);
                const uint64_t p_bytes = align_up(static_cast<uint64_t>(bq_tile) * np * sizeof(uint16_t), 256ull);
                auto* d_s_f32 = reinterpret_cast<float*>(d_attn_scratch);
                auto* d_p_bf16 = reinterpret_cast<uint16_t*>(d_attn_scratch + s_bytes);
                auto* d_o_tile = reinterpret_cast<float*>(d_attn_scratch + s_bytes + p_bytes);

                for (uint32_t h = 0; h < nh; ++h) {
                    const uint16_t* q_h = q_h_all + static_cast<size_t>(h) * np * hd;
                    const uint16_t* k_h = k_h_all + static_cast<size_t>(h) * np * hd;
                    const uint16_t* v_ht = v_ht_all + static_cast<size_t>(h) * hd * np;
                    for (uint32_t q0 = 0; q0 < np; q0 += bq_tile) {
                        const uint32_t bq = std::min<uint32_t>(bq_tile, np - q0);
                        // S_f32[bq, np] = Q_h[q0..q0+bq, hd] @ K_h[np, hd]^T
                        if (!active_blas->gemm_bf16_raw(k_h, q_h + static_cast<size_t>(q0) * hd, d_s_f32,
                                                        bq, np, hd, active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                        if (!vision_kernels::softmax_rows_f32_to_bf16(d_s_f32, d_p_bf16, bq, np, active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                        // O_tile[bq, hd] = P_bf16[bq, np] @ (V_ht[hd, np])^T
                        if (!active_blas->gemm_bf16_raw(v_ht, d_p_bf16, d_o_tile, bq, hd, np, active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                        if (!vision_kernels::scatter_head_out_f32(d_o_tile, seg_out, q0, bq, h, nh, hd,
                                                                  active_stream, err)) {
                            destroy_events(); cleanup(); return false;
                        }
                    }
                }
            }
            s_off += np;
        }

        // Output proj + residual
        if (!active_blas->gemm_bf16_batch(proj_w, d_attn_out, d_normed, total_patches, static_cast<uint32_t>(H),
                                          static_cast<uint32_t>(H), d_x_bf16, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
        if (!vision_kernels::residual_add_bias_f32(d_hidden, d_normed, proj_b, total_patches,
                                                   static_cast<uint32_t>(H), active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }

        // Norm2 + tiled MLP (gelu_pytorch_tanh) + residual
        if (!vision_kernels::layernorm_f32(d_hidden, norm2_w, norm2_b, d_normed, total_patches,
                                           static_cast<uint32_t>(H), 1e-6f, active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
        for (uint32_t off_p = 0; off_p < total_patches; off_p += tile_p) {
            const uint32_t tc = std::min<uint32_t>(tile_p, total_patches - off_p);
            if (!active_blas->gemm_bf16_batch(fc1_w, d_normed + static_cast<size_t>(off_p) * H, d_tile_f32, tc,
                                              static_cast<uint32_t>(I), static_cast<uint32_t>(H), d_x_bf16,
                                              active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (!vision_kernels::bias_gelu_tanh_f32(d_tile_f32, fc1_b, tc, static_cast<uint32_t>(I), active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (!active_blas->gemm_bf16_batch(fc2_w, d_tile_f32, d_attn_out + static_cast<size_t>(off_p) * H, tc,
                                              static_cast<uint32_t>(H), static_cast<uint32_t>(I), d_x_bf16,
                                              active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
            if (!vision_kernels::residual_add_bias_f32(d_hidden + static_cast<size_t>(off_p) * H,
                                                       d_attn_out + static_cast<size_t>(off_p) * H, fc2_b, tc,
                                                       static_cast<uint32_t>(H), active_stream, err)) {
                destroy_events(); cleanup(); return false;
            }
        }

        if (!cuda_event_record(ev_free[cur], active_stream, err)) {
            destroy_events(); cleanup(); return false;
        }
    }
    destroy_events();

    // 3. PatchMerger (pre-shuffle LayerNorm -> 2x2 concat [N_merged, 4608] -> fc1 + exact GELU -> fc2 -> BF16)
    if (!cuda_stream_sync(active_copy_stream, err)) { cleanup(); return false; }
    if (!cuda_copy_h2d_async(d_w_a, host_merger_.data(), merger_layout_.total_bytes, active_stream, err)) {
        cleanup(); return false;
    }
    const auto* m_norm_w = reinterpret_cast<const float*>(d_w_a + merger_layout_.norm_w_off);
    const auto* m_norm_b = reinterpret_cast<const float*>(d_w_a + merger_layout_.norm_b_off);
    const auto* m_fc1_w = reinterpret_cast<const uint16_t*>(d_w_a + merger_layout_.fc1_w_off);
    const auto* m_fc1_b = reinterpret_cast<const float*>(d_w_a + merger_layout_.fc1_b_off);
    const auto* m_fc2_w = reinterpret_cast<const uint16_t*>(d_w_a + merger_layout_.fc2_w_off);
    const auto* m_fc2_b = reinterpret_cast<const float*>(d_w_a + merger_layout_.fc2_b_off);

    if (!vision_kernels::layernorm_f32(d_hidden, m_norm_w, m_norm_b, d_normed, total_patches,
                                       static_cast<uint32_t>(H), 1e-6f, active_stream, err)) {
        cleanup(); return false;
    }
    for (uint32_t off_m = 0; off_m < total_merged; off_m += tile_m) {
        const uint32_t tm = std::min<uint32_t>(tile_m, total_merged - off_m);
        if (!active_blas->gemm_bf16_batch(m_fc1_w, d_normed + static_cast<size_t>(off_m) * M, d_tile_f32, tm,
                                          static_cast<uint32_t>(M), static_cast<uint32_t>(M), d_x_bf16,
                                          active_stream, err)) {
            cleanup(); return false;
        }
        if (!vision_kernels::bias_gelu_exact_f32(d_tile_f32, m_fc1_b, tm, static_cast<uint32_t>(M), active_stream, err)) {
            cleanup(); return false;
        }
        if (!active_blas->gemm_bf16_batch(m_fc2_w, d_tile_f32, d_merger_out, tm, static_cast<uint32_t>(O),
                                          static_cast<uint32_t>(M), d_x_bf16, active_stream, err)) {
            cleanup(); return false;
        }
        if (!vision_kernels::add_bias_f32_to_bf16(d_merger_out, m_fc2_b,
                                                  d_out_bf16 + static_cast<size_t>(off_m) * O, tm,
                                                  static_cast<uint32_t>(O), active_stream, err)) {
            cleanup(); return false;
        }
    }

    out.total_tokens = total_merged;
    out.embeddings_bf16.resize(static_cast<size_t>(total_merged) * O);
    if (!cuda_copy_d2h_async(out.embeddings_bf16.data(), d_out_bf16,
                             static_cast<uint64_t>(total_merged) * O * sizeof(uint16_t), active_stream, err)) {
        cleanup(); return false;
    }
    if (!cuda_stream_sync(active_stream, err)) {
        cleanup(); return false;
    }
    cleanup();
    return true;
}

#endif  // EXTENSA_NO_CUDA

}  // namespace extensa::models::qwen4_moe
