#include "extensa/models/mistral5/weights.hpp"

#include "extensa/core/assert.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>

namespace extensa::models::mistral5 {

namespace {

constexpr float kE4M3Max = 448.0f;
constexpr uint64_t kPageBytes = 4096;
// Bump when expert_slot_layout() changes so old store files are rebuilt. High half-word tags the model.
constexpr uint32_t kExpertStoreLayoutVersion = 0x4D350001u;
constexpr size_t kMaxReportedProblems = 16;

struct ExpertPart {
    const char* suffix;
    uint32_t rows;
    uint32_t cols;
    uint64_t dst_off;
    uint64_t nbytes;
};

std::vector<ExpertPart> expert_parts(const Mistral5Config& cfg) {
    const ExpertSlotLayout l = cfg.expert_slot_layout();
    const uint32_t hidden = cfg.moe.expert_hidden_dim;
    const uint32_t latent = cfg.moe.expert_latent_dim;
    return {
        {".w1.weight", hidden, latent / 2, l.w1_data_off, l.w1_data_bytes},
        {".w1.weight_scale", hidden, latent / 32, l.w1_scale_off, l.w1_scale_bytes},
        {".w2.weight", latent, hidden / 2, l.w2_data_off, l.w2_data_bytes},
        {".w2.weight_scale", latent, hidden / 32, l.w2_scale_off, l.w2_scale_bytes},
    };
}

// "layers.N.experts." of every MoE layer in slot order, then the MTP layers.
std::vector<std::string> expert_prefixes(const Mistral5Config& cfg, bool include_mtp) {
    std::vector<std::string> out;
    for (const auto& b : cfg.blocks) {
        if (b.ffn == FfnKind::Moe) out.push_back("layers." + std::to_string(b.ffn_checkpoint_index) + ".experts.");
    }
    if (include_mtp && cfg.mtp.is_moe) {
        for (uint32_t i = 0; i < cfg.mtp.n_layers; ++i) out.push_back("mtp_layers." + std::to_string(i) + ".experts.");
    }
    return out;
}

bool shape_matches(const TensorInfo& t, DType dtype, uint32_t rows, uint32_t cols) {
    if (t.dtype != dtype || t.shape.size() != (cols == 0 ? 1u : 2u) || t.shape[0] != static_cast<int64_t>(rows)) return false;
    if (cols != 0 && t.shape[1] != static_cast<int64_t>(cols)) return false;
    return t.nbytes == static_cast<uint64_t>(rows) * (cols == 0 ? 1u : cols) * dtype_bytes(dtype);
}

std::string describe(const TensorInfo& t) {
    std::string s = t.name + " " + dtype_name(t.dtype) + " [";
    for (size_t i = 0; i < t.shape.size(); ++i) s += (i ? ", " : "") + std::to_string(t.shape[i]);
    return s + "]";
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

bool is_vision_tensor(std::string_view name) {
    for (std::string_view p : {"vision_encoder.", "vision_language_adapter.", "patch_merger.", "pre_mm_projector_norm."}) {
        if (name.starts_with(p)) return true;
    }
    return false;
}

bool is_relu2_down_proj_tensor(std::string_view name) {
    return name.ends_with("shared_experts.w2.weight") || name.ends_with("ffn.ffn.w2.weight");
}

bool m5_sparse_down_enabled() {
    const char* env = std::getenv("EXTENSA_M5_SPARSE_W2");
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
}

void CheckpointKeyMap::add(std::string name, TensorClass cls, DType dtype, uint32_t rows, uint32_t cols) {
    const uint32_t id = static_cast<uint32_t>(entries_.size());
    const bool inserted = entries_.try_emplace(std::move(name), Entry{cls, dtype, rows, cols, id}).second;
    EXTENSA_ASSERT_MSG(inserted, "duplicate name in the expected tensor list");
}

CheckpointKeyMap::CheckpointKeyMap(const Mistral5Config& cfg) {
    const auto dense = dense_tensor_specs(cfg);
    const auto parts = expert_parts(cfg);
    const auto main_prefixes = expert_prefixes(cfg, /*include_mtp=*/false);
    const auto all_prefixes = expert_prefixes(cfg, /*include_mtp=*/true);
    entries_.reserve(2 * dense.size() + all_prefixes.size() * cfg.moe.num_experts * parts.size());
    for (const auto& t : dense) {
        add(t.name, t.mtp ? TensorClass::Mtp : TensorClass::Dense, t.dtype, t.rows, t.cols);
        if (t.has_qscale) add(qscale_name(t.name), t.mtp ? TensorClass::Mtp : TensorClass::QScale, DType::F32, t.rows, t.cols / 32);
    }
    for (size_t l = 0; l < all_prefixes.size(); ++l) {
        const TensorClass cls = l < main_prefixes.size() ? TensorClass::MxFp4Expert : TensorClass::Mtp;
        for (uint32_t e = 0; e < cfg.moe.num_experts; ++e) {
            const std::string base = all_prefixes[l] + std::to_string(e);
            for (const auto& p : parts) add(base + p.suffix, cls, DType::U8, p.rows, p.cols);
        }
    }
}

const CheckpointKeyMap::Entry* CheckpointKeyMap::find(std::string_view name) const {
    const auto it = entries_.find(std::string(name));
    return it == entries_.end() ? nullptr : &it->second;
}

TensorClass CheckpointKeyMap::classify(std::string_view name) const {
    if (const Entry* e = find(name)) return e->cls;
    return is_vision_tensor(name) ? TensorClass::Vision : TensorClass::Unmapped;
}

CheckpointInventory validate_checkpoint_tensors(std::span<const TensorInfo> tensors, const Mistral5Config& cfg) {
    // Fast zero-churn validator: dense + qscale (~1,200 entries) use a small map, while the
    // ~59,392 routed MXFP4 expert tensors are matched in O(1) via prefix + integer index without
    // heap-allocating 60,860 std::string keys on every startup!
    const auto dense = dense_tensor_specs(cfg);
    const auto parts = expert_parts(cfg);
    const auto main_prefixes = expert_prefixes(cfg, /*include_mtp=*/false);
    const auto all_prefixes = expert_prefixes(cfg, /*include_mtp=*/true);

    struct DenseEntry {
        size_t id;
        TensorClass cls;
        DType dtype;
        uint32_t rows;
        uint32_t cols;
    };
    std::vector<std::string> dense_names;
    std::vector<DenseEntry> dense_entries;
    dense_names.reserve(2 * dense.size());
    dense_entries.reserve(2 * dense.size());
    for (const auto& t : dense) {
        dense_names.push_back(t.name);
        dense_entries.push_back(DenseEntry{dense_entries.size(), t.mtp ? TensorClass::Mtp : TensorClass::Dense,
                                           t.dtype, t.rows, t.cols});
        if (t.has_qscale) {
            dense_names.push_back(qscale_name(t.name));
            dense_entries.push_back(DenseEntry{dense_entries.size(), t.mtp ? TensorClass::Mtp : TensorClass::QScale,
                                               DType::F32, t.rows, t.cols / 32});
        }
    }
    std::unordered_map<std::string_view, size_t> dense_idx;
    dense_idx.reserve(dense_names.size() * 2);
    for (size_t i = 0; i < dense_names.size(); ++i) dense_idx.emplace(dense_names[i], i);

    const size_t num_dense = dense_entries.size();
    const uint32_t E = cfg.moe.num_experts;
    const size_t num_parts = parts.size();
    const size_t num_exp_slots = all_prefixes.size() * static_cast<size_t>(E) * num_parts;
    std::vector<bool> seen(num_dense + num_exp_slots, false);

    // Parse an expert key of the form `<prefix><expert_idx><suffix>` in O(1) with 0 allocations.
    auto match_expert = [&](std::string_view name, size_t& out_id, TensorClass& out_cls,
                            const ExpertPart*& out_part) -> bool {
        const size_t pos = name.find(".experts.");
        if (pos == std::string_view::npos) return false;
        const size_t pfx_len = pos + 9u;  // strlen(".experts.")
        const std::string_view pfx = name.substr(0, pfx_len);
        size_t l_idx = all_prefixes.size();
        for (size_t l = 0; l < all_prefixes.size(); ++l) {
            if (all_prefixes[l] == pfx) {
                l_idx = l;
                break;
            }
        }
        if (l_idx >= all_prefixes.size()) return false;
        const std::string_view tail = name.substr(pfx_len);
        const size_t dot = tail.find('.');
        if (dot == std::string_view::npos || dot == 0u || dot > 7u) return false;
        if (dot > 1u && tail[0] == '0') return false;
        uint32_t e = 0u;
        for (size_t k = 0; k < dot; ++k) {
            const char c = tail[k];
            if (c < '0' || c > '9') return false;
            e = e * 10u + static_cast<uint32_t>(c - '0');
        }
        if (e >= E) return false;
        const std::string_view suf = tail.substr(dot);
        for (size_t pi = 0; pi < num_parts; ++pi) {
            if (suf == parts[pi].suffix) {
                out_id = num_dense + (l_idx * static_cast<size_t>(E) + e) * num_parts + pi;
                out_cls = (l_idx < main_prefixes.size()) ? TensorClass::MxFp4Expert : TensorClass::Mtp;
                out_part = &parts[pi];
                return true;
            }
        }
        return false;
    };

    CheckpointInventory inv;
    inv.total = tensors.size();
    const auto problem = [&](std::string what) {
        if (inv.problems.size() < kMaxReportedProblems) inv.problems.push_back(std::move(what));
    };
    for (const auto& t : tensors) {
        size_t id = 0u;
        TensorClass cls = TensorClass::Unmapped;
        DType dtype = DType::UNKNOWN;
        uint32_t rows = 0u, cols = 0u;
        bool matched = false;
        if (const auto it = dense_idx.find(t.name); it != dense_idx.end()) {
            const auto& de = dense_entries[it->second];
            id = de.id;
            cls = de.cls;
            dtype = de.dtype;
            rows = de.rows;
            cols = de.cols;
            matched = true;
        } else {
            const ExpertPart* ep = nullptr;
            if (match_expert(t.name, id, cls, ep)) {
                dtype = DType::U8;
                rows = ep->rows;
                cols = ep->cols;
                matched = true;
            }
        }
        if (!matched) {
            if (is_vision_tensor(t.name)) {
                ++inv.vision;
                inv.vision_bytes += t.nbytes;
            } else {
                ++inv.unmapped;
                problem("unmapped: " + describe(t));
            }
            continue;
        }
        if (seen[id] || !shape_matches(t, dtype, rows, cols)) {
            ++inv.unmapped;
            problem((seen[id] ? "duplicate: " : "wrong dtype or shape: ") + describe(t));
            seen[id] = true;
            continue;
        }
        seen[id] = true;
        inv.text_bytes += t.nbytes;
        switch (cls) {
            case TensorClass::Dense: ++inv.dense; break;
            case TensorClass::QScale: ++inv.qscale; break;
            case TensorClass::MxFp4Expert: ++inv.mxfp4_expert; break;
            case TensorClass::Mtp:
                ++inv.mtp;
                inv.mtp_expert += dtype == DType::U8;
                inv.mtp_qscale += t.name.ends_with(".qscale_weight");
                break;
            case TensorClass::Vision:
            case TensorClass::Unmapped: EXTENSA_ASSERT_MSG(false, "key map holds text tensors only");
        }
    }
    for (size_t i = 0; i < num_dense; ++i) {
        if (!seen[i]) {
            ++inv.missing;
            problem("missing: " + dense_names[i]);
        }
    }
    for (size_t l = 0; l < all_prefixes.size(); ++l) {
        for (uint32_t e = 0; e < E; ++e) {
            for (size_t pi = 0; pi < num_parts; ++pi) {
                const size_t id = num_dense + (l * static_cast<size_t>(E) + e) * num_parts + pi;
                if (!seen[id]) {
                    ++inv.missing;
                    if (inv.problems.size() < kMaxReportedProblems) {
                        problem("missing: " + all_prefixes[l] + std::to_string(e) + parts[pi].suffix);
                    }
                }
            }
        }
    }
    return inv;
}

CheckpointInventory validate_checkpoint_tensors(const SafeTensorsArchive& ar, const Mistral5Config& cfg) {
    return validate_checkpoint_tensors(std::span<const TensorInfo>(ar.tensors()), cfg);
}

// ---------------------------------------------------------------------------------------------------------------

bool build_weight_map(const SafeTensorsArchive& ar, const Mistral5Config& cfg, WeightMap& out, std::string& err) {
    err.clear();
    WeightMap m;
    const auto specs = dense_tensor_specs(cfg);
    std::unordered_map<std::string_view, const DenseTensorSpec*> by_name;
    by_name.reserve(specs.size());
    size_t expected = 0;
    for (const auto& s : specs) {
        by_name.emplace(s.name, &s);
        expected += s.has_qscale ? 2 : 1;
    }

    std::string prefix;
    const auto fetch = [&](const std::string& name, DType dt, uint32_t rows, uint32_t cols) -> const TensorInfo* {
        const TensorInfo* t = ar.find(name);
        if (t == nullptr || !shape_matches(*t, dt, rows, cols)) {
            if (err.empty()) err = (t == nullptr ? "missing tensor " + name : "wrong dtype or shape: " + describe(*t));
            return nullptr;
        }
        ++m.num_tensors;
        return t;
    };
    const auto spec_of = [&](const std::string& name) -> const DenseTensorSpec& {
        const auto it = by_name.find(name);
        EXTENSA_ASSERT_MSG(it != by_name.end(), "weight map asks for a tensor outside dense_tensor_specs()");
        return *it->second;
    };
    const auto one = [&](const char* suffix) {
        const DenseTensorSpec& s = spec_of(prefix + suffix);
        return fetch(s.name, s.dtype, s.rows, s.cols);
    };
    const auto mat = [&](const char* suffix) {
        const DenseTensorSpec& s = spec_of(prefix + suffix);
        DenseRef r;
        r.weight = fetch(s.name, s.dtype, s.rows, s.cols);
        if (s.has_qscale) r.qscale = fetch(qscale_name(s.name), DType::F32, s.rows, s.cols / 32);
        return r;
    };
    const auto connection = [&](const std::string& which) {
        ConnectionRefs c;
        c.read_logit = one((which + ".reader.read_logit").c_str());
        c.write_logit = one((which + ".writer.write_logit").c_str());
        c.retention_logit = one((which + ".writer.discount.retention_logit").c_str());
        return c;
    };
    const auto dsa = [&] {
        DsaRefs d;
        d.wq = mat("attention.wq.weight");
        d.wk = mat("attention.wk.weight");
        d.wv = mat("attention.wv.weight");
        d.wo = mat("attention.wo.weight");
        d.idx_wq_b = mat("attention.indexer.wq_b.weight");
        d.idx_wk = mat("attention.indexer.wk.weight");
        d.idx_weights_proj = one("attention.indexer.weights_proj.weight");
        d.idx_q_norm_weight = one("attention.indexer.q_input_norm.weight");
        d.idx_q_norm_bias = one("attention.indexer.q_input_norm.bias");
        d.idx_k_norm_weight = one("attention.indexer.k_norm.weight");
        d.idx_k_norm_bias = one("attention.indexer.k_norm.bias");
        return d;
    };
    const auto moe = [&] {
        MoeRefs r;
        r.gate = mat("gate.weight");
        r.router_biases = one("router_biases");
        r.down_proj = mat("routed_expert_down_proj.weight");
        r.up_proj = mat("routed_expert_up_proj.weight");
        r.routed_expert_norm = one("routed_expert_norm.weight");
        r.shared_w1 = mat("shared_experts.w1.weight");
        r.shared_w2 = mat("shared_experts.w2.weight");
        return r;
    };

    m.tok_embeddings = one("tok_embeddings.weight");
    m.final_norm = one("norm.weight");
    m.lm_head = mat("output.weight");
    m.readout_logit = one("wide_residual_readout.read_logit");
    for (const auto& b : cfg.blocks) {
        BlockRefs r;
        prefix = "layers." + std::to_string(b.mixer_checkpoint_index) + ".";
        r.mixer_norm = one("attention_norm.weight");
        r.mixer_connection = connection("attention_connection");
        if (b.mixer == SublayerKind::Gdp) {
            r.gdp.wq = mat("attention.wq.weight");
            r.gdp.wk = mat("attention.wk.weight");
            r.gdp.wv = mat("attention.wv.weight");
            r.gdp.wo_gate = mat("attention.wo_gate.weight");
            r.gdp.wo = mat("attention.wo.weight");
            r.gdp.w_decay = one("attention.w_decay.weight");
            r.gdp.w_beta = one("attention.w_beta.weight");
            r.gdp.q_conv1d = one("attention.q_conv1d.weight");
            r.gdp.k_conv1d = one("attention.k_conv1d.weight");
            r.gdp.v_conv1d = one("attention.v_conv1d.weight");
            r.gdp.o_norm = one("attention.o_norm.weight");
            r.gdp.a_log = one("attention.decay.A_log");
            r.gdp.dt_bias = one("attention.decay.dt_bias");
        } else {
            r.dsa = dsa();
        }
        if (b.ffn != FfnKind::None) {
            prefix = "layers." + std::to_string(b.ffn_checkpoint_index) + ".";
            r.ffn_norm = one("ffn_norm.weight");
            r.ffn_connection = connection("ffn_connection");
            if (b.ffn == FfnKind::Dense) {
                r.dense_w1 = mat("ffn.ffn.w1.weight");
                r.dense_w2 = mat("ffn.ffn.w2.weight");
            } else {
                r.moe = moe();
                r.moe.shortcut_pre_norm = one("shortcut_moe_pre_norm.weight");
                r.moe.shortcut_read_logit = one("shortcut_moe_reader.read_logit");
            }
        }
        m.blocks.push_back(r);
    }
    for (uint32_t i = 0; i < cfg.mtp.n_layers; ++i) {
        MtpLayerRefs r;
        prefix = "mtp_layers." + std::to_string(i) + ".";
        r.attention_norm = one("attention_norm.weight");
        r.ffn_norm = one("ffn_norm.weight");
        r.dsa = dsa();
        r.moe = moe();
        if (cfg.mtp.shortcut_moe) r.moe.shortcut_pre_norm = one("shortcut_moe_pre_norm.weight");
        m.mtp_layers.push_back(r);
    }
    if (cfg.mtp.n_layers > 0) {
        prefix.clear();
        m.mtp_linear = mat("mtp_linear.weight");
        m.mtp_norm = one("mtp_norm.weight");
        m.mtp_norm_e = one("mtp_norm_e.weight");
        m.mtp_norm_h = one("mtp_norm_h.weight");
    }
    if (!err.empty()) return false;
    EXTENSA_ASSERT_MSG(m.num_tensors == expected, "weight map does not cover dense_tensor_specs()");
    out = std::move(m);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------

float bf16_to_f32(uint16_t bits) { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

void bf16_to_f32(std::span<const uint16_t> src, std::span<float> dst) {
    EXTENSA_ASSERT(src.size() == dst.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = bf16_to_f32(src[i]);
}

uint8_t f32_to_e4m3(float v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return sign | 0x7Fu;  // NaN
    const float a = std::bit_cast<float>(mag);
    if (a >= kE4M3Max) return sign | 0x7Eu;
    if (a < 0.015625f) {
        // Subnormals are multiples of 2^-9; rounding up to 8 yields the smallest normal, 0x08.
        return sign | static_cast<uint8_t>(std::nearbyint(a * 512.0f));
    }
    const uint32_t rounded = (mag + 0x7FFFFu + ((mag >> 20) & 1u)) >> 20;  // 3 mantissa bits, ties to even
    return sign | static_cast<uint8_t>(rounded - ((127u - 7u) << 3));
}

float e4m3_to_f32(uint8_t bits) {
    const uint32_t mag = bits & 0x7Fu;
    float a = 0.0f;
    if (mag == 0x7Fu) a = std::bit_cast<float>(0x7FC00000u);
    else if (mag < 8u) a = static_cast<float>(mag) / 512.0f;
    else a = std::bit_cast<float>((mag << 20) + ((127u - 7u) << 23));
    return (bits & 0x80u) != 0 ? -a : a;
}

float ue8m0_to_f32(uint8_t e) { return std::ldexp(1.0f, static_cast<int>(e) - 127); }

bool convert_checkpoint_mxfp8(std::span<const uint16_t> bf16, std::span<const float> qscale, uint32_t rows, uint32_t cols,
                              uint8_t* dst_e4m3, uint8_t* dst_ue8m0, std::string& err) {
    const uint64_t n = static_cast<uint64_t>(rows) * cols;
    if (cols == 0 || cols % 32 != 0 || bf16.size() != n || qscale.size() != n / 32) {
        err = "convert_checkpoint_mxfp8: shape mismatch";
        return false;
    }
    for (uint64_t blk = 0; blk < n / 32; ++blk) {
        const uint32_t sb = std::bit_cast<uint32_t>(qscale[blk]);
        const uint32_t e = (sb >> 23) & 0xFFu;
        if ((sb & 0x807FFFFFu) != 0 || e == 0 || e == 255) {
            err = "qscale_weight block " + std::to_string(blk) + " is not a positive normal power of two";
            return false;
        }
        dst_ue8m0[blk] = static_cast<uint8_t>(e);
        for (uint64_t i = blk * 32; i < blk * 32 + 32; ++i) {
            // Division by a power of two is exact; f32_to_e4m3 saturates at +-448.
            dst_e4m3[i] = f32_to_e4m3(bf16_to_f32(bf16[i]) / qscale[blk]);
        }
    }
    return true;
}

bool quantize_bf16_to_mxfp8_block32_host(std::span<const uint16_t> bf16, uint32_t rows, uint32_t cols,
                                         uint8_t* dst_e4m3, uint8_t* dst_ue8m0, std::string& err) {
    const uint64_t n = static_cast<uint64_t>(rows) * cols;
    if (cols == 0 || cols % 32 != 0 || bf16.size() != n) {
        err = "quantize_bf16_to_mxfp8_block32_host: shape mismatch";
        return false;
    }
    for (uint64_t blk = 0; blk < n / 32; ++blk) {
        const uint16_t* w = bf16.data() + blk * 32;
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(bf16_to_f32(w[i])));
        if (!(amax > 0.0f)) {
            dst_ue8m0[blk] = 127;
            std::memset(dst_e4m3 + blk * 32, 0, 32);
            continue;
        }
        // Smallest power of two >= amax / 448, clamped like the GPU kernel.
        const float ratio = std::fmax(amax * (1.0f / kE4M3Max), 1e-30f);
        const uint32_t e = std::clamp((std::bit_cast<uint32_t>(ratio) + 0x007FFFFFu) >> 23, 1u, 253u);
        const float inv = std::bit_cast<float>((254u - e) << 23);
        dst_ue8m0[blk] = static_cast<uint8_t>(e);
        for (uint32_t i = 0; i < 32; ++i) dst_e4m3[blk * 32 + i] = f32_to_e4m3(bf16_to_f32(w[i]) * inv);
    }
    return true;
}

void head_to_update_major(const uint16_t* src, uint16_t* dst, uint32_t heads, uint32_t updates, uint32_t d, uint32_t cols) {
    const uint64_t chunk = static_cast<uint64_t>(d) * cols;
    for (uint64_t h = 0; h < heads; ++h) {
        for (uint64_t j = 0; j < updates; ++j) {
            std::memcpy(dst + (j * heads + h) * chunk, src + (h * updates + j) * chunk, chunk * sizeof(uint16_t));
        }
    }
}

GdpPackedLayout gdp_packed_layout(const GdpConfig& g) {
    GdpPackedLayout l;
    l.k_row = l.q_row + g.q_rows();
    l.v_row = l.k_row + g.k_rows();
    l.gate_row = l.v_row + g.v_rows();
    l.wqkv_gate_rows = l.gate_row + g.o_rows();
    l.beta_row = l.decay_row + g.n_qk_heads;
    l.decay_beta_rows = l.beta_row + g.beta_rows();
    l.conv_k_row = l.conv_q_row + g.q_rows();
    l.conv_v_row = l.conv_k_row + g.k_rows();
    l.conv_rows = l.conv_v_row + g.v_rows();
    return l;
}

// ---------------------------------------------------------------------------------------------------------------

bool load_bf16_tensor(const SafeTensorsArchive& ar, const TensorInfo& t, std::vector<uint16_t>& out, std::string& err,
                      const PreloadedTensorMap* preloaded) {
    if (t.dtype != DType::BF16) {
        err = "expected BF16: " + describe(t);
        return false;
    }
    out.resize(t.nbytes / sizeof(uint16_t));
    if (preloaded != nullptr) {
        if (const auto it = preloaded->find(&t); it != preloaded->end() && it->second != nullptr) {
            std::memcpy(out.data(), it->second, t.nbytes);
            return true;
        }
    }
    return ar.read_tensor(t, out.data(), err);
}

bool load_f32_tensor(const SafeTensorsArchive& ar, const TensorInfo& t, std::vector<float>& out, std::string& err,
                     const PreloadedTensorMap* preloaded) {
    if (t.dtype == DType::F32) {
        out.resize(t.nbytes / sizeof(float));
        if (preloaded != nullptr) {
            if (const auto it = preloaded->find(&t); it != preloaded->end() && it->second != nullptr) {
                std::memcpy(out.data(), it->second, t.nbytes);
                return true;
            }
        }
        return ar.read_tensor(t, out.data(), err);
    }
    std::vector<uint16_t> raw;
    if (!load_bf16_tensor(ar, t, raw, err, preloaded)) return false;
    out.resize(raw.size());
    bf16_to_f32(raw, out);
    return true;
}

namespace {

// Turns out.bf16 into out.format, or leaves it for the GPU. `qscale` is empty for BF16-only layers.
bool finish_dense(HostDenseMatrix& m, std::span<const float> qscale, DynamicQuantSite site, std::string& err) {
    m.needs_gpu_quant = false;
    if (m.format == DenseFormat::Bf16) return true;
    const bool always_gpu = (m.format == DenseFormat::Q6Block1024 ||
                             m.format == DenseFormat::Q6Block256 ||
                             m.format == DenseFormat::Nvfp4 ||
                             m.format == DenseFormat::Rht128Nvfp4);
    if (always_gpu || (qscale.empty() && site == DynamicQuantSite::Gpu)) {
        m.needs_gpu_quant = true;
        return true;
    }
    m.e4m3.resize(m.bf16.size());
    m.ue8m0.resize(m.bf16.size() / 32);
    const bool ok = qscale.empty()
        ? quantize_bf16_to_mxfp8_block32_host(m.bf16, m.rows, m.cols, m.e4m3.data(), m.ue8m0.data(), err)
        : convert_checkpoint_mxfp8(m.bf16, qscale, m.rows, m.cols, m.e4m3.data(), m.ue8m0.data(), err);
    m.bf16 = {};
    return ok;
}

}  // namespace

bool load_dense_matrix(const SafeTensorsArchive& ar, const DenseRef& ref, DenseRole role, DenseQuantMode mode,
                       DynamicQuantSite site, HostDenseMatrix& out, std::string& err,
                       const PreloadedTensorMap* preloaded) {
    EXTENSA_ASSERT(ref.weight != nullptr && ref.weight->shape.size() == 2);
    EXTENSA_ASSERT(role != DenseRole::CastF32);
    out = HostDenseMatrix{};
    out.rows = static_cast<uint32_t>(ref.weight->shape[0]);
    out.cols = static_cast<uint32_t>(ref.weight->shape[1]);
    out.format = select_dense_format(mode, ref.weight->name, role, out.cols, ref.qscale != nullptr);
    if (!load_bf16_tensor(ar, *ref.weight, out.bf16, err, preloaded)) return false;
    std::vector<float> qscale;
    if (out.format == DenseFormat::MxFp8 && ref.qscale != nullptr &&
        !load_f32_tensor(ar, *ref.qscale, qscale, err, preloaded)) {
        return false;
    }
    if (!finish_dense(out, qscale, site, err)) {
        err = ref.weight->name + ": " + err;
        return false;
    }
    return true;
}

bool load_gdp_host(const SafeTensorsArchive& ar, const Mistral5Config& cfg, const GdpRefs& refs, DenseQuantMode mode,
                   DynamicQuantSite site, GdpHostWeights& out, std::string& err,
                   const PreloadedTensorMap* preloaded) {
    EXTENSA_ASSERT(refs.wq.weight != nullptr && refs.wq.qscale == nullptr);
    const GdpConfig& g = cfg.gdp;
    const GdpPackedLayout l = gdp_packed_layout(g);
    out = GdpHostWeights{};
    out.layout = l;

    std::vector<uint16_t> tmp;
    // Appends `t` at `row` of dst, regrouped to update-major when updates > 1.
    const auto place = [&](const TensorInfo& t, std::vector<uint16_t>& dst, uint32_t row, uint32_t cols, uint32_t updates,
                           uint32_t heads, uint32_t d) {
        if (!load_bf16_tensor(ar, t, tmp, err, preloaded)) return false;
        EXTENSA_ASSERT(tmp.size() == static_cast<uint64_t>(heads) * updates * d * cols);
        EXTENSA_ASSERT(static_cast<uint64_t>(row) * cols + tmp.size() <= dst.size());
        head_to_update_major(tmp.data(), dst.data() + static_cast<uint64_t>(row) * cols, heads, updates, d, cols);
        return true;
    };
    const uint32_t hq = g.n_qk_heads, hv = g.n_v_heads, nh = g.num_householder;

    HostDenseMatrix& in = out.wqkv_gate;
    in.rows = l.wqkv_gate_rows;
    in.cols = cfg.dim;
    in.format = select_dense_format(mode, refs.wq.weight->name, DenseRole::Projection, cfg.dim, /*has_qscale=*/false);
    in.bf16.resize(static_cast<uint64_t>(in.rows) * in.cols);
    if (!place(*refs.wq.weight, in.bf16, l.q_row, cfg.dim, 1, hq, g.qk_head_dim) ||
        !place(*refs.wk.weight, in.bf16, l.k_row, cfg.dim, nh, hq, g.qk_head_dim) ||
        !place(*refs.wv.weight, in.bf16, l.v_row, cfg.dim, nh, hv, g.v_head_dim) ||
        !place(*refs.wo_gate.weight, in.bf16, l.gate_row, cfg.dim, 1, hv, g.v_head_dim) ||
        !finish_dense(in, {}, site, err)) {
        return false;
    }

    out.w_decay_beta.resize(static_cast<uint64_t>(l.decay_beta_rows) * cfg.dim);
    out.conv1d.resize(static_cast<uint64_t>(l.conv_rows) * g.conv_kernel);
    return place(*refs.w_decay, out.w_decay_beta, l.decay_row, cfg.dim, 1, hq, 1) &&
           place(*refs.w_beta, out.w_decay_beta, l.beta_row, cfg.dim, nh, hq, 1) &&
           place(*refs.q_conv1d, out.conv1d, l.conv_q_row, g.conv_kernel, 1, hq, g.qk_head_dim) &&
           place(*refs.k_conv1d, out.conv1d, l.conv_k_row, g.conv_kernel, nh, hq, g.qk_head_dim) &&
           place(*refs.v_conv1d, out.conv1d, l.conv_v_row, g.conv_kernel, nh, hv, g.v_head_dim) &&
           load_dense_matrix(ar, refs.wo, DenseRole::Projection, mode, site, out.wo, err, preloaded) &&
           load_bf16_tensor(ar, *refs.o_norm, out.o_norm, err, preloaded) &&
           load_f32_tensor(ar, *refs.a_log, out.a_log, err, preloaded) &&
           load_f32_tensor(ar, *refs.dt_bias, out.dt_bias, err, preloaded);
}

// ---------------------------------------------------------------------------------------------------------------

bool build_expert_store_spec(const SafeTensorsArchive& ar, const Mistral5Config& cfg, bool include_mtp,
                             ExpertStoreSpec& spec, std::string& err) {
    spec = ExpertStoreSpec{};
    for (const auto& sh : ar.shards()) spec.shard_paths.push_back(sh.path);
    spec.slot_bytes = cfg.expert_slot_bytes();
    spec.num_slots = cfg.total_routed_slots(include_mtp);
    spec.layout_version = kExpertStoreLayoutVersion;
    if (spec.slot_bytes == 0 || spec.slot_bytes % kPageBytes != 0) {
        err = "expert slot of " + std::to_string(spec.slot_bytes) + " bytes is not a whole number of 4 KiB pages";
        return false;
    }
    const auto parts = expert_parts(cfg);
    const auto prefixes = expert_prefixes(cfg, include_mtp);
    EXTENSA_ASSERT(prefixes.size() * cfg.moe.num_experts == spec.num_slots);
    spec.ops.reserve(spec.num_slots * parts.size());
    uint64_t slot_off = 0;
    for (const auto& prefix : prefixes) {
        for (uint32_t e = 0; e < cfg.moe.num_experts; ++e, slot_off += spec.slot_bytes) {
            const std::string base = prefix + std::to_string(e);
            for (const auto& p : parts) {
                const TensorInfo* t = ar.find(base + p.suffix);
                if (t == nullptr || !shape_matches(*t, DType::U8, p.rows, p.cols)) {
                    err = "missing or bad expert tensor " + base + p.suffix;
                    return false;
                }
                EXTENSA_ASSERT(t->nbytes == p.nbytes && p.nbytes <= UINT32_MAX);
                spec.ops.push_back({t->shard_index, static_cast<uint32_t>(p.nbytes), t->file_offset, slot_off + p.dst_off});
            }
        }
    }
    return true;
}

bool pack_expert_slots(const SafeTensorsArchive& ar, const ExpertStoreSpec& spec, uint8_t* dst, uint64_t dst_bytes,
                       uint32_t num_threads, std::string& err) {
    if (dst == nullptr || dst_bytes < spec.payload_bytes()) {
        err = "expert arena is smaller than the packed experts";
        return false;
    }
    // Read in file order so each shard streams sequentially.
    std::vector<uint32_t> order(spec.ops.size());
    for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const auto &x = spec.ops[a], &y = spec.ops[b];
        return x.shard != y.shard ? x.shard < y.shard : x.src_off < y.src_off;
    });

    std::atomic<size_t> next{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    const auto worker = [&] {
        constexpr size_t kBatch = 16;
        TensorInfo range;
        range.name = "expert range";
        std::string local_err;
        while (!failed.load(std::memory_order_relaxed)) {
            const size_t begin = next.fetch_add(kBatch, std::memory_order_relaxed);
            if (begin >= order.size()) return;
            for (size_t i = begin; i < std::min(begin + kBatch, order.size()); ++i) {
                const ExpertStoreCopyOp& op = spec.ops[order[i]];
                EXTENSA_ASSERT(op.dst_off + op.nbytes <= spec.payload_bytes());
                range.shard_index = op.shard;
                range.file_offset = op.src_off;
                range.nbytes = op.nbytes;
                if (!ar.read_tensor(range, dst + op.dst_off, local_err)) {
                    const std::lock_guard<std::mutex> lock(err_mu);
                    if (!failed.exchange(true)) err = local_err;
                    return;
                }
                ar.evict_range_dontneed(op.shard, op.src_off, op.nbytes);
            }
        }
    };
    std::vector<std::thread> threads;
    for (uint32_t t = 1; t < num_threads; ++t) threads.emplace_back(worker);
    worker();
    for (auto& t : threads) t.join();
    return !failed.load();
}

}  // namespace extensa::models::mistral5
