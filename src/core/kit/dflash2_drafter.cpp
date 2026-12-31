#include "extensa/kit/dflash2_drafter.hpp"

#include "extensa/core/json.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/gemv_q6.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace extensa::kit {
namespace {

inline float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

constexpr std::string_view kNanoDefaultPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

bool has_architecture(const json::Value& root, std::string_view name) {
    const auto* archs = root.get("architectures");
    if (!archs || !archs->is_array()) return false;
    for (const auto& item : archs->as_array()) {
        if (item.is_string() && item.as_string() == name) return true;
    }
    return false;
}

uint32_t json_u32(const json::Value& obj, std::string_view key, uint32_t def) {
    const auto* v = obj.get(key);
    return (v && v->is_number()) ? static_cast<uint32_t>(v->as_i64(def)) : def;
}

double json_rope_theta(const json::Value& root, double def) {
    if (const auto* v = root.get("rope_theta"); v && v->is_number()) {
        return v->as_f64(def);
    }
    if (const auto* rp = root.get("rope_parameters"); rp && rp->is_object()) {
        if (const auto* v = rp->get("rope_theta"); v && v->is_number()) {
            return v->as_f64(def);
        }
    }
    return def;
}

void read_u32_array(const json::Value* arr, std::vector<uint32_t>& out) {
    out.clear();
    if (!arr || !arr->is_array()) return;
    for (const auto& item : arr->as_array()) {
        if (item.is_number()) out.push_back(static_cast<uint32_t>(item.as_i64(0)));
    }
}

bool parse_dflash2_from_root(const json::Value& root, DFlash2ModelConfig& out, std::string& err) {
    const auto* dc = root.get("dflash_config");
    if (!dc || !dc->is_object()) {
        err = "dflash2: config.json missing dflash_config";
        return false;
    }

    out = DFlash2ModelConfig{};
    out.num_hidden_layers = json_u32(root, "num_hidden_layers", 5u);
    out.hidden_size = json_u32(root, "hidden_size", 3072u);
    out.intermediate_size = json_u32(root, "intermediate_size", 6144u);
    out.vocab_size = json_u32(root, "vocab_size", 262144u);
    out.num_attention_heads = json_u32(root, "num_attention_heads", 16u);
    out.num_key_value_heads = json_u32(root, "num_key_value_heads", 2u);
    out.head_dim = json_u32(root, "head_dim", 128u);
    out.sliding_window = json_u32(root, "sliding_window", 2048u);
    if (const auto* cv = root.get("is_causal"); cv && cv->is_bool()) {
        out.is_causal = cv->as_bool(true);
    } else {
        out.is_causal = true;
    }
    if (const auto* v = root.get("rms_norm_eps"); v && v->is_number()) {
        out.rms_norm_eps = static_cast<float>(v->as_f64(1e-6));
    }
    out.rope_theta = json_rope_theta(root, 10000.0);
    out.num_target_layers = json_u32(root, "num_target_layers", 72u);

    out.block_size = json_u32(*dc, "block_size", json_u32(root, "block_size", 8u));
    if (const auto* mv = dc->get("mask_token_id"); mv && mv->is_number()) {
        out.mask_token_id = static_cast<int32_t>(mv->as_i64(999));
    } else {
        out.mask_token_id = (out.vocab_size == 248320u) ? 248077 : 999;
    }
    out.conv_kernel_size = json_u32(*dc, "conv_kernel_size", 2u);
    out.conv_group_size = json_u32(*dc, "conv_group_size", 16u);
    out.selector_rank = json_u32(*dc, "selector_rank", 256u);
    out.selector_top_k = json_u32(*dc, "selector_top_k", 32u);

    if (const auto* tm = dc->get("tap_mode"); tm && tm->is_string()) {
        const std::string& s = tm->as_string();
        if (s == "readout") out.tap_mode = DFlash2TapMode::Readout;
        else if (s == "block_readout") out.tap_mode = DFlash2TapMode::BlockReadout;
        else out.tap_mode = DFlash2TapMode::Hidden;
    } else {
        out.tap_mode = (out.vocab_size == 262144u) ? DFlash2TapMode::Readout : DFlash2TapMode::Hidden;
    }

    const auto* mult = dc->get("output_multiplier");
    out.output_multiplier = static_cast<float>((mult && mult->is_number()) ? mult->as_f64(1.0) : 1.0);
    if ((mult && !mult->is_number()) || !std::isfinite(out.output_multiplier) || out.output_multiplier <= 0.0f) {
        err = "dflash2: output_multiplier must be a finite positive float";
        return false;
    }
    out.output_multiplier = env::parse_env_f32(
        "EXTENSA_DFLASH_OUTPUT_MULT", out.output_multiplier, std::numeric_limits<float>::min(), FLT_MAX, false);

    out.no_rope_layer_mask = 0ull;
    if (const auto* nr = root.get("no_rope_layers"); nr && nr->is_array()) {
        for (const auto& item : nr->as_array()) {
            const int64_t l = item.as_i64(-1);
            if (l >= 0 && l < 64) out.no_rope_layer_mask |= (1ull << static_cast<uint32_t>(l));
        }
    }
    out.full_attn_layer_mask = 0ull;
    if (const auto* lt = root.get("layer_types"); lt && lt->is_array()) {
        const auto& arr = lt->as_array();
        for (size_t i = 0; i < arr.size() && i < 64u; ++i) {
            if (arr[i].is_string() && arr[i].as_string() == "full_attention") {
                out.full_attn_layer_mask |= (1ull << static_cast<uint32_t>(i));
            }
        }
    }

    read_u32_array(dc->get("target_layer_ids"), out.target_layer_ids);
    if (out.target_layer_ids.empty() || out.num_hidden_layers == 0u || out.block_size < 2u || out.block_size > 16u ||
        out.selector_top_k == 0u || out.selector_top_k > DraftPosDist::kMaxK || out.head_dim != 128u ||
        (out.conv_kernel_size != 2u && out.conv_kernel_size != 4u) || out.conv_group_size == 0u ||
        (out.hidden_size % out.conv_group_size) != 0u || out.num_key_value_heads == 0u ||
        (out.num_attention_heads % out.num_key_value_heads) != 0u) {
        err = "dflash2: unsupported drafter config parameters";
        return false;
    }

    // For causal checkpoints with block_size=16 (e.g. tlwu), rows [0..7] are mathematically identical
    // whether run at B=8 or B=16, so default active_block_size to 8 (1 TC tile, ~2x faster draft!).
    out.active_block_size = (out.is_causal && out.block_size > 8u) ? 8u : out.block_size;
    return true;
}

bool resolve_kv_int8_auto(int force_kv_int8, uint64_t total_vram_bytes) {
    if (force_kv_int8 == 0) return false;
    if (force_kv_int8 == 1) return true;
    if (const auto opt = env::parse_env_opt_bool("EXTENSA_DFLASH_KV_INT8"); opt.has_value()) {
        return *opt;
    }
    constexpr uint64_t kTwelveGiB = 12ull << 30;
    if (total_vram_bytes > 0ull && total_vram_bytes <= kTwelveGiB) {
        return env::parse_env_bool("EXTENSA_VRAM_RECLAIM", true);
    }
    return false;
}

bool resolve_nvfp4_all_auto(int force_nvfp4_all, const DFlash2ModelConfig& cfg, uint64_t total_vram_bytes) {
    const uint32_t H = cfg.hidden_size;
    const uint32_t NT = static_cast<uint32_t>(cfg.target_layer_ids.size());
    const bool shape_nvfp4_ok = ((H * NT) % 64u == 0u) && ((H % 64u) == 0u);
    const bool shape_q6_ok = ((H * NT) % 1024u == 0u) && ((H % 1024u) == 0u);
    if (!shape_nvfp4_ok) return false;
    if (!shape_q6_ok) return true;  // Small synthetic test dims (< 1024) require NVFP4-all cleanly!
    if (force_nvfp4_all == 0) return false;
    if (force_nvfp4_all == 1) return true;
    if (const auto opt = env::parse_env_opt_bool("EXTENSA_DFLASH_NVFP4_ALL"); opt.has_value()) {
        return *opt;
    }
    constexpr uint64_t kTwelveGiB = 12ull << 30;
    // Default NVFP4-all on <= 12 GiB GPUs (233.3 MiB for tlwu!) and Hybrid Q6-tiny on >= 16 GiB.
    return (total_vram_bytes > 0ull && total_vram_bytes <= kTwelveGiB);
}

double lookup_q_sum_host(const DraftPosDist* draft_dists,
                         const int32_t* draft_ids,
                         bool has_stoch_draft,
                         uint32_t r,
                         int32_t tok_id) {
    if (!has_stoch_draft || draft_dists == nullptr) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    const DraftPosDist& qd = draft_dists[r];
    const uint32_t cnt = std::min<uint32_t>(qd.count, DraftPosDist::kMaxK);
    if (cnt == 0u) return (tok_id == draft_ids[r]) ? 1.0 : 0.0;
    double sum_all = 0.0;
    double s = 0.0;
    for (uint32_t i = 0u; i < cnt; ++i) {
        const double p = static_cast<double>(qd.probs[i]);
        sum_all += p;
        if (qd.ids[i] == tok_id) s += p;
    }
    return (sum_all > 0.0) ? (s / sum_all) : 0.0;
}

}  // namespace

const char* drafter_kind_name(DrafterKind kind) {
    switch (kind) {
        case DrafterKind::Qwen4DFlash2: return "qwen4_dflash2";
        case DrafterKind::Mistral5DFlash2: return "mistral5_dflash2";
        case DrafterKind::Mistral5DFly2: return "mistral5_dfly2";
        default: return "unknown";
    }
}

bool load_dflash2_model_config(const std::string& drafter_dir, DFlash2ModelConfig& out, std::string& err) {
    const auto parsed = json::parse_file(drafter_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "dflash2: failed to parse config.json: " + parsed.error;
        return false;
    }
    return parse_dflash2_from_root(parsed.value, out, err);
}

bool detect_drafter_kind(const std::string& drafter_dir, DrafterDetection& out, std::string& err) {
    out = DrafterDetection{};
    const auto parsed = json::parse_file(drafter_dir + "/config.json");
    if (!parsed.ok || !parsed.value.is_object()) {
        err = "drafter: failed to parse config.json in " + drafter_dir + ": " + parsed.error;
        return false;
    }
    const auto& root = parsed.value;
    const auto* mt = root.get("model_type");
    const bool is_dfly2 =
        (mt && mt->is_string() && mt->as_string() == "dfly2") || has_architecture(root, "DFly2DraftModel");
    if (is_dfly2) {
        out.kind = DrafterKind::Mistral5DFly2;
        auto& c = out.dfly2;
        c.num_hidden_layers = json_u32(root, "num_hidden_layers", 4u);
        c.hidden_size = json_u32(root, "hidden_size", 3072u);
        c.intermediate_size = json_u32(root, "intermediate_size", 9216u);
        c.vocab_size = json_u32(root, "vocab_size", 262144u);
        c.num_attention_heads = json_u32(root, "num_attention_heads", 16u);
        c.num_key_value_heads = json_u32(root, "num_key_value_heads", 1u);
        c.head_dim = json_u32(root, "head_dim", 256u);
        if (const auto* v = root.get("rms_norm_eps"); v && v->is_number()) {
            c.rms_norm_eps = static_cast<float>(v->as_f64(1e-5));
        }
        if (const auto* mv = root.get("mask_token_id"); mv && mv->is_number()) {
            c.mask_token_id = static_cast<int32_t>(mv->as_i64(999));
        }
        c.target_index_topk = json_u32(root, "target_index_topk", 2048u);
        c.hidden_correction_intermediate_size =
            json_u32(root, "hidden_correction_intermediate_size", c.hidden_size);
        c.context_local_window = json_u32(root, "context_local_window", 0u);
        c.markov_rank = json_u32(root, "markov_rank", 0u);
        if (const auto* v = root.get("compact_rope_theta"); v && v->is_number()) {
            c.compact_rope_theta = v->as_f64(0.0);
        }
        if (const auto* v = root.get("tie_word_embeddings"); v && v->is_bool()) {
            c.tie_word_embeddings = v->as_bool(false);
        }
        if (const auto* v = root.get("sample_from_anchor"); v && v->is_bool()) {
            c.sample_from_anchor = v->as_bool(false);
        }
        if (const auto* v = root.get("enable_confidence_head"); v && v->is_bool()) {
            c.enable_confidence_head = v->as_bool(true);
        }
        if (const auto* v = root.get("confidence_on_prenorm_hidden"); v && v->is_bool()) {
            c.confidence_on_prenorm_hidden = v->as_bool(false);
        }
        if (const auto* v = root.get("enable_hidden_correction"); v && v->is_bool()) {
            c.enable_hidden_correction = v->as_bool(true);
        }
        if (const auto* v = root.get("enable_logit_correction"); v && v->is_bool()) {
            c.enable_logit_correction = v->as_bool(false);
        }
        if (const auto* v = root.get("attentive_correction"); v && v->is_bool()) {
            c.attentive_correction = v->as_bool(false);
        }
        if (const auto* v = root.get("attention_type"); v && v->is_string()) {
            c.attention_type = v->as_string();
        }
        if (const auto* v = root.get("draft_mlp_type"); v && v->is_string()) {
            c.draft_mlp_type = v->as_string();
        }
        if (const auto* v = root.get("hidden_act"); v && v->is_string()) {
            c.hidden_act = v->as_string();
        }
        if (const auto* v = root.get("mtp_fusion"); v && v->is_string()) {
            c.mtp_fusion = v->as_string();
        }
        read_u32_array(root.get("target_layer_ids"), c.target_layer_ids);
        auto read_layer_spec = [&](const char* key, std::vector<uint32_t>& dst) {
            dst.clear();
            const auto* v = root.get(key);
            if (!v) return;
            if (v->is_array()) {
                read_u32_array(v, dst);
            } else if (v->is_number()) {
                const int64_t raw = v->as_i64(-1);
                if (raw >= 0) dst.assign(c.num_hidden_layers, static_cast<uint32_t>(raw));
            }
        };
        read_layer_spec("target_kv_layers", c.target_kv_layers);
        read_layer_spec("target_index_layer", c.target_index_layers);
        return true;
    }

    if (root.get("dflash_config") != nullptr || has_architecture(root, "DFlash2DraftModel")) {
        if (!parse_dflash2_from_root(root, out.dflash2, err)) return false;
        const bool is_qwen4 =
            (out.dflash2.vocab_size == 248320u ||
             (out.dflash2.hidden_size == 2048u && out.dflash2.mask_token_id == 248077));
        out.kind = is_qwen4 ? DrafterKind::Qwen4DFlash2 : DrafterKind::Mistral5DFlash2;
        return true;
    }

    err = "drafter: unrecognized config.json (expected DFlash2DraftModel or DFly2DraftModel)";
    return false;
}

bool resolve_mistral5_tap_points(const DFlash2ModelConfig& cfg,
                                 std::string_view hybrid_layer_pattern,
                                 std::vector<Mistral5TapPoint>& out,
                                 std::string& err) {
    out.clear();
    if (cfg.target_layer_ids.empty()) {
        err = "dflash2: target_layer_ids is empty";
        return false;
    }
    if (cfg.tap_mode == DFlash2TapMode::BlockReadout) {
        out.reserve(cfg.target_layer_ids.size());
        for (uint32_t i = 0u; i < cfg.target_layer_ids.size(); ++i) {
            out.push_back(Mistral5TapPoint{i, cfg.target_layer_ids[i], Mistral5TapSource::BlockReadout, cfg.target_layer_ids[i]});
        }
        return true;
    }

    std::string_view pat = hybrid_layer_pattern;
    if (pat.empty() && cfg.num_target_layers == kNanoDefaultPattern.size()) {
        pat = kNanoDefaultPattern;
    }
    if (pat.empty()) {
        err = "dflash2: hybrid_layer_pattern required to resolve sublayer readout taps";
        return false;
    }

    std::vector<int32_t> sublayer_to_block(pat.size(), -1);
    uint32_t block_count = 0u;
    for (size_t i = 0; i < pat.size(); ++i) {
        if (pat[i] == 'M' || pat[i] == '*') {
            sublayer_to_block[i] = static_cast<int32_t>(block_count++);
        }
    }

    out.reserve(cfg.target_layer_ids.size());
    for (uint32_t slot = 0u; slot < cfg.target_layer_ids.size(); ++slot) {
        const uint32_t tid = cfg.target_layer_ids[slot];
        if (tid == pat.size()) {
            out.push_back(Mistral5TapPoint{slot, tid, Mistral5TapSource::FinalTrunk, block_count});
        } else if (tid < pat.size() && sublayer_to_block[tid] >= 0) {
            out.push_back(Mistral5TapPoint{slot, tid, Mistral5TapSource::BlockMixerInput,
                                           static_cast<uint32_t>(sublayer_to_block[tid])});
        } else {
            err = "dflash2: target_layer_id " + std::to_string(tid) + " does not name a mixer sublayer or final trunk";
            out.clear();
            return false;
        }
    }
    return true;
}

DFlash2PinnedLayout compute_dflash2_pinned_layout(uint32_t block_size,
                                                  uint32_t hidden_size,
                                                  uint32_t selector_rank,
                                                  uint32_t max_supp_tokens) {
    DFlash2PinnedLayout lay{};
    uint64_t off = 0ull;
    auto reserve = [&](uint64_t bytes) -> uint64_t {
        off = align_up(off, 256ull);
        const uint64_t cur = off;
        off += bytes;
        return cur;
    };
    lay.off_emb = reserve(static_cast<uint64_t>(block_size) * hidden_size * sizeof(uint16_t));
    lay.off_cand_ids = reserve(static_cast<uint64_t>(block_size) * DraftPosDist::kMaxK * sizeof(int32_t));
    lay.off_cand_lp = reserve(static_cast<uint64_t>(block_size) * DraftPosDist::kMaxK * sizeof(float));
    lay.off_sel_h = reserve(static_cast<uint64_t>(block_size) * selector_rank * sizeof(float));
    lay.off_supp_ids = reserve(static_cast<uint64_t>(max_supp_tokens) * sizeof(int32_t));
    lay.off_supp_cnt = reserve(sizeof(uint32_t));
    lay.off_out_slab = reserve(512ull);
    lay.off_cand_lse = reserve(std::max<uint64_t>(64ull, static_cast<uint64_t>(block_size) * sizeof(float)));
    lay.off_ctrl_slab = reserve(768ull);
    lay.used_bytes = off;
    lay.alloc_bytes = std::max<uint64_t>(128ull << 10, align_up(off, 4096ull));
    return lay;
}

DFlash2RuntimeLayout compute_dflash2_runtime_layout(const DFlash2ModelConfig& cfg, bool kv_ring_int8) {
    DFlash2RuntimeLayout lay{};
    const uint32_t B = cfg.block_size;
    const uint32_t H = cfg.hidden_size;
    const uint32_t NT = static_cast<uint32_t>(cfg.target_layer_ids.size());
    const uint32_t AQ = cfg.num_attention_heads * cfg.head_dim;
    const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
    const uint32_t FF = cfg.intermediate_size;
    const uint32_t groups = (cfg.conv_group_size > 0u) ? (H / cfg.conv_group_size) : 0u;
    const uint32_t conv_out = 2u * cfg.conv_kernel_size * groups;

    lay.ring_cap = cfg.sliding_window + 64u;
    lay.ring_plane_bytes = kv_ring_int8
        ? (static_cast<uint64_t>(lay.ring_cap) * KV * sizeof(int8_t))
        : (static_cast<uint64_t>(lay.ring_cap) * KV * sizeof(uint16_t));
    lay.scale_plane_bytes = kv_ring_int8
        ? (static_cast<uint64_t>(lay.ring_cap) * cfg.num_key_value_heads * sizeof(uint16_t))
        : 0ull;
    lay.ring_bytes = static_cast<uint64_t>(cfg.num_hidden_layers) * 2u *
                     (align_up(lay.ring_plane_bytes, 256ull) +
                      (kv_ring_int8 ? align_up(lay.scale_plane_bytes, 256ull) : 0ull));

    uint64_t off = lay.ring_bytes;
    auto add = [&](uint64_t bytes) { off = align_up(off, 256ull) + bytes; };
    auto add_f32 = [&](uint64_t n) { add(n * sizeof(float)); };

    lay.taps_bytes = static_cast<uint64_t>(DFlash2Drafter::kMaxTapBatch) * NT * H * sizeof(float);
    add(lay.taps_bytes);
    add_f32(static_cast<uint64_t>(DFlash2Drafter::kMaxTapBatch) * H);
    add_f32(static_cast<uint64_t>(DFlash2Drafter::kMaxTapBatch) * H);
    add_f32(static_cast<uint64_t>(DFlash2Drafter::kMaxTapBatch) * 2u * KV);

    add(static_cast<uint64_t>(B) * H * sizeof(uint16_t));
    add_f32(static_cast<uint64_t>(B) * H);
    add_f32(static_cast<uint64_t>(B) * H);
    add_f32(static_cast<uint64_t>(B) * H);
    add_f32(static_cast<uint64_t>(B) * conv_out);
    add_f32(static_cast<uint64_t>(B) * AQ);
    add_f32(static_cast<uint64_t>(B) * AQ);
    add_f32(static_cast<uint64_t>(B) * AQ);
    add_f32(static_cast<uint64_t>(B) * H);
    add_f32(static_cast<uint64_t>(B) * FF);
    add_f32(static_cast<uint64_t>(B) * FF);
    add_f32(static_cast<uint64_t>(B) * FF);
    add_f32(static_cast<uint64_t>(B) * cfg.selector_rank);
    add(static_cast<uint64_t>(B) * DraftPosDist::kMaxK * sizeof(int32_t));
    add_f32(static_cast<uint64_t>(B) * DraftPosDist::kMaxK);
    add_f32(B);
    add(16ull * sizeof(DraftPosDist));
    add_f32(dflash2_ops::topk_logprobs_scratch_floats(B, cfg.vocab_size, DraftPosDist::kMaxK));
    add_f32(static_cast<uint64_t>(B) * DFlash2Drafter::kMaxSuppTokens);
    add(768ull);   // d_ctrl_slab (anchor_pos + commit_meta + stoch_params)
    add(static_cast<uint64_t>(DFlash2Drafter::kMaxSuppTokens) * sizeof(int32_t));
    add(256ull);   // d_supp_count_
    add(512ull);   // d_out_slab

    lay.used_bytes = off;
    const uint64_t min_cap = lay.ring_bytes + lay.taps_bytes + (2816ull << 10);
    lay.cap_bytes = std::max<uint64_t>(min_cap, align_up(lay.used_bytes + (256ull << 10), 4096ull));
    return lay;
}

DFlash2VramEstimate estimate_dflash2_vram(const DFlash2ModelConfig& cfg, bool nvfp4_all, bool kv_ring_int8) {
    DFlash2VramEstimate est{};
    est.nvfp4_all = nvfp4_all;
    est.kv_ring_int8 = kv_ring_int8;
    const uint32_t H = cfg.hidden_size;
    const uint32_t NT = static_cast<uint32_t>(cfg.target_layer_ids.size());
    const uint32_t AQ = cfg.num_attention_heads * cfg.head_dim;
    const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
    const uint32_t FF = cfg.intermediate_size;
    const uint32_t groups = (cfg.conv_group_size > 0u) ? (H / cfg.conv_group_size) : 0u;
    const uint32_t conv_out = 2u * cfg.conv_kernel_size * groups;

    auto nvfp4_sz = [](uint64_t rows, uint64_t cols) -> uint64_t {
        const uint64_t elems = rows * cols;
        return (elems >> 1) + (elems >> 4) + rows * sizeof(float);
    };
    auto q6_sz = [](uint64_t rows, uint64_t cols) -> uint64_t {
        return rows * ((cols >> 10) * 800ull + sizeof(float));
    };

    const uint64_t fc_b = nvfp4_all ? nvfp4_sz(H, static_cast<uint64_t>(H) * NT) : q6_sz(H, static_cast<uint64_t>(H) * NT);
    const uint64_t sel_b = nvfp4_all ? nvfp4_sz(cfg.selector_rank, H) : q6_sz(cfg.selector_rank, H);
    const uint64_t per_l_big = nvfp4_sz(AQ, H) + nvfp4_sz(H, AQ) + 2ull * nvfp4_sz(FF, H) + nvfp4_sz(H, FF);
    const uint64_t per_l_small = nvfp4_all
        ? (nvfp4_sz(2ull * KV, H) + 2ull * nvfp4_sz(conv_out, H))
        : (q6_sz(2ull * KV, H) + 2ull * q6_sz(conv_out, H));
    const uint64_t norms_b = (2ull * H + static_cast<uint64_t>(cfg.num_hidden_layers) *
                              (2ull * H + 2ull * cfg.head_dim + 4ull * cfg.conv_kernel_size * H)) * sizeof(float);

    est.weights_bytes = fc_b + sel_b + static_cast<uint64_t>(cfg.num_hidden_layers) * (per_l_big + per_l_small) + norms_b;
    const DFlash2RuntimeLayout rlay = compute_dflash2_runtime_layout(cfg, kv_ring_int8);
    est.kv_ring_bytes = rlay.ring_bytes;
    est.runtime_total_bytes = rlay.used_bytes;
    est.total_vram_bytes = est.weights_bytes + est.runtime_total_bytes;
    est.host_codebook_bytes = 2ull * static_cast<uint64_t>(cfg.vocab_size) * cfg.selector_rank * sizeof(uint16_t);
    return est;
}

void dflash2_select_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       uint32_t n_pos,
                                       uint32_t top_k,
                                       uint32_t rank,
                                       uint32_t vocab_size,
                                       int32_t* out_tokens,
                                       float* out_probs,
                                       float* out_conf) {
    std::vector<float> ph(rank);
    std::vector<float> scores(top_k);
    int32_t prev = anchor_tok;
    for (uint32_t p = 0u; p < n_pos; ++p) {
        const uint32_t prev_u =
            (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
        const uint16_t* pred_row = pred_cb + static_cast<size_t>(prev_u) * rank;
        const float* h_row = sel_h + static_cast<size_t>(p) * rank;
        for (uint32_t r = 0u; r < rank; ++r) {
            ph[r] = bf16_to_f32_host(pred_row[r]) * h_row[r];
        }

        float best_score = -FLT_MAX;
        float best_lp = -10.0f;
        int32_t best_id = cand_ids[static_cast<size_t>(p) * top_k];
        for (uint32_t c = 0u; c < top_k; ++c) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * top_k + c];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint16_t* succ_row = succ_cb + static_cast<size_t>(cid_u) * rank;
            float dot = 0.0f;
            for (uint32_t r = 0u; r < rank; ++r) {
                dot += ph[r] * bf16_to_f32_host(succ_row[r]);
            }
            const float lp = cand_lp[static_cast<size_t>(p) * top_k + c];
            const float score = lp + dot;
            scores[c] = score;
            if (score > best_score) {
                best_score = score;
                best_lp = lp;
                best_id = cid;
            }
        }
        out_tokens[p] = best_id;
        if (out_probs) out_probs[p] = std::exp(std::min(0.0f, best_lp));
        if (out_conf) {
            float z = 0.0f;
            for (uint32_t c = 0u; c < top_k; ++c) z += std::exp(scores[c] - best_score);
            out_conf[p] = (z > 0.0f) ? (1.0f / z) : 1.0f;
        }
        prev = best_id;
    }
}

void dflash2_sample_candidate_path_cpu(const int32_t* cand_ids,
                                       const float* cand_lp,
                                       const float* sel_h,
                                       const uint16_t* pred_cb,
                                       const uint16_t* succ_cb,
                                       int32_t anchor_tok,
                                       int32_t base_pos,
                                       uint32_t n_pos,
                                       uint32_t cand_stride,
                                       uint32_t target_top_k,
                                       uint32_t rank,
                                       uint32_t vocab_size,
                                       float target_temp,
                                       float top_p,
                                       uint64_t seed,
                                       float beta_low_h,
                                       float beta_high_h,
                                       float fixed_mult,
                                       int32_t* out_tokens,
                                       float* out_probs,
                                       DraftPosDist* out_dists,
                                       float* out_conf) {
    std::vector<float> ph(rank);
    const uint32_t eff_k = std::min<uint32_t>(
        std::max<uint32_t>(target_top_k, 1u), std::min<uint32_t>(cand_stride, DraftPosDist::kMaxK));
    const float t_eff = std::max(target_temp, 1e-4f);
    const float inv_target_t = 1.0f / t_eff;
    int32_t prev = anchor_tok;

    for (uint32_t p = 0u; p < n_pos; ++p) {
        const uint32_t prev_u =
            (prev >= 0 && static_cast<uint32_t>(prev) < vocab_size) ? static_cast<uint32_t>(prev) : 0u;
        const uint16_t* pred_row = pred_cb + static_cast<size_t>(prev_u) * rank;
        const float* h_row = sel_h + static_cast<size_t>(p) * rank;
        for (uint32_t r = 0u; r < rank; ++r) {
            ph[r] = bf16_to_f32_host(pred_row[r]) * h_row[r];
        }

        std::pair<float, int32_t> scored[DraftPosDist::kMaxK];
        float raw_lp[DraftPosDist::kMaxK];
        for (uint32_t c = 0u; c < eff_k; ++c) {
            const int32_t cid = cand_ids[static_cast<size_t>(p) * cand_stride + c];
            const uint32_t cid_u =
                (cid >= 0 && static_cast<uint32_t>(cid) < vocab_size) ? static_cast<uint32_t>(cid) : 0u;
            const uint16_t* succ_row = succ_cb + static_cast<size_t>(cid_u) * rank;
            float dot = 0.0f;
            for (uint32_t r = 0u; r < rank; ++r) dot += ph[r] * bf16_to_f32_host(succ_row[r]);
            const float lp = cand_lp[static_cast<size_t>(p) * cand_stride + c];
            scored[c] = {lp + dot, cid};
            raw_lp[c] = lp;
        }
        for (uint32_t i = 1u; i < eff_k; ++i) {
            const auto ks = scored[i];
            const float klp = raw_lp[i];
            uint32_t j = i;
            while (j > 0u && (scored[j - 1u].first < ks.first ||
                              (scored[j - 1u].first == ks.first && scored[j - 1u].second > ks.second))) {
                scored[j] = scored[j - 1u];
                raw_lp[j] = raw_lp[j - 1u];
                --j;
            }
            scored[j] = ks;
            raw_lp[j] = klp;
        }

        const float max_s = scored[0].first;
        float probs_nom[DraftPosDist::kMaxK];
        float sum_nom = 0.0f;
        for (uint32_t i = 0u; i < eff_k; ++i) {
            probs_nom[i] = std::exp((scored[i].first - max_s) * inv_target_t);
            sum_nom += probs_nom[i];
        }
        const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(eff_k));
        float H_p = 0.0f;
        for (uint32_t i = 0u; i < eff_k; ++i) {
            const float pi = probs_nom[i] * inv_nom;
            if (pi > 1e-7f) H_p -= pi * std::log(pi);
        }

        const float mult = (fixed_mult > 0.0f)
                               ? std::clamp(fixed_mult, 0.1f, 2.0f)
                               : std::clamp((H_p < 1.2f) ? beta_low_h : beta_high_h, 0.35f, 1.25f);
        const float inv_t = 1.0f / std::max(mult * t_eff, 1e-4f);

        float probs[DraftPosDist::kMaxK];
        float sum = 0.0f;
        for (uint32_t i = 0u; i < eff_k; ++i) {
            probs[i] = std::exp((scored[i].first - max_s) * inv_t);
            sum += probs[i];
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(eff_k));
        for (uint32_t i = 0u; i < eff_k; ++i) probs[i] *= inv_sum;

        uint32_t cut = eff_k;
        if (top_p < 1.0f) {
            float cum = 0.0f;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                cum += probs[i];
                if (cum >= top_p) {
                    cut = i + 1u;
                    break;
                }
            }
            float nsum = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
            if (nsum > 0.0f) {
                for (uint32_t i = 0u; i < cut; ++i) probs[i] /= nsum;
            }
        }

        if (out_dists != nullptr) {
            DraftPosDist& dist = out_dists[p];
            dist.count = cut;
            dist.raw_count = eff_k;
            dist.entropy = H_p;
            for (uint32_t i = 0u; i < cut; ++i) {
                dist.ids[i] = scored[i].second;
                dist.probs[i] = probs[i];
            }
            for (uint32_t i = 0u; i < eff_k; ++i) {
                dist.raw_ids[i] = scored[i].second;
                dist.raw_scores[i] = scored[i].first;
            }
        }

        const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(p));
        float draw = ops::philox_u01(seed, sample_pos, ops::kPhiloxDraft);
        uint32_t pick = cut - 1u;
        for (uint32_t i = 0u; i < cut; ++i) {
            draw -= probs[i];
            if (draw <= 0.0f) {
                pick = i;
                break;
            }
        }
        const int32_t chosen_id = scored[pick].second;
        out_tokens[p] = chosen_id;
        if (out_probs) out_probs[p] = std::exp(std::min(0.0f, raw_lp[pick]));
        if (out_conf) out_conf[p] = probs[pick];
        prev = chosen_id;
    }
}

BlockVerifyResult verify_accept_block_min_p_cpu(const int32_t* tk_ids,
                                                const float* tk_vals,
                                                uint32_t V,
                                                uint32_t eff_k,
                                                const int32_t* draft_ids,
                                                const DraftPosDist* draft_dists,
                                                bool has_stoch_draft,
                                                bool use_block_verify,
                                                float temperature,
                                                float top_p,
                                                float min_p,
                                                uint64_t seed,
                                                int32_t base_pos,
                                                int32_t eos_id,
                                                int32_t eot_id) {
    BlockVerifyResult res{};
    if (V == 0u || eff_k == 0u || tk_ids == nullptr || tk_vals == nullptr || (V > 1u && draft_ids == nullptr)) {
        res.accepted = 0u;
        return res;
    }
    constexpr uint32_t kMaxV = 16u;
    constexpr uint32_t kMaxK = 64u;
    const uint32_t rows = std::min<uint32_t>(V, kMaxV);
    const uint32_t k_clamped = std::min<uint32_t>(eff_k, kMaxK);
    const uint32_t n_draft = rows - 1u;

    int32_t p_ids[kMaxV][kMaxK]{};
    float p_probs[kMaxV][kMaxK]{};
    uint32_t p_cnt[kMaxV]{};

    const bool greedy = !(temperature > 0.0f);
    const float inv_t = greedy ? 1.0f : (1.0f / std::max(temperature, 1e-6f));

    for (uint32_t r = 0u; r < rows; ++r) {
        const size_t base = static_cast<size_t>(r) * eff_k;
        if (greedy) {
            p_ids[r][0] = tk_ids[base];
            p_probs[r][0] = 1.0f;
            p_cnt[r] = 1u;
            continue;
        }
        const float ml = tk_vals[base];
        float sum = 0.0f;
        for (uint32_t i = 0u; i < k_clamped; ++i) {
            p_ids[r][i] = tk_ids[base + i];
            const float ex = std::exp((tk_vals[base + i] - ml) * inv_t);
            p_probs[r][i] = ex;
            sum += ex;
        }
        const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : (1.0f / static_cast<float>(k_clamped));
        for (uint32_t i = 0u; i < k_clamped; ++i) p_probs[r][i] *= inv_sum;

        uint32_t cut = k_clamped;
        // Exact Mistral 5 min_p truncation: keep tokens with p_i >= min_p * p_max (always keep i=0).
        if (min_p > 0.0f) {
            const float thr = min_p * p_probs[r][0];
            cut = 1u;
            while (cut < k_clamped && p_probs[r][cut] >= thr) ++cut;
        }
        if (top_p < 1.0f) {
            float renorm = 0.0f;
            for (uint32_t i = 0u; i < cut; ++i) renorm += p_probs[r][i];
            const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
            float cum = 0.0f;
            uint32_t top_cut = cut;
            for (uint32_t i = 0u; i < cut; ++i) {
                cum += p_probs[r][i] * inv_r;
                if (cum >= top_p) {
                    top_cut = i + 1u;
                    break;
                }
            }
            cut = top_cut;
        }
        float nsum = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) nsum += p_probs[r][i];
        if (nsum > 0.0f) {
            const float inv_n = 1.0f / nsum;
            for (uint32_t i = 0u; i < cut; ++i) p_probs[r][i] *= inv_n;
        }
        p_cnt[r] = cut;
    }

    auto lookup_p = [&](uint32_t r, int32_t tok_id) -> double {
        for (uint32_t i = 0u; i < p_cnt[r]; ++i) {
            if (p_ids[r][i] == tok_id) return static_cast<double>(p_probs[r][i]);
        }
        return 0.0;
    };
    auto sample_from_p = [&](uint32_t r, uint32_t sample_pos, uint32_t purpose) -> int32_t {
        double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, purpose));
        int32_t pick = p_ids[r][p_cnt[r] - 1u];
        for (uint32_t i = 0u; i < p_cnt[r]; ++i) {
            draw -= static_cast<double>(p_probs[r][i]);
            if (draw <= 0.0) {
                pick = p_ids[r][i];
                break;
            }
        }
        return pick;
    };
    auto sample_residual = [&](uint32_t r, double rho_scale, int32_t fallback_tok, uint32_t sample_pos) -> int32_t {
        double rem = 0.0;
        for (uint32_t i = 0u; i < p_cnt[r]; ++i) {
            const double qx = lookup_q_sum_host(draft_dists, draft_ids, has_stoch_draft, r, p_ids[r][i]);
            const double diff = rho_scale * static_cast<double>(p_probs[r][i]) - qx;
            if (diff > 0.0) rem += diff;
        }
        if (rem <= 0.0) return fallback_tok;
        double draw = static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxCorrect)) * rem;
        int32_t chosen = fallback_tok;
        for (uint32_t i = 0u; i < p_cnt[r]; ++i) {
            const double qx = lookup_q_sum_host(draft_dists, draft_ids, has_stoch_draft, r, p_ids[r][i]);
            const double diff = rho_scale * static_cast<double>(p_probs[r][i]) - qx;
            if (diff <= 0.0) continue;
            chosen = p_ids[r][i];
            draw -= diff;
            if (draw <= 0.0) break;
        }
        return chosen;
    };

    uint32_t matched = 0u;
    int32_t bonus_tok = -1;

    if (n_draft == 0u) {
        bonus_tok = greedy ? p_ids[0][0] : sample_from_p(0u, static_cast<uint32_t>(base_pos + 1), ops::kPhiloxBonus);
    } else if (greedy) {
        for (uint32_t r = 0u; r < n_draft; ++r) {
            if (draft_ids[r] == p_ids[r][0]) {
                ++matched;
            } else {
                bonus_tok = p_ids[r][0];
                break;
            }
        }
        if (bonus_tok < 0) bonus_tok = p_ids[n_draft][0];
    } else if (use_block_verify && has_stoch_draft) {
        double rho[kMaxV + 1u]{};
        rho[0] = 1.0;
        for (uint32_t j = 0u; j < n_draft; ++j) {
            const int32_t d = draft_ids[j];
            const double pd = lookup_p(j, d);
            const double qd = lookup_q_sum_host(draft_dists, draft_ids, true, j, d);
            rho[j + 1u] = (qd > 0.0) ? std::min(1.0, rho[j] * (pd / qd)) : 0.0;
        }
        bool resolved = false;
        const double u_full = static_cast<double>(
            ops::philox_u01(seed, static_cast<uint32_t>(base_pos + static_cast<int32_t>(n_draft)),
                            ops::kPhiloxAccept, 1u));
        if (u_full < rho[n_draft]) {
            matched = n_draft;
            bonus_tok = sample_from_p(
                n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)), ops::kPhiloxBonus);
            resolved = true;
        }
        if (!resolved) {
            for (int i = static_cast<int>(n_draft) - 1; i >= 1; --i) {
                const uint32_t iu = static_cast<uint32_t>(i);
                const double ri = rho[iu];
                if (ri <= 0.0) continue;
                double z = 0.0;
                for (uint32_t k = 0u; k < p_cnt[iu]; ++k) {
                    const double qx = lookup_q_sum_host(draft_dists, draft_ids, true, iu, p_ids[iu][k]);
                    const double diff = ri * static_cast<double>(p_probs[iu][k]) - qx;
                    if (diff > 0.0) z += diff;
                }
                const double zbar = z + (1.0 - ri);
                const double u_i = static_cast<double>(
                    ops::philox_u01(seed, static_cast<uint32_t>(base_pos + i), ops::kPhiloxAccept, 1u));
                if (z > 0.0 && (zbar <= 0.0 || u_i < (z / zbar))) {
                    matched = iu;
                    bonus_tok = sample_residual(iu, ri, draft_ids[iu], static_cast<uint32_t>(base_pos + 1 + i));
                    resolved = true;
                    break;
                }
            }
        }
        if (!resolved) {
            matched = 0u;
            bonus_tok = sample_residual(0u, 1.0, draft_ids[0], static_cast<uint32_t>(base_pos + 1));
        }
    } else {
        for (uint32_t r = 0u; r < n_draft; ++r) {
            const uint32_t sample_pos = static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(r));
            const int32_t d = draft_ids[r];
            const double pd = lookup_p(r, d);
            const double qd = lookup_q_sum_host(draft_dists, draft_ids, has_stoch_draft, r, d);
            const double accept_prob = (qd > 0.0) ? std::min(1.0, pd / qd) : std::min(1.0, pd);
            if (static_cast<double>(ops::philox_u01(seed, sample_pos, ops::kPhiloxAccept)) < accept_prob) {
                ++matched;
            } else {
                bonus_tok = sample_residual(r, 1.0, d, sample_pos);
                break;
            }
        }
        if (bonus_tok < 0) {
            bonus_tok = sample_from_p(
                n_draft, static_cast<uint32_t>(base_pos + 1 + static_cast<int32_t>(n_draft)), ops::kPhiloxBonus);
        }
    }

    res.matched_drafts = matched;
    res.accepted = matched + 1u;
    res.bonus_tok = bonus_tok;
    for (uint32_t i = 0u; i < matched; ++i) {
        const int32_t dt = draft_ids[i];
        res.emitted_tokens[i] = dt;
        if (dt == eos_id || dt == eot_id) {
            res.matched_drafts = i + 1u;
            res.accepted = i + 1u;
            res.bonus_tok = -1;
            res.stopped_on_eos = 1u;
            return res;
        }
    }
    res.emitted_tokens[matched] = bonus_tok;
    if (bonus_tok == eos_id || bonus_tok == eot_id) res.stopped_on_eos = 1u;
    return res;
}

// ---------------------------------------------------------------------------
// DFlash2Drafter implementation
// ---------------------------------------------------------------------------

DFlash2Drafter::~DFlash2Drafter() { release(); }

void DFlash2Drafter::free_selector_codebook_vram() {
    dflash2_ops::free_device(d_pred_cb_vram_);
    dflash2_ops::free_device(d_succ_cb_vram_);
    d_pred_cb_vram_ = nullptr;
    d_succ_cb_vram_ = nullptr;
    cb_vram_bytes_ = 0ull;
}

void DFlash2Drafter::promote_selector_codebooks_to_vram(uint64_t cb_bytes) {
    if (!use_gpu_selector_ || !h_pred_cb_mapped_ || !h_succ_cb_mapped_ || cb_bytes == 0ull) return;
    free_selector_codebook_vram();
    constexpr uint64_t kMinTotalVram = 24ull << 30;
    constexpr uint64_t kMinHeadroom = 4ull << 30;
    if (cb_bytes > (UINT64_MAX - kMinHeadroom) / 2ull) return;
    uint64_t free_b = 0ull, total_b = 0ull;
    std::string qerr;
    if (!query_vram_usage(free_b, total_b, qerr)) {
        dflash2_ops::clear_last_error();
        return;
    }
    const uint64_t need = 2ull * cb_bytes;
    if (total_b < kMinTotalVram || free_b < need + kMinHeadroom) return;
    if (!dflash2_ops::try_alloc_device(d_pred_cb_vram_, cb_bytes) ||
        !dflash2_ops::try_alloc_device(d_succ_cb_vram_, cb_bytes)) {
        free_selector_codebook_vram();
        return;
    }
    std::string cerr;
    if (!cuda_copy_h2d(d_pred_cb_vram_, h_pred_cb_mapped_, cb_bytes, cerr) ||
        !cuda_copy_h2d(d_succ_cb_vram_, h_succ_cb_mapped_, cb_bytes, cerr) || !cuda_sync(cerr)) {
        free_selector_codebook_vram();
        dflash2_ops::clear_last_error();
        return;
    }
    cb_vram_bytes_ = need;
    cuda_free_pinned_small(h_pred_cb_mapped_);
    cuda_free_pinned_small(h_succ_cb_mapped_);
    h_pred_cb_mapped_ = nullptr;
    d_pred_cb_mapped_ = nullptr;
    h_succ_cb_mapped_ = nullptr;
    d_succ_cb_mapped_ = nullptr;
}

void DFlash2Drafter::release() {
    for (auto& g : draft_graphs_) {
        if (g.exec) cuda_graph_exec_destroy(g.exec);
    }
    draft_graphs_.clear();
    mask_init_key_ = nullptr;
    mask_init_block_ = 0u;
    if (h_pinned_) {
        cuda_free_pinned_small(h_pinned_);
        h_pinned_ = nullptr;
    }
    if (h_pred_cb_mapped_) {
        cuda_free_pinned_small(h_pred_cb_mapped_);
        h_pred_cb_mapped_ = nullptr;
        d_pred_cb_mapped_ = nullptr;
    }
    if (h_succ_cb_mapped_) {
        cuda_free_pinned_small(h_succ_cb_mapped_);
        h_succ_cb_mapped_ = nullptr;
        d_succ_cb_mapped_ = nullptr;
    }
    free_selector_codebook_vram();
    use_gpu_selector_ = false;
    pending_commit_ = {};
    supp_bitset_.clear();
    supp_count_ = 0u;
    supp_ring_cursor_ = 0u;
    supp_dirty_ = true;
    runtime_vram_.release();
    weights_vram_.release();
    host_pred_cb_.clear();
    host_succ_cb_.clear();
    layers_.clear();
    d_ring_base_ = nullptr;
    ring_total_bytes_ = 0ull;
    d_ring_k_.clear();
    d_ring_v_.clear();
    d_ring_k_sc_.clear();
    d_ring_v_sc_.clear();
    shadow_sam_.reset();
    kv_ring_int8_ = false;
    nvfp4_all_active_ = false;
    loaded_ = false;
}

void DFlash2Drafter::reset_supplement() {
    if (!loaded_ || !h_supp_ids_) return;
    std::fill(supp_bitset_.begin(), supp_bitset_.end(), static_cast<uint8_t>(0u));
    supp_count_ = 0u;
    // Tekken specials [0..999] live inside [0..draft_vocab_limit), so no tail special seed is needed
    // unless vocab matches Qwen4's [248044..248108) layout.
    if (cfg_.vocab_size == 248320u && draft_vocab_limit_ > 0u) {
        constexpr uint32_t kQwenSpBase = 248044u;
        constexpr uint32_t kQwenSpCount = 64u;
        const uint32_t sp_end = std::min<uint32_t>(cfg_.vocab_size, kQwenSpBase + kQwenSpCount);
        for (uint32_t id = kQwenSpBase; id < sp_end && supp_count_ < kMaxSuppTokens; ++id) {
            if (id < draft_vocab_limit_) continue;
            h_supp_ids_[supp_count_++] = static_cast<int32_t>(id);
            supp_bitset_[id >> 3] |= static_cast<uint8_t>(1u << (id & 7u));
        }
    }
    supp_ring_cursor_ = supp_count_;
    supp_dirty_ = true;
}

void DFlash2Drafter::set_draft_vocab_limit(uint32_t limit) {
    if (limit == draft_vocab_limit_) return;
    draft_vocab_limit_ = limit;
    if (!loaded_ || !h_supp_ids_ || limit == 0u) return;
    uint32_t write_idx = 0u;
    for (uint32_t i = 0u; i < supp_count_; ++i) {
        const int32_t id = h_supp_ids_[i];
        if (id >= 0 && static_cast<uint32_t>(id) >= limit) {
            h_supp_ids_[write_idx++] = id;
        } else if (id >= 0 && static_cast<uint32_t>(id) < cfg_.vocab_size) {
            supp_bitset_[static_cast<uint32_t>(id) >> 3] &=
                static_cast<uint8_t>(~(1u << (static_cast<uint32_t>(id) & 7u)));
        }
    }
    supp_count_ = write_idx;
    if (supp_ring_cursor_ >= supp_count_) supp_ring_cursor_ = 0u;
    supp_dirty_ = true;
}

void DFlash2Drafter::add_supplement_tokens(const int32_t* ids, uint32_t count) {
    if (!loaded_ || !h_supp_ids_ || !ids || count == 0u || draft_vocab_limit_ == 0u) return;
    const uint32_t min_id = draft_vocab_limit_;
    const uint32_t vocab = cfg_.vocab_size;
    const uint32_t max_cap = std::min<uint32_t>(kMaxSuppTokens, kMaxDynamicSuppTokens + 64u);
    for (uint32_t i = 0u; i < count; ++i) {
        const int32_t tok = ids[i];
        if (tok < 0) continue;
        const uint32_t u = static_cast<uint32_t>(tok);
        if (u < min_id || u >= vocab) continue;
        const uint8_t bit = static_cast<uint8_t>(1u << (u & 7u));
        if ((supp_bitset_[u >> 3] & bit) != 0u) continue;

        if (supp_count_ < max_cap) {
            h_supp_ids_[supp_count_++] = tok;
            supp_bitset_[u >> 3] |= bit;
            supp_dirty_ = true;
        } else {
            if (supp_ring_cursor_ >= max_cap) supp_ring_cursor_ = 0u;
            const int32_t old = h_supp_ids_[supp_ring_cursor_];
            if (old >= 0 && static_cast<uint32_t>(old) < vocab) {
                supp_bitset_[static_cast<uint32_t>(old) >> 3] &=
                    static_cast<uint8_t>(~(1u << (static_cast<uint32_t>(old) & 7u)));
            }
            h_supp_ids_[supp_ring_cursor_] = tok;
            supp_bitset_[u >> 3] |= bit;
            supp_ring_cursor_ = (supp_ring_cursor_ + 1u) % max_cap;
            supp_dirty_ = true;
        }
    }
}

bool DFlash2Drafter::in_supplement(int32_t tok) const {
    if (!loaded_ || tok < 0) return false;
    const uint32_t u = static_cast<uint32_t>(tok);
    if (u >= cfg_.vocab_size || (u >> 3) >= supp_bitset_.size()) return false;
    return (supp_bitset_[u >> 3] & static_cast<uint8_t>(1u << (u & 7u))) != 0u;
}

bool DFlash2Drafter::load(const std::string& drafter_dir,
                          std::string& err,
                          int force_nvfp4_all,
                          int force_kv_int8) {
    using Clock = std::chrono::steady_clock;
    release();
    const auto t0 = Clock::now();

    if (!load_dflash2_model_config(drafter_dir, cfg_, err)) return false;

    SafeTensorsArchive ar;
    if (!ar.open(drafter_dir, err)) return false;

    const uint32_t H = cfg_.hidden_size;
    const uint32_t NT = static_cast<uint32_t>(cfg_.target_layer_ids.size());
    const uint32_t AQ = cfg_.num_attention_heads * cfg_.head_dim;
    const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
    const uint32_t FF = cfg_.intermediate_size;
    const uint32_t groups = H / cfg_.conv_group_size;
    const uint32_t conv_out = 2u * cfg_.conv_kernel_size * groups;

    // 1. Selector codebooks in Host RAM (0 MiB VRAM); prefer zero-sync GPU-mapped pinned RAM.
    const uint64_t cb_elems = static_cast<uint64_t>(cfg_.vocab_size) * cfg_.selector_rank;
    const uint64_t cb_bytes = cb_elems * sizeof(uint16_t);
    auto verify_cb = [&](const std::string& name) -> const TensorInfo* {
        const TensorInfo* t = ar.find(name);
        if (!t || t->dtype != DType::BF16 || static_cast<uint64_t>(t->numel()) != cb_elems) {
            err = "dflash2: missing or malformed codebook " + name;
            return nullptr;
        }
        return t;
    };
    const TensorInfo* t_pred = verify_cb("candidate_selector.predecessor_codebook");
    if (!t_pred) return false;
    const TensorInfo* t_succ = verify_cb("candidate_selector.successor_codebook");
    if (!t_succ) return false;

    const bool try_mapped = (cfg_.selector_rank == 256u) &&
                            (query_host_mem_available() > 2ull * cb_bytes + (512ull << 20));
    if (try_mapped) {
        std::string map_err;
        if (cuda_alloc_pinned_mapped(h_pred_cb_mapped_, d_pred_cb_mapped_, cb_bytes, map_err) &&
            cuda_alloc_pinned_mapped(h_succ_cb_mapped_, d_succ_cb_mapped_, cb_bytes, map_err)) {
            if (!ar.read_tensor(*t_pred, h_pred_cb_mapped_, err)) return false;
            if (!ar.read_tensor(*t_succ, h_succ_cb_mapped_, err)) return false;
            use_gpu_selector_ = true;
        } else {
            if (h_pred_cb_mapped_) {
                cuda_free_pinned_small(h_pred_cb_mapped_);
                h_pred_cb_mapped_ = nullptr;
                d_pred_cb_mapped_ = nullptr;
            }
            if (h_succ_cb_mapped_) {
                cuda_free_pinned_small(h_succ_cb_mapped_);
                h_succ_cb_mapped_ = nullptr;
                d_succ_cb_mapped_ = nullptr;
            }
            use_gpu_selector_ = false;
        }
    }
    if (!use_gpu_selector_) {
        host_pred_cb_.resize(static_cast<size_t>(cb_elems));
        host_succ_cb_.resize(static_cast<size_t>(cb_elems));
        if (!ar.read_tensor(*t_pred, host_pred_cb_.data(), err)) return false;
        if (!ar.read_tensor(*t_succ, host_succ_cb_.data(), err)) return false;
    }

    uint64_t free_b = 0ull, total_b = 0ull;
    std::string qerr;
    if (!query_vram_usage(free_b, total_b, qerr)) {
        dflash2_ops::clear_last_error();
        total_b = 0ull;
    }
    nvfp4_all_active_ = resolve_nvfp4_all_auto(force_nvfp4_all, cfg_, total_b);
    kv_ring_int8_ = resolve_kv_int8_auto(force_kv_int8, total_b);

    // 2. Allocate compact NVFP4 (4/6) [+ Q6_32 tiny on >= 16 GiB] weight VRAM arena.
    const DFlash2VramEstimate est = estimate_dflash2_vram(cfg_, nvfp4_all_active_, kv_ring_int8_);
    const uint64_t weights_cap = align_up(est.weights_bytes + (2ull << 20), 4096ull);
    if (!weights_vram_.init(weights_cap, err)) return false;

    {
        VramArena staging;
        const uint64_t max_bf16 = std::max<uint64_t>(
            static_cast<uint64_t>(H) * H * NT * 2ull,
            std::max<uint64_t>(static_cast<uint64_t>(FF) * H * 2ull, static_cast<uint64_t>(2u * KV) * H * 2ull)) + 4096ull;
        if (!staging.init(max_bf16, err)) return false;

        auto load_q6 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Q6Matrix& out) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[0]) != rows || static_cast<uint32_t>(t->shape[1]) != cols) {
                err = "dflash2: missing/mismatch Q6 tensor " + name;
                return false;
            }
            const uint8_t* ptr = ar.tensor_ptr(*t, err);
            if (!ptr) return false;
            staging.reset();
            void* tmp = staging.alloc(t->nbytes, 256);
            if (!cuda_copy_h2d(tmp, ptr, t->nbytes, err)) return false;
            out.rows = rows;
            out.cols = cols;
            out.blocks = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_q6_32(tmp, out.blocks, out.row_scales, rows, cols, err);
        };

        auto load_q6_pair = [&](const std::string& name_a, const std::string& name_b,
                                uint32_t rows_each, uint32_t cols, ops::Q6Matrix& out) -> bool {
            const TensorInfo* ta = ar.find(name_a);
            const TensorInfo* tb = ar.find(name_b);
            if (!ta || !tb || ta->dtype != DType::BF16 || tb->dtype != DType::BF16 ||
                ta->shape.size() != 2 || tb->shape.size() != 2 ||
                static_cast<uint32_t>(ta->shape[0]) != rows_each || static_cast<uint32_t>(ta->shape[1]) != cols ||
                static_cast<uint32_t>(tb->shape[0]) != rows_each || static_cast<uint32_t>(tb->shape[1]) != cols) {
                err = "dflash2: missing/mismatch Q6 pair " + name_a + " / " + name_b;
                return false;
            }
            const uint8_t* ptr_a = ar.tensor_ptr(*ta, err);
            if (!ptr_a) return false;
            const uint8_t* ptr_b = ar.tensor_ptr(*tb, err);
            if (!ptr_b) return false;
            staging.reset();
            auto* tmp = static_cast<uint8_t*>(staging.alloc(ta->nbytes + tb->nbytes, 256));
            if (!cuda_copy_h2d(tmp, ptr_a, ta->nbytes, err)) return false;
            if (!cuda_copy_h2d(tmp + ta->nbytes, ptr_b, tb->nbytes, err)) return false;
            out.rows = 2u * rows_each;
            out.cols = cols;
            out.blocks = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_q6_32(tmp, out.blocks, out.row_scales, out.rows, cols, err);
        };

        auto load_nvfp4 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Nvfp4Matrix& out) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[0]) != rows || static_cast<uint32_t>(t->shape[1]) != cols) {
                err = "dflash2: missing/mismatch NVFP4 tensor " + name;
                return false;
            }
            const uint8_t* ptr = ar.tensor_ptr(*t, err);
            if (!ptr) return false;
            staging.reset();
            void* tmp = staging.alloc(t->nbytes, 256);
            if (!cuda_copy_h2d(tmp, ptr, t->nbytes, err)) return false;
            out.rows = rows;
            out.cols = cols;
            out.data = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.group_scales = static_cast<uint8_t*>(weights_vram_.alloc(out.group_scale_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_nvfp4_mse(tmp, out.data, out.group_scales, out.row_scales, rows, cols, err);
        };

        auto load_nvfp4_pair = [&](const std::string& name_a, const std::string& name_b,
                                   uint32_t rows_each, uint32_t cols, ops::Nvfp4Matrix& out) -> bool {
            const TensorInfo* ta = ar.find(name_a);
            const TensorInfo* tb = ar.find(name_b);
            if (!ta || !tb || ta->dtype != DType::BF16 || tb->dtype != DType::BF16 ||
                ta->shape.size() != 2 || tb->shape.size() != 2 ||
                static_cast<uint32_t>(ta->shape[0]) != rows_each || static_cast<uint32_t>(ta->shape[1]) != cols ||
                static_cast<uint32_t>(tb->shape[0]) != rows_each || static_cast<uint32_t>(tb->shape[1]) != cols) {
                err = "dflash2: missing/mismatch NVFP4 pair " + name_a + " / " + name_b;
                return false;
            }
            const uint8_t* ptr_a = ar.tensor_ptr(*ta, err);
            if (!ptr_a) return false;
            const uint8_t* ptr_b = ar.tensor_ptr(*tb, err);
            if (!ptr_b) return false;
            staging.reset();
            auto* tmp = static_cast<uint8_t*>(staging.alloc(ta->nbytes + tb->nbytes, 256));
            if (!cuda_copy_h2d(tmp, ptr_a, ta->nbytes, err)) return false;
            if (!cuda_copy_h2d(tmp + ta->nbytes, ptr_b, tb->nbytes, err)) return false;
            out.rows = 2u * rows_each;
            out.cols = cols;
            out.data = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.group_scales = static_cast<uint8_t*>(weights_vram_.alloc(out.group_scale_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_nvfp4_mse(tmp, out.data, out.group_scales, out.row_scales, out.rows, cols, err);
        };

        auto load_f32 = [&](const std::string& name, uint64_t expected_elems, float*& out_dev) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || (t->dtype != DType::BF16 && t->dtype != DType::F32) ||
                static_cast<uint64_t>(t->numel()) != expected_elems) {
                err = "dflash2: missing/mismatch F32 tensor " + name;
                return false;
            }
            const uint8_t* ptr = ar.tensor_ptr(*t, err);
            if (!ptr) return false;
            std::vector<float> host(static_cast<size_t>(expected_elems));
            if (t->dtype == DType::BF16) {
                const auto* src = reinterpret_cast<const uint16_t*>(ptr);
                for (size_t i = 0; i < host.size(); ++i) host[i] = bf16_to_f32_host(src[i]);
            } else {
                std::memcpy(host.data(), ptr, expected_elems * sizeof(float));
            }
            out_dev = static_cast<float*>(weights_vram_.alloc(expected_elems * sizeof(float), 256));
            return cuda_copy_h2d(out_dev, host.data(), expected_elems * sizeof(float), err);
        };

        if (nvfp4_all_active_) {
            if (!load_nvfp4("fc.weight", H, H * NT, fc_fp4_)) return false;
            if (!load_nvfp4("candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, sel_h_fp4_)) return false;
        } else {
            if (!load_q6("fc.weight", H, H * NT, fc_)) return false;
            if (!load_q6("candidate_selector.hidden_projection.weight", cfg_.selector_rank, H, sel_h_)) return false;
        }
        if (!load_f32("hidden_norm.weight", H, hidden_norm_)) return false;
        if (!load_f32("norm.weight", H, norm_)) return false;

        layers_.resize(cfg_.num_hidden_layers);
        const uint64_t base_k_elems = 2ull * cfg_.conv_kernel_size * H;
        for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = layers_[l];
            if (!load_nvfp4(p + "self_attn.q_proj.weight", AQ, H, L.q)) return false;
            if (nvfp4_all_active_) {
                if (!load_nvfp4_pair(p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", KV, H, L.kv_fp4))
                    return false;
            } else {
                if (!load_q6_pair(p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight", KV, H, L.kv))
                    return false;
            }
            if (!load_nvfp4(p + "self_attn.o_proj.weight", H, AQ, L.o)) return false;
            if (!load_nvfp4(p + "mlp.gate_proj.weight", FF, H, L.gate)) return false;
            if (!load_nvfp4(p + "mlp.up_proj.weight", FF, H, L.up)) return false;
            if (!load_nvfp4(p + "mlp.down_proj.weight", H, FF, L.down)) return false;
            if (nvfp4_all_active_) {
                if (!load_nvfp4(p + "attention_conv.kernel_projection.weight", conv_out, H, L.conv_a_fp4)) return false;
                if (!load_nvfp4(p + "mlp_conv.kernel_projection.weight", conv_out, H, L.conv_f_fp4)) return false;
            } else {
                if (!load_q6(p + "attention_conv.kernel_projection.weight", conv_out, H, L.conv_a)) return false;
                if (!load_q6(p + "mlp_conv.kernel_projection.weight", conv_out, H, L.conv_f)) return false;
            }
            if (!load_f32(p + "input_layernorm.weight", H, L.input_ln)) return false;
            if (!load_f32(p + "post_attention_layernorm.weight", H, L.post_ln)) return false;
            if (!load_f32(p + "self_attn.q_norm.weight", cfg_.head_dim, L.q_norm)) return false;
            if (!load_f32(p + "self_attn.k_norm.weight", cfg_.head_dim, L.k_norm)) return false;
            if (!load_f32(p + "attention_conv.base_kernel", base_k_elems, L.base_a)) return false;
            if (!load_f32(p + "mlp_conv.base_kernel", base_k_elems, L.base_f)) return false;
        }
        if (!cuda_sync(err)) return false;
    }
    // Evict DFlash2 mmap page cache before trunk init_store() queries MemAvailable.
    for (uint32_t s = 0u; s < static_cast<uint32_t>(ar.shards().size()); ++s) {
        ar.unmap_shard(s, /*evict_page_cache=*/true);
    }
    ar.close();

    // 3. Allocate runtime VRAM (bounded sliding-window KV ring + taps + activations).
    const DFlash2RuntimeLayout rlay = compute_dflash2_runtime_layout(cfg_, kv_ring_int8_);
    if (rlay.used_bytes > rlay.cap_bytes) {
        err = "dflash2: runtime VRAM layout overflow";
        return false;
    }
    ring_cap_ = rlay.ring_cap;
    if (!runtime_vram_.init(rlay.cap_bytes, err)) return false;

    d_ring_base_ = runtime_vram_.base();
    d_ring_k_.resize(cfg_.num_hidden_layers);
    d_ring_v_.resize(cfg_.num_hidden_layers);
    d_ring_k_sc_.assign(cfg_.num_hidden_layers, nullptr);
    d_ring_v_sc_.assign(cfg_.num_hidden_layers, nullptr);
    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        d_ring_k_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(rlay.ring_plane_bytes, 256));
        d_ring_v_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(rlay.ring_plane_bytes, 256));
        if (kv_ring_int8_) {
            d_ring_k_sc_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(rlay.scale_plane_bytes, 256));
            d_ring_v_sc_[l] = static_cast<uint16_t*>(runtime_vram_.alloc(rlay.scale_plane_bytes, 256));
        }
    }
    ring_total_bytes_ = runtime_vram_.used();

    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    const uint32_t B = cfg_.block_size;
    d_taps_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * NT * H);
    d_ctx_raw_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * H);
    d_ctx_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * H);
    d_kvb_ = alloc_f32(static_cast<uint64_t>(kMaxTapBatch) * 2u * KV);

    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(B) * H * sizeof(uint16_t), 256));
    d_x_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_xn_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_bh_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_dyn_ = alloc_f32(static_cast<uint64_t>(B) * conv_out);
    d_q_ = alloc_f32(static_cast<uint64_t>(B) * AQ);
    d_qo_ = alloc_f32(static_cast<uint64_t>(B) * AQ);
    d_ao_ = alloc_f32(static_cast<uint64_t>(B) * AQ);
    d_tmp_ = alloc_f32(static_cast<uint64_t>(B) * H);
    d_gate_ = alloc_f32(static_cast<uint64_t>(B) * FF);
    d_up_ = alloc_f32(static_cast<uint64_t>(B) * FF);
    d_mlp_h_ = alloc_f32(static_cast<uint64_t>(B) * FF);
    d_sel_h_out_ = alloc_f32(static_cast<uint64_t>(B) * cfg_.selector_rank);
    d_cand_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(B) * DraftPosDist::kMaxK * sizeof(int32_t), 256));
    d_cand_lp_ = alloc_f32(static_cast<uint64_t>(B) * DraftPosDist::kMaxK);
    d_cand_lse_ = alloc_f32(B);
    d_draft_dists_ = static_cast<DraftPosDist*>(runtime_vram_.alloc(16ull * sizeof(DraftPosDist), 256));
    d_topk_scratch_ = alloc_f32(dflash2_ops::topk_logprobs_scratch_floats(B, cfg_.vocab_size, DraftPosDist::kMaxK));
    d_sp_logits_ = alloc_f32(static_cast<uint64_t>(B) * kMaxSuppTokens);

    auto* d_ctrl = static_cast<uint8_t*>(runtime_vram_.alloc(768ull, 256));
    d_anchor_pos_ = reinterpret_cast<int32_t*>(d_ctrl + 0);
    d_commit_meta_ = reinterpret_cast<DFlashCommitMeta*>(d_ctrl + 256);
    d_stoch_params_ = reinterpret_cast<DraftStochParams*>(d_ctrl + 512);
    d_supp_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxSuppTokens) * sizeof(int32_t), 256));
    d_supp_count_ = static_cast<uint32_t*>(runtime_vram_.alloc(256ull, 256));

    auto* d_out = static_cast<uint8_t*>(runtime_vram_.alloc(512ull, 256));
    d_out_draft_ = reinterpret_cast<int32_t*>(d_out + 0);
    d_out_probs_ = reinterpret_cast<float*>(d_out_draft_ + 16);
    d_out_conf_ = d_out_probs_ + 16;

    const DFlash2PinnedLayout play = compute_dflash2_pinned_layout(B, H, cfg_.selector_rank, kMaxSuppTokens);
    if (!cuda_alloc_pinned_small(h_pinned_, play.alloc_bytes, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_);
    h_emb_ = reinterpret_cast<uint16_t*>(hb + play.off_emb);
    h_cand_ids_ = reinterpret_cast<int32_t*>(hb + play.off_cand_ids);
    h_cand_lp_ = reinterpret_cast<float*>(hb + play.off_cand_lp);
    h_sel_h_ = reinterpret_cast<float*>(hb + play.off_sel_h);
    h_supp_ids_ = reinterpret_cast<int32_t*>(hb + play.off_supp_ids);
    h_supp_count_ = reinterpret_cast<uint32_t*>(hb + play.off_supp_cnt);
    h_out_draft_ = reinterpret_cast<int32_t*>(hb + play.off_out_slab);
    h_out_probs_ = reinterpret_cast<float*>(h_out_draft_ + 16);
    h_out_conf_ = h_out_probs_ + 16;
    h_cand_lse_ = reinterpret_cast<float*>(hb + play.off_cand_lse);
    h_anchor_pos_ = reinterpret_cast<int32_t*>(hb + play.off_ctrl_slab + 0);
    h_commit_meta_ = reinterpret_cast<DFlashCommitMeta*>(hb + play.off_ctrl_slab + 256);
    h_stoch_params_ = reinterpret_cast<DraftStochParams*>(hb + play.off_ctrl_slab + 512);

    if (!cuda_memset_zero(d_ring_base_, ring_total_bytes_, err)) return false;
    if (!cuda_sync(err)) return false;
    promote_selector_codebooks_to_vram(cb_bytes);

    if (cfg_.vocab_size >= 65536u) {
        const uint32_t def_lim = (cfg_.vocab_size == 248320u) ? 40960u : 65536u;
        draft_vocab_limit_ = std::min<uint32_t>(def_lim, cfg_.vocab_size);
    } else {
        draft_vocab_limit_ = 0u;  // Small synthetic test vocab scores full vocab unless caller overrides.
    }
    fixed_mult_override_ = env::parse_env_f32("EXTENSA_DFLASH_FIXED_MULT", 0.0f, 0.0f, 2.0f, true);
    supp_bitset_.assign((cfg_.vocab_size + 7u) / 8u, static_cast<uint8_t>(0u));
    pending_commit_ = {};
    shadow_sam_.reset();
    loaded_ = true;
    reset_supplement();
    load_sec_ = std::chrono::duration<double>(Clock::now() - t0).count();
    return true;
}

bool DFlash2Drafter::reset(void* stream, std::string& err) {
    if (!loaded_) return true;
    reset_supplement();
    cost_model_greedy_.reset_acceptance();
    cost_model_stoch_.reset_acceptance();
    sam_skip_greedy_.reset();
    sam_skip_stoch_.reset();
    shadow_sam_.reset();
    pending_commit_ = {};
    return cuda_memset_zero_async(d_ring_base_, ring_total_bytes_, stream, err);
}

int DFlash2Drafter::tap_slot(uint32_t target_layer_id) const {
    for (size_t i = 0; i < cfg_.target_layer_ids.size(); ++i) {
        if (cfg_.target_layer_ids[i] == target_layer_id) return static_cast<int>(i);
    }
    return -1;
}

bool DFlash2Drafter::record_tap(const float* hidden_dev, uint32_t batch, uint32_t slot, void* stream, std::string& err) {
    if (!loaded_ || batch == 0u) return true;
    if (batch > kMaxTapBatch || slot >= cfg_.target_layer_ids.size()) {
        err = "dflash2: record_tap out of range";
        return false;
    }
    return dflash2_ops::tap_copy(
        hidden_dev, d_taps_, batch, static_cast<uint32_t>(cfg_.target_layer_ids.size()), slot, cfg_.hidden_size, stream, err);
}

bool DFlash2Drafter::commit_from_taps(const float* taps_dev, uint32_t count, int32_t pos0, void* stream, std::string& err) {
    if (!loaded_ || count == 0u) return true;
    if (count > kMaxTapBatch) {
        err = "dflash2: commit count exceeds kMaxTapBatch";
        return false;
    }
    const uint32_t H = cfg_.hidden_size;
    const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;

    if (nvfp4_all_active_) {
        if (!dflash2_ops::nvfp4_gemv_batch(fc_fp4_, taps_dev, nullptr, d_ctx_raw_, count, stream, err)) return false;
    } else {
        if (!ops::gemv_q6_batch(fc_, taps_dev, d_ctx_raw_, count, stream, err)) return false;
    }
    if (!dflash2_ops::rmsnorm_rows(d_ctx_raw_, hidden_norm_, d_ctx_, count, H, cfg_.rms_norm_eps, stream, err)) return false;

    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        const auto& L = layers_[l];
        if (nvfp4_all_active_) {
            if (!dflash2_ops::nvfp4_gemv_batch(L.kv_fp4, d_ctx_, nullptr, d_kvb_, count, stream, err)) return false;
        } else {
            if (!ops::gemv_q6_batch(L.kv, d_ctx_, d_kvb_, count, stream, err)) return false;
        }
        if (!dflash2_ops::qk_rope_ring_write(nullptr, d_kvb_, d_kvb_ + KV, nullptr, L.k_norm, nullptr,
                                             d_ring_k_[l], d_ring_v_[l], count, pos0, ring_cap_,
                                             0u, cfg_.num_key_value_heads, cfg_.head_dim,
                                             cfg_.rms_norm_eps, cfg_.rope_theta, !cfg_.has_no_rope(l), stream, err,
                                             nullptr, 2u * KV, d_ring_k_sc_[l], d_ring_v_sc_[l])) {
            return false;
        }
    }
    return true;
}

bool DFlash2Drafter::commit(uint32_t count,
                            int32_t pos0,
                            void* stream,
                            std::string& err,
                            uint32_t branch_b_start,
                            uint64_t path_packed) {
    if (!loaded_ || count == 0u) return true;
    if (path_packed != 0ull && count <= 16u) {
        const uint32_t row_floats = static_cast<uint32_t>(cfg_.target_layer_ids.size()) * cfg_.hidden_size;
        DFlashCommitMeta meta{};
        meta.count = count;
        meta.pos0 = pos0;
        meta.path_packed = path_packed;
        meta.branch_b_start = branch_b_start;
        *h_commit_meta_ = meta;
        if (!cuda_copy_h2d_async(d_commit_meta_, h_commit_meta_, sizeof(DFlashCommitMeta), stream, err)) return false;
        float* compacted = d_taps_ + static_cast<size_t>(16u) * row_floats;
        if (!dflash2_ops::compact_taps_by_meta(d_taps_, compacted, d_commit_meta_, count, row_floats, stream, err))
            return false;
        return commit_from_taps(compacted, count, pos0, stream, err);
    }
    if (branch_b_start > 1u && count > 1u) {
        const uint64_t row_bytes =
            static_cast<uint64_t>(cfg_.target_layer_ids.size()) * cfg_.hidden_size * sizeof(float);
        if (!cuda_copy_d2d_async(reinterpret_cast<uint8_t*>(d_taps_) + row_bytes,
                                 reinterpret_cast<const uint8_t*>(d_taps_) + static_cast<uint64_t>(branch_b_start) * row_bytes,
                                 static_cast<uint64_t>(count - 1u) * row_bytes, stream, err)) {
            return false;
        }
    }
    return commit_from_taps(d_taps_, count, pos0, stream, err);
}

bool DFlash2Drafter::defer_commit(uint32_t count,
                                  int32_t pos0,
                                  void* stream,
                                  std::string& err,
                                  uint32_t branch_b_start,
                                  uint64_t path_packed) {
    if (!loaded_ || count == 0u) return true;
    if (pending_commit_.count > 0u) {
        if (!flush_pending_commit(stream, err)) return false;
    }
    if (count <= 8u) {
        pending_commit_.count = count;
        pending_commit_.pos0 = pos0;
        pending_commit_.branch_b_start = branch_b_start;
        pending_commit_.path_packed = path_packed;
        return true;
    }
    return commit(count, pos0, stream, err, branch_b_start, path_packed);
}

bool DFlash2Drafter::flush_pending_commit(void* stream, std::string& err) {
    if (!loaded_ || pending_commit_.count == 0u) {
        pending_commit_ = {};
        return true;
    }
    const DFlashCommitMeta m = pending_commit_;
    pending_commit_ = {};
    return commit(m.count, m.pos0, stream, err, m.branch_b_start, m.path_packed);
}

bool DFlash2Drafter::draft(const DFlash2DraftRequest& req,
                           const DFlash2TargetView& target,
                           float* d_logits_buf,
                           void* stream,
                           DFlash2DraftOutput& out,
                           std::string& err) {
    out.gpu_stoch_used = false;
    if (!loaded_) {
        err = "dflash2: drafter not loaded";
        return false;
    }
    if (!target.lm_head || !d_logits_buf || !out.draft_tokens) {
        err = "dflash2: null target lm_head, logits buffer, or output pointer";
        return false;
    }
    if (!target.host_embed_table && !target.fetch_embed_row) {
        err = "dflash2: target view requires host_embed_table or fetch_embed_row";
        return false;
    }

    uint32_t B = (req.exec_block_size > 0u) ? std::min<uint32_t>(req.exec_block_size, cfg_.block_size) : cfg_.active_block_size;
    if (!cfg_.is_causal) B = cfg_.block_size;  // Non-causal checkpoints require full block_size.
    if (B < 2u) {
        err = "dflash2: exec_block_size must be >= 2";
        return false;
    }
    const uint32_t D1 = B - 1u;
    const uint32_t H = cfg_.hidden_size;
    const uint32_t groups = H / cfg_.conv_group_size;
    const uint32_t conv_out = 2u * cfg_.conv_kernel_size * groups;

    auto read_emb = [&](int32_t tok_id, uint16_t* dst) -> bool {
        if (target.host_embed_table != nullptr) {
            if (tok_id < 0 || (target.embed_vocab_size > 0u && static_cast<uint32_t>(tok_id) >= target.embed_vocab_size)) {
                err = "dflash2: embed token ID out of range";
                return false;
            }
            std::memcpy(dst, target.host_embed_table + static_cast<size_t>(tok_id) * H, static_cast<size_t>(H) * sizeof(uint16_t));
            return true;
        }
        if (!target.fetch_embed_row(target.fetch_ctx, tok_id, dst)) {
            err = "dflash2: fetch_embed_row failed";
            return false;
        }
        return true;
    };

    const void* emb_key = target.host_embed_table ? static_cast<const void*>(target.host_embed_table)
                                                  : static_cast<const void*>(target.fetch_ctx);
    if (!read_emb(req.anchor_tok, h_emb_)) return false;
    if (mask_init_key_ != emb_key || mask_init_block_ < B) {
        std::vector<uint16_t> mask_row(H);
        if (!read_emb(cfg_.mask_token_id, mask_row.data())) return false;
        for (uint32_t t = 1u; t < B; ++t) {
            std::memcpy(h_emb_ + static_cast<size_t>(t) * H, mask_row.data(), static_cast<size_t>(H) * sizeof(uint16_t));
        }
        if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(B) * H * sizeof(uint16_t), stream, err))
            return false;
        mask_init_key_ = emb_key;
        mask_init_block_ = B;
    } else {
        if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t), stream, err))
            return false;
    }

    h_anchor_pos_[0] = req.pos;
    h_anchor_pos_[1] = req.anchor_tok;

    const ops::Q6Matrix& lm_head = *target.lm_head;
    const bool use_pruned =
        (draft_vocab_limit_ > 0u && draft_vocab_limit_ < lm_head.rows && lm_head.bf16_ref == nullptr);
    const uint32_t eff_vocab = use_pruned ? draft_vocab_limit_ : lm_head.rows;

    if (use_pruned && supp_dirty_) {
        *h_supp_count_ = supp_count_;
        if (supp_count_ > 0u) {
            if (!cuda_copy_h2d_async(d_supp_ids_, h_supp_ids_,
                                     static_cast<uint64_t>(supp_count_) * sizeof(int32_t), stream, err)) {
                return false;
            }
        }
        if (!cuda_copy_h2d_async(d_supp_count_, h_supp_count_, sizeof(uint32_t), stream, err)) return false;
        supp_dirty_ = false;
    }

    const bool stochastic = (req.temperature > 0.0f);
    const bool gpu_sel_active = use_gpu_selector_;
    const uint32_t k_cand = cfg_.selector_top_k;
    const uint32_t eff_k = std::min<uint32_t>(
        std::max<uint32_t>(req.target_top_k > 0u ? req.target_top_k : k_cand, 1u), k_cand);
    const float eff_fixed_mult = (req.fixed_mult > 0.0f) ? req.fixed_mult : fixed_mult_override_;

    if (stochastic && gpu_sel_active) {
        DraftStochParams sp{};
        sp.seed = req.seed;
        sp.base_pos = req.pos;
        sp.target_temp = req.temperature;
        sp.top_p = req.top_p;
        sp.eff_k = eff_k;
        sp.eff_k_p0 = eff_k;
        sp.beta_low_h = req.beta_low_h;
        sp.beta_high_h = req.beta_high_h;
        sp.fixed_mult = eff_fixed_mult;
        sp.beta_low_h_p1 = req.beta_low_h;
        sp.beta_high_h_p1 = req.beta_high_h;
        *h_stoch_params_ = sp;
    }

    const bool fused_commit = (pending_commit_.count > 0u && pending_commit_.count <= 8u);
    if (fused_commit) {
        *h_commit_meta_ = pending_commit_;
        pending_commit_ = {};
    } else if (pending_commit_.count > 8u) {
        if (!flush_pending_commit(stream, err)) return false;
    }

    const uint64_t ctrl_bytes = (stochastic && gpu_sel_active)
        ? (512ull + sizeof(DraftStochParams))
        : (fused_commit ? (256ull + sizeof(DFlashCommitMeta)) : (2ull * sizeof(int32_t)));
    if (!cuda_copy_h2d_async(d_anchor_pos_, h_anchor_pos_, ctrl_bytes, stream, err)) return false;

    const bool pdl_active = pdl_enabled();
    void* graph_exec = nullptr;
    for (const auto& g : draft_graphs_) {
        if (g.lm_head == static_cast<const void*>(lm_head.blocks) &&
            g.eff_vocab == eff_vocab &&
            g.exec_block == B &&
            g.logits == static_cast<const void*>(d_logits_buf) &&
            g.stream == stream &&
            g.gpu_sel == gpu_sel_active &&
            g.stochastic == stochastic &&
            g.pdl_active == pdl_active &&
            g.fused_commit == fused_commit) {
            graph_exec = g.exec;
            break;
        }
    }

    if (!graph_exec) {
        if (!cuda_stream_sync(stream, err)) return false;
        if (!cuda_stream_begin_capture(stream, err)) return false;

        auto record_body = [&]() -> bool {
            const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
            const bool fast_tc = dflash2_ops::fast_tc_supported() &&
                                 ((H & 127u) == 0u) && ((cfg_.intermediate_size & 127u) == 0u) &&
                                 (cfg_.intermediate_size >= H);
            uint16_t* d_xn_f16 = fast_tc ? reinterpret_cast<uint16_t*>(d_up_) : nullptr;
            uint16_t* d_bh_f16 = fast_tc ? reinterpret_cast<uint16_t*>(d_gate_) : nullptr;
            uint16_t* d_ao_f16 = fast_tc ? reinterpret_cast<uint16_t*>(d_ao_) : nullptr;
            uint16_t* d_mlp_h_f16 = fast_tc ? reinterpret_cast<uint16_t*>(d_mlp_h_) : nullptr;

            if (fused_commit) {
                constexpr uint32_t kCommitBatch = 8u;
                const uint32_t row_floats = static_cast<uint32_t>(cfg_.target_layer_ids.size()) * H;
                float* compacted_taps = d_taps_ + static_cast<size_t>(16u) * row_floats;
                if (!dflash2_ops::compact_taps_by_meta(d_taps_, compacted_taps, d_commit_meta_,
                                                       kCommitBatch, row_floats, stream, err)) {
                    return false;
                }
                if (nvfp4_all_active_) {
                    if (!dflash2_ops::nvfp4_gemv_batch(fc_fp4_, compacted_taps, nullptr, d_ctx_raw_, kCommitBatch, stream, err))
                        return false;
                } else {
                    if (!ops::gemv_q6_batch(fc_, compacted_taps, d_ctx_raw_, kCommitBatch, stream, err)) return false;
                }
                if (!dflash2_ops::rmsnorm_rows(d_ctx_raw_, hidden_norm_, d_ctx_, kCommitBatch, H,
                                               cfg_.rms_norm_eps, stream, err)) {
                    return false;
                }
                for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
                    const auto& L = layers_[l];
                    if (nvfp4_all_active_) {
                        if (!dflash2_ops::nvfp4_gemv_batch(L.kv_fp4, d_ctx_, nullptr, d_kvb_, kCommitBatch, stream, err))
                            return false;
                    } else {
                        if (!ops::gemv_q6_batch(L.kv, d_ctx_, d_kvb_, kCommitBatch, stream, err)) return false;
                    }
                    if (!dflash2_ops::qk_rope_ring_write(nullptr, d_kvb_, d_kvb_ + KV, nullptr, L.k_norm, nullptr,
                                                         d_ring_k_[l], d_ring_v_[l], kCommitBatch, 0, ring_cap_,
                                                         0u, cfg_.num_key_value_heads, cfg_.head_dim,
                                                         cfg_.rms_norm_eps, cfg_.rope_theta, !cfg_.has_no_rope(l),
                                                         stream, err, &d_commit_meta_->pos0, 2u * KV,
                                                         d_ring_k_sc_[l], d_ring_v_sc_[l], &d_commit_meta_->count)) {
                        return false;
                    }
                }
            }

            if (!dflash2_ops::bf16_to_f32_rmsnorm(d_emb_bf16_, layers_[0].input_ln, d_x_, d_xn_,
                                                  B, H, cfg_.rms_norm_eps, stream, err, d_xn_f16)) {
                return false;
            }

            for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
                const auto& L = layers_[l];
                if (nvfp4_all_active_) {
                    if (!dflash2_ops::nvfp4_gemv_batch(L.conv_a_fp4, d_xn_, d_xn_f16, d_dyn_, B, stream, err)) return false;
                } else {
                    if (!ops::gemv_q6_batch(L.conv_a, d_xn_, d_dyn_, B, stream, err, d_xn_f16)) return false;
                }
                if (!dflash2_ops::dyn_conv(d_xn_, d_dyn_, conv_out, L.base_a, d_bh_,
                                           B, H, cfg_.conv_kernel_size, cfg_.conv_group_size, stream, err, d_bh_f16)) {
                    return false;
                }
                if (!dflash2_ops::nvfp4_gemv_batch(L.q, d_bh_, d_bh_f16, d_q_, B, stream, err)) return false;
                if (nvfp4_all_active_) {
                    if (!dflash2_ops::nvfp4_gemv_batch(L.kv_fp4, d_bh_, d_bh_f16, d_kvb_, B, stream, err)) return false;
                } else {
                    if (!ops::gemv_q6_batch(L.kv, d_bh_, d_kvb_, B, stream, err, d_bh_f16)) return false;
                }
                if (!dflash2_ops::qk_rope_ring_write(d_q_, d_kvb_, d_kvb_ + KV, L.q_norm, L.k_norm, d_qo_,
                                                     d_ring_k_[l], d_ring_v_[l], B, 0, ring_cap_,
                                                     cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                                                     cfg_.rms_norm_eps, cfg_.rope_theta, !cfg_.has_no_rope(l), stream, err,
                                                     d_anchor_pos_, 2u * KV, d_ring_k_sc_[l], d_ring_v_sc_[l])) {
                    return false;
                }
                const uint32_t eff_win = cfg_.is_full_attn(l) ? 0u : cfg_.sliding_window;
                if (!dflash2_ops::sliding_window_gqa(d_qo_, d_ring_k_[l], d_ring_v_[l],
                                                     fast_tc ? nullptr : d_ao_,
                                                     B, 0, eff_win, ring_cap_, cfg_.is_causal,
                                                     cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim,
                                                     stream, err, d_anchor_pos_, d_ring_k_sc_[l], d_ring_v_sc_[l],
                                                     fast_tc ? d_ao_f16 : nullptr)) {
                    return false;
                }
                if (!dflash2_ops::nvfp4_gemv_batch(L.o, d_ao_, fast_tc ? d_ao_f16 : nullptr, d_tmp_, B, stream, err)) {
                    return false;
                }
                const uint32_t post_dyn_off = cfg_.conv_kernel_size * groups;
                const uint32_t post_base_off = cfg_.conv_kernel_size * H;
                if (!dflash2_ops::dyn_conv_add_rmsnorm(d_tmp_, d_dyn_ + post_dyn_off, conv_out, L.base_a + post_base_off,
                                                       d_x_, L.post_ln, d_xn_, B, H, cfg_.conv_kernel_size,
                                                       cfg_.conv_group_size, cfg_.rms_norm_eps, 0u, stream, err, d_xn_f16)) {
                    return false;
                }

                const bool is_last = (l + 1u == cfg_.num_hidden_layers);
                const float* next_ln = is_last ? norm_ : layers_[l + 1u].input_ln;
                const uint32_t out_row_start = is_last ? 1u : 0u;
                if (nvfp4_all_active_) {
                    if (!dflash2_ops::nvfp4_gemv_batch(L.conv_f_fp4, d_xn_, d_xn_f16, d_dyn_, B, stream, err)) return false;
                } else {
                    if (!ops::gemv_q6_batch(L.conv_f, d_xn_, d_dyn_, B, stream, err, d_xn_f16)) return false;
                }
                if (!dflash2_ops::dyn_conv(d_xn_, d_dyn_, conv_out, L.base_f, d_bh_,
                                           B, H, cfg_.conv_kernel_size, cfg_.conv_group_size, stream, err, d_bh_f16)) {
                    return false;
                }
                if (!dflash2_ops::nvfp4_gate_up_swiglu_batch(L.gate, L.up, d_bh_, d_bh_f16,
                                                             fast_tc ? nullptr : d_mlp_h_,
                                                             fast_tc ? d_mlp_h_f16 : nullptr, B, stream, err)) {
                    return false;
                }
                if (!dflash2_ops::nvfp4_gemv_batch(L.down, d_mlp_h_, fast_tc ? d_mlp_h_f16 : nullptr, d_tmp_, B, stream, err)) {
                    return false;
                }
                if (!dflash2_ops::dyn_conv_add_rmsnorm(d_tmp_, d_dyn_ + post_dyn_off, conv_out, L.base_f + post_base_off,
                                                       d_x_, next_ln, d_xn_, B, H, cfg_.conv_kernel_size,
                                                       cfg_.conv_group_size, cfg_.rms_norm_eps, out_row_start,
                                                       stream, err, d_xn_f16)) {
                    return false;
                }
            }

            // Score draft rows [1..B-1] via selector hidden proj + pruned/supplemented target lm_head.
            if (nvfp4_all_active_) {
                if (!dflash2_ops::nvfp4_gemv_batch(sel_h_fp4_, d_xn_, d_xn_f16, d_sel_h_out_, D1, stream, err)) return false;
            } else {
                if (!ops::gemv_q6_batch(sel_h_, d_xn_, d_sel_h_out_, D1, stream, err, d_xn_f16)) return false;
            }

            if (use_pruned) {
                ops::Q6Matrix lm_lo = lm_head;
                lm_lo.rows = eff_vocab;
                if (!ops::gemv_q6_batch(lm_lo, d_xn_, d_logits_buf, D1, stream, err, d_xn_f16)) return false;
                if (!ops::gemv_q6_gather_batch(lm_head, d_supp_ids_, d_supp_count_, kMaxSuppTokens,
                                               d_xn_, d_sp_logits_, D1, stream, err)) {
                    return false;
                }
                if (!dflash2_ops::topk_logprobs(d_logits_buf, D1, eff_vocab, k_cand,
                                                d_topk_scratch_, d_cand_ids_, d_cand_lp_, stream, err,
                                                d_sp_logits_, kMaxSuppTokens, d_supp_ids_, d_supp_count_,
                                                lm_head.rows, stochastic ? d_cand_lse_ : nullptr,
                                                cfg_.output_multiplier)) {
                    return false;
                }
            } else {
                if (!ops::gemv_q6_batch(lm_head, d_xn_, d_logits_buf, D1, stream, err, d_xn_f16)) return false;
                if (!dflash2_ops::topk_logprobs(d_logits_buf, D1, lm_head.rows, k_cand,
                                                d_topk_scratch_, d_cand_ids_, d_cand_lp_, stream, err,
                                                nullptr, 0u, nullptr, nullptr, 0u,
                                                stochastic ? d_cand_lse_ : nullptr, cfg_.output_multiplier)) {
                    return false;
                }
            }

            if (gpu_sel_active) {
                if (stochastic) {
                    if (!dflash2_ops::lazy_sample_candidate_path(
                            d_cand_ids_, d_cand_lp_, d_sel_h_out_, selector_pred_cb_dev(), selector_succ_cb_dev(),
                            d_anchor_pos_ + 1, d_stoch_params_, D1, k_cand, cfg_.selector_rank, cfg_.vocab_size,
                            d_out_draft_, d_out_probs_, d_out_conf_, d_draft_dists_, stream, err)) {
                        return false;
                    }
                } else {
                    if (!dflash2_ops::lazy_select_candidate_path(
                            d_cand_ids_, d_cand_lp_, d_sel_h_out_, selector_pred_cb_dev(), selector_succ_cb_dev(),
                            d_anchor_pos_ + 1, D1, k_cand, cfg_.selector_rank, cfg_.vocab_size,
                            d_out_draft_, d_out_probs_, d_out_conf_, stream, err)) {
                        return false;
                    }
                }
                if (!cuda_copy_d2h_async(h_out_draft_, d_out_draft_, 48u * sizeof(uint32_t), stream, err)) return false;
            } else {
                const uint64_t cand_n = static_cast<uint64_t>(D1) * k_cand;
                if (!cuda_copy_d2h_async(h_cand_ids_, d_cand_ids_, cand_n * sizeof(int32_t), stream, err)) return false;
                if (!cuda_copy_d2h_async(h_cand_lp_, d_cand_lp_, cand_n * sizeof(float), stream, err)) return false;
                if (!cuda_copy_d2h_async(h_sel_h_, d_sel_h_out_,
                                         static_cast<uint64_t>(D1) * cfg_.selector_rank * sizeof(float), stream, err)) {
                    return false;
                }
            }
            return true;
        };

        const bool ok = record_body();
        void* exec = nullptr;
        std::string end_err;
        const bool end_ok = cuda_stream_end_capture_instantiate(stream, exec, end_err);
        if (!ok) {
            if (exec) cuda_graph_exec_destroy(exec);
            return false;
        }
        if (!end_ok) {
            err = end_err;
            return false;
        }
        if (draft_graphs_.size() >= 12u) {
            if (draft_graphs_.front().exec) cuda_graph_exec_destroy(draft_graphs_.front().exec);
            draft_graphs_.erase(draft_graphs_.begin());
        }
        DraftGraphEntry entry{};
        entry.exec = exec;
        entry.lm_head = static_cast<const void*>(lm_head.blocks);
        entry.eff_vocab = eff_vocab;
        entry.exec_block = B;
        entry.logits = static_cast<const void*>(d_logits_buf);
        entry.stream = stream;
        entry.gpu_sel = gpu_sel_active;
        entry.stochastic = stochastic;
        entry.pdl_active = pdl_active;
        entry.fused_commit = fused_commit;
        draft_graphs_.push_back(entry);
        graph_exec = exec;
    }

    if (!cuda_graph_launch(graph_exec, stream, err)) return false;
    if (!cuda_stream_sync(stream, err)) return false;

    if (gpu_sel_active) {
        std::memcpy(out.draft_tokens, h_out_draft_, static_cast<size_t>(D1) * sizeof(int32_t));
        if (out.draft_probs) std::memcpy(out.draft_probs, h_out_probs_, static_cast<size_t>(D1) * sizeof(float));
        if (out.draft_conf) std::memcpy(out.draft_conf, h_out_conf_, static_cast<size_t>(D1) * sizeof(float));
        if (stochastic) {
            out.gpu_stoch_used = true;
            if (out.host_dists != nullptr) {
                if (!cuda_copy_d2h_async(out.host_dists, d_draft_dists_,
                                         static_cast<size_t>(D1) * sizeof(DraftPosDist), stream, err) ||
                    !cuda_stream_sync(stream, err)) {
                    return false;
                }
            }
        }
    } else {
        const uint16_t* pred_ptr = h_pred_cb_mapped_
            ? static_cast<const uint16_t*>(h_pred_cb_mapped_)
            : host_pred_cb_.data();
        const uint16_t* succ_ptr = h_succ_cb_mapped_
            ? static_cast<const uint16_t*>(h_succ_cb_mapped_)
            : host_succ_cb_.data();
        if (stochastic) {
            dflash2_sample_candidate_path_cpu(h_cand_ids_, h_cand_lp_, h_sel_h_, pred_ptr, succ_ptr,
                                              req.anchor_tok, req.pos, D1, k_cand, eff_k, cfg_.selector_rank,
                                              cfg_.vocab_size, req.temperature, req.top_p, req.seed,
                                              req.beta_low_h, req.beta_high_h, eff_fixed_mult,
                                              out.draft_tokens, out.draft_probs, out.host_dists, out.draft_conf);
        } else {
            dflash2_select_candidate_path_cpu(h_cand_ids_, h_cand_lp_, h_sel_h_, pred_ptr, succ_ptr,
                                              req.anchor_tok, D1, k_cand, cfg_.selector_rank, cfg_.vocab_size,
                                              out.draft_tokens, out.draft_probs, out.draft_conf);
        }
    }
    return true;
}

bool DFlash2Drafter::save_ring_checkpoint(std::vector<uint8_t>& out_bytes, void* stream, std::string& err) const {
    if (!loaded_) {
        out_bytes.clear();
        return true;
    }
    out_bytes.resize(ring_total_bytes_);
    if (!cuda_copy_d2h_async(out_bytes.data(), d_ring_base_, ring_total_bytes_, stream, err)) return false;
    return cuda_stream_sync(stream, err);
}

bool DFlash2Drafter::restore_ring_checkpoint(const std::vector<uint8_t>& bytes, void* stream, std::string& err) {
    shadow_sam_.reset();
    pending_commit_ = {};
    if (!loaded_) return true;
    if (bytes.size() != ring_total_bytes_) {
        err = "dflash2: ring checkpoint size mismatch";
        return false;
    }
    if (!cuda_copy_h2d_async(d_ring_base_, bytes.data(), ring_total_bytes_, stream, err)) return false;
    return cuda_stream_sync(stream, err);
}

}  // namespace extensa::kit
