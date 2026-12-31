#include "extensa/kit/dfly2_drafter.hpp"

#include "extensa/core/runtime_config.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/gemv_q6.hpp"
#include "extensa/ops/philox.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>

namespace extensa::kit {
namespace {

using models::mistral5::kernels::DsaBf16KvRow;
using models::mistral5::kernels::DsaFp8KvCodes;
using models::mistral5::kernels::DsaFp8KvRow;
using models::mistral5::kernels::DsaFp8KvScales;
using models::mistral5::kernels::DsaKvFormat;
using models::mistral5::kernels::DsaKvView;

inline float bf16_to_f32_host(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp8_e4m3_to_f32_host(uint8_t b) {
    const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t u = static_cast<uint32_t>(b) & 0x7Fu;
    float mag = 0.0f;
    if (u < 8u) {
        mag = static_cast<float>(u) * (1.0f / 512.0f);
    } else {
        const uint32_t bits = (u << 20) + (120u << 23);
        std::memcpy(&mag, &bits, sizeof(mag));
    }
    uint32_t out_bits = 0u;
    std::memcpy(&out_bits, &mag, sizeof(out_bits));
    out_bits |= sign;
    float out = 0.0f;
    std::memcpy(&out, &out_bits, sizeof(out));
    return out;
}

inline float silu_host(float x) {
    return x / (1.0f + std::exp(-x));
}

void rmsnorm_cpu(const float* x, const float* w, uint32_t n, float eps, float* out) {
    double ss = 0.0;
    for (uint32_t i = 0u; i < n; ++i) {
        const double v = static_cast<double>(x[i]);
        ss += v * v;
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (uint32_t i = 0u; i < n; ++i) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

void matvec_rowmajor_cpu(const float* w, const float* x, uint32_t rows, uint32_t cols, float* y) {
    for (uint32_t r = 0u; r < rows; ++r) {
        const float* wr = w + static_cast<size_t>(r) * cols;
        double acc = 0.0;
        for (uint32_t c = 0u; c < cols; ++c) {
            acc += static_cast<double>(wr[c]) * static_cast<double>(x[c]);
        }
        y[r] = static_cast<float>(acc);
    }
}

inline uint64_t nvfp4_matrix_arena_bytes(uint32_t rows, uint32_t cols) {
    ops::Nvfp4Matrix m{};
    m.rows = rows;
    m.cols = cols;
    return align_up(m.data_bytes(), 256ull) + align_up(m.group_scale_bytes(), 256ull) +
           align_up(m.row_scale_bytes(), 256ull);
}

inline uint64_t q6_matrix_arena_bytes(uint32_t rows, uint32_t cols) {
    ops::Q6Matrix m{};
    m.rows = rows;
    m.cols = cols;
    return align_up(m.data_bytes(), 256ull) + align_up(m.row_scale_bytes(), 256ull);
}

bool resolve_dfly2_nvfp4_all_auto(int force_nvfp4_all, const DFly2ModelConfig& cfg, uint64_t total_vram_bytes) {
    const uint32_t H = cfg.hidden_size;
    const bool shape_q6_ok = ((H % 1024u) == 0u) && (((2u * H) % 1024u) == 0u);
    if (!shape_q6_ok) return true;
    if (force_nvfp4_all == 0) return false;
    if (force_nvfp4_all == 1) return true;
    if (const auto opt = env::parse_env_opt_bool("EXTENSA_DFLY2_NVFP4_ALL"); opt.has_value()) {
        return *opt;
    }
    constexpr uint64_t kTwelveGiB = 12ull << 30;
    return (total_vram_bytes == 0ull || total_vram_bytes <= kTwelveGiB);
}

uint32_t resolve_dfly2_hc_topk_from_env() {
    const uint64_t v = env::parse_env_u64("EXTENSA_DFLY2_HC_TOPK",
                                          static_cast<uint64_t>(DFly2Drafter::kDefaultHcTopK),
                                          0ull, static_cast<uint64_t>(DraftPosDist::kMaxK), true);
    return static_cast<uint32_t>(v);
}

bool parse_fusion_mode(const std::string& s, DFly2FusionMode& out) {
    if (s == "slot0") {
        out = DFly2FusionMode::Slot0;
        return true;
    }
    if (s == "slot1") {
        out = DFly2FusionMode::Slot1;
        return true;
    }
    if (s == "broadcast") {
        out = DFly2FusionMode::Broadcast;
        return true;
    }
    if (s == "fuse012") {
        out = DFly2FusionMode::Fuse012;
        return true;
    }
    return false;
}

uint64_t compute_dfly2_runtime_bytes(const DFly2ModelConfig& cfg, uint32_t max_q) {
    const uint32_t H = cfg.hidden_size;
    const uint32_t AQ = cfg.num_attention_heads * cfg.head_dim;
    const uint32_t FF = cfg.intermediate_size;
    const uint32_t HC_I = cfg.enable_hidden_correction ? cfg.hidden_correction_intermediate_size : H;
    const uint32_t max_inter = std::max<uint32_t>(FF, HC_I);
    const uint32_t max_xn_f16_cols = std::max<uint32_t>({2u * H, FF, HC_I});

    uint64_t total = 0ull;
    auto add = [&](uint64_t bytes) { total = align_up(total, 256ull) + bytes; };
    auto add_f32 = [&](uint64_t n) { add(n * sizeof(float)); };

    add(static_cast<uint64_t>(H) * sizeof(uint16_t));  // d_emb_bf16_
    add_f32(H);                                        // d_mask_embed_f32_
    add_f32(H);                                        // d_anchor_embed_f32_
    add_f32(static_cast<uint64_t>(max_q) * H);         // d_x_
    add_f32(static_cast<uint64_t>(max_q) * H);         // d_xn_
    add(static_cast<uint64_t>(max_q) * max_xn_f16_cols * sizeof(uint16_t));  // d_xn_f16_
    add_f32(2ull * H);                                 // d_cat_f32_
    add_f32(static_cast<uint64_t>(max_q) * AQ);        // d_q_
    add_f32(static_cast<uint64_t>(max_q) * cfg.head_dim);  // d_k_
    add_f32(static_cast<uint64_t>(max_q) * cfg.head_dim);  // d_v_
    add_f32(static_cast<uint64_t>(max_q) * AQ);        // d_ao_
    add(static_cast<uint64_t>(max_q) * AQ * sizeof(uint16_t));  // d_ao_f16_
    add_f32(static_cast<uint64_t>(max_q) * H);         // d_tmp_
    add_f32(static_cast<uint64_t>(max_q) * max_inter); // d_mlp_h_
    add(static_cast<uint64_t>(max_q) * max_inter * sizeof(uint16_t));  // d_mlp_h_f16_
    add_f32(static_cast<uint64_t>(max_q) * H);         // d_hidden_
    add_f32(static_cast<uint64_t>(max_q) * H);         // d_packed_h_
    add_f32(H);                                        // d_corr_
    add_f32(DraftPosDist::kMaxK);                      // d_step_logits_
    add(dfly2_ops::dual_source_mqa_splitk_workspace_bytes(
        max_q, cfg.num_attention_heads, DFly2Drafter::kMaxMqaSplits));  // d_mqa_split_ws_
    add(static_cast<uint64_t>(max_q) * DraftPosDist::kMaxK * sizeof(int32_t));  // d_cand_ids_
    add_f32(static_cast<uint64_t>(max_q) * DraftPosDist::kMaxK);                // d_cand_lp_
    add_f32(dflash2_ops::topk_logprobs_scratch_floats(max_q, cfg.vocab_size, DraftPosDist::kMaxK));
    add_f32(static_cast<uint64_t>(max_q) * DFly2Drafter::kMaxSuppTokens);       // d_sp_logits_
    add(static_cast<uint64_t>(DFly2Drafter::kMaxSuppTokens) * sizeof(int32_t)); // d_supp_ids_
    add(256ull);  // d_supp_count_
    add(256ull);  // d_gather_k_dev_
    add(512ull);  // d_out_tokens_ / d_out_probs_ / d_out_conf_
    add(16ull * sizeof(DraftPosDist));  // d_draft_dists_
    return align_up(total + (1ull << 20), 4096ull);
}

void read_host_kv_row(const DsaKvView& kv, uint64_t pos, float* out_k, float* out_v) {
    if (kv.format == DsaKvFormat::Bf16_1024) {
        const DsaBf16KvRow* row = nullptr;
        if (kv.pages != nullptr) {
            const uint64_t pg = pos >> kv.page_shift;
            const uint64_t loc = pos & static_cast<uint64_t>(kv.page_mask);
            const uint8_t* base = kv.pages[pg] + static_cast<uint64_t>(kv.layer_idx) * kv.layer_stride_bytes;
            row = reinterpret_cast<const DsaBf16KvRow*>(base + loc * sizeof(DsaBf16KvRow));
        } else {
            row = reinterpret_cast<const DsaBf16KvRow*>(kv.contiguous + pos * sizeof(DsaBf16KvRow));
        }
        for (uint32_t d = 0u; d < 256u; ++d) {
            out_k[d] = bf16_to_f32_host(row->k[d]);
            out_v[d] = bf16_to_f32_host(row->v[d]);
        }
        return;
    }

    const uint8_t* codes = nullptr;
    const float* scales = nullptr;
    if (kv.format == DsaKvFormat::Fp8_528_Split) {
        if (kv.pages != nullptr) {
            const uint64_t pg = pos >> kv.page_shift;
            const uint64_t loc = pos & static_cast<uint64_t>(kv.page_mask);
            const uint8_t* base = kv.pages[pg] + static_cast<uint64_t>(kv.layer_idx) * kv.layer_stride_bytes;
            const uint64_t sc_off = (kv.split_scale_offset_bytes != 0ull)
                                        ? kv.split_scale_offset_bytes
                                        : ((1ull << kv.page_shift) * sizeof(DsaFp8KvCodes));
            const auto* c = reinterpret_cast<const DsaFp8KvCodes*>(base + loc * sizeof(DsaFp8KvCodes));
            const auto* s = reinterpret_cast<const DsaFp8KvScales*>(base + sc_off + loc * sizeof(DsaFp8KvScales));
            codes = c->k0;
            scales = &s->s_k0;
        } else {
            const auto* c = reinterpret_cast<const DsaFp8KvCodes*>(kv.contiguous + pos * sizeof(DsaFp8KvCodes));
            const auto* s = reinterpret_cast<const DsaFp8KvScales*>(
                kv.contiguous + kv.split_scale_offset_bytes + pos * sizeof(DsaFp8KvScales));
            codes = c->k0;
            scales = &s->s_k0;
        }
    } else {
        const DsaFp8KvRow* row = nullptr;
        if (kv.pages != nullptr) {
            const uint64_t pg = pos >> kv.page_shift;
            const uint64_t loc = pos & static_cast<uint64_t>(kv.page_mask);
            const uint8_t* base = kv.pages[pg] + static_cast<uint64_t>(kv.layer_idx) * kv.layer_stride_bytes;
            row = reinterpret_cast<const DsaFp8KvRow*>(base + loc * sizeof(DsaFp8KvRow));
        } else {
            row = reinterpret_cast<const DsaFp8KvRow*>(kv.contiguous + pos * sizeof(DsaFp8KvRow));
        }
        codes = row->k0;
        scales = &row->s_k0;
    }

    const float sk0 = scales[0], sk1 = scales[1], sv0 = scales[2], sv1 = scales[3];
    for (uint32_t d = 0u; d < 128u; ++d) {
        out_k[d] = fp8_e4m3_to_f32_host(codes[d]) * sk0;
        out_k[128u + d] = fp8_e4m3_to_f32_host(codes[128u + d]) * sk1;
        out_v[d] = fp8_e4m3_to_f32_host(codes[256u + d]) * sv0;
        out_v[128u + d] = fp8_e4m3_to_f32_host(codes[384u + d]) * sv1;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Config Conversion, Loading, Validation, VRAM Estimation
// ---------------------------------------------------------------------------

bool dfly2_config_from_stub(const DFly2ConfigStub& stub, DFly2ModelConfig& out, std::string& err) {
    out = DFly2ModelConfig{};
    out.num_hidden_layers = stub.num_hidden_layers;
    out.hidden_size = stub.hidden_size;
    out.intermediate_size = stub.intermediate_size;
    out.vocab_size = stub.vocab_size;
    out.num_attention_heads = stub.num_attention_heads;
    out.num_key_value_heads = stub.num_key_value_heads;
    out.head_dim = stub.head_dim;
    out.rms_norm_eps = stub.rms_norm_eps;
    out.mask_token_id = stub.mask_token_id;
    out.target_index_topk = stub.target_index_topk;
    out.hidden_correction_intermediate_size =
        stub.hidden_correction_intermediate_size ? stub.hidden_correction_intermediate_size : stub.hidden_size;
    out.context_local_window = stub.context_local_window;
    out.markov_rank = stub.markov_rank;
    out.compact_rope_theta = stub.compact_rope_theta;
    out.tie_word_embeddings = stub.tie_word_embeddings;
    out.sample_from_anchor = stub.sample_from_anchor;
    out.enable_confidence_head = stub.enable_confidence_head;
    out.confidence_on_prenorm_hidden = stub.confidence_on_prenorm_hidden;
    out.enable_hidden_correction = stub.enable_hidden_correction;
    out.enable_logit_correction = stub.enable_logit_correction;
    out.attentive_correction = stub.attentive_correction;
    out.attention_type = stub.attention_type;
    out.draft_mlp_type = stub.draft_mlp_type;
    out.hidden_act = stub.hidden_act;
    out.target_layer_ids = stub.target_layer_ids;
    out.target_kv_layers = stub.target_kv_layers;
    out.target_index_layers = stub.target_index_layers;
    if (!parse_fusion_mode(stub.mtp_fusion, out.mtp_fusion)) {
        err = "dfly2: unsupported mtp_fusion '" + stub.mtp_fusion + "'";
        return false;
    }
    return validate_dfly2_config(out, err);
}

bool load_dfly2_model_config(const std::string& drafter_dir, DFly2ModelConfig& out, std::string& err) {
    DrafterDetection det{};
    if (!detect_drafter_kind(drafter_dir, det, err)) return false;
    if (det.kind != DrafterKind::Mistral5DFly2) {
        err = "dfly2: checkpoint is not a DFly2DraftModel (detected " +
              std::string(drafter_kind_name(det.kind)) + ")";
        return false;
    }
    return dfly2_config_from_stub(det.dfly2, out, err);
}

bool validate_dfly2_config(const DFly2ModelConfig& cfg, std::string& err) {
    if (cfg.attention_type != "mistral5_mqa") {
        err = "dfly2: unsupported attention_type '" + cfg.attention_type + "' (expected 'mistral5_mqa')";
        return false;
    }
    if (cfg.draft_mlp_type != "dense") {
        err = "dfly2: unsupported draft_mlp_type '" + cfg.draft_mlp_type + "' (expected 'dense')";
        return false;
    }
    if (cfg.hidden_act != "silu") {
        err = "dfly2: unsupported hidden_act '" + cfg.hidden_act + "' (expected 'silu')";
        return false;
    }
    if (cfg.tie_word_embeddings) {
        err = "dfly2: tie_word_embeddings=true is unsupported";
        return false;
    }
    if (cfg.enable_logit_correction) {
        err = "dfly2: enable_logit_correction=true is unsupported";
        return false;
    }
    if (cfg.attentive_correction) {
        err = "dfly2: attentive_correction=true is unsupported";
        return false;
    }
    if (cfg.confidence_on_prenorm_hidden) {
        err = "dfly2: confidence_on_prenorm_hidden=true is unsupported";
        return false;
    }
    if (cfg.markov_rank != 0u) {
        err = "dfly2: markov_rank must be 0";
        return false;
    }
    if (cfg.compact_rope_theta != 0.0) {
        err = "dfly2: compact_rope_theta must be 0 (NoPE only)";
        return false;
    }
    if (cfg.num_hidden_layers == 0u || cfg.num_hidden_layers > DFly2TargetKvBinding::kMaxLayers) {
        err = "dfly2: num_hidden_layers out of range [1, 8]";
        return false;
    }
    if (cfg.num_key_value_heads != 1u || cfg.head_dim != 256u) {
        err = "dfly2: requires MQA with num_key_value_heads=1 and head_dim=256";
        return false;
    }
    if (cfg.num_attention_heads == 0u || cfg.num_attention_heads > 64u) {
        err = "dfly2: num_attention_heads out of range [1, 64]";
        return false;
    }
    if (cfg.hidden_size == 0u || (cfg.hidden_size % 64u) != 0u ||
        cfg.intermediate_size == 0u || (cfg.intermediate_size % 64u) != 0u) {
        err = "dfly2: hidden_size and intermediate_size must be positive multiples of 64";
        return false;
    }
    if (cfg.enable_hidden_correction &&
        (cfg.hidden_correction_intermediate_size == 0u || (cfg.hidden_correction_intermediate_size % 64u) != 0u)) {
        err = "dfly2: hidden_correction_intermediate_size must be a positive multiple of 64";
        return false;
    }
    if (cfg.vocab_size == 0u || cfg.mask_token_id < 0 ||
        static_cast<uint32_t>(cfg.mask_token_id) >= cfg.vocab_size) {
        err = "dfly2: mask_token_id outside [0, vocab_size)";
        return false;
    }
    if (cfg.target_index_topk == 0u || !std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0f) {
        err = "dfly2: invalid target_index_topk or rms_norm_eps";
        return false;
    }
    if (cfg.target_kv_layers.size() != cfg.num_hidden_layers ||
        cfg.target_index_layers.size() != cfg.num_hidden_layers) {
        err = "dfly2: target_kv_layers and target_index_layer must have length num_hidden_layers";
        return false;
    }
    for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
        for (uint32_t j = i + 1u; j < cfg.num_hidden_layers; ++j) {
            if (cfg.target_kv_layers[i] == cfg.target_kv_layers[j]) {
                err = "dfly2: target_kv_layers entries must be distinct";
                return false;
            }
        }
    }
    if (!cfg.target_layer_ids.empty()) {
        if (cfg.target_layer_ids.size() != cfg.num_hidden_layers) {
            err = "dfly2: target_layer_ids length must match num_hidden_layers";
            return false;
        }
        for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
            if (cfg.target_layer_ids[i] + 1u != cfg.target_kv_layers[i]) {
                err = "dfly2: target_layer_ids must equal [L - 1 for L in target_kv_layers]";
                return false;
            }
        }
    }
    return true;
}

DFly2VramEstimate estimate_dfly2_vram(const DFly2ModelConfig& cfg,
                                      bool nvfp4_all,
                                      uint32_t max_query_width) {
    DFly2VramEstimate est{};
    est.nvfp4_all = nvfp4_all;
    est.kv_cache_bytes = 0ull;  // 0-KV target aliasing!

    const uint32_t H = cfg.hidden_size;
    const uint32_t AQ = cfg.num_attention_heads * cfg.head_dim;
    const uint32_t KV = cfg.num_key_value_heads * cfg.head_dim;
    const uint32_t FF = cfg.intermediate_size;
    const uint32_t HC_I = cfg.enable_hidden_correction ? cfg.hidden_correction_intermediate_size : 0u;

    uint64_t w = 0ull;
    // mtp_fusion
    w += 2ull * align_up(static_cast<uint64_t>(H) * sizeof(float), 256ull);  // enorm, hnorm
    w += nvfp4_all ? nvfp4_matrix_arena_bytes(H, 2u * H) : q6_matrix_arena_bytes(H, 2u * H);
    const uint32_t n_gates = (cfg.mtp_fusion == DFly2FusionMode::Fuse012) ? 3u
                             : (cfg.mtp_fusion == DFly2FusionMode::Broadcast) ? 2u
                                                                              : 1u;
    w += static_cast<uint64_t>(n_gates) * align_up(static_cast<uint64_t>(H) * sizeof(float), 256ull);

    // 4L backbone
    uint64_t per_layer = 0ull;
    per_layer += nvfp4_matrix_arena_bytes(AQ, H);
    per_layer += 2ull * (nvfp4_all ? nvfp4_matrix_arena_bytes(KV, H) : q6_matrix_arena_bytes(KV, H));
    per_layer += nvfp4_matrix_arena_bytes(H, AQ);
    per_layer += 2ull * nvfp4_matrix_arena_bytes(FF, H);
    per_layer += nvfp4_matrix_arena_bytes(H, FF);
    per_layer += 2ull * align_up(static_cast<uint64_t>(H) * sizeof(float), 256ull);
    w += static_cast<uint64_t>(cfg.num_hidden_layers) * per_layer;

    // final_norm
    w += align_up(static_cast<uint64_t>(H) * sizeof(float), 256ull);

    // hidden_correction
    if (cfg.enable_hidden_correction) {
        w += 2ull * align_up(static_cast<uint64_t>(H) * sizeof(float), 256ull);
        w += 2ull * nvfp4_matrix_arena_bytes(HC_I, 2u * H);
        w += nvfp4_matrix_arena_bytes(H, HC_I);
    }

    // confidence_head
    if (cfg.enable_confidence_head) {
        w += align_up(static_cast<uint64_t>(H) * sizeof(float), 256ull);
    }

    est.weights_bytes = w;
    est.runtime_scratch_bytes = compute_dfly2_runtime_bytes(cfg, std::min<uint32_t>(max_query_width, DFly2Drafter::kMaxQueryWidth));
    est.total_vram_bytes = est.weights_bytes + est.runtime_scratch_bytes;
    return est;
}

// ---------------------------------------------------------------------------
// Portable CPU Reference Math Helpers
// ---------------------------------------------------------------------------

void dfly2_mtp_fusion_cpu(float* blocks,
                          const float* target_hidden,
                          const float* enorm,
                          const float* hnorm,
                          const float* eh_proj_rowmajor,
                          const float* gate,
                          const float* mask_gate,
                          const float* gate1,
                          const float* gate2,
                          uint32_t query_width,
                          uint32_t hidden_size,
                          float eps,
                          DFly2FusionMode mode) {
    if (!blocks || !target_hidden || query_width == 0u || hidden_size == 0u) return;
    std::vector<float> cat(static_cast<size_t>(2u) * hidden_size);
    rmsnorm_cpu(blocks, enorm, hidden_size, eps, cat.data());
    rmsnorm_cpu(target_hidden, hnorm, hidden_size, eps, cat.data() + hidden_size);
    std::vector<float> fused(hidden_size);
    matvec_rowmajor_cpu(eh_proj_rowmajor, cat.data(), hidden_size, 2u * hidden_size, fused.data());

    if (mode == DFly2FusionMode::Slot0) {
        for (uint32_t c = 0u; c < hidden_size; ++c) blocks[c] += gate[c] * fused[c];
    } else if (mode == DFly2FusionMode::Slot1) {
        if (query_width > 1u) {
            for (uint32_t c = 0u; c < hidden_size; ++c) blocks[hidden_size + c] += gate[c] * fused[c];
        }
    } else if (mode == DFly2FusionMode::Broadcast) {
        for (uint32_t c = 0u; c < hidden_size; ++c) blocks[c] += gate[c] * fused[c];
        if (mask_gate != nullptr) {
            for (uint32_t r = 1u; r < query_width; ++r) {
                for (uint32_t c = 0u; c < hidden_size; ++c) {
                    blocks[static_cast<size_t>(r) * hidden_size + c] += mask_gate[c] * fused[c];
                }
            }
        }
    } else if (mode == DFly2FusionMode::Fuse012) {
        for (uint32_t c = 0u; c < hidden_size; ++c) blocks[c] += gate[c] * fused[c];
        if (gate1 != nullptr && query_width > 1u) {
            for (uint32_t c = 0u; c < hidden_size; ++c) blocks[hidden_size + c] += gate1[c] * fused[c];
        }
        if (gate2 != nullptr && query_width > 2u) {
            for (uint32_t c = 0u; c < hidden_size; ++c) blocks[2u * hidden_size + c] += gate2[c] * fused[c];
        }
    }
}

void dfly2_hidden_correction_cpu(const float* hidden,
                                 const float* prev_embed,
                                 const float* hidden_norm,
                                 const float* embed_norm,
                                 const float* gate_proj_rowmajor,
                                 const float* up_proj_rowmajor,
                                 const float* down_proj_rowmajor,
                                 uint32_t hidden_size,
                                 uint32_t inter_size,
                                 float eps,
                                 float* out_corr) {
    std::vector<float> cat(static_cast<size_t>(2u) * hidden_size);
    rmsnorm_cpu(hidden, hidden_norm, hidden_size, eps, cat.data());
    rmsnorm_cpu(prev_embed, embed_norm, hidden_size, eps, cat.data() + hidden_size);
    std::vector<float> g(inter_size), u(inter_size), act(inter_size), delta(hidden_size);
    matvec_rowmajor_cpu(gate_proj_rowmajor, cat.data(), inter_size, 2u * hidden_size, g.data());
    matvec_rowmajor_cpu(up_proj_rowmajor, cat.data(), inter_size, 2u * hidden_size, u.data());
    for (uint32_t i = 0u; i < inter_size; ++i) act[i] = silu_host(g[i]) * u[i];
    matvec_rowmajor_cpu(down_proj_rowmajor, act.data(), hidden_size, inter_size, delta.data());
    for (uint32_t c = 0u; c < hidden_size; ++c) out_corr[c] = hidden[c] + delta[c];
}

float dfly2_confidence_sigmoid_cpu(const float* hidden,
                                   const float* proj_w,
                                   float proj_bias,
                                   uint32_t hidden_size) {
    double acc = static_cast<double>(proj_bias);
    for (uint32_t c = 0u; c < hidden_size; ++c) {
        acc += static_cast<double>(proj_w[c]) * static_cast<double>(hidden[c]);
    }
    const float clamped = std::min(40.0f, std::max(-40.0f, static_cast<float>(acc)));
    return 1.0f / (1.0f + std::exp(-clamped));
}

void dfly2_dual_source_mqa_cpu(const float* q,
                               const DsaKvView& target_kv_host,
                               const int32_t* selected_snap_host,
                               const float* draft_k,
                               const float* draft_v,
                               float* out,
                               uint32_t query_width,
                               uint32_t num_q_heads,
                               uint32_t ctx_len,
                               uint32_t target_index_topk,
                               uint32_t local_window,
                               bool is_sparse,
                               float softmax_scale) {
    const uint32_t window_start = (local_window < ctx_len) ? (ctx_len - local_window) : 0u;
    std::vector<uint32_t> ctx_positions;
    if (!is_sparse) {
        ctx_positions.resize(ctx_len);
        for (uint32_t i = 0u; i < ctx_len; ++i) ctx_positions[i] = i;
    } else {
        ctx_positions.reserve(target_index_topk + (ctx_len - window_start));
        if (selected_snap_host != nullptr) {
            for (uint32_t i = 0u; i < target_index_topk; ++i) {
                const int32_t raw = selected_snap_host[i];
                if (raw >= 0 && static_cast<uint32_t>(raw) < window_start &&
                    static_cast<uint32_t>(raw) < ctx_len) {
                    ctx_positions.push_back(static_cast<uint32_t>(raw));
                }
            }
        }
        for (uint32_t p = window_start; p < ctx_len; ++p) {
            ctx_positions.push_back(p);
        }
    }

    const size_t n_ctx = ctx_positions.size();
    std::vector<float> ctx_k(n_ctx * 256u);
    std::vector<float> ctx_v(n_ctx * 256u);
    for (size_t i = 0u; i < n_ctx; ++i) {
        read_host_kv_row(target_kv_host, ctx_positions[i], ctx_k.data() + i * 256u, ctx_v.data() + i * 256u);
    }

    for (uint32_t q_off = 0u; q_off < query_width; ++q_off) {
        const size_t n_total = n_ctx + (q_off + 1u);
        std::vector<double> scores(n_total);
        for (uint32_t h = 0u; h < num_q_heads; ++h) {
            const float* qh = q + (static_cast<size_t>(q_off) * num_q_heads + h) * 256u;
            double max_s = -1e30;
            for (size_t i = 0u; i < n_ctx; ++i) {
                const float* ki = ctx_k.data() + i * 256u;
                double dot = 0.0;
                for (uint32_t d = 0u; d < 256u; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(ki[d]);
                scores[i] = dot * static_cast<double>(softmax_scale);
                if (scores[i] > max_s) max_s = scores[i];
            }
            for (uint32_t d_row = 0u; d_row <= q_off; ++d_row) {
                const float* ki = draft_k + static_cast<size_t>(d_row) * 256u;
                double dot = 0.0;
                for (uint32_t d = 0u; d < 256u; ++d) dot += static_cast<double>(qh[d]) * static_cast<double>(ki[d]);
                const double s = dot * static_cast<double>(softmax_scale);
                scores[n_ctx + d_row] = s;
                if (s > max_s) max_s = s;
            }
            double sum_w = 0.0;
            std::array<double, 256> acc{};
            for (size_t i = 0u; i < n_ctx; ++i) {
                const double w = std::exp(scores[i] - max_s);
                sum_w += w;
                const float* vi = ctx_v.data() + i * 256u;
                for (uint32_t d = 0u; d < 256u; ++d) acc[d] += w * static_cast<double>(vi[d]);
            }
            for (uint32_t d_row = 0u; d_row <= q_off; ++d_row) {
                const double w = std::exp(scores[n_ctx + d_row] - max_s);
                sum_w += w;
                const float* vi = draft_v + static_cast<size_t>(d_row) * 256u;
                for (uint32_t d = 0u; d < 256u; ++d) acc[d] += w * static_cast<double>(vi[d]);
            }
            float* dst = out + (static_cast<size_t>(q_off) * num_q_heads + h) * 256u;
            const double inv_l = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
            for (uint32_t d = 0u; d < 256u; ++d) dst[d] = static_cast<float>(acc[d] * inv_l);
        }
    }
}

void dfly2_sample_candidates_cpu(const int32_t* cand_ids,
                                 const float* cand_scores,
                                 uint32_t cand_count,
                                 bool scores_are_logprobs,
                                 float temperature,
                                 float top_p,
                                 float min_p,
                                 uint32_t target_top_k,
                                 uint64_t seed,
                                 int32_t sample_pos,
                                 float beta_low_h,
                                 float beta_high_h,
                                 float fixed_mult,
                                 int32_t& out_tok,
                                 float& out_prob,
                                 DraftPosDist* out_dist) {
    const uint32_t k_in = std::min<uint32_t>(cand_count, DraftPosDist::kMaxK);
    std::array<int32_t, DraftPosDist::kMaxK> ids{};
    std::array<float, DraftPosDist::kMaxK> scores{};
    uint32_t n = 0u;
    for (uint32_t i = 0u; i < k_in; ++i) {
        if (cand_ids[i] >= 0 && std::isfinite(cand_scores[i]) && cand_scores[i] > -FLT_MAX * 0.5f) {
            ids[n] = cand_ids[i];
            scores[n] = cand_scores[i];
            ++n;
        }
    }
    if (n == 0u) {
        ids[0] = (k_in > 0u && cand_ids[0] >= 0) ? cand_ids[0] : 0;
        scores[0] = 0.0f;
        n = 1u;
    }
    for (uint32_t i = 1u; i < n; ++i) {
        const float ks = scores[i];
        const int32_t ki = ids[i];
        uint32_t j = i;
        while (j > 0u && (scores[j - 1u] < ks || (scores[j - 1u] == ks && ids[j - 1u] > ki))) {
            scores[j] = scores[j - 1u];
            ids[j] = ids[j - 1u];
            --j;
        }
        scores[j] = ks;
        ids[j] = ki;
    }
    if (target_top_k > 0u && target_top_k < n) n = target_top_k;

    if (!(temperature > 0.0f)) {
        out_tok = ids[0];
        if (scores_are_logprobs) {
            out_prob = std::exp(std::min(0.0f, scores[0]));
        } else {
            float z = 0.0f;
            for (uint32_t i = 0u; i < n; ++i) z += std::exp(scores[i] - scores[0]);
            out_prob = (z > 0.0f) ? (1.0f / z) : 1.0f;
        }
        return;
    }

    const float max_s = scores[0];
    const float target_t = std::max(temperature, 1e-4f);
    const float inv_target_t = 1.0f / target_t;
    std::array<float, DraftPosDist::kMaxK> p_nom{};
    float sum_nom = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        p_nom[i] = std::exp((scores[i] - max_s) * inv_target_t);
        sum_nom += p_nom[i];
    }
    const float inv_nom = (sum_nom > 0.0f) ? (1.0f / sum_nom) : (1.0f / static_cast<float>(n));
    float H_p = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        const float pi = p_nom[i] * inv_nom;
        if (pi > 1e-7f) H_p += -pi * std::log(pi);
    }
    const float mult = (fixed_mult > 0.0f)
                           ? std::min(2.0f, std::max(0.1f, fixed_mult))
                           : std::min(1.25f, std::max(0.35f, (H_p < 1.2f) ? beta_low_h : beta_high_h));
    const float inv_dt = 1.0f / std::max(mult * target_t, 1e-4f);

    std::array<float, DraftPosDist::kMaxK> probs{};
    float sum_p = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        probs[i] = std::exp((scores[i] - max_s) * inv_dt);
        sum_p += probs[i];
    }
    const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / static_cast<float>(n));
    for (uint32_t i = 0u; i < n; ++i) probs[i] *= inv_sum;

    uint32_t cut = n;
    if (min_p > 0.0f) {
        const float thr = min_p * probs[0];
        cut = 1u;
        while (cut < n && probs[cut] >= thr) ++cut;
    }
    if (top_p < 1.0f) {
        float renorm = 0.0f;
        for (uint32_t i = 0u; i < cut; ++i) renorm += probs[i];
        const float inv_r = (renorm > 0.0f) ? (1.0f / renorm) : 1.0f;
        float cum = 0.0f;
        uint32_t top_cut = cut;
        for (uint32_t i = 0u; i < cut; ++i) {
            cum += probs[i] * inv_r;
            if (cum >= top_p) {
                top_cut = i + 1u;
                break;
            }
        }
        cut = top_cut;
    }
    float nsum = 0.0f;
    for (uint32_t i = 0u; i < cut; ++i) nsum += probs[i];
    if (nsum > 0.0f) {
        const float inv_n = 1.0f / nsum;
        for (uint32_t i = 0u; i < cut; ++i) probs[i] *= inv_n;
    }

    float draw = ops::philox_u01(seed, static_cast<uint32_t>(sample_pos), ops::kPhiloxDraft);
    uint32_t pick = cut - 1u;
    for (uint32_t i = 0u; i < cut; ++i) {
        draw -= probs[i];
        if (draw <= 0.0f) {
            pick = i;
            break;
        }
    }
    out_tok = ids[pick];
    out_prob = probs[pick];
    if (out_dist != nullptr) {
        out_dist->count = cut;
        out_dist->raw_count = n;
        out_dist->entropy = H_p;
        for (uint32_t i = 0u; i < cut; ++i) {
            out_dist->ids[i] = ids[i];
            out_dist->probs[i] = probs[i];
        }
        for (uint32_t i = 0u; i < n; ++i) {
            out_dist->raw_ids[i] = ids[i];
            out_dist->raw_scores[i] = scores[i];
        }
    }
}

// ---------------------------------------------------------------------------
// DFly2Drafter Implementation
// ---------------------------------------------------------------------------

DFly2Drafter::~DFly2Drafter() { release(); }

void DFly2Drafter::release() {
    if (h_pinned_) {
        cuda_free_pinned_small(h_pinned_);
        h_pinned_ = nullptr;
    }
    own_embed_cache_.close();
    mask_embed_bf16_.clear();
    runtime_vram_.release();
    weights_vram_.release();
    layers_.clear();
    supp_bitset_.clear();
    supp_count_ = 0u;
    supp_ring_cursor_ = 0u;
    supp_dirty_ = true;
    mtp_enorm_ = nullptr;
    mtp_hnorm_ = nullptr;
    mtp_eh_fp4_ = {};
    mtp_eh_q6_ = {};
    mtp_gate_ = nullptr;
    mtp_mask_gate_ = nullptr;
    mtp_gate1_ = nullptr;
    mtp_gate2_ = nullptr;
    final_norm_ = nullptr;
    hc_hidden_norm_ = nullptr;
    hc_embed_norm_ = nullptr;
    hc_gate_ = {};
    hc_up_ = {};
    hc_down_ = {};
    conf_weight_ = nullptr;
    conf_bias_ = 0.0f;
    use_target_embed_ = true;
    has_mask_embed_override_ = false;
    mask_embed_uploaded_ = false;
    mask_embed_target_key_ = nullptr;
    nvfp4_all_active_ = true;
    loaded_ = false;
}

void DFly2Drafter::set_hc_topk(uint32_t k) {
    hc_topk_ = std::min<uint32_t>(k, DraftPosDist::kMaxK);
}

void DFly2Drafter::reset_supplement() {
    if (!loaded_ || !h_supp_ids_) return;
    std::fill(supp_bitset_.begin(), supp_bitset_.end(), static_cast<uint8_t>(0u));
    supp_count_ = 0u;
    supp_ring_cursor_ = 0u;
    supp_dirty_ = true;
}

void DFly2Drafter::set_draft_vocab_limit(uint32_t limit) {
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

void DFly2Drafter::add_supplement_tokens(const int32_t* ids, uint32_t count) {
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

bool DFly2Drafter::in_supplement(int32_t tok) const {
    if (!loaded_ || tok < 0) return false;
    const uint32_t u = static_cast<uint32_t>(tok);
    if (u >= cfg_.vocab_size || (u >> 3) >= supp_bitset_.size()) return false;
    return (supp_bitset_[u >> 3] & static_cast<uint8_t>(1u << (u & 7u))) != 0u;
}

bool DFly2Drafter::load(const std::string& drafter_dir,
                        std::string& err,
                        int force_nvfp4_all,
                        const DFlash2TargetView* embed_check) {
    using Clock = std::chrono::steady_clock;
    release();
    const auto t0 = Clock::now();

    if (!load_dfly2_model_config(drafter_dir, cfg_, err)) return false;

    SafeTensorsArchive ar;
    if (!ar.open(drafter_dir, err)) return false;

    const uint32_t H = cfg_.hidden_size;
    const uint32_t AQ = cfg_.num_attention_heads * cfg_.head_dim;
    const uint32_t KV = cfg_.num_key_value_heads * cfg_.head_dim;
    const uint32_t FF = cfg_.intermediate_size;

    // 1. Inspect optional embed_tokens.weight via direct pread (never mmap'ing 1.5 GiB into page cache!).
    use_target_embed_ = true;
    has_mask_embed_override_ = false;
    const TensorInfo* t_emb = ar.find("embed_tokens.weight");
    if (t_emb != nullptr) {
        if (t_emb->dtype != DType::BF16 || t_emb->shape.size() != 2 ||
            static_cast<uint32_t>(t_emb->shape[0]) != cfg_.vocab_size ||
            static_cast<uint32_t>(t_emb->shape[1]) != H) {
            err = "dfly2: malformed embed_tokens.weight shape or dtype";
            return false;
        }
        const std::string& emb_shard = ar.shards()[t_emb->shard_index].path;
        HotEmbeddingCache probe;
        if (!probe.init(emb_shard, t_emb->file_offset, cfg_.vocab_size, H, 16u, err)) return false;

        mask_embed_bf16_.resize(H);
        if (!probe.lookup_bf16(static_cast<uint32_t>(cfg_.mask_token_id), mask_embed_bf16_.data(), err)) {
            probe.close();
            return false;
        }
        has_mask_embed_override_ = true;

        bool matches_target = false;
        if (embed_check != nullptr &&
            (embed_check->host_embed_table != nullptr || embed_check->fetch_embed_row != nullptr)) {
            const uint32_t V = cfg_.vocab_size;
            const std::array<uint32_t, 7> sample_rows = {
                0u,
                std::min<uint32_t>(1u, V - 1u),
                std::min<uint32_t>(2u, V - 1u),
                V / 4u,
                V / 2u,
                (3u * V) / 4u,
                V - 1u,
            };
            std::vector<uint16_t> df_row(H);
            std::vector<uint16_t> tgt_row(H);
            matches_target = true;
            for (uint32_t rid : sample_rows) {
                if (!probe.lookup_bf16(rid, df_row.data(), err)) {
                    probe.close();
                    return false;
                }
                bool ok_t = false;
                if (embed_check->host_embed_table != nullptr) {
                    if (embed_check->embed_vocab_size == 0u || rid < embed_check->embed_vocab_size) {
                        std::memcpy(tgt_row.data(),
                                    embed_check->host_embed_table + static_cast<size_t>(rid) * H,
                                    static_cast<size_t>(H) * sizeof(uint16_t));
                        ok_t = true;
                    }
                } else if (embed_check->fetch_embed_row != nullptr) {
                    ok_t = embed_check->fetch_embed_row(embed_check->fetch_ctx, static_cast<int32_t>(rid),
                                                        tgt_row.data());
                }
                if (!ok_t || std::memcmp(df_row.data(), tgt_row.data(), static_cast<size_t>(H) * sizeof(uint16_t)) != 0) {
                    matches_target = false;
                    break;
                }
            }
        }
        probe.close();

        if (matches_target) {
            use_target_embed_ = true;  // 0 MiB extra host RAM!
        } else {
            const uint32_t cache_rows = std::min<uint32_t>(cfg_.vocab_size, kMaxOwnEmbedCacheRows);
            if (!own_embed_cache_.init(emb_shard, t_emb->file_offset, cfg_.vocab_size, H, cache_rows, err)) {
                return false;
            }
            use_target_embed_ = false;
        }
    }

    // 2. Quantize & upload the ~513M body tensors into compact NVFP4-4/6 VRAM (~275 MiB).
    uint64_t free_b = 0ull, total_b = 0ull;
    std::string qerr;
    if (!query_vram_usage(free_b, total_b, qerr)) {
        dflash2_ops::clear_last_error();
        total_b = 0ull;
    }
    nvfp4_all_active_ = resolve_dfly2_nvfp4_all_auto(force_nvfp4_all, cfg_, total_b);

    const DFly2VramEstimate est = estimate_dfly2_vram(cfg_, nvfp4_all_active_, kMaxQueryWidth);
    const uint64_t weights_cap = align_up(est.weights_bytes + (2ull << 20), 4096ull);
    if (!weights_vram_.init(weights_cap, err)) return false;

    {
        const uint32_t hc_inter = cfg_.enable_hidden_correction ? cfg_.hidden_correction_intermediate_size : 0u;
        const uint64_t max_bf16 = std::max<uint64_t>({
            static_cast<uint64_t>(H) * (2u * H) * sizeof(uint16_t),
            static_cast<uint64_t>(FF) * H * sizeof(uint16_t),
            static_cast<uint64_t>(AQ) * H * sizeof(uint16_t),
            static_cast<uint64_t>(hc_inter) * (2u * H) * sizeof(uint16_t),
        }) + 4096ull;
        VramArena staging;
        if (!staging.init(max_bf16, err)) return false;
        std::vector<uint8_t> host_stage;

        auto read_tensor_evict = [&](const TensorInfo& t) -> bool {
            host_stage.resize(static_cast<size_t>(t.nbytes));
            if (!ar.read_tensor(t, host_stage.data(), err)) return false;
            ar.evict_range_dontneed(t.shard_index, t.file_offset, t.nbytes);
            return true;
        };

        auto load_nvfp4 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Nvfp4Matrix& out) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[0]) != rows || static_cast<uint32_t>(t->shape[1]) != cols) {
                err = "dfly2: missing/mismatch NVFP4 tensor " + name;
                return false;
            }
            if (!read_tensor_evict(*t)) return false;
            staging.reset();
            void* tmp = staging.alloc(t->nbytes, 256);
            if (!cuda_copy_h2d(tmp, host_stage.data(), t->nbytes, err)) return false;
            out.rows = rows;
            out.cols = cols;
            out.data = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.group_scales = static_cast<uint8_t*>(weights_vram_.alloc(out.group_scale_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_nvfp4_mse(tmp, out.data, out.group_scales, out.row_scales, rows, cols, err);
        };

        auto load_q6 = [&](const std::string& name, uint32_t rows, uint32_t cols, ops::Q6Matrix& out) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || t->dtype != DType::BF16 || t->shape.size() != 2 ||
                static_cast<uint32_t>(t->shape[0]) != rows || static_cast<uint32_t>(t->shape[1]) != cols) {
                err = "dfly2: missing/mismatch Q6 tensor " + name;
                return false;
            }
            if (!read_tensor_evict(*t)) return false;
            staging.reset();
            void* tmp = staging.alloc(t->nbytes, 256);
            if (!cuda_copy_h2d(tmp, host_stage.data(), t->nbytes, err)) return false;
            out.rows = rows;
            out.cols = cols;
            out.blocks = static_cast<uint8_t*>(weights_vram_.alloc(out.data_bytes(), 256));
            out.row_scales = static_cast<float*>(weights_vram_.alloc(out.row_scale_bytes(), 256));
            return ops::quantize_bf16_to_q6_32(tmp, out.blocks, out.row_scales, rows, cols, err);
        };

        auto load_f32_vec = [&](const std::string& name, uint64_t expected_elems, float*& out_dev,
                                std::vector<float>* out_host = nullptr) -> bool {
            const TensorInfo* t = ar.find(name);
            if (!t || (t->dtype != DType::BF16 && t->dtype != DType::F32) ||
                static_cast<uint64_t>(t->numel()) != expected_elems) {
                err = "dfly2: missing/mismatch F32 tensor " + name;
                return false;
            }
            if (!read_tensor_evict(*t)) return false;
            std::vector<float> host(static_cast<size_t>(expected_elems));
            if (t->dtype == DType::BF16) {
                const auto* src = reinterpret_cast<const uint16_t*>(host_stage.data());
                for (size_t i = 0u; i < host.size(); ++i) host[i] = bf16_to_f32_host(src[i]);
            } else {
                std::memcpy(host.data(), host_stage.data(), expected_elems * sizeof(float));
            }
            if (out_host != nullptr) {
                *out_host = host;
            } else {
                out_dev = static_cast<float*>(weights_vram_.alloc(expected_elems * sizeof(float), 256));
                if (!cuda_copy_h2d(out_dev, host.data(), expected_elems * sizeof(float), err)) return false;
            }
            return true;
        };

        // MTP fusion weights.
        if (!load_f32_vec("mtp_fusion.enorm.weight", H, mtp_enorm_)) return false;
        if (!load_f32_vec("mtp_fusion.hnorm.weight", H, mtp_hnorm_)) return false;
        if (nvfp4_all_active_) {
            if (!load_nvfp4("mtp_fusion.eh_proj.weight", H, 2u * H, mtp_eh_fp4_)) return false;
        } else {
            if (!load_q6("mtp_fusion.eh_proj.weight", H, 2u * H, mtp_eh_q6_)) return false;
        }
        if (!load_f32_vec("mtp_fusion.gate", H, mtp_gate_)) return false;
        if (cfg_.mtp_fusion == DFly2FusionMode::Broadcast) {
            if (!load_f32_vec("mtp_fusion.mask_gate", H, mtp_mask_gate_)) return false;
        } else if (cfg_.mtp_fusion == DFly2FusionMode::Fuse012) {
            if (!load_f32_vec("mtp_fusion.gate1", H, mtp_gate1_)) return false;
            if (!load_f32_vec("mtp_fusion.gate2", H, mtp_gate2_)) return false;
        }

        // Backbone layers.
        layers_.resize(cfg_.num_hidden_layers);
        for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            auto& L = layers_[l];
            if (!load_f32_vec(p + "input_layernorm.weight", H, L.input_ln)) return false;
            if (!load_f32_vec(p + "post_attention_layernorm.weight", H, L.post_ln)) return false;
            if (!load_nvfp4(p + "self_attn.q_proj.weight", AQ, H, L.q)) return false;
            if (nvfp4_all_active_) {
                if (!load_nvfp4(p + "self_attn.k_proj.weight", KV, H, L.k_fp4)) return false;
                if (!load_nvfp4(p + "self_attn.v_proj.weight", KV, H, L.v_fp4)) return false;
            } else {
                if (!load_q6(p + "self_attn.k_proj.weight", KV, H, L.k_q6)) return false;
                if (!load_q6(p + "self_attn.v_proj.weight", KV, H, L.v_q6)) return false;
            }
            if (!load_nvfp4(p + "self_attn.o_proj.weight", H, AQ, L.o)) return false;
            if (!load_nvfp4(p + "mlp.gate_proj.weight", FF, H, L.gate)) return false;
            if (!load_nvfp4(p + "mlp.up_proj.weight", FF, H, L.up)) return false;
            if (!load_nvfp4(p + "mlp.down_proj.weight", H, FF, L.down)) return false;
        }

        const std::string final_norm_name = ar.find("final_norm.weight") ? "final_norm.weight" : "norm.weight";
        if (!load_f32_vec(final_norm_name, H, final_norm_)) return false;

        // Optional hidden correction.
        if (cfg_.enable_hidden_correction) {
            if (!load_f32_vec("hidden_correction.hidden_norm.weight", H, hc_hidden_norm_)) return false;
            if (!load_f32_vec("hidden_correction.embed_norm.weight", H, hc_embed_norm_)) return false;
            if (!load_nvfp4("hidden_correction.gate_proj.weight", hc_inter, 2u * H, hc_gate_)) return false;
            if (!load_nvfp4("hidden_correction.up_proj.weight", hc_inter, 2u * H, hc_up_)) return false;
            if (!load_nvfp4("hidden_correction.down_proj.weight", H, hc_inter, hc_down_)) return false;
        }

        // Optional confidence head.
        if (cfg_.enable_confidence_head) {
            if (!load_f32_vec("confidence_head.proj.weight", H, conf_weight_)) return false;
            std::vector<float> bias_host;
            float* unused_dev = nullptr;
            if (!load_f32_vec("confidence_head.proj.bias", 1u, unused_dev, &bias_host)) return false;
            conf_bias_ = bias_host.empty() ? 0.0f : bias_host[0];
        }

        if (!cuda_sync(err)) return false;
    }
    ar.close();

    // 3. Allocate compact runtime VRAM scratch (0 MiB KV cache!).
    const uint32_t max_q = kMaxQueryWidth;
    const uint32_t hc_inter = cfg_.enable_hidden_correction ? cfg_.hidden_correction_intermediate_size : H;
    const uint32_t max_inter = std::max<uint32_t>(FF, hc_inter);
    const uint32_t max_xn_f16_cols = std::max<uint32_t>({2u * H, FF, hc_inter});
    const uint64_t runtime_cap = compute_dfly2_runtime_bytes(cfg_, max_q);
    if (!runtime_vram_.init(runtime_cap, err)) return false;

    auto alloc_f32 = [&](uint64_t n) -> float* {
        return static_cast<float*>(runtime_vram_.alloc(n * sizeof(float), 256));
    };
    d_emb_bf16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(H) * sizeof(uint16_t), 256));
    d_mask_embed_f32_ = alloc_f32(H);
    d_anchor_embed_f32_ = alloc_f32(H);
    d_x_ = alloc_f32(static_cast<uint64_t>(max_q) * H);
    d_xn_ = alloc_f32(static_cast<uint64_t>(max_q) * H);
    d_xn_f16_ = static_cast<uint16_t*>(
        runtime_vram_.alloc(static_cast<uint64_t>(max_q) * max_xn_f16_cols * sizeof(uint16_t), 256));
    d_cat_f32_ = alloc_f32(2ull * H);
    d_q_ = alloc_f32(static_cast<uint64_t>(max_q) * AQ);
    d_k_ = alloc_f32(static_cast<uint64_t>(max_q) * cfg_.head_dim);
    d_v_ = alloc_f32(static_cast<uint64_t>(max_q) * cfg_.head_dim);
    d_ao_ = alloc_f32(static_cast<uint64_t>(max_q) * AQ);
    d_ao_f16_ = static_cast<uint16_t*>(runtime_vram_.alloc(static_cast<uint64_t>(max_q) * AQ * sizeof(uint16_t), 256));
    d_tmp_ = alloc_f32(static_cast<uint64_t>(max_q) * H);
    d_mlp_h_ = alloc_f32(static_cast<uint64_t>(max_q) * max_inter);
    d_mlp_h_f16_ = static_cast<uint16_t*>(
        runtime_vram_.alloc(static_cast<uint64_t>(max_q) * max_inter * sizeof(uint16_t), 256));
    d_hidden_ = alloc_f32(static_cast<uint64_t>(max_q) * H);
    d_packed_h_ = alloc_f32(static_cast<uint64_t>(max_q) * H);
    d_corr_ = alloc_f32(H);
    d_step_logits_ = alloc_f32(DraftPosDist::kMaxK);
    const uint64_t split_ws_b =
        dfly2_ops::dual_source_mqa_splitk_workspace_bytes(max_q, cfg_.num_attention_heads, kMaxMqaSplits);
    d_mqa_split_ws_ = (split_ws_b > 0ull) ? runtime_vram_.alloc(split_ws_b, 256) : nullptr;
    d_cand_ids_ = static_cast<int32_t*>(
        runtime_vram_.alloc(static_cast<uint64_t>(max_q) * DraftPosDist::kMaxK * sizeof(int32_t), 256));
    d_cand_lp_ = alloc_f32(static_cast<uint64_t>(max_q) * DraftPosDist::kMaxK);
    d_topk_scratch_ = alloc_f32(dflash2_ops::topk_logprobs_scratch_floats(max_q, cfg_.vocab_size, DraftPosDist::kMaxK));
    d_sp_logits_ = alloc_f32(static_cast<uint64_t>(max_q) * kMaxSuppTokens);
    d_supp_ids_ = static_cast<int32_t*>(runtime_vram_.alloc(static_cast<uint64_t>(kMaxSuppTokens) * sizeof(int32_t), 256));
    d_supp_count_ = static_cast<uint32_t*>(runtime_vram_.alloc(256ull, 256));
    d_gather_k_dev_ = static_cast<uint32_t*>(runtime_vram_.alloc(256ull, 256));
    auto* d_out = static_cast<uint8_t*>(runtime_vram_.alloc(512ull, 256));
    d_out_tokens_ = reinterpret_cast<int32_t*>(d_out + 0);
    d_out_probs_ = reinterpret_cast<float*>(d_out_tokens_ + 16);
    d_out_conf_ = d_out_probs_ + 16;
    d_draft_dists_ = static_cast<DraftPosDist*>(runtime_vram_.alloc(16ull * sizeof(DraftPosDist), 256));

    // Pinned host staging (~32 KiB).
    uint64_t poff = 0ull;
    auto pres = [&](uint64_t bytes) -> uint64_t {
        poff = align_up(poff, 256ull);
        const uint64_t cur = poff;
        poff += bytes;
        return cur;
    };
    const uint64_t off_emb = pres(static_cast<uint64_t>(H) * sizeof(uint16_t));
    const uint64_t off_supp_ids = pres(static_cast<uint64_t>(kMaxSuppTokens) * sizeof(int32_t));
    const uint64_t off_supp_cnt = pres(sizeof(uint32_t));
    const uint64_t off_gather_k = pres(sizeof(uint32_t));
    const uint64_t off_out = pres(512ull);
    const uint64_t pinned_bytes = std::max<uint64_t>(64ull << 10, align_up(poff, 4096ull));
    if (!cuda_alloc_pinned_small(h_pinned_, pinned_bytes, err)) return false;
    auto* hb = static_cast<uint8_t*>(h_pinned_);
    h_emb_ = reinterpret_cast<uint16_t*>(hb + off_emb);
    h_supp_ids_ = reinterpret_cast<int32_t*>(hb + off_supp_ids);
    h_supp_count_ = reinterpret_cast<uint32_t*>(hb + off_supp_cnt);
    h_gather_k_ = reinterpret_cast<uint32_t*>(hb + off_gather_k);
    h_out_tokens_ = reinterpret_cast<int32_t*>(hb + off_out);
    h_out_probs_ = reinterpret_cast<float*>(h_out_tokens_ + 16);
    h_out_conf_ = h_out_probs_ + 16;

    // Pre-upload mask_embed_bf16_ if checkpoint supplied embed_tokens.weight.
    mask_embed_uploaded_ = false;
    mask_embed_target_key_ = nullptr;
    if (has_mask_embed_override_ && mask_embed_bf16_.size() == H) {
        std::vector<float> mask_f32(H);
        for (uint32_t i = 0u; i < H; ++i) mask_f32[i] = bf16_to_f32_host(mask_embed_bf16_[i]);
        if (!cuda_copy_h2d(d_mask_embed_f32_, mask_f32.data(), static_cast<uint64_t>(H) * sizeof(float), err) ||
            !cuda_sync(err)) {
            return false;
        }
        mask_embed_uploaded_ = true;
    }

    if (cfg_.vocab_size >= 65536u) {
        draft_vocab_limit_ = std::min<uint32_t>(65536u, cfg_.vocab_size);
    } else {
        draft_vocab_limit_ = 0u;
    }
    hc_topk_ = resolve_dfly2_hc_topk_from_env();
    fixed_mult_override_ = env::parse_env_f32("EXTENSA_DFLASH_FIXED_MULT", 0.0f, 0.0f, 2.0f, true);
    supp_bitset_.assign((cfg_.vocab_size + 7u) / 8u, static_cast<uint8_t>(0u));
    loaded_ = true;
    reset_supplement();
    load_sec_ = std::chrono::duration<double>(Clock::now() - t0).count();
    return true;
}

bool DFly2Drafter::reset(void* /*stream*/, std::string& /*err*/) {
    if (!loaded_) return true;
    reset_supplement();
    cost_model_greedy_.reset_acceptance();
    cost_model_stoch_.reset_acceptance();
    sam_skip_greedy_.reset();
    sam_skip_stoch_.reset();
    return true;
}

bool DFly2Drafter::fetch_embed_row_internal(int32_t tok_id,
                                            const DFlash2TargetView& target,
                                            uint16_t* dst_bf16,
                                            std::string& err) {
    if (tok_id < 0 || static_cast<uint32_t>(tok_id) >= cfg_.vocab_size) {
        err = "dfly2: embed token ID out of range";
        return false;
    }
    if (has_mask_embed_override_ && tok_id == cfg_.mask_token_id && mask_embed_bf16_.size() == cfg_.hidden_size) {
        std::memcpy(dst_bf16, mask_embed_bf16_.data(), static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t));
        return true;
    }
    if (!use_target_embed_) {
        return own_embed_cache_.lookup_bf16(static_cast<uint32_t>(tok_id), dst_bf16, err);
    }
    if (target.host_embed_table != nullptr) {
        if (target.embed_vocab_size > 0u && static_cast<uint32_t>(tok_id) >= target.embed_vocab_size) {
            err = "dfly2: target embed token ID out of range";
            return false;
        }
        std::memcpy(dst_bf16,
                    target.host_embed_table + static_cast<size_t>(tok_id) * cfg_.hidden_size,
                    static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t));
        return true;
    }
    if (target.fetch_embed_row != nullptr) {
        if (!target.fetch_embed_row(target.fetch_ctx, tok_id, dst_bf16)) {
            err = "dfly2: target fetch_embed_row failed";
            return false;
        }
        return true;
    }
    err = "dfly2: target view requires host_embed_table or fetch_embed_row";
    return false;
}

bool DFly2Drafter::run_hidden_correction_step(const float* h_row_dev,
                                              const void* prev_embed_dev,
                                              bool prev_embed_is_bf16,
                                              float* out_corr_dev,
                                              bool fast_tc,
                                              void* stream,
                                              std::string& err) {
    const uint32_t H = cfg_.hidden_size;
    const uint32_t hc_inter = cfg_.hidden_correction_intermediate_size;
    const bool tc_cat = fast_tc && (((2u * H) & 127u) == 0u);
    const bool tc_down = fast_tc && ((hc_inter & 127u) == 0u);
    if (!dfly2_ops::dual_rmsnorm_cat(h_row_dev, prev_embed_dev, prev_embed_is_bf16,
                                     hc_hidden_norm_, hc_embed_norm_,
                                     d_cat_f32_, tc_cat ? d_xn_f16_ : nullptr,
                                     1u, H, cfg_.rms_norm_eps, stream, err)) {
        return false;
    }
    if (!dflash2_ops::nvfp4_gate_up_swiglu_batch(hc_gate_, hc_up_, d_cat_f32_, tc_cat ? d_xn_f16_ : nullptr,
                                                 tc_down ? nullptr : d_mlp_h_,
                                                 tc_down ? d_mlp_h_f16_ : nullptr,
                                                 1u, stream, err)) {
        return false;
    }
    if (!dflash2_ops::nvfp4_gemv_batch(hc_down_, d_mlp_h_, tc_down ? d_mlp_h_f16_ : nullptr,
                                       d_tmp_, 1u, stream, err)) {
        return false;
    }
    return dfly2_ops::residual_add_rmsnorm(const_cast<float*>(h_row_dev), d_tmp_, nullptr,
                                           out_corr_dev, nullptr, 1u, H, cfg_.rms_norm_eps, stream, err);
}

bool DFly2Drafter::run_pruned_lmhead_topk(const ops::Q6Matrix& lm_head,
                                          const float* h_dev,
                                          uint32_t rows,
                                          uint32_t top_k,
                                          float* d_logits_buf,
                                          int32_t* out_ids_dev,
                                          float* out_lp_dev,
                                          bool /*fast_tc*/,
                                          void* stream,
                                          std::string& err) {
    const bool use_pruned =
        (draft_vocab_limit_ > 0u && draft_vocab_limit_ < lm_head.rows && lm_head.bf16_ref == nullptr &&
         (lm_head.cols & 1023u) == 0u);
    if (use_pruned) {
        if (supp_dirty_) {
            *h_supp_count_ = supp_count_;
            if (supp_count_ > 0u &&
                !cuda_copy_h2d_async(d_supp_ids_, h_supp_ids_,
                                     static_cast<uint64_t>(supp_count_) * sizeof(int32_t), stream, err)) {
                return false;
            }
            if (!cuda_copy_h2d_async(d_supp_count_, h_supp_count_, sizeof(uint32_t), stream, err)) return false;
            supp_dirty_ = false;
        }
        ops::Q6Matrix lm_lo = lm_head;
        lm_lo.rows = draft_vocab_limit_;
        if (!ops::gemv_q6_batch(lm_lo, h_dev, d_logits_buf, rows, stream, err)) return false;
        if (!ops::gemv_q6_gather_batch(lm_head, d_supp_ids_, d_supp_count_, kMaxSuppTokens,
                                       h_dev, d_sp_logits_, rows, stream, err)) {
            return false;
        }
        return dflash2_ops::topk_logprobs(d_logits_buf, rows, draft_vocab_limit_, top_k,
                                          d_topk_scratch_, out_ids_dev, out_lp_dev, stream, err,
                                          d_sp_logits_, kMaxSuppTokens, d_supp_ids_, d_supp_count_,
                                          lm_head.rows, nullptr, 1.0f);
    }
    if (!ops::gemv_q6_batch(lm_head, h_dev, d_logits_buf, rows, stream, err)) return false;
    return dflash2_ops::topk_logprobs(d_logits_buf, rows, lm_head.rows, top_k,
                                      d_topk_scratch_, out_ids_dev, out_lp_dev, stream, err,
                                      nullptr, 0u, nullptr, nullptr, 0u, nullptr, 1.0f);
}

bool DFly2Drafter::draft(const DFly2DraftRequest& req,
                         const DFly2TargetKvBinding& binding,
                         const DFlash2TargetView& target,
                         float* d_logits_buf,
                         void* stream,
                         DFly2DraftOutput& out,
                         std::string& err) {
    out.gpu_stoch_used = false;
    if (!loaded_) {
        err = "dfly2: drafter not loaded";
        return false;
    }
    if (!target.lm_head || !d_logits_buf || !out.draft_tokens) {
        err = "dfly2: null target lm_head, logits buffer, or output pointer";
        return false;
    }
    if (binding.num_layers != cfg_.num_hidden_layers || binding.target_hidden_dev == nullptr) {
        err = "dfly2: invalid target KV binding or null target_hidden_dev";
        return false;
    }
    const uint32_t N = req.num_draft_tokens;
    const uint32_t slot_offset = cfg_.sample_from_anchor ? 0u : 1u;
    const uint32_t Q = slot_offset + N;
    if (N == 0u || N > kMaxDraftTokens || Q > kMaxQueryWidth) {
        err = "dfly2: invalid num_draft_tokens (must yield 1 <= Q <= 16)";
        return false;
    }

    const uint32_t H = cfg_.hidden_size;
    const uint32_t AQ = cfg_.num_attention_heads * cfg_.head_dim;
    const float eps = cfg_.rms_norm_eps;
    const float softmax_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    const ops::Q6Matrix& lm_head = *target.lm_head;

    const bool fast_tc_base = dflash2_ops::fast_tc_supported();
    const bool tc_h = fast_tc_base && ((H & 127u) == 0u);
    const bool tc_2h = fast_tc_base && (((2u * H) & 127u) == 0u);
    const bool tc_aq = fast_tc_base && ((AQ & 127u) == 0u);
    const bool tc_ff = fast_tc_base && ((cfg_.intermediate_size & 127u) == 0u);

    // 1. Ensure device mask_embed_f32_ is populated (0 extra H2D on subsequent rounds).
    const void* tgt_key = target.host_embed_table ? static_cast<const void*>(target.host_embed_table)
                                                  : static_cast<const void*>(target.fetch_ctx);
    if (!has_mask_embed_override_ && (!mask_embed_uploaded_ || mask_embed_target_key_ != tgt_key)) {
        if (!fetch_embed_row_internal(cfg_.mask_token_id, target, h_emb_, err)) return false;
        if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t), stream, err) ||
            !dfly2_ops::convert_bf16_to_f32_row(d_emb_bf16_, d_mask_embed_f32_, H, stream, err) ||
            !cuda_stream_sync(stream, err)) {
            return false;
        }
        mask_embed_uploaded_ = true;
        mask_embed_target_key_ = tgt_key;
    }

    // 2. Upload anchor embedding (1 row = 6 KiB) and fill blocks[0..Q-1] = [anchor, mask, ..., mask].
    if (!fetch_embed_row_internal(req.anchor_tok, target, h_emb_, err)) return false;
    if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t), stream, err) ||
        !dfly2_ops::fill_anchor_and_mask(d_emb_bf16_, d_mask_embed_f32_, d_anchor_embed_f32_, d_x_, Q, H, stream, err)) {
        return false;
    }

    // 3. MTP fusion (anchor_embed + target_hidden -> slot0 / slot1 / broadcast / fuse012).
    if (!dfly2_ops::dual_rmsnorm_cat(d_anchor_embed_f32_, binding.target_hidden_dev, /*b_is_bf16=*/false,
                                     mtp_enorm_, mtp_hnorm_, d_cat_f32_, tc_2h ? d_xn_f16_ : nullptr,
                                     1u, H, eps, stream, err)) {
        return false;
    }
    if (nvfp4_all_active_) {
        if (!dflash2_ops::nvfp4_gemv_batch(mtp_eh_fp4_, d_cat_f32_, tc_2h ? d_xn_f16_ : nullptr,
                                           d_tmp_, 1u, stream, err)) {
            return false;
        }
    } else {
        if (!ops::gemv_q6_batch(mtp_eh_q6_, d_cat_f32_, d_tmp_, 1u, stream, err, tc_2h ? d_xn_f16_ : nullptr)) {
            return false;
        }
    }
    if (!dfly2_ops::mtp_fusion_apply(d_x_, d_tmp_, mtp_gate_, mtp_mask_gate_, mtp_gate1_, mtp_gate2_,
                                     Q, H, cfg_.mtp_fusion, stream, err)) {
        return false;
    }

    // 4. 4L NoPE MQA Transformer backbone (0-KV read-only target DSA KV + causal draft scratch K/V).
    if (!dflash2_ops::rmsnorm_rows(d_x_, layers_[0].input_ln, d_xn_, Q, H, eps, stream, err,
                                   tc_h ? d_xn_f16_ : nullptr)) {
        return false;
    }

    for (uint32_t l = 0u; l < cfg_.num_hidden_layers; ++l) {
        const auto& L = layers_[l];
        if (!dflash2_ops::nvfp4_gemv_batch(L.q, d_xn_, tc_h ? d_xn_f16_ : nullptr, d_q_, Q, stream, err)) return false;
        if (nvfp4_all_active_) {
            if (!dflash2_ops::nvfp4_gemv_batch(L.k_fp4, d_xn_, tc_h ? d_xn_f16_ : nullptr, d_k_, Q, stream, err) ||
                !dflash2_ops::nvfp4_gemv_batch(L.v_fp4, d_xn_, tc_h ? d_xn_f16_ : nullptr, d_v_, Q, stream, err)) {
                return false;
            }
        } else {
            if (!ops::gemv_q6_batch(L.k_q6, d_xn_, d_k_, Q, stream, err, tc_h ? d_xn_f16_ : nullptr) ||
                !ops::gemv_q6_batch(L.v_q6, d_xn_, d_v_, Q, stream, err, tc_h ? d_xn_f16_ : nullptr)) {
                return false;
            }
        }
        if (binding.prepare_layer_kv != nullptr &&
            !binding.prepare_layer_kv(binding.prepare_layer_kv_ctx, l, stream, err)) {
            return false;
        }
        if (!dfly2_ops::dual_source_mqa_nope(
                d_q_, binding.target_kv[l], binding.selected_snap[l], d_k_, d_v_,
                tc_aq ? nullptr : d_ao_, tc_aq ? d_ao_f16_ : nullptr,
                Q, cfg_.num_attention_heads, binding.ctx_len, binding.target_index_topk,
                cfg_.context_local_window, binding.is_sparse, softmax_scale,
                d_mqa_split_ws_, kMaxMqaSplits, stream, err)) {
            return false;
        }
        if (!dflash2_ops::nvfp4_gemv_batch(L.o, d_ao_, tc_aq ? d_ao_f16_ : nullptr, d_tmp_, Q, stream, err)) {
            return false;
        }
        if (!dfly2_ops::residual_add_rmsnorm(d_x_, d_tmp_, L.post_ln, d_xn_, tc_h ? d_xn_f16_ : nullptr,
                                             Q, H, eps, stream, err)) {
            return false;
        }
        if (!dflash2_ops::nvfp4_gate_up_swiglu_batch(L.gate, L.up, d_xn_, tc_h ? d_xn_f16_ : nullptr,
                                                     tc_ff ? nullptr : d_mlp_h_,
                                                     tc_ff ? d_mlp_h_f16_ : nullptr, Q, stream, err)) {
            return false;
        }
        if (!dflash2_ops::nvfp4_gemv_batch(L.down, d_mlp_h_, tc_ff ? d_mlp_h_f16_ : nullptr,
                                           d_tmp_, Q, stream, err)) {
            return false;
        }
        const bool is_last = (l + 1u == cfg_.num_hidden_layers);
        if (!is_last) {
            if (!dfly2_ops::residual_add_rmsnorm(d_x_, d_tmp_, layers_[l + 1u].input_ln, d_xn_,
                                                 tc_h ? d_xn_f16_ : nullptr, Q, H, eps, stream, err)) {
                return false;
            }
        } else {
            if (!dfly2_ops::residual_add_rmsnorm(d_x_, d_tmp_, final_norm_, d_hidden_, nullptr,
                                                 Q, H, eps, stream, err)) {
                return false;
            }
        }
    }

    // 5. Hidden Correction + Candidate Scoring + Confidence Head + Greedy/Stochastic Sampling.
    const bool stochastic = (req.temperature > 0.0f);
    const float eff_fixed_mult = (req.fixed_mult > 0.0f) ? req.fixed_mult : fixed_mult_override_;
    const uint32_t raw_k = (hc_topk_ > 0u) ? hc_topk_ : kDefaultHcTopK;
    const uint32_t cand_k = std::min<uint32_t>(std::max<uint32_t>(1u, raw_k),
                                               std::min<uint32_t>(DraftPosDist::kMaxK, lm_head.rows));
    const uint32_t eff_target_topk =
        (req.target_top_k > 0u) ? std::min<uint32_t>(req.target_top_k, cand_k) : cand_k;
    const bool can_gather = (lm_head.bf16_ref == nullptr && (lm_head.cols & 1023u) == 0u);
    const bool use_kxk = cfg_.enable_hidden_correction && (hc_topk_ > 0u) && can_gather;

    const float* conf_w = cfg_.enable_confidence_head ? conf_weight_ : nullptr;
    const float conf_b = cfg_.enable_confidence_head ? conf_bias_ : 0.0f;

    if (!cfg_.enable_hidden_correction) {
        if (!run_pruned_lmhead_topk(lm_head, d_hidden_ + static_cast<size_t>(slot_offset) * H,
                                    N, cand_k, d_logits_buf, d_cand_ids_, d_cand_lp_, tc_h, stream, err)) {
            return false;
        }
        for (uint32_t s = 0u; s < N; ++s) {
            if (!dfly2_ops::confidence_and_sample_step(
                    d_cand_ids_ + static_cast<size_t>(s) * cand_k,
                    d_cand_lp_ + static_cast<size_t>(s) * cand_k,
                    cand_k, /*scores_are_logprobs=*/true,
                    d_hidden_ + static_cast<size_t>(slot_offset + s) * H,
                    conf_w, conf_b, H,
                    req.temperature, req.top_p, req.min_p, eff_target_topk,
                    req.seed, req.pos + 1 + static_cast<int32_t>(s),
                    req.beta_low_h, req.beta_high_h, eff_fixed_mult,
                    d_out_tokens_ + s, d_out_probs_ + s, d_out_conf_ + s,
                    stochastic ? (d_draft_dists_ + s) : nullptr, stream, err)) {
                return false;
            }
        }
    } else if (use_kxk) {
        // Exact single-GPU KxK path: ONE batched lm_head over [c0, h[slot+1..slot+N-1]],
        // followed by (N-1) tiny B=1 HC + 64-row gather steps.
        if (!run_hidden_correction_step(d_hidden_ + static_cast<size_t>(slot_offset) * H,
                                        d_anchor_embed_f32_, /*prev_embed_is_bf16=*/false,
                                        d_packed_h_, fast_tc_base, stream, err)) {
            return false;
        }
        if (N > 1u) {
            if (!cuda_copy_d2d_async(d_packed_h_ + H,
                                     d_hidden_ + static_cast<size_t>(slot_offset + 1u) * H,
                                     static_cast<uint64_t>(N - 1u) * H * sizeof(float), stream, err)) {
                return false;
            }
        }
        if (!run_pruned_lmhead_topk(lm_head, d_packed_h_, N, cand_k,
                                    d_logits_buf, d_cand_ids_, d_cand_lp_, tc_h, stream, err)) {
            return false;
        }
        // Step 0: cand_ids[0] and cand_lp[0] are already exact scores of c0.
        if (!dfly2_ops::confidence_and_sample_step(
                d_cand_ids_, d_cand_lp_, cand_k, /*scores_are_logprobs=*/true,
                d_packed_h_, conf_w, conf_b, H,
                req.temperature, req.top_p, req.min_p, eff_target_topk,
                req.seed, req.pos + 1,
                req.beta_low_h, req.beta_high_h, eff_fixed_mult,
                d_out_tokens_, d_out_probs_, d_out_conf_,
                stochastic ? d_draft_dists_ : nullptr, stream, err)) {
            return false;
        }
        if (N > 1u) {
            *h_gather_k_ = cand_k;
            if (!cuda_copy_h2d_async(d_gather_k_dev_, h_gather_k_, sizeof(uint32_t), stream, err) ||
                !cuda_copy_d2h_async(h_out_tokens_, d_out_tokens_, sizeof(int32_t), stream, err) ||
                !cuda_stream_sync(stream, err)) {
                return false;
            }
            for (uint32_t s = 1u; s < N; ++s) {
                if (!fetch_embed_row_internal(h_out_tokens_[s - 1u], target, h_emb_, err)) return false;
                if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t), stream, err)) {
                    return false;
                }
                if (!run_hidden_correction_step(d_hidden_ + static_cast<size_t>(slot_offset + s) * H,
                                                d_emb_bf16_, /*prev_embed_is_bf16=*/true,
                                                d_corr_, fast_tc_base, stream, err)) {
                    return false;
                }
                if (!ops::gemv_q6_gather_batch(lm_head, d_cand_ids_ + static_cast<size_t>(s) * cand_k,
                                               d_gather_k_dev_, cand_k, d_corr_, d_step_logits_, 1u, stream, err)) {
                    return false;
                }
                if (!dfly2_ops::confidence_and_sample_step(
                        d_cand_ids_ + static_cast<size_t>(s) * cand_k, d_step_logits_, cand_k,
                        /*scores_are_logprobs=*/false, d_corr_, conf_w, conf_b, H,
                        req.temperature, req.top_p, req.min_p, eff_target_topk,
                        req.seed, req.pos + 1 + static_cast<int32_t>(s),
                        req.beta_low_h, req.beta_high_h, eff_fixed_mult,
                        d_out_tokens_ + s, d_out_probs_ + s, d_out_conf_ + s,
                        stochastic ? (d_draft_dists_ + s) : nullptr, stream, err)) {
                    return false;
                }
                if (s + 1u < N) {
                    if (!cuda_copy_d2h_async(h_out_tokens_ + s, d_out_tokens_ + s, sizeof(int32_t), stream, err) ||
                        !cuda_stream_sync(stream, err)) {
                        return false;
                    }
                }
            }
        }
    } else {
        // Sequential full-pruned HC mode (EXTENSA_DFLY2_HC_TOPK=0 or non-gatherable lm_head).
        for (uint32_t s = 0u; s < N; ++s) {
            const void* prev_emb = d_anchor_embed_f32_;
            bool prev_is_bf16 = false;
            if (s > 0u) {
                if (!fetch_embed_row_internal(h_out_tokens_[s - 1u], target, h_emb_, err)) return false;
                if (!cuda_copy_h2d_async(d_emb_bf16_, h_emb_, static_cast<uint64_t>(H) * sizeof(uint16_t), stream, err)) {
                    return false;
                }
                prev_emb = d_emb_bf16_;
                prev_is_bf16 = true;
            }
            if (!run_hidden_correction_step(d_hidden_ + static_cast<size_t>(slot_offset + s) * H,
                                            prev_emb, prev_is_bf16, d_corr_, fast_tc_base, stream, err)) {
                return false;
            }
            if (!run_pruned_lmhead_topk(lm_head, d_corr_, 1u, cand_k,
                                        d_logits_buf, d_cand_ids_, d_cand_lp_, tc_h, stream, err)) {
                return false;
            }
            if (!dfly2_ops::confidence_and_sample_step(
                    d_cand_ids_, d_cand_lp_, cand_k, /*scores_are_logprobs=*/true,
                    d_corr_, conf_w, conf_b, H,
                    req.temperature, req.top_p, req.min_p, eff_target_topk,
                    req.seed, req.pos + 1 + static_cast<int32_t>(s),
                    req.beta_low_h, req.beta_high_h, eff_fixed_mult,
                    d_out_tokens_ + s, d_out_probs_ + s, d_out_conf_ + s,
                    stochastic ? (d_draft_dists_ + s) : nullptr, stream, err)) {
                return false;
            }
            if (s + 1u < N) {
                if (!cuda_copy_d2h_async(h_out_tokens_ + s, d_out_tokens_ + s, sizeof(int32_t), stream, err) ||
                    !cuda_stream_sync(stream, err)) {
                    return false;
                }
            }
        }
    }

    if (!cuda_copy_d2h_async(h_out_tokens_, d_out_tokens_, 48u * sizeof(uint32_t), stream, err) ||
        !cuda_stream_sync(stream, err)) {
        return false;
    }

    std::memcpy(out.draft_tokens, h_out_tokens_, static_cast<size_t>(N) * sizeof(int32_t));
    if (out.draft_probs) std::memcpy(out.draft_probs, h_out_probs_, static_cast<size_t>(N) * sizeof(float));
    if (out.draft_conf) std::memcpy(out.draft_conf, h_out_conf_, static_cast<size_t>(N) * sizeof(float));
    if (stochastic) {
        out.gpu_stoch_used = true;
        if (out.host_dists != nullptr) {
            if (!cuda_copy_d2h_async(out.host_dists, d_draft_dists_,
                                     static_cast<size_t>(N) * sizeof(DraftPosDist), stream, err) ||
                !cuda_stream_sync(stream, err)) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace extensa::kit
