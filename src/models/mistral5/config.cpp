#include "extensa/models/mistral5/config.hpp"

#include "extensa/core/assert.hpp"
#include "extensa/core/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace extensa::models::mistral5 {

namespace {

// Typed access to one JSON object. The first problem is kept in `err`; later reads return defaults.
class Reader {
public:
    Reader(const json::Value* obj, std::string path, std::string& err) : obj_(obj), path_(std::move(path)), err_(err) {
        if (obj_ == nullptr || !obj_->is_object()) fail("", "missing or not an object");
    }

    const json::Value* get(std::string_view key) const { return obj_ != nullptr ? obj_->get(key) : nullptr; }
    Reader child(std::string_view key) const { return Reader(get(key), path_ + std::string(key) + ".", err_); }
    bool present(std::string_view key) const {
        const auto* v = get(key);
        return v != nullptr && !v->is_null();
    }

    uint32_t u32(std::string_view key) const {
        const auto* v = get(key);
        const int64_t x = v != nullptr && v->is_int() ? v->as_i64() : 0;
        // Dimensions are capped at 2^24 so that products of two fit comfortably in 64 bits.
        if (x <= 0 || x > (1 << 24)) {
            fail(key, "expected an integer in [1, 2^24]");
            return 0;
        }
        return static_cast<uint32_t>(x);
    }
    float f32(std::string_view key) const {
        const auto* v = get(key);
        if (v == nullptr || !v->is_number() || !std::isfinite(v->as_f64())) {
            fail(key, "expected a finite number");
            return 0.0f;
        }
        return static_cast<float>(v->as_f64());
    }
    bool boolean(std::string_view key) const {
        const auto* v = get(key);
        if (v == nullptr || !v->is_bool()) fail(key, "expected a boolean");
        return v != nullptr && v->as_bool();
    }
    bool boolean_or(std::string_view key, bool def) const { return present(key) ? boolean(key) : def; }
    std::string str(std::string_view key) const {
        const auto* v = get(key);
        if (v == nullptr || !v->is_string()) {
            fail(key, "expected a string");
            return {};
        }
        return v->as_string();
    }
    // The engine implements exactly one value of this option.
    std::string only(std::string_view key, std::string_view supported) const {
        std::string s = str(key);
        if (s != supported) fail(key, "unsupported value '" + s + "' (expected '" + std::string(supported) + "')");
        return s;
    }
    void must_be_absent(std::string_view key) const {
        if (present(key)) fail(key, "unsupported option is set");
    }
    void fail(std::string_view key, const std::string& what) const {
        if (err_.empty()) err_ = "params.json: " + path_ + std::string(key) + ": " + what;
    }

private:
    const json::Value* obj_;
    std::string path_;
    std::string& err_;
};

bool parse_sharing_word(std::string_view w, DsaSharing& out) {
    if (w == "off") out = DsaSharing::Off;
    else if (w == "full") out = DsaSharing::Full;
    else if (w == "shared") out = DsaSharing::Shared;
    else return false;
    return true;
}

// The released checkpoints store a comma-separated string; a JSON array of strings is accepted too.
bool parse_sharing(const json::Value* v, std::vector<DsaSharing>& out) {
    out.clear();
    if (v == nullptr) return false;
    DsaSharing s{};
    if (v->is_array()) {
        for (const auto& item : v->as_array()) {
            if (!item.is_string() || !parse_sharing_word(item.as_string(), s)) return false;
            out.push_back(s);
        }
        return true;
    }
    if (!v->is_string()) return false;
    std::string_view rest = v->as_string();
    while (true) {
        const size_t comma = rest.find(',');
        if (!parse_sharing_word(rest.substr(0, comma), s)) return false;
        out.push_back(s);
        if (comma == std::string_view::npos) return true;
        rest.remove_prefix(comma + 1);
    }
}

bool build_topology(Mistral5Config& c, std::string& err) {
    const std::string& pat = c.hybrid_layer_pattern;
    if (pat.size() != c.n_layers) {
        err = "params.json: hybrid_layer_pattern has " + std::to_string(pat.size()) + " sublayers, n_layers is " +
              std::to_string(c.n_layers);
        return false;
    }
    for (uint32_t i = 0; i < c.n_layers; ++i) {
        const char ch = pat[i];
        const auto bad = [&](const char* what) {
            err = "params.json: hybrid_layer_pattern[" + std::to_string(i) + "] = '" + ch + "': " + what;
            return false;
        };
        SublayerDescriptor s;
        s.sublayer = i;
        s.checkpoint_index = i;
        if (ch == 'M' || ch == '*') {
            BlockDescriptor b;
            b.mixer_checkpoint_index = i;
            if (ch == 'M') {
                s.kind = b.mixer = SublayerKind::Gdp;
                s.kind_index = b.gdp_index = c.num_gdp_layers++;
            } else {
                s.kind = b.mixer = SublayerKind::Dsa;
                s.kind_index = b.dsa_index = c.num_dsa_layers++;
            }
            c.blocks.push_back(b);
        } else if (ch == '-' || ch == 'E') {
            if (c.blocks.empty() || c.blocks.back().ffn != FfnKind::None) return bad("no preceding mixer to fold into");
            BlockDescriptor& b = c.blocks.back();
            if (ch == '-') {
                s.kind = SublayerKind::DenseFfn;
                s.kind_index = b.dense_index = c.num_dense_ffn_layers++;
                b.ffn = FfnKind::Dense;
            } else {
                s.kind = SublayerKind::Moe;
                s.kind_index = b.moe_index = c.num_moe_layers++;
                s.checkpoint_index = b.mixer_checkpoint_index;  // shortcut_moe_pos1
                b.ffn = FfnKind::Moe;
            }
            b.ffn_checkpoint_index = s.checkpoint_index;
        } else {
            return bad("unknown sublayer type");
        }
        s.block = c.num_blocks() - 1;
        c.sublayers.push_back(s);

        const bool wants_dsa = s.kind == SublayerKind::Dsa;
        if (wants_dsa != (c.dsa.sharing[i] != DsaSharing::Off)) return bad("disagrees with dsa.sharing");
    }
    return true;
}

}  // namespace

bool parse_config(std::string_view params_json, Mistral5Config& out, std::string& err) {
    err.clear();
    const auto parsed = json::parse(params_json);
    if (!parsed.ok) {
        err = "failed to parse params.json: " + parsed.error;
        return false;
    }
    Mistral5Config c;
    const Reader root(&parsed.value, "", err);
    c.dim = root.u32("dim");
    c.hidden_dim = root.u32("hidden_dim");
    c.n_layers = root.u32("n_layers");
    c.vocab_size = root.u32("vocab_size");
    c.max_position_embeddings = root.u32("max_position_embeddings");
    c.norm_eps = root.f32("norm_eps");
    c.nope = root.only("nope", "nope");
    c.unemb_logits_in_fp32 = root.boolean("unemb_logits_in_fp32");
    c.hybrid_layer_pattern = root.str("hybrid_layer_pattern");
    root.only("layer_naming_convention", "megatron");
    c.ffn_type = root.only("ffn_type", "squared_relu");
    c.squared_relu_tanh_clamp_scale = root.f32("squared_relu_tanh_clamp_scale");
    if (root.boolean("tied_embeddings")) root.fail("tied_embeddings", "tied embeddings are not supported");
    for (const char* key : {"yarn", "kv_sharing", "ragged_attention", "softmax_tanh_gating", "llama_4_scaling"}) {
        root.must_be_absent(key);
    }
    c.has_vision = root.present("vision_encoder");

    const Reader gdp = root.child("gdp");
    c.gdp.n_qk_heads = gdp.u32("n_qk_heads");
    c.gdp.n_v_heads = gdp.u32("n_v_heads");
    c.gdp.qk_head_dim = gdp.u32("qk_head_dim");
    c.gdp.v_head_dim = gdp.u32("v_head_dim");
    c.gdp.num_householder = gdp.u32("num_householder");
    c.gdp.conv_kernel = gdp.u32("conv_kernel_size");
    c.gdp.output_gate = gdp.only("output_gate", "mamba2");
    const Reader decay = gdp.child("decay");
    decay.only("activation", "softplus");
    if (decay.present("lower_bound")) c.gdp.decay_lower_bound = decay.f32("lower_bound");
    if (c.gdp.n_qk_heads != c.gdp.n_v_heads) gdp.fail("n_v_heads", "must equal n_qk_heads");

    // Attention heads live at the top level; the `dsa` block describes only the indexer.
    const Reader dsa = root.child("dsa");
    c.dsa.n_heads = root.u32("n_heads");
    c.dsa.n_kv_heads = root.u32("n_kv_heads");
    c.dsa.head_dim = root.u32("head_dim");
    c.dsa.topk = dsa.u32("topk");
    c.dsa.indexer_heads = dsa.u32("n_heads");
    c.dsa.indexer_dim = dsa.u32("head_dim");
    c.dsa.indexer_eps = dsa.f32("norm_eps");
    c.dsa.fp8_indexer = dsa.boolean("fp8_indexer");
    c.dsa.fp8_kv_cache = dsa.boolean("fp8_kv_cache");
    if (!parse_sharing(dsa.get("sharing"), c.dsa.sharing)) {
        dsa.fail("sharing", "expected a list of off/full/shared");
    } else if (c.dsa.sharing.size() != c.n_layers) {
        dsa.fail("sharing", "expected one entry per sublayer");
    }

    const Reader moe = root.child("moe");
    c.moe.num_experts = moe.u32("num_experts");
    c.moe.top_k = moe.u32("num_experts_per_tok");
    c.moe.expert_latent_dim = moe.u32("expert_latent_dim");
    c.moe.expert_hidden_dim = moe.u32("expert_hidden_dim");
    c.moe.num_shared_experts = moe.u32("num_shared_experts");
    c.moe.routed_scale = moe.f32("routed_scale");
    c.moe.shortcut_moe_pos1 = moe.boolean("shortcut_moe_pos1");
    moe.only("renorm_strategy", "NORMALIZED_SIGMOID");
    moe.only("experts_fake_quant", "mxfp4");
    const std::string bias_space = moe.str("router_bias_space");
    if (bias_space == "score") c.moe.router_bias_space = RouterBiasSpace::Score;
    else if (bias_space == "logit") c.moe.router_bias_space = RouterBiasSpace::Logit;
    else moe.fail("router_bias_space", "expected 'score' or 'logit'");
    if (!c.moe.shortcut_moe_pos1) moe.fail("shortcut_moe_pos1", "only the shortcut layout is supported");
    if (!moe.boolean("use_load_balancing_bias")) moe.fail("use_load_balancing_bias", "router_biases are required");
    if (!moe.boolean("expert_latent_rms_norm")) moe.fail("expert_latent_rms_norm", "routed_expert_norm is required");
    if (c.moe.top_k > c.moe.num_experts) moe.fail("num_experts_per_tok", "exceeds num_experts");
    if (c.moe.num_shared_experts != 1) moe.fail("num_shared_experts", "only one shared expert is supported");
    if (c.moe.expert_latent_dim % 32 != 0) moe.fail("expert_latent_dim", "must be a multiple of 32 (MXFP4 block)");
    if (c.moe.expert_hidden_dim % 32 != 0) moe.fail("expert_hidden_dim", "must be a multiple of 32 (MXFP4 block)");

    const Reader wide = root.child("residual").child("wide_residual");
    c.wide_residual.num_residuals = wide.u32("num_residuals");
    c.wide_residual.wide_embedding = wide.boolean("wide_embedding");
    c.wide_residual.write_init_scale = wide.f32("write_init_scale");
    c.wide_residual.residual_in_fp32 = wide.boolean_or("residual_in_fp32", false);
    const Reader retention = wide.child("retention");
    c.wide_residual.retention_init = retention.f32("init");
    c.wide_residual.retention_max_forget = retention.f32("max_forget");
    if (c.wide_residual.wide_embedding) wide.fail("wide_embedding", "wide embeddings are not supported");

    if (root.present("mtp")) {
        const Reader mtp = root.child("mtp");
        c.mtp.n_layers = mtp.u32("n_layers");
        c.mtp.depth = mtp.u32("depth");
        c.mtp.is_moe = mtp.boolean("is_moe");
        c.mtp.shortcut_moe = mtp.boolean_or("shortcut_moe", false);
        const Reader mdsa = mtp.child("dsa");
        c.mtp.topk = mdsa.u32("topk");
        c.mtp.indexer_heads = mdsa.u32("n_heads");
        c.mtp.indexer_dim = mdsa.u32("head_dim");
        c.mtp.fp8_indexer = mdsa.boolean("fp8_indexer");
        c.mtp.fp8_kv_cache = mdsa.boolean("fp8_kv_cache");
        if (!c.mtp.is_moe) mtp.fail("is_moe", "only MoE MTP layers are supported");
    }

    if (root.present("quantization")) {
        const Reader q = root.child("quantization");
        q.only("qformat_weight", "fp8_e4m3");
        q.only("qscheme_weight", "BLOCK");
        if (q.u32("block_size_in") != 32) q.fail("block_size_in", "only 1x32 MXFP8 blocks are supported");
        if (q.u32("block_size_out") != 1) q.fail("block_size_out", "only 1x32 MXFP8 blocks are supported");
        if (!q.boolean("use_ue8m0_for_qscales")) q.fail("use_ue8m0_for_qscales", "UE8M0 scales are required");
        if (!q.boolean("quantize_attn_projections") || !q.boolean("quantize_indexer_q_projection")) {
            q.fail("quantize_attn_projections", "partially quantized attention is not supported");
        }
        c.has_checkpoint_qscales = true;
    }

    if (!err.empty()) return false;
    if (!build_topology(c, err)) return false;
    out = std::move(c);
    return true;
}

bool load_config(const std::string& model_dir, Mistral5Config& out, std::string& err) {
    const std::string path = model_dir + "/params.json";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    std::string text;
    char buf[8192];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
        text.append(buf, n);
        if (text.size() > (1u << 20)) break;  // real files are about 4 KB
    }
    const bool read_failed = std::ferror(f) != 0;
    std::fclose(f);
    if (read_failed || text.size() > (1u << 20)) {
        err = (read_failed ? "read error on " : "unexpectedly large file ") + path;
        return false;
    }
    return parse_config(text, out, err);
}

uint32_t Mistral5Config::block_for_checkpoint_index(uint32_t index) const {
    if (index >= sublayers.size() || sublayers[index].checkpoint_index != index) return kNoIndex;
    return sublayers[index].block;
}

uint32_t Mistral5Config::block_for_kind_index(SublayerKind kind, uint32_t kind_index) const {
    for (const auto& s : sublayers) {
        if (s.kind == kind && s.kind_index == kind_index) return s.block;
    }
    return kNoIndex;
}

ExpertSlotLayout Mistral5Config::expert_slot_layout() const {
    const uint64_t hidden = moe.expert_hidden_dim;
    const uint64_t latent = moe.expert_latent_dim;
    ExpertSlotLayout l;
    l.w1_data_bytes = hidden * (latent / 2);
    l.w1_scale_bytes = hidden * (latent / 32);
    l.w2_data_bytes = latent * (hidden / 2);
    l.w2_scale_bytes = latent * (hidden / 32);
    l.w1_scale_off = l.w1_data_off + l.w1_data_bytes;
    l.w2_data_off = l.w1_scale_off + l.w1_scale_bytes;
    l.w2_scale_off = l.w2_data_off + l.w2_data_bytes;
    l.slot_bytes = l.w2_scale_off + l.w2_scale_bytes;
    return l;
}

uint64_t Mistral5Config::dsa_fp8_kv_bytes_per_tok() const {
    const uint64_t kv = 2ull * dsa.n_kv_heads * dsa.head_dim;
    return kv + (kv / 128) * sizeof(float);
}

uint64_t Mistral5Config::dsa_bf16_kv_bytes_per_tok() const { return 2ull * dsa.n_kv_heads * dsa.head_dim * 2ull; }

uint64_t Mistral5Config::dsa_idx_k_bytes_per_tok() const { return dsa.indexer_dim + sizeof(float); }

uint64_t Mistral5Config::gdp_state_bytes(bool fp16_state) const {
    const uint64_t state = static_cast<uint64_t>(gdp.n_v_heads) * gdp.qk_head_dim * gdp.v_head_dim * (fp16_state ? 2u : 4u);
    const uint64_t conv = static_cast<uint64_t>(gdp.conv_channels()) * (gdp.conv_kernel - 1) * sizeof(float);
    return num_gdp_layers * (state + conv);
}

// ---------------------------------------------------------------------------------------------------------------

std::string qscale_name(std::string_view weight_name) {
    constexpr std::string_view kSuffix = ".weight";
    EXTENSA_ASSERT(weight_name.ends_with(kSuffix));
    weight_name.remove_suffix(kSuffix.size());
    return std::string(weight_name) + ".qscale_weight";
}

std::vector<DenseTensorSpec> dense_tensor_specs(const Mistral5Config& c) {
    std::vector<DenseTensorSpec> out;
    out.reserve(1200);
    std::string prefix;
    bool mtp = false;
    const auto add = [&](const char* name, uint32_t rows, uint32_t cols, DenseRole role, bool qscale = false) {
        const DType dt = std::string_view(name) == "router_biases" ? DType::F32 : DType::BF16;
        out.push_back({prefix + name, dt, rows, cols, role, qscale && c.has_checkpoint_qscales, mtp});
    };
    const auto exact = [&](const char* name, uint32_t rows, uint32_t cols = 0) { add(name, rows, cols, DenseRole::ExactBf16); };
    const auto cast = [&](const char* name, uint32_t rows) { add(name, rows, 0, DenseRole::CastF32); };
    const auto proj = [&](const char* name, uint32_t rows, uint32_t cols, bool qscale) {
        add(name, rows, cols, DenseRole::Projection, qscale);
    };

    const uint32_t streams = c.wide_residual.num_residuals;
    const auto add_dsa = [&](uint32_t idx_heads, uint32_t idx_dim) {
        const uint32_t kv = c.dsa.n_kv_heads * c.dsa.head_dim;
        proj("attention.wq.weight", c.dsa.n_heads * c.dsa.head_dim, c.dim, true);
        proj("attention.wk.weight", kv, c.dim, true);
        proj("attention.wv.weight", kv, c.dim, true);
        proj("attention.wo.weight", c.dim, c.dsa.n_heads * c.dsa.head_dim, true);
        proj("attention.indexer.wq_b.weight", idx_heads * idx_dim, c.dim, true);
        proj("attention.indexer.wk.weight", idx_dim, c.dim, false);
        exact("attention.indexer.weights_proj.weight", idx_heads, c.dim);
        exact("attention.indexer.q_input_norm.weight", c.dim);
        exact("attention.indexer.q_input_norm.bias", c.dim);
        exact("attention.indexer.k_norm.weight", idx_dim);
        exact("attention.indexer.k_norm.bias", idx_dim);
    };
    const auto add_moe = [&] {
        add("gate.weight", c.moe.num_experts, c.dim, DenseRole::RouterGate);
        cast("router_biases", c.moe.num_experts);
        proj("routed_expert_down_proj.weight", c.moe.expert_latent_dim, c.dim, false);
        proj("routed_expert_up_proj.weight", c.dim, c.moe.expert_latent_dim, false);
        exact("routed_expert_norm.weight", c.moe.expert_latent_dim);
        proj("shared_experts.w1.weight", c.moe.expert_hidden_dim, c.dim, true);
        proj("shared_experts.w2.weight", c.dim, c.moe.expert_hidden_dim, true);
    };

    add("tok_embeddings.weight", c.vocab_size, c.dim, DenseRole::HostEmbedding);
    exact("norm.weight", c.dim);
    proj("output.weight", c.vocab_size, c.dim, false);
    cast("wide_residual_readout.read_logit", streams);

    for (const auto& b : c.blocks) {
        prefix = "layers." + std::to_string(b.mixer_checkpoint_index) + ".";
        exact("attention_norm.weight", c.dim);
        cast("attention_connection.reader.read_logit", streams);
        cast("attention_connection.writer.write_logit", streams);
        cast("attention_connection.writer.discount.retention_logit", streams);
        if (b.mixer == SublayerKind::Gdp) {
            const GdpConfig& g = c.gdp;
            proj("attention.wq.weight", g.q_rows(), c.dim, false);
            proj("attention.wk.weight", g.k_rows(), c.dim, false);
            proj("attention.wv.weight", g.v_rows(), c.dim, false);
            proj("attention.wo_gate.weight", g.o_rows(), c.dim, false);
            proj("attention.wo.weight", c.dim, g.o_rows(), false);
            exact("attention.w_decay.weight", g.n_qk_heads, c.dim);
            exact("attention.w_beta.weight", g.beta_rows(), c.dim);
            exact("attention.q_conv1d.weight", g.q_rows(), g.conv_kernel);
            exact("attention.k_conv1d.weight", g.k_rows(), g.conv_kernel);
            exact("attention.v_conv1d.weight", g.v_rows(), g.conv_kernel);
            exact("attention.o_norm.weight", g.o_rows());
            cast("attention.decay.A_log", g.n_qk_heads);
            cast("attention.decay.dt_bias", g.n_qk_heads);
        } else {
            add_dsa(c.dsa.indexer_heads, c.dsa.indexer_dim);
        }
        if (b.ffn == FfnKind::None) continue;
        prefix = "layers." + std::to_string(b.ffn_checkpoint_index) + ".";
        exact("ffn_norm.weight", c.dim);
        cast("ffn_connection.reader.read_logit", streams);
        cast("ffn_connection.writer.write_logit", streams);
        cast("ffn_connection.writer.discount.retention_logit", streams);
        if (b.ffn == FfnKind::Dense) {
            proj("ffn.ffn.w1.weight", c.hidden_dim, c.dim, true);
            proj("ffn.ffn.w2.weight", c.dim, c.hidden_dim, true);
        } else {
            add_moe();
            exact("shortcut_moe_pre_norm.weight", c.dim);
            cast("shortcut_moe_reader.read_logit", streams);
        }
    }

    mtp = true;
    for (uint32_t i = 0; i < c.mtp.n_layers; ++i) {
        prefix = "mtp_layers." + std::to_string(i) + ".";
        exact("attention_norm.weight", c.dim);
        exact("ffn_norm.weight", c.dim);
        add_dsa(c.mtp.indexer_heads, c.mtp.indexer_dim);
        add_moe();
        if (c.mtp.shortcut_moe) exact("shortcut_moe_pre_norm.weight", c.dim);
    }
    if (c.mtp.n_layers > 0) {
        prefix.clear();
        proj("mtp_linear.weight", c.dim, 2 * c.dim, true);
        exact("mtp_norm.weight", c.dim);
        exact("mtp_norm_e.weight", c.dim);
        exact("mtp_norm_h.weight", c.dim);
    }
    return out;
}

const char* dense_quant_mode_name(DenseQuantMode mode) {
    switch (mode) {
        case DenseQuantMode::CheckpointNative: return "checkpoint-native";
        case DenseQuantMode::AllMxFp8: return "all-mxfp8";
        case DenseQuantMode::HybridQ6MxFp8: return "hybrid-q6-mxfp8";
        case DenseQuantMode::SelectiveS2: return "selective-s2";
        case DenseQuantMode::SelectiveS3: return "selective-s3";
    }
    return "unknown";
}

uint32_t parse_dense_s3_mask(std::string_view spec) {
    auto trim = [](std::string_view s) {
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
            s.remove_prefix(1);
        }
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
            s.remove_suffix(1);
        }
        return s;
    };
    auto lower_ascii = [](std::string_view s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
        }
        return out;
    };

    spec = trim(spec);
    if (spec.empty()) return 0u;
    const std::string whole = lower_ascii(spec);
    if (whole == "0" || whole == "off" || whole == "false" || whole == "none") return 0u;
    if (whole == "1" || whole == "on" || whole == "true" || whole == "all" || whole == "default") {
        return static_cast<uint32_t>(DenseS3Mask::DefaultS3);
    }

    uint32_t mask = 0u;
    size_t pos = 0u;
    while (pos < whole.size()) {
        const size_t comma = whole.find(',', pos);
        const size_t end = (comma == std::string::npos) ? whole.size() : comma;
        const std::string_view tok = trim(std::string_view(whole).substr(pos, end - pos));
        if (tok == "shared_w2" || tok == "shared.w2" || tok == "shared_down" || tok == "shared") {
            mask |= static_cast<uint32_t>(DenseS3Mask::SharedDown);
        } else if (tok == "dense_w2" || tok == "dense.w2" || tok == "dense_down" || tok == "dense") {
            mask |= static_cast<uint32_t>(DenseS3Mask::DenseDown);
        } else if (tok == "gdp_wo" || tok == "gdp.wo") {
            mask |= static_cast<uint32_t>(DenseS3Mask::GdpWo);
        } else if (tok == "down_proj" || tok == "moe.down_proj" || tok == "moe_down") {
            mask |= static_cast<uint32_t>(DenseS3Mask::MoeDownProj);
        } else if (tok == "default" || tok == "all") {
            mask |= static_cast<uint32_t>(DenseS3Mask::DefaultS3);
        }
        if (comma == std::string::npos) break;
        pos = comma + 1u;
    }
    return mask;
}

uint32_t m5_dense_s3_mask() {
    const char* env = std::getenv("EXTENSA_M5_DENSE_S3");
    if (env == nullptr || env[0] == '\0') return 0u;
    return parse_dense_s3_mask(env);
}

bool m5_dense_s3_enabled() {
    return m5_dense_s3_mask() != 0u;
}

DenseQuantMode default_s2_dense_mode() {
    return m5_dense_s3_enabled() ? DenseQuantMode::SelectiveS3 : DenseQuantMode::SelectiveS2;
}

DenseQuantMode default_auto_dense_mode(uint64_t total_vram_bytes) {
    if (m5_dense_s3_enabled()) return DenseQuantMode::SelectiveS3;
    if (total_vram_bytes >= kAutoHybridMinVramBytes) return DenseQuantMode::HybridQ6MxFp8;
    return DenseQuantMode::SelectiveS2;
}

namespace {

DenseFormat select_q6_compact_or_mxfp8(uint32_t cols) {
    if (cols % 1024u == 0u) return DenseFormat::Q6Block1024;
    if (cols % 256u == 0u) return DenseFormat::Q6Block256;
    return DenseFormat::MxFp8;
}

bool is_s2_rht128_projection(std::string_view name) {
    return name.ends_with("attention.wq.weight") ||
           name.ends_with("attention.wk.weight") ||
           name.ends_with("attention.wv.weight") ||
           name.ends_with("attention.wo_gate.weight") ||
           name.ends_with("shared_experts.w1.weight") ||
           name.ends_with("ffn.ffn.w1.weight");
}

uint32_t default_hot_kv_pages_for_vram(uint64_t total_vram_bytes) {
    if (total_vram_bytes <= (10ull << 30)) return 8u;
    if (total_vram_bytes <= (14ull << 30)) return 16u;
    if (total_vram_bytes <= (20ull << 30)) return 32u;
    return 64u;
}

}  // namespace

DenseFormat select_dense_format(DenseQuantMode mode, DenseRole role, uint32_t cols, bool has_qscale) {
    if (role == DenseRole::CastF32) return DenseFormat::F32;
    if (role == DenseRole::ExactBf16 || role == DenseRole::HostEmbedding) return DenseFormat::Bf16;
    if (role == DenseRole::RouterGate && mode != DenseQuantMode::AllMxFp8) return DenseFormat::Bf16;
    if (cols == 0 || cols % 32 != 0) return DenseFormat::Bf16;
    switch (mode) {
        case DenseQuantMode::CheckpointNative: return has_qscale ? DenseFormat::MxFp8 : DenseFormat::Bf16;
        case DenseQuantMode::AllMxFp8: return DenseFormat::MxFp8;
        case DenseQuantMode::HybridQ6MxFp8: return cols % 1024 == 0 ? DenseFormat::Q6Block1024 : DenseFormat::MxFp8;
        case DenseQuantMode::SelectiveS2:
        case DenseQuantMode::SelectiveS3: return select_q6_compact_or_mxfp8(cols);
    }
    return DenseFormat::Bf16;
}

DenseFormat select_dense_format(DenseQuantMode mode,
                                std::string_view tensor_name,
                                DenseRole role,
                                uint32_t cols,
                                bool has_qscale,
                                uint32_t s3_mask) {
    if (mode != DenseQuantMode::SelectiveS2 && mode != DenseQuantMode::SelectiveS3) {
        return select_dense_format(mode, role, cols, has_qscale);
    }
    if (role == DenseRole::CastF32) return DenseFormat::F32;
    if (role == DenseRole::ExactBf16 || role == DenseRole::HostEmbedding || role == DenseRole::RouterGate) {
        return DenseFormat::Bf16;
    }
    if (cols == 0u || cols % 32u != 0u) return DenseFormat::Bf16;

    // S2 baseline: RHT-128 NVFP4 on input-side projections fed by RMSNorm (zero extra launch via fused RHT-128).
    // Protects moe.down_proj, dsa.wo, shared.w2, dense.w2, indexer, lm_head in Q6Block1024, and gdp.wo/moe.up_proj in Q6Block256.
    if (is_s2_rht128_projection(tensor_name) && (cols % 128u == 0u)) {
        return DenseFormat::Rht128Nvfp4;
    }

    // S3 opt-in (EXTENSA_M5_DENSE_S3=1|<tokens>): unrotated NVFP4-4/6 on {shared.w2, dense.w2, gdp.wo}
    // (preserving ReLU^2 sparsity and avoiding an extra RHT-128 launch on gdp.wo).
    // moe.down_proj stays protected in Q6_32 by default unless explicitly opted in via "down_proj".
    // DSA wo (cols % 1024 == 0), moe.up_proj, indexer, lm_head, and router gate always stay protected.
    if (mode == DenseQuantMode::SelectiveS3) {
        const uint32_t eff_mask = (s3_mask != 0u) ? s3_mask : static_cast<uint32_t>(DenseS3Mask::DefaultS3);
        if ((eff_mask & static_cast<uint32_t>(DenseS3Mask::SharedDown)) != 0u &&
            tensor_name.ends_with("shared_experts.w2.weight") && (cols % 16u == 0u)) {
            return DenseFormat::Nvfp4;
        }
        if ((eff_mask & static_cast<uint32_t>(DenseS3Mask::DenseDown)) != 0u &&
            tensor_name.ends_with("ffn.ffn.w2.weight") && (cols % 16u == 0u)) {
            return DenseFormat::Nvfp4;
        }
        if ((eff_mask & static_cast<uint32_t>(DenseS3Mask::GdpWo)) != 0u &&
            tensor_name.ends_with("attention.wo.weight") && (cols % 1024u != 0u) && (cols % 16u == 0u)) {
            return DenseFormat::Nvfp4;
        }
        if ((eff_mask & static_cast<uint32_t>(DenseS3Mask::MoeDownProj)) != 0u &&
            tensor_name.ends_with("routed_expert_down_proj.weight") && (cols % 128u == 0u)) {
            return DenseFormat::Rht128Nvfp4;
        }
    }
    return select_q6_compact_or_mxfp8(cols);
}

DenseFormat select_dense_format(DenseQuantMode mode,
                                std::string_view tensor_name,
                                DenseRole role,
                                uint32_t cols,
                                bool has_qscale) {
    const uint32_t env_mask = (mode == DenseQuantMode::SelectiveS3) ? m5_dense_s3_mask() : 0u;
    return select_dense_format(mode, tensor_name, role, cols, has_qscale, env_mask);
}

uint64_t dense_format_bytes(DenseFormat format, uint64_t rows, uint32_t cols) {
    const uint64_t c = cols == 0 ? 1u : cols;
    switch (format) {
        case DenseFormat::Bf16: return rows * c * 2;
        case DenseFormat::F32: return rows * c * 4;
        case DenseFormat::MxFp8: return rows * (c + c / 32);
        case DenseFormat::Q6Block1024: return rows * (c / 1024 * 800 + sizeof(float));
        case DenseFormat::Q6Block256: return rows * (c / 256 * 200 + sizeof(float));
        case DenseFormat::Nvfp4:
        case DenseFormat::Rht128Nvfp4: return rows * (c / 2 + c / 16 + sizeof(float));
    }
    return 0;
}

uint64_t dense_vram_bytes(const Mistral5Config& cfg, DenseQuantMode mode, bool mtp) {
    uint64_t total = 0;
    for (const auto& t : dense_tensor_specs(cfg)) {
        if (t.mtp != mtp || t.role == DenseRole::HostEmbedding) continue;
        total += align_up(
            dense_format_bytes(select_dense_format(mode, t.name, t.role, t.cols, t.has_qscale), t.rows, t.cols), 256);
    }
    return total;
}

// ---------------------------------------------------------------------------------------------------------------

Mistral5MemoryPlan compute_memory_plan(const Mistral5Config& cfg, const DeviceInfo& dev, const MemoryPlanOptions& opts) {
    EXTENSA_ASSERT_MSG(!cfg.blocks.empty(), "compute_memory_plan needs a parsed config");
    const bool small_gpu = dev.vram_total_bytes <= kSmallVramBytes;
    Mistral5MemoryPlan p;
    p.dense_mode = opts.dense_mode.value_or(
        opts.elastic_kv ? default_auto_dense_mode(dev.vram_total_bytes) : DenseQuantMode::HybridQ6MxFp8);
    p.gdp_state_fp16 = opts.gdp_state_fp16.value_or(opts.elastic_kv ? false : small_gpu);
    p.mtp_enabled = opts.enable_mtp && cfg.mtp.n_layers > 0;
    p.ctx_tokens = std::min(opts.ctx_tokens, cfg.max_position_embeddings);

    // Free VRAM measured after context creation already excludes the driver's share. Without it, estimate:
    // 768 MiB on a 32 GiB card, 384 MiB on an 8 GiB card.
    const uint64_t available = dev.vram_free_bytes > 0 ? dev.vram_free_bytes : dev.vram_total_bytes;
    p.context_vram_bytes = dev.vram_free_bytes > 0 ? 0 : (256ull << 20) + dev.vram_total_bytes / 64;
    p.headroom_vram_bytes = opts.vram_headroom_bytes;
    p.workspace_vram_bytes = small_gpu ? (192ull << 20) : (384ull << 20);

    p.dense_vram_bytes = dense_vram_bytes(cfg, p.dense_mode, /*mtp=*/false);
    if (p.mtp_enabled) p.mtp_dense_vram_bytes = dense_vram_bytes(cfg, p.dense_mode, /*mtp=*/true);
    p.gdp_state_vram_bytes = cfg.gdp_state_bytes(p.gdp_state_fp16);

    const uint64_t main_kv = cfg.dsa.fp8_kv_cache ? cfg.dsa_fp8_kv_bytes_per_tok() : cfg.dsa_bf16_kv_bytes_per_tok();
    uint64_t kv_data_per_tok = cfg.num_dsa_layers * main_kv;
    uint64_t idx_per_tok = cfg.num_dsa_layers * cfg.dsa_idx_k_bytes_per_tok();
    if (p.mtp_enabled) {
        const uint64_t mtp_kv = cfg.mtp.fp8_kv_cache ? cfg.dsa_fp8_kv_bytes_per_tok() : cfg.mtp_bf16_kv_bytes_per_tok();
        kv_data_per_tok += cfg.mtp.n_layers * mtp_kv;
        idx_per_tok += cfg.mtp.n_layers * (cfg.mtp.indexer_dim + sizeof(float));
    }
    const uint64_t kv_data_page_bytes = kv_data_per_tok * kKvPageTokens;
    const uint64_t idx_page_bytes = idx_per_tok * kKvPageTokens;
    p.kv_page_bytes = kv_data_page_bytes + idx_page_bytes;
    p.kv_pages = static_cast<uint32_t>((static_cast<uint64_t>(p.ctx_tokens) + kKvPageTokens - 1) / kKvPageTokens);
    p.kv_indexer_vram_bytes = idx_page_bytes * p.kv_pages;

    if (opts.elastic_kv) {
        const uint32_t cap = opts.hot_kv_pages > 0u ? opts.hot_kv_pages : default_hot_kv_pages_for_vram(dev.vram_total_bytes);
        p.hot_kv_pages = std::min(cap, p.kv_pages);
        p.kv_vram_bytes = kv_data_page_bytes * p.hot_kv_pages + p.kv_indexer_vram_bytes;
        const uint32_t overflow_pages = p.kv_pages - p.hot_kv_pages;
        p.host_kv_bytes = opts.host_mapped_kv ? (kv_data_page_bytes * overflow_pages) : 0ull;
    } else {
        p.hot_kv_pages = p.kv_pages;
        p.kv_vram_bytes = p.kv_page_bytes * p.kv_pages;
        p.host_kv_bytes = 0ull;
    }

    p.expert_slot_bytes = cfg.expert_slot_bytes();
    p.total_expert_slots = cfg.total_routed_slots(p.mtp_enabled);
    const uint64_t fixed = p.fixed_vram_bytes();
    if (available > fixed) {
        const uint64_t slots = (available - fixed) / p.expert_slot_bytes;
        p.expert_cache_slots = static_cast<uint32_t>(std::min<uint64_t>(slots, p.total_expert_slots));
        p.expert_cache_vram_bytes = p.expert_cache_slots * p.expert_slot_bytes;
    }
    p.fits = p.expert_cache_slots >= cfg.moe.top_k;

    p.host_experts_bytes = p.total_expert_slots * p.expert_slot_bytes;
    p.host_embed_bytes = static_cast<uint64_t>(cfg.vocab_size) * cfg.dim * 2;
    const uint64_t host_need = p.host_experts_bytes + p.host_embed_bytes + p.host_kv_bytes + opts.host_headroom_bytes;
    p.host_tier = opts.host_ram_bytes >= host_need ? HostExpertTier::TwoTierRamPinned : HostExpertTier::ThreeTierMmapNvme;
    return p;
}

void print_memory_plan(const Mistral5MemoryPlan& p, const DeviceInfo& dev) {
    const auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::printf("Mistral 5 memory plan (%s, %.2f GiB VRAM, %u ctx tokens)%s\n", dev.name.c_str(),
                gib(dev.vram_total_bytes), p.ctx_tokens, p.fits ? "" : " DOES NOT FIT");
    std::printf("  dense weights    %9.1f MiB (%s)\n", mib(p.dense_vram_bytes), dense_quant_mode_name(p.dense_mode));
    if (p.mtp_enabled) std::printf("  MTP dense        %9.1f MiB\n", mib(p.mtp_dense_vram_bytes));
    std::printf("  GDP state        %9.1f MiB (%s)\n", mib(p.gdp_state_vram_bytes), p.gdp_state_fp16 ? "FP16" : "FP32");
    std::printf("  KV + indexer     %9.1f MiB (%u pages)\n", mib(p.kv_vram_bytes), p.kv_pages);
    std::printf("  workspace        %9.1f MiB\n", mib(p.workspace_vram_bytes));
    std::printf("  reserve          %9.1f MiB\n", mib(p.context_vram_bytes + p.headroom_vram_bytes));
    std::printf("  expert cache     %9.1f MiB (%u / %u slots)\n", mib(p.expert_cache_vram_bytes), p.expert_cache_slots,
                p.total_expert_slots);
    std::printf("  host experts     %9.2f GiB (%s) + %.2f GiB embeddings\n", gib(p.host_experts_bytes),
                p.host_tier == HostExpertTier::TwoTierRamPinned ? "2-tier, pinned RAM" : "3-tier, mmap + NVMe",
                gib(p.host_embed_bytes));
}

}  // namespace extensa::models::mistral5
