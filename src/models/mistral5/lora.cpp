#include "extensa/models/mistral5/lora.hpp"

#include "extensa/core/json.hpp"
#include "extensa/models/mistral5/weights.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace extensa::models::mistral5 {
namespace {

constexpr std::string_view kSuffixA = ".lora_A.weight";
constexpr std::string_view kSuffixB = ".lora_B.weight";

struct RawPair {
    const TensorInfo* a{nullptr};
    const TensorInfo* b{nullptr};
};

bool supported_dtype(DType dtype) {
    return dtype == DType::F32 || dtype == DType::BF16 || dtype == DType::F16;
}

bool expert_target(std::string_view name) {
    return name.find(".experts.") != std::string_view::npos ||
           name.find(".mlp.experts") != std::string_view::npos || name.ends_with(".experts");
}

bool parse_rank(const json::Value& value, uint32_t& rank) {
    if (!value.is_number()) return false;
    const double number = value.as_f64();
    if (!std::isfinite(number) || number < 1.0 || number > 65536.0 || std::floor(number) != number) return false;
    rank = static_cast<uint32_t>(number);
    return true;
}

bool parse_config(const json::Value& root, Mistral5LoraConfig& out, std::string& err) {
    if (!root.is_object()) {
        err = "adapter_config.json root must be a JSON object";
        return false;
    }
    const json::Value* peft_type = root.get("peft_type");
    if (!peft_type || !peft_type->is_string() || peft_type->as_string() != "LORA") {
        err = "adapter_config.json requires peft_type=\"LORA\"";
        return false;
    }
    const json::Value* r = root.get("r");
    const json::Value* alpha = root.get("lora_alpha");
    if (!r || !parse_rank(*r, out.r) || !alpha || !alpha->is_number() || !std::isfinite(alpha->as_f64())) {
        err = "adapter_config.json requires a positive integer 'r' and finite numeric 'lora_alpha'";
        return false;
    }
    out.lora_alpha = static_cast<float>(alpha->as_f64());
    if (!std::isfinite(out.lora_alpha)) {
        err = "adapter_config.json 'lora_alpha' is outside the supported float range";
        return false;
    }
    if (const auto* rs = root.get("use_rslora"); rs && !rs->is_null()) {
        if (!rs->is_bool()) {
            err = "adapter_config.json 'use_rslora' must be a boolean";
            return false;
        }
        out.use_rslora = rs->as_bool();
    }
    if (const auto* targets = root.get("target_modules"); targets && !targets->is_null()) {
        if (targets->is_string()) {
            out.target_modules.push_back(targets->as_string());
        } else if (targets->is_array()) {
            for (const auto& target : targets->as_array()) {
                if (!target.is_string() || target.as_string().empty()) {
                    err = "adapter_config.json 'target_modules' entries must be non-empty strings";
                    return false;
                }
                out.target_modules.push_back(target.as_string());
            }
        } else {
            err = "adapter_config.json 'target_modules' must be a string or array of strings";
            return false;
        }
    }
    if (const auto* pattern = root.get("rank_pattern"); pattern && !pattern->is_null()) {
        if (!pattern->is_object()) {
            err = "adapter_config.json 'rank_pattern' must be an object";
            return false;
        }
        for (const auto& [key, value] : pattern->as_object()) {
            uint32_t rank = 0;
            if (key.empty() || !parse_rank(value, rank)) {
                err = "adapter_config.json rank_pattern entries must have non-empty keys and positive integer values";
                return false;
            }
            out.rank_pattern.emplace(key, rank);
        }
    }
    if (const auto* pattern = root.get("alpha_pattern"); pattern && !pattern->is_null()) {
        if (!pattern->is_object()) {
            err = "adapter_config.json 'alpha_pattern' must be an object";
            return false;
        }
        for (const auto& [key, value] : pattern->as_object()) {
            if (key.empty() || !value.is_number() || !std::isfinite(value.as_f64()) ||
                !std::isfinite(static_cast<float>(value.as_f64()))) {
                err = "adapter_config.json alpha_pattern entries must have non-empty keys and finite values";
                return false;
            }
            out.alpha_pattern.emplace(key, static_cast<float>(value.as_f64()));
        }
    }
    return true;
}

template <typename T>
T resolve_pattern(const std::map<std::string, T, std::less<>>& patterns,
                  std::string_view target,
                  T default_value) {
    size_t best = 0;
    const T* resolved = nullptr;
    for (const auto& [key, value] : patterns) {
        if (target == key) return value;
        if (target.size() > key.size() && target[target.size() - key.size() - 1] == '.' &&
            target.ends_with(key) && key.size() > best) {
            best = key.size();
            resolved = &value;
        }
    }
    return resolved ? *resolved : default_value;
}

uint32_t expected_rank(const Mistral5LoraConfig& config, std::string_view target) {
    return resolve_pattern(config.rank_pattern, target, config.r);
}

float expected_alpha(const Mistral5LoraConfig& config, std::string_view target) {
    return resolve_pattern(config.alpha_pattern, target, config.lora_alpha);
}

float f16_to_f32(uint16_t bits) {
    const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
    const uint32_t exp = (bits >> 10) & 0x1fu;
    const uint32_t mant = bits & 0x03ffu;
    uint32_t result = 0;
    if (exp == 0) {
        if (mant == 0) {
            result = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            result = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        result = sign | 0x7f800000u | (mant << 13);
    } else {
        result = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(result);
}

float tensor_value(const uint8_t* data, size_t index, DType dtype) {
    if (dtype == DType::F32) {
        float value = 0.0f;
        std::memcpy(&value, data + index * sizeof(float), sizeof(value));
        return value;
    }
    uint16_t bits = 0;
    std::memcpy(&bits, data + index * sizeof(uint16_t), sizeof(bits));
    return dtype == DType::BF16 ? bf16_to_f32(bits) : f16_to_f32(bits);
}

bool valid_lora_tensor(const TensorInfo& tensor, std::string& err) {
    if (!supported_dtype(tensor.dtype)) {
        err = "unsupported dtype " + std::string(dtype_name(tensor.dtype)) + " for LoRA tensor '" +
              tensor.name + "' (supported: F32, BF16, F16)";
        return false;
    }
    if (tensor.shape.size() != 2 || tensor.shape[0] <= 0 || tensor.shape[1] <= 0 ||
        static_cast<uint64_t>(tensor.shape[0]) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(tensor.shape[1]) > std::numeric_limits<uint32_t>::max()) {
        err = "LoRA tensor '" + tensor.name + "' must be a non-empty 2D matrix";
        return false;
    }
    const uint64_t elements = static_cast<uint64_t>(tensor.shape[0]) * static_cast<uint64_t>(tensor.shape[1]);
    if (elements > std::numeric_limits<uint64_t>::max() / dtype_bytes(tensor.dtype) ||
        tensor.nbytes != elements * dtype_bytes(tensor.dtype)) {
        err = "byte size mismatch for LoRA tensor '" + tensor.name + "'";
        return false;
    }
    return true;
}

float fresh_ue8m0_scale(float amax) {
    if (!(amax > 0.0f)) return 1.0f;
    const float ratio = std::max(amax * (1.0f / 448.0f), 1e-30f);
    const uint32_t bits = std::bit_cast<uint32_t>(ratio);
    const uint32_t exponent = std::clamp((bits + 0x007fffffu) >> 23, 1u, 253u);
    return std::bit_cast<float>(exponent << 23);
}

std::string without_weight_suffix(std::string value) {
    constexpr std::string_view suffix = ".weight";
    if (value.ends_with(suffix)) value.resize(value.size() - suffix.size());
    return value;
}

}  // namespace

std::string map_mistral5_lora_target(std::string_view source) {
    std::string name(source);
    constexpr std::string_view weight_suffix = ".weight";
    if (name.ends_with(weight_suffix)) name.resize(name.size() - weight_suffix.size());
    for (std::string_view prefix : {"base_model.model.", "base_model.", "module.", "model."}) {
        while (name.starts_with(prefix)) name.erase(0, prefix.size());
    }
    if (name.starts_with("language_model.")) name.erase(0, std::string_view("language_model.").size());
    if (name.starts_with("decoder.")) name.erase(0, std::string_view("decoder.").size());

    auto replace_suffix = [&](std::string_view suffix, std::string_view replacement) {
        if (name.ends_with(suffix)) {
            name.replace(name.size() - suffix.size(), suffix.size(), replacement);
            return true;
        }
        return false;
    };

    for (std::string_view pair : {"self_attn.", "self_attention."}) {
        const size_t at = name.find(pair);
        if (at != std::string::npos) name.replace(at, pair.size(), "attention.");
    }
    const std::pair<std::string_view, std::string_view> attention_aliases[] = {
        {"attention.q_proj", "attention.wq"}, {"attention.k_proj", "attention.wk"},
        {"attention.v_proj", "attention.wv"}, {"attention.o_proj", "attention.wo"},
        {"attention.linear_proj", "attention.wo"}, {"attention.dense", "attention.wo"},
        {"attention.linear_qkv", "attention.in_proj"}, {"attention.qkv_proj", "attention.in_proj"},
        {"attention.wqkv_proj", "attention.wqkv"},
    };
    for (const auto& [from, to] : attention_aliases) {
        if (replace_suffix(from, to)) break;
    }

    const std::pair<std::string_view, std::string_view> mlp_aliases[] = {
        {"mlp.shared_expert.up_proj", "shared_experts.w1"},
        {"mlp.shared_expert.linear_fc1", "shared_experts.w1"},
        {"mlp.shared_experts.up_proj", "shared_experts.w1"},
        {"mlp.shared_experts.linear_fc1", "shared_experts.w1"},
        {"mlp.shared_experts.w1", "shared_experts.w1"},
        {"mlp.shared_expert.down_proj", "shared_experts.w2"},
        {"mlp.shared_expert.linear_fc2", "shared_experts.w2"},
        {"mlp.shared_experts.down_proj", "shared_experts.w2"},
        {"mlp.shared_experts.linear_fc2", "shared_experts.w2"},
        {"mlp.shared_experts.w2", "shared_experts.w2"},
        {"mlp.linear_fc1", "ffn.ffn.w1"}, {"mlp.up_proj", "ffn.ffn.w1"},
        {"mlp.linear_fc2", "ffn.ffn.w2"}, {"mlp.down_proj", "ffn.ffn.w2"},
        {"mlp.ffn.ffn.w1", "ffn.ffn.w1"}, {"mlp.ffn.ffn.w2", "ffn.ffn.w2"},
        {"mlp.routed_expert_down_proj", "routed_expert_down_proj"},
        {"mlp.routed_expert_up_proj", "routed_expert_up_proj"},
        {"mlp.routed_experts.down_proj", "routed_expert_down_proj"},
        {"mlp.routed_experts.up_proj", "routed_expert_up_proj"},
        {"mlp.routed_expert.down_proj", "routed_expert_down_proj"},
        {"mlp.routed_expert.up_proj", "routed_expert_up_proj"},
    };
    for (const auto& [from, to] : mlp_aliases) {
        if (replace_suffix(from, to)) break;
    }
    if (name.starts_with("mtp_layers.")) {
        const size_t at = name.find(".self_attn.");
        if (at != std::string::npos) name.replace(at, std::string_view(".self_attn.").size(), ".attention.");
    }
    name += ".weight";
    return name;
}

void Mistral5LoraAdapter::close() {
    archive_.close();
    dir_.clear();
    config_ = Mistral5LoraConfig{};
    lora_scale_ = 1.0f;
    pairs_.clear();
    merged_.clear();
    skipped_tensor_count_ = 0;
    loaded_ = false;
}

bool Mistral5LoraAdapter::load(const std::string& lora_dir,
                               float lora_scale,
                               std::string& err,
                               bool allow_partial,
                               const Mistral5Config* model_config) {
    close();
    if (!std::isfinite(lora_scale)) {
        err = "LoRA scale must be finite";
        return false;
    }
    const auto parsed = json::parse_file(lora_dir + "/adapter_config.json");
    if (!parsed.ok) {
        err = "failed to parse " + lora_dir + "/adapter_config.json: " + parsed.error;
        return false;
    }
    if (!parse_config(parsed.value, config_, err)) return false;
    if (!archive_.open(lora_dir, err)) {
        err = "failed to open LoRA safetensors in " + lora_dir + ": " + err;
        close();
        return false;
    }

    std::map<std::string, RawPair, std::less<>> raw_pairs;
    for (const TensorInfo& tensor : archive_.tensors()) {
        std::string_view key = tensor.name;
        bool is_a = false;
        std::string_view source_module;
        if (key.ends_with(kSuffixA)) {
            is_a = true;
            source_module = key.substr(0, key.size() - kSuffixA.size());
        } else if (key.ends_with(kSuffixB)) {
            source_module = key.substr(0, key.size() - kSuffixB.size());
        } else {
            err = "unexpected tensor key in LoRA adapter: '" + tensor.name +
                  "' (expected <target>.lora_{A,B}.weight)";
            close();
            return false;
        }
        if (expert_target(source_module)) {
            if (!allow_partial) {
                err = "routed-expert LoRA is incompatible with zero-overhead merge: '" + tensor.name +
                      "' (pass allow_partial=true to skip it)";
                close();
                return false;
            }
            ++skipped_tensor_count_;
            continue;
        }
        if (source_module.empty() || !valid_lora_tensor(tensor, err)) {
            if (err.empty()) err = "empty target module name for LoRA tensor '" + tensor.name + "'";
            close();
            return false;
        }
        const std::string target_weight = map_mistral5_lora_target(source_module);
        RawPair& pair = raw_pairs[target_weight];
        const TensorInfo*& slot = is_a ? pair.a : pair.b;
        if (slot != nullptr) {
            err = "duplicate LoRA " + std::string(is_a ? "A" : "B") + " tensor for target '" + target_weight + "'";
            close();
            return false;
        }
        slot = &tensor;
    }
    if (skipped_tensor_count_ != 0) {
        std::fprintf(stderr, "[extensa] WARNING: allow_partial skipped %zu routed-expert LoRA tensors in %s\n",
                     skipped_tensor_count_, lora_dir.c_str());
    }
    if (raw_pairs.empty()) {
        err = "LoRA adapter in " + lora_dir + " contains no supported LoRA pairs";
        close();
        return false;
    }

    lora_scale_ = lora_scale;
    for (const auto& [target_weight, raw] : raw_pairs) {
        if (!raw.a || !raw.b) {
            err = "incomplete LoRA pair for target '" + target_weight + "'";
            close();
            return false;
        }
        const uint32_t rank = static_cast<uint32_t>(raw.a->shape[0]);
        const uint32_t rows = static_cast<uint32_t>(raw.b->shape[0]);
        const uint32_t b_rank = static_cast<uint32_t>(raw.b->shape[1]);
        if (rank != b_rank) {
            err = "rank mismatch between LoRA A and B tensors for '" + target_weight + "'";
            close();
            return false;
        }

        const std::string module = without_weight_suffix(target_weight);
        const bool fused = module.ends_with(".attention.in_proj") || module.ends_with(".attention.wqkv");
        if (!fused) {
            if (!add_pair(module, raw.a, raw.b, 0, rows, err)) {
                close();
                return false;
            }
            continue;
        }

        if (!model_config) {
            err = "fused GDP in_proj/wqkv LoRA requires Mistral5Config to determine B row slices";
            close();
            return false;
        }
        const GdpConfig& g = model_config->gdp;
        const uint32_t sizes[] = {g.q_rows(), g.k_rows(), g.v_rows(), g.o_rows(),
                                  g.n_qk_heads, g.beta_rows()};
        const uint64_t first_three = static_cast<uint64_t>(sizes[0]) + sizes[1] + sizes[2];
        const uint64_t first_four = first_three + sizes[3];
        const uint64_t all_six = first_four + sizes[4] + sizes[5];
        uint32_t sections = 0;
        if (rows == all_six) sections = 6;
        else if (rows == first_four) sections = 4;
        else if (rows == first_three) sections = 3;
        else {
            err = "fused GDP LoRA B has " + std::to_string(rows) +
                  " rows; expected " + std::to_string(first_three) + ", " +
                  std::to_string(first_four) + " or " + std::to_string(all_six);
            close();
            return false;
        }
        const char* projections[] = {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"};
        uint64_t offset = 0;
        for (uint32_t section = 0; section < sections; ++section) {
            const std::string target = module.substr(0, module.rfind('.') + 1) + projections[section];
            if (!add_pair(target, raw.a, raw.b, offset, sizes[section], err)) {
                close();
                return false;
            }
            offset += sizes[section];
        }
    }
    dir_ = lora_dir;
    loaded_ = true;
    return true;
}

bool Mistral5LoraAdapter::add_pair(std::string target_module,
                                   const TensorInfo* a,
                                   const TensorInfo* b,
                                   uint64_t b_row_offset,
                                   uint32_t rows,
                                   std::string& err) {
    if (!a || !b || rows == 0) {
        err = "LoRA target has an empty projection shape";
        return false;
    }
    const uint32_t rank = static_cast<uint32_t>(a->shape[0]);
    const uint32_t cols = static_cast<uint32_t>(a->shape[1]);
    const uint32_t b_rows = static_cast<uint32_t>(b->shape[0]);
    const uint32_t b_rank = static_cast<uint32_t>(b->shape[1]);
    if (rank != b_rank || b_row_offset > b_rows || rows > b_rows - b_row_offset) {
        err = "LoRA A/B shape or fused B-slice mismatch for '" + target_module + "'";
        return false;
    }
    const uint32_t expected = expected_rank(config_, target_module);
    if (rank != expected) {
        err = "LoRA rank mismatch for '" + target_module + "': config expects r=" +
              std::to_string(expected) + ", tensor has r=" + std::to_string(rank);
        return false;
    }
    const float alpha = expected_alpha(config_, target_module);
    const double divisor = config_.use_rslora ? std::sqrt(static_cast<double>(rank)) : rank;
    const double scale = (static_cast<double>(alpha) / divisor) * lora_scale_;
    if (!std::isfinite(scale)) {
        err = "LoRA effective scale is not finite for '" + target_module + "'";
        return false;
    }
    Mistral5LoraPair pair;
    pair.target_module_name = std::move(target_module);
    pair.target_weight_name = pair.target_module_name + ".weight";
    pair.a = a;
    pair.b = b;
    pair.rank = rank;
    pair.rows = rows;
    pair.cols = cols;
    pair.b_row_offset = b_row_offset;
    pair.alpha = alpha;
    pair.scale = static_cast<float>(scale);
    if (!pairs_.emplace(pair.target_weight_name, std::move(pair)).second) {
        err = "multiple LoRA tensors map to the same checkpoint weight";
        return false;
    }
    return true;
}

const Mistral5LoraPair* Mistral5LoraAdapter::find(std::string_view target_weight_name) const {
    const std::string canonical = map_mistral5_lora_target(target_weight_name);
    const auto it = pairs_.find(canonical);
    return it == pairs_.end() ? nullptr : &it->second;
}

bool Mistral5LoraAdapter::was_merged(std::string_view target_weight_name) const {
    return merged_.contains(map_mistral5_lora_target(target_weight_name));
}

bool Mistral5LoraAdapter::merge_to_fp32(std::string_view target_weight_name,
                                        std::span<const uint16_t> base_bf16,
                                        uint32_t rows,
                                        uint32_t cols,
                                        std::vector<float>& merged,
                                        std::string& err) {
    if (static_cast<uint64_t>(rows) * cols != base_bf16.size()) {
        err = "base BF16 tensor size does not match the requested LoRA merge shape";
        return false;
    }
    const std::string canonical = map_mistral5_lora_target(target_weight_name);
    const auto it = pairs_.find(canonical);
    merged.resize(base_bf16.size());
    for (size_t i = 0; i < base_bf16.size(); ++i) merged[i] = bf16_to_f32(base_bf16[i]);
    if (it == pairs_.end()) return true;
    if (merged_.contains(canonical)) {
        err = "LoRA target merged more than once: " + canonical;
        return false;
    }
    const Mistral5LoraPair& pair = it->second;
    if (rows != pair.rows || cols != pair.cols) {
        err = "LoRA shape mismatch for '" + canonical + "': base is [" + std::to_string(rows) + ", " +
              std::to_string(cols) + "], adapter expects [" + std::to_string(pair.rows) + ", " +
              std::to_string(pair.cols) + "]";
        return false;
    }
    std::string read_err;
    const uint8_t* a = archive_.tensor_ptr(*pair.a, read_err);
    const uint8_t* b = archive_.tensor_ptr(*pair.b, read_err);
    if (!a || !b) {
        err = "failed to read LoRA tensors for '" + canonical + "': " + read_err;
        return false;
    }
    // Decode A once and accumulate contiguous rows, preserving rank order.
    std::vector<float> a_fp32(size_t(pair.rank) * cols), delta(cols);
    for (size_t i = 0; i < a_fp32.size(); ++i) a_fp32[i] = tensor_value(a, i, pair.a->dtype);
    for (uint32_t row = 0; row < rows; ++row) {
        std::fill(delta.begin(), delta.end(), 0.f);
        for (uint32_t rank = 0; rank < pair.rank; ++rank) {
            const size_t b_index = static_cast<size_t>(pair.b_row_offset + row) * pair.rank + rank;
            const float coefficient = tensor_value(b, b_index, pair.b->dtype);
            const float* a_row = a_fp32.data() + size_t(rank) * cols;
            for (uint32_t col = 0; col < cols; ++col) delta[col] += coefficient * a_row[col];
        }
        for (uint32_t col = 0; col < cols; ++col) {
            const size_t index = static_cast<size_t>(row) * cols + col;
            merged[index] += pair.scale * delta[col];
            if (!std::isfinite(merged[index])) {
                err = "non-finite merged LoRA weight: " + canonical;
                return false;
            }
        }
    }
    merged_.insert(canonical);
    return true;
}

bool Mistral5LoraAdapter::quantize_merged_mxfp8(std::string_view target_weight_name,
                                                std::span<const uint16_t> base_bf16,
                                                uint32_t rows,
                                                uint32_t cols,
                                                Mistral5MxFp8Matrix& out,
                                                std::string& err) {
    const std::string canonical = map_mistral5_lora_target(target_weight_name);
    if (!pairs_.contains(canonical)) {
        err = "fresh MXFP8 quantization requested for an untargeted LoRA weight: " + canonical;
        return false;
    }
    if (cols == 0 || cols % 32 != 0) {
        err = "merged MXFP8 weight columns must be a non-zero multiple of 32";
        return false;
    }
    std::vector<float> merged;
    if (!merge_to_fp32(canonical, base_bf16, rows, cols, merged, err)) return false;
    return pack_merged_mxfp8(merged, rows, cols, out, err);
}

bool Mistral5LoraAdapter::verify_all_applied(std::string& err) const {
    for (const auto& [name, pair] : pairs_) {
        if (!was_merged(name)) {
            err = "unapplied Mistral 5 LoRA target: " + name;
            return false;
        }
    }
    return true;
}

// Same physical layout as fp8_pack.cu, with no intermediate BF16 rounding.
bool pack_merged_q6(std::span<const float> merged, uint32_t rows, uint32_t cols,
                    std::vector<uint8_t>& blocks, std::vector<float>& scales, std::string& err) {
    if (!cols || cols % 1024 || merged.size() != size_t(rows) * cols) {
        err = "invalid merged Q6 dimensions";
        return false;
    }
    blocks.assign(merged.size() / 1024 * 800, 0);
    scales.resize(rows);
    for (size_t r = 0; r < rows; ++r) {
        auto row = merged.subspan(r * cols, cols);
        float peak = 0;
        for (float v : row) {
            if (!std::isfinite(v)) {
                err = "non-finite merged Q6 weight";
                return false;
            }
            peak = std::max(peak, std::abs(v));
        }
        scales[r] = peak ? std::max(peak / (31.f * 256), 1e-30f) : 1.f;
        float inv = 1.f / scales[r];
        for (size_t c = 0; c < cols; c += 32) {
            auto block = blocks.data() + (r * cols + c) / 1024 * 800;
            float amax = 0;
            for (size_t j = 0; j < 32; ++j) amax = std::max(amax, std::abs(row[c+j] * inv));
            auto gs = block[768 + c % 1024 / 32] = f32_to_e4m3(amax / 31.f);
            float scale = e4m3_to_f32(gs);
            for (unsigned j = 0; j < 32; ++j) {
                unsigned u = 32 + (scale ? std::clamp(int(std::nearbyint(row[c+j] * inv / scale)), -31, 31) : 0);
                unsigned chunk = (c % 1024 + j) / 16;
                unsigned pair = (chunk / 8 * 4 + chunk % 4) * 2 + chunk % 8 / 4;
                unsigned lane = j % 8 / 2 + j % 2 * 4;
                block[chunk * 8 + j % 16 / 8 * 4 + lane / 2] |= (u & 15) << (lane % 2 * 4);
                block[512 + pair * 4 + j % 2 * 2 + j % 16 / 8] |= (u >> 4) << (j % 8 / 2 * 2);
            }
        }
    }
    return true;
}

bool pack_merged_mxfp8(std::span<const float> merged, uint32_t rows, uint32_t cols,
                       Mistral5MxFp8Matrix& out, std::string& err) {
    if (!cols || cols % 32 || merged.size() != size_t(rows) * cols) {
        err = "invalid merged MXFP8 dimensions";
        return false;
    }
    Mistral5MxFp8Matrix quantized;
    quantized.rows = rows;
    quantized.cols = cols;
    quantized.e4m3.resize(merged.size());
    quantized.ue8m0.resize(merged.size() / 32);
    for (size_t block = 0; block < quantized.ue8m0.size(); ++block) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; ++i) {
            const float value = merged[block * 32 + i];
            if (!std::isfinite(value)) {
                err = "merged LoRA weight contains a non-finite value";
                return false;
            }
            amax = std::max(amax, std::fabs(value));
        }
        const float scale = fresh_ue8m0_scale(amax);
        quantized.ue8m0[block] = static_cast<uint8_t>((std::bit_cast<uint32_t>(scale) >> 23) & 0xffu);
        for (size_t i = 0; i < 32; ++i) {
            quantized.e4m3[block * 32 + i] = f32_to_e4m3(merged[block * 32 + i] / scale);
        }
    }
    out = std::move(quantized);
    return true;
}

}  // namespace extensa::models::mistral5
