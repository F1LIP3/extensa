#include "extensa/models/mistral5/lora.hpp"

#include <utility>

namespace extensa::models::mistral5 {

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
        {"mlp.latent_down_proj", "routed_expert_down_proj"},
        {"mlp.latent_up_proj", "routed_expert_up_proj"},
        {".latent_down_proj", ".routed_expert_down_proj"},
        {".latent_up_proj", ".routed_expert_up_proj"},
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

std::string Mistral5LoraPolicy::map_target(std::string_view raw_module) const {
    std::string mapped = map_mistral5_lora_target(raw_module);
    constexpr std::string_view weight_suffix = ".weight";
    if (mapped.ends_with(weight_suffix)) {
        mapped.resize(mapped.size() - weight_suffix.size());
    }
    return mapped;
}

bool Mistral5LoraPolicy::expand_fused(std::string_view module,
                                      uint32_t b_rows,
                                      std::vector<::extensa::kit::LoraSlice>& out,
                                      std::string& err) const {
    const bool fused = module.ends_with(".attention.in_proj") || module.ends_with(".attention.wqkv");
    if (!fused) {
        out.push_back({std::string(module), 0, b_rows});
        return true;
    }

    if (!model_config) {
        err = "fused GDP in_proj/wqkv LoRA requires Mistral5Config to determine B row slices";
        return false;
    }
    const GdpConfig& g = model_config->gdp;
    const uint32_t sizes[] = {g.q_rows(), g.k_rows(), g.v_rows(), g.o_rows(),
                              g.n_qk_heads, g.beta_rows()};
    const uint64_t first_three = static_cast<uint64_t>(sizes[0]) + sizes[1] + sizes[2];
    const uint64_t first_four = first_three + sizes[3];
    const uint64_t all_six = first_four + sizes[4] + sizes[5];
    uint32_t sections = 0;
    if (b_rows == all_six) sections = 6;
    else if (b_rows == first_four) sections = 4;
    else if (b_rows == first_three) sections = 3;
    else {
        err = "fused GDP LoRA B has " + std::to_string(b_rows) +
              " rows; expected " + std::to_string(first_three) + ", " +
              std::to_string(first_four) + " or " + std::to_string(all_six);
        return false;
    }
    const char* projections[] = {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"};
    const size_t dot = module.rfind('.');
    const std::string prefix(module.substr(0, dot + 1));
    uint64_t offset = 0;
    for (uint32_t section = 0; section < sections; ++section) {
        out.push_back({prefix + projections[section], offset, sizes[section]});
        offset += sizes[section];
    }
    return true;
}

}  // namespace extensa::models::mistral5
