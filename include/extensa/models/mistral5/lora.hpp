#pragma once

#include "extensa/kit/lora_merger.hpp"
#include "extensa/models/mistral5/config.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::models::mistral5 {

using Mistral5LoraConfig = ::extensa::kit::LoraConfig;
using Mistral5LoraPair = ::extensa::kit::LoraPair;
using Mistral5MxFp8Matrix = ::extensa::kit::MergedMxFp8Matrix;

// Converts PEFT, Hugging Face, Megatron, NeMo and Surogate module paths to the checkpoint
// tensor name. A fused GDP input projection is returned as "...attention.in_proj.weight".
std::string map_mistral5_lora_target(std::string_view module_name);

inline bool pack_merged_mxfp8(std::span<const float> merged,
                              uint32_t rows,
                              uint32_t cols,
                              Mistral5MxFp8Matrix& out,
                              std::string& err) {
    return ::extensa::kit::pack_merged_mxfp8_host(merged, rows, cols, out, err);
}

inline bool pack_merged_q6(std::span<const float> merged,
                           uint32_t rows,
                           uint32_t cols,
                           std::vector<uint8_t>& blocks,
                           std::vector<float>& scales,
                           std::string& err) {
    return ::extensa::kit::pack_merged_q6_host(merged, rows, cols, blocks, scales, err);
}

struct Mistral5LoraPolicy {
    const Mistral5Config* model_config{nullptr};

    std::string map_target(std::string_view raw_module) const;

    bool is_routed_expert(std::string_view name) const {
        return name.find(".experts.") != std::string_view::npos ||
               name.find(".mlp.experts") != std::string_view::npos || name.ends_with(".experts");
    }

    bool strict_reject_routed_experts() const { return true; }

    bool expand_fused(std::string_view module,
                      uint32_t b_rows,
                      std::vector<::extensa::kit::LoraSlice>& out,
                      std::string& err) const;
};

class Mistral5LoraAdapter {
public:
    Mistral5LoraAdapter() = default;
    ~Mistral5LoraAdapter() { close(); }

    Mistral5LoraAdapter(const Mistral5LoraAdapter&) = delete;
    Mistral5LoraAdapter& operator=(const Mistral5LoraAdapter&) = delete;

    bool load(const std::string& lora_dir,
              float lora_scale,
              std::string& err,
              bool allow_partial = false,
              const Mistral5Config* model_config = nullptr) {
        merger_.policy().model_config = model_config;
        return merger_.load(lora_dir, lora_scale, err, allow_partial);
    }

    void close() { merger_.close(); }

    bool is_loaded() const noexcept { return merger_.is_loaded(); }
    const std::string& dir() const noexcept { return merger_.dir(); }
    const Mistral5LoraConfig& config() const noexcept { return merger_.config(); }
    size_t pair_count() const noexcept { return merger_.pair_count(); }
    size_t applied_count() const noexcept { return merger_.applied_count(); }
    size_t skipped_tensor_count() const noexcept { return merger_.skipped_expert_tensors(); }
    double merge_sec() const noexcept { return merger_.merge_sec(); }

    const Mistral5LoraPair* find(std::string_view target_weight_name) const {
        return merger_.find(map_mistral5_lora_target(target_weight_name));
    }

    bool verify_all_applied(std::string& err) const { return merger_.verify_all_applied(err); }

    bool was_merged(std::string_view target_weight_name) const {
        return merger_.was_applied(map_mistral5_lora_target(target_weight_name));
    }

    // The base remains BF16; the returned merged values stay FP32 all the way to quantization.
    // Untargeted tensors are copied to FP32 and do not acquire a merged marker.
    bool merge_to_fp32(std::string_view target_weight_name,
                       std::span<const uint16_t> base_bf16,
                       uint32_t rows,
                       uint32_t cols,
                       std::vector<float>& merged,
                       std::string& err) {
        return merger_.merge_to_fp32_host(map_mistral5_lora_target(target_weight_name),
                                          base_bf16, rows, cols, merged, err);
    }

    // Uses newly calculated UE8M0 block-32 scales; checkpoint qscale_weight is not accepted.
    bool quantize_merged_mxfp8(std::string_view target_weight_name,
                               std::span<const uint16_t> base_bf16,
                               uint32_t rows,
                               uint32_t cols,
                               Mistral5MxFp8Matrix& out,
                               std::string& err) {
        return merger_.quantize_merged_mxfp8_host(map_mistral5_lora_target(target_weight_name),
                                                   base_bf16, rows, cols, out, err);
    }

private:
    ::extensa::kit::LoraMerger<Mistral5LoraPolicy> merger_;
};

}  // namespace extensa::models::mistral5
