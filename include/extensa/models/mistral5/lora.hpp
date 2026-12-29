#pragma once

#include "extensa/core/safetensors.hpp"
#include "extensa/models/mistral5/config.hpp"

#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace extensa::models::mistral5 {

struct Mistral5LoraConfig {
    uint32_t r{0};
    float lora_alpha{0.0f};
    bool use_rslora{false};
    std::vector<std::string> target_modules;
    std::map<std::string, uint32_t, std::less<>> rank_pattern;
    std::map<std::string, float, std::less<>> alpha_pattern;
};

struct Mistral5LoraPair {
    std::string target_weight_name;
    std::string target_module_name;
    const TensorInfo* a{nullptr};
    const TensorInfo* b{nullptr};
    uint32_t rank{0};
    uint32_t rows{0};
    uint32_t cols{0};
    uint64_t b_row_offset{0};
    float alpha{0.0f};
    float scale{0.0f};
};

// Converts PEFT, Hugging Face, Megatron, NeMo and Surogate module paths to the checkpoint
// tensor name. A fused GDP input projection is returned as "...attention.in_proj.weight".
std::string map_mistral5_lora_target(std::string_view module_name);

struct Mistral5MxFp8Matrix {
    uint32_t rows{0};
    uint32_t cols{0};
    std::vector<uint8_t> e4m3;
    std::vector<uint8_t> ue8m0;  // one fresh scale per contiguous block of 32 weights
};

bool pack_merged_mxfp8(std::span<const float> merged, uint32_t rows, uint32_t cols,
                       Mistral5MxFp8Matrix& out, std::string& err);
bool pack_merged_q6(std::span<const float> merged, uint32_t rows, uint32_t cols,
                    std::vector<uint8_t>& blocks, std::vector<float>& scales, std::string& err);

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
              const Mistral5Config* model_config = nullptr);
    void close();

    bool is_loaded() const { return loaded_; }
    const Mistral5LoraConfig& config() const { return config_; }
    size_t pair_count() const { return pairs_.size(); }
    size_t skipped_tensor_count() const { return skipped_tensor_count_; }
    const Mistral5LoraPair* find(std::string_view target_weight_name) const;
    bool verify_all_applied(std::string& err) const;
    bool was_merged(std::string_view target_weight_name) const;

    // The base remains BF16; the returned merged values stay FP32 all the way to quantization.
    // Untargeted tensors are copied to FP32 and do not acquire a merged marker.
    bool merge_to_fp32(std::string_view target_weight_name,
                       std::span<const uint16_t> base_bf16,
                       uint32_t rows,
                       uint32_t cols,
                       std::vector<float>& merged,
                       std::string& err);

    // Uses newly calculated UE8M0 block-32 scales; checkpoint qscale_weight is not accepted.
    bool quantize_merged_mxfp8(std::string_view target_weight_name,
                               std::span<const uint16_t> base_bf16,
                               uint32_t rows,
                               uint32_t cols,
                               Mistral5MxFp8Matrix& out,
                               std::string& err);

private:
    bool add_pair(std::string target_module,
                  const TensorInfo* a,
                  const TensorInfo* b,
                  uint64_t b_row_offset,
                  uint32_t rows,
                  std::string& err);

    std::string dir_;
    Mistral5LoraConfig config_;
    float lora_scale_{1.0f};
    SafeTensorsArchive archive_;
    std::map<std::string, Mistral5LoraPair, std::less<>> pairs_;
    std::set<std::string, std::less<>> merged_;
    size_t skipped_tensor_count_{0};
    bool loaded_{false};
};

}  // namespace extensa::models::mistral5
