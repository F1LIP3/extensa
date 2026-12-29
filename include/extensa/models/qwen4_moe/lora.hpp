#pragma once

#include "extensa/kit/lora_merger.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace extensa::models::qwen4_moe {

using LoraConfig = ::extensa::kit::LoraConfig;
using LoraPair = ::extensa::kit::LoraPair;
using ::extensa::kit::parse_lora_config;
using ::extensa::kit::lora_merge_bf16_inplace;
using ::extensa::kit::lora_merge_bf16_cpu_inplace;

// Concrete class (rather than a `using` alias) so forward declarations (`class LoraAdapter;`)
// in headers such as vk_layers.hpp remain valid.
class LoraAdapter : public ::extensa::kit::LoraMerger<::extensa::kit::IdentityLoraPolicy> {
public:
    LoraAdapter() = default;
    ~LoraAdapter() = default;

    LoraAdapter(const LoraAdapter&) = delete;
    LoraAdapter& operator=(const LoraAdapter&) = delete;

    bool maybe_merge_gpu(uint16_t* d_W,
                         std::string_view weight_name,
                         uint32_t rows,
                         uint32_t cols,
                         VramArena& staging,
                         void* stream,
                         std::string& err) {
        return maybe_merge_bf16_gpu(d_W, weight_name, rows, cols, staging, stream, err);
    }

    bool maybe_merge_cpu(uint16_t* h_W,
                         std::string_view weight_name,
                         uint32_t rows,
                         uint32_t cols,
                         std::string& err) {
        return maybe_merge_bf16_host(h_W, weight_name, rows, cols, err);
    }
};

}  // namespace extensa::models::qwen4_moe
