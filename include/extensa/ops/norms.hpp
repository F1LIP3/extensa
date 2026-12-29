#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Per-stream RMSNorm over [batch, hc, hidden] with per-stream gamma [hc, hidden] and optional BF16 copy.
bool rmsnorm_per_stream(const float* in_dev,
                        const float* gamma_dev,
                        float* out_dev,
                        uint32_t hidden,
                        uint32_t hc,
                        float eps,
                        void* stream,
                        std::string& err,
                        uint32_t batch = 1u,
                        uint16_t* out_bf16_dev = nullptr);

// Fused GPU + optional CPU latent partial sum followed by post-expert RMSNorm(latent_dim, eps).
// Supply exactly one of norm_weight_f32_dev or norm_weight_bf16_dev (the other nullptr).
bool moe_latent_sum_rmsnorm(const float* gpu_latent_dev,
                            const float* cpu_latent_dev,
                            const float* norm_weight_f32_dev,
                            const uint16_t* norm_weight_bf16_dev,
                            float* y_norm_dev,
                            uint32_t batch,
                            uint32_t latent_dim,
                            float eps,
                            void* stream,
                            std::string& err);

}  // namespace extensa::ops
