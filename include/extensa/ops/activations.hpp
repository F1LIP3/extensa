#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::ops {

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i].
bool swiglu(const float* gate_dev,
            const float* up_dev,
            float* out_dev,
            uint32_t n,
            void* stream,
            std::string& err);

// Fused SwiGLU + rowwise FP8-E4M3 quantization (single pass over [rows, cols], fast warp path for cols == 512).
bool swiglu_quantize_f32_to_fp8_rowwise(const float* gate_dev,
                                        const float* up_dev,
                                        uint8_t* dst_fp8_dev,
                                        float* dst_row_scales_dev,
                                        uint32_t rows,
                                        uint32_t cols,
                                        void* stream,
                                        std::string& err);

// Clamped Squared ReLU in FP32: y = (max(0, c * tanh(x / c)))^2 in [0, c^2].
bool clamped_relu2_f32(const float* in_dev,
                       float* out_dev,
                       size_t n,
                       float clamp_scale,
                       void* stream,
                       std::string& err);

// Clamped Squared ReLU on BF16 tensors (computed in FP32, rounded back to BF16).
bool clamped_relu2_bf16(const uint16_t* in_dev,
                        uint16_t* out_dev,
                        size_t n,
                        float clamp_scale,
                        void* stream,
                        std::string& err);

}  // namespace extensa::ops
