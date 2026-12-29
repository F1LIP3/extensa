// Non-sm_61 production stub for Pascal-only GEMV kernels (gemv_sm61.cu).
// Linked into build/extensa when --cuda-arch != 61 so production tarballs skip compiling
// and embedding 30 unreachable Pascal kernels while build/extensa-test keeps gemv_sm61.cu
// linked for continuous Pascal DP4A parity coverage.

#include "extensa/ops/gemv_sm61.hpp"

#include <cuda_runtime.h>
#include <string>

namespace extensa::ops {

bool ensure_sm61_q8_scratch(std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

void release_sm61_q8_scratch() {}
void reset_sm61_q8_scratch_state(bool /*free_device_mem*/) {}

bool fp4_i8_lut_sm61_check(int32_t* /*host_out32*/, void* /*stream*/, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* /*unique_slots_dev*/,
                                    const uint32_t* /*unique_off_dev*/,
                                    const uint32_t* /*unique_cnt_dev*/,
                                    uint32_t /*num_unique*/,
                                    const uint32_t* /*pair_tok_dev*/,
                                    const float* /*pair_w_dev*/,
                                    const float* /*x_dev*/,
                                    uint8_t* /*x_q8_scratch*/,
                                    float* /*x_sc_scratch*/,
                                    uint8_t* /*inter_q8_scratch*/,
                                    float* /*inter_sc_scratch*/,
                                    float* /*out_dev*/,
                                    uint32_t /*batch*/,
                                    uint32_t /*hidden_size*/,
                                    uint32_t /*inter_size*/,
                                    uint64_t /*gate_data_off*/,
                                    uint64_t /*gate_scale_off*/,
                                    uint64_t /*up_data_off*/,
                                    uint64_t /*up_scale_off*/,
                                    uint64_t /*down_data_off*/,
                                    uint64_t /*down_scale_off*/,
                                    uint64_t /*meta_off*/,
                                    void* /*stream*/,
                                    std::string& err,
                                    bool /*zero_out*/,
                                    bool /*x_q8_ready*/,
                                    const uint32_t* /*num_unique_dev*/,
                                    float /*gate_softcap*/,
                                    float /*up_softcap*/,
                                    uint32_t /*max_cnt_hint*/) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

namespace detail {

bool sm61_device() { return false; }

bool hc_read_fused_fp8_batch_sm61(const Fp8Matrix&, const Fp8Matrix&, const float*, float*, float*, uint32_t,
                                  cudaStream_t, std::string& err, const uint16_t*, float*) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool shared_expert_fused_fp8_batch_sm61(const Fp8Matrix&, const Fp8Matrix&, const Fp8Matrix&, const uint16_t*,
                                        const float*, uint16_t*, uint16_t*, float*, float*, uint32_t,
                                        cudaStream_t, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool shared_expert_fused_mxfp8_batch_sm61(const MxFp8Matrix&, const MxFp8Matrix&, const MxFp8Matrix&, const uint16_t*,
                                          const float*, uint16_t*, uint16_t*, float*, float*, uint32_t,
                                          cudaStream_t, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool nvfp4_experts_batch_grouped_f16_sm61(const uint8_t* const*, const uint32_t*, const uint32_t*, uint32_t,
                                          const uint32_t*, const float*, const float*, float*, float*, uint32_t,
                                          uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                                          uint64_t, uint64_t, cudaStream_t, std::string& err, uint16_t*, bool,
                                          const uint32_t*, bool, float, float) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool gemv_nvfp4_batch_sm61(const Nvfp4Matrix&, const float*, float*, uint32_t, void*, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool gemv_nvfp4_gate_up_swiglu_batch_sm61(const Nvfp4Matrix&, const Nvfp4Matrix&, const float*, float*, uint32_t,
                                          cudaStream_t, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool gemv_q6_batch_sm61(const Q6Matrix&, const float*, float*, uint32_t, void*, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool gemv_q6_gather_batch_sm61(const Q6Matrix&, const int32_t*, const uint32_t*, uint32_t, const float*, float*,
                               uint32_t, cudaStream_t, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool gemv_q6_lmhead_argmax_tile16_sm61(const Q6Matrix&, const float*, uint32_t, uint64_t*, uint32_t, cudaStream_t,
                                       std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool gemv_q6_lmhead_topk_persistent_sm61(const Q6Matrix&, const float*, uint64_t*, uint32_t, uint32_t, uint32_t,
                                         cudaStream_t, std::string& err) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

bool hc_read_fused_q6_fp8_batch_sm61(const Q6Matrix&, const Fp8Matrix&, const float*, float*, float*, uint32_t,
                                     cudaStream_t, std::string& err, const uint16_t*, float*) {
    err = "sm_61 kernels not compiled into this binary";
    return false;
}

}  // namespace detail
}  // namespace extensa::ops
