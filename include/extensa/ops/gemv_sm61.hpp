#pragma once

#include "extensa/ops/fp8_pack.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::ops {

// sm_61 Pascal dp4a grouped NVFP4 routed experts: same contract as nvfp4_experts_batch_grouped
// using int8-unpacked E2M1 __dp4a kernels (separate entry so the FP16/FP4 TC path stays untouched).
// x_q8_scratch: batch*hidden q8 bytes; x_sc_scratch: batch*(hidden/32) scale floats;
// inter_q8: pairs*inter q8 bytes; inter_sc: pairs*(inter/16) scale floats.
bool nvfp4_experts_batch_grouped_q8(const uint8_t* const* unique_slots_dev,
                                    const uint32_t* unique_off_dev,
                                    const uint32_t* unique_cnt_dev,
                                    uint32_t num_unique,
                                    const uint32_t* pair_tok_dev,
                                    const float* pair_w_dev,
                                    const float* x_dev,
                                    uint8_t* x_q8_scratch,
                                    float* x_sc_scratch,
                                    uint8_t* inter_q8,
                                    float* inter_sc,
                                    float* out_dev,
                                    uint32_t batch,
                                    uint32_t hidden_size,
                                    uint32_t inter_size,
                                    uint64_t gate_data_off,
                                    uint64_t gate_scale_off,
                                    uint64_t up_data_off,
                                    uint64_t up_scale_off,
                                    uint64_t down_data_off,
                                    uint64_t down_scale_off,
                                    uint64_t meta_off,
                                    void* stream,
                                    std::string& err,
                                    bool zero_out = true,
                                    bool x_q8_ready = false,
                                    const uint32_t* num_unique_dev = nullptr,
                                    float gate_softcap = 0.0f,
                                    float up_softcap = 0.0f,
                                    // max routed tokens on any one expert of this call; enables
                                    // the P4 register-tiled prefill kernel when >= 16 (0 = fallback).
                                    uint32_t max_cnt = 0u);

// Device-side exactness check of the dual-PRMT E2M1->int8 LUT: writes 32 int32 (16 codes x 2 words,
// each word = 4 bytes of the repeated code) so unit tests can assert every code maps to 2x magnitude.
bool fp4_i8_lut_sm61_check(int32_t* host_out32, void* stream, std::string& err);

// sm_61 INT8 scratch slab lifecycle: ensure_sm61_q8_scratch pre-allocates outside CUDA stream
// capture (call once at startup); reset_sm61_q8_scratch_state(false) must be called only after
// cudaDeviceReset succeeds (--idle-sleep) so bookkeeping stays intact if teardown fails and no
// CUDA call runs against a destroyed context after success.
bool ensure_sm61_q8_scratch(std::string& err);
void release_sm61_q8_scratch();
void reset_sm61_q8_scratch_state(bool free_device_mem = false);

}  // namespace extensa::ops
