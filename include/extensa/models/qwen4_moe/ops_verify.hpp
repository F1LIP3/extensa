#pragma once

#include "extensa/kit/spec_verify.hpp"
#include "extensa/models/qwen4_moe/ops_types.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include "extensa/ops/sampling_ops.hpp"

namespace extensa::models::qwen4_moe::kernels {

using ::extensa::kit::test_philox_u01_gpu;
using ::extensa::kit::verify_accept_stochastic_batch;
using ::extensa::ops::apply_repetition_penalty_batch;
using ::extensa::ops::argmax_batch_f32;
using ::extensa::ops::argmax_f32;
using ::extensa::ops::topk_batch_f32;

}  // namespace extensa::models::qwen4_moe::kernels
