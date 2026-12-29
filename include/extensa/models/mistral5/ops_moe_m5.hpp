#pragma once

#include "extensa/ops/activations.hpp"
#include "extensa/ops/moe_routing.hpp"
#include "extensa/ops/norms.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::models::mistral5::ops {

using ::extensa::ops::RouterBiasSpace;
using ::extensa::ops::kRouterCublasMinBatch;
using ::extensa::ops::kRouteMailboxWords;
using ::extensa::ops::kMaxSmallGroupPairs;

using ::extensa::ops::clamped_relu2_f32;
using ::extensa::ops::clamped_relu2_bf16;
using ::extensa::ops::router_gate_gemv_bf16_f32;
using ::extensa::ops::router_gate_gemm_bf16_f32;
using ::extensa::ops::router_gate_gemm_bf16_raw_f32;
using ::extensa::ops::routing_plan_scratch_bytes;

inline bool router_topk_m5(const float* logits_f32_dev,
                           const float* bias_f32_dev,
                           int32_t* topk_ids_dev,
                           float* topk_weights_dev,
                           uint32_t batch,
                           uint32_t num_experts,
                           uint32_t top_k,
                           RouterBiasSpace bias_space,
                           float routed_scale,
                           void* stream,
                           std::string& err) {
    return ::extensa::ops::router_topk_sigmoid_bias(
        logits_f32_dev, bias_f32_dev, topk_ids_dev, topk_weights_dev,
        batch, num_experts, top_k, bias_space, routed_scale, stream, err);
}

inline bool router_gemv_topk_m5(const uint16_t* w_gate_bf16_dev,
                                const float* bias_f32_dev,
                                const float* x_f32_dev,
                                float* logits_f32_dev,
                                int32_t* topk_ids_dev,
                                float* topk_weights_dev,
                                uint32_t batch,
                                uint32_t num_experts,
                                uint32_t top_k,
                                uint32_t dim,
                                RouterBiasSpace bias_space,
                                float routed_scale,
                                void* stream,
                                std::string& err,
                                ::extensa::ops::BlasContext* blas = nullptr,
                                uint16_t* x_bf16_scratch_dev = nullptr) {
    return ::extensa::ops::router_gemv_topk_sigmoid_bias(
        w_gate_bf16_dev, bias_f32_dev, x_f32_dev, logits_f32_dev, topk_ids_dev, topk_weights_dev,
        batch, num_experts, top_k, dim, bias_space, routed_scale, stream, err, blas, x_bf16_scratch_dev);
}

inline bool router_gemm_topk_m5(::extensa::ops::BlasContext& blas,
                                const uint16_t* w_gate_bf16_dev,
                                const float* bias_f32_dev,
                                const float* x_f32_dev,
                                uint16_t* x_bf16_scratch_dev,
                                float* logits_f32_dev,
                                int32_t* topk_ids_dev,
                                float* topk_weights_dev,
                                uint32_t batch,
                                uint32_t num_experts,
                                uint32_t top_k,
                                uint32_t dim,
                                RouterBiasSpace bias_space,
                                float routed_scale,
                                void* stream,
                                std::string& err) {
    return ::extensa::ops::router_gemm_topk_sigmoid_bias(
        blas, w_gate_bf16_dev, bias_f32_dev, x_f32_dev, x_bf16_scratch_dev, logits_f32_dev,
        topk_ids_dev, topk_weights_dev, batch, num_experts, top_k, dim, bias_space, routed_scale, stream, err);
}

inline bool moe_resolve_slots_m5(const int32_t* topk_ids_dev,
                                 const uint8_t* const* expert_slots_dev,
                                 const uint8_t** slot_table_dev,
                                 uint32_t* mailbox_mapped,
                                 uint32_t* control_mapped,
                                 const uint8_t* fallback_slot_dev,
                                 uint32_t num_experts,
                                 uint32_t top_k,
                                 void* stream,
                                 std::string& err) {
    return ::extensa::ops::moe_resolve_slots(
        topk_ids_dev, expert_slots_dev, slot_table_dev, mailbox_mapped, control_mapped,
        fallback_slot_dev, num_experts, top_k, stream, err);
}

inline bool moe_resolve_and_group_slots_m5(const int32_t* topk_ids_dev,
                                           const float* topk_weights_dev,
                                           const uint8_t* const* expert_slots_dev,
                                           uint32_t* mailbox_mapped,
                                           uint32_t* control_mapped,
                                           const uint8_t* fallback_slot_dev,
                                           uint32_t batch,
                                           uint32_t top_k,
                                           uint32_t num_experts,
                                           const uint8_t** out_unique_slots_dev,
                                           uint32_t* out_unique_off_dev,
                                           uint32_t* out_unique_cnt_dev,
                                           uint32_t* out_pair_tok_dev,
                                           float* out_pair_w_dev,
                                           uint32_t* out_pair_pos_dev,
                                           uint32_t* out_num_unique_dev,
                                           void* stream,
                                           std::string& err,
                                           const uint8_t** out_slot_table_dev = nullptr) {
    return ::extensa::ops::moe_resolve_and_group_slots(
        topk_ids_dev, topk_weights_dev, expert_slots_dev, mailbox_mapped, control_mapped, fallback_slot_dev,
        batch, top_k, num_experts, out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev,
        out_pair_tok_dev, out_pair_w_dev, out_pair_pos_dev, out_num_unique_dev, stream, err, out_slot_table_dev);
}

inline bool moe_build_routing_plan_m5(const int32_t* topk_ids_dev,
                                      const float* topk_weights_dev,
                                      const uint8_t* const* expert_slot_table_dev,
                                      uint32_t batch,
                                      uint32_t top_k,
                                      uint32_t num_experts,
                                      void* scratch_dev,
                                      const uint8_t** out_unique_slots_dev,
                                      uint32_t* out_unique_off_dev,
                                      uint32_t* out_unique_cnt_dev,
                                      uint32_t* out_pair_tok_dev,
                                      float* out_pair_w_dev,
                                      uint32_t* out_num_unique_dev,
                                      void* stream,
                                      std::string& err,
                                      uint32_t* out_pair_pos_dev = nullptr) {
    return ::extensa::ops::moe_build_routing_plan(
        topk_ids_dev, topk_weights_dev, expert_slot_table_dev, batch, top_k, num_experts, scratch_dev,
        out_unique_slots_dev, out_unique_off_dev, out_unique_cnt_dev, out_pair_tok_dev, out_pair_w_dev,
        out_num_unique_dev, stream, err, out_pair_pos_dev);
}

inline bool moe_latent_sum_rmsnorm_m5(const float* gpu_latent_dev,
                                      const float* cpu_latent_dev,
                                      const float* norm_weight_f32_dev,
                                      const uint16_t* norm_weight_bf16_dev,
                                      float* y_norm_dev,
                                      uint32_t batch,
                                      uint32_t latent_dim,
                                      float eps,
                                      void* stream,
                                      std::string& err) {
    return ::extensa::ops::moe_latent_sum_rmsnorm(
        gpu_latent_dev, cpu_latent_dev, norm_weight_f32_dev, norm_weight_bf16_dev,
        y_norm_dev, batch, latent_dim, eps, stream, err);
}

inline bool moe_up_proj_add_shared_m5(const uint16_t* w_up_bf16_dev,
                                      const float* y_norm_dev,
                                      const float* shared_out_dev,
                                      float* out_dev,
                                      uint32_t batch,
                                      uint32_t out_dim,
                                      uint32_t in_dim,
                                      void* stream,
                                      std::string& err) {
    return ::extensa::ops::linear_bf16_f32_batch(
        w_up_bf16_dev, y_norm_dev, shared_out_dev, out_dev, batch, out_dim, in_dim, stream, err);
}

inline bool moe_latent_epilogue_m5(const float* gpu_latent_dev,
                                   const float* cpu_latent_dev,
                                   const float* norm_weight_f32_dev,
                                   const uint16_t* norm_weight_bf16_dev,
                                   const uint16_t* w_up_bf16_dev,
                                   const float* shared_out_dev,
                                   float* y_norm_scratch_dev,
                                   float* out_dev,
                                   uint32_t batch,
                                   uint32_t latent_dim,
                                   uint32_t model_dim,
                                   float eps,
                                   void* stream,
                                   std::string& err) {
    if (!moe_latent_sum_rmsnorm_m5(gpu_latent_dev, cpu_latent_dev,
                                   norm_weight_f32_dev, norm_weight_bf16_dev,
                                   y_norm_scratch_dev, batch, latent_dim, eps, stream, err)) {
        return false;
    }
    return moe_up_proj_add_shared_m5(w_up_bf16_dev, y_norm_scratch_dev, shared_out_dev,
                                     out_dev, batch, model_dim, latent_dim, stream, err);
}

}  // namespace extensa::models::mistral5::ops
