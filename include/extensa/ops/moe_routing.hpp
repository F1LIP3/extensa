#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::ops {

class BlasContext;

// MoE router bias space for sigmoid-routed MoE architectures (e.g. Mistral 5 Nano vs Flash).
enum class RouterBiasSpace : uint8_t {
    Score = 0,  // Selection key = sigmoid(z) + b
    Logit = 1,  // Selection key = z + b
};

// Threshold above which the cuBLAS BF16->FP32 router helper uses Tensor-Core cublasGemmEx
// instead of the exact FP32 SIMT GEMV (keeps decode / small-verify routing bit-exact).
inline constexpr uint32_t kRouterCublasMinBatch = 16u;

// Host-mapped mailbox capacity for zero-round-trip GPU expert slot resolution (B<=32, top_k=10 -> 320 pairs).
inline constexpr uint32_t kRouteMailboxWords = 512u;
inline constexpr uint32_t kMaxSmallGroupPairs = 511u;

// Exact FP32-accumulated BF16 linear projection: out[b, r] = (W_bf16 @ x_f32) + (add_f32 ? add_f32[b, r] : 0).
bool linear_bf16_f32_batch(const uint16_t* w_bf16_dev,
                           const float* x_f32_dev,
                           const float* add_f32_dev,
                           float* out_f32_dev,
                           uint32_t batch,
                           uint32_t out_dim,
                           uint32_t in_dim,
                           void* stream,
                           std::string& err);

// Compute FP32 router logits z[batch, num_experts] = W_gate_bf16[num_experts, dim] @ x[batch, dim].
// When blas != nullptr && x_bf16_scratch_dev != nullptr && batch >= kRouterCublasMinBatch,
// dispatches to BlasContext::gemm_bf16_batch (cublasGemmEx BF16->FP32 Tensor Cores).
bool router_gate_gemv_bf16_f32(const uint16_t* w_gate_bf16_dev,
                               const float* x_f32_dev,
                               float* logits_f32_dev,
                               uint32_t batch,
                               uint32_t num_experts,
                               uint32_t dim,
                               void* stream,
                               std::string& err,
                               BlasContext* blas = nullptr,
                               uint16_t* x_bf16_scratch_dev = nullptr);

// Prefill cuBLAS router GEMM helper (BF16->FP32 cublasGemmEx for batch >= 16, exact SIMT for batch < 16).
bool router_gate_gemm_bf16_f32(BlasContext& blas,
                               const uint16_t* w_gate_bf16_dev,
                               const float* x_f32_dev,
                               uint16_t* x_bf16_scratch_dev,
                               float* logits_f32_dev,
                               uint32_t batch,
                               uint32_t num_experts,
                               uint32_t dim,
                               void* stream,
                               std::string& err);

// Prefill cuBLAS router GEMM helper when activations are already converted to BF16.
bool router_gate_gemm_bf16_raw_f32(BlasContext& blas,
                                   const uint16_t* w_gate_bf16_dev,
                                   const uint16_t* x_bf16_dev,
                                   float* logits_f32_dev,
                                   uint32_t batch,
                                   uint32_t num_experts,
                                   uint32_t dim,
                                   void* stream,
                                   std::string& err);

// Deterministic normalized-sigmoid top-K router with score/logit bias space (lowest expert index wins ties).
// Supports E up to 4096 and 1 <= top_k <= 32.
bool router_topk_sigmoid_bias(const float* logits_f32_dev,
                              const float* bias_f32_dev,
                              int32_t* topk_ids_dev,
                              float* topk_weights_dev,
                              uint32_t batch,
                              uint32_t num_experts,
                              uint32_t top_k,
                              RouterBiasSpace bias_space,
                              float routed_scale,
                              void* stream,
                              std::string& err);

// Convenience wrapper: computes FP32 logits via router_gate_gemv_bf16_f32 then runs router_topk_sigmoid_bias.
bool router_gemv_topk_sigmoid_bias(const uint16_t* w_gate_bf16_dev,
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
                                   BlasContext* blas = nullptr,
                                   uint16_t* x_bf16_scratch_dev = nullptr);

// Prefill cuBLAS router GEMM + deterministic top-K sigmoid/bias epilogue.
bool router_gemm_topk_sigmoid_bias(BlasContext& blas,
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
                                   std::string& err);

// Resolve routed experts to VRAM slots via host-mapped mailbox without a host round trip.
bool moe_resolve_slots(const int32_t* topk_ids_dev,
                       const uint8_t* const* expert_slots_dev,
                       const uint8_t** slot_table_dev,
                       uint32_t* mailbox_mapped,
                       uint32_t* control_mapped,
                       const uint8_t* fallback_slot_dev,
                       uint32_t num_experts,
                       uint32_t top_k,
                       void* stream,
                       std::string& err);

// Fused single-launch GPU slot resolve + SMEM small-B unique-expert route grouping.
bool moe_resolve_and_group_slots(const int32_t* topk_ids_dev,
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
                                 const uint8_t** out_slot_table_dev = nullptr);

// General-E GPU grouped routing plan scratch requirement.
uint64_t routing_plan_scratch_bytes(uint32_t total_pairs, uint32_t num_experts);

// General-E GPU grouped routing plan builder (groups [batch, top_k] pairs by expert into dense slices).
bool moe_build_routing_plan(const int32_t* topk_ids_dev,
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
                            uint32_t* out_pair_pos_dev = nullptr);

// Softmax top-8 router over 256 experts (1 warp per token, lowest-ID tie-break, top-8-before-softmax).
bool moe_router_top8(const float* logits_dev,
                     int32_t* ids_dev,
                     float* weights_dev,
                     void* stream,
                     std::string& err,
                     uint32_t batch = 1u);

// 1-CTA device MoE GPU-hit route planner for E=256, top-8, batch <= 16.
bool moe_plan_route_batch(const int32_t* router_ids_dev,
                          const float* router_weights_dev,
                          const int32_t* layer_expert_to_slot_dev,
                          const uint8_t* cache_base_dev,
                          uint64_t slot_bytes,
                          uint32_t batch,
                          const uint8_t** out_unique_slots_dev,
                          uint32_t* out_unique_off_dev,
                          uint32_t* out_unique_cnt_dev,
                          uint32_t* out_pair_tok_dev,
                          float* out_pair_w_dev,
                          uint32_t* out_num_unique_hits_dev,
                          void* stream,
                          std::string& err);

// Fused 1-CTA PDL-v2 launch: softmax top-8 router + device GPU-hit route planner (E=256, batch <= 16).
bool moe_router_top8_and_plan_batch(const float* logits_dev,
                                    int32_t* ids_dev,
                                    float* weights_dev,
                                    const int32_t* layer_expert_to_slot_dev,
                                    const uint8_t* cache_base,
                                    uint64_t slot_bytes,
                                    uint32_t batch,
                                    const uint8_t** out_unique_slots_dev,
                                    uint32_t* out_unique_off_dev,
                                    uint32_t* out_unique_cnt_dev,
                                    uint32_t* out_pair_tok_dev,
                                    float* out_pair_w_dev,
                                    uint32_t* out_num_unique_hits_dev,
                                    void* stream,
                                    std::string& err,
                                    bool pack_weights_after_ids = false);

}  // namespace extensa::ops
