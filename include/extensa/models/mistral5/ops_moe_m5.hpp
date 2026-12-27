#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace extensa::ops {
class BlasContext;
}

namespace extensa::models::mistral5::ops {

// Mistral 5 MoE router bias space (Nano uses Score, Flash uses Logit).
enum class RouterBiasSpace : uint8_t {
    Score = 0,  // Selection key = sigmoid(z) + b  (Mistral 5 Nano)
    Logit = 1,  // Selection key = z + b           (Mistral 5 Flash)
};

// =============================================================================
// 1. Clamped Squared ReLU: y = (max(0, c * tanh(x_fp32 / c)))^2  in [0, c^2]
//    Default clamp_scale = 16.0f (range [0, 256]).
//    Used identically in routed experts, shared experts, and dense FFNs.
// =============================================================================

bool clamped_relu2_f32(const float* in_dev,
                       float* out_dev,
                       size_t n,
                       float clamp_scale,
                       void* stream,
                       std::string& err);

bool clamped_relu2_bf16(const uint16_t* in_dev,
                        uint16_t* out_dev,
                        size_t n,
                        float clamp_scale,
                        void* stream,
                        std::string& err);

// =============================================================================
// 2. Mistral 5 FP32 Router (NORMALIZED_SIGMOID, deterministic lowest-ID ties)
//    z = W_gate_bf16 @ x  (strict FP32 accumulation & output)
//    s = sigmoid(z)       (overflow-safe FP32)
//    key = (Score ? s : z) + bias_f32
//    I = TopK(key, top_k) (lowest expert index wins ties)
//    w_e = routed_scale * s_e / (sum_{j in I} s_j + 1e-20f)  (ALWAYS unbiased s!)
// =============================================================================

// Threshold above which the cuBLAS BF16->FP32 router helper uses Tensor-Core cublasGemmEx
// instead of the exact FP32 SIMT GEMV (keeps decode / small-verify routing bit-exact).
inline constexpr uint32_t kRouterCublasMinBatch = 16u;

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
                               extensa::ops::BlasContext* blas = nullptr,
                               uint16_t* x_bf16_scratch_dev = nullptr);

// L3 prefill cuBLAS router GEMM helper (BF16->FP32 cublasGemmEx for batch >= 16, exact SIMT for batch < 16).
bool router_gate_gemm_bf16_f32(extensa::ops::BlasContext& blas,
                               const uint16_t* w_gate_bf16_dev,
                               const float* x_f32_dev,
                               uint16_t* x_bf16_scratch_dev,
                               float* logits_f32_dev,
                               uint32_t batch,
                               uint32_t num_experts,
                               uint32_t dim,
                               void* stream,
                               std::string& err);

// L3 prefill cuBLAS router GEMM helper when activations are already converted to BF16.
bool router_gate_gemm_bf16_raw_f32(extensa::ops::BlasContext& blas,
                                   const uint16_t* w_gate_bf16_dev,
                                   const uint16_t* x_bf16_dev,
                                   float* logits_f32_dev,
                                   uint32_t batch,
                                   uint32_t num_experts,
                                   uint32_t dim,
                                   void* stream,
                                   std::string& err);

// Select deterministic top-K expert IDs and unbiased renormalized weights from FP32 router logits.
// bias_f32_dev may be nullptr (treated as 0).
// Supports E up to 4096 (Nano/Flash E=512, K=10, routed_scale=3.16f) and 1 <= top_k <= 32.
bool router_topk_m5(const float* logits_f32_dev,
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

// Convenience wrapper: computes FP32 logits via router_gate_gemv_bf16_f32 then runs router_topk_m5.
bool router_gemv_topk_m5(const uint16_t* w_gate_bf16_dev,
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
                         extensa::ops::BlasContext* blas = nullptr,
                         uint16_t* x_bf16_scratch_dev = nullptr);

// L3 prefill cuBLAS router GEMM + deterministic top-k sigmoid/bias epilogue.
bool router_gemm_topk_m5(extensa::ops::BlasContext& blas,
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

// Resolve routed experts to VRAM slots without a host round trip.
// expert_slots_dev is this layer's row of the residency table (null = not resident). The kernel posts the
// IDs to the host-mapped mailbox (word 0 = ready, words 1.. = IDs), then waits until every ID is resident.
// The host answers a miss by copying the expert and then its table entry, in that order, on one stream.
// A nonzero control_mapped[0] ends the wait. A wait of several seconds ends by itself and sets
// control_mapped[1]. In both cases unresolved entries point at fallback_slot_dev and the output is garbage.
// While this kernel may wait, the host must not make CUDA calls that need an idle device: lazy kernel
// loading, graph instantiation, allocation.
// Bumped from 64 -> 512 (power-of-2 >= 32*10 + 1 = 321) so B<=32, top_k=10 lookup windows fit cleanly!
inline constexpr uint32_t kRouteMailboxWords = 512;
inline constexpr uint32_t kMaxSmallGroupPairs = 511;

bool moe_resolve_slots_m5(const int32_t* topk_ids_dev,
                          const uint8_t* const* expert_slots_dev,
                          const uint8_t** slot_table_dev,
                          uint32_t* mailbox_mapped,
                          uint32_t* control_mapped,
                          const uint8_t* fallback_slot_dev,
                          uint32_t num_experts,
                          uint32_t top_k,
                          void* stream,
                          std::string& err);

// Fused single-launch GPU slot resolve + SMEM small-B unique-expert route grouping (0 extra kernel launches!).
// Publishes all batch * top_k IDs to mailbox_mapped immediately, performs deterministic SMEM hash/dedup
// in parallel with any host DMA, waits on unique experts' VRAM residency, and writes grouped metadata:
//   - out_unique_slots_dev[U], out_unique_off_dev[U], out_unique_cnt_dev[U], *out_num_unique_dev = U
//   - out_pair_tok_dev[total_pairs], out_pair_w_dev[total_pairs] (optional), out_pair_pos_dev[total_pairs]
//     where out_pair_pos_dev[tok * top_k + k] = grouped pair index p (for zero-atomic router-order reduce!)
//   - out_slot_table_dev[total_pairs] (optional legacy resolved slot per original pair)
// Supports 1 <= batch * top_k <= kMaxSmallGroupPairs (covers B <= 32, top_k = 10 -> 320 pairs).
bool moe_resolve_and_group_slots_m5(const int32_t* topk_ids_dev,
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

// =============================================================================
// 3. General-E (E=512+) GPU Grouped Routing Plan Builder
//    Groups [batch, top_k] (expert_id, weight) pairs by expert into dense slices
//    for mxfp4_experts_batch_grouped().
//    scratch_dev needs >= routing_plan_scratch_bytes(batch * top_k, num_experts).
// =============================================================================

uint64_t routing_plan_scratch_bytes(uint32_t total_pairs, uint32_t num_experts);

bool moe_build_routing_plan_m5(const int32_t* topk_ids_dev,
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

// =============================================================================
// 4. Latent-Shortcut Epilogue (CRITICAL verified order!):
//    Step A: y_lat[b, :]  = gpu_latent[b, :] + (cpu_latent ? cpu_latent[b, :] : 0)
//    Step B: y_norm[b, :] = RMSNorm(y_lat[b, :], routed_expert_norm, eps=1e-5)  [AFTER expert sum!]
//    Step C: out[b, :]    = (W_up_bf16 @ y_norm[b, :]) + (shared_out ? shared_out[b, :] : 0)
// =============================================================================

// Fused Step A + Step B: sums GPU + optional CPU latent partials and applies RMSNorm(latent_dim, eps).
// Supply exactly one of norm_weight_f32_dev or norm_weight_bf16_dev (the other nullptr).
bool moe_latent_sum_rmsnorm_m5(const float* gpu_latent_dev,
                               const float* cpu_latent_dev,
                               const float* norm_weight_f32_dev,
                               const uint16_t* norm_weight_bf16_dev,
                               float* y_norm_dev,
                               uint32_t batch,
                               uint32_t latent_dim,
                               float eps,
                               void* stream,
                               std::string& err);

// Step C: out[b, d] = (W_up_bf16[dim, latent_dim] @ y_norm[b, :]) + (shared_out ? shared_out[b, d] : 0).
// Also usable for routed_expert_down_proj (dim -> latent_dim) with shared_out_dev = nullptr!
bool moe_up_proj_add_shared_m5(const uint16_t* w_up_bf16_dev,
                               const float* y_norm_dev,
                               const float* shared_out_dev,
                               float* out_dev,
                               uint32_t batch,
                               uint32_t out_dim,
                               uint32_t in_dim,
                               void* stream,
                               std::string& err);

// Full Latent-Shortcut Epilogue: Step A + Step B -> Step C.
// y_norm_scratch_dev must hold >= batch * latent_dim floats.
bool moe_latent_epilogue_m5(const float* gpu_latent_dev,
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
                            std::string& err);

}  // namespace extensa::models::mistral5::ops
