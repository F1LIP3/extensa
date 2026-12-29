#pragma once

#include <cstdint>
#include <string>

namespace extensa::ops {

// Single-row parallel GPU argmax over vocab logits -> single int32_t token ID on device.
bool argmax_f32(const float* logits_dev,
                uint32_t n,
                int32_t* out_idx_dev,
                void* stream,
                std::string& err);

// Multi-CTA batched GPU argmax over `batch` rows of `vocab` logits (64 tiles/row across all SMs).
// `scratch_dev` needs >= batch * 64 * 8 bytes.
bool argmax_batch_f32(const float* logits_dev,
                      uint32_t batch,
                      uint32_t vocab,
                      void* scratch_dev,
                      int32_t* out_ids_dev,
                      void* stream,
                      std::string& err);

// Multi-CTA batched GPU top-K extraction (1 <= top_k <= 64, 64 tiles/row).
// `scratch_dev` needs >= batch * 64 * 64 * 8 bytes.
bool topk_batch_f32(const float* logits_dev,
                    uint32_t batch,
                    uint32_t vocab,
                    uint32_t top_k,
                    void* scratch_dev,
                    int32_t* out_ids_dev,
                    float* out_vals_dev,
                    void* stream,
                    std::string& err);

// On-GPU exact sequential-equivalent repetition penalty across `batch` verify rows.
bool apply_repetition_penalty_batch(float* logits_dev,
                                    uint32_t batch,
                                    uint32_t vocab,
                                    const int32_t* pen_ids_dev,
                                    const uint32_t* pen_counts_dev,
                                    uint32_t n_pen,
                                    const int32_t* draft_ids_dev,
                                    uint32_t n_draft,
                                    float repetition_penalty,
                                    void* stream,
                                    std::string& err);

}  // namespace extensa::ops
