#pragma once

#include "extensa/graph/state_traits.hpp"

#include <concepts>
#include <cstdint>

namespace extensa::graph {

// Positions are per token. Offsets (num_seqs + 1) delimit ragged runs, with one slot ID per run.
// The graph never dereferences device pointers or assumes a particular stream implementation.
struct StepContext {
    uint32_t total_tokens, num_seqs, layer_idx;
    bool is_prefill, is_spec_verify;
    const uint32_t *d_positions, *d_seq_offsets, *d_slot_ids;
    void *compute_stream, *copy_stream;
};

template <class T, class M>
concept SequenceMixer = requires(const StepContext& ctx, M& model, const UnifiedStatePool& pool) {
    { T::forward(ctx, model, pool) } -> std::same_as<bool>;
};

template <class T, class M>
concept ChannelMixer = requires(const StepContext& ctx, M& model) {
    { T::forward(ctx, model) } -> std::same_as<bool>;
};

enum class Sublayer { Sequence, Channel };

template <class T, class M>
concept ResidualTopology = requires(const StepContext& ctx, M& model, Sublayer part) {
    { T::pre_sublayer(ctx, model, part) } -> std::same_as<bool>;
    { T::post_sublayer(ctx, model, part) } -> std::same_as<bool>;
};

template <class T, class M>
concept HasFusedLayerForward = requires(const StepContext& ctx, M& model, const UnifiedStatePool& pool) {
    { T::forward_fused(ctx, model, pool) } -> std::same_as<bool>;
};

}  // namespace extensa::graph
