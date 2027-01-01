#pragma once

#include "extensa/graph/static_block.hpp"

#include <array>
#include <concepts>
#include <cstdint>
#include <string>
#include <utility>

namespace extensa::graph {

template <class ModelSpec>
class StaticEngine {
    using Layers = typename ModelSpec::Layers;
    std::array<UnifiedStatePool, Layers::depth> pools_{};
    uint32_t slots_{}, max_ctx_{};

public:
    ModelSpec model{};

    // Run once with a sizing binder, then with the same configuration and a caller-owned
    // aligned arena of that size. The model initializes its own state before first use.
    void bind(kit::WorkspaceBinder& arena, uint32_t slots, uint32_t max_ctx) {
        EXTENSA_ASSERT(slots && max_ctx);
        slots_ = arena.is_binding() ? slots : 0;
        max_ctx_ = max_ctx;
        model.bind_workspace(arena);
        Layers::visit([&]<class Block>(uint32_t i) {
            using State = typename Block::State;
            if constexpr (State::kind != StateKind::None) {
                static_assert(requires(const ModelSpec& cfg, void* ptr, void* stream, std::string& err) {
                    { State::checkpoint_bytes(cfg, max_ctx) } -> std::convertible_to<uint64_t>;
                    { State::rollback_slot(ptr, 0u, stream, err) } -> std::same_as<bool>;
                });
                pools_[i].bind(arena, State::slot_state_bytes(std::as_const(model), max_ctx), slots);
            }
            return true;
        });
    }

    bool forward_step(StepContext ctx) {
        EXTENSA_ASSERT(ctx.num_seqs && ctx.num_seqs <= slots_ && ctx.total_tokens >= ctx.num_seqs);
        return Layers::visit([&]<class Block>(uint32_t i) {
            ctx.layer_idx = i;
            return Block::forward(ctx, model, pools_[i]);
        });
    }

    // Fail fast. A failed rollback can leave earlier layers rewound, so reset that slot before reuse.
    bool rollback_slot(uint32_t id, uint32_t target_pos, void* stream, std::string& err) {
        EXTENSA_ASSERT(id < slots_ && target_pos <= max_ctx_);
        return Layers::visit([&]<class Block>(uint32_t i) {
            using State = typename Block::State;
            if constexpr (State::kind == StateKind::None) return true;
            else return State::rollback_slot(pools_[i].slot(id), target_pos, stream, err);
        });
    }
};

}  // namespace extensa::graph
