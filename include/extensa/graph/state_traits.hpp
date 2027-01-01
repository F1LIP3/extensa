#pragma once

#include "extensa/kit/workspace_binder.hpp"

#include <cstdint>
#include <limits>
#include <string>

namespace extensa::graph {

enum class StateKind : uint8_t { None = 0, PagedKv, FixedRecurrent, BlockCausalKv };

// Define a nested State policy or specialize this trait for an existing mixer.
// Rollback targets a retained token count. The policy owns checkpoint semantics.
template <class MixerT>
struct MixerStateTrait : MixerT::State {};

struct Stateless {
    static constexpr StateKind kind = StateKind::None;
    static constexpr uint64_t slot_state_bytes(const auto&, uint32_t) { return 0; }
    static constexpr uint64_t checkpoint_bytes(const auto&, uint32_t) { return 0; }
    static bool rollback_slot(void*, uint32_t, void*, std::string&) { return true; }
};

// Non-owning per-layer view. Kernels can consume base and stride directly with device slot IDs.
struct UnifiedStatePool {
    uint8_t* base{};
    uint64_t stride{};
    uint32_t slots{};

    void bind(kit::WorkspaceBinder& arena, uint64_t bytes, uint32_t count) {
        stride = align_up(bytes, 256);
        EXTENSA_ASSERT(bytes && count && stride >= bytes && stride <= std::numeric_limits<uint64_t>::max() / count);
        slots = count;
        arena.bind(base, stride * count);
    }

    void* slot(uint32_t id) const {
        EXTENSA_ASSERT(base && id < slots);
        return base + stride * id;
    }
};

}  // namespace extensa::graph
