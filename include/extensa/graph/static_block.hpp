#pragma once

#include "extensa/graph/concepts.hpp"

#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>

namespace extensa::graph {

template <class ResT, class SeqT, class ChanT>
struct StaticBlock {
    using State = MixerStateTrait<SeqT>;

    template <class M>
    static bool forward(const StepContext& ctx, M& model, const UnifiedStatePool& pool) {
        if constexpr (HasFusedLayerForward<ResT, M>) {
            return ResT::forward_fused(ctx, model, pool);
        } else {
            static_assert(ResidualTopology<ResT, M> && SequenceMixer<SeqT, M> && ChannelMixer<ChanT, M>);
            return ResT::pre_sublayer(ctx, model, Sublayer::Sequence) &&
                   SeqT::forward(ctx, model, pool) &&
                   ResT::post_sublayer(ctx, model, Sublayer::Sequence) &&
                   ResT::pre_sublayer(ctx, model, Sublayer::Channel) &&
                   ChanT::forward(ctx, model) &&
                   ResT::post_sublayer(ctx, model, Sublayer::Channel);
        }
    }
};

// One block repeats uniformly. Longer patterns cycle in order up to Depth.
template <uint32_t Depth, class... Blocks>
struct StaticLayerStack {
    static_assert(Depth && sizeof...(Blocks));
    static constexpr uint32_t depth = Depth;
    template <std::size_t I>
    using Layer = std::tuple_element_t<I % sizeof...(Blocks), std::tuple<Blocks...>>;

    static bool visit(auto&& fn) {
        return [&]<std::size_t... I>(std::index_sequence<I...>) {
            return (fn.template operator()<Layer<I>>(static_cast<uint32_t>(I)) && ...);
        }(std::make_index_sequence<Depth>{});
    }
};

}  // namespace extensa::graph
