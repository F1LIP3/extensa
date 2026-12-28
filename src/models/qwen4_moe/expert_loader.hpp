#pragma once

#include "extensa/models/qwen4_moe/weights.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"

#include <chrono>

namespace extensa::models::qwen4_moe::loader {

// A deferred load has no host slots when engine init first checks CPU scale flags.
// Only a successful fallback pack produces writable U8 slots to stamp.
template<class Stream, class Pack>
bool finish_deferred(bool direct, uint32_t count, Stream stream, Pack pack) {
    if (direct) return stream();
    auto* host = pack();
    if (!host) return false;
    constexpr auto layout = ExpertSlotLayout::legacy_u8();
    ops::stamp_all_expert_scale_flags(host, layout.slot_bytes, count,
        layout.gate_scale_off, layout.gate_scale_bytes, layout.up_scale_off, layout.up_scale_bytes,
        layout.down_scale_off, layout.down_scale_bytes, layout.meta_off, 0);
    return true;
}

#ifndef _WIN32
// Only the transfer primitives change in CPU tests. Buffer ownership, event ordering,
// worker synchronization and error cleanup all run through the production pipeline.
struct Transfers {
    decltype(&cuda_stream_create) stream_create;
    decltype(&cuda_stream_sync) stream_sync;
    decltype(&cuda_stream_destroy) stream_destroy;
    decltype(&cuda_alloc_pinned_small) alloc;
    decltype(&cuda_free_pinned_small) free;
    decltype(&cuda_event_create) event_create;
    decltype(&cuda_event_record) event_record;
    decltype(&cuda_event_sync) event_sync;
    decltype(&cuda_event_elapsed_ms) elapsed_ms;
    decltype(&cuda_event_destroy) event_destroy;
    decltype(&cuda_copy_h2d_async) copy;
};

bool stream_experts(const std::vector<ShardMapping>& shards, std::vector<ExpertStoreCopyOp>& ops,
                    unsigned experts_per_layer, uint8_t* device, const Transfers& io, std::string& err,
                    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now());
#endif

}  // namespace extensa::models::qwen4_moe::loader
