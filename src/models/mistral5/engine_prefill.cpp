#include "extensa/models/mistral5/engine.hpp"
#include "extensa/models/mistral5/ops_moe_m5.hpp"
#include <algorithm>

namespace extensa::models::mistral5 {
namespace gpu = extensa::ops;

bool Mistral5Engine::grouped_experts(uint32_t base, uint32_t n, std::string& err) {
    auto& m = cfg_.moe;
    uint32_t pairs = n * m.top_k;
    // The device plan compacts in ascending expert order. Give each cold
    // expert a reusable staging address, then consume that plan in waves.
    auto first = ids_.begin();
    std::sort(first, first + pairs);
    uint32_t used = std::unique(first, first + pairs) - first;
    uint32_t cold = 0;
    // Admission needs room for every expert this layer uses at once, so that no victim is among them.
    const bool admit = lru_ && active_expert_slots() >= used;
    swaps_.clear();
    slots_dirty_ = true;
    if (lru_)
        for (uint32_t j = 0; j < used; j++)
            if (slots_[base + ids_[j]])
                lru_touch(base + ids_[j]);
    for (uint32_t j = 0; j < used; j++) {
        auto id = ids_[j];
        auto slot = slots_[base + id];
        missing_[j] = !slot;
        if (!slot && admit) {
            plan_swap(base + id);
            slot = slots_[base + id];
        } else if (!slot) {
            slot = lru_ ? spare_vram_[cold++ % m.top_k] : stage_ + (cold++ % m.top_k) * layout_.slot_bytes;
        }
        table_[id] = slot;
    }
    if (cold && lru_ && !cuda_stream_wait_event(stream_, evicted_, err))
        return false;
    uint32_t swapped = 0;
    if (!cuda_copy_h2d_async(slot_table_, table_.data(), table_.size() * sizeof(uint8_t*), stream_, err) ||
        !ops::moe_build_routing_plan_m5(routes_, route_w_, slot_table_, n, m.top_k, m.num_experts, routing_, unique_,
                                        off_, count_, pair_tok_, pair_w_, num_unique_, stream_, err))
        return false;
    for (uint32_t begin = 0; begin < used;) {
        uint32_t end = begin, miss = 0;
        while (end < used) {
            auto id = base + ids_[end];
            if (missing_[end]) {
                if (miss == m.top_k)
                    break;
                cold_[miss++] = id;
            }
            end++;
        }
        // A direct read must not overwrite pinned data still being copied.
        if (miss && io_base_ && begin && !cuda_stream_sync(stream_, err))
            return false;
        if (miss && !(admit ? run_swaps(swapped, swapped + miss, stream_, err) : stage_slots(miss, stream_, err)))
            return false;
        swapped += miss;
        if (!gpu::mxfp4_experts_batch_grouped(unique_ + begin, off_ + begin, count_ + begin, end - begin, pair_tok_,
                                              pair_w_, latent_, experts_, gpu_, n, pairs, layout_,
                                              cfg_.squared_relu_tanh_clamp_scale, stream_, err,
                                              gpu::MxFp4Path::PortableW4A16, begin == 0))
            return false;
        begin = end;
    }
    return true;
}

bool Mistral5Engine::prefill(std::span<const int32_t> ids, std::string& err) {
    if (ids.empty() || ids.size() > max_ctx()) {
        err = "empty or oversized prompt";
        return false;
    }
    if (!reset(err))
        return false;
    while (!ids.empty()) {
        auto n = std::min<size_t>(chunk_, ids.size());
        if (!run(ids.first(n), n == ids.size(), err))
            return false;
        ids = ids.subspan(n);
    }
    return cuda_stream_sync(stream_, err);
}

bool Mistral5Engine::prefill_cached(const std::vector<int32_t>& ids, uint32_t& cached, std::string& err, uint32_t,
                                    const std::vector<uint32_t>&, CancelCheck cancel, bool* cancelled) {
    if (cancelled)
        *cancelled = false;
    cached = 0;
    if (ids.empty() || ids.size() > max_ctx()) {
        err = "empty or oversized prompt";
        return false;
    }
    // Recurrent state is reusable only at its live endpoint.
    if (history_.size() <= ids.size() && (history_.size() < ids.size() || logits_valid_) &&
        std::equal(history_.begin(), history_.end(), ids.begin()))
        cached = history_.size();
    else if (!reset(err))
        return false;
    auto remaining = std::span(ids).subspan(cached);
    while (!remaining.empty()) {
        if (cancel.is_cancelled()) {
            if (cancelled)
                *cancelled = true;
            err = "prefill cancelled";
            return false;
        }
        auto n = std::min<size_t>(chunk_, remaining.size());
        if (!run(remaining.first(n), n == remaining.size(), err))
            return false;
        remaining = remaining.subspan(n);
    }
    return cuda_stream_sync(stream_, err);
}
} // namespace extensa::models::mistral5
