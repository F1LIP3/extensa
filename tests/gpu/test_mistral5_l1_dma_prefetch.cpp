#include "extensa/core/assert.hpp"
#include "extensa/models/mistral5/engine.hpp"

#include <array>
#include <cstring>

namespace extensa::models::mistral5 {

struct L1DmaTest {
    using Policy = Mistral5Engine::L1Dma;
    static_assert(Policy::eligible(true, false, false));
    static_assert(!Policy::eligible(false, false, false));
    static_assert(!Policy::eligible(true, true, false));
    static_assert(!Policy::eligible(true, false, true));

    // Two verify rows with a two-slot FIFO. Even a match in the second wave
    // must use the prefetched bytes and leave the same victim/host mapping.
    static void run(uint32_t used) {
        Mistral5Engine e;
        std::string err;
        constexpr uint32_t bytes = 4096, k = 2, experts = 8;
        e.cfg_.num_moe_layers = 2;
        e.cfg_.moe.num_experts = experts;
        e.cfg_.moe.top_k = k;
        e.layout_.slot_bytes = bytes;
        e.lru_ = e.dma_ = e.gpu_route_ = true;
        auto& p = e.l1_;
        p.budget = 2;
        p.next_block = {1, UINT32_MAX};
        EXTENSA_ASSERT_MSG(e.host_.init(10 * bytes, false, err) && e.host_.is_pinned() &&
                           e.cache_.init(12 * bytes + 16 * sizeof(uint8_t*), err) &&
                           e.mailbox_.init(2, ops::kRouteMailboxWords + 4, 2, err) &&
                           cuda_stream_create(e.stream_, err) &&
                           cuda_stream_create(e.copy_stream_, err) && cuda_stream_create(e.evict_stream_, err) &&
                           cuda_event_create_disable_timing(e.copied_, err) &&
                           cuda_event_create_disable_timing(e.evicted_, err), err.c_str());
        e.slots_.resize(16);
        e.cold_index_.resize(16);
        e.cold_.resize(4);
        e.lru_policy_.reset(16, 8);
        auto slot = [&] { return static_cast<uint8_t*>(e.cache_.alloc(bytes, 1)); };
        for (uint32_t j = 0; j < experts; ++j) {
            auto* dst = slot();
            e.slots_[j] = dst;
            e.lru_policy_.insert_mru(j);
            auto* src = e.host_.host_base() + j * bytes;
            std::memset(src, j, bytes);
            EXTENSA_ASSERT_MSG(cuda_copy_h2d(dst, src, bytes, err), err.c_str());
            std::memset(src, experts + j, bytes);
            e.cold_index_[experts + j] = j;
        }
        e.spare_vram_ = {slot(), slot()};
        e.spare_host_ = {8, 9};
        p.buffers[0] = slot();
        p.buffers[1] = slot();
        e.dev_slots_ = static_cast<const uint8_t**>(e.cache_.alloc(sizeof(uint8_t*) * 16));
        auto post = [&](uint32_t layer, std::array<uint32_t, 4> ids) {
            auto* mail = e.mailbox_.host_slot(layer);
            std::copy(ids.begin(), ids.end(), mail + 1);
            mail[0] = 1;
            e.mailbox_.push_route(layer, 2);
            EXTENSA_ASSERT_MSG(e.serve_routes(0, true, err), err.c_str());
        };

        // Duplicate first choice in both rows, then a different second choice.
        const std::array<uint32_t, 4> picks{0, 1, 0, 7};
        std::copy(picks.begin(), picks.end(), e.mailbox_.host_slot(0) + ops::kRouteMailboxWords);
        // A posted next route takes priority even when predictions are cold.
        auto* next = e.mailbox_.host_slot(1);
        next[0] = 1;
        e.mailbox_.push_route(1, 2);
        EXTENSA_ASSERT_MSG(e.prefetch_next(0, 2, err), err.c_str());
        EXTENSA_ASSERT(p.count == 0 && p.issued == 0 && next[0] && e.mailbox_.has_pending());
        kit::GpuRouteMailbox::QueuedRoute route{};
        const uint32_t* payload = nullptr;
        EXTENSA_ASSERT(e.mailbox_.poll_next(false, route, payload, err) == 1 && route.layer == 1);
        e.mailbox_.maybe_compact_queue();
        post(0, {6, 7, 6, 7});
        EXTENSA_ASSERT(p.count == 2 && p.issued == 2 && p.ids[0] == 8 && p.ids[1] == 9);
        EXTENSA_ASSERT(!e.slots_[8] && !e.slots_[9] && e.lru_policy_.peek_lru() == 0);
        const std::array<uint32_t, 4> demand{2, 3, used >= 1 ? 1u : 4u, used == 2 ? 0u : 5u};
        const auto staged = p.buffers;
        post(1, demand);
        EXTENSA_ASSERT(p.count == 0 && p.hits == used && p.issued == 2);
        EXTENSA_ASSERT(e.stats_.decode_expert_misses == 4 && e.stats_.decode_expert_hits == 4);
        EXTENSA_ASSERT_MSG(cuda_stream_sync(e.copy_stream_, err) && cuda_stream_sync(e.evict_stream_, err),
                           err.c_str());
        std::vector<uint32_t> order;
        e.lru_policy_.dump_lru_order(order);
        EXTENSA_ASSERT(order.size() == 8 && order.front() == 4);
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t id = experts + demand[j];
            EXTENSA_ASSERT(order[4 + j] == id && e.victims_[j] == j && !e.slots_[j]);
            EXTENSA_ASSERT((e.swaps_[j].src == nullptr) == (demand[j] < 2));
            if (demand[j] < 2)
                EXTENSA_ASSERT(e.slots_[id] == staged[demand[j]]);
            std::array<uint8_t, bytes> actual{};
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(actual.data(), e.slots_[id], bytes, err), err.c_str());
            for (auto v : actual)
                EXTENSA_ASSERT(v == id);
            auto* victim = e.host_.host_base() + bytes * e.cold_index_[j];
            for (uint32_t i = 0; i < bytes; ++i)
                EXTENSA_ASSERT(victim[i] == j);
        }
        // Refill discarded/recycled buffers with different experts.
        const std::array<uint32_t, 4> again{6, 7, 6, 7};
        std::copy(again.begin(), again.end(), e.mailbox_.host_slot(0) + ops::kRouteMailboxWords);
        post(0, again);
        post(1, again);
        EXTENSA_ASSERT(p.hits == used + 2 && p.issued == 4 && p.count == 0);
        EXTENSA_ASSERT_MSG(cuda_stream_sync(e.copy_stream_, err), err.c_str());
        for (uint32_t id : {14u, 15u}) {
            uint8_t value{};
            EXTENSA_ASSERT_MSG(cuda_copy_d2h(&value, e.slots_[id], 1, err), err.c_str());
            EXTENSA_ASSERT(value == id);
        }
        // The very same predictions now hit VRAM and must cost zero DMA.
        post(0, again);
        EXTENSA_ASSERT(p.count == 0 && p.issued == 4);
        post(1, again);
        EXTENSA_ASSERT(p.hits == used + 2 && p.issued == 4);

        // A stale matching prediction must not suppress a prefill upload.
        e.swaps_.clear();
        p.count = 1;
        p.ids[0] = 0;
        e.plan_swap(0);
        EXTENSA_ASSERT(!p.count && p.hits == used + 2 && e.swaps_[0].src);
        EXTENSA_ASSERT_MSG(e.run_swaps(0, 1, e.stream_, err) && cuda_stream_sync(e.stream_, err), err.c_str());
        uint8_t restored = 255;
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(&restored, e.slots_[0], 1, err), err.c_str());
        EXTENSA_ASSERT(restored == 0);
    }
};

} // namespace extensa::models::mistral5

void test_mistral5_l1_dma_prefetch() {
    for (uint32_t used : {0u, 1u, 2u})
        extensa::models::mistral5::L1DmaTest::run(used);
}
