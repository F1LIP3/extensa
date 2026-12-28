#pragma once

#include "../src/models/qwen4_moe/expert_loader.hpp"

#ifndef _WIN32
namespace expert_loader_test {
using namespace extensa;
using namespace extensa::models::qwen4_moe;
using S = Qwen4A3BShape;

// Hold each source pointer until its end event is waited on. Reusing the buffer
// too early would copy the next layer's bytes into the previous destination.
struct Copy {
    void* dst{};
    const void* src{};
    uint64_t bytes{};
};
struct Stream {
    std::vector<Copy> queue;
    size_t completed{};
    bool fail_record{};
    size_t before_teardown{};
    unsigned buffers{}, events{};

    void drain(size_t through) {
        while (completed < through) {
            const auto& c = queue[completed++];
            std::memcpy(c.dst, c.src, c.bytes);
        }
    }
};
static Stream stream;
static const loader::Transfers transfers{
    [](void*& out, std::string&) { out = &stream; return true; },
    [](void*, std::string&) {
        stream.before_teardown = stream.completed;
        stream.drain(stream.queue.size());
        return true;
    },
    [](void*) { EXTENSA_ASSERT(stream.completed == stream.queue.size()); },
    [](void*& out, uint64_t bytes, std::string&, bool*) {
        out = new uint8_t[bytes];
        std::memset(out, 0xab, bytes);
        ++stream.buffers;
        return true;
    },
    [](void* p) {
        EXTENSA_ASSERT(stream.completed == stream.queue.size());
        delete[] static_cast<uint8_t*>(p);
        --stream.buffers;
    },
    [](void*& out, std::string&) { out = new size_t{}; ++stream.events; return true; },
    [](void* event, void*, std::string& err) {
        if (stream.fail_record && stream.queue.size() == 2) {
            err = "end event failed";
            return false;
        }
        *static_cast<size_t*>(event) = stream.queue.size();
        return true;
    },
    [](void* event, std::string&) { stream.drain(*static_cast<size_t*>(event)); return true; },
    [](void*, void*) { return 1.0f; },
    [](void* p) { delete static_cast<size_t*>(p); --stream.events; },
    [](void* dst, const void* src, uint64_t bytes, void*, std::string&) {
        stream.queue.push_back({dst, src, bytes});
        return true;
    },
};

static void run() {
    constexpr unsigned layers = 7, ranges = 12;
    std::vector<ShardMapping> shards(2);
    FILE* files[2]{std::tmpfile(), std::tmpfile()};
    std::vector<ExpertStoreCopyOp> ops;
    for (unsigned s = 0; s < 2; ++s) {
        EXTENSA_ASSERT(files[s]);
        shards[s].fd = fileno(files[s]);
        for (unsigned l = 0; l < layers; ++l) {
            for (unsigned j = s; j < ranges; j += 2) {
                EXTENSA_ASSERT(std::fputc(l * ranges + j, files[s]) != EOF);
            }
        }
        EXTENSA_ASSERT(std::fflush(files[s]) == 0);
        shards[s].file_size = layers * ranges / 2;
    }
    constexpr uint64_t stride = S::kExpertSlotBytes;
    for (unsigned l = 0; l < layers; ++l) {
        for (unsigned j = 0; j < ranges; ++j) {
            ops.push_back({j % 2, 1, (l * ranges + j) / 2, l * stride + j});
        }
    }
    std::vector<uint8_t> device(layers * stride);
    std::string err;
    const auto minimum = all_vram_host_release_min_slots(4);
    auto load = [&](uint32_t slots, bool fail_record = false) {
        stream = {};
        stream.fail_record = fail_record;
        err.clear();
        bool ok = loader::finish_deferred(direct_expert_load_allowed(false, false, slots, 4), 1,
            [&] { return loader::stream_experts(shards, ops, 1, device.data(), transfers, err); },
            [&] {
                EXTENSA_ASSERT(slots < minimum);
                std::memset(device.data(), 0x38, stride);
                std::memset(device.data() + S::kMetaOff, 0, sizeof(ExpertMeta));
                device[S::kUpScaleOff] = 1;  // subnormal
                return device.data();
            });
        EXTENSA_ASSERT(stream.buffers == 0 && stream.events == 0);
        return ok;
    };
    EXTENSA_ASSERT(load(minimum));
    EXTENSA_ASSERT(stream.before_teardown == layers);
    for (unsigned l = 0; l < layers; ++l) {
        const auto* slot = device.data() + l * stride;
        for (unsigned j = 0; j < ranges; ++j) EXTENSA_ASSERT(slot[j] == l * ranges + j);
        EXTENSA_ASSERT(slot[S::kMetaOff + offsetof(ExpertMeta, pad)] == 0);
        if (l >= 2) EXTENSA_ASSERT(stream.queue[l].src == stream.queue[l - 2].src);
    }
    EXTENSA_ASSERT(!load(minimum, true));
    EXTENSA_ASSERT(stream.completed == 2 && err == "end event failed");
    EXTENSA_ASSERT(stream.before_teardown == 0);
    // Valid header, truncated data on the last layer.
    ops.back().src_off = shards[1].file_size;
    ++shards[1].file_size;
    EXTENSA_ASSERT(!load(minimum));
    EXTENSA_ASSERT(stream.completed == layers - 1 && err.find("unexpected EOF") != std::string::npos);
    for (auto* f : files) std::fclose(f);

    EXTENSA_ASSERT(load(minimum - 1));
    EXTENSA_ASSERT(stream.queue.empty());
    uint32_t flags;
    std::memcpy(&flags, device.data() + S::kMetaOff + offsetof(ExpertMeta, pad), sizeof(flags));
    EXTENSA_ASSERT(flags == (extensa::ops::kExpertScaleFlagsMagic | extensa::ops::kExpertScaleFastGate |
                             extensa::ops::kExpertScaleFastDown));
}
}  // namespace expert_loader_test
#endif
