#include "extensa/core/win_compat.hpp"
#include "../support/quant_helpers.hpp"
#include "extensa/core/assert.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/io_uring_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/server/anthropic_protocol.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/server/stop_filter.hpp"
#include "extensa/server/tool_calling.hpp"
#include "extensa/server/tool_choice.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/ops/cpu_nvfp4.hpp"
#include "extensa/ops/vk_igpu_nvfp4.hpp"
#include "extensa/ops/fp8_pack.hpp"
#include "extensa/ops/gemm.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/ops/philox.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/lora.hpp"
#include "extensa/models/qwen4_moe/ops.hpp"
#include "extensa/models/qwen4_moe/ops_spec_fold.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/vision_npu.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"
#include "extensa/models/qwen4_moe/detail/vision_npu_probe.hpp"

#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_lora_partial_cpu() {
    using namespace extensa::models::qwen4_moe;
    const extensa::tests::TempDir temp("extensa-partial-lora");
    const auto& dir = temp.path();
    std::ofstream(dir / "adapter_config.json") << R"({"peft_type":"LORA","r":1,"lora_alpha":1})";
    const std::string header = R"({
        "model.layers.0.mlp.experts.base_layer.lora_A.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[0,8]},
        "model.layers.0.mlp.experts.base_layer.lora_B.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[8,16]},
        "model.layers.0.mlp.shared_expert.up_proj.lora_A.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[16,20]},
        "model.layers.0.mlp.shared_expert.up_proj.lora_B.weight":{"dtype":"F32","shape":[1,1],"data_offsets":[20,24]}
    })";
    {
        std::ofstream out(dir / "adapter_model.safetensors", std::ios::binary);
        const uint64_t len = header.size();
        const float values[] = {1, 1, 1, 1, 1, 1};
        out.write(reinterpret_cast<const char*>(&len), sizeof(len));
        out.write(header.data(), header.size());
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
    }
    LoraAdapter adapter;
    std::string err;
    EXTENSA_ASSERT(!adapter.load(dir.string(), 1, err) && err.find("rank mismatch") != std::string::npos);
    err.clear();
    EXTENSA_ASSERT_MSG(adapter.load(dir.string(), 1, err, true), err.c_str());
    EXTENSA_ASSERT(adapter.pair_count() == 1 && !adapter.verify_all_applied(err));
    err.clear();
    uint16_t weight = 0;
    EXTENSA_ASSERT(adapter.maybe_merge_cpu(&weight, "model.layers.0.mlp.shared_expert.up_proj.weight", 1, 1, err));
    EXTENSA_ASSERT(weight == 0x3f80 && adapter.verify_all_applied(err));
    adapter.close();
    std::printf("[PASS] strict and partial routed-expert LoRA loading and shared-expert CPU merge\n");
}

void test_decode_abort_and_restore() {
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;
    const std::vector<int32_t> prompt(16, 1), generated{2, 3, 4, 5};
    auto live = prompt;
    live.insert(live.end(), generated.begin(), generated.end() - 1);
    ServeEngine engine;
    engine.ctx = &live;
    engine.salvage_fn = [](void* ctx, const auto& ids, const auto& output, std::string&) {
        return matches_decode_history(*static_cast<const std::vector<int32_t>*>(ctx), ids, output);
    };
    std::string err;
    GenerationStatus result;
    result.cancel_decode(engine, true, prompt, generated, err);
    EXTENSA_ASSERT(!is_result_dirty(result) && !result.client_alive);
    EXTENSA_ASSERT(live.size() > prompt.size() + 2 && live.back() == 4);
    EXTENSA_ASSERT(!should_auto_park(live.size(), result.decode_salvaged));
    EXTENSA_ASSERT(should_auto_park(live.size(), false));

    result.cancel_decode(engine, false, prompt, generated, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    live.back() = 9;
    result.cancel_decode(engine, true, prompt, generated, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    live.back() = 4;
    engine.is_cuda_healthy_fn = [](const void*) { return false; };
    result.cancel_decode(engine, true, prompt, generated, err);
    EXTENSA_ASSERT(is_result_dirty(result));
    result = {};
    result.prefill_cancelled = true;
    EXTENSA_ASSERT(is_result_dirty(result));
    result = {};
    result.stop_reason = StopReasonKind::Error;
    EXTENSA_ASSERT(is_result_dirty(result));
    result = {};
    result.client_alive = false;
    result.stop_reason = StopReasonKind::Cancelled;  // failed send
    EXTENSA_ASSERT(is_result_dirty(result));

    DFlash2Drafter drafter;
    auto& sam = drafter.shadow_sam();
    sam.sync_tokens(generated.data(), generated.size(), [](int32_t) { return std::string("abandoned"); });
    EXTENSA_ASSERT(sam.indexed_tokens() == generated.size() && sam.canonical_bytes() > 0);
    EXTENSA_ASSERT(drafter.restore_ring_checkpoint({}, nullptr, err));
    EXTENSA_ASSERT(!sam.indexed_tokens() && !sam.raw_bytes() && !sam.canonical_bytes());
    sam.sync_tokens(prompt.data(), generated.size(), [](int32_t) { return std::string("x"); });
    EXTENSA_ASSERT(sam.raw_bytes() == generated.size());
    std::puts("Decode abort and ShadowViewSam restore tests passed");
}

void test_npu_probe_cpu() {
    using extensa::models::qwen4_moe::detail::probe_npu_name;
    struct FakeCore {
        const char* name;
        const char* ids;
        mutable int calls = 0;
        int name_status = 0;
        int ids_status = 0;
    };
    static int releases;
    auto get = +[](const FakeCore* core, const char* device, const char* key, char** out) {
        EXTENSA_ASSERT(std::strcmp(device, "NPU") == 0);
        const bool first = core->calls++ == 0;
        EXTENSA_ASSERT(std::strcmp(key, first ? "FULL_DEVICE_NAME" : "AVAILABLE_DEVICES") == 0);
        if (const char* text = first ? core->name : core->ids) {
            const auto size = std::strlen(text) + 1;
            *out = new char[size];
            std::memcpy(*out, text, size);
        }
        return first ? core->name_status : core->ids_status;
    };
    auto release = +[](const char* text) {
        delete[] text;
        ++releases;
    };
    auto check = [&](FakeCore core, const char* expected, int calls, int frees) {
        releases = 0;
        EXTENSA_ASSERT(probe_npu_name(&core, get, release) == expected);
        EXTENSA_ASSERT(core.calls == calls && releases == frees);
    };
    check({"Example NPU", nullptr}, "Example NPU", 1, 1);
    check({nullptr, "0"}, "Intel NPU", 2, 1);
    check({"", "0"}, "Intel NPU", 2, 2);
    check({"ignored", "0", 0, -1}, "Intel NPU", 2, 2);
    check({nullptr, nullptr}, "", 2, 0);
    check({" ", "[]"}, "", 2, 2);
    check({nullptr, "", 0, -1}, "", 2, 1);
    check({nullptr, "0 1", 0, -1}, "Intel NPU", 2, 1);
    check({nullptr, "ignored", 0, -1, -1}, "", 2, 1);
    FakeCore core{"unused", "unused"};
    EXTENSA_ASSERT(probe_npu_name(&core, decltype(get){}, release).empty());
    EXTENSA_ASSERT(probe_npu_name(&core, get, decltype(release){}).empty());
    EXTENSA_ASSERT(core.calls == 0);
    std::printf("[PASS] NPU-only probe, optional symbols and CUDA fallback selection\n");
}

void test_sleeping_weights() {
    using namespace extensa::models::qwen4_moe;
    SleepingWeights cache;
    constexpr uint64_t enough = SleepingWeights::kHeadroom;
    std::string err;
    Qwen4HostWeights source, restored;
    EXTENSA_ASSERT(source.pinned_experts.reserve_thp_host(4096, err));
    auto* bytes = source.pinned_experts.host_base();
    bytes[0] = 42;
    source.host_embed_tokens = {7, 9};
    source.expert_layout = ExpertSlotLayout::packed_sc6();
    source.expert_cpu_only = {1};
    source.sc6_outlier_count = 1;
    source.sc6_outlier_scales_.push_back(std::make_unique<uint8_t[]>(1));
    auto* scales = source.sc6_outlier_scales_[0].get();
    EXTENSA_ASSERT(!cache.retain(source, 1, enough - 1, true));
    EXTENSA_ASSERT(!cache.retain(source, 1, enough, false));
    EXTENSA_ASSERT(cache.retain(source, 1, enough, true));
    EXTENSA_ASSERT(!source.pinned_experts.host_base() && cache.present());
    EXTENSA_ASSERT(cache.take(restored, 1, enough, true));
    EXTENSA_ASSERT(!cache.present() && restored.pinned_experts.host_base() == bytes && bytes[0] == 42);
    EXTENSA_ASSERT(!restored.pinned_experts.dev_base() && !restored.pinned_experts.pinned_bytes());
    EXTENSA_ASSERT(restored.host_embed_tokens.at(1) == 9 && restored.expert_layout.sc6);
    EXTENSA_ASSERT(restored.expert_cpu_only.at(0) && restored.sc6_outlier_count == 1);
    EXTENSA_ASSERT(restored.sc6_outlier_scales_.at(0).get() == scales);
    EXTENSA_ASSERT(cache.retain(restored, 1, enough, true));
    EXTENSA_ASSERT(!cache.take(source, 2, enough, true) && !cache.present());
    for (int i = 0; i < 4; ++i) {
        EXTENSA_ASSERT(source.pinned_experts.reserve_thp_host(4096, err));
        EXTENSA_ASSERT(cache.retain(source, 1, enough, true));
        if (i == 0) cache.trim(enough - 1, true);
        if (i == 1) cache.trim(enough, false);
        if (i == 2) cache.clear();  // shutdown
        if (i == 3) EXTENSA_ASSERT(!cache.take(restored, 1, 0, true));
        EXTENSA_ASSERT(!cache.present());
    }
    std::printf("[PASS] sleeping weights ownership, fingerprint, pressure, fatal error and shutdown\n");
}
#endif
