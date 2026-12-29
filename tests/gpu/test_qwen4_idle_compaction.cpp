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

#include "extensa/ops/tensor_views.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_idle_think_compact_gpu() {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;
    using namespace extensa::server;

    std::string err;
    Qwen4Weights synth_w;
    constexpr uint32_t kTestSlots = 64u;
    EXTENSA_ASSERT_MSG(
        synth_w.expert_cache_vram.init(static_cast<uint64_t>(kTestSlots) * synth_w.expert_layout.slot_bytes, err),
        err.c_str());
    synth_w.expert_cache_slots = kTestSlots;
    synth_w.q4_kv = false;

    Qwen4Engine eng;
    EXTENSA_ASSERT_MSG(eng.init(&synth_w, 4096u, err, nullptr, 64, 1, /*q4_kv=*/false), err.c_str());
    ServeEngine se = bind_serve_engine(&eng);
    EXTENSA_ASSERT(se.supports_idle_compact());

    bool dirty = true;
    // 1. Pre-cancelled check returns Preempted without mutating or dirtying CUDA state.
    CancelCheck always_cancel{[](void*) { return true; }, nullptr};
    EXTENSA_ASSERT(se.compact_prefix({1, 2, 3}, {4, 5}, always_cancel, dirty, err) == CompactPrefixStatus::Preempted);
    EXTENSA_ASSERT(!dirty && eng.current_pos() == 0);

    // 2. Empty inputs, ctx overflow, and missing base checkpoint all return Skipped cleanly.
    EXTENSA_ASSERT(se.compact_prefix({}, {4, 5}, {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    EXTENSA_ASSERT(se.compact_prefix({1, 2, 3}, {}, {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    std::vector<int32_t> too_big(4090u, 7);
    EXTENSA_ASSERT(se.compact_prefix(too_big, std::vector<int32_t>(16u, 8), {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    EXTENSA_ASSERT(se.compact_prefix({10, 20, 30, 40}, {50, 60}, {}, dirty, err) == CompactPrefixStatus::Skipped && !dirty);
    EXTENSA_ASSERT(eng.current_pos() == 0 && cuda_is_healthy());
    EXTENSA_ASSERT_MSG(eng.reset(err), err.c_str());
    std::printf("[PASS] idle_think_compact_gpu (Qwen4Engine CUDA binding, pre-cancel, guard invariants OK)\n");
}
#endif
