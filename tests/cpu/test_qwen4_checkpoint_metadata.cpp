#include "../support/scoped_env.hpp"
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

#include "extensa/models/qwen4_moe/ops_gdn.hpp"
#include "extensa/ops/detail/fp16_scalar.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/decode_graph.hpp"
#include "extensa/models/qwen4_moe/spec_tree.hpp"
#include <limits>
#endif
#ifdef EXTENSA_MODEL_QWEN4_MOE
void test_real_qwen4_metadata_and_tokenizer() {
    std::string model_dir;
    if (const char* env_dir = std::getenv("EXTENSA_TEST_MODEL_DIR"); env_dir && env_dir[0] != '\0') {
        model_dir = env_dir;
    } else if (const char* home = extensa::compat::user_home_dir(); home && home[0] != '\0') {
        model_dir = std::string(home) + "/.local/share/models/qwen4-35b-a3b-nvfp4";
    }
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/tiktoken.model")) {
        std::printf("[SKIP] real Qwen4 model tests (set EXTENSA_TEST_MODEL_DIR to enable)\n");
        return;
    }

    std::string err;
    extensa::models::qwen4_moe::Qwen4Config cfg;
    EXTENSA_ASSERT_MSG(extensa::models::qwen4_moe::load_config(model_dir, cfg, err), err.c_str());
    std::string mismatch;
    EXTENSA_ASSERT_MSG(cfg.matches_a3b_shape(mismatch), mismatch.c_str());

    // Exact 36-token golden parity check against README-tokenizer.md (lines 50-86)!
    extensa::tokenizer::Qwen4Tokenizer tok;
    EXTENSA_ASSERT_MSG(tok.load(model_dir, err), err.c_str());
    EXTENSA_ASSERT(tok.vocab_size() == 248320);

    const std::vector<extensa::tokenizer::ChatMessage> msgs = {
        {"user", "Write a Python function to merge two sorted linked lists. <think>", ""},
    };
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = "high";
    opts.add_generation_prompt = true;
    const auto got = tok.encode_chat(msgs, opts);

    const std::vector<int32_t> expected = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
        248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140,
        13, 361, 26003, 29, 248046, 198,
        248045, 74455, 198, 248068,
    };

    if (got != expected) {
        std::fprintf(stderr, "Tokenizer golden mismatch! got %zu vs expected %zu\n", got.size(), expected.size());
        for (size_t i = 0; i < std::max(got.size(), expected.size()); ++i) {
            const int32_t g = i < got.size() ? got[i] : -1;
            const int32_t e = i < expected.size() ? expected[i] : -1;
            if (g != e) {
                std::fprintf(stderr, "  idx %zu: got %d ('%s') != expected %d ('%s')\n",
                             i, g, tok.decode_token(g).c_str(), e, tok.decode_token(e).c_str());
            }
        }
        EXTENSA_ASSERT_MSG(false, "tokenizer golden parity failed");
    }
    std::printf("[PASS] tokenizer_golden_qwen4 (36/36 exact IDs including <think> anti-injection)\n");

    // Verify idle <think>-strip suffix matches real 248K Qwen4 Turn-2 prefix token-for-token (text + tool calls)
    {
        using namespace extensa::tokenizer;
        ChatMessage a1;
        a1.role = "assistant";
        a1.content = "\n\nHere is the merged list function:\n```python\ndef merge(a, b): return sorted(a + b)\n```\n";
        const auto suf1 = tok.encode_qwen4_stripped_assistant_suffix(a1);
        EXTENSA_ASSERT(!suf1.empty() && suf1.front() == tok.special_id("</think>"));
        std::vector<int32_t> comp1 = got;
        comp1.insert(comp1.end(), suf1.begin(), suf1.end());
        auto turn2_msgs = msgs;
        turn2_msgs.push_back(a1);
        turn2_msgs.push_back({"user", "Add type hints.", ""});
        const auto turn2_ids = tok.encode_chat(turn2_msgs, opts);
        EXTENSA_ASSERT(turn2_ids.size() > comp1.size());
        EXTENSA_ASSERT(std::equal(comp1.begin(), comp1.end(), turn2_ids.begin()));

        ChatMessage a_tool;
        a_tool.role = "assistant";
        a_tool.content = "\n";
        ToolCall tc;
        tc.name = "edit_file";
        tc.args = {{"path", "src/main.cpp"}, {"line", "42"}};
        a_tool.tool_calls.push_back(tc);
        const auto suf2 = tok.encode_qwen4_stripped_assistant_suffix(a_tool);
        std::vector<int32_t> comp2 = got;
        comp2.insert(comp2.end(), suf2.begin(), suf2.end());
        auto turn2_tool_msgs = msgs;
        turn2_tool_msgs.push_back(a_tool);
        ChatMessage tr;
        tr.role = "tool";
        tr.content = "applied";
        turn2_tool_msgs.push_back(tr);
        const auto turn2_tool_ids = tok.encode_chat(turn2_tool_msgs, opts);
        EXTENSA_ASSERT(turn2_tool_ids.size() > comp2.size());
        EXTENSA_ASSERT(std::equal(comp2.begin(), comp2.end(), turn2_tool_ids.begin()));
        std::printf("[PASS] tokenizer_qwen4_idle_compact_turn2_parity (real 248K text + tool_calls exact)\n");
    }

    // Verify SafeTensorsArchive reads all 11 shards & IoUringStore matches pread byte-for-byte
    extensa::SafeTensorsArchive ar;
    EXTENSA_ASSERT_MSG(ar.open(model_dir, err), err.c_str());
    EXTENSA_ASSERT(ar.shards().size() == 11);

    const auto* t0 = ar.find("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight");
    EXTENSA_ASSERT(t0 != nullptr);
    uint8_t ref_row[128]{};
    uint8_t uring_row[128]{};
    extensa::TensorInfo sub = *t0;
    sub.file_offset += 12345ull * 128;
    sub.nbytes = 128;
    EXTENSA_ASSERT_MSG(ar.read_tensor(sub, ref_row, err), err.c_str());

    extensa::IoUringStore io;
    EXTENSA_ASSERT_MSG(io.init({ar.shards()[t0->shard_index].path}, 32, /*use_direct_io=*/true, err), err.c_str());
    extensa::IoReadReq req{0, sub.file_offset, 128, uring_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&req, 1, err), err.c_str());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, uring_row, 128) == 0, "io_uring O_DIRECT bytes != pread");
    // Also verify O_DIRECT pread() fallback parity on the real NVMe shard
    uint8_t fallback_row[128]{};
    io.set_timeout_ms(0);
    extensa::IoReadReq fb_req{0, sub.file_offset, 128, fallback_row};
    EXTENSA_ASSERT_MSG(io.read_batch(&fb_req, 1, err), err.c_str());
    EXTENSA_ASSERT(io.used_pread_fallback());
    EXTENSA_ASSERT_MSG(std::memcmp(ref_row, fallback_row, 128) == 0, "io_uring O_DIRECT pread fallback bytes != pread");
    std::printf("[PASS] safetensors_11_shards + io_uring_o_direct_parity (O_DIRECT=%s, fallback=OK)\n",
                io.direct_io() ? "ON" : "OFF");
}

#endif  // EXTENSA_MODEL_QWEN4_MOE
