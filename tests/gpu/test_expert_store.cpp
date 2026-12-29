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

#include "extensa/core/detail/cache_paths.hpp"
#include "../support/scoped_env.hpp"
#include "../support/temp_dir.hpp"

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#ifndef _WIN32
#include <sys/stat.h>
#endif

using extensa::tests::ScopedEnv;
using extensa::tests::TempDir;

void test_expert_store_file_backed_arena() {
#ifdef _WIN32
    using namespace extensa;
    ExpertStoreMode mode = ExpertStoreMode::Ram;
    EXTENSA_ASSERT(parse_expert_store_mode("mmap", mode) && mode == ExpertStoreMode::Mmap);
    EXTENSA_ASSERT(parse_expert_store_mode("ram", mode) && mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!parse_expert_store_mode("auto", mode));
    ExpertStoreOptions opts;
    std::string err;
    EXTENSA_ASSERT(resolve_expert_store_options("ram", "", opts, err) && opts.mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!resolve_expert_store_options("mmap", "", opts, err) && !err.empty());
    PinnedArena empty_pa;
    empty_pa.advise_willneed(0, 4096);
    empty_pa.advise_willneed(UINT64_MAX, UINT64_MAX);
    std::printf("[PASS] expert_store_file_backed_arena (Windows option guard verified; mmap is Linux-only)\n");
#else
    using namespace extensa;
    namespace fs = std::filesystem;
    std::string err;

    const TempDir temp("extensa-expert-store-test");
    const auto& dir = temp.path();

    // Two "shards" of pseudo-random bytes; each slot gathers unaligned ranges from both and keeps a zero tail.
    const uint64_t shard_bytes[2] = {3ull << 20, 2ull << 20};
    std::vector<std::vector<uint8_t>> shard_data(2);
    ExpertStoreSpec spec;
    uint64_t rng = 0x243F6A8885A308D3ull;
    auto next = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return rng;
    };
    for (int s = 0; s < 2; ++s) {
        shard_data[s].resize(shard_bytes[s]);
        for (auto& b : shard_data[s]) b = static_cast<uint8_t>(next());
        const fs::path p = dir / ("model-0000" + std::to_string(s + 1) + "-of-00002.safetensors");
        FILE* f = std::fopen(p.string().c_str(), "wb");
        EXTENSA_ASSERT(f != nullptr);
        EXTENSA_ASSERT(std::fwrite(shard_data[s].data(), 1, shard_data[s].size(), f) == shard_data[s].size());
        std::fclose(f);
        spec.shard_paths.push_back(p.string());
    }
    spec.slot_bytes = 3u * 4096u;
    spec.num_slots = 40;  // > one 32-slot build group, last group partial
    spec.layout_version = 1;
    std::vector<uint8_t> ref(spec.payload_bytes(), 0);
    for (uint64_t slot = 0; slot < spec.num_slots; ++slot) {
        const uint64_t base = slot * spec.slot_bytes;
        const ExpertStoreCopyOp slot_ops[3] = {
            {0u, 4096u, ((next() % (shard_bytes[0] - 8192u)) & ~63ull) | 8u, base},
            {1u, 5000u, (next() % (shard_bytes[1] - 8192u)) | 16u, base + 4096u},
            {static_cast<uint32_t>(slot & 1u), 4u, next() % 4096u, base + 9096u},
        };
        for (const auto& op : slot_ops) {
            spec.ops.push_back(op);
            std::memcpy(ref.data() + op.dst_off, shard_data[op.shard].data() + op.src_off, op.nbytes);
        }
    }

    uint64_t fp = 0;
    EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp, err), err.c_str());
    const std::string store = (dir / ".extensa-expert-store.bin").string();
    EXTENSA_ASSERT(expert_store_default_path(dir.string(), fp) == store);
    std::string why;
    EXTENSA_ASSERT(!expert_store_is_valid(store, spec, fp, why));

    // A partial file left by a dead build process is cleaned up; a valid store appears only after rename().
    const std::string stale = store + ".tmp.999999999";
    { FILE* f = std::fopen(stale.c_str(), "wb"); EXTENSA_ASSERT(f != nullptr); std::fclose(f); }
    EXTENSA_ASSERT_MSG(expert_store_build(store, spec, fp, 3, err), err.c_str());
    EXTENSA_ASSERT(!fs::exists(stale));
    for (const auto& ent : fs::directory_iterator(dir)) {
        EXTENSA_ASSERT(ent.path().filename().string().find(".tmp.") == std::string::npos);
    }
    EXTENSA_ASSERT(fs::file_size(store) == kExpertStoreHeaderBytes + spec.payload_bytes());
    EXTENSA_ASSERT_MSG(expert_store_is_valid(store, spec, fp, why), why.c_str());

    // Mapped view is byte-identical to the in-RAM packing (copy ops + zero tail) and usable as an H2D source.
    {
        // Uninitialized & RAM-backed arenas: advise_willneed must be a safe no-op for any offset/length.
        PinnedArena empty_pa;
        empty_pa.advise_willneed(0, 4096);
        empty_pa.advise_willneed(UINT64_MAX, UINT64_MAX);
        PinnedArena ram_pa;
        EXTENSA_ASSERT_MSG(ram_pa.init(spec.slot_bytes, /*gpu_mapped=*/false, err), err.c_str());
        EXTENSA_ASSERT(!ram_pa.is_file_backed());
        ram_pa.advise_willneed(0, spec.slot_bytes);
        ram_pa.advise_willneed(spec.slot_bytes, UINT64_MAX);
        ram_pa.release();

        PinnedArena pa;
        EXTENSA_ASSERT_MSG(pa.init_file_backed(store, kExpertStoreHeaderBytes, spec.payload_bytes(), MapAdvice::Random, err),
                           err.c_str());
        EXTENSA_ASSERT(pa.is_file_backed() && !pa.is_pinned() && pa.dev_base() == nullptr);
        // Bounds, alignment, and clamping safety for advise_willneed (including decode-style scattered slot prefetches).
        pa.advise_willneed(0, 0);
        pa.advise_willneed(spec.payload_bytes(), 4096);
        pa.advise_willneed(UINT64_MAX, 4096);
        pa.advise_willneed(137, spec.slot_bytes);
        pa.advise_willneed(spec.payload_bytes() - 1024, UINT64_MAX);
        pa.advise_willneed((spec.num_slots - 1) * spec.slot_bytes, spec.slot_bytes * 2);
        for (uint64_t s = 0; s < spec.num_slots; s += 3) {
            pa.advise_willneed(s * spec.slot_bytes, spec.slot_bytes);
        }
        EXTENSA_ASSERT(std::memcmp(pa.host_base(), ref.data(), ref.size()) == 0);
        VramArena va;
        EXTENSA_ASSERT_MSG(va.init(spec.slot_bytes, err), err.c_str());
        const uint8_t* last = pa.host_base() + (spec.num_slots - 1) * spec.slot_bytes;
        EXTENSA_ASSERT_MSG(cuda_copy_h2d(va.base(), last, spec.slot_bytes, err), err.c_str());
        std::vector<uint8_t> back(spec.slot_bytes);
        EXTENSA_ASSERT_MSG(cuda_copy_d2h(back.data(), va.base(), spec.slot_bytes, err), err.c_str());
        EXTENSA_ASSERT(std::memcmp(back.data(), ref.data() + (spec.num_slots - 1) * spec.slot_bytes, back.size()) == 0);
        pa.release();
        EXTENSA_ASSERT(!pa.is_file_backed() && pa.host_base() == nullptr);
        pa.advise_willneed(0, spec.slot_bytes);
    }

    // Changed model files (mtime) invalidate the store; corrupted content fails the spot-check.
    {
        uint64_t fp2 = 0;
        fs::last_write_time(spec.shard_paths[0], fs::last_write_time(spec.shard_paths[0]) + std::chrono::hours(1));
        EXTENSA_ASSERT_MSG(expert_store_fingerprint(spec, fp2, err), err.c_str());
        EXTENSA_ASSERT(fp2 != fp && !expert_store_is_valid(store, spec, fp2, why));
        FILE* f = std::fopen(store.c_str(), "r+b");
        EXTENSA_ASSERT(f != nullptr);
        std::fseek(f, static_cast<long>(kExpertStoreHeaderBytes + spec.ops[0].dst_off), SEEK_SET);
        const uint8_t flipped = static_cast<uint8_t>(~ref[spec.ops[0].dst_off]);
        std::fwrite(&flipped, 1, 1, f);
        std::fclose(f);
        EXTENSA_ASSERT(!expert_store_is_valid(store, spec, fp, why));
        ExpertStoreSpec empty_spec;
        EXTENSA_ASSERT(!expert_store_is_valid(store, empty_spec, fp, why));
    }

    ExpertStoreMode mode = ExpertStoreMode::Ram;
    EXTENSA_ASSERT(parse_expert_store_mode("mmap", mode) && mode == ExpertStoreMode::Mmap);
    EXTENSA_ASSERT(parse_expert_store_mode("ram", mode) && mode == ExpertStoreMode::Ram);
    EXTENSA_ASSERT(!parse_expert_store_mode("auto", mode));
    ExpertStoreOptions opts;
    EXTENSA_ASSERT(resolve_expert_store_options("mmap", "/tmp/x.bin", opts, err));
    EXTENSA_ASSERT(opts.mode == ExpertStoreMode::Mmap && opts.path == "/tmp/x.bin");
    EXTENSA_ASSERT(!resolve_expert_store_options("bogus", "", opts, err));

    std::printf("[PASS] expert_store_file_backed_arena (%llu slots, build/validate/map/H2D parity)\n",
                static_cast<unsigned long long>(spec.num_slots));
#endif
}
