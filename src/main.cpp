#include "extensa/cli_args.hpp"
#include "extensa/core/agent_setup.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/expert_store.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/memory.hpp"
#include "extensa/ops/gemv.hpp"
#include "extensa/core/radix_prefix_cache.hpp"
#include "extensa/core/safetensors.hpp"
#include "extensa/core/sampling.hpp"
#include "extensa/core/runtime_config.hpp"
#include "extensa/core/win_compat.hpp"
#include "extensa/server/engine_iface.hpp"
#include "extensa/server/http_server.hpp"
#include "extensa/server/json_grammar.hpp"
#include "extensa/tokenizer/tiktoken_bpe.hpp"

#include "core/cache_paths.hpp"
#ifdef EXTENSA_MODEL_QWEN4_MOE
#include "extensa/models/qwen4_moe/config.hpp"
#include "extensa/models/qwen4_moe/dflash2.hpp"
#include "extensa/models/qwen4_moe/engine.hpp"
#include "extensa/models/qwen4_moe/vision.hpp"
#include "extensa/models/qwen4_moe/weights.hpp"
#endif

#ifdef EXTENSA_MODEL_MISTRAL5
#include "extensa/models/mistral5/engine.hpp"
#endif

#include <cuda_runtime_api.h>
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#include <vector>
#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace extensa {
void print_doctor();
}

namespace {

bool load_api_key_file(const std::string& path, std::vector<std::string>& out_keys, std::string& err) {
    out_keys.clear();
#ifndef _WIN32
    struct stat st{};
    if (::stat(path.c_str(), &st) == 0 && (st.st_mode & 0077) != 0) {
        std::fprintf(stderr,
                     "[extensa] WARNING: api-key file '%s' has permissions %04o (group/other accessible); "
                     "recommend: chmod 600 %s\n",
                     path.c_str(), static_cast<unsigned>(st.st_mode & 0777), path.c_str());
    }
#endif
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        err = "cannot open api-key file: " + path;
        return false;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) ++start;
        std::string key = line.substr(start);
        extensa::server::secure_wipe_string(line);
        if (key.empty() || key[0] == '#') {
            extensa::server::secure_wipe_string(key);
            continue;
        }
        out_keys.push_back(std::move(key));
    }
    if (out_keys.empty()) {
        err = "api-key file is empty: " + path;
        return false;
    }
    return true;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE
bool sleep_retain_env_enabled() {
    return extensa::env::parse_env_bool("EXTENSA_SLEEP_RETAIN_RAM", true);
}

struct AsyncGpuWake {
    std::atomic<bool> done{false};
    bool ok{false};
    extensa::DeviceInfo dev{};
    std::string err;
    std::thread th;

    void start(int device_id = 0) {
        done.store(false, std::memory_order_relaxed);
        ok = false;
        err.clear();
        th = std::thread([this, device_id]() {
            ok = extensa::query_device_info(device_id, dev, err);
            done.store(true, std::memory_order_release);
        });
    }

    bool wait(extensa::DeviceInfo& out_dev, std::string& out_err) {
        if (th.joinable()) th.join();
        if (!ok) {
            out_err = err;
            return false;
        }
        out_dev = dev;
        return extensa::cuda_set_device(dev.device_id, out_err);
    }

    ~AsyncGpuWake() {
        if (th.joinable()) th.join();
    }
};

void prefetch_dflash_async(const std::string& dflash_dir) {
#ifndef _WIN32
    if (dflash_dir.empty()) return;
    const std::string p = dflash_dir + "/model.safetensors";
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) {
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
        ::close(fd);
    }
#else
    (void) dflash_dir;
#endif
}

#endif

int cmd_tokenize(const std::string& model_dir, const std::string& prompt, const std::string& effort) {
    extensa::tokenizer::TiktokenTokenizer tok;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    std::vector<extensa::tokenizer::ChatMessage> msgs = {{"user", prompt, ""}};
    extensa::tokenizer::ChatOptions opts;
    opts.reasoning_effort = effort;
    const auto ids = tok.encode_chat(msgs, opts);

    std::printf("Loaded %u tokens (%s) in %.1f ms. Encoded %zu tokens:\n",
                tok.vocab_size(), tok.kind() == extensa::tokenizer::TokenizerKind::MistralTekken ? "tekken" : "qwen4",
                load_ms, ids.size());
    for (int32_t id : ids) {
        const std::string piece = tok.decode_token(id);
        std::printf("%6d  '", id);
        for (unsigned char c : piece) {
            if (c == '\n') std::printf("\\n");
            else if (c == '\r') std::printf("\\r");
            else if (c == '\t') std::printf("\\t");
            else if (c < 0x20 || c >= 0x7F) std::printf("\\x%02x", c);
            else std::putchar(c);
        }
        std::printf("'\n");
    }
    return 0;
}

#ifdef EXTENSA_MODEL_QWEN4_MOE

int cmd_inspect_qwen4(const std::string& model_dir, uint32_t ctx_tokens, bool q4_kv) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    Qwen4Config cfg;
    if (!load_config(model_dir, cfg, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::string mismatch;
    if (!cfg.matches_a3b_shape(mismatch)) {
        std::fprintf(stderr, "error: shape mismatch: %s\n", mismatch.c_str());
        return 1;
    }

    SafeTensorsArchive ar;
    if (!ar.open(model_dir, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    std::printf("Model directory: %s\n", model_dir.c_str());
    std::printf("Architecture:    %s (%u layers: %u GDN + %u QSA, H=%u, E=%u top-%u, V=%u)\n",
                cfg.model_type.c_str(), cfg.num_hidden_layers,
                Qwen4A3BShape::kNumGdnLayers, Qwen4A3BShape::kNumQsaLayers,
                cfg.hidden_size, cfg.num_experts, cfg.num_experts_per_tok, cfg.vocab_size);
    std::printf("Safetensors:     %zu shards, %zu tensors, %.2f GiB total\n",
                ar.shards().size(), ar.tensors().size(),
                static_cast<double>(ar.total_tensor_bytes()) / (1024.0 * 1024.0 * 1024.0));
    VisionConfig vcfg;
    std::string verr;
    if (load_vision_config(model_dir, vcfg, verr) && vcfg.has_vision) {
        std::printf("Vision Tower:    ViT depth=%u, H=%u (%u heads), MLP=%u, patch=%ux%ux%u, merge=%u -> %u (on-demand)\n",
                    vcfg.depth, vcfg.hidden_size, vcfg.num_heads, vcfg.intermediate_size,
                    vcfg.temporal_patch_size, vcfg.patch_size, vcfg.patch_size,
                    vcfg.spatial_merge_size, vcfg.out_hidden_size);
    }

    auto plan = compute_memory_plan(cfg, dev, ctx_tokens, /*fp8_dense=*/true, q4_kv);
    print_memory_plan(plan, dev);
    return 0;
}

int cmd_load_test_qwen4(const std::string& model_dir,
                        const std::string& lora_dir,
                        float lora_scale,
                        bool lora_allow_unapplied,
                        uint32_t ctx_tokens,
                        bool q4_kv,
                        bool direct_ple,
                        const extensa::ExpertStoreOptions& expert_store) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    w.lora_allow_unapplied = lora_allow_unapplied;

    const auto t_total0 = std::chrono::steady_clock::now();
    {
        AsyncGpuWake gpu_wake;
        gpu_wake.start(0);
        if (!w.preload_host(model_dir, direct_ple, &gpu_wake.done, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        if (!gpu_wake.wait(dev, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }
    const uint64_t free_before = dev.vram_free_bytes;

    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    const double total_load_sec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_total0).count();

    uint64_t free_after = 0, total_after = 0;
    if (!query_vram_usage(free_after, total_after, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    auto gib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0 * 1024.0); };
    std::printf("\n=== Extensa Phase 1 Real-Model Load Verified (wall=%.2fs) ===\n", total_load_sec);
    std::printf("  Dense FP8 VRAM:         %.2f / %.2f GiB used (loaded & quantized in %.2fs)\n",
                gib(w.dense_vram.used()), gib(w.dense_vram.capacity()), w.dense_load_sec);
    if (w.lora_loaded) {
        std::printf("  Merged Dense LoRA:      %s (r=%u, alpha=%.4g, scale=%.4g, merged=%u/%u in %.2fs)\n",
                    w.lora_dir.c_str(), w.lora_rank, static_cast<double>(w.lora_alpha),
                    static_cast<double>(w.lora_effective_scale),
                    w.lora_merged_pairs, w.lora_total_pairs, w.lora_merge_sec);
    }
    std::string pin_desc = "pageable-safe";
    if (w.pinned_experts.is_file_backed()) {
        pin_desc = "file-backed (--expert-store mmap)";
    } else if (w.pinned_experts.is_pinned()) {
        pin_desc = "yes";
    } else if (w.pinned_experts.is_partially_pinned()) {
        char pbuf[64];
        std::snprintf(pbuf, sizeof(pbuf), "partial (%.2f/%.2f GiB, %u slabs)",
                      gib(w.pinned_experts.pinned_bytes()), gib(w.pinned_experts.capacity()),
                      w.pinned_experts.pinned_slab_count());
        pin_desc = pbuf;
    }
    std::printf("  Host NVFP4 Experts:     %.2f GiB (10,240 slots packed in %.2fs, pinned=%s, GPU-mapped=%s)\n",
                gib(w.pinned_experts.capacity()), w.experts_load_sec,
                pin_desc.c_str(),
                w.pinned_experts.dev_base() ? "yes" : "no");
    std::printf("  VRAM Expert Cache:      %u / %u slots (%.2f GiB, bulk-DMA verified)\n",
                w.expert_cache_slots, Qwen4A3BShape::kTotalExperts, gib(w.expert_cache_vram.capacity()));
    std::printf("  Live VRAM free:         %.2f GiB -> %.2f GiB (delta %.2f GiB)\n",
                gib(free_before), gib(free_after),
                gib(free_before > free_after ? free_before - free_after : 0));
    std::printf("  PLE io_uring store:     %zu files, %llu rows (%.2f GiB, O_DIRECT=%s, scale=%.6f)\n",
                w.ple.io.file_count(), static_cast<unsigned long long>(w.ple.total_rows),
                gib(w.ple.total_bytes), w.ple.io.direct_io() ? "ON" : "OFF", w.ple.weight_scale);

    constexpr size_t kIters = 100;
    constexpr size_t kHeads = Qwen4A3BShape::kPleNumHeads;
    uint8_t row_buf[kHeads * Qwen4A3BShape::kPleRowDim];
    uint64_t row_ids[kHeads];
    uint64_t rng = 0x9E3779B97F4A7C15ull;

    const auto t_ple0 = std::chrono::steady_clock::now();
    uint64_t checksum = 0;
    for (size_t it = 0; it < kIters; ++it) {
        for (size_t h = 0; h < kHeads; ++h) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            row_ids[h] = (rng * 0x2545F4914F6CDD1Dull) % w.ple.total_rows;
        }
        if (!w.ple.fetch_rows(row_ids, kHeads, row_buf, err)) {
            std::fprintf(stderr, "PLE fetch failed: %s\n", err.c_str());
            return 1;
        }
        checksum += row_buf[0] + row_buf[kHeads * Qwen4A3BShape::kPleRowDim - 1];
    }
    const double ple_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t_ple0).count() / kIters;
    std::printf("  PLE NVMe benchmark:     %.1f us / token (16 random 128B rows via io_uring, chk=%llu)\n",
                ple_us, static_cast<unsigned long long>(checksum));
    return 0;
}

std::unique_ptr<extensa::models::qwen4_moe::DFlash2Drafter> load_optional_drafter(
        const std::string& dir, extensa::tokenizer::Qwen4Tokenizer& tok) {
    if (dir.empty()) return nullptr;
    auto df = std::make_unique<extensa::models::qwen4_moe::DFlash2Drafter>();
    std::fprintf(stderr, "[extensa] loading DFlash2 drafter from %s...\n", dir.c_str());
    std::string err;
    if (!df->load(dir, err)) {
        std::fprintf(stderr, "[extensa] WARNING: DFlash2 load failed: %s. Continuing without speculation.\n",
                     err.c_str());
        return nullptr;
    }
    df->set_shadow_tokenizer(&tok);
    std::fprintf(stderr, "[extensa] dflash2 ready: %.1f MiB VRAM (block=%u, layers=%u, loaded in %.2fs)\n",
                 static_cast<double>(df->vram_bytes()) / (1024.0 * 1024.0),
                 df->block_size(), df->config().num_hidden_layers, df->load_sec());
    return df;
}

int cmd_generate_qwen4(const std::string& model_dir,
                       const std::string& lora_dir,
                       float lora_scale,
                       bool lora_allow_unapplied,
                       const std::string& dflash_dir,
                       uint32_t spec_window,
                       bool spec_relaxed_set,
                       float spec_relaxed_tau,
                       float spec_relaxed_entropy,
                       const std::string& expert_profile,
                       bool deterministic_promotions,
                       const std::string& prompt,
                       const std::vector<int32_t>& pretokenized_ids,
                       const std::vector<std::string>& image_paths,
                       const std::string& effort,
                       uint32_t ctx_tokens,
                       bool q4_kv,
                       bool kv_mode_explicit,
                       uint32_t max_tokens,
                       float temperature,
                       float top_p,
                       int32_t top_k,
                       float rep_penalty,
                       uint64_t seed,
                       bool direct_ple,
                       bool raw_prompt,
                       bool profile,
                       uint64_t vram_headroom_mib,
                       bool vram_headroom_explicit,
                       uint32_t ple_cache_mb,
                       bool json_object_mode,
                       const std::string& json_schema_file,
                       const extensa::ExpertStoreOptions& expert_store,
                       const extensa::DiskPrefixCacheOptions& prefix_cache_opts) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    AsyncGpuWake gpu_wake;
    gpu_wake.start(0);
    prefetch_dflash_async(dflash_dir);

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::vector<RgbImage> images;
    images.reserve(image_paths.size());
    for (const auto& ip : image_paths) {
        RgbImage im;
        if (!decode_image_file(ip, im, err)) {
            std::fprintf(stderr, "image error (%s): %s\n", ip.c_str(), err.c_str());
            return 1;
        }
        std::fprintf(stderr, "[extensa] loaded image %s (%ux%u RGB)\n", ip.c_str(), im.width, im.height);
        images.push_back(std::move(im));
    }

    std::vector<int32_t> prompt_ids;
    if (!pretokenized_ids.empty()) {
        prompt_ids = pretokenized_ids;
    } else if (raw_prompt) {
        prompt_ids = tok.encode(prompt, /*allow_special=*/true);
    } else {
        tokenizer::ChatMessage um;
        um.role = "user";
        um.content = prompt;
        if (!images.empty()) {
            for (size_t i = 0; i < images.size(); ++i) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Image, ""});
            }
            if (!prompt.empty()) {
                um.parts.push_back({tokenizer::ContentPart::Kind::Text, prompt});
            }
        }
        std::vector<tokenizer::ChatMessage> msgs;
        msgs.push_back(std::move(um));
        tokenizer::ChatOptions opts;
        opts.reasoning_effort = effort;
        prompt_ids = tok.encode_chat(msgs, opts);
    }
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "error: prompt encoded to 0 tokens\n");
        return 1;
    }

    Qwen4Weights w;
    w.expert_store = expert_store;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    w.lora_allow_unapplied = lora_allow_unapplied;
    if (!w.preload_host(model_dir, direct_ple, &gpu_wake.done, err)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    if (!gpu_wake.wait(dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const auto kv_sel = auto_select_kv_mode(kv_mode_explicit, q4_kv, dev.vram_total_bytes, ctx_tokens);
    q4_kv = kv_sel.q4_kv;
    w.q4_kv = q4_kv;
    if (kv_sel.auto_selected) {
        std::fprintf(stderr,
                     "[extensa] auto-config: kv_mode=int4 (VRAM %.1f GiB <= 10 GiB, ctx=%u >= %u; override with --kv-mode int8)\n",
                     static_cast<double>(dev.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                     ctx_tokens, AutoConfigPolicy::kInt4AutoCtxThreshold);
    }

    auto drafter = load_optional_drafter(dflash_dir, tok);

    std::fprintf(stderr, "[extensa] loading model from %s (ctx=%u, prompt=%zu tok)...\n",
                 model_dir.c_str(), ctx_tokens, prompt_ids.size());
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    // direct_ple is still true here only for --direct-ple, dump-logits, or hosts outside the high-RAM auto policy,
    // so it doubles as the "keep the 64 MiB PLE row cache default" signal for Qwen4Engine::init.
    if (!eng.init(&w, ctx_tokens, err, drafter.get(), vram_headroom_mib, ple_cache_mb, q4_kv,
                  /*direct_ple_explicit=*/direct_ple, /*vram_headroom_explicit=*/vram_headroom_explicit)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    // Opt-in fixed-order expert-cache promotions for repeatability A/B (dump-logits always enables it).
    eng.set_deterministic_promotions(deterministic_promotions);
    eng.set_spec_window(spec_window);
    if (spec_relaxed_set) {
        eng.set_spec_relaxed(spec_relaxed_tau, spec_relaxed_entropy);
    }
    if (prefix_cache_opts.enabled()) {
        const bool dense_bf16 = extensa::env::parse_env_bool("EXTENSA_DENSE_BF16", false);
        const uint32_t dense_pol_bits = dense_packing_fingerprint_bits(dev, dense_bf16);
        const uint64_t model_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                            drafter ? dflash_dir : "", dense_bf16, dense_pol_bits);
        std::string derr;
        if (!eng.configure_disk_prefix_cache(prefix_cache_opts, model_fp, derr)) {
            std::fprintf(stderr, "[extensa] prefix-cache disk warning: %s\n", derr.c_str());
        }
    }
    const std::string warm_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Read, {}, lora_dir);
    uint32_t warm_loaded = 0;
    const auto t_warm0 = std::chrono::steady_clock::now();
    if (!eng.load_warm_profile(warm_path, err, &warm_loaded)) {
        std::fprintf(stderr, "warm profile warning: %s\n", err.c_str());
        err.clear();
    }
    const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
    std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs) [KV=%s]%s%s\n",
                 w.dense_load_sec, w.experts_load_sec, w.expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                 warm_loaded, warm_sec, eng.q4_kv() ? "INT4" : "INT8", w.lora_loaded ? " [LoRA ON]" : "",
                 eng.has_drafter() ? " [DFlash2 ON]" : "");

    // Batched prefill prompt tokens (with on-demand GPU vision encoding when --image is given)
    eng.reset_stats();
    eng.set_profile(profile);
    const auto t_pf0 = std::chrono::steady_clock::now();
    size_t prefill_tok_count = prompt_ids.size();
    uint32_t prefill_cached_toks = 0;
    if (!images.empty()) {
        std::vector<int32_t> expanded_ids;
        if (!eng.prefill_multimodal_cached(prompt_ids, images, expanded_ids, prefill_cached_toks, err)) {
            std::fprintf(stderr, "multimodal prefill error: %s\n", err.c_str());
            return 1;
        }
        prefill_tok_count = expanded_ids.size();
    } else if (eng.disk_prefix_cache_enabled()) {
        if (!eng.prefill_cached(prompt_ids, prefill_cached_toks, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    } else {
        if (!eng.forward_batch(prompt_ids.data(), static_cast<uint32_t>(prompt_ids.size()), /*compute_last_logits=*/true, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
    }
    const double pf_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pf0).count();
    const auto pf_stats = eng.stats();
    std::fprintf(stderr, "[extensa] prefill: %zu tok in %.2fs (%.1f tok/s, cache hit %.1f%%",
                 prefill_tok_count, pf_sec, prefill_tok_count / std::max(pf_sec, 1e-6),
                 100.0 * pf_stats.expert_cache_hits /
                     std::max<uint64_t>(1, pf_stats.expert_cache_hits + pf_stats.expert_cache_misses));
    if (prefill_cached_toks > 0) {
        std::fprintf(stderr, ", prefix_cached=%u", prefill_cached_toks);
    }
    std::fprintf(stderr, ")\n");

    eng.reset_stats();
    eng.set_profile(profile);
    SamplingParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.repetition_penalty = rep_penalty;
    sp.seed = seed;
    std::vector<int32_t> generated;
    generated.reserve(max_tokens);

    std::unique_ptr<server::JsonGrammarRunner> grammar_runner;
    if (json_object_mode || !json_schema_file.empty()) {
        if (!json_schema_file.empty()) {
            std::ifstream ifs(json_schema_file, std::ios::binary);
            if (!ifs) {
                std::fprintf(stderr, "cannot open --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            const std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const auto parsed = json::parse(txt);
            if (!parsed.ok || !parsed.value.is_object()) {
                std::fprintf(stderr, "invalid JSON in --json-schema: %s\n", json_schema_file.c_str());
                return 1;
            }
            server::JsonSchemaGrammar gram;
            if (!server::JsonSchemaGrammar::from_json_schema(parsed.value, gram, err)) {
                std::fprintf(stderr, "invalid JSON schema: %s\n", err.c_str());
                return 1;
            }
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                std::move(gram), &tok, Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        } else {
            grammar_runner = std::make_unique<server::JsonGrammarRunner>(
                server::JsonSchemaGrammar::make_json_object(), &tok,
                Qwen4A3BShape::kEosTokenId, Qwen4A3BShape::kEotTokenId);
        }
        const int32_t think_start_id = tok.special_id("<think>");
        const int32_t think_end_id = tok.special_id("</think>");
        if (!raw_prompt && effort != "off" && think_start_id >= 0 && think_end_id >= 0) {
            grammar_runner->set_activate_after(think_end_id);
        }
    }

    auto emit_tok = [&](int32_t tid) {
        generated.push_back(tid);
        if (grammar_runner) (void) grammar_runner->accept_token(tid);
        const std::string piece = tok.decode_token(tid);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    if (max_tokens > 0) {
        int32_t cur_tok = -1;
        if (!eng.sample_next(sp, generated, cur_tok, err, grammar_runner.get())) {
            std::fprintf(stderr, "\nsample error: %s\n", err.c_str());
            return 1;
        }
        if (cur_tok != Qwen4A3BShape::kEosTokenId && cur_tok != Qwen4A3BShape::kEotTokenId) {
            emit_tok(cur_tok);
            std::vector<int32_t> step_toks;
            while (generated.size() < max_tokens) {
                if (eng.has_drafter()) {
                    const uint32_t rem = max_tokens - static_cast<uint32_t>(generated.size());
                    if (!eng.speculative_step(cur_tok, rem, sp, generated, step_toks, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\nspeculative decode error: %s\n", err.c_str());
                        return 1;
                    }
                    bool hit_eos = false;
                    for (int32_t t : step_toks) {
                        if (t == Qwen4A3BShape::kEosTokenId || t == Qwen4A3BShape::kEotTokenId) {
                            hit_eos = true;
                            break;
                        }
                        emit_tok(t);
                        cur_tok = t;
                        if (generated.size() >= max_tokens) break;
                    }
                    if (hit_eos) break;
                } else {
                    if (!eng.forward_token_and_sample(cur_tok, sp, generated, cur_tok, err, grammar_runner.get())) {
                        std::fprintf(stderr, "\ndecode error: %s\n", err.c_str());
                        return 1;
                    }
                    if (cur_tok == Qwen4A3BShape::kEosTokenId || cur_tok == Qwen4A3BShape::kEotTokenId) {
                        break;
                    }
                    emit_tok(cur_tok);
                }
            }
        }
    }
    std::printf("\n");
    const double dec_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    const auto ds = eng.stats();
    const double hit_pct = 100.0 * ds.expert_cache_hits /
                           std::max<uint64_t>(1, ds.expert_cache_hits + ds.expert_cache_misses);
    std::fprintf(stderr,
                 "[extensa] decode: %zu tok in %.3fs (%.2f tok/s | cache hit %.1f%% | ple_io %.1fms | miss_cpu %.1fms)",
                 generated.size(), dec_sec, generated.size() / std::max(dec_sec, 1e-6),
                 hit_pct, ds.ple_io_ms, ds.miss_h2d_ms);
    if (ds.spec_rounds > 0) {
        const double mean_tok = 1.0 + static_cast<double>(ds.spec_accepted) / static_cast<double>(ds.spec_rounds);
        const double acc_pct = 100.0 * ds.spec_accepted / std::max<uint64_t>(1, ds.spec_drafted);
        std::fprintf(stderr, " | dflash2=%.2f tok/round (accept %.1f%%, %llu rounds",
                     mean_tok, acc_pct, static_cast<unsigned long long>(ds.spec_rounds));
        if (ds.spec_branch_b_wins > 0) {
            std::fprintf(stderr, ", branch_b=%llu", static_cast<unsigned long long>(ds.spec_branch_b_wins));
        }
        if (ds.grammar_forced_tokens > 0) {
            std::fprintf(stderr, ", gram_forced=%llu", static_cast<unsigned long long>(ds.grammar_forced_tokens));
        }
        std::fprintf(stderr, ")");
    }
    std::fprintf(stderr, "\n");
    if (profile && ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        const double dec_hit_pct = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
        std::fprintf(stderr,
                     "[dflash2 ms/round] draft=%.2f verify=%.2f rollback=%.2f commit=%.2f total=%.2f\n"
                     "[verify  ms/round] hc=%.2f gdn=%.2f qsa=%.2f moe_all=%.2f lm_head=%.2f ple_gpu=%.2f miss_cpu=%.2f decode_hit=%.1f%% pcie_split=%.1f/r inplace=%.1f/r\n",
                     ds.prof_dflash_draft_ms / nr, ds.prof_dflash_verify_ms / nr,
                     ds.prof_dflash_rollback_ms / nr, ds.prof_dflash_commit_ms / nr,
                     (ds.prof_dflash_draft_ms + ds.prof_dflash_verify_ms +
                      ds.prof_dflash_rollback_ms + ds.prof_dflash_commit_ms) / nr,
                     ds.prof_hc_ms / nr, ds.prof_gdn_ms / nr, ds.prof_qsa_ms / nr,
                     ds.prof_moe_gpu_ms / nr, ds.prof_lm_head_ms / nr, ds.prof_ple_gpu_ms / nr,
                     ds.miss_h2d_ms / nr, dec_hit_pct,
                     static_cast<double>(ds.decode_pcie_split_experts) / nr,
                     static_cast<double>(ds.decode_pcie_inplace_promos) / nr);
        double join_bubble = 0.0, join_excess = 0.0, join_arm = 0.0, join_mcompute = 0.0;
        uint64_t join_uhits = 0, join_umiss = 0;
        for (const auto& lj : ds.layer_join) {
            join_bubble += lj.cpu_bubble_ms;
            join_excess += lj.gpu_excess_ms;
            join_arm += lj.cpu_arm_ms;
            join_mcompute += lj.cpu_compute_ms;
            join_uhits += lj.unique_hits;
            join_umiss += lj.unique_misses;
        }
        std::fprintf(stderr,
                     "[joins  ms/round] cpu_bubble=%.2f gpu_excess=%.2f cpu_arm=%.2f cpu_miss=%.2f | unique hits/round=%.1f misses/round=%.1f\n",
                     join_bubble / nr, join_excess / nr, join_arm / nr, join_mcompute / nr,
                     static_cast<double>(join_uhits) / nr, static_cast<double>(join_umiss) / nr);
    } else if (!profile && ds.spec_rounds > 0) {
        const double nr = static_cast<double>(ds.spec_rounds);
        const double dec_hit_pct = 100.0 * ds.decode_expert_hits /
                                   std::max<uint64_t>(1, ds.decode_expert_hits + ds.decode_expert_misses);
        std::fprintf(stderr,
                     "[dflash2-wall ms/round] draft=%.2f target_fwd=%.2f accept=%.2f verify=%.2f rollback=%.2f commit=%.2f total=%.2f miss_cpu=%.2f decode_hit=%.1f%% pcie_split=%.1f/r inplace=%.1f/r accepted=%llu drafted=%llu\n",
                     ds.prof_dflash_draft_ms / nr, ds.wall_target_fwd_ms / nr,
                     ds.wall_accept_ms / nr, ds.prof_dflash_verify_ms / nr,
                     ds.prof_dflash_rollback_ms / nr, ds.prof_dflash_commit_ms / nr,
                     (ds.prof_dflash_draft_ms + ds.prof_dflash_verify_ms +
                      ds.prof_dflash_rollback_ms + ds.prof_dflash_commit_ms) / nr,
                     ds.miss_h2d_ms / nr, dec_hit_pct,
                     static_cast<double>(ds.decode_pcie_split_experts) / nr,
                     static_cast<double>(ds.decode_pcie_inplace_promos) / nr,
                     static_cast<unsigned long long>(ds.spec_accepted),
                     static_cast<unsigned long long>(ds.spec_drafted));
    } else if (profile && ds.tokens_processed > 0) {
        const double nt = static_cast<double>(ds.tokens_processed);
        std::fprintf(stderr,
                     "[profile ms/tok] hc=%.2f gdn=%.2f qsa=%.2f rtr+sh=%.2f miss_dma=%.2f moe_gpu=%.2f lm_head=%.2f ple_gpu=%.2f ple_io=%.2f\n",
                     ds.prof_hc_ms / nt, ds.prof_gdn_ms / nt, ds.prof_qsa_ms / nt,
                     ds.prof_router_shared_ms / nt, ds.prof_miss_dma_ms / nt,
                     ds.prof_moe_gpu_ms / nt, ds.prof_lm_head_ms / nt,
                     ds.prof_ple_gpu_ms / nt, ds.ple_io_ms / nt);
    }
    if (profile && (eng.nvme_spilled_pages() > 0u || ds.nvme_kv_stage_calls > 0u || ds.nvme_kv_page_reads > 0u)) {
        const uint64_t total_lookups = ds.nvme_kv_stage_hits + ds.nvme_kv_page_reads;
        const double stage_hit_pct = 100.0 * static_cast<double>(ds.nvme_kv_stage_hits) /
                                     static_cast<double>(std::max<uint64_t>(1u, total_lookups));
        const double denom = static_cast<double>(std::max<size_t>(1u, generated.size()));
        std::fprintf(stderr,
                     "[nvme-kv] spilled=%u slots=%u stage_calls=%llu hits=%llu misses=%llu (hit=%.1f%%) stage_ms=%.2f (%.2f ms/tok)\n",
                     eng.nvme_spilled_pages(), eng.nvme_stage_slot_count(),
                     static_cast<unsigned long long>(ds.nvme_kv_stage_calls),
                     static_cast<unsigned long long>(ds.nvme_kv_stage_hits),
                     static_cast<unsigned long long>(ds.nvme_kv_page_reads),
                     stage_hit_pct, ds.nvme_kv_stage_ms, ds.nvme_kv_stage_ms / denom);
    }
    if (eng.disk_prefix_cache_enabled()) {
        std::string ferr;
        if (!eng.flush_disk_prefix_cache(ferr)) {
            std::fprintf(stderr, "[extensa] prefix-cache flush warning: %s\n", ferr.c_str());
        }
    }
    const auto save_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Write, {}, lora_dir);
    if (!save_path.empty()) {
        std::string serr;
        (void) eng.save_warm_profile(save_path, serr);
    }
    return 0;
}

int cmd_dump_logits_qwen4(const std::string& model_dir,
                          const std::string& lora_dir,
                          float lora_scale,
                          bool lora_allow_unapplied,
                          const std::string& prompt,
                          const std::vector<int32_t>& pretokenized_ids,
                          const std::string& out_path,
                          uint64_t rows_from,
                          uint32_t prefill_stride,
                          uint32_t ctx_tokens,
                          bool q4_kv,
                          bool direct_ple,
                          uint32_t ple_cache_mb,
                          const extensa::ExpertStoreOptions& expert_store) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    std::string err;
    DeviceInfo dev{};
    if (!query_device_info(0, dev, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    std::vector<int32_t> ids = !pretokenized_ids.empty() ? pretokenized_ids : tok.encode(prompt, /*allow_special=*/true);
    if (ids.empty()) {
        std::fprintf(stderr, "error: 0 tokens\n");
        return 1;
    }
    if (rows_from >= ids.size()) {
        std::fprintf(stderr, "error: --rows-from %llu leaves no rows (prompt has %zu tokens)\n",
                     static_cast<unsigned long long>(rows_from), ids.size());
        return 2;
    }
    if (prefill_stride > ids.size() - rows_from) {
        std::fprintf(stderr, "error: --prefill-stride leaves no rows after --rows-from\n");
        return 2;
    }
    if (prefill_stride && ids.size() > UINT32_MAX) {
        std::fprintf(stderr, "error: too many tokens for batched prefill\n");
        return 2;
    }

    Qwen4Weights w;
    w.expert_store = expert_store;
    w.q4_kv = q4_kv;
    w.lora_dir = lora_dir;
    w.lora_scale = lora_scale;
    w.lora_allow_unapplied = lora_allow_unapplied;
    if (!w.load(model_dir, dev, ctx_tokens, direct_ple, err)) {
        std::fprintf(stderr, "load error: %s\n", err.c_str());
        return 1;
    }
    Qwen4Engine eng;
    if (!eng.init(&w, ctx_tokens, err, nullptr, 64, ple_cache_mb, q4_kv, /*direct_ple_explicit=*/direct_ple)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    eng.set_deterministic_promotions(true);
    // Repeatable fidelity gates: exact routed-MoE sums unless EXTENSA_DETERMINISTIC_PREFILL=0.
    if (extensa::env::parse_env_bool("EXTENSA_DETERMINISTIC_PREFILL", true)) {
        eng.set_deterministic_prefill(true);
    }
    std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        std::fprintf(stderr, "cannot open --out %s\n", out_path.c_str());
        return 1;
    }
    std::vector<float> row;
    uint64_t prefill_gpu_total = 0, prefill_chunk_total = 0, prefill_pure_gpu = 0;
    const size_t steps = prefill_stride ? (ids.size() - rows_from) / prefill_stride : ids.size();
    for (size_t i = 0; i < steps; ++i) {
        if (prefill_stride) {
            // Call the cold path of prefill_cached directly, bypassing RAM and disk prefix lookups.
            const auto count = static_cast<uint32_t>(rows_from + (i + 1) * prefill_stride);
            const uint64_t gpu0 = eng.stats().prefill_gpu_tokens;
            const uint64_t chunk0 = eng.stats().chunk_forward_tokens;
            if (!eng.reset(err) || !eng.forward_batch(ids.data(), count, /*compute_last_logits=*/true, err)) {
                std::fprintf(stderr, "prefill error at length %u: %s\n", count, err.c_str());
                return 1;
            }
            const uint64_t gpu_d = eng.stats().prefill_gpu_tokens - gpu0;
            const uint64_t chunk_d = eng.stats().chunk_forward_tokens - chunk0;
            prefill_gpu_total += gpu_d;
            prefill_chunk_total += chunk_d;
            if (gpu_d == count && chunk_d == 0u) ++prefill_pure_gpu;
        } else if (!eng.forward_token(ids[i], /*compute_logits=*/true, err)) {
            std::fprintf(stderr, "forward_token error at %zu: %s\n", i, err.c_str());
            return 1;
        }
        if (!prefill_stride && i < rows_from) continue;  // the token still ran; only its row is not written
        if (!eng.copy_logits_to_host(row, err)) {
            std::fprintf(stderr, "copy_logits error: %s\n", err.c_str());
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    }
    ofs.flush();
    if (!ofs) {
        std::fprintf(stderr, "write error on --out %s\n", out_path.c_str());
        return 1;
    }
    if (prefill_stride) {
        std::fprintf(stderr, "[extensa] dumped %zu prefill logit rows (%zu floats each, stride=%u, rows_from=%llu) to %s\n",
                     steps, row.size(), prefill_stride, static_cast<unsigned long long>(rows_from), out_path.c_str());
        std::fprintf(stderr, "[extensa] prefill coverage: %llu/%zu probes fully on GPU prefill; tokens gpu=%llu chunked=%llu\n",
                     static_cast<unsigned long long>(prefill_pure_gpu), steps,
                     static_cast<unsigned long long>(prefill_gpu_total), static_cast<unsigned long long>(prefill_chunk_total));
        return 0;
    }
    std::fprintf(stderr, "[extensa] dumped %zu logit rows (%zu floats each, rows %llu..%zu) to %s (slots=%u)\n",
                 ids.size() - static_cast<size_t>(rows_from), row.size(), static_cast<unsigned long long>(rows_from),
                 ids.size() - 1, out_path.c_str(), w.expert_cache_slots);
    return 0;
}

int cmd_serve_qwen4(const std::string& model_dir,
                    const std::string& lora_dir,
                    float lora_scale,
                    bool lora_allow_unapplied,
                    const std::string& dflash_dir,
                    uint32_t spec_window,
                    bool spec_relaxed_set,
                    float spec_relaxed_tau,
                    float spec_relaxed_entropy,
                    const std::string& expert_profile,
                    const std::string& host,
                    uint16_t port,
                    const std::string& model_name,
                    const std::string& api_key_file,
                    const std::string& cors_origin,
                    uint32_t idle_sleep_sec,
                    bool lazy_start,
                    uint32_t sse_keepalive_ms,
                    float default_temp,
                    float default_top_p,
                    int32_t default_top_k,
                    const std::string& effort,
                    uint32_t ctx_tokens,
                    bool q4_kv,
                    bool kv_mode_explicit,
                    bool direct_ple,
                    uint64_t vram_headroom_mib,
                    bool vram_headroom_explicit,
                    uint32_t ple_cache_mb,
                    const extensa::ExpertStoreOptions& expert_store,
                    extensa::DiskPrefixCacheOptions prefix_cache_opts,
                    bool prefix_cache_explicit) {
    using namespace extensa;
    using namespace extensa::models::qwen4_moe;

    if (!prefix_cache_explicit) {
        const std::string target_dir =
            !prefix_cache_opts.dir.empty() ? prefix_cache_opts.dir : default_prefix_cache_dir();
        uint64_t avail_bytes = 0;
        if (!target_dir.empty() && query_free_disk_bytes_for_path(target_dir, avail_bytes)) {
            const auto disk_sel = auto_select_prefix_cache_disk_mib(
                /*disk_mib_explicit=*/false, /*explicit_disk_mib=*/0ull, /*is_serve_cmd=*/true, avail_bytes);
            if (disk_sel.auto_selected && disk_sel.disk_budget_mib > 0) {
                prefix_cache_opts.dir = target_dir;
                prefix_cache_opts.disk_budget_bytes = disk_sel.disk_budget_mib << 20;
                std::fprintf(stderr,
                             "[extensa] auto-config: prefix_cache_disk=%llu MiB in %s "
                             "(free disk %.1f GiB >= 16 GiB; override with --prefix-cache-disk-mib 0)\n",
                             static_cast<unsigned long long>(disk_sel.disk_budget_mib),
                             prefix_cache_opts.dir.c_str(),
                             static_cast<double>(avail_bytes) / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    std::string err;
    std::unique_ptr<AsyncGpuWake> initial_gpu_wake;
    // --lazy-start: no device query or draft prefetch until the first request (0 MiB VRAM while idle).
    if (server::serve_launch_initial_fast_load(/*use_fast_load=*/true, lazy_start)) {
        initial_gpu_wake = std::make_unique<AsyncGpuWake>();
        initial_gpu_wake->start(0);
        prefetch_dflash_async(dflash_dir);
    }

    std::vector<std::string> api_keys;
    if (!api_key_file.empty()) {
        if (!load_api_key_file(api_key_file, api_keys, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }

    tokenizer::Qwen4Tokenizer tok;
    if (!tok.load(model_dir, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<DFlash2Drafter> drafter;
    std::unique_ptr<Qwen4Weights> weights;
    std::unique_ptr<Qwen4Engine> engine;
    server::ServeEngine facade;

    const bool dense_bf16 = extensa::env::parse_env_bool("EXTENSA_DENSE_BF16", false);
    SleepingWeights sleeping;
    uint64_t model_fp = 0;
    const bool retain_ram = idle_sleep_sec && sleep_retain_env_enabled() &&
                            expert_store.mode != ExpertStoreMode::Mmap;

    bool eff_q4_kv = q4_kv;
    bool kv_auto_resolved = kv_mode_explicit;

    auto load_engine = [&](std::string& werr) -> server::ServeEngine* {
        if (engine) return &facade;
        DeviceInfo dev{};
        auto w = std::make_unique<Qwen4Weights>();
        if (retain_ram || prefix_cache_opts.enabled()) {
            // SleepingWeights guards only host experts/embeddings (dense GPU weights reload on wake),
            // so dense_policy_bits is intentionally omitted here and included in disk_fp below.
            model_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                 dflash_dir, dense_bf16);
        }
        if (sleeping.present()) {
            w->resumed_host = sleeping.take(*w, model_fp, query_host_mem_available(), cuda_is_healthy());
            if (w->resumed_host) std::fprintf(stderr, "[extensa] reusing host expert arena on wake\n");
        }
        w->expert_store = expert_store;
        w->lora_dir = lora_dir;
        w->lora_scale = lora_scale;
        w->lora_allow_unapplied = lora_allow_unapplied;

        {
            std::unique_ptr<AsyncGpuWake> gpu_wake = std::move(initial_gpu_wake);
            if (!gpu_wake) {
                gpu_wake = std::make_unique<AsyncGpuWake>();
                gpu_wake->start(0);
                prefetch_dflash_async(dflash_dir);
            }
            if (!w->resumed_host && !w->preload_host(model_dir, direct_ple, &gpu_wake->done, werr)) {
                return nullptr;
            }
            if (!gpu_wake->wait(dev, werr)) return nullptr;
        }

        if (!kv_auto_resolved) {
            const auto kv_sel =
                auto_select_kv_mode(/*kv_mode_explicit=*/false, eff_q4_kv, dev.vram_total_bytes, ctx_tokens);
            eff_q4_kv = kv_sel.q4_kv;
            kv_auto_resolved = true;
            if (kv_sel.auto_selected) {
                std::fprintf(stderr,
                             "[extensa] auto-config: kv_mode=int4 (VRAM %.1f GiB <= 10 GiB, ctx=%u >= %u; override with --kv-mode int8)\n",
                             static_cast<double>(dev.vram_total_bytes) / (1024.0 * 1024.0 * 1024.0),
                             ctx_tokens, AutoConfigPolicy::kInt4AutoCtxThreshold);
            }
        }
        w->q4_kv = eff_q4_kv;

        drafter = load_optional_drafter(dflash_dir, tok);

        std::fprintf(stderr, "[extensa] loading %s for OpenAI server (ctx=%u)...\n", model_dir.c_str(), ctx_tokens);
        if (!w->load(model_dir, dev, ctx_tokens, direct_ple, werr, /*extra_vram_reserve_bytes=*/0ull, /*defer_expert_cache=*/true)) {
            drafter.reset();
            return nullptr;
        }
        auto eng = std::make_unique<Qwen4Engine>();
        if (!eng->init(w.get(), ctx_tokens, werr, drafter.get(),
                       vram_headroom_mib, ple_cache_mb, eff_q4_kv, /*direct_ple_explicit=*/direct_ple,
                       /*vram_headroom_explicit=*/vram_headroom_explicit)) {
            eng.reset();  // Engine references weights and drafter, even on partial init.
            w.reset();
            drafter.reset();
            return nullptr;
        }
        eng->set_spec_window(spec_window);
        if (spec_relaxed_set) {
            eng->set_spec_relaxed(spec_relaxed_tau, spec_relaxed_entropy);
        }
        if (prefix_cache_opts.enabled()) {
            const uint32_t dense_pol_bits = dense_packing_fingerprint_bits(dev, dense_bf16);
            const uint64_t disk_fp = compute_model_fingerprint("qwen4_moe", model_dir, lora_dir, lora_scale,
                                                               drafter ? dflash_dir : "", dense_bf16, dense_pol_bits);
            std::string derr;
            if (!eng->configure_disk_prefix_cache(prefix_cache_opts, disk_fp, derr)) {
                std::fprintf(stderr, "[extensa] prefix-cache disk warning: %s\n", derr.c_str());
            }
        }
        const std::string warm_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Read, {}, lora_dir);
        uint32_t warm_loaded = 0;
        const auto t_warm0 = std::chrono::steady_clock::now();
        std::string wwarn;
        (void) eng->load_warm_profile(warm_path, wwarn, &warm_loaded);
        const double warm_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_warm0).count();
        std::fprintf(stderr, "[extensa] ready: dense=%.2fs, experts=%.2fs, vram_cache=%u/%u slots (warm=%u in %.2fs) [KV=%s]%s%s\n",
                     w->dense_load_sec, w->experts_load_sec, w->expert_cache_slots, Qwen4A3BShape::kTotalExperts,
                     warm_loaded, warm_sec, eng->q4_kv() ? "INT4" : "INT8", w->lora_loaded ? " [LoRA ON]" : "",
                     eng->has_drafter() ? " [DFlash2 ON]" : "");
        if (eng->disk_prefix_cache_enabled()) {
            const auto rc = eng->radix_cache_stats();
            std::fprintf(stderr, "[extensa] disk prefix-cache: %u checkpoints (%.1f / %.0f MiB, v3 %s) in %s\n",
                         rc.disk_checkpoints,
                         static_cast<double>(rc.disk_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(rc.disk_budget_bytes) / (1024.0 * 1024.0),
                         prefix_cache_opts.write_mode == DiskPrefixCacheWriteMode::Eager ? "eager" : "lazy",
                         prefix_cache_opts.dir.c_str());
        }
        weights = std::move(w);
        engine = std::move(eng);
        facade = server::bind_serve_engine(engine.get());
        const auto& store = weights->pinned_experts;
        if (store.capacity()) facade.host_pin_ratio = double(store.pinned_bytes()) / store.capacity();
        facade.validate_image_fn = [](const void*, server::RawImagePayload& img, std::string& derr) -> bool {
            if (img.decoded_width > 0 && img.decoded_height > 0 &&
                img.decoded_rgb.size() == static_cast<size_t>(img.decoded_width) * img.decoded_height * 3u) {
                return true;
            }
            RgbImage decoded;
            if (!decode_image_bytes(img.bytes.data(), img.bytes.size(), decoded, derr)) {
                return false;
            }
            img.decoded_width = decoded.width;
            img.decoded_height = decoded.height;
            img.decoded_rgb = std::move(decoded.pixels);
            img.bytes.clear();
            img.bytes.shrink_to_fit();
            return true;
        };
        facade.prefill_multimodal_raw_fn = [](void* p,
                                              const std::vector<int32_t>& ids,
                                              const std::vector<server::RawImagePayload>& raw_imgs,
                                              std::vector<int32_t>& out_expanded,
                                              uint32_t& out_cached,
                                              std::string& perr,
                                              uint32_t sys_hint,
                                              CancelCheck cancel,
                                              bool* out_cancelled) -> bool {
            std::vector<RgbImage> decoded;
            decoded.reserve(raw_imgs.size());
            for (const auto& r : raw_imgs) {
                RgbImage img;
                if (r.decoded_width > 0 && r.decoded_height > 0 &&
                    r.decoded_rgb.size() == static_cast<size_t>(r.decoded_width) * r.decoded_height * 3u) {
                    img.width = r.decoded_width;
                    img.height = r.decoded_height;
                    img.pixels = r.decoded_rgb;
                } else if (!decode_image_bytes(r.bytes.data(), r.bytes.size(), img, perr)) {
                    return false;
                }
                decoded.push_back(std::move(img));
            }
            return static_cast<Qwen4Engine*>(p)->prefill_multimodal_cached(
                ids, decoded, out_expanded, out_cached, perr, sys_hint, cancel, out_cancelled);
        };
        return &facade;
    };

    bool teardown_pending = false;
    auto reset_context = [&]() -> bool {
        if (cuda_device_reset()) {
            ops::q6_clear_bitplane_registry(/*free_device_mem=*/false);
            ops::reset_sm61_q8_scratch_state(/*free_device_mem=*/false);
            return true;
        }
        sleeping.clear();
        std::fprintf(stderr, "[extensa] CUDA teardown failed; keeping GPU bookkeeping intact and dropping host weights\n");
        return false;
    };
    auto wake_up = [&](std::string& werr) -> server::ServeEngine* {
        // All local owners (including the GPU wake thread) unwind inside load_engine before cleanup.
        return server::serve_wake_attempt(
            load_engine, reset_context,
            [&]() {
                sleeping.clear();
                drafter.reset();
                return reset_context();
            },
            idle_sleep_sec, lazy_start, teardown_pending, werr);
    };

    auto flush_before_teardown = [&]() {
        if (!engine) return;
        if (engine->disk_prefix_cache_enabled()) {
            std::string cerr;
            if (!engine->flush_disk_prefix_cache(cerr)) {
                std::fprintf(stderr, "[extensa] prefix-cache flush warning: %s\n", cerr.c_str());
            }
        }
        const auto save_path = warm_cache_path(model_dir, expert_profile, WarmAccess::Write, {}, lora_dir);
        if (!save_path.empty()) {
            std::string serr;
            (void) engine->save_warm_profile(save_path, serr);
        }
    };
    auto sleep_now = [&]() -> bool {
        if (!engine && !weights && !drafter && !teardown_pending) return true;
        if (engine || weights || drafter) {
            flush_before_teardown();
            std::fprintf(stderr, "[extensa] idle-sleep triggered: releasing VRAM...\n");
            facade = server::ServeEngine{};
            engine.reset();
            drafter.reset();
            std::string sync_err;
            if (retain_ram && weights && cuda_is_healthy() && cuda_sync(sync_err)) {
                sleeping.retain(*weights, model_fp, query_host_mem_available(), cuda_is_healthy());
            }
            weights.reset();
        }
        if (!reset_context()) {
            teardown_pending = true;
            return false;
        }
        teardown_pending = false;
#if defined(__GLIBC__)
        // Return freed weight/kv arenas to the OS so standby really frees RAM.
        malloc_trim(0);
#endif
        std::fprintf(stderr, "[extensa] sleeping (0 MiB VRAM); host experts %s.\n",
                     sleeping.present() ? "retained" : "released");
        return true;
    };

    if (lazy_start) {
        std::fprintf(stderr, "[extensa] lazy start: model loads on the first inference request (0 MiB VRAM until then)\n");
    } else if (!wake_up(err)) {
        std::fprintf(stderr, "startup load error: %s\n", err.c_str());
        return 1;
    }

    server::ServerConfig scfg;
    scfg.host = host;
    scfg.port = port;
    scfg.model_id = model_name;
    scfg.default_effort = effort;
    scfg.max_ctx = ctx_tokens;
    scfg.idle_sleep_sec = idle_sleep_sec;
    scfg.sse_keepalive_ms = sse_keepalive_ms;
    scfg.default_temperature = default_temp;
    scfg.default_top_p = default_top_p;
    scfg.default_top_k = default_top_k;
    scfg.api_keys = std::move(api_keys);
    scfg.cors_origin = cors_origin;

    server::ServerHooks hooks;
    hooks.ensure_awake = wake_up;
    hooks.sleep_now = sleep_now;
    hooks.idle_maintenance = [&]() {
        if (sleeping.present()) sleeping.trim(query_host_mem_available(), cuda_is_healthy());
    };
    hooks.is_awake = [&]() { return engine != nullptr; };
    hooks.peek_engine = [&]() -> server::ServeEngine* { return engine ? &facade : nullptr; };

    const int rc = server::run_openai_server(hooks, tok, scfg, err);
    sleeping.clear();
    server::secure_wipe_string(scfg.api_key);
    for (auto& k : scfg.api_keys) server::secure_wipe_string(k);
    scfg.api_keys.clear();
    if (rc != 0 && !err.empty()) {
        std::fprintf(stderr, "server error: %s\n", err.c_str());
    }
    flush_before_teardown();
    facade = server::ServeEngine{};
    engine.reset();
    drafter.reset();
    weights.reset();
    return rc;
}

#endif  // EXTENSA_MODEL_QWEN4_MOE

#ifdef EXTENSA_MODEL_MISTRAL5
namespace m5 = extensa::models::mistral5;

int inspect_mistral5(const std::string& dir, const m5::EngineOptions& opt, std::string& err) {
    m5::Mistral5Config cfg;
    extensa::SafeTensorsArchive ar;
    if (!m5::load_config(dir, cfg, err) || !ar.open(dir, err)) return 1;
    auto inv = m5::validate_checkpoint_tensors(ar, cfg);
    std::printf("Mistral 5, %u blocks, %u GDP, %u DSA, %u dense, %u MoE, %u vocab\n",
                cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers, cfg.num_dense_ffn_layers,
                cfg.num_moe_layers, cfg.vocab_size);
    std::printf("Tensors total=%llu mapped=%llu vision=%llu unmapped=%llu missing=%llu\n",
                (unsigned long long)inv.total, (unsigned long long)inv.mapped_text(), (unsigned long long)inv.vision,
                (unsigned long long)inv.unmapped, (unsigned long long)inv.missing);
    for (const auto& problem : inv.problems) std::fprintf(stderr, "%s\n", problem.c_str());
    if (!inv.ok()) { err = "checkpoint validation failed"; return 1; }
    if (opt.bf16_kv) cfg.dsa.fp8_kv_cache = false;
    for (bool small : {true, false}) {
        extensa::DeviceInfo dev;
        dev.name = small ? "Yoga RTX 5060" : "Electra RTX 5090";
        dev.vram_total_bytes = (small ? 8ull : 32ull) << 30;
        m5::MemoryPlanOptions po;
        po.ctx_tokens = opt.ctx_tokens;
        po.dense_mode = opt.dense_mode;
        po.gdp_state_fp16 = false;
        po.host_ram_bytes = (small ? 30ull : 64ull) << 30;
        po.vram_headroom_bytes = opt.headroom_bytes;
        m5::print_memory_plan(m5::compute_memory_plan(cfg, dev, po), dev);
    }
    return 0;
}

int serve_mistral5(const std::string& dir, const m5::EngineOptions& opt, extensa::server::ServerConfig& sc,
                   bool lazy, std::string& err) {
    using namespace extensa;
    tokenizer::TiktokenTokenizer tok;
    if (!tok.load(dir, err)) return 1;
    std::unique_ptr<m5::Mistral5Engine> engine;
    server::ServeEngine facade;
    server::ServerHooks hooks;
    hooks.ensure_awake = [&](std::string& error) -> server::ServeEngine* {
        if (!engine) {
            auto next = std::make_unique<m5::Mistral5Engine>();
            if (!next->init(dir, opt, error)) return nullptr;
            if (next->config().vocab_size != tok.vocab_size()) {
                error = "tokenizer vocabulary mismatch";
                return nullptr;
            }
            engine = std::move(next);
            facade = server::bind_serve_engine(engine.get());
            facade.spec_label = "mtp";
        }
        return &facade;
    };
    hooks.is_awake = [&]() { return engine != nullptr; };
    hooks.peek_engine = [&]() { return engine ? &facade : nullptr; };
    hooks.sleep_now = [&]() {
        facade = {};
        engine.reset();
        return cuda_device_reset();
    };
    if (!lazy && !hooks.ensure_awake(err)) return 1;
    return server::run_openai_server(hooks, tok, sc, err);
}

int run_mistral5(const std::string& cmd, const std::string& dir, const m5::EngineOptions& opt,
                 const std::string& prompt, std::vector<int32_t> ids, bool raw, const std::string& effort,
                 const std::string& path, uint64_t from, uint32_t stride, uint32_t limit,
                 const extensa::SamplingParams& sampling, bool profile, std::string& err) {
    using namespace extensa;
    if (cmd == "inspect") return inspect_mistral5(dir, opt, err);
    tokenizer::TiktokenTokenizer tok;
    bool dump = cmd == "dump-logits";
    bool need_tok = cmd == "generate" || (dump && ids.empty());
    if (need_tok && !tok.load(dir, err)) return 1;
    if (cmd != "load-test" && ids.empty()) {
        tokenizer::ChatOptions chat;
        chat.reasoning_effort = effort;
        if (raw || dump) ids = tok.encode(prompt, false);
        else {
            std::vector<tokenizer::ChatMessage> messages = {{"user", prompt, ""}};
            ids = tok.encode_chat(messages, chat);
        }
    }
    if (cmd != "load-test" && ids.empty()) {
        err = "empty prompt";
        return 2;
    }
    if (dump && (path.empty() || from >= ids.size() || stride > ids.size() - from)) {
        err = "dump-logits requires --out and at least one output row";
        return 2;
    }
    m5::Mistral5Engine engine;
    auto init_start = std::chrono::steady_clock::now();
    if (!engine.init(dir, opt, err)) return 1;
    if (profile)
        std::fprintf(stderr, "[m5] init=%.3fs hot=%u/%llu mtp=%d pinned_tier=%d\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - init_start).count(),
                     engine.active_expert_slots(), (unsigned long long)engine.plan().total_expert_slots,
                     int(engine.has_drafter()), int(engine.plan().host_tier == m5::HostExpertTier::TwoTierRamPinned));
    if (need_tok && tok.vocab_size() != engine.config().vocab_size) { err = "tokenizer vocabulary mismatch"; return 1; }
    if (cmd == "load-test") {
        DeviceInfo dev;
        if (!query_device_info(0, dev, err)) return 1;
        m5::print_memory_plan(engine.plan(), dev);
        std::printf("MXFP4 slot bytes=%llu\n", (unsigned long long)engine.plan().expert_slot_bytes);
        return 0;
    }
    if (ids.size() > engine.max_ctx()) { err = "prompt exceeds context"; return 2; }
    if (dump) {
        std::ofstream out(path, std::ios::binary);
        if (!out) { err = "cannot open logit output"; return 1; }
        std::vector<float> row;
        size_t steps = stride ? (ids.size() - from) / stride : ids.size();
        for (size_t j = 0; j < steps; ++j) {
            if (stride) {
                if (!engine.prefill(std::span(ids).first(from + (j + 1) * stride), err)) return 1;
            } else {
                if (!engine.forward_token(ids[j], j >= from, err)) return 1;
                if (j < from) continue;
            }
            if (!engine.copy_logits_to_host(row, err)) return 1;
            out.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
        }
        if (!out.flush()) { err = "logit write failed"; return 1; }
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    if (!engine.prefill(ids, err)) return 1;
    auto ready = Clock::now();
    std::vector<int32_t> generated;
    limit = std::min<uint32_t>(limit, engine.max_ctx() - ids.size() + 1);
    generated.reserve(limit);
    std::vector<int32_t> step;
    step.reserve(4);
    bool stop = false;
    while (!stop && generated.size() < limit) {
        step.clear();
        if (generated.empty()) {
            step.resize(1);
            if (!engine.sample_next(sampling, generated, step.front(), err)) return 1;
        } else if (engine.has_drafter()) {
            if (!engine.speculative_step(generated.back(), limit - generated.size(), sampling, generated, step, err)) return 1;
        } else {
            step.resize(1);
            if (!engine.forward_token_and_sample(generated.back(), sampling, generated, step.front(), err)) return 1;
        }
        for (auto token : step) {
            if (token == tok.eos_token_id() || token == tok.eot_token_id()) {
                stop = true;
                break;
            }
            generated.push_back(token);
            auto piece = tok.decode_token(token);
            std::fwrite(piece.data(), 1, piece.size(), stdout);
        }
        std::fflush(stdout);
    }
    if (profile) {
        const auto& stats = engine.stats();
        std::fprintf(stderr, "\n[m5] decode hits=%llu misses=%llu accepted=%llu/%llu graphs=%llu\n",
                     (unsigned long long)stats.decode_expert_hits, (unsigned long long)stats.decode_expert_misses,
                     (unsigned long long)stats.spec_accepted, (unsigned long long)stats.spec_drafted,
                     (unsigned long long)engine.graph_replays());
    }
    double pp = std::chrono::duration<double>(ready - start).count();
    double tg = std::chrono::duration<double>(Clock::now() - ready).count();
    std::fprintf(stderr, "\nPP %.2f tok/s (%zu), TG %.2f tok/s (%zu)\n",
                 ids.size() / pp, ids.size(), generated.size() / tg, generated.size());
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    using namespace extensa;
    (void) compat::disable_windows_power_throttling();
    auto parsed = parse_cli_args(argc, argv);
    switch (parsed.action) {
        case CliAction::Help:
            std::fputs(cli_usage().c_str(), stdout);
            return 0;
        case CliAction::Version:
            std::fputs(cli_version().c_str(), stdout);
            return 0;
        case CliAction::Doctor:
            print_doctor();
            return 0;
        case CliAction::Setup:
            return setup::run_setup_cli(argc, argv);
        case CliAction::Error:
            if (!parsed.error.empty()) std::fprintf(stderr, "%s\n", parsed.error.c_str());
            if (parsed.show_usage) std::fputs(cli_usage().c_str(), stdout);
            return 2;
        case CliAction::Dispatch:
            break;
    }
    auto& opts = parsed.options;
    if (!opts.prompt_file.empty()) {
        std::ifstream ifs(opts.prompt_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-file: %s\n", opts.prompt_file.c_str());
            return 2;
        }
        opts.prompt.assign(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
    }

    std::vector<int32_t> pretokenized_ids;
    if (!opts.prompt_ids_file.empty()) {
        std::ifstream ifs(opts.prompt_ids_file, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "cannot open --prompt-ids-file: %s\n", opts.prompt_ids_file.c_str());
            return 2;
        }
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        while (pos < txt.size()) {
            while (pos < txt.size() && (txt[pos] == ',' || txt[pos] == ' ' || txt[pos] == '\n' || txt[pos] == '\r' || txt[pos] == '\t')) {
                ++pos;
            }
            if (pos >= txt.size()) break;
            size_t end = pos;
            while (end < txt.size() && txt[end] >= '0' && txt[end] <= '9') ++end;
            if (end == pos) {
                std::fprintf(stderr, "malformed token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            int32_t tid = -1;
            const auto token = std::from_chars(txt.data() + pos, txt.data() + end, tid);
            if (token.ec != std::errc{} || token.ptr != txt.data() + end) {
                std::fprintf(stderr, "invalid/out-of-range token ID in --prompt-ids-file at byte %zu\n", pos);
                return 2;
            }
            pretokenized_ids.push_back(tid);
            pos = end;
        }
    }

    extensa::ExpertStoreOptions expert_store;
    {
        std::string serr;
        if (!extensa::resolve_expert_store_options(opts.expert_store_mode, opts.expert_store_path, expert_store, serr)) {
            std::fprintf(stderr, "%s\n", serr.c_str());
            return 2;
        }
    }
    extensa::DiskPrefixCacheOptions prefix_cache_opts;
    {
        std::string perr;
        if (!extensa::resolve_prefix_cache_options(opts.prefix_cache_dir, opts.prefix_cache_disk_mib, prefix_cache_opts, perr)) {
            std::fprintf(stderr, "%s\n", perr.c_str());
            return 2;
        }
    }
    const char* env_prefix_mib = std::getenv("EXTENSA_PREFIX_CACHE_DISK_MIB");
    const bool prefix_cache_explicit =
        !opts.prefix_cache_disk_mib.empty() || (env_prefix_mib != nullptr && env_prefix_mib[0] != '\0');
#ifndef EXTENSA_MODEL_QWEN4_MOE
    (void) prefix_cache_explicit;
#endif

    const auto diagnostic = validate_cli_command(opts);
    if (!diagnostic.message.empty()) std::fprintf(stderr, "%s\n", diagnostic.message.c_str());
    if (diagnostic.show_usage) std::fputs(cli_usage().c_str(), stdout);
    if (diagnostic.exit_code != 0) return diagnostic.exit_code;

    if (opts.cmd == "tokenize") return cmd_tokenize(opts.model_dir, opts.prompt, opts.effort);
    std::string raw_type, detect_err;
    const ModelArch arch = detect_model_arch(opts.model_dir, raw_type, detect_err);
    if (arch == ModelArch::Unknown) {
        std::fprintf(stderr, "error: %s\n", detect_err.c_str());
        return 1;
    }

    if (const char* error = validate_cli_model_options(opts, arch)) {
        std::fprintf(stderr, "%s\n", error);
        return 2;
    }
    if (arch == ModelArch::Mistral5) {
#ifdef EXTENSA_MODEL_MISTRAL5
        if ((opts.cmd == "generate" || opts.cmd == "dump-logits") && opts.prompt.empty() && pretokenized_ids.empty()) {
            std::fprintf(stderr, "Mistral 5 requires a prompt or prompt IDs\n");
            return 2;
        }
        m5::EngineOptions opt;
        opt.draft_k = opts.mtp_depth;
        opt.lora_dir = opts.lora_dir;
        opt.lora_scale = opts.lora_scale;
        opt.lora_partial = opts.lora_allow_unapplied;
        opt.ctx_tokens = opts.ctx_tokens;
        opt.expert_store = expert_store;
        opt.bf16_kv = opts.bf16_kv;
        opt.min_p = opts.min_p;
        if (opts.vram_headroom_mib > (UINT64_MAX >> 21)) return 2;
        opt.headroom_bytes = opts.vram_headroom_mib << 20;
        if (opts.dense_mode.empty()) {
            if (auto v = std::getenv("EXTENSA_M5_DENSE_MODE")) opts.dense_mode = v;
        }
        if (opts.dense_mode == "native") opt.dense_mode = m5::DenseQuantMode::CheckpointNative;
        else if (opts.dense_mode == "mxfp8") opt.dense_mode = m5::DenseQuantMode::AllMxFp8;
        else if (opts.dense_mode == "hybrid") opt.dense_mode = m5::DenseQuantMode::HybridQ6MxFp8;
        else if (!opts.dense_mode.empty() && opts.dense_mode != "auto") {
            std::fprintf(stderr, "invalid Mistral 5 dense mode (expected auto, native, mxfp8 or hybrid)\n");
            return 2;
        }
        if (opts.cmd == "generate" || opts.cmd == "serve") {
            using extensa::WarmAccess;
            opt.warm_profile_in = extensa::warm_cache_path(opts.model_dir, opts.expert_profile, WarmAccess::Read, {}, opts.lora_dir);
            opt.warm_profile_out = extensa::warm_cache_path(opts.model_dir, opts.expert_profile, WarmAccess::Write, {}, opts.lora_dir);
        }
        std::string err;
        int rc;
        if (opts.cmd == "serve") {
            extensa::server::ServerConfig sc;
            sc.host = opts.host;
            sc.port = opts.port;
            sc.model_id = opts.model_name.empty() ? "mistral5" : opts.model_name;
            sc.max_ctx = opts.ctx_tokens;
            sc.default_effort = opts.effort;
            sc.default_temperature = opts.temp_set ? opts.temperature : 0.7f;
            sc.default_top_p = opts.top_p;
            sc.default_top_k = opts.top_k;
            sc.idle_sleep_sec = opts.idle_sleep_sec;
            sc.sse_keepalive_ms = opts.sse_keepalive_ms;
            sc.cors_origin = opts.cors_origin;
            if (!opts.api_key_file.empty() && !load_api_key_file(opts.api_key_file, sc.api_keys, err)) rc = 1;
            else rc = serve_mistral5(opts.model_dir, opt, sc, opts.lazy_start, err);
            for (auto& key : sc.api_keys) extensa::server::secure_wipe_string(key);
        } else {
            rc = run_mistral5(opts.cmd, opts.model_dir, opt, opts.prompt, std::move(pretokenized_ids), opts.raw_prompt, opts.effort,
                              opts.out_path, opts.rows_from, opts.prefill_stride, opts.max_tokens,
                              {opts.temperature, opts.top_p, opts.top_k, opts.rep_penalty, opts.seed}, opts.profile, err);
        }
        if (rc) std::fprintf(stderr, "Mistral 5 error: %s\n", err.c_str());
        return rc;
#else
        std::fprintf(stderr, "error: Mistral 5 (mistral5) was not compiled into this binary\n");
#endif
        return 1;
    }

    if (arch == ModelArch::Qwen4Moe) {
#ifdef EXTENSA_MODEL_QWEN4_MOE
        const std::string eff_name = opts.model_name.empty() ? "qwen4-35b-a3b" : opts.model_name;
        // High-RAM auto policy: buffered PLE reads. Never for inspect (no PLE I/O) or dump-logits (KLD gold stays on
        // the deterministic O_DIRECT path with the default row cache).
        if (!opts.ple_mode_explicit && opts.cmd != "inspect" && opts.cmd != "dump-logits" &&
            extensa::models::qwen4_moe::high_ram_ple_host(expert_store.mode == extensa::ExpertStoreMode::Mmap)) {
            opts.direct_ple = false;
            const bool auto_cache = (opts.ple_cache_mb == 0u) && (extensa::env::get_nonempty_env("EXTENSA_PLE_CACHE_MB") == nullptr);
#ifndef _WIN32
            std::fprintf(stderr, "[extensa] PLE: buffered page-cache reads%s (>= 48 GiB RAM auto policy; "
                                 "--direct-ple forces O_DIRECT)\n", auto_cache ? " + 256 MiB row cache" : "");
#else
            std::fprintf(stderr, "[extensa] PLE: buffered page-cache reads%s (>= 48 GiB RAM auto policy; "
                                 "--direct-ple forces unbuffered reads)\n", auto_cache ? " + 256 MiB row cache" : "");
#endif
        }
        if (opts.cmd == "inspect") return cmd_inspect_qwen4(opts.model_dir, opts.ctx_tokens, opts.q4_kv);
        if (opts.cmd == "load-test") return cmd_load_test_qwen4(opts.model_dir, opts.lora_dir, opts.lora_scale, opts.lora_allow_unapplied, opts.ctx_tokens, opts.q4_kv, opts.direct_ple, expert_store);
        if (opts.cmd == "generate") {
            if (opts.prompt.empty() && pretokenized_ids.empty() && opts.image_paths.empty()) {
                std::fprintf(stderr, "generate requires --prompt TEXT, --prompt-file PATH, --prompt-ids-file PATH, or --image PATH\n");
                return 2;
            }
            return cmd_generate_qwen4(opts.model_dir, opts.lora_dir, opts.lora_scale, opts.lora_allow_unapplied, opts.dflash_dir, opts.spec_window,
                                      opts.spec_relaxed_set, opts.spec_relaxed_tau, opts.spec_relaxed_entropy,
                                      opts.expert_profile, opts.deterministic_promotions, opts.prompt,
                                      pretokenized_ids, opts.image_paths, opts.effort, opts.ctx_tokens, opts.q4_kv, opts.kv_mode_explicit,
                                      opts.max_tokens, opts.temperature, opts.top_p, opts.top_k, opts.rep_penalty, opts.seed, opts.direct_ple, opts.raw_prompt,
                                      opts.profile, opts.vram_headroom_mib, opts.vram_headroom_explicit, opts.ple_cache_mb, opts.json_object_mode, opts.json_schema_file,
                                      expert_store, prefix_cache_opts);
        }
        if (opts.cmd == "dump-logits") {
            if ((opts.prompt.empty() && pretokenized_ids.empty()) || opts.out_path.empty()) {
                std::fprintf(stderr, "dump-logits requires (--prompt|--prompt-file|--prompt-ids-file) and --out FILE.f32\n");
                return 2;
            }
            return cmd_dump_logits_qwen4(opts.model_dir, opts.lora_dir, opts.lora_scale, opts.lora_allow_unapplied, opts.prompt, pretokenized_ids, opts.out_path,
                                         opts.rows_from, opts.prefill_stride, opts.ctx_tokens, opts.q4_kv, opts.direct_ple, opts.ple_cache_mb, expert_store);
        }
        if (opts.cmd == "serve") {
            const float serve_temp = opts.temp_set ? opts.temperature : 0.7f;
            return cmd_serve_qwen4(opts.model_dir, opts.lora_dir, opts.lora_scale, opts.lora_allow_unapplied, opts.dflash_dir, opts.spec_window,
                                   opts.spec_relaxed_set, opts.spec_relaxed_tau, opts.spec_relaxed_entropy,
                                   opts.expert_profile, opts.host, opts.port,
                                   eff_name, opts.api_key_file, opts.cors_origin, opts.idle_sleep_sec, opts.lazy_start, opts.sse_keepalive_ms, serve_temp, opts.top_p, opts.top_k, opts.effort,
                                   opts.ctx_tokens, opts.q4_kv, opts.kv_mode_explicit, opts.direct_ple, opts.vram_headroom_mib, opts.vram_headroom_explicit, opts.ple_cache_mb,
                                   expert_store, prefix_cache_opts, prefix_cache_explicit);
        }
#else
        std::fprintf(stderr,
                     "error: checkpoint '%s' is model_type='%s' (qwen4_moe), which was not compiled into this binary "
                     "(compiled models: %s). Rebuild with: python3 configure.py --models=qwen4_moe && ninja\n",
                     opts.model_dir.c_str(), raw_type.c_str(), compiled_models_list().c_str());
        return 1;
#endif
    }

    std::fputs(cli_usage().c_str(), stdout);
    return 2;
}
