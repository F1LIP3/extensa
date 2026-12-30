#include "extensa/core/up.hpp"
#include "extensa/core/agent_setup.hpp"
#include "extensa/core/auto_config.hpp"
#include "extensa/core/json.hpp"
#include "extensa/core/safetensors.hpp"

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <set>
#include <string_view>

namespace extensa::setup {
namespace {
namespace fs = std::filesystem;

bool check_checkpoint(const fs::path& dir, std::string& error) {
    const bool base = dir.filename() == "base";
    const bool adapter = dir.filename() == "lora";
    auto require = [&](const fs::path& file) {
        std::error_code ec;
        if (fs::is_regular_file(file, ec) && fs::file_size(file, ec) > 0 && !ec) return true;
        error = "missing or empty " + file.filename().string();
        return false;
    };
    const auto config = dir / (adapter ? "adapter_config.json" : "config.json");
    if (!require(config)) return false;
    const auto cfg = json::parse_file(config.string());
    error = "invalid " + config.filename().string();
    if (!cfg.ok || !cfg.value.is_object()) return false;
    const auto& root = cfg.value;
    auto exact_i64 = [](const json::Value* v, int64_t expected) {
        if (!v) return false;
        if (v->is_int()) return v->as_i64() == expected;
        if (v->is_double()) {
            const double d = v->as_f64();
            return std::isfinite(d) && std::floor(d) == d && static_cast<int64_t>(d) == expected;
        }
        return false;
    };
    if (base) {
        error = "expected Qwen4 MoE NVFP4 base";
        const auto* quant = root.get("quantization_config");
        const auto* layers = quant ? quant->get("quantized_layers") : nullptr;
        bool nvfp4 = false;
        if (layers && layers->is_object()) {
            for (const auto& entry : layers->as_object()) {
                const auto* algo = entry.second.get("quant_algo");
                if (algo && algo->as_string_or("") == "NVFP4") {
                    nvfp4 = true;
                    break;
                }
            }
        }
        if (!nvfp4 || !root.get("model_type") || root.get("model_type")->as_string_or("") != "qwen4_moe")
            return false;
        if (!require(dir / "tiktoken.model") || !require(dir / "tokenizer_config.json")) return false;
        const auto index = json::parse_file((dir / "model.safetensors.index.json").string());
        const auto* map = index.value.get("weight_map");
        error = "missing or invalid model.safetensors.index.json";
        if (!map || !map->is_object() || map->as_object().empty()) return false;
        std::set<std::string> files;
        for (const auto& entry : map->as_object()) {
            const auto& shard = entry.second;
            if (!shard.is_string() || fs::path(shard.as_string()).has_parent_path() ||
                !shard.as_string().ends_with(".safetensors")) return false;
            files.insert(shard.as_string());
        }
        for (const auto& file : files) {
            if (!require(dir / file)) return false;
        }
    } else if (adapter) {
        error = "expected Extensa LoRA (r=32, alpha=64)";
        if (!root.get("peft_type") || root.get("peft_type")->as_string_or("") != "LORA" ||
            !exact_i64(root.get("r"), 32) ||
            !exact_i64(root.get("lora_alpha"), 64) ||
            !require(dir / "adapter_model.safetensors")) return false;
    } else {
        const auto* dc = root.get("dflash_config");
        const auto* block = dc ? dc->get("block_size") : nullptr;
        if (!block) block = root.get("block_size");
        error = "expected matched DFlash2 B=8 with taps 11,19,23,27,31,35,39 (or 19,23,27,31,35)";
        const auto* layers = dc ? dc->get("target_layer_ids") : nullptr;
        if (!layers || !layers->is_array()) return false;
        const auto& arr = layers->as_array();
        static constexpr int64_t kTaps7[7] = {11, 19, 23, 27, 31, 35, 39};
        static constexpr int64_t kTaps5[5] = {19, 23, 27, 31, 35};
        auto match_taps = [&](const int64_t* expected, size_t count) {
            if (arr.size() != count) return false;
            for (size_t i = 0; i < count; ++i) {
                if (!exact_i64(&arr[i], expected[i])) return false;
            }
            return true;
        };
        if (!match_taps(kTaps7, 7) && !match_taps(kTaps5, 5)) return false;
        if (!dc || !exact_i64(block, 8) || !require(dir / "model.safetensors")) return false;
    }
    SafeTensorsArchive archive;
    if (!archive.open(dir.string(), error)) return false;
    error = "unexpected tensor count";
    const size_t n_tensors = archive.tensors().size();
    if (base) return n_tensors > 0u;
    if (adapter) return n_tensors == 320u || n_tensors == 80u;
    return n_tensors == 81u;
}
}  // namespace

int prepare_up(int argc, char** argv, unsigned (*vram_mib)(), unsigned ram_mib, std::vector<std::string>& serve_argv) {
    serve_argv.clear();
    bool dry = false;
    unsigned port = 8087;
    std::string harness;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--dry-run") dry = true;
        else if (flag == "--harness" && i + 1 < argc) harness = argv[++i];
        else if (flag == "--port" && i + 1 < argc) {
            const std::string_view value(argv[++i]);
            const auto end = value.data() + value.size();
            const auto parsed = std::from_chars(value.data(), end, port);
            if (parsed.ec != std::errc{} || parsed.ptr != end || !port || port > 65535) {
                std::fprintf(stderr, "up: expected --port 1..65535\n");
                return 2;
            }
        } else {
            std::fprintf(stderr, "up: unknown or incomplete option %s\n", argv[i]);
            return 2;
        }
    }
    std::vector<std::string> agents{"pi", "claude-code", "codex", "opencode"};
    if (harness != "all") {
        AgentSpec spec;
        if (!harness.empty() && (!find_agent(harness, spec) || harness == "omp")) {
            std::fprintf(stderr, "up: invalid harness %s\n", harness.c_str());
            return 2;
        }
        agents.clear();
        if (!harness.empty()) agents.push_back(harness);
    }
    const char* home = std::getenv("HOME");
    if (!home || !*home) home = std::getenv("USERPROFILE");
    const char* models = std::getenv("EXTENSA_MODEL_DIR");
    if ((!models || !*models) && (!home || !*home)) {
        std::fprintf(stderr, "up: set HOME or EXTENSA_MODEL_DIR\n");
        return 1;
    }
    const fs::path root = models && *models ? fs::path(models) : fs::path(home) / ".local" / "share" / "extensa";
    const unsigned mib = vram_mib();
    const bool laptop = mib <= (AutoConfigPolicy::kLowVramThresholdBytes >> 20);
    const char* store = std::getenv("EXTENSA_EXPERT_STORE");
    const bool use_mmap = ram_mib && ram_mib < 30000 && (!store || !*store);
    const unsigned ctx = laptop ? 32768 : 131072;
    const std::string url = "http://127.0.0.1:" + std::to_string(port);
    const bool ready = mib >= 7680;
    if (!ready) std::fprintf(stderr, "up: need an 8 GiB or larger GPU. Showing laptop plan only.\n");
    std::fprintf(stderr, "%s %s | %s (%u MiB) | NVFP4 + LoRA + DFlash2 B=8 | ctx %u | KV %s\n"
                 "Lazy start | idle sleep 300s | test after READY: curl -fsS %s/health\n",
                 dry ? "Preview" : "Starting", url.c_str(), laptop ? "laptop" : "desktop",
                 mib, ctx, laptop ? "int4" : "int8", url.c_str());
#ifndef _WIN32
    if (use_mmap) std::fprintf(stderr, "Low host RAM: mmap expert store (allow 19 GB extra disk)\n");
#else
    (void) use_mmap;
#endif
    bool missing = false;
    for (const char* part : {"base", "lora", "dflash2-b8"}) {
        std::string error;
        if (!check_checkpoint(root / part, error)) {
            missing = true;
            std::fprintf(stderr, "%s: %s\n  bash ./install.sh --fetch %s\n",
                         (root / part).string().c_str(), error.c_str(), part);
        }
    }
    if (missing) std::fprintf(stderr, "Fetch from the source checkout (or run install.sh --preset coding).\n");
    SetupOptions opts;
    opts.validate_preview = true;
    opts.base_url = url;
    opts.context_window = ctx;
    for (const auto& agent : agents) {
        opts.agent = agent;
        const auto result = run_agent_setup(opts);
        if (!result.ok) {
            std::fprintf(stderr, "%s: %s\n", agent.c_str(), result.error.c_str());
            return 1;
        }
        std::fprintf(stderr, "%s -> %s | undo: extensa setup %s --url %s --ctx %u --uninstall\n",
                     agent.c_str(), result.target_path.c_str(), agent.c_str(), url.c_str(), ctx);
        if (dry) std::fprintf(stderr, "%s\n", result.preview.c_str());
    }
    if (missing || !ready) return 1;
    if (dry) return 0;
    opts.mode = Mode::Apply;
    for (const auto& agent : agents) {
        opts.agent = agent;
        const auto result = run_agent_setup(opts);
        if (!result.ok) {
            std::fprintf(stderr, "%s: %s\n", agent.c_str(), result.error.c_str());
            return 1;
        }
        std::fprintf(stderr, "%s\n", result.message.c_str());
    }
    serve_argv = {argv[0], "serve", (root / "base").string(), "--lora", (root / "lora").string(),
                  "--dflash", (root / "dflash2-b8").string(), "--spec-window", "8",
                  "--ctx", std::to_string(ctx), "--kv-mode", laptop ? "int4" : "int8",
                  "--port", std::to_string(port), "--lazy-start", "--idle-sleep", "300"};
#ifndef _WIN32
    if (use_mmap) serve_argv.insert(serve_argv.end(), {"--expert-store", "mmap"});
#endif
    return 0;
}
}  // namespace extensa::setup
