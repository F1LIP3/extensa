<!-- Draft v1.0.0 README. Replace every [TBD: ...] placeholder with verified tools/verify_v1.py receipts from the tagged release binary before moving to README.md. -->

<p align="center">
  <img src="assets/descartes-extensa-hero.png" alt="Extensa — Descartes halftone banner" width="100%">
</p>

<p align="center">
  <em>"This world, that is, the whole universe of corporeal substance, has no limits to its extension."</em><br>
  — René Descartes, <em>Principles of Philosophy</em>, Part II, §21 (1644)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-222222?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/dialectmaterial/extensa/releases/latest"><img src="https://img.shields.io/badge/release-v1.0.0--draft-222222?style=flat-square" alt="v1.0.0 Draft"></a>
  <a href="configure.py"><img src="https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__121a-222222?style=flat-square" alt="CUDA sm_61 to sm_121a"></a>
  <a href="docs/STABILITY.md"><img src="https://img.shields.io/badge/runtime-zero%20Python-222222?style=flat-square" alt="Zero Python Runtime"></a>
</p>

**Extensa** is a single-binary C++20/CUDA inference engine for **Qwen4-35B-A3B** (about **44 GB of raw safetensors on disk**) that loads Hugging Face weights directly, with zero Python at runtime. It runs on a single NVIDIA GPU from **8 GB laptop cards** (hybrid VRAM + host RAM + NVMe `io_uring` per-layer embeddings) up to **24–32 GB desktop GPUs** (all 10,240 experts resident in VRAM with whole-step CUDA graphs), and serves OpenAI and Anthropic HTTP APIs for local coding agents.

**Scope of `v1.0.0` (read first):**
- **Single-client local inference (`c=1`).** Concurrent HTTP requests queue and run one at a time. For multi-user batched serving, use vLLM or SGLang.
- **NVIDIA CUDA only.** Prebuilt Linux x86_64 binaries cover `sm_86`, `sm_89`, and `sm_120a` (glibc 2.39+); `sm_61`–`sm_80`, `sm_90a`/`sm_100a`/`sm_121a`, and Windows MSVC build from source. No Metal or ROCm backend.
- **One model target (`qwen4_moe`).** Model sources are chosen at configure time with no runtime plugin layer.

---

## Quick Start

### 1. Zero-Python install (Linux x86_64)

`install.sh` checks your GPU compute capability, driver, glibc, CPU flags, RAM, and disk space, verifies the release SHA-256, and downloads the raw safetensors with `hf` if installed or plain `curl` otherwise (no Python required):

```bash
# Base engine + Qwen4-35B-A3B-NVFP4 weights (~55 GB free disk required)
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash
```

To inspect the script first, or install the binary alone without downloading weights:

```bash
curl -fsSLO https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh
less install.sh
bash install.sh --binary-only
```

To install the 3-part coding stack (base NVFP4 + `v05` attention-only LoRA + matched `B=8` DFlash2 drafter):

```bash
bash install.sh --preset coding
```

The coding preset defaults to the published Extensa LoRA and matched DFlash2 repositories. To use the `pi-adapted` fallback adapter instead, set `EXTENSA_LORA_REPO=harness-hub/Qwen4-35B-A3B-pi-adapted`.

### 2. Check your system with `extensa doctor`

```bash
extensa doctor
```

`extensa doctor` prints the exact Extensa version, git revision, OS/glibc, CPU thread count and RAM, NVIDIA driver, CUDA runtime, GPU compute capability/VRAM, and `liburing`/`PCRE2` linkage for quick pre-flight checks and bug reports.

### 3. Start the local server

```bash
extensa serve ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

- Binds `http://127.0.0.1:8087` (model ID `qwen4-35b-a3b`).
- `--lazy-start` binds immediately while holding **0 MiB VRAM** and loads weights on the first inference request.
- `--idle-sleep 300` releases **100% of VRAM** after 300 seconds idle (keeping the disk radix prefix cache and, by default, the host expert arena for fast wake; set `EXTENSA_FAST_LOAD=0` to release host RAM too).
- `--kv-mode auto` selects `int4` on `<= 10 GiB` GPUs at `--ctx >= 32768`, and `int8` otherwise.

### 4. Wire a coding agent

`extensa setup` configures **Pi**, **Oh My Pi (`omp`)**, **Claude Code**, **Codex CLI**, and **OpenCode** without Python or external dependencies. It defaults to dry-run preview, writes atomically with `0600` permissions on POSIX, and refuses to overwrite conflicting endpoints unless `--force` is passed. Match `--ctx` to your `serve` command:

```bash
extensa setup --list
extensa setup claude-code --ctx 131072          # dry-run preview
extensa setup claude-code --ctx 131072 --apply  # apply (--check and --uninstall supported)
```

Or point any OpenAI (`/v1`) or Anthropic Messages client at `http://127.0.0.1:8087` (pass `--api-key-file PATH` to `extensa serve` if you want server-side auth):

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8087" ANTHROPIC_API_KEY="local-extensa"
export OPENAI_BASE_URL="http://127.0.0.1:8087/v1"  OPENAI_API_KEY="local-extensa"
```

---

## The `v1.0.0` Coding Stack (`v05` LoRA + Matched `B=8` DFlash2)

| Component | Artifact | Format & Size | Persistent VRAM Delta | License |
|---|---|---|---|---|
| **Engine** | `dialectmaterial/extensa` (`v1.0.0`, rev `[TBD: FINAL_RELEASE_COMMIT_SHA]`) | Single C++20/CUDA binary (`Q6_32` dense + `NVFP4` MoE) | Base runtime | Apache-2.0 |
| **Target Weights** | `RadixArk/Qwen4-35B-A3B-NVFP4` | Raw HF safetensors (`~44 GB` on disk) | Fits `8 GB` (hybrid) to `32 GB` (all-VRAM) | Apache-2.0 |
| **`v05` Coding LoRA** | `dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA` | 40-pair full-attention-only PEFT (`r=32, alpha=64`, `13.1 MiB` BF16) | **0 MiB** (merged into BF16 dense weights on load) | Apache-2.0 |
| **Matched Drafter** | `dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2` | Drop-in `B=8` NVFP4 4/6 QAT (`81` BF16 tensors, `[TBD: FINAL_DFLASH_FILE_BYTES]`) | `154 MiB` on 8 GB RTX 5060 | Apache-2.0 |

- **Why attention-only LoRA (`v05`)?** Touching only the 40 full-attention projections (`layers.{3,7,11,15,19,23,27,31,35,39}.self_attn.{q,k,v,o}_proj`) leaves Qwen4's 30 recurrent Gated DeltaNet layers and all 40 shared/routed MoE blocks untouched, keeping policy KL tight (`<= 0.010` nats target) and preserving DFlash2 draft acceptance. The published coding preset selects the Extensa adapter; operators can explicitly choose `harness-hub/Qwen4-35B-A3B-pi-adapted` with `EXTENSA_LORA_REPO` as a fallback.
- **Why matched `B=8` DFlash2?** DFlash2 proposes blocks of up to 8 tokens and Extensa verifies every proposal against exact target probabilities (`--spec-relaxed` strictly OFF by default, 0% TVD bias). Distilling on Extensa's live NVFP4+LoRA hidden taps (`EXTENSA_PREFILL_FP4_TC=0`, parity-verified against decode) keeps acceptance aligned after quantization and LoRA merging.

---

## Hardware Auto-Tiering

| GPU Tier | Example GPUs | Expert Residency | Default KV (`--kv-mode auto`) | Decode CUDA Graphs | Practical `--ctx` |
|---|---|---|---|---|---|
| **8–10 GB** | RTX 5060 Laptop, RTX 4060 | Hybrid VRAM + pinned RAM (`--expert-store mmap` on 16 GB Linux hosts) | `int4` at `ctx >= 32K`, else `int8` | Off (hybrid) | `131072` (elastic up to `1M`) |
| **12–16 GB** | RTX 4060 Ti 16 GB, RTX 5070 Ti | Hybrid VRAM + pinned RAM | `int8` | Off (hybrid) | `131072` |
| **24 GB** | RTX 3090, RTX 4090 | All 10,240 experts in VRAM | `int8` | On (all-VRAM) | `131072` |
| **32 GB** | RTX 5090 | All 10,240 experts in VRAM | `int8` | On (all-VRAM) | `262144` |

---

## Benchmarks & Fidelity Receipts (`v1.0.0`)

All headline cells below are reserved for verified `v1.0.0` release-binary receipts from `tools/verify_v1.py` and `scripts/reproduce_v1.sh`. Every coding/decode benchmark runs with **lossless verification (`--spec-relaxed` OFF)** and **cold prompts (`EXTENSA_SUFFIX_CACHE=0`, `--prefix-cache-disk-mib 0`)**. Multi-turn suffix-cache editing (`EXTENSA_SUFFIX_CACHE=1`) is reported in its own row and never mixed into fresh coding numbers.

### RTX 5090 (32 GB, `sm_120a`, All-VRAM)

| Metric | Config | `v1.0.0` Measured |
|---|---|---:|
| **Plain B=1 Decode** (no `--dflash`) | `--effort off --temp 0.0`, all-VRAM CUDA graphs | `[TBD: FINAL_5090_PLAIN_TOKS]` tok/s |
| **Fresh Sampled Coding (`T=0.7`, cold)** | `coding_fresh_6prompt.json`, `--dflash`, `EXTENSA_SUFFIX_CACHE=0` | `[TBD: FINAL_5090_FRESH_SAMPLED_TOKS]` tok/s |
| **Greedy Coding (`T=0.0`, paired ABBA)** | `tools/bench_ab.py`, `--dflash`, `EXTENSA_SUFFIX_CACHE=0` | `[TBD: FINAL_5090_GREEDY_TOKS]` tok/s (`tau=[TBD: FINAL_5090_DFLASH_TAU]`) |
| **2-Turn Code Edit (separate track)** | Persistent `serve`, `EXTENSA_SUFFIX_CACHE=1` | `[TBD: FINAL_5090_2TURN_EDIT_TOKS]` tok/s |
| **Cold Prefill** | Prompt `[TBD: FINAL_5090_PREFILL_CTX]` tok, W4A4 grouped MoE | `[TBD: FINAL_5090_PREFILL_TOKS]` tok/s |
| **Long-Context NIAH** | `tools/niah_gen.py`, 3/3 passkeys | `[TBD: FINAL_5090_NIAH_RESULT]` |
| **Decode KLD vs BF16-dense + INT8 KV Gold** | `EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4; gate `<= 0.025` | `[TBD: FINAL_5090_KLD_DECODE]` (`[TBD: FINAL_5090_KLD_P95_MAX]`) |
| **Idle VRAM (`--lazy-start` / `--idle-sleep`)** | `nvidia-smi` compute-apps check | `0 MiB` (wake `[TBD: FINAL_5090_SLEEP_WAKE_SECS]` s) |

### RTX 5060 Laptop (8 GB, `sm_120a`, Hybrid VRAM + RAM)

| Metric | Config | `v1.0.0` Measured |
|---|---|---:|
| **Plain B=1 Decode** (no `--dflash`) | `--effort off --temp 0.0`, hybrid GPU+CPU MoE | `[TBD: FINAL_5060_PLAIN_TOKS]` tok/s |
| **Fresh Sampled Coding (`T=0.7`, cold)** | `coding_fresh_6prompt.json`, `--dflash`, `EXTENSA_SUFFIX_CACHE=0` | `[TBD: FINAL_5060_FRESH_SAMPLED_TOKS]` tok/s |
| **Greedy Coding (`T=0.0`, paired ABBA)** | `tools/bench_ab.py`, `--dflash`, `EXTENSA_SUFFIX_CACHE=0` | `[TBD: FINAL_5060_GREEDY_TOKS]` tok/s (`tau=[TBD: FINAL_5060_DFLASH_TAU]`) |
| **2-Turn Code Edit (separate track)** | Persistent `serve`, `EXTENSA_SUFFIX_CACHE=1` | `[TBD: FINAL_5060_2TURN_EDIT_TOKS]` tok/s |
| **Cold Prefill** | Prompt `[TBD: FINAL_5060_PREFILL_CTX]` tok, hybrid GPU+CPU | `[TBD: FINAL_5060_PREFILL_TOKS]` tok/s |
| **Long-Context NIAH** | `tools/niah_gen.py`, `--kv-mode int4`, 3/3 passkeys | `[TBD: FINAL_5060_NIAH_RESULT]` |
| **Decode KLD vs BF16-dense + INT8 KV Gold** | `EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4; gate `<= 0.025` | INT8 `[TBD: FINAL_5060_KLD_DECODE_INT8]` · INT4 `[TBD: FINAL_5060_KLD_DECODE_INT4]` (`[TBD: FINAL_5060_KLD_P95_MAX]`) |
| **Idle VRAM (`--lazy-start` / `--idle-sleep`)** | `nvidia-smi` compute-apps check | `0 MiB` (wake `[TBD: FINAL_5060_SLEEP_WAKE_SECS]` s) |

### Verify On Your Own GPU

Run the standalone zero-dependency bash verifier to check plain decode, DFlash2 speed, KLD against BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4), and 0 MiB sleep/wake on your machine:

```bash
./scripts/reproduce_v1.sh \
  --bin ./extensa \
  --model ~/.local/share/extensa/base \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --lora ~/.local/share/extensa/lora
```

For the full 6-track release harness (including paired ABBA and NIAH):

```bash
python3 tools/verify_v1.py --dry-run --out /tmp/plan
```

---

## Architecture Summary

- **Three-tier memory layout:** On 8 GB cards, packs dense weights (`Q6_32`), KV pages, DFlash2, and hot NVFP4 routed experts into VRAM; holds all 10,240 experts in pinned host RAM (or Linux `mmap` on 16 GB hosts); and reads the 19.1 GiB per-layer embedding (PLE) table from NVMe via `io_uring` (falling back to synchronous `pread()` when containers block `io_uring`, or IOCP on Windows). On `>= 24 GB` cards, keeps all 10,240 experts in VRAM, frees the host expert arena, and captures whole-step CUDA graphs.
- **Overlapped hybrid decode:** On hybrid GPUs, VRAM-resident routed experts run on CUDA Tensor Cores while AVX2/AVX-VNNI CPU workers evaluate cold misses in parallel and merge results inline.
- **Elastic paged KV & NVMe prefix cache:** Allocates 1,024-token INT4 or INT8 KV pages on demand without reserving static context VRAM upfront, spilling cold pages to host RAM and NVMe when needed. Shared system and multi-turn prefixes persist in a content-addressed lazy NVMe radix cache (zero SSD writes during active turns; flushed on idle, sleep, or shutdown).
- **Lossless prompt/output suffix reuse:** The prompt-and-output suffix automaton and shadow-view SAM reuse exact suffix matches as draft proposals, then verify them against the target. `V=16` is greedy `T=0` only; sampled `T>0` remains at `V<=8`. This implementation includes Apache-2.0 `qwengine 2.0` attribution.
- **HTTP server:** Implements `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/metrics`, and `/health`, with streaming tool calls, `<think>` separation, effort mapping, and JSON Schema grammar constraints.

---

## Honest Limitations

- **Single-request concurrency (`c=1`):** Requests are serialized by design. No continuous batching across clients.
- **CUDA-only for `v1.0.0`:** Requires an NVIDIA GPU (`sm_61`–`sm_121a`, `>= 8 GB` VRAM) and x86_64 host CPU with `AVX2`, `FMA`, and `F16C`.
- **Single model family:** Compiles only `qwen4_moe`. Adding another architecture requires a source build with a new model target.
- **No hosted GPU CI:** GitHub Actions compiles Linux CUDA 12.8 (`sm_89`), CUDA 13.1 (`sm_120a`), ASan/UBSan, Vulkan iGPU compile checks, and 3 Windows MSVC configs, and runs CPU/loopback tests. All GPU measurements are local hardware receipts.
- **Prebuilt glibc floor:** Linux release tarballs require glibc 2.39+ (Ubuntu 24.04+) and an installed CUDA runtime + cuBLAS. Older distros and `sm_61`–`sm_80` cards must build from source.
- **Determinism scope:** Bitwise repeatability applies only to `dump-logits` all-VRAM batched prefill (per `docs/STABILITY.md`). Hybrid CPU/GPU layouts, normal decode, and speculative verification can vary slightly across runs.
- **Experimental backends are off by default:** Intel NPU vision (`--enable-npu-vision`) and Vulkan iGPU MoE (`--enable-vk-igpu`) are opt-in at configure time and have no CI hardware coverage.

---

## Build From Source

Requires `g++` (C++20), `ninja`, `liburing`, `pcre2`, CUDA Toolkit (`13.1+` for `sm_120a` Blackwell release parity; `12.x` for `sm_61`–`sm_89`), and `python3` (used only by `configure.py`, never at runtime).

```bash
# Distro packages (pick one):
# Arch:          sudo pacman -S ninja liburing pcre2
# Ubuntu/Debian: sudo apt install ninja-build liburing-dev libpcre2-dev
# Fedora:        sudo dnf install ninja-build liburing-devel pcre2-devel

git clone https://github.com/dialectmaterial/extensa.git
cd extensa
python3 configure.py --models=qwen4_moe
ninja
./build/extensa-test --cpu-only
```

For headless or portable builds, specify the architecture explicitly:

```bash
python3 configure.py --models=qwen4_moe --cuda-arch=89 --portable
ninja
```

**Windows (native MSVC + Ninja + IOCP):** From an x64 Native Tools Command Prompt for VS 2022 (MSVC 14.4x; required for CUDA 12.8 because CUDA 12.8 `cudafe++` crashes on VS 2026 / MSVC 14.52 STL headers):

```bat
vcpkg install pcre2:x64-windows-static
python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
build\extensa-test.exe --cpu-only
```

---

## Documentation & License

- [`docs/STABILITY.md`](docs/STABILITY.md) — frozen `v1.0.0` CLI, HTTP API, metrics, and numerical fidelity contract
- [`docs/ENV.md`](docs/ENV.md) — `EXTENSA_*` environment variable reference (unstable tuning knobs)
- [`SECURITY.md`](SECURITY.md) — threat model, local binding defaults, and vulnerability reporting
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — build, test, and verification requirements
- [`docs/HISTORY.md`](docs/HISTORY.md) — milestone log and prior release receipts
- [`docs/SM61_DP4A_REPORT.md`](docs/SM61_DP4A_REPORT.md) — Pascal `sm_61` (GTX 1080) independent verification report

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for third-party acknowledgments.
