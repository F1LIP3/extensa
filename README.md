<p align="center">
  <img src="assets/descartes-extensa-hero.png" alt="Extensa — Descartes halftone banner" width="100%">
</p>

<p align="center">
  <em>"This world, that is, the whole universe of corporeal substance, has no limits to its extension."</em><br>
  — René Descartes, <em>Principles of Philosophy</em>, Part II, §21 (1644)
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-222222?style=flat-square" alt="Apache-2.0"></a>
  <a href="https://github.com/dialectmaterial/extensa/releases/latest"><img src="https://img.shields.io/github/v/release/dialectmaterial/extensa?style=flat-square&color=222222&label=release" alt="Latest Release"></a>
  <a href="configure.py"><img src="https://img.shields.io/badge/CUDA-sm__61%20%E2%86%92%20sm__121a%20%C2%B7%208%20GB%20VRAM-222222?style=flat-square" alt="CUDA sm_61 to sm_121a · 8 GB VRAM"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#components">Components</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#contributing--help-wanted">Contributing</a>
</p>

**Extensa `v1.0.0`** is a local AI coding stack for **Qwen4-35B-A3B** — engine, coding LoRA, and speculative drafter built together as one system. Up to **1,542 tok/s** on an RTX 5090 and **432 tok/s** on an 8 GB laptop GPU at 131K context. Support for **NemoChonk Nano** is currently underway.

<a id="components"></a>

![Three components. One Extensa.](assets/stack-system.png)

- **01 · [Extensa Engine](https://github.com/dialectmaterial/extensa)** — Native C++/CUDA runtime that loads raw [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) Hugging Face weights directly with no conversion. Scales from an 8 GB laptop GPU to a 32 GB workstation, serving OpenAI and Anthropic APIs.
- **02 · [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA)** — A 45 MiB coding adapter trained from scratch to keep long agent sessions on track, cutting 30-turn coding loops and finishing tasks 22% faster at zero extra VRAM.
- **03 · [Extensa Drafter](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2)** — A quantization-aware speculative drafter verified losslessly against the target model, nearly tripling 8 GB laptop decode speed (`2.73×`) and tuned to pair with the Coding LoRA.

## Quick Start

Linux x86_64 · NVIDIA GPU (8 GB+ VRAM) · 16 GB+ RAM (32 GB recommended) · ~56 GB free disk

```bash
# 1. Install Extensa v1.0.0 and the full coding stack
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash -s -- --preset coding

# 2. Start the server
~/.local/bin/extensa serve ~/.local/share/extensa/base \
  --ctx 131072 --lazy-start --idle-sleep 300 \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8

# 3. Connect Claude Code
~/.local/bin/extensa setup claude-code --ctx 131072 --apply
```

Serves on `http://127.0.0.1:8087` (`qwen4-35b-a3b`) one request at a time. Connect Pi, Oh My Pi, Codex CLI, or OpenCode with `extensa setup <agent> --ctx 131072 --apply`, or run `extensa doctor` to check your setup.

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8087" ANTHROPIC_API_KEY="local-extensa"
export OPENAI_BASE_URL="http://127.0.0.1:8087/v1"  OPENAI_API_KEY="local-extensa"
```

<details>
<summary>Exact system requirements (drivers, CUDA, libraries, Windows &amp; source builds)</summary>

- **OS & CPU:** Linux x86_64 (`glibc 2.39+`), CPU with `AVX2`, `FMA`, and `F16C` (`AVX-VNNI` auto-detected).
- **System libraries:** `liburing2` and `libpcre2-8-0` (falls back to synchronous `pread()` in containers whose seccomp profile blocks `io_uring`).
- **Prebuilt GPU binaries (8 GB+ VRAM):**
  - RTX 30 (`sm_86`) and RTX 40 (`sm_89`): **NVIDIA driver 570+** with **CUDA 12.8 runtime & cuBLAS**.
  - RTX 50 (`sm_120a`): **NVIDIA driver 580+** with **CUDA 13.1 runtime & cuBLAS**.
- **Other GPUs & Windows:** Older/datacenter GPUs (`sm_61`–`sm_80`, `sm_90a`/`sm_100a`/`sm_103a`/`sm_121a`) and [Windows](docs/WINDOWS.md) (native MSVC + Ninja + IOCP, 32 GB RAM recommended — avoid WSL2 for full speed) build from source.
- **RAM & disk:** 16 GB RAM min on Linux (32 GB recommended; add `--expert-store mmap` below 30 GB RAM, which `install.sh` includes automatically), ~56 GB free disk (~75 GB on `<30 GB` RAM hosts for the mmap expert store). Pass `--buffered-ple` on filesystems without `O_DIRECT` (ZFS, overlayfs, tmpfs, WSL2).
- **Installer options:** Omit `--preset coding` for base weights only, or pass `--binary-only` for just the binary. `install.sh` uses `hf` when installed and falls back to plain `curl` otherwise. Pass `--kv-mode int4` on `>=12 GB` GPUs to reproduce the INT4 benchmarks below.

</details>

<details>
<summary>Manual download, build from source &amp; Windows MSVC</summary>

### Manual weight download (without `install.sh`)

Install the `extensa` binary from [GitHub Releases](https://github.com/dialectmaterial/extensa/releases/tag/v1.0.0) or build from source below, then pull raw Hugging Face safetensors with `hf` (`huggingface_hub >= 0.34`; older installs can use `huggingface-cli download`, or Python-free `./install.sh --fetch base|lora|dflash2-b8`). No GGUF conversion or repacking is needed (omit `--lora` to run plain base NVFP4):

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4                  --local-dir ~/.local/share/extensa/base
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA    --local-dir ~/.local/share/extensa/lora
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2 --local-dir ~/.local/share/extensa/dflash2-b8

./build/extensa serve ~/.local/share/extensa/base \
  --ctx 131072 --lazy-start --idle-sleep 300 \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8
```

### Build from source (Linux)

Requires CUDA Toolkit (`13.0+` for Blackwell source builds — `13.1+` for `sm_120a` release parity, `13.4+` for Blackwell PTX L2 cache hints — or `12.x` for `sm_61`–`sm_89`), `g++` (C++20), `ninja`, `liburing`, `pcre2`, and `python3` (for `configure.py` only, never at runtime):

```bash
# Distro packages (pick one):
# Arch / Omarchy: sudo pacman -S ninja liburing pcre2
# Ubuntu / Debian: sudo apt install ninja-build liburing-dev libpcre2-dev
# Fedora:         sudo dnf install ninja-build liburing-devel pcre2-devel

git clone --branch v1.0.0 https://github.com/dialectmaterial/extensa.git && cd extensa
python3 configure.py --models=qwen4_moe
ninja
```

For headless or portable builds, pass `--cuda-arch` explicitly (for example `python3 configure.py --models=qwen4_moe --cuda-arch=89 --portable`).

### Build from source (Windows native MSVC)

Full walkthrough in [`docs/WINDOWS.md`](docs/WINDOWS.md). Open an **x64 Native Tools Command Prompt for VS 2022** (MSVC 14.4x; required for CUDA 12.8 because CUDA 12.8 `cudafe++` crashes on VS 2026 / MSVC 14.52 STL headers):

```bat
vcpkg install pcre2:x64-windows-static
python configure.py --models=qwen4_moe --static --pcre2-dir C:\vcpkg\installed\x64-windows-static
ninja
build\extensa-test.exe --cpu-only
```

Run `build\extensa-test.exe` without `--cpu-only` to include GPU parity tests. For a dynamic `/MD` build, install `pcre2:x64-windows` and omit `--static`.

</details>

<details>
<summary>Connect other coding agents &amp; OpenAI / Anthropic SDKs</summary>

Both `serve` and `setup` default to `16384` tokens — pass the same `--ctx` to both (e.g. `--ctx 131072`).

`extensa setup` configures **Pi**, **Oh My Pi (`omp`)**, **Claude Code**, **Codex CLI**, and **OpenCode** with zero external dependencies (dry-run preview by default, atomic `0600` writes on POSIX, refuses to overwrite conflicting entries unless `--force` is passed). For `omp`, it targets `~/.omp/agent/models.yml` (falling back to legacy `models.json` only when `models.yml` does not exist). JSON configs are parsed as strict JSON — JSONC comments (such as in `opencode.json`) are rejected cleanly without modifying the file:

```bash
~/.local/bin/extensa setup --list
~/.local/bin/extensa setup <pi|omp|claude-code|codex|opencode> --ctx 131072          # dry-run preview
~/.local/bin/extensa setup <pi|omp|claude-code|codex|opencode> --ctx 131072 --apply  # apply (--check / --uninstall supported)
```

Pass `--api-key-file PATH` to `extensa serve` if you want server-side Bearer / `x-api-key` authentication.

</details>

## Benchmarks

Full `v1.0.0` stack on **Qwen4-35B-A3B** at 131K context (`INT4 KV`, `7.3 GB` peak VRAM on the 8 GB laptop):

| Workload | RTX 5090 (32 GB) | RTX 5060 Laptop (8 GB) |
|---|---:|---:|
| **Code editing** | **1,481 tok/s** *(peak 1,542)* | **391 tok/s** *(peak 432)* |
| **Coding from scratch** | **825–892 tok/s** | **235–243 tok/s** |
| **General chat** | **631–690 tok/s** | **154 tok/s** *(peak 208)* |
| **Long-context prefill (15.7K)** | **29,482 tok/s** *(peak 29,641)* | **5,947 tok/s** *(peak 5,973)* |

All decode speeds use exact lossless verification (`--spec-relaxed` off) and pass numerical fidelity (`KLD <= 0.025`). Full drafter and coding-agent evaluations live on the [Extensa Drafter](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2) and [Extensa Coding LoRA](https://huggingface.co/dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA) model cards.

<details>
<summary><strong>Verification, reproduction &amp; methodology</strong></summary>

### Persistent Server Receipts (`v1.0.0`, `ctx=131072`, `effort=off`, lossless `--spec-relaxed` off)

| Hardware | Workload (`extensa serve`, full coding stack) | Average | Peak | Notes |
|---|---|---:|---:|---|
| **RTX 5090 (32 GB)** | Code editing (`T=0.0`, 6 edits × 512 tok, `SUFFIX=1`) | **1,481.2 tok/s** | **1,542.1 tok/s** | `INT4 KV` (`7.21` tok/rnd, `22,868 MiB`) · `1,471.5` avg / `1,525.9` peak on default `INT8 KV` |
| **RTX 5090 (32 GB)** | Code editing (`T=0.7`, 6 edits × 512 tok, `SUFFIX=1`) | **1,447.8 tok/s** | **1,477.9 tok/s** | `INT4 KV` (`7.31` tok/rnd) · `1,448.8` avg / `1,520.5` peak on default `INT8 KV` |
| **RTX 5090 (32 GB)** | Single-turn coding (`T=0.0` / `T=0.7`, 512 tok, `SUFFIX=0`) | **886.7 / 846.5 tok/s** | — | 6 coding prompts (`INT4 KV`); 256-tok `T=0.7` coding `824.5` (`+5.3%` vs `782.9` base), 12-prompt `715.1` (`+4.3%`) |
| **RTX 5090 (32 GB)** | Cold prefill scaling (`2K / 4K / 8K / 12K / 15.7K`, `INT4 KV`) | **29,481.9 tok/s** | **29,641.2 tok/s** | 15.7K (`534.8 ms`) · `2K 19.7K`, `4K 25.7K`, `8K 29.0K`, `12K 29.2K` · `28,026.7` avg at 15.7K on `INT8 KV` |
| **RTX 5060 Laptop (8 GB)** | Code editing (`T=0.0`, 4 edits × 512 tok, `SUFFIX=1`) | **390.6 tok/s** | **432.3 tok/s** | `INT4 KV` (`10.39` avg / `12.1` max tok/rnd, `7,320 MiB` peak VRAM) |
| **RTX 5060 Laptop (8 GB)** | Code editing (`T=0.7`, 4 edits × 512 tok, `SUFFIX=1`) | **394.0 tok/s** | **411.3 tok/s** | `INT4 KV` (`7.37` avg / `7.46` max tok/rnd) |
| **RTX 5060 Laptop (8 GB)** | Single-turn coding (`T=0.0` / `T=0.7`, 6 prompts × 512 tok) | **243.3 / 234.6 tok/s** | **290.5 / 246.4 tok/s** | `3.75 / 3.66` tok/rnd (`INT4 KV`) |
| **RTX 5060 Laptop (8 GB)** | General chat (`chat_6prompt.json`, `T=0.7` / `T=0.0`, 6 prompts × 256 tok) | **153.6 / 150.1 tok/s** | **200.5 / 208.3 tok/s** | `2.81 / 2.98` tok/rnd (`ctx=1048576`, `INT4 KV`, lossless) |
| **RTX 5060 Laptop (8 GB)** | Cold prefill scaling (`4K / 8K / 15.7K`, `INT4 KV`) | **5,947.1 tok/s** | **5,973.2 tok/s** | 15.7K (`2.65 s`; `5,782.5` cold / `5,973.2` warm expert profile in `generate`) · `4K 5,175`, `8K 5,743` |

### Dual-GPU Verification (`reproduce_v1.sh`)

Full coding stack (`--lora` + `--dflash`, `ctx=131072`, `kv_mode=int4`, `EXTENSA_SUFFIX_CACHE=0`, lossless `--spec-relaxed` off; Tracks 1–2 time a cold single-prompt `extensa generate` of 256 tokens with `effort=off`):

| Metric (`reproduce_v1.sh`, full `v1.0.0` stack) | RTX 5060 Laptop (8 GB VRAM) | RTX 5090 (32 GB VRAM) |
|---|---:|---:|
| Plain decode (`B=1`, `T=0.0`, no drafter) | 85.37 tok/s | 416.83 tok/s |
| **With Extensa Drafter (`T=0.0`, greedy)** | **232.67 tok/s (2.73×)** | **759.63 tok/s (1.82×)** |
| **With Extensa Drafter (`T=0.7`, sampled)** | **254.36 tok/s** | **706.41 tok/s** |
| Tokens/round (`T=0.0` / `T=0.7`) | 3.43 / 3.92 | 3.70 / 3.39 |
| Acceptance (`accepted / proposed`, `T=0.0` / `T=0.7`) | 63.2% / 69.3% | 60.2% / 56.5% |
| KLD vs BF16-dense + NVFP4-MoE + INT8 KV gold (`3,321` rows, mean gate `<= 0.025`) | **PASS** (`0.02131` / p95 `0.0965` / max `1.6330` · top-1 `96.1%`, top-5 `100.0%`) | **PASS** (`0.01966` / p95 `0.0911` / max `1.1423` · top-1 `95.6%`, top-5 `99.94%`) |
| Peak VRAM (`ctx=131072`) | 7,318 MiB | 22,792 MiB |
| Lazy-start / idle-sleep VRAM (wake time) | 0 / 0 MiB (~4 s) | 0 / 0 MiB (~2 s) |

Reproduce on your own NVIDIA GPU (inference itself is zero-Python; Track 3 KLD scoring uses `python3` stdlib or NumPy, or pass `--skip-kld`; passing `--kv-mode int4` explicitly since `reproduce_v1.sh` defaults to `auto`):

```bash
./scripts/reproduce_v1.sh \
  --model ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --kv-mode int4 --ctx 131072
```

### Methodology & Audit Disclosures

- **Coding LoRA agent benchmark (`lora-showdown-v1`):** On 60 held-out coding tasks across Pi, Claude Code, and Codex (pre-`v1.0.0` showdown build with 5-tap drafter), Extensa Coding LoRA cuts 30-turn cap failures from `7/60 → 0/60` on the same build (`p = 0.013`; `16/180 → 1/120` across all three base runs combined, approximate Fisher `p = 0.002` because repeats share the same 60 tasks across two engine builds) and lowers median solve time on solved tasks from `82.3 s → 64.3 s` (`−22%`, unpaired across solved subsets), with **Pass@1 unchanged** (`71.7%` base vs `70.0%` 2-seed LoRA).
- **CUDA 13.5 local build vs CUDA 13.1 release tarball:** All speed and fidelity receipts above were measured on local **CUDA 13.5** source builds of `v1.0.0` (identical inference code to the `v1.0.0` release tag). Prebuilt Linux `sm_120a` release tarballs build on **CUDA 13.1**, where Blackwell PTX L2 cache hints in `l2.cuh` (`EXTENSA_L2_HINTS`) require CUDA `>= 13.4`.
- **Lossless verify & KLD gold:** With `--spec-relaxed` off, speculative verification preserves the exact output distribution of the deployed quantized model (individual sampled runs can still differ at `T>0`). The KLD row measures engine dense-weight and INT4 KV quantization drift against a reference pass (`EXTENSA_DENSE_BF16=1`, BF16 dense weights + INT8 KV, with routed MoE experts kept in NVFP4), not drafter error.
- **Determinism scope:** Bitwise determinism applies specifically to `dump-logits` all-VRAM batched prefill (see [`docs/STABILITY.md`](docs/STABILITY.md)); hybrid layouts, normal decode, and speculative verification can vary across runs.
- **CI & local hardware disclosure:** GitHub Actions compiles Linux CUDA 12.8 `sm_89`, CUDA 13.1 `sm_120a`, ASan/UBSan, Vulkan iGPU compile checks, and 3 Windows MSVC configs, and runs CPU/loopback tests — there is no hosted GPU CI runner, so all GPU receipts above are local hardware measurements.
- **Reproducible tools:** [`scripts/reproduce_v1.sh`](scripts/reproduce_v1.sh) (local GPU verifier; `python3` used for Track 3 KLD scoring), [`tools/bench_suite.py`](tools/bench_suite.py) (`--frozen-profile`), [`tools/bench_ab.py`](tools/bench_ab.py) (interleaved `A/B/B/A`), [`tools/eval_kld.py`](tools/eval_kld.py) (`mean`/`p95`/`max` vs `EXTENSA_DENSE_BF16=1`), and [`tools/lora_eval_gate.py`](tools/lora_eval_gate.py).

</details>

## How It Works

- **8 GB to 32 GB without weight conversion:** Loads raw Hugging Face safetensors directly. On 8–16 GB cards it keeps hot MoE experts in VRAM, computes cold misses concurrently on the CPU, and streams per-layer embeddings from NVMe; on 24–32 GB cards all experts stay resident in VRAM.
- **Lossless speculative decoding:** Pairs the quantization-aware DFlash2 drafter with an online prompt-lookup suffix matcher and verifies every proposed block against the exact target distribution.
- **Zero-VRAM coding LoRA:** Merges the 45 MiB PEFT adapter straight into the dense BF16 weights on load, adding no persistent VRAM or per-token decode overhead.
- **Elastic 1M context & quiet on-demand serving:** Allocates paged INT4/INT8 KV cache in 1K-token blocks, caches shared prefixes on NVMe with zero active-turn disk writes, and loads on demand, freeing VRAM when idle.

<details>
<summary><strong>CLI reference, HTTP endpoints, environment knobs &amp; experimental backends</strong></summary>

### Subcommands & One-Shot Examples

```bash
./build/extensa generate ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --prompt "Write a C++20 lock-free ring buffer." --effort low --temp 0.0 --max-tokens 512

./build/extensa doctor
./build/extensa inspect ~/.local/share/extensa/base --ctx 16384
./build/extensa tokenize ~/.local/share/extensa/base --prompt "Hello"
./build/extensa dump-logits ~/.local/share/extensa/base --prompt-file prompt.txt --rows-from 0 --out out.f32
./build/extensa --version
./build/extensa-test              # full unit & GPU parity suite (--cpu-only for host-only)
```

### Core CLI Flags (`serve`, `generate`, `setup`)

| Flag | Default | Description |
|---|---|---|
| `--dflash <dir>` | none | Path to `dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2` (or compatible DFlash2) drafter checkpoint. A load failure warns and disables speculation |
| `--lora <dir>` / `--lora-scale <F>` | none / `1.0` | Merge a PEFT LoRA adapter (such as `dialectmaterial/Qwen4-35B-A3B-Extensa-LoRA`) into BF16 dense weights on load (`0 MiB` extra persistent VRAM or decode overhead after merge) |
| `--lora-allow-unapplied` | off | Skip unsupported routed-expert tensors and validate all remaining LoRA targets |
| `--ctx <N>` | `16384` | Maximum context length (elastic demand-paged KV + host/NVMe spill up to `1M`) |
| `--kv-mode auto\|int8\|int4` | `auto` | Auto-selects `int4` on `<= 10 GiB` VRAM at `--ctx >= 32768`, else `int8` |
| `--spec-window <N>` / `--spec-relaxed <TAU[/H]>` | `8` / off | Max DFlash2 verify window (suffix cache widens to `16` at `T=0.0`); opt-in non-exact relaxed accept |
| `--effort <level>` | `low` | Reasoning effort: `off\|none\|disabled`, `minimal\|low`, `medium\|high`, `xhigh\|max`, or `[0,1]` (Qwen4 folds to 4 levels) |
| `--expert-profile <PATH>` | XDG cache | Override warm expert profile path (default `$XDG_CACHE_HOME/extensa/warm-cache/<model>[_<lora>]-<hash>.bin`, legacy read fallback `<model_dir>/.extensa-warm-cache.bin`) |
| `--deterministic-promotions` | off | Opt-in synchronous expert promotions drain during `generate` (removes cache-timing races; does not guarantee bit-exact text across batched GPU reductions) |
| `--rows-from <N>` | `0` | Write logit rows `>= N` only in `dump-logits` (shrinks long-context dumps) |
| `--temp` / `--top-p` / `--top-k` / `--rep-penalty` / `--seed` | `0.0` (`0.7` serve) / `0.95` / `40` / `1.0` / `42` | On-GPU sampling and deterministic Philox4x32-10 RNG controls |
| `--json-object` / `--json-schema <PATH>` | off | Compiled PDA grammar enforcement with forced-token speculation (`generate`) |
| `--host` / `--port` / `--model-name` | `127.0.0.1` / `8087` / `qwen4-35b-a3b` | Server bind address, port, and advertised `/v1/models` ID (`serve`) |
| `--api-key-file <PATH>` / `--cors-origin <ORIGIN>` | none / off | Constant-time Bearer / `x-api-key` auth on `/v1/*` and `/metrics`; opt-in CORS |
| `--lazy-start` | off | Listen immediately at `0 MiB` VRAM and load on the first inference request |
| `--idle-sleep <SEC>` | `0` (off) | Release `100%` of VRAM after `SEC` idle seconds (retains host expert RAM by default for fast wake; `EXTENSA_FAST_LOAD=0` frees host RAM too); auto-wake on request |
| `--sse-keepalive-ms <N>` | `15000` | SSE `: keepalive` comment period during cold load and streaming prefill (`0` disables, `serve`) |
| `--dashboard` | off | Enable the embedded real-time web dashboard at `http://HOST:PORT/dashboard` (`serve` only; `404` when off). Single-file UI baked into the binary — no external assets or CDN |
| `--prefix-cache-disk-mib <N>` / `--prefix-cache-dir <PATH>` | auto (`2048` in `serve` if `>= 16 GiB` free) | Lazy page-deduped NVMe Radix Prefix Cache (`0` to disable; `$XDG_CACHE_HOME/extensa/prefix-cache`) |
| `--expert-store ram\|mmap` / `--expert-store-path <PATH>` | `ram` | Linux-only `mmap` fallback for `<30 GB` RAM hosts (`MADV_WILLNEED` prefetched) |
| `--vram-headroom <MiB>` / `--ple-cache-mb <N>` | `64` / auto | VRAM desktop reserve and in-RAM PLE row cache (1–256 MiB) |
| `--buffered-ple` / `--direct-ple` | auto | Force buffered or direct PLE reads for `load-test`, `generate`, and `serve` |
| `setup <agent> [--dry-run\|--apply\|--check\|--uninstall]` | `--dry-run` | Wire `pi`, `omp`, `claude-code`, `codex`, or `opencode` (`--force`, `--url`, `--model`, `--provider`, `--api-key`, `--ctx`, `--config-path`) |

Qwen4 automatically uses buffered PLE reads with RAM-backed experts when the host has at least 48 GiB total RAM and 32 GiB available, or at least 28 GiB total RAM and 22 GiB available on all-VRAM (`>= 24 GiB`) GPUs. The row cache defaults to 256 MiB under those conditions. With `--direct-ple`, mmap experts, or less memory, it defaults to 64 MiB (8 MiB below 24 GiB total RAM). Use `--ple-cache-mb` to set the size independently.

### HTTP Endpoints (`extensa serve`)

- `POST /v1/chat/completions` — OpenAI Chat Completions (SSE streaming with prefill `: keepalive` comments, `<think>` separation, `reasoning_effort`, streaming `tool_calls`, forced `tool_choice`, `response_format` JSON / JSON Schema, exact SSE `stop` sequences).
- `POST /v1/responses` — OpenAI Responses API (used by Codex CLI).
- `POST /v1/messages` & `POST /v1/messages/count_tokens` — Anthropic Messages API (SSE event stream with prefill `: keepalive` comments, `thinking`, `output_config.effort`, streaming `tool_use` / `tool_result`, multimodal inputs, `x-api-key` auth).
- `GET /v1/models` — Non-blocking model metadata plus `capabilities` (`version: 1`, `kv_vram_cap_pages`, `kv_page_tokens`; the two KV fields are `null` while asleep/unhealthy).
- `GET /metrics` — Live JSON telemetry (VRAM slots, hit rates, speculation stats, prefix-cache dedup, `capabilities`).
- `GET /dashboard` — Embedded real-time web dashboard (opt-in via `serve --dashboard`; `404` when off). Throughput, queue saturation, memory pressure, MoE routing, GPU health, and a request ledger; ARIA-accessible, polls `/metrics`.
- `GET /health` · `GET /` — Non-blocking liveness and sleep-state probe.

### Key Environment Overrides & Experimental Backends

- Runtime tuning: `EXTENSA_CPU_THREADS`, `EXTENSA_DENSE_BF16=1` (gold KLD reference), `EXTENSA_VRAM_HEADROOM_MIB`, `EXTENSA_MAX_VRAM_SLOTS`, `EXTENSA_KV_NVME_SPILL`, `EXTENSA_PREFIX_CACHE_WRITE_MODE=lazy|eager`, `EXTENSA_IOURING_WORKERS`.
- **Experimental backends (OFF by default, opt-in at configure time, no CI hardware coverage):**
  - Intel NPU Vision (`configure.py --enable-npu-vision`, `EXTENSA_NPU_VISION=1`): runs Qwen4 ViT via runtime-loaded `libopenvino_c.so` with `0 MiB` VRAM.
  - Vulkan iGPU MoE (`configure.py --enable-vk-igpu`, `EXTENSA_IGPU=1`): offloads a fraction of CPU MoE misses to an integrated GPU (`subgroupSize=32`); CI compile coverage only.

</details>

## Contributing / Help Wanted

- **No GPU needed:** Pick up a [`no-gpu-needed`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3Ano-gpu-needed) or [`good first issue`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) issue across the server, CLI, `extensa setup`, docs, and tests. Verify with `python3 configure.py --models=qwen4_moe --cuda-arch=89 --portable && ninja && ./build/extensa-test --cpu-only`.
- **Have different hardware?** Share a benchmark receipt in [GitHub Discussions](https://github.com/dialectmaterial/extensa/discussions) using `./scripts/reproduce_v1.sh` on Linux or [`tools/bench_suite.py`](tools/bench_suite.py) on Windows, or browse [`help wanted`](https://github.com/dialectmaterial/extensa/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the build, KLD fidelity, and paired A/B speed receipt checklist.

## Documentation & License

- [`docs/STABILITY.md`](docs/STABILITY.md) — frozen `v1.0.0` CLI, HTTP API, metrics, and fidelity contract
- [`docs/WINDOWS.md`](docs/WINDOWS.md) — native Windows (MSVC + Ninja + IOCP) build, run, and tuning guide
- [`docs/ENV.md`](docs/ENV.md) — full `EXTENSA_*` environment variable reference
- [`SECURITY.md`](SECURITY.md) — trust model, network exposure, and vulnerability reporting
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — build, test, and verification receipt requirements
- [`llms.txt`](llms.txt) — concise machine-readable onboarding guide for agents and tools
- [`AGENTS.md`](AGENTS.md) — architecture principles, build/test commands, and source map
- [`docs/HISTORY.md`](docs/HISTORY.md) — chronological milestone log and release receipts
- [`docs/SM61_DP4A_REPORT.md`](docs/SM61_DP4A_REPORT.md) — independent Pascal `sm_61` (GTX 1080) report

Licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for architectural acknowledgments.
