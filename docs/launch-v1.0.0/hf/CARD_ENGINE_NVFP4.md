---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
pipeline_tag: text-generation
language:
  - en
tags:
  - qwen4
  - qwen4-35b-a3b
  - nvfp4
  - moe
  - cuda
  - extensa
  - local-inference
---
<!-- DRAFT: do not publish. Replace all [TBD: ...] fields with verified tools/verify_v1.py receipts and run the pre-upload privacy check before upload. -->

# Extensa `v1.0.0` — Runtime & NVFP4 Deployment Card for Qwen4-35B-A3B

This card documents deploying **Qwen4-35B-A3B** (`RadixArk/Qwen4-35B-A3B-NVFP4`, raw Hugging Face safetensors) with **Extensa `v1.0.0`**, a single-binary C++20/CUDA inference engine with zero Python at runtime.

Extensa loads raw safetensors directly—no GGUF conversion or proprietary repacking. On 8–16 GB GPUs it splits routed MoE experts across VRAM and host RAM while streaming per-layer embeddings from NVMe (`io_uring` / `pread` / IOCP). On 24–32 GB GPUs it holds all 10,240 experts in VRAM and runs whole-step CUDA graphs.

## Scope & Limits

- **Single-client local inference (`c=1`):** Concurrent HTTP requests queue sequentially. Not a multi-tenant batched server.
- **NVIDIA CUDA only (`v1.0.0`):** Supports `sm_61` through `sm_121a` (`>= 8 GB` VRAM) on Linux x86_64 and Windows x64 (MSVC). Prebuilt Linux tarballs target glibc 2.39+ for `sm_86`, `sm_89`, and `sm_120a`.
- **Single target model (`qwen4_moe`):** Compiled specifically for Qwen4 MoE; not a general-purpose multi-architecture runner.

## Artifact & Precision Profile

| Component | Source / Format | Details |
|---|---|---|
| **Engine** | `dialectmaterial/extensa` (`v1.0.0`, git `[TBD: FINAL_RELEASE_COMMIT_SHA]`) | Single C++20/CUDA binary, Apache-2.0 |
| **Target Weights** | `RadixArk/Qwen4-35B-A3B-NVFP4` (Apache-2.0) | Raw HF safetensors (`~44 GB` on disk); dense weights packed on load to `Q6_32` / FP8, routed experts kept in `NVFP4` |
| **Optional Coding LoRA** | `dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA` | 40-pair attention-only PEFT (`13.1 MiB` BF16), merged into dense weights on load (`0 MiB` persistent VRAM) |
| **Optional Drafter** | `dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2` | Drop-in `B=8` DFlash2 block drafter (`154 MiB` VRAM on 8 GB RTX 5060), lossless target verification |
| **KV Cache** | Elastic 1,024-token pages (`--kv-mode auto`) | Auto `int4` on `<= 10 GiB` GPUs at `--ctx >= 32768`, else `int8`; spills cold pages to RAM/NVMe |

### Release Tarball Digests

| Target | Archive | SHA-256 |
|---|---|---|
| RTX 50 / Blackwell (`sm_120a`, CUDA 13.1+) | `extensa-linux-x86_64-sm_120a.tar.gz` | `[TBD: FINAL_ENGINE_SHA256_SM120A]` |
| RTX 40 / Ada (`sm_89`, CUDA 12.8+) | `extensa-linux-x86_64-sm_89.tar.gz` | `[TBD: FINAL_ENGINE_SHA256_SM89]` |
| RTX 30 / Ampere (`sm_86`, CUDA 12.8+) | `extensa-linux-x86_64-sm_86.tar.gz` | `[TBD: FINAL_ENGINE_SHA256_SM86]` |

## Quick Start

```bash
# Install prebuilt binary + raw NVFP4 weights (no Python needed)
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash

# Verify local driver, CUDA runtime, CPU, and libraries
extensa doctor

# Serve OpenAI (/v1/chat/completions, /v1/responses) and Anthropic (/v1/messages) APIs
extensa serve ~/.local/share/extensa/base \
  --ctx 131072 --lazy-start --idle-sleep 300
```

Add `--lora ~/.local/share/extensa/lora --dflash ~/.local/share/extensa/dflash2-b8` to enable the `v05` coding LoRA and matched `B=8` DFlash2 drafter.

Wire a local coding agent without editing config files by hand:

```bash
extensa setup claude-code --ctx 131072 --apply   # also supports: pi, omp, codex, opencode
```

## Verified Hardware Receipts (`v1.0.0`)

All numbers below are measured with `--spec-relaxed` strictly OFF and cold prompts (`EXTENSA_SUFFIX_CACHE=0`, `--prefix-cache-disk-mib 0`). Multi-turn suffix-cache edits are kept on a separate row.

| Metric | RTX 5060 Laptop (8 GB, hybrid) | RTX 5090 (32 GB, all-VRAM) |
|---|---:|---:|
| **Plain B=1 Decode (no drafter)** | `[TBD: FINAL_5060_PLAIN_TOKS]` tok/s | `[TBD: FINAL_5090_PLAIN_TOKS]` tok/s |
| **Fresh Sampled Coding (`T=0.7`, `--dflash`)** | `[TBD: FINAL_5060_FRESH_SAMPLED_TOKS]` tok/s | `[TBD: FINAL_5090_FRESH_SAMPLED_TOKS]` tok/s |
| **Greedy Coding (`T=0.0`, paired ABBA)** | `[TBD: FINAL_5060_GREEDY_TOKS]` tok/s | `[TBD: FINAL_5090_GREEDY_TOKS]` tok/s |
| **2-Turn Code Edit (`EXTENSA_SUFFIX_CACHE=1`)** | `[TBD: FINAL_5060_2TURN_EDIT_TOKS]` tok/s | `[TBD: FINAL_5090_2TURN_EDIT_TOKS]` tok/s |
| **Cold Prefill** | `[TBD: FINAL_5060_PREFILL_TOKS]` tok/s (`[TBD: FINAL_5060_PREFILL_CTX]`) | `[TBD: FINAL_5090_PREFILL_TOKS]` tok/s (`[TBD: FINAL_5090_PREFILL_CTX]`) |
| **Long-Context NIAH (3/3 passkeys)** | `[TBD: FINAL_5060_NIAH_RESULT]` | `[TBD: FINAL_5090_NIAH_RESULT]` |
| **Decode KLD vs BF16-dense + INT8 KV Gold (`<= 0.025`)** | `EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4` (routed experts remain NVFP4); INT8 `[TBD: FINAL_5060_KLD_DECODE_INT8]` · INT4 `[TBD: FINAL_5060_KLD_DECODE_INT4]` | `[TBD: FINAL_5090_KLD_DECODE]` (`[TBD: FINAL_5090_KLD_P95_MAX]`) |
| **Idle VRAM (`--lazy-start` / `--idle-sleep`)** | `0 MiB` (wake `[TBD: FINAL_5060_SLEEP_WAKE_SECS]` s) | `0 MiB` (wake `[TBD: FINAL_5090_SLEEP_WAKE_SECS]` s) |

## Reproducibility

Anyone with an NVIDIA GPU and local weights can reproduce plain decode, DFlash2 speed, KLD vs BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4), and 0 MiB sleep/wake with:

```bash
./scripts/reproduce_v1.sh --bin ./extensa --model ~/.local/share/extensa/base --dflash ~/.local/share/extensa/dflash2-b8
```

For the full 6-track release verification protocol, see `tools/verify_v1.py` and `docs/STABILITY.md` in the Extensa repository.

## Safety, Privacy & Licensing

- **Model behavior:** Extensa serves the underlying `Qwen4-35B-A3B` weights without changing their safety alignment. Review generated code and commands before executing them.
- **Network binding:** `extensa serve` binds `127.0.0.1:8087` by default and warns if pointed at a non-loopback address without `--api-key-file`.
- **License:** Apache-2.0 for Extensa and `RadixArk/Qwen4-35B-A3B-NVFP4`.
