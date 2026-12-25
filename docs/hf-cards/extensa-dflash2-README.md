---
base_model:
  - Qwen/Qwen4-35B-A3B
  - dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA
license: apache-2.0
pipeline_tag: text-generation
language:
  - en
tags:
  - qwen4
  - qwen4-35b-a3b
  - dflash2
  - speculative-decoding
  - drafter
  - extensa
  - nvfp4
---
<!-- DRAFT: do not publish. Placeholders must be replaced with measured verify_v1.py receipt values, provenance and license review before upload. -->


# Qwen4-35B-A3B-Extensa-DFlash2

Drop-in **`B=8` NVFP4 4/6 QAT** matched DFlash2 block-diffusion speculative drafter (**`81` BF16 tensors**, **`154 MiB` VRAM** on an 8 GB RTX 5060) tuned for `RadixArk/Qwen4-35B-A3B-NVFP4` (unified `Q6_32` dense + `NVFP4` MoE) and `Extensa-Coding-LoRA` in [Extensa](https://github.com/dialectmaterial/extensa).

## Lossless Verification Guarantee

DFlash2 is a **proposal model only**. With Extensa's default lossless block verification (`--spec-relaxed` strictly OFF), every drafted block is verified against the exact target model probabilities — preserving the target distribution (`0%` TVD bias; greedy decoding remains target-exact).

## Architecture & Checkpoint Specifications

| Field | Value |
|---|---|
| **Format** | Drop-in DFlash2 checkpoint (`81` BF16 tensors in `model.safetensors`) |
| **Block size (`B`)** | `8` (verified window `B=8` on both 8 GB and 32 GB GPUs) |
| **Hidden taps** | `[19, 23, 27, 31, 35]` |
| **Target quantization** | NVFP4 4/6 MoE + unified `Q6_32` dense/`lm_head` (QAT-matched) |
| **Runtime VRAM footprint** | **`154 MiB`** on RTX 5060 Laptop 8 GB |
| **File size** | `[TBD — exact byte size from final model.safetensors]` |
| **SHA-256 (`model.safetensors`)** | `[TBD — populated on final release export]` |
| **License** | `Apache-2.0` |

## Quick Start (Extensa)

```bash
# 2-command install (recommended)
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash -s -- --preset coding --systemd
extensa setup claude-code --ctx 131072 --apply
```

Manual download and launch (also works as a drop-in drafter with `RadixArk/Qwen4-35B-A3B-NVFP4` without `--lora`):

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4                      --local-dir ~/.local/share/extensa/base
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2     --local-dir ~/.local/share/extensa/dflash2

extensa serve ~/.local/share/extensa/base \
  --dflash ~/.local/share/extensa/dflash2 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

## Hardware Receipts (Paired ABBA, Lossless, Cold Fresh Prompts)

All pending `v1.0.0` slots below will be populated strictly from paired `tools/bench_ab.py` / `tools/verify_v1.py` runs with `EXTENSA_SUFFIX_CACHE=0`, `--prefix-cache-disk-mib 0`, and `--spec-relaxed` strictly OFF.

| Hardware | Target | Drafter | Greedy `T=0.0` (tok/s) | Fresh Sampled `T=0.7` (tok/s) | Mean `tau` (tok/round) | 16K/32K Long-Ctx Δ |
|---|---|---|---:|---:|---:|---:|
| **RTX 5060 Laptop (8 GB)** | Base NVFP4 | `incoai/Qwen4-35B-A3B-DFlash2` | `[TBD]` | `[TBD]` | `[TBD]` | baseline |
| **RTX 5060 Laptop (8 GB)** | Base NVFP4 + LoRA | `Extensa-DFlash2` (`v1.0.0`) | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD]` | `[TBD]` |
| **RTX 5090 (32 GB)** | Base NVFP4 | `incoai/Qwen4-35B-A3B-DFlash2` | `833–851` *(eaba12e baseline)* | `~690` *(eaba12e baseline)* | `[TBD]` | baseline |
| **RTX 5090 (32 GB)** | Base NVFP4 + LoRA | `Extensa-DFlash2` (`v1.0.0`) | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD]` | `[TBD]` |

## Training Lineage & Methodology

- **Parent checkpoint:** `[TBD — exact parent DFlash2 repo ID, revision, and SHA-256]` (Apache-2.0).
- **Distillation source:** Offline distillation on live Extensa NVFP4+LoRA hidden states (`EXTENSA_PREFILL_FP4_TC=0`, W4A16 prefill parity-verified against decode `KLD <= 0.005`) with multi-temperature KL + CE + soft selector KL and NVFP4 4/6 QAT.
- **Privacy verification:** Staged exports must pass `python3 tools/check_hf_privacy.py <staging_dir>` with 0 findings before upload.

## Acknowledgments

Offline distillation and live NVFP4 verification were performed on local RTX 5090 / RTX 5060 hardware. The authors also acknowledge computational support from the **ALICE High Performance Computing (HPC)** facility of Leiden University.
