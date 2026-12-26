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
  - qat
  - extensa
  - nvfp4
---
<!-- DRAFT: do not publish. Replace all [TBD: ...] fields with verified receipts and run the pre-upload privacy check before upload. -->

# Qwen4-35B-A3B-Extensa-DFlash2 (`B=8`, NVFP4 4/6 QAT)

A drop-in **`B=8` DFlash2** block-diffusion speculative drafter (**`81` BF16 tensors**, **`154 MiB` VRAM** on an 8 GB RTX 5060) distilled and quantization-aware trained (NVFP4 4/6 QAT) specifically for `RadixArk/Qwen4-35B-A3B-NVFP4` (unified `Q6_32` dense + `NVFP4` MoE) paired with `Extensa-Coding-LoRA` in [Extensa](https://github.com/dialectmaterial/extensa).

## Lossless Verification Contract

DFlash2 only proposes candidate tokens. With Extensa's default speculative verifier (`--spec-relaxed` strictly OFF), every proposed block is verified against exact target model probabilities. Greedy decoding (`T=0.0`) remains target-exact, and sampled decoding (`T>0`) preserves the exact target distribution (`0%` TVD bias).

## Checkpoint Specification

| Field | Value |
|---|---|
| **Format** | Drop-in DFlash2 safetensors (`81` BF16 tensors in `model.safetensors` + `config.json`) |
| **Block size (`B`)** | `8` (verify window `B=8` on both 8 GB hybrid and 32 GB all-VRAM GPUs) |
| **Target hidden taps** | Layers `[19, 23, 27, 31, 35]` |
| **Quantization match** | NVFP4 4/6 MoE + unified `Q6_32` dense/`lm_head` QAT-matched |
| **Runtime VRAM footprint** | **`154 MiB`** on RTX 5060 Laptop 8 GB |
| **Checkpoint size** | `[TBD: FINAL_DFLASH_FILE_BYTES]` |
| **SHA-256 (`model.safetensors`)** | `[TBD: FINAL_DFLASH_SHA256]` |
| **Parent checkpoint lineage** | `[TBD: FINAL_DFLASH_PARENT_REPO_REV_SHA]` (Apache-2.0) |
| **License** | `Apache-2.0` |

## Usage

### With Extensa (full coding stack)

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4                      --local-dir ~/.local/share/extensa/base
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA --local-dir ~/.local/share/extensa/lora
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2     --local-dir ~/.local/share/extensa/dflash2-b8

extensa serve ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

This checkpoint is also drop-in compatible with plain `RadixArk/Qwen4-35B-A3B-NVFP4` (omit `--lora`). If a drafter directory fails to load, Extensa logs a warning and falls back to standard decode without speculation.

## Paired Hardware Receipts (Lossless, Cold Fresh Prompts)

Every measurement below uses paired interleaved `tools/bench_ab.py` / `tools/verify_v1.py` runs with `EXTENSA_SUFFIX_CACHE=0`, `--prefix-cache-disk-mib 0`, and `--spec-relaxed` OFF.

| Hardware | Target Stack | Drafter | Greedy `T=0.0` (tok/s) | Fresh Sampled `T=0.7` (tok/s) | Mean `tau` (tok/round) | 16K/32K Long-Ctx Δ |
|---|---|---|---:|---:|---:|---:|
| **RTX 5060 Laptop (8 GB)** | Base NVFP4 | Stock `B=8` DFlash2 | `[TBD: FINAL_5060_DFLASH_STOCK_GREEDY_TOKS]` | `[TBD: FINAL_5060_DFLASH_STOCK_SAMPLED_TOKS]` | `[TBD: FINAL_5060_DFLASH_STOCK_TAU]` | baseline |
| **RTX 5060 Laptop (8 GB)** | Base NVFP4 + `v05` LoRA | `Extensa-DFlash2` (`v1.0.0`) | `[TBD: FINAL_5060_GREEDY_TOKS]` | `[TBD: FINAL_5060_FRESH_SAMPLED_TOKS]` | `[TBD: FINAL_5060_DFLASH_TAU]` | `[TBD: FINAL_5060_DFLASH_LONGCTX_DELTA]` |
| **RTX 5090 (32 GB)** | Base NVFP4 | Stock `B=8` DFlash2 | `[TBD: FINAL_5090_DFLASH_STOCK_GREEDY_TOKS]` | `[TBD: FINAL_5090_DFLASH_STOCK_SAMPLED_TOKS]` | `[TBD: FINAL_5090_DFLASH_STOCK_TAU]` | baseline |
| **RTX 5090 (32 GB)** | Base NVFP4 + `v05` LoRA | `Extensa-DFlash2` (`v1.0.0`) | `[TBD: FINAL_5090_GREEDY_TOKS]` | `[TBD: FINAL_5090_FRESH_SAMPLED_TOKS]` | `[TBD: FINAL_5090_DFLASH_TAU]` | `[TBD: FINAL_5090_DFLASH_LONGCTX_DELTA]` |

## Training & QAT Details

- **Hidden-state capture:** Offline distillation shards (`EXTHID01`) dumped directly from `extensa dump-hidden` on the live quantized NVFP4 + `Q6_32` + LoRA target with `EXTENSA_PREFILL_FP4_TC=0` (W4A16 prefill, parity-gated against decode to `KLD <= 0.005` via `tools/verify_dump_hidden_parity.py`).
- **Objective:** Multi-temperature KL (`T=0.7` and `T=1.0`) + argmax CE + top-16 soft candidate-selector KL + anchor L2 pull to the warm-start checkpoint, trained with NVFP4 4/6 straight-through QAT and EMA (`tools/train_dflash2_local.py`).
- **Selection:** Pre-QAT BF16 and post-QAT snapshots are gated head-to-head via paired ABBA (`[TBD: FINAL_DFLASH_QAT_CHECKPOINT_NOTES]`).
- **Privacy check:** Exported staging directory must pass the repository pre-upload privacy scanner with zero findings before publication.

## Scope & Limitations

- Only speeds up `Qwen4-35B-A3B` targets; incompatible with other model architectures or vocabularies.
- Acceptance length depends on prompt predictability (code edits and structured text accept longer blocks than high-entropy creative text).
- Does not change target model output quality or safety properties when `--spec-relaxed` is off.

## Acknowledgments

Offline distillation and live NVFP4 verification ran on local NVIDIA consumer GPUs (RTX 5090 and RTX 5060 Laptop). Upstream LoRA training compute was supported by the **Leiden University ALICE HPC** facility.
