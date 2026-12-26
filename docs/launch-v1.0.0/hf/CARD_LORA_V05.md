---
base_model: Qwen/Qwen4-35B-A3B
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
language:
  - en
tags:
  - qwen4
  - qwen4-35b-a3b
  - lora
  - peft
  - coding-agent
  - tool-use
  - extensa
  - nvfp4
datasets:
  - "[TBD: FINAL_LORA_DATASETS_AND_LICENSES]"
---
<!-- DRAFT: do not publish. Replace all [TBD: ...] fields with verified receipts, provenance, and license checks, then run the pre-upload privacy check before upload. -->

# Qwen4-35B-A3B-Extensa-Coding-LoRA (`v05`)

An attention-only PEFT LoRA adapter (**40 projection pairs**, `r=32`, `alpha=64`, **`13.1 MiB` BF16**) for local single-user coding agents (Claude Code, Codex CLI, Pi, `omp`, OpenCode) running on quantized NVFP4 inference in [Extensa](https://github.com/dialectmaterial/extensa).

Extensa merges this adapter into the dense BF16 attention weights during model load, before dense quantization. It adds **0 MiB persistent VRAM** and **zero per-token adapter overhead** at decode time.

## Adapter Specification

| Field | Value |
|---|---|
| **Base model lineage** | `Qwen/Qwen4-35B-A3B` (Apache-2.0); starting checkpoint and any warm-start adapter will be disclosed below |
| **Primary quantized runtime target** | `RadixArk/Qwen4-35B-A3B-NVFP4` (Apache-2.0) |
| **Target modules (strictly 40 pairs)** | `model.language_model.layers.{3,7,11,15,19,23,27,31,35,39}.self_attn.{q,k,v,o}_proj` |
| **Untouched modules** | All 30 Gated DeltaNet (`linear_attn.*`) layers, all 40 shared experts, all 10,240 routed experts, embeddings, `lm_head` |
| **Rank / Alpha / Dropout** | `r = 32`, `lora_alpha = 64`, `dropout = 0.0`, `use_rslora = false` (`~6.88M` parameters) |
| **Weight format & size** | `BF16`, **`13.1 MiB`** (`adapter_model.safetensors`) |
| **SHA-256 (`adapter_model.safetensors`)** | `[TBD: FINAL_LORA_SHA256]` |
| **License** | `Apache-2.0` |

## Why Strictly 40 Full-Attention Pairs?

Earlier 250-pair adapters that also modified Qwen4's 30 recurrent Gated DeltaNet layers and 40 shared experts inflated Frobenius weight norm by 5.0× (24.6× squared energy), increased KL drift from the base policy, and lowered speculative acceptance downstream of DFlash2's hidden taps. Restricting updates to the 40 full-attention projections keeps KL divergence bounded (`<= 0.010` nats policy KL target), preserves recurrent state stability across long contexts, and keeps stock and matched DFlash2 acceptance intact.

## Usage

### With Extensa (recommended)

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4                      --local-dir ~/.local/share/extensa/base
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA --local-dir ~/.local/share/extensa/lora
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2     --local-dir ~/.local/share/extensa/dflash2-b8

extensa serve ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2-b8 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

Because this is a standard PEFT directory (`adapter_config.json` + `adapter_model.safetensors`), it also loads directly with Hugging Face `peft`, vLLM, or SGLang on `Qwen/Qwen4-35B-A3B`.

## Evaluation Gate (`v05` vs `pi-adapted` vs `base`)

The held-out comparison uses the 60-task Showdown and a separate 20-task general/math retention set. Populate pending slots from `tools/lora_eval_gate.py`, `tools/eval_kld.py`, and paired `tools/bench_ab.py` (`--spec-relaxed` OFF, `EXTENSA_SUFFIX_CACHE=0` for fresh prompts). Report wall-clock seconds per solved Showdown task, not only solve rate.

| Configuration | Showdown Coding (`n=60`) | General/Math Retention (`n=20`) | Wall-clock sec / solved task | Thinking Tokens vs Base | Policy KLD vs BF16 Base | Deploy KLD (`<= 0.025`) | Cross-Harness Tool Validity (CC / Codex) | Paired `T=0.7` Speed Δ (Stock DFlash2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base`** (`Qwen4-35B-A3B-NVFP4`) | `[TBD: BASE_SHOWDOWN_60]` | `[TBD: BASE_RETENTION_20]` | `[TBD: BASE_SEC_PER_SOLVE]` | `1.00×` | `0.0000` | `[TBD: FINAL_5090_KLD_DECODE]` | `[TBD: BASE_TOOL_VALIDITY]` *(base ref)* | `0.0%` |
| **`pi-adapted`** (`harness-hub/Qwen4-35B-A3B-pi-adapted`) | `[TBD: PI_SHOWDOWN_60]` | `[TBD: PI_RETENTION_20]` | `[TBD: PI_SEC_PER_SOLVE]` | `[TBD: PI_THINK_RATIO]` | `[TBD: PI_POLICY_KLD]` | `[TBD: PI_DEPLOY_KLD]` | `[TBD: PI_TOOL_VALIDITY]` *(pi ref)* | `[TBD: PI_SPEED_DELTA]` |
| **`v05`** (`Extensa-Coding-LoRA`) | `[TBD: V05_SHOWDOWN_60]` | `[TBD: V05_RETENTION_20]` | `[TBD: V05_SEC_PER_SOLVE]` | `[TBD: FINAL_LORA_V05_THINK_RATIO]` | `[TBD: FINAL_LORA_V05_POLICY_KLD]` | `[TBD: FINAL_LORA_V05_DEPLOY_KLD]` | `[TBD: FINAL_LORA_V05_TOOL_VALIDITY]` | `[TBD: FINAL_LORA_V05_SPEED_DELTA]` |

### Release Criteria

- **Policy KL anchor:** Mean forward KL `<= 0.010` nats (`p95 <= 0.050`) against BF16 `Qwen/Qwen4-35B-A3B`.
- **Deploy KLD gate:** Mean KLD `<= 0.025` nats (`tools/eval_kld.py`) against BF16-dense + INT8 KV gold (`EXTENSA_DENSE_BF16=1` on `Qwen4-35B-A3B-NVFP4`; routed experts remain NVFP4), with the same merged LoRA on both comparison paths.
- **Multi-harness hygiene:** `>= 99%` valid Claude Code and Codex tool calls, `0%` cross-harness schema leakage, `3/3` NIAH passkeys across 32K–256K, and monotonic `off < low < high < xhigh` effort scaling.
- **Speculative retention:** Stock DFlash2 paired ABBA `T=0.7` delta `>= -2.0%` and acceptance length `>= 0.97×`.

## Training Methodology & Data Disclosure

- **Starting checkpoint and lineage:** `[TBD: FINAL_LORA_STARTING_CHECKPOINT]`. Disclose any warm-start source (including `pi-adapted` if used); claim "trained from scratch" only if initialized directly from the base model.
- **Training objective & selection:** `[TBD: FINAL_LORA_WINNER_METHOD]` (report the selected winner and objective actually used).
- **Task stratification & decontamination:** The `lora_v05_hard_146` pack contains 120 coding tasks, 20 anchors, and 6 canaries. The final held-out evaluation is the separate 60-task Showdown plus 20-task general/math retention set; decontamination uses task slugs, repo blocklist, prompt hashes, 5-gram overlap, and Jaccard similarity `< 0.25`.
- **Public datasets & licenses:** `[TBD: FINAL_LORA_DATASETS_AND_LICENSES]`.
- **Pre-upload privacy gate:** Exported artifacts must pass the repository pre-upload privacy scanner with zero findings before publication.

## Limitations & Intended Use

Designed for single-user local coding-agent workflows. Inherits all limitations and failure modes of `Qwen/Qwen4-35B-A3B` and adds no separate safety fine-tuning. Always review generated patches and shell commands before execution.

## Compute Acknowledgment

A100 GPU training compute for the `v05` LoRA runs (`2× NVIDIA A100 80GB`) was provided by the **Leiden University ALICE HPC** facility. We gratefully acknowledge the Leiden University ALICE HPC team and infrastructure for making this open Apache-2.0 training run possible.
