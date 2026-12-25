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
  - "[TBD — list exact public dataset repo IDs and licenses before upload]"
---
<!-- DRAFT: do not publish. Placeholders must be replaced with measured verify_v1.py receipt values, provenance and license review before upload. -->


# Qwen4-35B-A3B-Extensa-Coding-LoRA

Attention-only PEFT LoRA adapter (**40 pairs**, `self_attn.{q,k,v,o}_proj`, `r=32`, `alpha=64`, **`13.1 MiB` BF16**) for `Qwen/Qwen4-35B-A3B`, designed for local multi-turn coding agents (Claude Code, Codex CLI, Pi, `omp`, OpenCode) and quantized NVFP4 inference in [Extensa](https://github.com/dialectmaterial/extensa).

Merging happens on load in BF16 prior to dense quantization, adding **0 MiB persistent VRAM** during serving.

## Adapter Specification

| Field | Value |
|---|---|
| **Base model (lineage)** | `Qwen/Qwen4-35B-A3B` (Apache-2.0) |
| **Runtime quantized target** | `RadixArk/Qwen4-35B-A3B-NVFP4` (Apache-2.0) |
| **Architecture** | 40-pair attention-only LoRA (`self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`) |
| **Touched layers** | Full-attention layers only — Gated DeltaNet (`linear_attn.*`) and shared/routed experts are untouched |
| **Rank / Alpha** | `r = 32`, `lora_alpha = 64` |
| **Weight dtype & size** | `BF16`, **`13.1 MiB`** (`adapter_model.safetensors`) |
| **License** | `Apache-2.0` |

## Why Attention-Only?

Weight-space comparison against earlier 250-pair adapters showed that perturbing Qwen4's 30 recurrent Gated DeltaNet layers and 40 shared experts inflated Frobenius norm by 5.0× (24.6× squared energy), increased KL drift against the base distribution, and reduced speculative draft acceptance downstream of DFlash2's final hidden tap. Restricting adaptation strictly to the 40 full-attention projection pairs keeps KL drift tightly bounded (`policy KLD <= 0.010` nats target), preserves recurrent state stability, and maintains high speculative acceptance with DFlash2.

## Quick Start (Extensa)

```bash
# 2-command install (recommended)
curl -fsSL https://raw.githubusercontent.com/dialectmaterial/extensa/v1.0.0/install.sh | bash -s -- --preset coding --systemd
extensa setup claude-code --ctx 131072 --apply
```

Manual download and launch:

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4                      --local-dir ~/.local/share/extensa/base
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-Coding-LoRA --local-dir ~/.local/share/extensa/lora
hf download dialectmaterial/Qwen4-35B-A3B-Extensa-DFlash2     --local-dir ~/.local/share/extensa/dflash2

extensa serve ~/.local/share/extensa/base \
  --lora ~/.local/share/extensa/lora \
  --dflash ~/.local/share/extensa/dflash2 \
  --ctx 131072 --lazy-start --idle-sleep 300
```

This adapter is standard PEFT format (`adapter_config.json` + `adapter_model.safetensors`) and also loads with PEFT / vLLM / SGLang on `Qwen/Qwen4-35B-A3B`.

## Evaluation Gate (`v05` vs `pi-adapted` vs `base`)

All rows below are populated strictly from `tools/lora_eval_gate.py`, `tools/eval_kld.py`, and paired `tools/bench_ab.py` (`--spec-relaxed` OFF, `EXTENSA_SUFFIX_CACHE=0` for fresh coding).

| Configuration | Held-Out Coding (`n=150`, 50×3) | `off+low` Subset | SWE-bench Pro Hard 51 | Thinking Tokens vs Base | Policy KLD (vs BF16 Base) | Deploy KLD (`<= 0.025`) | Cross-Harness Tool Validity (CC/Codex) | Paired `T=0.7` Speed Δ (Stock DFlash2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base`** (`Qwen4-35B-A3B-NVFP4`) | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD]` | `[TBD]` | `1.00×` | `0.0000` | `[TBD]` | `[TBD]` | `0.0%` |
| **`pi-adapted`** (`harness-hub/Qwen4-35B-A3B-pi-adapted`) | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD]` | `[TBD]` | `[TBD]` | `0.0068` *(ref audit)* | `[TBD]` | `[TBD]` | `-1.6%` *(ref audit)* |
| **`v05`** (`Extensa-Coding-LoRA`) | `[TBD — populated by tools/verify_v1.py on release binary]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

### Dual KLD & Cross-Harness Release Criteria

- **Policy KLD:** `<= 0.010` nats mean (`p95 <= 0.050`) vs BF16 base.
- **Deploy KLD:** `<= 0.025` nats mean (`eval_kld.py` release gate) on quantized NVFP4 + LoRA.
- **Cross-harness gate:** `>= 99%` valid Claude Code and Codex tool calls (`0%` cross-harness schema leakage), `3/3` NIAH at 32K–256K, and strict `off < low < high < xhigh` reasoning effort monotonicity.
- **Speculative retention:** Stock DFlash2 `T=0.7` paired ABBA delta `>= -2.0%` and acceptance length `>= 0.97×`.

## Dataset & Methodology Disclosure

- **Lineage:** Trained from scratch on `Qwen/Qwen4-35B-A3B` (Apache-2.0) — no weights copied from third-party LoRA adapters.
- **Training objective:** `[TBD — finalize primary Iterative EntroPO-DPO+RPO vs Dr.GRPO challenger details and exact KL anchor before release]`.
- **Environment & schema mix:** `[TBD — disclose exact public environment counts, multi-harness tool schema mix, filtering criteria, and license compatibility confirming Apache-2.0 redistribution]`.
- **Privacy verification:** Staged exports must pass `python3 tools/check_hf_privacy.py <staging_dir>` with 0 findings before upload.

## Limitations & Intended Use

Intended for single-user local coding-agent assistance. Inherits base model limitations and is not separately safety-realigned beyond base behavior. Verify generated code, shell commands, and diffs before applying them to sensitive systems.

## Acknowledgments

The authors acknowledge computational support from the **ALICE High Performance Computing (HPC)** facility of Leiden University.
