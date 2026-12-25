# Extensa `v05` ALICE `2×80 GB A100` Training Kit

> **Compute Acknowledgment:** Training scripts in this directory target **Leiden University
> ALICE HPC** (`2× NVIDIA A100 80GB`, `~160 GiB` host RAM with CPU-offloaded Layer-2 PLE
> table, 4-hour Slurm segments).

## Locked LoRA Specification

- **Target modules:** Strictly **40 full-attention pairs ONLY** —
  `model.language_model.layers.{3,7,11,15,19,23,27,31,35,39}.self_attn.{q,k,v,o}_proj`.
  **ZERO** Gated DeltaNet (`linear_attn`) or `shared_expert` modules.
- **Rank / Alpha:** `r = 32`, `lora_alpha = 64`, `dropout = 0.0`, `use_rslora = False`
  (`~6.88M` params, `~13.1 MiB` BF16).
- **KL Anchor:** Exact full-vocab forward-KL to `Qwen/Qwen4-35B-A3B` with
  `KL* = 0.006` nats/tok and hard early-stop ceiling `<= 0.010`.
- **Reasoning tokens:** Unmasked native Qwen4 `<think>...</think>` tokens.

## Scripts

| File | Role |
|---|---|
| `train_entropo_dpo.py` | **PRIMARY:** Iterative EntroPO-DPO + RPO + forward-KL (`~45 GiB/A100` two-pass backward) |
| `train_drgrpo_challenger.py` | **ARM B:** Dr.GRPO + DAPO per-token normalization, Clip-Higher (`0.20/0.28`), and thinking-token reward shaping |
| `train_opsd.py` | **ARM A:** On-policy self-distillation, frozen step-0 teacher, forward KL only, pointwise-clipped at configurable `tau` |
| `train_qat_distill.py` | **ARM C:** Shared adapter-off teacher, student-only fake NVFP4 quantization, exact CE + forward-KL objective |
| `distillation.py` | CPU-testable loss math, chunked KL projection, expert immutability guard, and two-shard gradient smoke test |
| `svd_soup.py` | Zero-cost intra-basin SVD-denoised `r=32` souping (rejects cross-family orthogonal soups) |
| `sanitize_adapter.py` | Pins `base_model_name_or_path` to `Qwen/Qwen4-35B-A3B` and fails non-zero on leaks |
| `submit_v05_alice.slurm` | Manual Slurm script (`--mail-type=END,FAIL`, `--signal=B:USR1@180`, zero polling) |

## Upgraded Arms and Guardrails

- **A — OPSD:** Only verified-fix examples are accepted. The teacher is the fixed step-0 base
  (or a frozen `teacher` copy of the supplied initial adapter), runs under `torch.no_grad()`,
  and never generates. The objective is `mean_n(sum_v(min(p_T * (log_p_T-log_p_S), tau)))`;
  negative clipped values are retained. `lm_head` projection is streamed over
  `--kl-chunk-tokens` hidden-state chunks rather than allocating full-sequence vocabulary logits.
- **B — DAPO:** Token surrogate sums are normalized over all active assistant tokens in a
  group. The configurable reward is `pass_reward - thinking_lambda * charged_thinking_tokens`;
  `--thinking-target-budget` and `--thinking-cap` are optional. Metrics include raw/shaped
  reward, thinking-token count, and token-normalized loss.
- **C — QAT:** The teacher uses the same model with adapters and fake quantization disabled
  under `no_grad`; the student uses LoRA plus groupwise NVFP4 E2M1 fake quantization on the
  40 target attention projections. Loss is exactly
  `(1-coef)*CE + coef*forward_KL(p_T || p_S)` (default `coef=0.5`, `T=1`, no `T^2`).
  Frozen BF16 expert tensors are checksummed before training and rechecked bitwise after
  every teacher pass. CPU preflight compares two-step single-process and two-shard gradients.
- Before creating `alice_v05_ready.tar.gz`, the `bundle` stage runs OPSD `--dry-run-vram`
  and QAT `--ddp-smoke-test`. The VRAM preflight reports CUDA peak allocation when available
  and otherwise reports the bounded synthetic chunk-logit estimate.

OPSD input is a decontaminated `opsd_reflections.jsonl` containing rollout messages and a
`reference_fix` object marked `"verified": true`; set `OPSD_DATA` if it is stored elsewhere.
QAT and DAPO consume the rollout `grpo_groups.jsonl`.

## Manual Upload & Slurm Submission Workflow

No automated SSH polling loops are used anywhere. Run each transfer and submission manually:

```bash
# 1. Upload scripts and filtered Electra rollout JSONL manually:
scp -r tools/lora_v05/alice alice:"\$ALICE_WORKDIR/tools/lora_v05/"
scp rollouts_v05/dpo_pairs.jsonl rollouts_v05/grpo_groups.jsonl alice:"\$ALICE_WORKDIR/rollouts_v05/"

# 2. On ALICE login node, export paths and chain jobs with --dependency=afterok:
export ALICE_WORKDIR="/path/to/your/extensa-v05"
export MODEL_DIR="$ALICE_WORKDIR/models/Qwen4-35B-A3B"
export DATA_DIR="$ALICE_WORKDIR/rollouts_v05"
export OUT_DIR="$ALICE_WORKDIR/runs"

J0=$(STAGE=gate0 sbatch --parsable "$ALICE_WORKDIR/tools/lora_v05/alice/submit_v05_alice.slurm")
J1=$(STAGE=dpo   sbatch --parsable --dependency=afterok:$J0 "$ALICE_WORKDIR/tools/lora_v05/alice/submit_v05_alice.slurm")
J2=$(STAGE=grpo  sbatch --parsable --dependency=afterok:$J0 "$ALICE_WORKDIR/tools/lora_v05/alice/submit_v05_alice.slurm")

# Wait for Slurm END,FAIL email notifications — do not poll!

# 3. After picking 2+ intra-basin checkpoints from the winner:
SOUP_CKPTS="$OUT_DIR/v05_entropo_dpo/ckpt-00060 $OUT_DIR/v05_entropo_dpo/ckpt-00080" \
  STAGE=soup sbatch "$ALICE_WORKDIR/tools/lora_v05/alice/submit_v05_alice.slurm"

# 4. Pull back the sanitized 13.1 MiB adapter manually and re-verify before HF upload:
scp -r alice:"\$ALICE_WORKDIR/runs/v05_soup_r32" ./v05_soup_r32
python3 tools/lora_v05/alice/sanitize_adapter.py ./v05_soup_r32
```

## Upgraded ARM Submission

For the OPSD arm, provide verified fix records separately from ordinary rollouts:
`$DATA_DIR/opsd_reflections.jsonl`. Run stages manually; each stage uses both allocated
A100s and Slurm `afterok` dependencies:

```bash
A=$(STAGE=opsd sbatch --parsable submit_v05_alice.slurm)
B=$(STAGE=dapo sbatch --parsable --dependency=afterok:$A submit_v05_alice.slurm)
C=$(STAGE=qat  sbatch --parsable --dependency=afterok:$B submit_v05_alice.slurm)
STAGE=bundle sbatch --parsable --dependency=afterok:$C submit_v05_alice.slurm
```

The `bundle` stage re-runs the OPSD chunked-memory estimate and QAT two-shard gradient smoke
test before writing `$OUT_DIR/alice_v05_ready.tar.gz`. It does not transfer files or submit
jobs automatically.
