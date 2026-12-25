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
| `train_drgrpo_challenger.py` | **CHALLENGER:** 1-epoch Dr.GRPO + DAPO Clip-Higher (`0.20/0.28`) on the exact same rollout pool |
| `svd_soup.py` | Zero-cost intra-basin SVD-denoised `r=32` souping (rejects cross-family orthogonal soups) |
| `sanitize_adapter.py` | Pins `base_model_name_or_path` to `Qwen/Qwen4-35B-A3B` and fails non-zero on leaks |
| `submit_v05_alice.slurm` | Manual Slurm script (`--mail-type=END,FAIL`, `--signal=B:USR1@180`, zero polling) |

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
