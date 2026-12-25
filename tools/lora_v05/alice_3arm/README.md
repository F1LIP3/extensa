# ALICE three-arm run

The bundle uses one process with balanced BF16 model parallelism on two A100s.
It inherits the v05 kit's partition and four-hour job budget. Check site
availability, account and memory class before submission. The generic A100
resource name assumes an 80 GB allocation. Slurm sends END and FAIL alerts.

From the repo root, with NumPy and Bash available, exercise the CPU fixtures
and the mock scheduler.

```bash
uv run --no-project --with numpy python tools/lora_v05/alice_3arm/run.py --self-test
```

For a live run activate the cluster environment first. Both login and batch
shells must resolve the same Python with NumPy, PyTorch, Accelerate, PEFT,
safetensors, a Transformers build supporting Qwen4 and TRL exposing
`trl.trainer.utils.selective_log_softmax`. The two existing v05 trainers
implement the losses. The RLVR step uses TRL for frozen token log probabilities.
Stage all inputs on shared storage. Batch jobs run offline.

```bash
export MODEL_DIR="$PWD/models/Qwen4-35B-A3B"
export PI_ADAPTER="$PWD/models/Qwen4-35B-A3B-pi-adapted"
export DATA_DIR="$PWD/rollouts_v05"
export OUT_DIR="$PWD/runs/three-arm-01"
python3 tools/lora_v05/alice_3arm/run.py --dry-run
bash tools/lora_v05/alice_3arm/submit.sh
```

Use the unquantized base with its matching `tokenizer-compat/` and the
Apache-2.0 `harness-hub/Qwen4-35B-A3B-pi-adapted` snapshot including its
model card. Retain its license and attribution when distributing derivatives.
Use fresh output directories. Provide live `dpo_pairs.jsonl` and
`grpo_groups.jsonl` from base-policy rollouts. Include independent
`probes.jsonl` with task_id, messages including an assistant response, effort
and optional tools. The bundled four short smoke probes allow a wiring check.
Use representative probes for model selection and reserve Showdown for evaluation.

The submitter runs preflight and chains four jobs with afterok. A failed
training gate or interruption blocks subsequent jobs. All training uses
40 attention projections, rank 32, alpha 64, batch 8, 4096 tokens and one epoch.

| Job | Starting weights | Objective | Learning rate | KL ceiling |
|---|---|---|---|---|
| A dpo | fresh base | EntroPO-DPO | 1.5e-5 | 0.010 |
| A rlvr | A dpo final | Dr.GRPO with centered binary verifier rewards on mixed groups | 5e-6 | 0.010 |
| B warm | pi-adapted | EntroPO-DPO | 3e-6 | 0.008 |
| C sweep | A rlvr and B warm | evaluate alpha 32, 48, 64, 80 | — | per arm |

The KL anchor is the frozen base throughout. Training gates use batch mean
KL. C rechecks each exported candidate using assistant-token forward KL
on probes and measures greedy generation throughput including prompt time.
See `$OUT_DIR/sweep/comparison.csv` and its sibling adapter directories.
Only eligible rows should enter the separate 60-case Pi, Claude Code and
Codex Showdown. HF throughput is a screening metric. Recheck speed on
Extensa and gate task success separately. The CPU test validates the adapter
file contract and mock CSV logic. It does not measure drift or speed.
