# ALICE three-arm run

The three upgraded training arms use one process with balanced BF16 model
parallelism on two A100s. They inherit the v05 kit's partition and four-hour
job budget. Check site availability, account and memory class before submission.
The generic A100 resource name assumes an 80 GB allocation. Slurm sends END
and FAIL alerts. The local preflights and DDP smoke test use CPU only.

From the repo root, with NumPy and Bash available, exercise the CPU fixtures
and the mock scheduler.

```bash
uv run --no-project --with numpy python tools/lora_v05/alice_3arm/run.py --self-test
```

For a live run activate the cluster environment first. Both login and batch
shells must resolve the same Python with NumPy, PyTorch, Accelerate, PEFT,
safetensors and a Transformers build supporting Qwen4. Stage all inputs on
shared storage. Batch jobs run offline. OPSD consumes verified fixes separately
from standard GRPO data.

```bash
export MODEL_DIR="$PWD/models/Qwen4-35B-A3B"
export PI_ADAPTER="$PWD/models/Qwen4-35B-A3B-pi-adapted"
export DATA_DIR="$PWD/rollouts_v05"
export OPSD_DATA="$DATA_DIR/opsd_reflections.jsonl"
export OUT_DIR="$PWD/runs/three-arm-01"
python3 tools/lora_v05/alice_3arm/run.py --dry-run
python3 tools/lora_v05/alice_3arm/run.py --arm opsd
python3 tools/lora_v05/alice_3arm/run.py --arm dapo
python3 tools/lora_v05/alice_3arm/run.py --arm qat
```

Use the unquantized base with its matching `tokenizer-compat/` and the
Apache-2.0 `harness-hub/Qwen4-35B-A3B-pi-adapted` snapshot including its
model card. Retain its license and attribution when distributing derivatives.
Use fresh output directories. Provide live `dpo_pairs.jsonl` and
`grpo_groups.jsonl` from base-policy rollouts. Include independent
`probes.jsonl` with task_id, messages including an assistant response, effort
and optional tools. The bundled four short smoke probes allow a wiring check.
Use representative probes for model selection and reserve Showdown for evaluation.

`submit.sh` runs preflight and chains OPSD, DAPO and QAT with `afterok`. A failed
training gate or interruption blocks subsequent jobs.

| Arm | Objective and mandatory guard |
|---|---|
| A — OPSD | Step-0 frozen teacher; forward KL only (`beta=0`), pointwise clipped at `tau`, hidden-state projection in `--kl-chunk-tokens` chunks |
| B — DAPO | Per-token normalized surrogate; `pass_reward - thinking_lambda * thinking_tokens`, with optional budget/cap |
| C — QAT | `(1-coef)*CE + coef*forward_KL`, `T=1` by default and no `T^2`; shared adapter-off teacher, student-only fake NVFP4 |

QAT checks frozen BF16 expert tensors before and after the teacher forward pass.
The two-step CPU smoke test compares single-process accumulated gradients with
two simulated DDP shards. Before packaging `alice_v05_ready.tar.gz`, run:

```bash
python3 tools/lora_v05/alice/train_opsd.py \
  --data "$OPSD_DATA" --dry-run-vram
python3 tools/lora_v05/alice/train_qat_distill.py \
  --data "$DATA_DIR/grpo_groups.jsonl" --ddp-smoke-test
```

The smoke test checks implementation equivalence, not real two-GPU NCCL
behavior or model quality. No local GPU training is performed by these tests.
