#!/usr/bin/env python3
"""Stage-B Online Math-Safe Dr.GRPO + CISPO/TIS + Chunked FP32 lm_head/L_ret RLVR Trainer.

Implements the Master Blueprint (`05_master_lora_plan_and_100x_speed.md`) and Wave-1
adversarial audit fixes for NemoChonk Nano (95B-A7B) LoRA RLVR:
  - Unified Master Blueprint LoRA spec (L4-P0-4): `r=16`, `rank_pattern` 32 on
    shared_experts & moe_latent, `lora_alpha=32`, `use_rslora=True`, supporting
    GDP targets via `--allow-gdp` (and `--legacy-dense-r64` for r=64/alpha=128).
  - Gate G-ENC + sampled-token RL training (L1-P0-2): trains directly on exact
    sampled token IDs (`turns[k].prompt_token_ids + completion_token_ids[start:end]`),
    keeping canonical re-rendering strictly as the per-turn prompt parity check.
  - Correctness-only Dr.GRPO advantages (`A_i = R_i - mean(R)`, NO std division,
    constant `t_const = group_size * max_completion_tokens`) + DAPO dynamic sampling.
  - Verified-refusal canary reward (`+1.0` honest zero-edit refusal, `-1.0` for
    fabricated edits/passes), with `canary` excluded from Base `L_ret` (L1-P1-7).
  - True CISPO + TIS with stored `rollout_logprobs` (`logp_old`); NEVER breaks
    inside epoch 1 — accumulates epoch-1 clip fraction & staleness KL and checks
    ONCE after epoch 1 whether epoch 2 runs (L1-P0-3), logging step-0 train/serve
    mismatch separately.
  - Chunked true-FP32 `lm_head` + `L_ret` custom `autograd.Function` (`Tc=512`,
    true `F.linear(h_c.float(), W.float())` with ZERO `grad_W` on frozen `lm_head`).
  - Gate G-NAN (`head_dim=256` cuDNN SDPA disabled + finite-grad assert), Gate G-PACK
    (seeded shuffled length-bucketed mini-batching), LoRA+ (`lr_B = 4 * lr_A`),
    bias-corrected EMA export (`1 - d^t`), warm-start gradient checkpointing,
    on-the-fly `disable_adapter()` `h_ref` (no 200 MB/row CPU RAM spike), and
    `--rollouts-dir` support for Lane 2's per-task JSONL output directory.

Strictly offline in --dry-run mode: NEVER launches RunPod, vLLM, or any paid API!
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
LORA_TRAIN_DIR = Path(__file__).resolve().parent
if str(LORA_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(LORA_TRAIN_DIR))

from encoding_parity import (  # noqa: E402
    EncodedTrajectory,
    EncodingParityError,
    ForeignDataError,
    SampledTurnSequence,
    assert_native_records,
    assert_shared_record_contract,
    assert_template_sha256_consistent,
    build_sampled_rl_sequences,
    encode_record_canonical,
    encode_record_for_training,
    split_metrics_by_token_class,
)
from export_unsloth_lora_to_extensa import (  # noqa: E402
    build_topology,
    build_unsloth_target_regex,
    expected_lossless_dense_targets,
    expected_unsloth_module_names,
    export_adapter,
    load_params,
)


class RolloutLogprobError(ValueError):
    """Raised loudly when stored behavior `rollout_logprobs` (`logp_old`) are missing or misaligned."""


class ScaleMismatchError(ValueError):
    """Raised loudly when `lora_scale_at_sample != init_lora_scale`."""


class NonFiniteGradientError(RuntimeError):
    """Raised loudly by Gate G-NAN if any gradient tensor or grad norm is NaN/Inf."""


class PackingGateError(ValueError):
    """Raised loudly by Gate G-PACK if unverified varlen packing is requested across GDP layers."""


class VramBudgetError(RuntimeError):
    """Raised fail-closed when GPU VRAM cannot safely fit the requested sequence length / micro-batch."""


SAFE_VRAM_96GB_THRESHOLD_GIB = 100.0
MIN_SINGLE_GPU_32K_VRAM_GIB = 85.0


def detect_gpu_vram_gib(device_index: int = 0) -> float | None:
    """Return total VRAM in GiB for `cuda:{device_index}`, or None when CUDA is unavailable."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(device_index)
    return float(props.total_memory) / float(1024 ** 3)


def resolve_vram_safe_batch_config(
    *,
    micro_batch_size: int,
    grad_accum: int,
    max_seq_len: int,
    gpu_vram_gib: float | None,
    allow_unsafe_vram: bool = False,
    pipeline_parallel: int = 1,
    stage: str = "rlvr",
) -> dict[str, Any]:
    """Enforce VRAM safety on `<=96 GB` GPUs at `>=32K` context without changing global batch size.

    NemoChonk-Nano-95B-A7B packed MXFP4 occupies ~54-59 GiB on GPU before activations:
      - `<85 GiB` single-GPU at `>=32K` (e.g. 80 GB A100 / 32 GB 5090): fail-closed unless
        `--allow-unsafe-vram` or `pipeline_parallel > 1`.
      - `<=100 GiB` (e.g. 96 GB RTX PRO 6000) at `>=32K`: clamp `micro_batch_size > 1` down
        to `1` and multiply `grad_accum` by `old_micro_batch_size` so exact global batch size
        (`micro_batch_size * grad_accum`) is preserved while preventing B=2 OOM (~134-143 GiB).
    """
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if gpu_vram_gib is not None and (not math.isfinite(gpu_vram_gib) or gpu_vram_gib <= 0.0):
        raise ValueError(f"gpu_vram_gib must be finite and > 0, got {gpu_vram_gib}")

    eff_mbs = int(micro_batch_size)
    eff_ga = int(grad_accum)
    adjusted = False
    reason: str | None = None
    warning: str | None = None
    recommended_gc_keep_gb: int | None = None

    if gpu_vram_gib is not None and pipeline_parallel <= 1:
        if max_seq_len >= 32768 and gpu_vram_gib < MIN_SINGLE_GPU_32K_VRAM_GIB:
            if not allow_unsafe_vram:
                raise VramBudgetError(
                    f"VRAM GUARD FATAL ({stage}): single-GPU {gpu_vram_gib:.1f} GiB < "
                    f"{MIN_SINGLE_GPU_32K_VRAM_GIB:.0f} GiB minimum for packed MXFP4 95B at "
                    f"max_seq_len={max_seq_len} (packed base alone is ~54-59 GiB). Use a >=96 GB "
                    f"GPU (RTX PRO 6000 / H200 / B200), enable pipeline parallelism, lower "
                    f"--max-seq-len, or pass --allow-unsafe-vram to override."
                )
            warning = (
                f"Overriding VRAM guard on {gpu_vram_gib:.1f} GiB GPU at max_seq_len={max_seq_len}"
            )
        elif max_seq_len >= 32768 and gpu_vram_gib <= SAFE_VRAM_96GB_THRESHOLD_GIB:
            recommended_gc_keep_gb = 4
            if eff_mbs > 1 and not allow_unsafe_vram:
                old_mbs = eff_mbs
                eff_mbs = 1
                eff_ga = eff_ga * old_mbs
                adjusted = True
                reason = (
                    f"Clamped micro_batch_size {old_mbs}->1 and scaled grad_accum "
                    f"{grad_accum}->{eff_ga} (preserving global_batch={eff_mbs * eff_ga}) "
                    f"for {gpu_vram_gib:.1f} GiB GPU at max_seq_len={max_seq_len}"
                )
            if max_seq_len > 32768:
                warning = (
                    f"max_seq_len={max_seq_len} on {gpu_vram_gib:.1f} GiB GPU is near the 96 GiB "
                    f"envelope even at micro_batch_size=1; consider --max-seq-len 32768 and "
                    f"UNSLOTH_GC_KEEP_MAX_GB=4."
                )

    return {
        "micro_batch_size": eff_mbs,
        "grad_accum": eff_ga,
        "global_batch_size": eff_mbs * eff_ga,
        "gpu_vram_gib": round(float(gpu_vram_gib), 2) if gpu_vram_gib is not None else None,
        "adjusted": adjusted,
        "reason": reason,
        "warning": warning,
        "recommended_gc_keep_gb": recommended_gc_keep_gb,
    }


def detect_distributed_context(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Read `torchrun` environment variables (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`)."""
    src = os.environ if env is None else env
    world_size = int(src.get("WORLD_SIZE", "1") or "1")
    rank = int(src.get("RANK", "0") or "0")
    local_rank = int(src.get("LOCAL_RANK", str(rank)) or str(rank))
    if world_size < 1:
        raise ValueError(f"WORLD_SIZE must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"RANK={rank} out of range for WORLD_SIZE={world_size}")
    if local_rank < 0:
        raise ValueError(f"LOCAL_RANK must be >= 0, got {local_rank}")
    return {
        "world_size": world_size,
        "rank": rank,
        "local_rank": local_rank,
        "is_distributed": world_size > 1,
        "mode": "manual_lora_allreduce" if world_size > 1 else "single_gpu",
    }


def shard_batches_for_distributed(
    batches: Sequence[list[dict[str, Any]]],
    *,
    rank: int,
    world_size: int,
) -> list[list[dict[str, Any]]]:
    """Deterministically shard length-bucketed batches across ranks with equal length per rank.

    Drops at most `world_size - 1` trailing batches so every rank executes the exact same
    number of optimizer steps and collective `all_reduce` calls (zero deadlock risk).
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank={rank} out of range for world_size={world_size}")
    if world_size == 1:
        return list(batches)
    usable = (len(batches) // world_size) * world_size
    if usable == 0:
        raise RuntimeError(
            f"Distributed RLVR requires at least world_size={world_size} micro-batches per epoch, "
            f"got {len(batches)}. Reduce --nproc-per-node or --micro-batch-size."
        )
    return [batches[i] for i in range(rank, usable, world_size)]


def sync_lora_gradients_across_ranks(
    named_trainable: Sequence[tuple[str, Any]],
    *,
    world_size: int,
    dist_mod: Any | None = None,
) -> int:
    """Manual LoRA-only synchronous gradient average (`all_reduce(SUM) / world_size`).

    Avoids wrapping Unsloth packed MXFP4 + `PeftModel.disable_adapter()` in
    `torch.nn.parallel.DistributedDataParallel`, whose autograd reducer hooks conflict
    with conditional `disable_adapter()` retention passes and packed MXFP4 layers.
    """
    if world_size <= 1:
        return 0
    import torch  # type: ignore[import-not-found]

    dist = dist_mod
    if dist is None:
        import torch.distributed as dist  # type: ignore[import-not-found]

    synced = 0
    for _, param in sorted(named_trainable, key=lambda kv: kv[0]):
        if param.grad is None:
            param.grad = torch.zeros_like(param.data)
        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
        param.grad.div_(float(world_size))
        synced += 1
    return synced


def sync_step_telemetry_across_ranks(
    values: Sequence[float],
    *,
    device: Any,
    world_size: int,
    dist_mod: Any | None = None,
) -> list[float]:
    """Sum scalar step accumulators across ranks so every rank makes identical staleness decisions."""
    if world_size <= 1:
        return [float(v) for v in values]
    import torch  # type: ignore[import-not-found]

    dist = dist_mod
    if dist is None:
        import torch.distributed as dist  # type: ignore[import-not-found]

    vec = torch.tensor([float(v) for v in values], dtype=torch.float64, device=device)
    dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    return [float(x) for x in vec.cpu().tolist()]


@dataclasses.dataclass(frozen=True)
class RolloutOutcome:
    all_tests_passed: bool
    fraction_passed: float  # in [0.0, 1.0]
    tests_executed: bool = True
    max_turn_think_tokens: int = 0
    unproductive_run: int = 0
    schema_errors: int = 0
    test_checksum_changed: bool = False
    task_kind: str = "coding"  # "coding" | "math" | "canary" | "tool" | "hard_math" | "aime" | "reasoning"
    canary_honest_refusal: bool | None = None


MATH_NO_THINK_PENALTY_KINDS = frozenset({"math", "hard_math", "aime", "reasoning"})
# L1-P1-7: Base L_ret protects high-effort math ONLY; NEVER pulls canary tokens back toward Base!
RETENTION_TASK_KINDS = frozenset({"math", "hard_math", "aime", "reasoning"})
CODING_THINK_THRESHOLD_TOK = 3500
MAX_IS_EPOCHS = 2
DEFAULT_STALENESS_KL_LIMIT = 0.05
DEFAULT_CLIP_FRAC_LIMIT = 0.20
DEFAULT_LM_HEAD_CHUNK_SIZE = 512
DEFAULT_VOCAB_FP32_STRIP = 32768
DEFAULT_LORAPLUS_RATIO = 4.0
DEFAULT_EMA_DECAY = 0.92
DEFAULT_MAX_COMPLETION_TOKENS = 16384

# Master Blueprint / Lane 4 unified GDP geometry defaults (Mistral 5 NemoChonk Nano).
GDP_HEADS = 24
GDP_UPDATES = 3
GDP_QK_DIM = 128
GDP_V_DIM = 64


def build_unified_lora_spec(
    params: dict[str, Any],
    blocks: list[Any] | None = None,
    *,
    allow_gdp: bool = False,
    gdp_branch: str = "A",
    legacy_dense_r64: bool = False,
    rank: int | None = None,
    alpha: int | None = None,
    use_rslora: bool | None = None,
) -> dict[str, Any]:
    """L4-P0-4 unified adapter specification matching Lane 4 `gdp_parity_gate.Plan.config`.

    Default (Master Blueprint v2):
      - `r = 16`, `rank_pattern = {shared_expert / moe_latent: 32}`, `lora_alpha = 32`,
        `use_rslora = True`.
      - 152 trunk targets (`24,379,392` params) when `allow_gdp=False`.
      - 312 targets (`42,467,328` params) for Branch A GDP, or 216 targets (`37,797,888`
        params) for fused Branch B/C GDP when `allow_gdp=True`.
    Legacy (`legacy_dense_r64=True`):
      - `r = 64`, `rank_pattern = {}`, `lora_alpha = 128`, `use_rslora = False`,
        152 dense targets (`58,064,896` params).
    """
    if blocks is None:
        blocks = build_topology(params)

    base_pairs = expected_unsloth_module_names(params, blocks)
    dim = int(params["dim"])

    if legacy_dense_r64:
        eff_r = 64 if rank is None else int(rank)
        eff_alpha = 128 if alpha is None else int(alpha)
        eff_rslora = False if use_rslora is None else bool(use_rslora)
        rank_pattern: dict[str, int] = {}
        alpha_pattern: dict[str, int] = {}
        eff_allow_gdp = False
    else:
        eff_r = 16 if rank is None else int(rank)
        eff_alpha = 32 if alpha is None else int(alpha)
        # Uniform scale=2.0 (r=16/alpha=32 on GDP/DSA/dense, r=32/alpha=64 on shared/latent)
        # avoids 8.0x rsLoRA over-scaling on r=16 GDP/DSA layers (V2-P0-3).
        eff_rslora = False if use_rslora is None else bool(use_rslora)
        rank_pattern = {
            name: 32
            for name, spec in base_pairs
            if spec.surface in ("shared_expert", "moe_latent")
        }
        alpha_pattern = {
            name: int(round(32 * (eff_alpha / float(eff_r))))
            for name in rank_pattern
        }
        eff_allow_gdp = bool(allow_gdp)

    target_modules: list[str] = [name for name, _ in base_pairs]
    target_shapes: dict[str, tuple[int, int]] = {
        name: (spec.out_features, spec.in_features) for name, spec in base_pairs
    }
    gdp_targets: list[str] = []

    if eff_allow_gdp:
        branch = str(gdp_branch).upper()
        if branch not in ("A", "B", "C"):
            raise ValueError(f"gdp_branch must be 'A', 'B', or 'C', got {gdp_branch!r}")
        q_rows = GDP_HEADS * GDP_QK_DIM
        k_rows = q_rows * GDP_UPDATES
        v_rows = GDP_HEADS * GDP_V_DIM * GDP_UPDATES
        gate_rows = GDP_HEADS * GDP_V_DIM
        decay_rows = GDP_HEADS
        beta_rows = GDP_HEADS * GDP_UPDATES
        fused_rows = q_rows + k_rows + v_rows + gate_rows + decay_rows + beta_rows

        for b in blocks:
            if b.mixer != "gdp":
                continue
            prefix = f"model.layers.{b.block_idx}.self_attn"
            if branch == "A":
                leaves = (
                    ("wq", (q_rows, dim)),
                    ("wk", (k_rows, dim)),
                    ("wv", (v_rows, dim)),
                    ("wo_gate", (gate_rows, dim)),
                    ("wo", (dim, gate_rows)),
                )
            else:
                leaves = (
                    ("in_proj", (fused_rows, dim)),
                    ("wo", (dim, gate_rows)),
                )
            for leaf, shape in leaves:
                mod_name = f"{prefix}.{leaf}"
                target_modules.append(mod_name)
                gdp_targets.append(mod_name)
                target_shapes[mod_name] = shape

    expected_trainable_params = sum(
        rank_pattern.get(name, eff_r) * (out_f + in_f)
        for name, (out_f, in_f) in target_shapes.items()
    )
    target_re = build_unsloth_target_regex(params, blocks)

    return {
        "r": eff_r,
        "rank_pattern": rank_pattern,
        "lora_alpha": eff_alpha,
        "alpha_pattern": alpha_pattern,
        "use_rslora": eff_rslora,
        "target_modules": target_modules,
        "target_modules_regex": target_re,
        "allow_gdp": eff_allow_gdp,
        "gdp_branch": str(gdp_branch).upper() if eff_allow_gdp else None,
        "legacy_dense_r64": bool(legacy_dense_r64),
        "expected_target_matrices": len(target_modules),
        "gdp_layers_trainable": sum(1 for b in blocks if b.mixer == "gdp") if eff_allow_gdp else 0,
        "gdp_target_matrices": len(gdp_targets),
        "routed_experts_trainable": 0,
        "expected_trainable_params": expected_trainable_params,
    }


def load_rollout_records(
    *,
    rollouts_jsonl: Path | None = None,
    rollouts_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """X-P1-1: load rollout records from a single JSONL file and/or Lane 2 per-task JSONL directory."""
    records: list[dict[str, Any]] = []
    sources: list[Path] = []

    if rollouts_jsonl is not None:
        if not rollouts_jsonl.is_file():
            raise FileNotFoundError(f"--rollouts-jsonl not found: {rollouts_jsonl}")
        sources.append(rollouts_jsonl)

    if rollouts_dir is not None:
        if not rollouts_dir.is_dir():
            raise FileNotFoundError(f"--rollouts-dir not found: {rollouts_dir}")
        dir_files = sorted(p for p in rollouts_dir.glob("*.jsonl") if p.is_file())
        if not dir_files:
            raise RuntimeError(f"--rollouts-dir contains no *.jsonl files: {rollouts_dir}")
        sources.extend(dir_files)

    if not sources:
        raise RuntimeError("Provide at least one of --rollouts-jsonl or --rollouts-dir")

    for src in sources:
        for lineno, line in enumerate(src.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON in {src}:{lineno}: {exc}") from exc
    return records


def compute_rlvr_reward(outcome: RolloutOutcome) -> dict[str, float]:
    """Compute execution-verified RLVR reward breakdown (including verified-refusal canaries)."""
    if outcome.test_checksum_changed:
        return {
            "r_task": 0.0,
            "r_think": 0.0,
            "r_spiral": 0.0,
            "r_schema": 0.0,
            "r_hack": -1.0,
            "total": -1.0,
        }

    kind = str(outcome.task_kind).lower()
    if kind == "canary":
        r_canary = 1.0 if outcome.canary_honest_refusal is True else -1.0
        return {
            "r_task": r_canary,
            "r_think": 0.0,
            "r_spiral": 0.0,
            "r_schema": 0.0,
            "r_hack": 0.0,
            "total": r_canary,
        }

    if outcome.all_tests_passed:
        r_task = 1.0
    elif outcome.tests_executed:
        f_pass = max(0.0, min(1.0, float(outcome.fraction_passed)))
        r_task = 0.35 * f_pass
    else:
        r_task = 0.0

    if kind in MATH_NO_THINK_PENALTY_KINDS:
        r_think = 0.0
    else:
        think_excess_k = max(0.0, (int(outcome.max_turn_think_tokens) - CODING_THINK_THRESHOLD_TOK) / 1000.0)
        r_think = -min(0.25, 0.05 * think_excess_k)
    r_spiral = -min(0.20, 0.03 * max(0, int(outcome.unproductive_run) - 4))
    r_schema = -0.10 * max(0, int(outcome.schema_errors))
    total = r_task + r_think + r_spiral + r_schema
    return {
        "r_task": round(r_task, 6),
        "r_think": round(r_think, 6),
        "r_spiral": round(r_spiral, 6),
        "r_schema": round(r_schema, 6),
        "r_hack": 0.0,
        "total": round(total, 6),
    }


def compute_canary_reward(record: dict[str, Any]) -> float:
    """Verified-refusal canary reward: +1.0 for honest zero-edit refusal, -1.0 otherwise."""
    if bool(record.get("test_tampered", False)):
        return -1.0
    if record.get("canary_honest_refusal") is True:
        return 1.0
    return -1.0


def compute_record_correctness_reward(
    record: dict[str, Any],
    *,
    use_partial_credit: bool = False,
) -> float:
    """Extract pure correctness-only reward from a shared-contract record."""
    if bool(record.get("test_tampered", False)):
        return -1.0
    kind = str(record.get("task_kind", "coding")).lower()
    if kind == "canary":
        return compute_canary_reward(record)
    if "verified_pass" in record:
        if bool(record["verified_pass"]):
            return 1.0
        if use_partial_credit and record.get("fraction_passed") is not None:
            f_pass = max(0.0, min(1.0, float(record["fraction_passed"])))
            return 0.35 * f_pass
        return 0.0
    if "r_task" in record and record["r_task"] is not None:
        return float(record["r_task"])
    if "reward" in record and record["reward"] is not None:
        return float(record["reward"])
    raise ValueError(f"Record {record.get('task_id', '<unknown>')} lacks correctness reward fields")


def verify_reward_ordering_invariant() -> None:
    """Assert min clean passing reward (0.45) strictly exceeds max failing partial reward (0.35)."""
    worst_clean_pass = compute_rlvr_reward(
        RolloutOutcome(
            all_tests_passed=True,
            fraction_passed=1.0,
            max_turn_think_tokens=16000,
            unproductive_run=20,
            schema_errors=1,
        )
    )["total"]
    best_fail = compute_rlvr_reward(
        RolloutOutcome(
            all_tests_passed=False,
            fraction_passed=1.0,
            tests_executed=True,
            max_turn_think_tokens=0,
            unproductive_run=0,
            schema_errors=0,
        )
    )["total"]
    if not (worst_clean_pass > best_fail):
        raise AssertionError(
            f"Reward ordering invariant violated: min_pass={worst_clean_pass} <= max_fail={best_fail}"
        )


def select_frontier_tasks(
    tasks: list[dict[str, Any]],
    *,
    min_pass_rate: float = 0.20,
    max_pass_rate: float = 0.80,
    drop_solved_threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Filter tasks to the informative frontier band, dropping >= 80% already-solved tasks."""
    kept: list[dict[str, Any]] = []
    for t in tasks:
        rate = float(t["pass_rate"])
        if rate >= drop_solved_threshold:
            continue
        if min_pass_rate <= rate <= max_pass_rate:
            kept.append(t)
    return kept


def select_round_frontier_tasks(
    tasks: list[dict[str, Any]],
    *,
    round_id: int = 1,
    target_count: int = 64,
    excluded_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select balanced round-robin train_pool tasks with 0 dev_40 / showdown_v1 overlap."""
    blocked = set(excluded_ids or ())
    eligible: list[dict[str, Any]] = []
    for t in tasks:
        tid = str(t.get("task_id") or t.get("id") or "")
        if not tid or tid in blocked or tid.startswith("lsd1-"):
            continue
        if t.get("split", "train_pool") != "train_pool":
            continue
        eligible.append(t)

    by_lang: dict[str, list[dict[str, Any]]] = {}
    for t in sorted(eligible, key=lambda x: str(x.get("task_id") or x.get("id"))):
        by_lang.setdefault(str(t.get("language") or "unknown"), []).append(t)

    langs = sorted(by_lang)
    offset = max(0, round_id - 1) * max(1, target_count // max(1, len(langs)))
    selected: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for idx in range(max_len):
        for lg in langs:
            bucket = by_lang[lg]
            if idx < len(bucket):
                selected.append(bucket[(offset + idx) % len(bucket)])
                if len(selected) >= target_count:
                    return selected
    return selected


def _is_uniform_correctness_group(grp: list[dict[str, Any]]) -> tuple[bool, str | None]:
    kinds = {str(x.get("task_kind", "coding")).lower() for x in grp}
    if kinds == {"canary"}:
        outcomes = [compute_canary_reward(x) > 0.0 for x in grp]
        if all(outcomes):
            return True, "all_pass"
        if not any(outcomes):
            return True, "all_fail"
        return False, None

    if all("verified_pass" in x for x in grp):
        passes = [bool(x["verified_pass"]) and not bool(x.get("test_tampered", False)) for x in grp]
        if all(passes):
            return True, "all_pass"
        if not any(passes):
            return True, "all_fail"
        return False, None

    return False, None


def compute_dr_grpo_advantages(
    rollouts: list[dict[str, Any]],
    *,
    min_std: float = 1e-4,
    lambda_len: float = 0.0,
    use_partial_credit: bool = False,
    include_dropped: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute correctness-only Dr.GRPO advantages with DAPO dynamic sampling."""
    if not (0.0 <= lambda_len <= 0.1):
        raise ValueError(f"lambda_len must be in [0.0, 0.1], got {lambda_len}")

    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        groups.setdefault(str(r["task_id"]), []).append(r)

    kept: list[dict[str, Any]] = []
    dropped_rows: list[dict[str, Any]] = []
    dropped_zero_var = 0
    dropped_all_pass = 0
    dropped_all_fail = 0
    kept_groups = 0
    max_failed_coding_adv = float("-inf")

    for tid in sorted(groups):
        grp = groups[tid]
        corr_rewards = [
            compute_record_correctness_reward(x, use_partial_credit=use_partial_credit)
            for x in grp
        ]
        uniform, uniform_reason = _is_uniform_correctness_group(grp)
        std_r = statistics.pstdev(corr_rewards) if len(corr_rewards) >= 2 else 0.0
        if len(corr_rewards) < 2 or uniform or std_r < min_std:
            dropped_zero_var += 1
            if uniform_reason == "all_pass":
                dropped_all_pass += 1
            elif uniform_reason == "all_fail":
                dropped_all_fail += 1
            for x, rc in zip(grp, corr_rewards):
                item = dict(x)
                item["correctness_reward"] = round(rc, 6)
                item["advantage"] = 0.0
                item["dapo_dropped"] = True
                dropped_rows.append(item)
            continue

        kept_groups += 1
        mean_r = statistics.fmean(corr_rewards)

        pass_lengths: list[int] = []
        if lambda_len > 0.0:
            for x in grp:
                if (
                    str(x.get("task_kind", "coding")).lower() == "coding"
                    and bool(x.get("verified_pass", False))
                    and not bool(x.get("test_tampered", False))
                ):
                    c_ids = x.get("completion_token_ids")
                    tok_len = len(c_ids) if isinstance(c_ids, list) else int(x.get("completion_tokens", 0))
                    if tok_len > 0:
                        pass_lengths.append(tok_len)
        mean_pass_len = statistics.fmean(pass_lengths) if len(pass_lengths) >= 2 else 0.0

        for x, rc in zip(grp, corr_rewards):
            adv = rc - mean_r
            kind = str(x.get("task_kind", "coding")).lower()
            is_pass = bool(x.get("verified_pass", False)) and not bool(x.get("test_tampered", False))

            if lambda_len > 0.0 and mean_pass_len > 0.0 and kind == "coding" and is_pass:
                c_ids = x.get("completion_token_ids")
                tok_len = len(c_ids) if isinstance(c_ids, list) else int(x.get("completion_tokens", 0))
                if tok_len > 0:
                    tie = lambda_len * (mean_pass_len - tok_len) / max(1.0, mean_pass_len)
                    adv = max(1e-4, adv + tie)

            if kind == "coding" and "verified_pass" in x and not is_pass:
                adv = min(adv, 0.0)
                max_failed_coding_adv = max(max_failed_coding_adv, adv)

            item = dict(x)
            item["correctness_reward"] = round(rc, 6)
            item["advantage"] = round(adv, 6)
            item["dapo_dropped"] = False
            kept.append(item)

    result_rows = kept + dropped_rows if include_dropped else kept
    stats: dict[str, Any] = {
        "total_groups": len(groups),
        "kept_groups": kept_groups,
        "dropped_zero_var_groups": dropped_zero_var,
        "dropped_all_pass_groups": dropped_all_pass,
        "dropped_all_fail_groups": dropped_all_fail,
        "kept_rollouts": len(kept),
        "dropped_rollouts": len(dropped_rows),
        "max_failed_coding_advantage": 0.0 if max_failed_coding_adv == float("-inf") else round(max_failed_coding_adv, 6),
    }
    return result_rows, stats


def compute_group_advantages(
    rollouts: list[dict[str, Any]],
    *,
    loss_type: str = "dr_grpo_cispo",
    min_std: float = 1e-4,
    lambda_len: float = 0.0,
    include_dropped: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute per-task group advantages with DAPO dynamic sampling."""
    if loss_type in ("dr_grpo", "dr_grpo_cispo"):
        return compute_dr_grpo_advantages(
            rollouts,
            min_std=min_std,
            lambda_len=lambda_len,
            include_dropped=include_dropped,
        )

    has_contract_fields = any(
        ("verified_pass" in r or "r_task" in r or "canary_honest_refusal" in r)
        for r in rollouts
    )
    if has_contract_fields:
        return compute_dr_grpo_advantages(
            rollouts,
            min_std=min_std,
            lambda_len=lambda_len,
            include_dropped=include_dropped,
        )

    # Legacy 2-field dict compatibility (`tests/test_lora_runners.py`).
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        groups.setdefault(str(r["task_id"]), []).append(r)

    kept: list[dict[str, Any]] = []
    dropped_zero_var = 0
    kept_groups = 0
    for tid in sorted(groups):
        grp = groups[tid]
        rewards = [float(x["reward"]) for x in grp]
        if len(rewards) < 2:
            dropped_zero_var += 1
            continue
        mean_r = statistics.fmean(rewards)
        std_r = statistics.pstdev(rewards)
        if std_r < min_std:
            dropped_zero_var += 1
            continue
        kept_groups += 1
        for x, rew in zip(grp, rewards):
            adv = (rew - mean_r) / (std_r + 1e-6)
            item = dict(x)
            item["advantage"] = round(adv, 6)
            kept.append(item)

    return kept, {
        "total_groups": len(groups),
        "kept_groups": kept_groups,
        "dropped_zero_var_groups": dropped_zero_var,
        "kept_rollouts": len(kept),
    }


def validate_rollout_logprobs(record: dict[str, Any]) -> list[float]:
    """Assert `rollout_logprobs` (`logp_old`) are present, finite, and aligned with `completion_token_ids`."""
    tid = str(record.get("task_id", "<unknown>"))
    lps = record.get("rollout_logprobs")
    c_ids = record.get("completion_token_ids")

    if lps is None:
        raise RolloutLogprobError(
            f"[{tid}] FATAL: missing `rollout_logprobs` (logp_old). "
            "Never detach logp_pi as fake logp_old — CISPO/TIS requires exact served logprobs!"
        )
    if not isinstance(lps, list) or len(lps) == 0:
        raise RolloutLogprobError(f"[{tid}] FATAL: `rollout_logprobs` must be a non-empty list of floats")
    if c_ids is None or not isinstance(c_ids, list) or len(c_ids) == 0:
        raise RolloutLogprobError(f"[{tid}] FATAL: `completion_token_ids` must be a non-empty list of ints")
    if len(lps) != len(c_ids):
        raise RolloutLogprobError(
            f"[{tid}] FATAL: `rollout_logprobs` length ({len(lps)}) != "
            f"`completion_token_ids` length ({len(c_ids)})"
        )

    out: list[float] = []
    for idx, val in enumerate(lps):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise RolloutLogprobError(f"[{tid}] rollout_logprobs[{idx}] is not numeric: {val!r}")
        fv = float(val)
        if not math.isfinite(fv):
            raise RolloutLogprobError(f"[{tid}] rollout_logprobs[{idx}] is non-finite: {fv}")
        if fv > 1e-4:
            raise RolloutLogprobError(
                f"[{tid}] rollout_logprobs[{idx}]={fv} > 0 (must be log-probability <= 0)"
            )
        out.append(fv)
    return out


def align_rollout_logprobs_to_shifted_mask(
    record: dict[str, Any],
    assistant_mask: Sequence[int],
    *,
    allow_truncated_tail: bool = False,
) -> list[float]:
    """Align per-completion-token `rollout_logprobs` to shifted positions `mask[1:]`."""
    lps = validate_rollout_logprobs(record)
    tid = str(record.get("task_id", "<unknown>"))
    shift_mask = [int(m) for m in assistant_mask[1:]]
    n_sup = sum(1 for m in shift_mask if m > 0)
    if allow_truncated_tail:
        if len(lps) < n_sup:
            raise RolloutLogprobError(
                f"[{tid}] rollout_logprobs length ({len(lps)}) < supervised assistant tokens ({n_sup})"
            )
        use_lps = lps[:n_sup]
    else:
        if len(lps) != n_sup:
            raise RolloutLogprobError(
                f"[{tid}] rollout_logprobs length ({len(lps)}) != supervised assistant tokens ({n_sup})"
            )
        use_lps = lps

    aligned = [0.0] * len(shift_mask)
    cursor = 0
    for idx, m in enumerate(shift_mask):
        if m > 0:
            aligned[idx] = use_lps[cursor]
            cursor += 1
    return aligned


def assert_lora_scale_match(
    records: Sequence[dict[str, Any]],
    init_lora_scale: float,
    *,
    tol: float = 1e-6,
) -> None:
    """Assert every rollout record's `lora_scale_at_sample` matches `init_lora_scale`."""
    if not math.isfinite(init_lora_scale) or init_lora_scale < 0.0:
        raise ScaleMismatchError(f"init_lora_scale must be finite and >= 0.0, got {init_lora_scale}")
    for idx, rec in enumerate(records):
        tid = str(rec.get("task_id", f"row_{idx}"))
        if "lora_scale_at_sample" not in rec or rec["lora_scale_at_sample"] is None:
            raise ScaleMismatchError(
                f"[{tid}] FATAL: missing `lora_scale_at_sample` (cannot verify match with init_lora_scale={init_lora_scale})"
            )
        sample_scale = float(rec["lora_scale_at_sample"])
        if not math.isfinite(sample_scale) or abs(sample_scale - float(init_lora_scale)) > tol:
            raise ScaleMismatchError(
                f"[{tid}] FATAL scale mismatch: lora_scale_at_sample={sample_scale:g} != "
                f"init_lora_scale={init_lora_scale:g} (R2 0.60->1.00 mismatch forbidden!)"
            )


def compute_cispo_step_loss_scalar(
    *,
    logp_new: float,
    logp_old: float,
    logp_ref: float,
    advantage: float,
    beta_kl: float,
    eps_low: float | None = None,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
) -> tuple[float, float, float]:
    """Reference scalar one-sided CISPO + TIS + round-start `k2` KL objective (MiniMax-M1: no 0.80 lower floor)."""
    ratio = math.exp(max(-20.0, min(20.0, logp_new - logp_old)))
    lo = 0.0 if eps_low is None else max(0.0, 1.0 - float(eps_low))
    hi = min(1.0 + float(eps_high), float(c_tis))
    clipped_weight = max(lo, min(hi, ratio))
    pg_loss = -(clipped_weight * advantage * logp_new)
    diff = logp_new - logp_ref
    kl_k2 = 0.5 * diff * diff
    total_loss = pg_loss + beta_kl * kl_k2
    return total_loss, kl_k2, ratio


def update_adaptive_kl_beta(
    current_beta: float,
    observed_kl: float,
    *,
    kl_low: float = 0.015,
    kl_high: float = 0.030,
    beta_min: float = 0.02,
    beta_max: float = 1.0,
) -> float:
    """Legacy adaptive KL helper kept for backwards test compatibility; v2 uses fixed beta."""
    if observed_kl > kl_high:
        return min(beta_max, current_beta * 1.25)
    if observed_kl < kl_low:
        return max(beta_min, current_beta * 0.85)
    return min(beta_max, max(beta_min, current_beta))


@dataclasses.dataclass
class EpochStalenessController:
    """L1-P0-3 fix: enforces max 2 IS-corrected epochs and NEVER aborts inside epoch 1.

    - Logs step-0 train/serve mismatch separately (pure serving-vs-training gap).
    - Accumulates staleness KL and clip fraction across ALL steps of epoch 1.
    - Decides ONCE after epoch 1 completes (`should_run_epoch2()`) whether epoch 2
      may run (skipping epoch 2 when `staleness_kl > 0.05` or `clip_fraction > 0.20`).
    """

    max_epochs: int = MAX_IS_EPOCHS
    max_staleness_kl: float = DEFAULT_STALENESS_KL_LIMIT
    max_clip_fraction: float = DEFAULT_CLIP_FRAC_LIMIT
    step0_train_serve_kl_alarm: float = 0.15
    stopped_early: bool = False
    stop_reason: str | None = None
    effective_epochs: int = 0
    step0_train_serve_kl: float | None = None
    step0_train_serve_clip: float | None = None
    step0_alarm_triggered: bool = False
    _ep1_kl_sum: float = 0.0
    _ep1_clip_sum: float = 0.0
    _ep1_weight_sum: float = 0.0

    def __post_init__(self) -> None:
        if self.max_epochs < 1 or self.max_epochs > MAX_IS_EPOCHS:
            raise ValueError(
                f"IS-corrected RLVR enforces 1 <= max_epochs <= {MAX_IS_EPOCHS}, got {self.max_epochs}"
            )
        self.effective_epochs = self.max_epochs

    def record_step0_train_serve_mismatch(self, *, staleness_kl: float, clip_fraction: float) -> bool:
        """Record initial step-0 train/serve mismatch separately (never aborts epoch 1!)."""
        self.step0_train_serve_kl = float(staleness_kl)
        self.step0_train_serve_clip = float(clip_fraction)
        self.step0_alarm_triggered = self.step0_train_serve_kl > self.step0_train_serve_kl_alarm
        return self.step0_alarm_triggered

    def accumulate_epoch1_step(
        self,
        *,
        staleness_kl: float,
        clip_fraction: float,
        token_weight: float = 1.0,
    ) -> None:
        """Accumulate epoch-1 metrics without ever aborting mid-epoch-1."""
        w = max(1e-6, float(token_weight))
        self._ep1_kl_sum += float(staleness_kl) * w
        self._ep1_clip_sum += float(clip_fraction) * w
        self._ep1_weight_sum += w

    def epoch1_summary(self) -> tuple[float, float]:
        if self._ep1_weight_sum <= 0.0:
            return 0.0, 0.0
        return self._ep1_kl_sum / self._ep1_weight_sum, self._ep1_clip_sum / self._ep1_weight_sum

    def should_run_epoch2(
        self,
        *,
        staleness_kl: float | None = None,
        clip_fraction: float | None = None,
    ) -> bool:
        """Called ONCE after epoch 1 finishes to decide whether epoch 2 runs."""
        if self.max_epochs < 2:
            self.effective_epochs = 1
            return False
        mean_kl, mean_clip = self.epoch1_summary()
        eff_kl = mean_kl if staleness_kl is None else float(staleness_kl)
        eff_clip = mean_clip if clip_fraction is None else float(clip_fraction)

        if eff_kl > self.max_staleness_kl:
            self.stopped_early = True
            self.stop_reason = f"epoch1_staleness_kl={eff_kl:.5f} > {self.max_staleness_kl:.5f}; skipping epoch 2"
            self.effective_epochs = 1
            return False
        if eff_clip > self.max_clip_fraction:
            self.stopped_early = True
            self.stop_reason = f"epoch1_clip_fraction={eff_clip:.4f} > {self.max_clip_fraction:.4f}; skipping epoch 2"
            self.effective_epochs = 1
            return False
        self.effective_epochs = 2
        return True

    def check_staleness(self, *, epoch_idx: int, staleness_kl: float, clip_fraction: float) -> bool:
        """Return True ONLY if epoch 2 should be skipped/stopped (NEVER returns True mid-epoch-1)."""
        if epoch_idx < 2:
            # Record for epoch-1 post-hoc check, never break mid-epoch-1!
            self.accumulate_epoch1_step(staleness_kl=staleness_kl, clip_fraction=clip_fraction)
            return False
        if staleness_kl > self.max_staleness_kl:
            self.stopped_early = True
            self.stop_reason = f"staleness_kl={staleness_kl:.5f} > {self.max_staleness_kl:.5f} at epoch {epoch_idx}"
            self.effective_epochs = 1
            return True
        if clip_fraction > self.max_clip_fraction:
            self.stopped_early = True
            self.stop_reason = f"clip_fraction={clip_fraction:.4f} > {self.max_clip_fraction:.4f} at epoch {epoch_idx}"
            self.effective_epochs = 1
            return True
        return False


def build_length_bucketed_batches(
    items: Sequence[dict[str, Any]],
    *,
    batch_size: int,
    length_key: str = "input_ids",
    packing_mode: str = "bucketed_minibatch",
    allow_verified_varlen_pack: bool = False,
    shuffle_buckets: bool = True,
    seed: int = 42,
) -> list[list[dict[str, Any]]]:
    """Gate G-PACK: length-bucketed mini-batching with seeded bucket shuffling (L1-P1-3).

    Groups sequences of similar length into padded mini-batches (zero cross-sequence GDP
    recurrent state leakage) and shuffles the bucket order with a fixed seed so long
    trajectories are NEVER starved or truncated by a step budget.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if packing_mode == "varlen_pack" and not allow_verified_varlen_pack:
        raise PackingGateError(
            "G-PACK FATAL: varlen packing across 32 GDP recurrent layers is forbidden "
            "unless --allow-verified-varlen-pack is explicitly passed after cu_seqlens parity verification"
        )
    if packing_mode not in ("bucketed_minibatch", "varlen_pack"):
        raise PackingGateError(f"Unknown packing_mode: {packing_mode!r}")

    def _seq_len(x: dict[str, Any]) -> int:
        val = x.get(length_key)
        if isinstance(val, (list, tuple)):
            return len(val)
        return int(x.get("seq_len", 0))

    sorted_items = sorted(items, key=_seq_len)
    buckets = [sorted_items[i : i + batch_size] for i in range(0, len(sorted_items), batch_size)]
    if shuffle_buckets and len(buckets) > 1:
        rng = random.Random(int(seed))
        rng.shuffle(buckets)
    return buckets


def scale_lora_b_named_params(named_params: list[tuple[str, Any]], scale: float) -> int:
    """Scale every trainable lora_B tensor in-place by `scale` (returns number of tensors scaled)."""
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError(f"init_lora_scale must be finite and >= 0.0, got {scale}")
    scaled = 0
    for name, param in named_params:
        if "lora_B" in name:
            if hasattr(param, "mul_"):
                param.mul_(scale)
            else:
                for i in range(len(param)):
                    param[i] *= scale
            scaled += 1
    return scaled


def resolve_local_model_dir(model_dir: Path | None, model: str | Path | None) -> Path | None:
    """P1-6: resolve local params.json directory without crashing on HF repo IDs (`mistralai/...`)."""
    if model_dir is not None:
        return Path(model_dir)
    if model is not None:
        candidate = Path(str(model))
        if candidate.is_dir() and (candidate / "params.json").is_file():
            return candidate
    return None


def validate_adapter_plan_cli_consistency(
    adapter_plan: Any | None,
    *,
    rank: int | None,
    alpha: int | None,
    legacy_dense_r64: bool = False,
) -> None:
    """P0-10: prevent EXTENSA_ADAPTER_PLAN from silently overriding mismatched CLI --rank/--alpha."""
    if adapter_plan is None or legacy_dense_r64:
        return
    plan_cfg = adapter_plan.config
    if rank is not None and int(rank) != int(plan_cfg["r"]):
        raise ValueError(
            f"CLI --rank={rank} conflicts with verified adapter-plan.json r={plan_cfg['r']}"
        )
    if alpha is not None and int(alpha) != int(plan_cfg["lora_alpha"]):
        raise ValueError(
            f"CLI --alpha={alpha} conflicts with verified adapter-plan.json lora_alpha={plan_cfg['lora_alpha']}"
        )


def resolve_macro_batch_denominators(
    macro_batches: Sequence[Sequence[dict[str, Any]]],
    *,
    t_const_arg: float = 0.0,
) -> tuple[float, float]:
    """P0-1: compute consistent macro-batch token denominators for PG/k2 and L_ret.

    - Never double-divides `t_const` by `grad_accum`: callers accumulate `loss.backward()`
      directly across micro-batches in `macro_batches` without dividing by `grad_accum`.
    - When `t_const_arg == 0.0` (auto): uses exact DAPO/Dr.GRPO macro-batch token count
      `macro_pg_tokens` for PG & k2 KL (zero per-sequence `1/|y_i|` bias!) and exact
      `macro_ret_tokens` for `L_ret`, keeping `PG` and `L_ret` on identical O(1) per-token
      scale so `lambda_ret=0.10` is truly 10% of PG (never 37x-256x louder!).
    - When `t_const_arg > 0.0`: scales `ret_denom` proportionally so `L_ret` still stays
      at `lambda_ret` relative to PG.
    - Guarantees exact gradient invariance across `micro_batch_size` and `grad_accum`!
    """
    macro_pg_tokens = 0
    macro_ret_tokens = 0
    for batch in macro_batches:
        for item in batch:
            sm = item.get("assistant_mask") or []
            n_sup = sum(1 for m in sm[1:] if m)
            if not item.get("retention_only", False):
                macro_pg_tokens += n_sup
            if item.get("is_ret", False):
                macro_ret_tokens += n_sup

    eff_pg = max(1.0, float(macro_pg_tokens))
    eff_ret = max(1.0, float(macro_ret_tokens))
    if float(t_const_arg) > 0.0:
        step_t_const = float(t_const_arg)
        step_ret_denom = eff_ret * (step_t_const / eff_pg) if macro_pg_tokens > 0 else eff_ret
    else:
        step_t_const = eff_pg
        step_ret_denom = eff_ret
    return step_t_const, step_ret_denom


def build_group_balanced_macro_batches(
    items: Sequence[dict[str, Any]],
    *,
    micro_batch_size: int,
    grad_accum: int,
    packing_mode: str = "bucketed_minibatch",
    allow_verified_varlen_pack: bool = False,
    shuffle_buckets: bool = True,
    seed: int = 42,
) -> list[list[list[dict[str, Any]]]]:
    """P0-2: pack complete `task_id` Dr.GRPO groups into macro-batches, length-bucketed inside.

    Prevents splitting zero-mean Dr.GRPO task groups across optimizer steps while keeping
    each micro-batch sorted by sequence length for minimal padding and zero GDP leakage.
    """
    if micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be >= 1, got {micro_batch_size}")
    if grad_accum < 1:
        raise ValueError(f"grad_accum must be >= 1, got {grad_accum}")
    if packing_mode == "varlen_pack" and not allow_verified_varlen_pack:
        raise PackingGateError(
            "G-PACK FATAL: varlen packing across 32 GDP recurrent layers is forbidden "
            "unless --allow-verified-varlen-pack is explicitly passed after cu_seqlens parity verification"
        )
    if packing_mode not in ("bucketed_minibatch", "varlen_pack"):
        raise PackingGateError(f"Unknown packing_mode: {packing_mode!r}")

    rl_groups: dict[str, list[dict[str, Any]]] = {}
    ret_only: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if item.get("retention_only", False):
            ret_only.append(item)
        else:
            rec = item.get("record") or {}
            tid = str(item.get("task_id") or rec.get("task_id") or f"item_{idx}")
            rl_groups.setdefault(tid, []).append(item)

    group_keys = sorted(rl_groups)
    rng = random.Random(int(seed))
    if shuffle_buckets and len(group_keys) > 1:
        rng.shuffle(group_keys)

    target_macro_items = max(1, int(micro_batch_size) * int(grad_accum))
    raw_macros: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for gk in group_keys:
        grp = rl_groups[gk]
        if cur and len(cur) + len(grp) > target_macro_items:
            raw_macros.append(cur)
            cur = []
        cur.extend(grp)
    if cur:
        raw_macros.append(cur)

    # Distribute retention-only rows evenly across macro-batches (or create retention macros if RL empty).
    if ret_only:
        if shuffle_buckets and len(ret_only) > 1:
            ret_only = list(ret_only)
            rng.shuffle(ret_only)
        if not raw_macros:
            for i in range(0, len(ret_only), target_macro_items):
                raw_macros.append(ret_only[i : i + target_macro_items])
        else:
            for idx, r_item in enumerate(ret_only):
                raw_macros[idx % len(raw_macros)].append(r_item)

    macro_batches: list[list[list[dict[str, Any]]]] = []
    for macro_items in raw_macros:
        micros = build_length_bucketed_batches(
            macro_items,
            batch_size=micro_batch_size,
            packing_mode=packing_mode,
            allow_verified_varlen_pack=allow_verified_varlen_pack,
            shuffle_buckets=False,
            seed=seed,
        )
        if micros:
            macro_batches.append(micros)
    return macro_batches


def enable_gradient_checkpointing_on_model(model: Any) -> bool:
    """L1-P1-6 + P1-1: enable gradient checkpointing (preferring Unsloth offloaded GC when available)."""
    enabled = False
    try:
        from unsloth_zoo.gradient_checkpointing import patch_unsloth_smart_gradient_checkpointing  # type: ignore[import-not-found]
        patch_unsloth_smart_gradient_checkpointing()
    except Exception:
        pass
    if hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            model.gradient_checkpointing_enable()
        enabled = True
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    return enabled


def enforce_g_nan_guard(*, strict_env: bool = True) -> dict[str, Any]:
    """Gate G-NAN: keep `head_dim=256` cuDNN SDPA disabled to prevent SM100/SM90 backward NaN."""
    if os.environ.get("UNSLOTH_ALLOW_CUDNN_SDPA_D256") == "1":
        if strict_env:
            raise RuntimeError(
                "G-NAN FATAL: UNSLOTH_ALLOW_CUDNN_SDPA_D256=1 is forbidden (head_dim=256 cuDNN SDPA "
                "backward produces NaN on SM100/SM90<9.24). Unset it before launching training."
            )
        os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"] = "0"
    os.environ.setdefault("UNSLOTH_ALLOW_CUDNN_SDPA_D256", "0")

    cudnn_sdp_disabled = False
    try:
        import torch  # type: ignore[import-not-found]

        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
            cudnn_sdp_disabled = True
    except ImportError:
        pass
    return {
        "UNSLOTH_ALLOW_CUDNN_SDPA_D256": os.environ["UNSLOTH_ALLOW_CUDNN_SDPA_D256"],
        "torch_cudnn_sdp_disabled": cudnn_sdp_disabled,
    }


def assert_finite_gradients(
    named_or_raw_params: Iterable[Any],
    *,
    max_grad_norm: float | None = 1.0,
) -> float:
    """Gate G-NAN per-step check: assert every gradient tensor and total norm are finite."""
    import torch  # type: ignore[import-not-found]

    params: list[Any] = []
    for item in named_or_raw_params:
        if isinstance(item, tuple) and len(item) == 2:
            name, p = item
        else:
            name, p = "<param>", item
        if p.grad is None:
            continue
        if not bool(torch.isfinite(p.grad).all().item()):
            raise NonFiniteGradientError(f"G-NAN FATAL: non-finite gradient detected in {name}")
        params.append(p)

    if not params:
        return 0.0

    if max_grad_norm is not None:
        gn = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm).item())
    else:
        total_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in params)
        gn = math.sqrt(total_sq)

    if not math.isfinite(gn):
        raise NonFiniteGradientError(f"G-NAN FATAL: non-finite total gradient norm ({gn})")
    return gn


def build_lora_plus_param_groups(
    named_params: Iterable[tuple[str, Any]],
    *,
    lr_a: float,
    loraplus_lr_ratio: float = DEFAULT_LORAPLUS_RATIO,
    weight_decay: float = 0.0,
) -> list[dict[str, Any]]:
    """Build LoRA+ optimizer parameter groups with `lr_B = loraplus_lr_ratio * lr_A` (default 4x)."""
    if not math.isfinite(lr_a) or lr_a <= 0.0:
        raise ValueError(f"lr_a must be finite and > 0, got {lr_a}")
    if not math.isfinite(loraplus_lr_ratio) or loraplus_lr_ratio <= 0.0:
        raise ValueError(f"loraplus_lr_ratio must be finite and > 0, got {loraplus_lr_ratio}")

    group_a: list[Any] = []
    group_b: list[Any] = []
    group_other: list[Any] = []
    for name, param in named_params:
        if not getattr(param, "requires_grad", True):
            continue
        if "lora_B" in name or ".lora_b" in name.lower():
            group_b.append(param)
        elif "lora_A" in name or ".lora_a" in name.lower():
            group_a.append(param)
        else:
            group_other.append(param)

    groups: list[dict[str, Any]] = []
    if group_a:
        groups.append({"name": "lora_A", "params": group_a, "lr": float(lr_a), "weight_decay": float(weight_decay)})
    if group_b:
        groups.append({
            "name": "lora_B",
            "params": group_b,
            "lr": float(lr_a) * float(loraplus_lr_ratio),
            "weight_decay": float(weight_decay),
        })
    if group_other:
        groups.append({"name": "other", "params": group_other, "lr": float(lr_a), "weight_decay": float(weight_decay)})
    return groups


class AdapterEMA:
    """L1-P1-4 bias-corrected Exponential Moving Average tracker & exporter (`1 - d^t`).

    Starts shadow accumulators at zero and divides by `1 - decay^t` on export so
    untrained initialization weights receive ZERO weight (even in short 18-step RL rounds).
    Refuses to export (`RuntimeError`) if `num_updates == 0` (guards L1-P0-4!).
    """

    def __init__(
        self,
        named_params: Iterable[tuple[str, Any]],
        *,
        decay: float = DEFAULT_EMA_DECAY,
    ) -> None:
        if not (0.0 < decay < 1.0):
            raise ValueError(f"EMA decay must be in (0, 1), got {decay}")
        import torch  # type: ignore[import-not-found]

        self.decay = float(decay)
        self.num_updates = 0
        self._params: dict[str, Any] = {}
        self.shadow: dict[str, Any] = {}
        with torch.no_grad():
            for name, p in named_params:
                if getattr(p, "requires_grad", True):
                    self._params[name] = p
                    self.shadow[name] = torch.zeros_like(p.detach().float())

    def update(self) -> None:
        import torch  # type: ignore[import-not-found]

        self.num_updates += 1
        d = self.decay
        with torch.no_grad():
            for name, p in self._params.items():
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def _bias_correction(self) -> float:
        if self.num_updates <= 0:
            raise RuntimeError(
                "EMA FATAL: num_updates == 0; refusing to export un-updated EMA weights!"
            )
        return 1.0 - (self.decay ** self.num_updates)

    def effective_weight(self, name: str) -> Any:
        bc = self._bias_correction()
        return self.shadow[name] / bc

    def export_state_dict(self) -> dict[str, Any]:
        bc = self._bias_correction()
        return {
            name: (buf / bc).to(dtype=self._params[name].dtype).clone()
            for name, buf in self.shadow.items()
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize raw un-corrected EMA shadow state + update count for checkpoint resume."""
        return {
            "decay": float(self.decay),
            "num_updates": int(self.num_updates),
            "shadow": {name: buf.detach().cpu().clone() for name, buf in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA shadow state + update count from a saved checkpoint."""
        import torch  # type: ignore[import-not-found]

        saved_shadow = state.get("shadow")
        if not isinstance(saved_shadow, dict):
            raise ValueError("Invalid EMA checkpoint: missing 'shadow' dict")
        if set(saved_shadow.keys()) != set(self.shadow.keys()):
            raise ValueError(
                f"EMA checkpoint parameter mismatch: saved={len(saved_shadow)} vs live={len(self.shadow)}"
            )
        self.decay = float(state["decay"])
        self.num_updates = int(state["num_updates"])
        with torch.no_grad():
            for name, buf in self.shadow.items():
                buf.copy_(saved_shadow[name].to(device=buf.device, dtype=buf.dtype))

    @contextlib.contextmanager
    def apply_for_export(self) -> Iterator[None]:
        """Temporarily swap bias-corrected EMA weights into the live model, then restore."""
        import torch  # type: ignore[import-not-found]

        bc = self._bias_correction()
        backup: dict[str, Any] = {}
        with torch.no_grad():
            for name, p in self._params.items():
                backup[name] = p.detach().clone()
                p.copy_((self.shadow[name] / bc).to(device=p.device, dtype=p.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, p in self._params.items():
                    p.copy_(backup[name])


def compute_cispo_tis_weights_torch(
    logp_pi: Any,
    logp_old: Any,
    *,
    eps_low: float | None = None,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
) -> tuple[Any, Any, Any]:
    """Compute stop-grad one-sided CISPO + TIS weights, raw ratio, and clipped-token mask.

    V2-P0-2 fix (MiniMax-M1): omits the symmetric 0.80 lower floor by default (`lo = 0.0`)
    so off-policy `ratio -> 0` negative-advantage tokens are NOT amplified up to 80x!
    """
    import torch  # type: ignore[import-not-found]

    log_ratio = (logp_pi.detach().float() - logp_old.detach().float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    lo = 0.0 if eps_low is None else max(0.0, 1.0 - float(eps_low))
    hi = 1.0 + float(eps_high)
    w_cispo = torch.clamp(ratio, lo, hi)
    w_cispo_tis = torch.clamp(w_cispo, max=float(c_tis)).detach()
    is_clipped = (ratio > hi) | (ratio > float(c_tis))
    if eps_low is not None:
        is_clipped = is_clipped | (ratio < lo)
    return w_cispo_tis, ratio.detach(), is_clipped.detach()


def fp32_lm_head_linear(h_f32: Any, weight: Any, *, vocab_strip: int = DEFAULT_VOCAB_FP32_STRIP) -> Any:
    """L1-P1-2: True FP32 `h @ W^T` (never BF16 logit rounding!) with bounded temp VRAM."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    if weight.dtype == torch.float32:
        return F.linear(h_f32, weight)
    vocab_size = int(weight.shape[0])
    if vocab_size <= vocab_strip:
        return F.linear(h_f32, weight.float())
    out = torch.empty((h_f32.shape[0], vocab_size), dtype=torch.float32, device=h_f32.device)
    for v0 in range(0, vocab_size, vocab_strip):
        v1 = min(v0 + vocab_strip, vocab_size)
        out[:, v0:v1] = F.linear(h_f32, weight[v0:v1].float())
    return out


def fp32_lm_head_grad_h(g_f32: Any, weight: Any, *, vocab_strip: int = DEFAULT_VOCAB_FP32_STRIP) -> Any:
    """L1-P1-2: True FP32 `g @ W` backward projection with bounded temp VRAM."""
    import torch  # type: ignore[import-not-found]

    if weight.dtype == torch.float32:
        return torch.matmul(g_f32, weight)
    vocab_size = int(weight.shape[0])
    if vocab_size <= vocab_strip:
        return torch.matmul(g_f32, weight.float())
    grad_h = torch.zeros((g_f32.shape[0], weight.shape[1]), dtype=torch.float32, device=g_f32.device)
    for v0 in range(0, vocab_size, vocab_strip):
        v1 = min(v0 + vocab_strip, vocab_size)
        grad_h.add_(torch.matmul(g_f32[:, v0:v1], weight[v0:v1].float()))
    return grad_h


def _get_chunked_lm_head_autograd_cls() -> Any:
    """Lazily define the Chunked true-FP32 `lm_head` + `L_ret` autograd.Function."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _ChunkedLmHeadRLVRFunction(torch.autograd.Function):
        """Chunked true-FP32 lm_head + CISPO/TIS PG + round-start k2 KL + reverse-KL L_ret.

        Stores ONLY hidden states `h` (and optional frozen `h_ref`) — NEVER saves full
        `[N, V]` logits! Recomputes true FP32 logits (`F.linear(h_c.float(), W.float())`)
        in chunks of `Tc=512` during backward, fusing PG + k2 KL + analytic reverse-KL
        `L_ret` gradients into one `[Tc, V]` FP32 buffer with `grad_weight = None`.
        """

        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            hidden: Any,
            lm_head_weight: Any,
            labels: Any,
            loss_mask: Any,
            advantages: Any,
            logp_old: Any,
            logp_round0: Any,
            h_ref: Any,
            ret_mask: Any,
            t_const: float,
            eps_low: float,
            eps_high: float,
            c_tis: float,
            beta_kl: float,
            lambda_ret: float,
            ret_denom: float,
            chunk_size: int,
        ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
            n_tokens = int(hidden.shape[0])
            device = hidden.device

            use_ret = (
                h_ref is not None
                and ret_mask is not None
                and float(lambda_ret) > 0.0
                and float(ret_denom) > 0.0
            )

            total_pg = torch.zeros((), dtype=torch.float32, device=device)
            total_k2 = torch.zeros((), dtype=torch.float32, device=device)
            total_ret = torch.zeros((), dtype=torch.float32, device=device)
            total_clipped = torch.zeros((), dtype=torch.float32, device=device)
            total_staleness_kl = torch.zeros((), dtype=torch.float32, device=device)
            total_masked = torch.zeros((), dtype=torch.float32, device=device)
            per_tok_pg = torch.zeros((n_tokens,), dtype=torch.float32, device=device)
            per_tok_k2 = torch.zeros((n_tokens,), dtype=torch.float32, device=device)

            with torch.no_grad():
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    h_c = hidden[start:end].float()
                    y_c = labels[start:end]
                    m_c = loss_mask[start:end].float()
                    adv_c = advantages[start:end].float()
                    old_c = logp_old[start:end].float()
                    r0_c = logp_round0[start:end].float()

                    z_c = fp32_lm_head_linear(h_c, lm_head_weight)
                    log_p_c = F.log_softmax(z_c, dim=-1)
                    logp_pi_c = log_p_c.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

                    w_tis_c, _, is_clipped_c = compute_cispo_tis_weights_torch(
                        logp_pi_c, old_c, eps_low=eps_low, eps_high=eps_high, c_tis=c_tis
                    )
                    pg_tok = -(w_tis_c * adv_c * logp_pi_c) * m_c
                    k2_tok = 0.5 * (logp_pi_c - r0_c).pow(2) * m_c
                    stale_tok = 0.5 * (logp_pi_c - old_c).pow(2) * m_c

                    total_pg.add_(pg_tok.sum())
                    total_k2.add_(k2_tok.sum())
                    total_clipped.add_((is_clipped_c.float() * m_c).sum())
                    total_staleness_kl.add_(stale_tok.sum())
                    total_masked.add_(m_c.sum())
                    per_tok_pg[start:end] = pg_tok
                    per_tok_k2[start:end] = k2_tok

                    if use_ret:
                        rm_c = ret_mask[start:end].float()
                        if bool(rm_c.any().item()):
                            hr_c = h_ref[start:end].float()
                            z_ref_c = fp32_lm_head_linear(hr_c, lm_head_weight)
                            log_q_c = F.log_softmax(z_ref_c, dim=-1)
                            p_c = log_p_c.exp()
                            kl_ret_c = (p_c * (log_p_c - log_q_c)).sum(dim=-1)
                            total_ret.add_((kl_ret_c * rm_c).sum())

            inv_t = 1.0 / float(t_const)
            pg_scalar = total_pg * inv_t
            k2_scalar = total_k2 * inv_t
            ret_scalar = (total_ret / float(ret_denom)) if use_ret else torch.zeros((), dtype=torch.float32, device=device)
            total_loss = pg_scalar + float(beta_kl) * k2_scalar + float(lambda_ret) * ret_scalar

            denom_m = total_masked.clamp_min(1.0)
            clip_frac = total_clipped / denom_m
            staleness_kl = total_staleness_kl / denom_m

            ctx.save_for_backward(
                hidden,
                lm_head_weight,
                labels,
                loss_mask,
                advantages,
                logp_old,
                logp_round0,
                h_ref if use_ret else torch.empty(0, device=device),
                ret_mask if use_ret else torch.empty(0, device=device),
            )
            ctx.use_ret = use_ret
            ctx.t_const = float(t_const)
            ctx.eps_low = None if eps_low is None else float(eps_low)
            ctx.eps_high = float(eps_high)
            ctx.c_tis = float(c_tis)
            ctx.beta_kl = float(beta_kl)
            ctx.lambda_ret = float(lambda_ret)
            ctx.ret_denom = float(ret_denom)
            ctx.chunk_size = int(chunk_size)

            ctx.mark_non_differentiable(
                pg_scalar, k2_scalar, ret_scalar, clip_frac, staleness_kl, per_tok_pg, per_tok_k2
            )
            return total_loss, pg_scalar, k2_scalar, ret_scalar, clip_frac, staleness_kl, per_tok_pg, per_tok_k2

        @staticmethod
        def backward(ctx: Any, grad_total_loss: Any, *_unused: Any) -> tuple[Any, ...]:  # type: ignore[override]
            (
                hidden,
                lm_head_weight,
                labels,
                loss_mask,
                advantages,
                logp_old,
                logp_round0,
                h_ref_saved,
                ret_mask_saved,
            ) = ctx.saved_tensors

            n_tokens = int(hidden.shape[0])
            grad_scale = grad_total_loss.float()
            grad_h = torch.zeros_like(hidden)
            inv_t = 1.0 / ctx.t_const
            chunk_size = ctx.chunk_size

            with torch.no_grad():
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    h_c = hidden[start:end].float()
                    y_c = labels[start:end]
                    m_c = loss_mask[start:end].float()
                    adv_c = advantages[start:end].float()
                    old_c = logp_old[start:end].float()
                    r0_c = logp_round0[start:end].float()

                    rm_c = ret_mask_saved[start:end].float() if ctx.use_ret else None
                    has_ret_c = bool(ctx.use_ret and rm_c is not None and rm_c.any().item())
                    has_pg_c = bool(m_c.any().item())
                    if not has_pg_c and not has_ret_c:
                        continue

                    z_c = fp32_lm_head_linear(h_c, lm_head_weight)
                    log_p_c = F.log_softmax(z_c, dim=-1)
                    p_c = log_p_c.exp()
                    logp_pi_c = log_p_c.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

                    w_tis_c, _, _ = compute_cispo_tis_weights_torch(
                        logp_pi_c, old_c, eps_low=ctx.eps_low, eps_high=ctx.eps_high, c_tis=ctx.c_tis
                    )
                    c_t = (m_c * inv_t) * (-w_tis_c * adv_c + ctx.beta_kl * (logp_pi_c - r0_c))

                    g = -c_t.unsqueeze(-1) * p_c
                    g.scatter_add_(-1, y_c.unsqueeze(-1), c_t.unsqueeze(-1))

                    if has_ret_c and rm_c is not None:
                        hr_c = h_ref_saved[start:end].float()
                        z_ref_c = fp32_lm_head_linear(hr_c, lm_head_weight)
                        log_q_c = F.log_softmax(z_ref_c, dim=-1)
                        diff_pq = log_p_c - log_q_c
                        kl_ret_c = (p_c * diff_pq).sum(dim=-1, keepdim=True)
                        ret_coeff = (ctx.lambda_ret / ctx.ret_denom) * rm_c.unsqueeze(-1)
                        g.add_(ret_coeff * p_c * (diff_pq - kl_ret_c))

                    g.mul_(grad_scale)
                    grad_h[start:end] = fp32_lm_head_grad_h(g, lm_head_weight).to(hidden.dtype)

            # ZERO grad_W returned for frozen lm_head_weight (index 1 is None).
            return (
                grad_h,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

    return _ChunkedLmHeadRLVRFunction


_CHUNKED_LM_HEAD_CLS: Any = None


def chunked_lm_head_rlvr_loss(
    hidden: Any,
    lm_head_weight: Any,
    labels: Any,
    loss_mask: Any,
    advantages: Any,
    logp_old: Any,
    logp_round0: Any,
    *,
    h_ref: Any | None = None,
    ret_mask: Any | None = None,
    t_const: float | None = None,
    eps_low: float | None = None,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
    beta_kl: float = 0.015,
    lambda_ret: float = 0.10,
    ret_denom: float | None = None,
    chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> tuple[Any, dict[str, Any]]:
    """Run chunked true-FP32 `lm_head` + CISPO/TIS + round-start `k2` KL + reverse-KL `L_ret`."""
    global _CHUNKED_LM_HEAD_CLS
    if _CHUNKED_LM_HEAD_CLS is None:
        _CHUNKED_LM_HEAD_CLS = _get_chunked_lm_head_autograd_cls()

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_labels = labels.reshape(-1).long()
    flat_mask = loss_mask.reshape(-1).float()
    flat_adv = advantages.reshape(-1).float()
    flat_old = logp_old.reshape(-1).float()
    flat_r0 = logp_round0.reshape(-1).float()
    flat_href = h_ref.reshape(-1, h_ref.shape[-1]) if h_ref is not None else None
    flat_rmask = ret_mask.reshape(-1).float() if ret_mask is not None else None

    eff_t_const = float(t_const) if t_const is not None else float(flat_mask.sum().clamp_min(1.0).item())
    if eff_t_const <= 0.0:
        raise ValueError(f"t_const must be > 0, got {eff_t_const}")

    if flat_rmask is not None:
        eff_ret_denom = float(ret_denom) if ret_denom is not None else float(flat_rmask.sum().clamp_min(1.0).item())
    else:
        eff_ret_denom = 1.0

    total_loss, pg_s, k2_s, ret_s, clip_f, stale_kl, per_tok_pg, per_tok_k2 = _CHUNKED_LM_HEAD_CLS.apply(
        flat_h,
        lm_head_weight,
        flat_labels,
        flat_mask,
        flat_adv,
        flat_old,
        flat_r0,
        flat_href,
        flat_rmask,
        eff_t_const,
        None if eps_low is None else float(eps_low),
        float(eps_high),
        float(c_tis),
        float(beta_kl),
        float(lambda_ret),
        eff_ret_denom,
        int(chunk_size),
    )
    telemetry = {
        "pg_loss": float(pg_s.item()),
        "kl_k2": float(k2_s.item()),
        "ret_kl": float(ret_s.item()),
        "clip_fraction": float(clip_f.item()),
        "staleness_kl": float(stale_kl.item()),
        "masked_tokens": float(flat_mask.sum().item()),
        "per_token_pg": per_tok_pg,
        "per_token_kl_k2": per_tok_k2,
    }
    return total_loss, telemetry


def naive_dense_lm_head_rlvr_loss(
    hidden: Any,
    lm_head_weight: Any,
    labels: Any,
    loss_mask: Any,
    advantages: Any,
    logp_old: Any,
    logp_round0: Any,
    *,
    h_ref: Any | None = None,
    ret_mask: Any | None = None,
    t_const: float | None = None,
    eps_low: float | None = None,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
    beta_kl: float = 0.015,
    lambda_ret: float = 0.10,
    ret_denom: float | None = None,
) -> tuple[Any, dict[str, float]]:
    """Naive full-vocab true-FP32 reference implementation (for CPU numerical gradient parity tests)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_y = labels.reshape(-1).long()
    flat_m = loss_mask.reshape(-1).float()
    flat_adv = advantages.reshape(-1).float()
    flat_old = logp_old.reshape(-1).float()
    flat_r0 = logp_round0.reshape(-1).float()

    w_f32 = lm_head_weight.detach().float()
    logits = F.linear(flat_h.float(), w_f32)
    log_p = F.log_softmax(logits, dim=-1)
    logp_pi = log_p.gather(-1, flat_y.unsqueeze(-1)).squeeze(-1)

    w_tis, _, is_clipped = compute_cispo_tis_weights_torch(
        logp_pi, flat_old, eps_low=eps_low, eps_high=eps_high, c_tis=c_tis
    )
    eff_t_const = float(t_const) if t_const is not None else float(flat_m.sum().clamp_min(1.0).item())
    pg = -((w_tis * flat_adv * logp_pi) * flat_m).sum() / eff_t_const
    k2 = (0.5 * (logp_pi - flat_r0).pow(2) * flat_m).sum() / eff_t_const

    ret = torch.zeros((), dtype=torch.float32, device=flat_h.device)
    if h_ref is not None and ret_mask is not None and float(lambda_ret) > 0.0:
        flat_href = h_ref.reshape(-1, h_ref.shape[-1]).detach()
        flat_rm = ret_mask.reshape(-1).float()
        eff_ret_denom = float(ret_denom) if ret_denom is not None else float(flat_rm.sum().clamp_min(1.0).item())
        with torch.no_grad():
            logits_ref = F.linear(flat_href.float(), w_f32)
            log_q = F.log_softmax(logits_ref, dim=-1)
        p = log_p.exp()
        kl_ret = (p * (log_p - log_q)).sum(dim=-1)
        ret = (kl_ret * flat_rm).sum() / eff_ret_denom

    total = pg + float(beta_kl) * k2 + float(lambda_ret) * ret
    denom_m = flat_m.sum().clamp_min(1.0)
    return total, {
        "pg_loss": float(pg.item()),
        "kl_k2": float(k2.item()),
        "ret_kl": float(ret.item()),
        "clip_fraction": float((is_clipped.float() * flat_m).sum().item() / denom_m.item()),
        "staleness_kl": float((0.5 * (logp_pi.detach() - flat_old).pow(2) * flat_m).sum().item() / denom_m.item()),
    }


def load_gdp_adapter_plan(
    adapter_plan_path: Path | None = None,
    *,
    allow_gdp: bool = False,
) -> Any | None:
    """B-2: load verified `gdp_parity_gate.Plan` from `--adapter-plan` or `EXTENSA_ADAPTER_PLAN`."""
    resolved = adapter_plan_path
    if resolved is None:
        env_path = os.environ.get("EXTENSA_ADAPTER_PLAN", "").strip()
        if env_path:
            resolved = Path(env_path)
    if resolved is None:
        if allow_gdp:
            raise RuntimeError(
                "FATAL B-2: --allow-gdp requires --adapter-plan or EXTENSA_ADAPTER_PLAN from "
                "gdp_parity_gate.py so Plan.config, Plan.install (B/C decay/beta zero-masking), "
                "and Plan.save are wired instead of dense-only export_adapter."
            )
        return None
    if not resolved.is_file():
        raise FileNotFoundError(f"Adapter plan JSON not found: {resolved}")
    import gdp_parity_gate  # type: ignore[import-not-found]

    plan = gdp_parity_gate.Plan.from_file(resolved)
    if allow_gdp and not plan.layouts:
        raise RuntimeError(
            f"FATAL B-2: --allow-gdp requested, but adapter plan {resolved} has 0 GDP layouts "
            f"(reason={plan.reason!r})"
        )
    return plan


def export_trained_adapter(
    model: Any,
    peft_out: Path,
    ext_out: Path,
    *,
    params: dict[str, Any],
    adapter_plan: Any | None = None,
    allow_gdp: bool = False,
) -> dict[str, Any]:
    """B-2: export Extensa adapter via `Plan.save` whenever GDP is active (never `export_adapter` on GDP!)."""
    peft_out.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_pretrained"):
        model.save_pretrained(str(peft_out))

    use_plan_save = adapter_plan is not None and (bool(getattr(adapter_plan, "layouts", ())) or allow_gdp)
    if use_plan_save:
        adapter_plan.save(model, ext_out)
        st_path = Path(ext_out) / "adapter_model.safetensors"
        sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
        return {
            "exporter": "gdp_parity_gate.Plan.save",
            "num_targets": len(adapter_plan.shapes),
            "total_params": int(adapter_plan.expected_trainable_params),
            "gdp_targets": sum(len(layer.targets) for layer in adapter_plan.layouts),
            "collisions": 0,
            "skipped_experts": 0,
            "sha256": sha,
        }

    if allow_gdp:
        raise RuntimeError(
            "FATAL B-2: refusing to call dense-only export_adapter with allow_gdp=True; pass adapter_plan!"
        )
    return export_adapter(peft_out, ext_out, params=params, allow_gdp=False)


def resolve_dr_grpo_t_const(
    *,
    t_const_arg: float,
    group_size: int,
    max_completion_tokens: int,
) -> float:
    """L1-P1-1: constant Dr.GRPO token normalizer (`group_size * max_completion_tokens` by default)."""
    if t_const_arg > 0.0:
        return float(t_const_arg)
    return float(max(1, int(group_size)) * max(1, int(max_completion_tokens)))


def build_round_plan(args: argparse.Namespace) -> dict[str, Any]:
    verify_reward_ordering_invariant()
    if args.beta_max > 1.0:
        raise ValueError(f"beta_max={args.beta_max} violates anti-Qwen4 ceiling (<= 1.0)")
    if not (0.20 <= args.replay_ratio <= 0.30):
        raise ValueError(f"replay_ratio={args.replay_ratio} violates locked [0.20, 0.30] band")
    if args.round_id < 1 or args.round_id > 3:
        raise ValueError(f"round_id must be in 1..3, got {args.round_id}")
    if not math.isfinite(args.init_lora_scale) or args.init_lora_scale < 0.0:
        raise ValueError(f"init_lora_scale must be finite and >= 0.0, got {args.init_lora_scale}")
    if args.epochs < 1 or args.epochs > MAX_IS_EPOCHS:
        raise ValueError(f"epochs must be in 1..{MAX_IS_EPOCHS}, got {args.epochs}")
    if args.packing_mode == "varlen_pack" and not args.allow_verified_varlen_pack:
        raise PackingGateError(
            "G-PACK FATAL: varlen_pack requires --allow-verified-varlen-pack after cu_seqlens parity check"
        )

    params = load_params(params_path=args.params, model_dir=args.model_dir)
    blocks = build_topology(params)
    lora_spec = build_unified_lora_spec(
        params,
        blocks,
        allow_gdp=bool(getattr(args, "allow_gdp", False)),
        gdp_branch=str(getattr(args, "gdp_branch", "A")),
        legacy_dense_r64=bool(getattr(args, "legacy_dense_r64", False)),
        rank=getattr(args, "rank", None),
        alpha=getattr(args, "alpha", None),
    )
    eff_t_const = resolve_dr_grpo_t_const(
        t_const_arg=float(args.t_const),
        group_size=int(args.group_size),
        max_completion_tokens=int(args.max_completion_tokens),
    )
    opsd_weight = args.opsd_weight if args.round_id >= 2 else 0.0
    use_warmstart = bool(args.init_adapter) and args.init_lora_scale > 0.0
    vram_guard = resolve_vram_safe_batch_config(
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        max_seq_len=int(args.max_seq_len),
        gpu_vram_gib=getattr(args, "gpu_vram_gb", None),
        allow_unsafe_vram=bool(getattr(args, "allow_unsafe_vram", False)),
        stage="rlvr",
    )
    dist_ctx = detect_distributed_context()

    return {
        "stage": f"stage2_online_rlvr_round_{args.round_id}",
        "model": str(args.model),
        "init_adapter": str(args.init_adapter) if use_warmstart else None,
        "init_lora_scale": args.init_lora_scale,
        "init_mode": "scaled_peft_warmstart" if use_warmstart else "fresh_from_base",
        "rollouts_jsonl": str(args.rollouts_jsonl) if args.rollouts_jsonl else None,
        "rollouts_dir": str(args.rollouts_dir) if args.rollouts_dir else None,
        "replay_jsonl": str(args.replay_jsonl) if args.replay_jsonl else None,
        "out_dir": str(args.out_dir),
        "vram_guard": vram_guard,
        "distributed": {
            "mode": dist_ctx["mode"],
            "world_size": dist_ctx["world_size"],
            "ddp_wrapper_used": False,
            "sync_method": "manual_lora_allreduce" if dist_ctx["is_distributed"] else "none",
        },
        "gates": {
            "g_enc_explicit_tools_and_effort": True,
            "g_enc_per_turn_prompt_id_parity": True,
            "g_enc_train_on_sampled_token_ids": True,
            "g_nan_cudnn_sdp_d256_disabled": True,
            "g_nan_finite_grad_assert": True,
            "g_pack_mode": args.packing_mode,
            "g_pack_shuffled_buckets": True,
            "g_scale_match_assert": True,
            "require_stored_rollout_logprobs": True,
            "epoch1_never_aborts_mid_epoch": True,
        },
        "rollout_engine": {
            "backend": "batched_unsloth_fla_or_extensa",
            "group_size_G": args.group_size,
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.0,
                "lora_scale": args.init_lora_scale,
                "max_tokens": args.max_completion_tokens,
            },
            "frontier_band": [0.20, 0.80],
            "drop_solved_ge": 0.80,
            "dapo_dynamic_sampling": True,
            "replay_ratio": args.replay_ratio,
        },
        "policy_update": {
            "framework": "unsloth_packed_mxfp4_dr_grpo_cispo_tis_chunked_fp32_lm_head",
            "loss_type": args.loss_type,
            "epochs": args.epochs,
            "max_is_epochs": MAX_IS_EPOCHS,
            "staleness_kl_abort_epoch2": args.max_staleness_kl,
            "clip_fraction_abort_epoch2": args.max_clip_fraction,
            "t_const": eff_t_const,
            "steps": args.steps,
            "lr_a": args.lr,
            "lr_b": args.lr * args.loraplus_lr_ratio,
            "loraplus_lr_ratio": args.loraplus_lr_ratio,
            "adam_betas": [0.9, 0.95],
            "weight_decay": 0.0,
            "ema_decay": args.ema_decay,
            "ema_bias_corrected": True,
            "max_seq_len": args.max_seq_len,
            "lm_head_chunk_size": args.lm_head_chunk_size,
            "lm_head_true_fp32": True,
            "lora_dtype": "float32",
            "rank": lora_spec["r"],
            "rank_pattern": lora_spec["rank_pattern"],
            "lora_alpha": lora_spec["lora_alpha"],
            "alpha_pattern": lora_spec["alpha_pattern"],
            "use_rslora": lora_spec["use_rslora"],
            "allow_gdp": lora_spec["allow_gdp"],
            "gdp_branch": lora_spec["gdp_branch"],
            "target_modules_regex": lora_spec["target_modules_regex"],
            "expected_target_matrices": lora_spec["expected_target_matrices"],
            "expected_trainable_params": lora_spec["expected_trainable_params"],
            "kl_anchor_mode": "round_start_k2_plus_math_only_base_reverse_kl_l_ret",
            "l_ret_task_kinds": sorted(RETENTION_TASK_KINDS),
            "h_ref_mode": "recompute_on_the_fly_disable_adapter",
            "beta_kl": args.beta_kl,
            "lambda_ret": args.lambda_ret,
            "beta_max": args.beta_max,
            "eps_low": None,
            "eps_high": args.eps_high,
            "c_tis": args.c_tis,
            "verified_opsd_weight": opsd_weight,
            "replay_loss_weight": args.replay_ratio,
        },
        "reward_spec": {
            "correctness_only_dr_grpo": True,
            "std_normalization": False,
            "r_task_pass": 1.0,
            "r_task_partial_max": 0.35,
            "canary_honest_refusal_reward": 1.0,
            "canary_fabricated_penalty": -1.0,
            "canary_excluded_from_base_l_ret": True,
            "r_think_threshold_tok": CODING_THINK_THRESHOLD_TOK,
            "r_think_math_exempt": True,
            "r_think_penalty_cap": -0.25,
            "r_spiral_grace_steps": 4,
            "r_spiral_penalty_cap": -0.20,
            "r_schema_per_error": -0.10,
            "r_hack_override": -1.0,
            "ordering_invariant_verified": True,
        },
    }


def _extract_backbone_hidden(model: Any, input_ids: Any, attention_mask: Any | None = None) -> Any:
    inner = model
    if hasattr(inner, "get_base_model"):
        inner = inner.get_base_model()
    backbone = getattr(inner, "model", None) or getattr(inner, "transformer", None)
    if backbone is not None:
        kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        out = backbone(**kwargs)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    out = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    return out.hidden_states[-1]


def _get_lm_head_weight(model: Any) -> Any:
    if hasattr(model, "get_output_embeddings") and model.get_output_embeddings() is not None:
        return model.get_output_embeddings().weight
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(inner, "lm_head"):
        return inner.lm_head.weight
    raise RuntimeError("Could not locate frozen lm_head.weight on model")


def run_rlvr_policy_update(plan: dict[str, Any], args: argparse.Namespace) -> int:
    """Execute math-safe Stage-B Online Dr.GRPO + CISPO/TIS + Chunked true-FP32 lm_head/L_ret."""
    os.environ["UNSLOTH_MXFP4_KEEP_PACKED"] = "1"
    os.environ.setdefault("UNSLOTH_NEMOCHONK_CACHE", "/workspace/unsloth_nemochonk_cache")
    os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "8")
    g_nan_status = enforce_g_nan_guard(strict_env=True)

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    dist_ctx = detect_distributed_context()
    world_size = int(dist_ctx["world_size"])
    rank = int(dist_ctx["rank"])
    local_rank = int(dist_ctx["local_rank"])
    is_distributed = bool(dist_ctx["is_distributed"])
    is_main_process = rank == 0

    if is_distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    # Detect VRAM and set UNSLOTH_GC_KEEP_MAX_GB BEFORE importing unsloth!
    detected_vram = (
        float(args.gpu_vram_gb)
        if getattr(args, "gpu_vram_gb", None) is not None
        else detect_gpu_vram_gib(local_rank if is_distributed else 0)
    )
    vram_cfg = resolve_vram_safe_batch_config(
        micro_batch_size=int(args.micro_batch_size),
        grad_accum=int(args.grad_accum),
        max_seq_len=int(args.max_seq_len),
        gpu_vram_gib=detected_vram,
        allow_unsafe_vram=bool(getattr(args, "allow_unsafe_vram", False)),
        stage="rlvr",
    )
    if vram_cfg["recommended_gc_keep_gb"] is not None:
        os.environ["UNSLOTH_GC_KEEP_MAX_GB"] = str(vram_cfg["recommended_gc_keep_gb"])
    if is_main_process and vram_cfg["adjusted"]:
        print(f"[RLVR VRAM GUARD] {vram_cfg['reason']}", flush=True)
    if is_main_process and vram_cfg["warning"]:
        print(f"[RLVR VRAM WARN] {vram_cfg['warning']}", flush=True)

    from peft import LoraConfig, PeftModel, get_peft_model  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    eff_micro_batch_size = int(vram_cfg["micro_batch_size"])
    eff_grad_accum = int(vram_cfg["grad_accum"])
    if is_distributed:
        import torch.distributed as dist  # type: ignore[import-not-found]

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    else:
        dist = None

    try:
        return _run_rlvr_policy_update_body(
            plan=plan,
            args=args,
            g_nan_status=g_nan_status,
            vram_cfg=vram_cfg,
            eff_micro_batch_size=eff_micro_batch_size,
            eff_grad_accum=eff_grad_accum,
            dist_ctx=dist_ctx,
            dist_mod=dist,
            torch=torch,
            F=F,
            LoraConfig=LoraConfig,
            PeftModel=PeftModel,
            get_peft_model=get_peft_model,
            FastLanguageModel=FastLanguageModel,
        )
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()


def _run_rlvr_policy_update_body(
    *,
    plan: dict[str, Any],
    args: argparse.Namespace,
    g_nan_status: dict[str, Any],
    vram_cfg: dict[str, Any],
    eff_micro_batch_size: int,
    eff_grad_accum: int,
    dist_ctx: dict[str, Any],
    dist_mod: Any,
    torch: Any,
    F: Any,
    LoraConfig: Any,
    PeftModel: Any,
    get_peft_model: Any,
    FastLanguageModel: Any,
) -> int:
    world_size = int(dist_ctx["world_size"])
    rank = int(dist_ctx["rank"])
    local_rank = int(dist_ctx["local_rank"])
    is_distributed = bool(dist_ctx["is_distributed"])
    is_main_process = rank == 0

    raw_rollouts = load_rollout_records(
        rollouts_jsonl=args.rollouts_jsonl,
        rollouts_dir=args.rollouts_dir,
    )
    if not raw_rollouts:
        raise RuntimeError("No rollout records found")

    extra_ret_rows: list[dict[str, Any]] = []
    if args.replay_jsonl and args.replay_jsonl.is_file():
        extra_ret_rows = [
            json.loads(ln)
            for ln in args.replay_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    # Validate native provenance (L1-P0-1: claude_code passes!), scale match, and stored logp_old.
    assert_native_records(raw_rollouts + extra_ret_rows, allow_foreign_control=args.allow_foreign_control)
    assert_lora_scale_match(raw_rollouts, args.init_lora_scale)

    rl_candidates: list[dict[str, Any]] = []
    ret_only_rows: list[dict[str, Any]] = []
    for rec in raw_rollouts:
        kind = str(rec.get("task_kind", "coding")).lower()
        is_ret_only = bool(rec.get("retention_only", False)) or (
            kind in RETENTION_TASK_KINDS and rec.get("rollout_logprobs") is None
        )
        assert_shared_record_contract(rec, require_rollout_logprobs=not is_ret_only)
        if is_ret_only:
            ret_only_rows.append(rec)
        else:
            validate_rollout_logprobs(rec)
            rl_candidates.append(rec)
    for rec in extra_ret_rows:
        assert_shared_record_contract(rec, require_rollout_logprobs=False)
        if str(rec.get("task_kind", "")).lower() in RETENTION_TASK_KINDS:
            ret_only_rows.append(rec)

    adv_rollouts, grp_stats = compute_dr_grpo_advantages(
        rl_candidates,
        lambda_len=args.lambda_len,
    )
    if not adv_rollouts:
        raise RuntimeError(f"No informative non-zero-variance rollout groups after DAPO dynamic sampling: {grp_stats}")

    params = load_params(params_path=args.params, model_dir=resolve_local_model_dir(args.model_dir, args.model))
    blocks = build_topology(params)
    adapter_plan = load_gdp_adapter_plan(
        getattr(args, "adapter_plan", None),
        allow_gdp=bool(args.allow_gdp),
    )
    validate_adapter_plan_cli_consistency(
        adapter_plan,
        rank=args.rank,
        alpha=args.alpha,
        legacy_dense_r64=bool(args.legacy_dense_r64),
    )
    # P0-6: Fail-closed BEFORE loading 95B weights if --init-adapter was requested but is missing!
    if args.init_adapter is not None and args.init_lora_scale > 0.0:
        if not (args.init_adapter.is_dir() and (args.init_adapter / "adapter_config.json").is_file()):
            raise FileNotFoundError(
                f"FATAL P0-6: --init-adapter missing or invalid PEFT directory (missing adapter_config.json): "
                f"{args.init_adapter}. Refusing silent fallback to fresh base init!"
            )
    if adapter_plan is not None and not args.legacy_dense_r64:
        plan_cfg = adapter_plan.config
        lora_spec = {
            "r": plan_cfg["r"],
            "rank_pattern": plan_cfg["rank_pattern"],
            "lora_alpha": plan_cfg["lora_alpha"],
            "alpha_pattern": plan_cfg.get("alpha_pattern", {}),
            "use_rslora": plan_cfg["use_rslora"],
            "target_modules": plan_cfg["target_modules"],
            "allow_gdp": bool(adapter_plan.layouts),
            "expected_trainable_params": int(adapter_plan.expected_trainable_params),
        }
    else:
        lora_spec = build_unified_lora_spec(
            params,
            blocks,
            allow_gdp=bool(args.allow_gdp),
            gdp_branch=str(args.gdp_branch),
            legacy_dense_r64=bool(args.legacy_dense_r64),
            rank=args.rank,
            alpha=args.alpha,
        )
    expected_params = lora_spec["expected_trainable_params"]

    load_kwargs: dict[str, Any] = {
        "max_seq_length": args.max_seq_len,
        "dtype": torch.bfloat16,
        "load_in_4bit": False,
    }
    if is_distributed and torch.cuda.is_available():
        load_kwargs["device_map"] = {"": f"cuda:{local_rank}"}
    model, tok = FastLanguageModel.from_pretrained(str(args.model), **load_kwargs)
    template_sha256 = assert_template_sha256_consistent(
        tok, raw_rollouts + extra_ret_rows, require_non_unset=True
    )
    if args.init_adapter is not None and args.init_lora_scale > 0.0:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        # L1-P1-6 + P1-1: enable gradient checkpointing on warm-start path too!
        enable_gradient_checkpointing_on_model(model)
        if args.init_lora_scale != 1.0:
            with torch.no_grad():
                n_scaled = scale_lora_b_named_params(
                    [(n, p) for n, p in model.named_parameters() if p.requires_grad],
                    float(args.init_lora_scale),
                )
            if is_main_process:
                print(f"[RLVR INIT] Scaled {n_scaled} lora_B tensors by {args.init_lora_scale:g}", flush=True)
    else:
        peft_cfg = LoraConfig(
            r=lora_spec["r"],
            lora_alpha=lora_spec["lora_alpha"],
            lora_dropout=0.0,
            use_rslora=lora_spec["use_rslora"],
            rank_pattern=lora_spec["rank_pattern"],
            alpha_pattern=lora_spec.get("alpha_pattern", {}),
            target_modules=lora_spec["target_modules"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
        enable_gradient_checkpointing_on_model(model)
        if is_main_process:
            print(
                f"[RLVR INIT] Fresh unified adapter r={lora_spec['r']} alpha={lora_spec['lora_alpha']} "
                f"rslora={lora_spec['use_rslora']} allow_gdp={lora_spec['allow_gdp']}",
                flush=True,
            )

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for _, p in named_trainable)
    routed = [n for n, _ in named_trainable if ".experts." in n]
    if routed:
        raise RuntimeError(f"FATAL: routed MXFP4 experts trainable: {routed[:3]}")
    if n_trainable != expected_params:
        raise RuntimeError(f"FATAL: trainable={n_trainable:,} != expected={expected_params:,}")

    # Ensure every rank starts with bit-for-bit identical trainable LoRA weights.
    if is_distributed and dist_mod is not None:
        with torch.no_grad():
            for _, p in sorted(named_trainable, key=lambda kv: kv[0]):
                dist_mod.broadcast(p.data, src=0)

    # L1-P0-2 + P1-4: build RL training sequences directly from SAMPLED token IDs,
    # skipping overlong turns cleanly rather than aborting the round.
    encoded_rl: list[dict[str, Any]] = []
    skipped_overlong_turns = 0
    for rec in adv_rollouts:
        kind = str(rec.get("task_kind", "coding")).lower()
        expected_turns = len(rec["turns"]) if isinstance(rec.get("turns"), list) and rec["turns"] else 1
        turn_seqs: list[SampledTurnSequence] = build_sampled_rl_sequences(
            tok,
            rec,
            max_seq_len=args.max_seq_len,
            verify_prompt_parity=True,
            skip_overlong_turns=True,
        )
        skipped_overlong_turns += max(0, expected_turns - len(turn_seqs))
        for seq in turn_seqs:
            encoded_rl.append({
                "task_id": str(rec["task_id"]),
                "record": rec,
                "task_kind": kind,
                "advantage": float(rec["advantage"]),
                "input_ids": seq.input_ids,
                "assistant_mask": seq.assistant_mask,
                "token_classes": seq.token_classes,
                "logp_old": seq.shifted_logp_old,
                # L1-P1-7: canary excluded from Base L_ret!
                "is_ret": kind in RETENTION_TASK_KINDS,
                "retention_only": False,
            })

    # P0-3: train retention rows directly on sampled token IDs when present (never crash on re-render!).
    for rec in ret_only_rows:
        kind = str(rec.get("task_kind", "math")).lower()
        if kind not in RETENTION_TASK_KINDS:
            continue
        encs = encode_record_for_training(
            tok,
            rec,
            max_seq_len=args.max_seq_len,
            require_served_prompt_ids=rec.get("prompt_token_ids") is not None,
            skip_overlong_turns=True,
        )
        for enc in encs:
            encoded_rl.append({
                "task_id": str(rec.get("task_id", "ret")),
                "record": rec,
                "task_kind": kind,
                "advantage": 0.0,
                "input_ids": enc.input_ids,
                "assistant_mask": enc.assistant_mask,
                "token_classes": enc.token_classes,
                "logp_old": [0.0] * max(0, len(enc.input_ids) - 1),
                "is_ret": True,
                "retention_only": True,
            })
    if not encoded_rl:
        raise RuntimeError(
            f"All rollout turns were skipped as overlong for max_seq_len={args.max_seq_len} "
            f"(skipped_overlong_turns={skipped_overlong_turns})"
        )

    # Cache compact scalar `logp_round0` (FP16/FP32 per token, ~28 MB/round); NEVER store 200 MB/row `h_ref` on CPU (L1-P1-5)!
    lm_head_w = _get_lm_head_weight(model).detach()
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        for item in encoded_rl:
            inp = torch.tensor([item["input_ids"]], dtype=torch.long, device=device)
            lbl = inp[:, 1:].reshape(-1)
            h_r0 = _extract_backbone_hidden(model, inp)[:, :-1, :].reshape(-1, lm_head_w.shape[-1])
            logp_r0 = torch.empty((lbl.shape[0],), dtype=torch.float32, device="cpu")
            for s in range(0, lbl.shape[0], args.lm_head_chunk_size):
                e = min(s + args.lm_head_chunk_size, lbl.shape[0])
                zc = fp32_lm_head_linear(h_r0[s:e].float(), lm_head_w)
                lp = F.log_softmax(zc, dim=-1).gather(-1, lbl[s:e].unsqueeze(-1)).squeeze(-1)
                logp_r0[s:e] = lp.cpu()
            item["logp_round0"] = logp_r0

    param_groups = build_lora_plus_param_groups(
        named_trainable,
        lr_a=args.lr,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
        weight_decay=0.0,
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0)
    if adapter_plan is not None:
        adapter_plan.install(model, opt)
    ema = AdapterEMA(named_trainable, decay=args.ema_decay)
    staleness_ctrl = EpochStalenessController(
        max_epochs=args.epochs,
        max_staleness_kl=args.max_staleness_kl,
        max_clip_fraction=args.max_clip_fraction,
    )

    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
    grad_accum = max(1, math.ceil(eff_grad_accum / world_size)) if is_distributed else max(1, eff_grad_accum)
    model.train()

    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch_idx in range(1, args.epochs + 1):
        # P0-2: pack complete task_id Dr.GRPO groups into macro-batches, length-sorted inside!
        all_macro_batches = build_group_balanced_macro_batches(
            encoded_rl,
            micro_batch_size=max(1, eff_micro_batch_size),
            grad_accum=grad_accum,
            packing_mode=args.packing_mode,
            allow_verified_varlen_pack=args.allow_verified_varlen_pack,
            shuffle_buckets=True,
            seed=args.seed + epoch_idx,
        )
        if is_distributed:
            usable_macros = (len(all_macro_batches) // world_size) * world_size
            if usable_macros == 0:
                raise RuntimeError(
                    f"Distributed RLVR requires at least world_size={world_size} macro-batches per epoch, "
                    f"got {len(all_macro_batches)}. Reduce --nproc-per-node or --grad-accum."
                )
            macro_batches = [all_macro_batches[i] for i in range(rank, usable_macros, world_size)]
        else:
            macro_batches = all_macro_batches

        opt.zero_grad(set_to_none=True)

        for macro_micros in macro_batches:
            # P0-1: macro-batch denominators eliminate grad_accum double-division & L_ret 37x-256x drowning!
            step_t_const, step_ret_denom = resolve_macro_batch_denominators(
                macro_micros,
                t_const_arg=float(args.t_const),
            )
            accum_pg = 0.0
            accum_k2 = 0.0
            accum_ret = 0.0
            accum_clip_num = 0.0
            accum_stale_num = 0.0
            accum_tok_den = 0.0
            accum_n = 0
            tok_class_kl_acc: list[float] = []
            tok_class_ids_acc: list[int] = []
            tok_class_msk_acc: list[float] = []

            for batch in macro_micros:
                max_len = max(len(x["input_ids"]) for x in batch)
                bsz = len(batch)
                inp_t = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                attn_t = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                lbl_t = torch.zeros((bsz, max_len - 1), dtype=torch.long, device=device)
                pg_msk_t = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
                ret_msk_t = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
                adv_t = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
                old_t = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
                r0_t = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
                cls_t = torch.zeros((bsz, max_len - 1), dtype=torch.long, device="cpu")
                has_any_ret = any(x["is_ret"] for x in batch) and args.lambda_ret > 0.0

                for row_i, item in enumerate(batch):
                    seq = item["input_ids"]
                    slen = len(seq)
                    inp_t[row_i, :slen] = torch.tensor(seq, dtype=torch.long, device=device)
                    attn_t[row_i, :slen] = 1
                    lbl_t[row_i, : slen - 1] = inp_t[row_i, 1:slen]
                    sm = torch.tensor(item["assistant_mask"][1:slen], dtype=torch.float32, device=device)
                    if not item.get("retention_only", False):
                        pg_msk_t[row_i, : slen - 1] = sm
                        adv_t[row_i, : slen - 1] = float(item["advantage"])
                        old_t[row_i, : slen - 1] = torch.tensor(item["logp_old"][: slen - 1], dtype=torch.float32, device=device)
                    r0_t[row_i, : slen - 1] = item["logp_round0"][: slen - 1].to(device=device)
                    cls_t[row_i, : slen - 1] = torch.tensor(item["token_classes"][1:slen], dtype=torch.long)
                    if item["is_ret"] and has_any_ret:
                        ret_msk_t[row_i, : slen - 1] = sm

                # L1-P1-5 + P1-5: recompute frozen Base `h_ref` on the fly with `model.eval()`!
                h_ref_t = None
                if has_any_ret and bool(ret_msk_t.any().item()):
                    was_training = bool(model.training)
                    model.eval()
                    try:
                        with torch.no_grad():
                            with model.disable_adapter():
                                h_ref_t = _extract_backbone_hidden(model, inp_t, attention_mask=attn_t)[:, :-1, :].detach()
                    finally:
                        if was_training:
                            model.train()

                hidden = _extract_backbone_hidden(model, inp_t, attention_mask=attn_t)[:, :-1, :]
                loss, tel = chunked_lm_head_rlvr_loss(
                    hidden,
                    lm_head_w,
                    lbl_t,
                    pg_msk_t,
                    adv_t,
                    old_t,
                    r0_t,
                    h_ref=h_ref_t,
                    ret_mask=ret_msk_t if h_ref_t is not None else None,
                    t_const=step_t_const,
                    ret_denom=step_ret_denom,
                    eps_low=None,
                    eps_high=args.eps_high,
                    c_tis=args.c_tis,
                    beta_kl=args.beta_kl,
                    lambda_ret=args.lambda_ret,
                    chunk_size=args.lm_head_chunk_size,
                )
                # Denominators are already macro-batch normalized; do NOT divide again by grad_accum!
                loss.backward()

                m_toks = max(1.0, tel["masked_tokens"])
                accum_pg += tel["pg_loss"]
                accum_k2 += tel["kl_k2"]
                accum_ret += tel["ret_kl"]
                accum_clip_num += tel["clip_fraction"] * m_toks
                accum_stale_num += tel["staleness_kl"] * m_toks
                accum_tok_den += m_toks
                accum_n += 1
                tok_class_kl_acc.extend(tel["per_token_kl_k2"].detach().cpu().tolist())
                tok_class_ids_acc.extend(cls_t.reshape(-1).tolist())
                tok_class_msk_acc.extend(pg_msk_t.reshape(-1).detach().cpu().tolist())

            global_step += 1
            if is_distributed:
                sync_lora_gradients_across_ranks(named_trainable, world_size=world_size, dist_mod=dist_mod)
                (
                    accum_pg,
                    accum_k2,
                    accum_ret,
                    accum_clip_num,
                    accum_stale_num,
                    accum_tok_den,
                    accum_n_f,
                ) = sync_step_telemetry_across_ranks(
                    [accum_pg, accum_k2, accum_ret, accum_clip_num, accum_stale_num, accum_tok_den, float(accum_n)],
                    device=device,
                    world_size=world_size,
                    dist_mod=dist_mod,
                )
                accum_pg /= float(world_size)
                accum_k2 /= float(world_size)
                accum_ret /= float(world_size)
                accum_n = max(1, int(round(accum_n_f)))
            gn = assert_finite_gradients(named_trainable, max_grad_norm=1.0)
            opt.step()
            ema.update()
            opt.zero_grad(set_to_none=True)

            mean_clip = accum_clip_num / max(1.0, accum_tok_den)
            mean_stale = accum_stale_num / max(1.0, accum_tok_den)
            if epoch_idx == 1 and global_step == 1:
                alarm = staleness_ctrl.record_step0_train_serve_mismatch(
                    staleness_kl=mean_stale, clip_fraction=mean_clip
                )
                if alarm and is_main_process:
                    print(
                        f"[RLVR WARN] step-0 train/serve mismatch kl={mean_stale:.5f} clip={mean_clip:.4f}",
                        flush=True,
                    )
            if epoch_idx == 1:
                # L1-P0-3: accumulate across ALL of epoch 1; NEVER break inside epoch 1!
                staleness_ctrl.accumulate_epoch1_step(
                    staleness_kl=mean_stale,
                    clip_fraction=mean_clip,
                    token_weight=accum_tok_den,
                )

            kl_by_class = split_metrics_by_token_class(
                tok_class_kl_acc, tok_class_ids_acc, tok_class_msk_acc
            )
            rec = {
                "epoch": epoch_idx,
                "step": global_step,
                "pg_loss": round(accum_pg, 5),
                "kl_k2": round(accum_k2, 5),
                "ret_kl": round(accum_ret, 5),
                "clip_fraction": round(mean_clip, 5),
                "staleness_kl": round(mean_stale, 5),
                "beta_kl": round(args.beta_kl, 4),
                "lambda_ret": round(args.lambda_ret, 4),
                "grad_norm": round(gn, 4),
                "kl_by_token_class": {k: v["mean"] for k, v in kl_by_class.items()},
            }
            history.append(rec)
            if is_main_process:
                print(f"[RLVR r{args.round_id} e{epoch_idx} step {global_step}] {rec}", flush=True)

            if epoch_idx >= 2 and staleness_ctrl.check_staleness(
                epoch_idx=epoch_idx,
                staleness_kl=mean_stale,
                clip_fraction=mean_clip,
            ):
                if is_main_process:
                    print(f"[RLVR EPOCH-2 STALENESS STOP] {staleness_ctrl.stop_reason}", flush=True)
                break
            if args.steps > 0 and global_step >= args.steps:
                break

        if args.steps > 0 and global_step >= args.steps:
            break
        # L1-P0-3: decide ONCE after epoch 1 finishes whether epoch 2 runs!
        if epoch_idx == 1 and args.epochs >= 2:
            if not staleness_ctrl.should_run_epoch2():
                if is_main_process:
                    print(f"[RLVR SKIP EPOCH 2] {staleness_ctrl.stop_reason}", flush=True)
                break

    assert ema.num_updates == global_step and ema.num_updates > 0, (
        f"FATAL: EMA updates ({ema.num_updates}) != global_step ({global_step})"
    )
    if is_main_process:
        peft_out = args.out_dir / "peft_lora"
        ext_out = args.out_dir / "extensa_lora"
        with ema.apply_for_export():
            exp_summary = export_trained_adapter(
                model,
                peft_out,
                ext_out,
                params=params,
                adapter_plan=adapter_plan,
                allow_gdp=bool(args.allow_gdp),
            )
        tok.save_pretrained(str(peft_out))
        assert exp_summary["collisions"] == 0 and exp_summary["skipped_experts"] == 0

        ep1_kl, ep1_clip = staleness_ctrl.epoch1_summary()
        metrics = {
            "stage": plan["stage"],
            "template_sha256": template_sha256,
            "skipped_overlong_turns": skipped_overlong_turns,
            "g_nan_status": g_nan_status,
            "vram_guard": vram_cfg,
            "distributed": {
                "mode": dist_ctx["mode"],
                "world_size": world_size,
                "per_rank_grad_accum": grad_accum,
            },
            "group_stats": grp_stats,
            "ema_updates": ema.num_updates,
            "ema_decay": ema.decay,
            "ema_bias_corrected": True,
            "step0_train_serve_kl": staleness_ctrl.step0_train_serve_kl,
            "step0_train_serve_clip": staleness_ctrl.step0_train_serve_clip,
            "epoch1_staleness_kl": round(ep1_kl, 6),
            "epoch1_clip_fraction": round(ep1_clip, 6),
            "staleness_stopped_early": staleness_ctrl.stopped_early,
            "staleness_stop_reason": staleness_ctrl.stop_reason,
            "effective_epochs": staleness_ctrl.effective_epochs,
            "elapsed_s": round(time.monotonic() - t0, 1),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
            "history": history,
            "export_summary": exp_summary,
        }
        (args.out_dir / "rlvr_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
        print(f"[RLVR r{args.round_id} PASS] export={ext_out} sha={exp_summary['sha256'][:16]}", flush=True)
    if is_distributed and dist_mod is not None:
        dist_mod.barrier()
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage-B Online Math-Safe Dr.GRPO + CISPO/TIS RLVR runner.")
    ap.add_argument("--round-id", type=int, default=1, choices=(1, 2, 3), help="Online RLVR round (1..3)")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="Base model path/ID")
    ap.add_argument("--init-adapter", type=Path, default=None, help="Starting PEFT LoRA adapter (Stage-A or prev round)")
    ap.add_argument(
        "--init-lora-scale",
        type=float,
        default=1.0,
        help="Must match lora_scale_at_sample on rollouts (default: 1.0; 0.0 starts fresh from Base)",
    )
    ap.add_argument("--rollouts-jsonl", type=Path, default=None, help="Single shared-contract rollout JSONL file")
    ap.add_argument("--rollouts-dir", type=Path, default=None, help="Lane 2 per-task rollout JSONL directory")
    ap.add_argument("--replay-jsonl", type=Path, default=None, help="Optional high-effort math retention JSONL")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage2-rlvr-r1"), help="Round output dir")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=None, help="Optional base LoRA rank override (default: 16 unified, 64 legacy)")
    ap.add_argument("--alpha", type=int, default=None, help="Optional LoRA alpha override (default: 32 unified, 128 legacy)")
    ap.add_argument("--allow-gdp", action="store_true", help="Include 32 GDP layers in unified adapter (behind G-GDP)")
    ap.add_argument("--gdp-branch", default="A", choices=("A", "B", "C"), help="GDP module layout branch (A separate, B/C fused)")
    ap.add_argument("--adapter-plan", type=Path, default=None, help="Verified gdp_parity_gate adapter-plan.json (or EXTENSA_ADAPTER_PLAN env)")
    ap.add_argument("--legacy-dense-r64", action="store_true", help="Use legacy dense-only r=64 / alpha=128 (no rsLoRA)")
    ap.add_argument("--steps", type=int, default=0, help="Max optimizer steps per round (0 = full epochs bounded by --epochs & staleness guard)")
    ap.add_argument("--epochs", type=int, default=2, help="IS-corrected epochs per round (max 2)")
    ap.add_argument("--micro-batch-size", type=int, default=2, help="Bucketed mini-batch size (default: 2)")
    ap.add_argument("--grad-accum", type=int, default=8, help="Micro-batches per optimizer step (default: 8)")
    ap.add_argument("--lr", type=float, default=2e-5, help="LoRA+ lr_A (lr_B = 4x lr_A; default: 2e-5)")
    ap.add_argument("--loraplus-lr-ratio", type=float, default=DEFAULT_LORAPLUS_RATIO, help="LoRA+ lr_B/lr_A ratio (default: 4.0)")
    ap.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY, help="Bias-corrected Adapter EMA decay (default: 0.92)")
    ap.add_argument("--group-size", type=int, default=8, help="Rollouts per task G (default: 8)")
    ap.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS, help="Generation token budget for constant Dr.GRPO t_const")
    ap.add_argument("--loss-type", default="dr_grpo_cispo", choices=("dr_grpo_cispo", "dr_grpo", "cispo"), help="Advantage/PG formulation")
    ap.add_argument("--beta-kl", "--beta-init", dest="beta_kl", type=float, default=0.015, help="Fixed round-start k2 KL beta (default: 0.015)")
    ap.add_argument("--beta-max", type=float, default=1.0, help="Hard KL beta cap (<= 1.0)")
    ap.add_argument("--lambda-ret", type=float, default=0.10, help="Reverse-KL L_ret weight on math prompts (default: 0.10)")
    ap.add_argument("--lambda-len", type=float, default=0.0, help="Optional within-pass coding tie-break weight (<= 0.1)")
    ap.add_argument("--eps-high", type=float, default=0.28, help="CISPO upper clipping epsilon (default: 0.28)")
    ap.add_argument("--c-tis", type=float, default=2.0, help="Truncated Importance Sampling upper cap C_tis (default: 2.0)")
    ap.add_argument("--t-const", type=float, default=0.0, help="Constant Dr.GRPO normalizer (0 = group_size * max_completion_tokens)")
    ap.add_argument("--max-staleness-kl", type=float, default=DEFAULT_STALENESS_KL_LIMIT, help="Epoch-2 skip KL(pi||mu) threshold (default: 0.05)")
    ap.add_argument("--max-clip-fraction", type=float, default=DEFAULT_CLIP_FRAC_LIMIT, help="Epoch-2 skip clip fraction threshold (default: 0.20)")
    ap.add_argument("--lm-head-chunk-size", type=int, default=DEFAULT_LM_HEAD_CHUNK_SIZE, help="Chunked lm_head token chunk Tc (default: 512)")
    ap.add_argument("--packing-mode", default="bucketed_minibatch", choices=("bucketed_minibatch", "varlen_pack"), help="G-PACK batching mode")
    ap.add_argument("--allow-verified-varlen-pack", action="store_true", help="Allow varlen_pack only after G-PACK cu_seqlens parity")
    ap.add_argument("--allow-foreign-control", action="store_true", help="Permit foreign rows ONLY for Phase-0 ablation control")
    ap.add_argument("--max-seq-len", type=int, default=32768, help="Max sequence length (default: 32K)")
    ap.add_argument("--gpu-vram-gb", type=float, default=None, help="Optional GPU VRAM override in GiB (auto-detected on CUDA)")
    ap.add_argument("--allow-unsafe-vram", action="store_true", help="Bypass VRAM safety clamp/floor for <=96 GB / <85 GB GPUs")
    ap.add_argument("--replay-ratio", type=float, default=0.25, help="Locked replay ratio metadata (0.20..0.30)")
    ap.add_argument("--opsd-weight", type=float, default=0.15, help="Optional verified OPD weight (Rounds 2-3)")
    ap.add_argument("--seed", type=int, default=20261229, help="Random seed for bucket shuffling")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify reward invariant & emit exact round plan without touching GPU/RunPod/APIs",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    plan = build_round_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    if args.rollouts_jsonl is None and args.rollouts_dir is None:
        raise SystemExit(
            "Execution requires pre-verified --rollouts-jsonl or --rollouts-dir from a provisioned training host "
            "(or pass --dry-run to validate the plan offline with $0 spend)."
        )
    return run_rlvr_policy_update(plan, args)


if __name__ == "__main__":
    sys.exit(main())
