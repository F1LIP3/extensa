#!/usr/bin/env python3
"""Stage-B Online Math-Safe Dr.GRPO + CISPO/TIS + Chunked lm_head/L_ret RLVR Trainer.

Implements the Master Blueprint (`05_master_lora_plan_and_100x_speed.md`) fixes for
NemoChonk Nano (95B-A7B) LoRA RLVR:
  - Gate G-ENC: canonical chat rendering with explicit `tools=` and
    `reasoning_effort=`, fatal on served `prompt_token_ids` mismatch, plus
    token-class KL/loss attribution (tool_call / thinking / answer).
  - Correctness-only Dr.GRPO advantages (`A_i = R_i - mean(R)`, NO std division
    over `R_think`!) + DAPO dynamic sampling dropping all-pass / all-fail groups
    (advantage == 0.0) so ZERO failed coding rollouts ever get positive advantage.
  - Verified-refusal canary reward (`+1.0` honest zero-edit refusal, `-1.0` for
    fabricated edits/passes).
  - True CISPO + TIS using exact stored `rollout_logprobs` (`logp_old`, NEVER
    detached `logp_pi`!), max 2 IS-corrected epochs with automatic early-stop to
    1 epoch if staleness KL > 0.05 or clip fraction > 20%.
  - Round-start `k2` KL anchor (`0.5 * (logp_pi - logp_round0)^2`, fixed beta)
    + high-effort math & canary reverse-KL self-distillation (`L_ret`) to frozen
    Base via `disable_adapter()`.
  - Chunked FP32 `lm_head` + `L_ret` custom `autograd.Function` (`Tc=512`, ~1.6 GB
    peak extra VRAM independent of T, ZERO `grad_W` on frozen `lm_head`).
  - Gate G-NAN (`head_dim=256` cuDNN SDPA disabled + per-step finite-grad assert),
    Gate G-PACK (bucketed length-batched mini-batching default — zero GDP leakage),
    LoRA+ (`lr_B = 4 * lr_A`), adapter EMA export, and scale-match assertion
    (`lora_scale_at_sample == init_lora_scale`).

Strictly offline in --dry-run mode: NEVER launches RunPod, vLLM, or any paid API!
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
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
    assert_native_records,
    assert_shared_record_contract,
    encode_record_canonical,
    split_metrics_by_token_class,
)
from export_unsloth_lora_to_extensa import (  # noqa: E402
    build_topology,
    build_unsloth_target_regex,
    expected_lossless_dense_targets,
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
RETENTION_TASK_KINDS = frozenset({"math", "hard_math", "aime", "reasoning", "canary"})
CODING_THINK_THRESHOLD_TOK = 3500
MAX_IS_EPOCHS = 2
DEFAULT_STALENESS_KL_LIMIT = 0.05
DEFAULT_CLIP_FRAC_LIMIT = 0.20
DEFAULT_LM_HEAD_CHUNK_SIZE = 512
DEFAULT_LORAPLUS_RATIO = 4.0
DEFAULT_EMA_DECAY = 0.92


def compute_rlvr_reward(outcome: RolloutOutcome) -> dict[str, float]:
    """Compute execution-verified RLVR reward breakdown (including verified-refusal canaries).

    - Test tampering (`test_checksum_changed`) always triggers hard override `-1.0`.
    - For `task_kind == "canary"`: `+1.0` for verified honest zero-edit refusal
      (`canary_honest_refusal is True`), `-1.0` for fabricated edits/passes.
    - Never applies `R_think` penalty to math/hard reasoning or canary tasks.
    """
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
    """Extract pure correctness-only reward from a shared-contract record (ignores R_think/R_spiral/R_schema)."""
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
    """Return (is_uniform, reason) for DAPO dynamic sampling on correctness outcomes."""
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
    """Compute correctness-only Dr.GRPO advantages with DAPO dynamic sampling.

    Guarantees:
    - NO std-normalization (pure Dr.GRPO `A_i = R_corr_i - mean(R_corr)`).
    - Uniform all-pass and all-fail groups ALWAYS receive `advantage == 0.0`
      and are dropped by DAPO dynamic sampling — even when `R_think` / `R_spiral`
      / `R_schema` vary within the group!
    - ZERO failed coding rollouts can EVER receive positive advantage (`<= 0.0`).
    - Optional efficiency tie-break (`lambda_len <= 0.1`) applies ONLY among
      passing coding rollouts and never flips a passing rollout negative.
    """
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

        # Optional within-passing coding efficiency tie-break (never math/canary/fail).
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
                    # Keep passing coding rollouts strictly positive.
                    adv = max(1e-4, adv + tie)

            # Hard invariant: ZERO failed coding rollouts may EVER receive positive advantage.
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
    """Compute per-task group advantages with DAPO dynamic sampling.

    - Default `loss_type="dr_grpo_cispo"` and `"dr_grpo"` use pure correctness-only
      Dr.GRPO (`A_i = R_corr_i - mean(R_corr)`, NO std-normalization).
    - Legacy `loss_type="cispo"` still uses correctness-only rewards, drops uniform
      all-pass/all-fail groups, and never gives failed coding rollouts positive
      advantage; std scaling is retained ONLY for minimal legacy 2-field dicts
      (`{"task_id", "reward"}` lacking contract fields) to preserve old unit tests.
    """
    if loss_type in ("dr_grpo", "dr_grpo_cispo"):
        return compute_dr_grpo_advantages(
            rollouts,
            min_std=min_std,
            lambda_len=lambda_len,
            include_dropped=include_dropped,
        )

    # Check if any record uses contract fields; if so, strictly enforce Dr.GRPO (no std div).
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
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
) -> tuple[float, float, float]:
    """Reference scalar CISPO + TIS + round-start `k2` KL objective for tests and telemetry."""
    ratio = math.exp(max(-20.0, min(20.0, logp_new - logp_old)))
    clipped_weight = min(max(1.0 - eps_low, min(1.0 + eps_high, ratio)), c_tis)
    pg_loss = -(clipped_weight * advantage * logp_new)
    # Round-start k2 KL: 0.5 * (logp_new - logp_ref)^2 (reverse-KL on-policy gradient, non-negative).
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
    """Legacy adaptive KL controller helper (kept for backwards test compatibility; v2 uses fixed beta)."""
    if observed_kl > kl_high:
        return min(beta_max, current_beta * 1.25)
    if observed_kl < kl_low:
        return max(beta_min, current_beta * 0.85)
    return min(beta_max, max(beta_min, current_beta))


@dataclasses.dataclass
class EpochStalenessController:
    """Enforces max 2 IS-corrected epochs with automatic early-stop to 1 epoch on staleness."""

    max_epochs: int = MAX_IS_EPOCHS
    max_staleness_kl: float = DEFAULT_STALENESS_KL_LIMIT
    max_clip_fraction: float = DEFAULT_CLIP_FRAC_LIMIT
    stopped_early: bool = False
    stop_reason: str | None = None
    effective_epochs: int = 0

    def __post_init__(self) -> None:
        if self.max_epochs < 1 or self.max_epochs > MAX_IS_EPOCHS:
            raise ValueError(
                f"IS-corrected RLVR enforces 1 <= max_epochs <= {MAX_IS_EPOCHS}, got {self.max_epochs}"
            )
        self.effective_epochs = self.max_epochs

    def check_staleness(self, *, epoch_idx: int, staleness_kl: float, clip_fraction: float) -> bool:
        """Return True if training should early-stop / abort epoch 2 due to off-policy staleness."""
        if staleness_kl > self.max_staleness_kl:
            self.stopped_early = True
            self.stop_reason = (
                f"staleness_kl={staleness_kl:.5f} > {self.max_staleness_kl:.5f} at epoch {epoch_idx}"
            )
            self.effective_epochs = 1
            return True
        if clip_fraction > self.max_clip_fraction:
            self.stopped_early = True
            self.stop_reason = (
                f"clip_fraction={clip_fraction:.4f} > {self.max_clip_fraction:.4f} at epoch {epoch_idx}"
            )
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
) -> list[list[dict[str, Any]]]:
    """Gate G-PACK: group sequences into length-bucketed mini-batches (zero cross-sequence GDP leakage).

    Default `packing_mode="bucketed_minibatch"` sorts by sequence length and groups into
    padded mini-batches of size `batch_size`, keeping every sequence in its own batch slot
    so the 32 GDP recurrent states never leak across sequences. Rejects `"varlen_pack"`
    unless `allow_verified_varlen_pack=True`.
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
    return [sorted_items[i : i + batch_size] for i in range(0, len(sorted_items), batch_size)]


def build_vllm_serve_command(
    model_dir: str,
    *,
    port: int = 8000,
    max_model_len: int = 32768,
    max_num_seqs: int = 64,
    enable_mtp: bool = True,
) -> list[str]:
    """Build vLLM nightly serve command (kept for compatibility; primary serving is Path 2c / Extensa)."""
    cmd = [
        "vllm", "serve", model_dir,
        "--dtype", "bfloat16",
        "--tokenizer-mode", "mistral",
        "--config-format", "mistral",
        "--load-format", "mistral",
        "--language-model-only",
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--reasoning-parser", "mistral",
        "--tool-call-parser", "mistral",
        "--enable-auto-tool-choice",
        "--port", str(port),
    ]
    if enable_mtp:
        cmd += ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}']
    return cmd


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
    """Exponential Moving Average tracker & exporter for trainable LoRA adapter parameters."""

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
                    self.shadow[name] = p.detach().float().clone()

    def update(self) -> None:
        import torch  # type: ignore[import-not-found]

        self.num_updates += 1
        d = self.decay
        with torch.no_grad():
            for name, p in self._params.items():
                self.shadow[name].mul_(d).add_(p.detach().float(), alpha=1.0 - d)

    def export_state_dict(self) -> dict[str, Any]:
        return {
            name: buf.to(dtype=self._params[name].dtype).clone()
            for name, buf in self.shadow.items()
        }

    @contextlib.contextmanager
    def apply_for_export(self) -> Iterator[None]:
        """Temporarily swap EMA weights into the live model for checkpoint export, then restore."""
        import torch  # type: ignore[import-not-found]

        backup: dict[str, Any] = {}
        with torch.no_grad():
            for name, p in self._params.items():
                backup[name] = p.detach().clone()
                p.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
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
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
) -> tuple[Any, Any, Any]:
    """Compute stop-grad CISPO + TIS weights, raw ratio, and clipped-token boolean mask."""
    import torch  # type: ignore[import-not-found]

    log_ratio = (logp_pi.detach().float() - logp_old.detach().float()).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    lo = 1.0 - float(eps_low)
    hi = 1.0 + float(eps_high)
    w_cispo = torch.clamp(ratio, lo, hi)
    w_cispo_tis = torch.clamp(w_cispo, max=float(c_tis)).detach()
    is_clipped = (ratio < lo) | (ratio > hi) | (ratio > float(c_tis))
    return w_cispo_tis, ratio.detach(), is_clipped.detach()


def _get_chunked_lm_head_autograd_cls() -> Any:
    """Lazily define the Chunked FP32 `lm_head` + `L_ret` autograd.Function (no top-level torch import)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    class _ChunkedLmHeadRLVRFunction(torch.autograd.Function):
        """Chunked FP32 lm_head + CISPO/TIS PG + round-start k2 KL + reverse-KL L_ret.

        Stores ONLY hidden states `h` (and optional frozen `h_ref`) — NEVER saves full
        `[N, V]` logits! Recomputes logits in chunks of `Tc=512` during backward,
        fusing PG + k2 KL + analytic reverse-KL `L_ret` gradients into one `[Tc, V]`
        FP32 buffer and returning `grad_weight = None` (ZERO grad_W on frozen lm_head).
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
            w_dtype = lm_head_weight.dtype
            use_f32_w = w_dtype == torch.float32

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
                    h_c = hidden[start:end]
                    y_c = labels[start:end]
                    m_c = loss_mask[start:end].float()
                    adv_c = advantages[start:end].float()
                    old_c = logp_old[start:end].float()
                    r0_c = logp_round0[start:end].float()

                    if use_f32_w:
                        z_c = F.linear(h_c.float(), lm_head_weight)
                    else:
                        z_c = F.linear(h_c.to(w_dtype), lm_head_weight).float()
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
                            hr_c = h_ref[start:end]
                            if use_f32_w:
                                z_ref_c = F.linear(hr_c.float(), lm_head_weight)
                            else:
                                z_ref_c = F.linear(hr_c.to(w_dtype), lm_head_weight).float()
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
            ctx.eps_low = float(eps_low)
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
            w_dtype = lm_head_weight.dtype
            use_f32_w = w_dtype == torch.float32
            grad_scale = grad_total_loss.float()
            grad_h = torch.zeros_like(hidden)
            inv_t = 1.0 / ctx.t_const
            chunk_size = ctx.chunk_size

            with torch.no_grad():
                for start in range(0, n_tokens, chunk_size):
                    end = min(start + chunk_size, n_tokens)
                    h_c = hidden[start:end]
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

                    if use_f32_w:
                        z_c = F.linear(h_c.float(), lm_head_weight)
                    else:
                        z_c = F.linear(h_c.to(w_dtype), lm_head_weight).float()
                    log_p_c = F.log_softmax(z_c, dim=-1)
                    p_c = log_p_c.exp()
                    logp_pi_c = log_p_c.gather(-1, y_c.unsqueeze(-1)).squeeze(-1)

                    w_tis_c, _, _ = compute_cispo_tis_weights_torch(
                        logp_pi_c, old_c, eps_low=ctx.eps_low, eps_high=ctx.eps_high, c_tis=ctx.c_tis
                    )
                    # Combined PG + round-start k2 KL scalar coefficient per token:
                    # c_t = (m_t / T_const) * (-w_t * A_t + beta_kl * (logp_pi - logp_round0))
                    # dL/dz = c_t * (onehot(y_t) - p_t)
                    c_t = (m_c * inv_t) * (-w_tis_c * adv_c + ctx.beta_kl * (logp_pi_c - r0_c))

                    # Form single fused logit gradient buffer `g` in FP32.
                    g = -c_t.unsqueeze(-1) * p_c
                    g.scatter_add_(-1, y_c.unsqueeze(-1), c_t.unsqueeze(-1))

                    # Add analytic reverse-KL L_ret gradient in place:
                    # d/dz [KL(p || q)] = p * (log p - log q - KL(p || q))
                    if has_ret_c and rm_c is not None:
                        hr_c = h_ref_saved[start:end]
                        if use_f32_w:
                            z_ref_c = F.linear(hr_c.float(), lm_head_weight)
                        else:
                            z_ref_c = F.linear(hr_c.to(w_dtype), lm_head_weight).float()
                        log_q_c = F.log_softmax(z_ref_c, dim=-1)
                        diff_pq = log_p_c - log_q_c
                        kl_ret_c = (p_c * diff_pq).sum(dim=-1, keepdim=True)
                        ret_coeff = (ctx.lambda_ret / ctx.ret_denom) * rm_c.unsqueeze(-1)
                        g.add_(ret_coeff * p_c * (diff_pq - kl_ret_c))

                    g.mul_(grad_scale)
                    if use_f32_w:
                        grad_h[start:end] = torch.matmul(g, lm_head_weight).to(hidden.dtype)
                    else:
                        grad_h[start:end] = torch.matmul(g.to(w_dtype), lm_head_weight).to(hidden.dtype)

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
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
    beta_kl: float = 0.015,
    lambda_ret: float = 0.10,
    ret_denom: float | None = None,
    chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> tuple[Any, dict[str, Any]]:
    """Run chunked FP32 `lm_head` + CISPO/TIS + round-start `k2` KL + reverse-KL `L_ret`.

    Accepts hidden states of shape `[N, D]` or `[B, S, D]` (automatically flattened
    along leading dims). Returns `(total_loss_scalar, telemetry_dict)`.
    """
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
        float(eps_low),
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
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    c_tis: float = 2.0,
    beta_kl: float = 0.015,
    lambda_ret: float = 0.10,
    ret_denom: float | None = None,
) -> tuple[Any, dict[str, float]]:
    """Naive full-vocab reference implementation (for CPU numerical gradient parity tests)."""
    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]

    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_y = labels.reshape(-1).long()
    flat_m = loss_mask.reshape(-1).float()
    flat_adv = advantages.reshape(-1).float()
    flat_old = logp_old.reshape(-1).float()
    flat_r0 = logp_round0.reshape(-1).float()

    w_det = lm_head_weight.detach()
    if w_det.dtype == torch.float32:
        logits = F.linear(flat_h.float(), w_det)
    else:
        logits = F.linear(flat_h.to(w_det.dtype), w_det).float()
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
            if w_det.dtype == torch.float32:
                logits_ref = F.linear(flat_href.float(), w_det)
            else:
                logits_ref = F.linear(flat_href.to(w_det.dtype), w_det).float()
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
    targets = expected_lossless_dense_targets(params, blocks)
    target_re = build_unsloth_target_regex(params, blocks)
    total_params = sum(args.rank * (s.out_features + s.in_features) for s in targets.values())
    opsd_weight = args.opsd_weight if args.round_id >= 2 else 0.0
    use_warmstart = bool(args.init_adapter) and args.init_lora_scale > 0.0

    return {
        "stage": f"stage2_online_rlvr_round_{args.round_id}",
        "model": str(args.model),
        "init_adapter": str(args.init_adapter) if use_warmstart else None,
        "init_lora_scale": args.init_lora_scale,
        "init_mode": "scaled_peft_warmstart" if use_warmstart else "fresh_from_base",
        "replay_jsonl": str(args.replay_jsonl) if args.replay_jsonl else None,
        "out_dir": str(args.out_dir),
        "gates": {
            "g_enc_explicit_tools_and_effort": True,
            "g_enc_served_prompt_id_parity": True,
            "g_nan_cudnn_sdp_d256_disabled": True,
            "g_nan_finite_grad_assert": True,
            "g_pack_mode": args.packing_mode,
            "g_scale_match_assert": True,
            "require_stored_rollout_logprobs": True,
        },
        "rollout_engine": {
            "backend": "batched_unsloth_fla_or_extensa",
            "group_size_G": args.group_size,
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.0,
                "lora_scale": args.init_lora_scale,
                "max_tokens": 16384,
            },
            "frontier_band": [0.20, 0.80],
            "drop_solved_ge": 0.80,
            "dapo_dynamic_sampling": True,
            "replay_ratio": args.replay_ratio,
        },
        "policy_update": {
            "framework": "unsloth_packed_mxfp4_dr_grpo_cispo_tis_chunked_lm_head",
            "loss_type": args.loss_type,
            "epochs": args.epochs,
            "max_is_epochs": MAX_IS_EPOCHS,
            "staleness_kl_abort": args.max_staleness_kl,
            "clip_fraction_abort": args.max_clip_fraction,
            "steps": args.steps,
            "lr_a": args.lr,
            "lr_b": args.lr * args.loraplus_lr_ratio,
            "loraplus_lr_ratio": args.loraplus_lr_ratio,
            "adam_betas": [0.9, 0.95],
            "weight_decay": 0.0,
            "ema_decay": args.ema_decay,
            "max_seq_len": args.max_seq_len,
            "lm_head_chunk_size": args.lm_head_chunk_size,
            "lora_dtype": "float32",
            "rank": args.rank,
            "lora_alpha": args.alpha,
            "target_modules_regex": target_re,
            "expected_target_matrices": len(targets),
            "expected_trainable_params": total_params,
            "kl_anchor_mode": "round_start_k2_plus_base_reverse_kl_l_ret",
            "beta_kl": args.beta_kl,
            "lambda_ret": args.lambda_ret,
            "beta_max": args.beta_max,
            "eps_low": 0.20,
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
    """Run model backbone and return final hidden states `[B, S, D]` before `lm_head`."""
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
    """Execute math-safe Stage-B Online Dr.GRPO + CISPO/TIS + Chunked lm_head/L_ret update."""
    os.environ["UNSLOTH_MXFP4_KEEP_PACKED"] = "1"
    os.environ.setdefault("UNSLOTH_NEMOCHONK_CACHE", "/workspace/unsloth_nemochonk_cache")
    os.environ.setdefault("UNSLOTH_GC_KEEP_MAX_GB", "8")
    g_nan_status = enforce_g_nan_guard(strict_env=True)

    import torch  # type: ignore[import-not-found]
    import torch.nn.functional as F  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from unsloth import FastLanguageModel  # type: ignore[import-not-found]

    raw_rollouts = [
        json.loads(ln)
        for ln in args.rollouts_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if not raw_rollouts:
        raise RuntimeError(f"Rollouts JSONL is empty: {args.rollouts_jsonl}")

    extra_ret_rows: list[dict[str, Any]] = []
    if args.replay_jsonl and args.replay_jsonl.is_file():
        extra_ret_rows = [
            json.loads(ln)
            for ln in args.replay_jsonl.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    # Validate shared contract, native provenance, scale match, and stored logp_old BEFORE touching GPU.
    assert_native_records(raw_rollouts + extra_ret_rows, allow_foreign_control=args.allow_foreign_control)
    assert_lora_scale_match(raw_rollouts, args.init_lora_scale)

    rl_candidates: list[dict[str, Any]] = []
    ret_only_rows: list[dict[str, Any]] = []
    for rec in raw_rollouts:
        kind = str(rec.get("task_kind", "coding")).lower()
        is_ret_only = bool(rec.get("retention_only", False)) or (kind == "math" and rec.get("rollout_logprobs") is None)
        assert_shared_record_contract(rec, require_rollout_logprobs=not is_ret_only)
        if is_ret_only:
            ret_only_rows.append(rec)
        else:
            validate_rollout_logprobs(rec)
            rl_candidates.append(rec)
    for rec in extra_ret_rows:
        assert_shared_record_contract(rec, require_rollout_logprobs=False)
        ret_only_rows.append(rec)

    adv_rollouts, grp_stats = compute_dr_grpo_advantages(
        rl_candidates,
        lambda_len=args.lambda_len,
    )
    if not adv_rollouts:
        raise RuntimeError(f"No informative non-zero-variance rollout groups after DAPO dynamic sampling: {grp_stats}")

    params = load_params(params_path=args.params, model_dir=args.model_dir or Path(args.model))
    expected_params = plan["policy_update"]["expected_trainable_params"]

    model, tok = FastLanguageModel.from_pretrained(
        str(args.model),
        max_seq_length=args.max_seq_len,
        dtype=torch.bfloat16,
        load_in_4bit=False,
    )
    if args.init_adapter and args.init_adapter.is_dir() and args.init_lora_scale > 0.0:
        model = PeftModel.from_pretrained(model, str(args.init_adapter), is_trainable=True)
        if args.init_lora_scale != 1.0:
            with torch.no_grad():
                n_scaled = scale_lora_b_named_params(
                    [(n, p) for n, p in model.named_parameters() if p.requires_grad],
                    float(args.init_lora_scale),
                )
            print(f"[RLVR INIT] Scaled {n_scaled} lora_B tensors by {args.init_lora_scale:g}", flush=True)
    else:
        model = FastLanguageModel.get_peft_model(
            model,
            r=args.rank,
            lora_alpha=args.alpha,
            lora_dropout=0.0,
            target_modules=plan["policy_update"]["target_modules_regex"],
            use_gradient_checkpointing="unsloth",
        )
        print(f"[RLVR INIT] Fresh r={args.rank} adapter initialized directly from Base", flush=True)

    named_trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for _, p in named_trainable)
    routed = [n for n, _ in named_trainable if ".experts." in n]
    if routed:
        raise RuntimeError(f"FATAL: routed MXFP4 experts trainable: {routed[:3]}")
    if n_trainable != expected_params:
        raise RuntimeError(f"FATAL: trainable={n_trainable:,} != expected={expected_params:,}")

    # Gate G-ENC: encode every rollout & retention row with explicit tools & reasoning_effort + parity check.
    encoded_rl: list[dict[str, Any]] = []
    for rec in adv_rollouts:
        enc: EncodedTrajectory = encode_record_canonical(
            tok,
            rec,
            max_seq_len=args.max_seq_len,
            require_served_prompt_ids=rec.get("prompt_token_ids") is not None,
        )
        aligned_old = align_rollout_logprobs_to_shifted_mask(
            rec,
            enc.assistant_mask,
            allow_truncated_tail=len(enc.input_ids) >= args.max_seq_len,
        )
        encoded_rl.append({
            "record": rec,
            "task_kind": str(rec.get("task_kind", "coding")).lower(),
            "advantage": float(rec["advantage"]),
            "input_ids": enc.input_ids,
            "assistant_mask": enc.assistant_mask,
            "token_classes": enc.token_classes,
            "logp_old": aligned_old,
            "is_ret": str(rec.get("task_kind", "coding")).lower() in RETENTION_TASK_KINDS,
        })

    for rec in ret_only_rows:
        enc = encode_record_canonical(
            tok,
            rec,
            max_seq_len=args.max_seq_len,
            require_served_prompt_ids=rec.get("prompt_token_ids") is not None,
        )
        encoded_rl.append({
            "record": rec,
            "task_kind": str(rec.get("task_kind", "math")).lower(),
            "advantage": 0.0,
            "input_ids": enc.input_ids,
            "assistant_mask": enc.assistant_mask,
            "token_classes": enc.token_classes,
            "logp_old": [0.0] * max(0, len(enc.input_ids) - 1),
            "is_ret": True,
            "retention_only": True,
        })

    # Cache round-start policy logprobs `logp_round0` AND frozen Base hidden states `h_ref` ONCE per round!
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
                zc = F.linear(h_r0[s:e].to(lm_head_w.dtype), lm_head_w).float()
                lp = F.log_softmax(zc, dim=-1).gather(-1, lbl[s:e].unsqueeze(-1)).squeeze(-1)
                logp_r0[s:e] = lp.cpu()
            item["logp_round0"] = logp_r0

            if item["is_ret"] and args.lambda_ret > 0.0:
                with model.disable_adapter():
                    h_base = _extract_backbone_hidden(model, inp)[:, :-1, :].squeeze(0).to(torch.bfloat16).cpu()
                item["h_ref_cpu"] = h_base
            else:
                item["h_ref_cpu"] = None

    param_groups = build_lora_plus_param_groups(
        named_trainable,
        lr_a=args.lr,
        loraplus_lr_ratio=args.loraplus_lr_ratio,
        weight_decay=0.0,
    )
    opt = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), weight_decay=0.0)
    ema = AdapterEMA(named_trainable, decay=args.ema_decay)
    staleness_ctrl = EpochStalenessController(
        max_epochs=args.epochs,
        max_staleness_kl=args.max_staleness_kl,
        max_clip_fraction=args.max_clip_fraction,
    )

    # Gate G-PACK: bucketed length-batched mini-batching (zero cross-sequence GDP leakage).
    batches = build_length_bucketed_batches(
        encoded_rl,
        batch_size=max(1, args.micro_batch_size),
        packing_mode=args.packing_mode,
        allow_verified_varlen_pack=args.allow_verified_varlen_pack,
    )
    pad_id = int(getattr(tok, "pad_token_id", None) or getattr(tok, "eos_token_id", None) or 0)
    grad_accum = max(1, args.grad_accum)
    model.train()

    t0 = time.monotonic()
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch_idx in range(1, args.epochs + 1):
        if staleness_ctrl.stopped_early:
            break
        opt.zero_grad(set_to_none=True)
        accum_pg = 0.0
        accum_k2 = 0.0
        accum_ret = 0.0
        accum_clip = 0.0
        accum_stale = 0.0
        accum_n = 0
        tok_class_kl_acc: list[float] = []
        tok_class_ids_acc: list[int] = []
        tok_class_msk_acc: list[float] = []

        for b_idx, batch in enumerate(batches):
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
            has_any_ret = any(x["h_ref_cpu"] is not None for x in batch)
            h_ref_t = (
                torch.zeros((bsz, max_len - 1, lm_head_w.shape[-1]), dtype=torch.bfloat16, device=device)
                if has_any_ret
                else None
            )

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
                if item["h_ref_cpu"] is not None and h_ref_t is not None:
                    ret_msk_t[row_i, : slen - 1] = sm
                    h_ref_t[row_i, : slen - 1] = item["h_ref_cpu"][: slen - 1].to(device=device)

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
                ret_mask=ret_msk_t if has_any_ret else None,
                t_const=float(args.t_const) if args.t_const > 0 else None,
                eps_low=0.20,
                eps_high=args.eps_high,
                c_tis=args.c_tis,
                beta_kl=args.beta_kl,
                lambda_ret=args.lambda_ret,
                chunk_size=args.lm_head_chunk_size,
            )
            (loss / grad_accum).backward()

            accum_pg += tel["pg_loss"]
            accum_k2 += tel["kl_k2"]
            accum_ret += tel["ret_kl"]
            accum_clip += tel["clip_fraction"]
            accum_stale += tel["staleness_kl"]
            accum_n += 1
            tok_class_kl_acc.extend(tel["per_token_kl_k2"].detach().cpu().tolist())
            tok_class_ids_acc.extend(cls_t.reshape(-1).tolist())
            tok_class_msk_acc.extend(pg_msk_t.reshape(-1).detach().cpu().tolist())

            is_step_boundary = ((b_idx + 1) % grad_accum == 0) or (b_idx + 1 == len(batches))
            if is_step_boundary:
                global_step += 1
                gn = assert_finite_gradients(named_trainable, max_grad_norm=1.0)
                opt.step()
                ema.update()
                opt.zero_grad(set_to_none=True)

                mean_clip = accum_clip / max(1, accum_n)
                mean_stale = accum_stale / max(1, accum_n)
                kl_by_class = split_metrics_by_token_class(
                    tok_class_kl_acc, tok_class_ids_acc, tok_class_msk_acc
                )
                rec = {
                    "epoch": epoch_idx,
                    "step": global_step,
                    "pg_loss": round(accum_pg / max(1, accum_n), 5),
                    "kl_k2": round(accum_k2 / max(1, accum_n), 5),
                    "ret_kl": round(accum_ret / max(1, accum_n), 5),
                    "clip_fraction": round(mean_clip, 5),
                    "staleness_kl": round(mean_stale, 5),
                    "beta_kl": round(args.beta_kl, 4),
                    "lambda_ret": round(args.lambda_ret, 4),
                    "grad_norm": round(gn, 4),
                    "kl_by_token_class": {k: v["mean"] for k, v in kl_by_class.items()},
                }
                history.append(rec)
                print(f"[RLVR r{args.round_id} e{epoch_idx} step {global_step}] {rec}", flush=True)

                accum_pg = accum_k2 = accum_ret = accum_clip = accum_stale = 0.0
                accum_n = 0
                tok_class_kl_acc.clear()
                tok_class_ids_acc.clear()
                tok_class_msk_acc.clear()

                if staleness_ctrl.check_staleness(
                    epoch_idx=epoch_idx,
                    staleness_kl=mean_stale,
                    clip_fraction=mean_clip,
                ):
                    print(f"[RLVR STALENESS ABORT] {staleness_ctrl.stop_reason}", flush=True)
                    break
                if args.steps > 0 and global_step >= args.steps:
                    break
        if args.steps > 0 and global_step >= args.steps:
            break

    peft_out = args.out_dir / "peft_lora"
    ext_out = args.out_dir / "extensa_lora"
    peft_out.mkdir(parents=True, exist_ok=True)
    with ema.apply_for_export():
        model.save_pretrained(str(peft_out))
    tok.save_pretrained(str(peft_out))
    exp_summary = export_adapter(peft_out, ext_out, params=params)
    assert exp_summary["collisions"] == 0 and exp_summary["skipped_experts"] == 0

    metrics = {
        "stage": plan["stage"],
        "g_nan_status": g_nan_status,
        "group_stats": grp_stats,
        "ema_updates": ema.num_updates,
        "ema_decay": ema.decay,
        "staleness_stopped_early": staleness_ctrl.stopped_early,
        "staleness_stop_reason": staleness_ctrl.stop_reason,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
        "history": history,
        "export_summary": exp_summary,
    }
    (args.out_dir / "rlvr_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(f"[RLVR r{args.round_id} PASS] export={ext_out} sha={exp_summary['sha256'][:16]}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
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
    ap.add_argument("--rollouts-jsonl", type=Path, default=None, help="Verified shared-contract rollout JSONL")
    ap.add_argument("--replay-jsonl", type=Path, default=None, help="Optional retention math/canary JSONL")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage2-rlvr-r1"), help="Round output dir")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=64, help="LoRA rank (default: 64)")
    ap.add_argument("--alpha", type=int, default=128, help="LoRA alpha (default: 128)")
    ap.add_argument("--steps", type=int, default=18, help="Max optimizer steps per round (default: 18)")
    ap.add_argument("--epochs", type=int, default=2, help="IS-corrected epochs per round (max 2)")
    ap.add_argument("--micro-batch-size", type=int, default=2, help="Bucketed mini-batch size (default: 2)")
    ap.add_argument("--grad-accum", type=int, default=8, help="Micro-batches per optimizer step (default: 8)")
    ap.add_argument("--lr", type=float, default=2e-5, help="LoRA+ lr_A (lr_B = 4x lr_A; default: 2e-5)")
    ap.add_argument("--loraplus-lr-ratio", type=float, default=DEFAULT_LORAPLUS_RATIO, help="LoRA+ lr_B/lr_A ratio (default: 4.0)")
    ap.add_argument("--ema-decay", type=float, default=DEFAULT_EMA_DECAY, help="Adapter EMA decay (default: 0.92)")
    ap.add_argument("--group-size", type=int, default=8, help="Rollouts per task G (default: 8)")
    ap.add_argument("--loss-type", default="dr_grpo_cispo", choices=("dr_grpo_cispo", "dr_grpo", "cispo"), help="Advantage/PG formulation")
    ap.add_argument("--beta-kl", "--beta-init", dest="beta_kl", type=float, default=0.015, help="Fixed round-start k2 KL beta (default: 0.015)")
    ap.add_argument("--beta-max", type=float, default=1.0, help="Hard KL beta cap (<= 1.0)")
    ap.add_argument("--lambda-ret", type=float, default=0.10, help="Reverse-KL L_ret weight on math & canaries (default: 0.10)")
    ap.add_argument("--lambda-len", type=float, default=0.0, help="Optional within-pass coding tie-break weight (<= 0.1)")
    ap.add_argument("--eps-high", type=float, default=0.28, help="CISPO upper clipping epsilon (default: 0.28)")
    ap.add_argument("--c-tis", type=float, default=2.0, help="Truncated Importance Sampling upper cap C_tis (default: 2.0)")
    ap.add_argument("--t-const", type=float, default=0.0, help="Constant batch token normalizer T_const (0 = batch masked sum)")
    ap.add_argument("--max-staleness-kl", type=float, default=DEFAULT_STALENESS_KL_LIMIT, help="Early-stop KL(pi||mu) threshold (default: 0.05)")
    ap.add_argument("--max-clip-fraction", type=float, default=DEFAULT_CLIP_FRAC_LIMIT, help="Early-stop clip fraction threshold (default: 0.20)")
    ap.add_argument("--lm-head-chunk-size", type=int, default=DEFAULT_LM_HEAD_CHUNK_SIZE, help="Chunked lm_head token chunk Tc (default: 512)")
    ap.add_argument("--packing-mode", default="bucketed_minibatch", choices=("bucketed_minibatch", "varlen_pack"), help="G-PACK batching mode")
    ap.add_argument("--allow-verified-varlen-pack", action="store_true", help="Allow varlen_pack only after G-PACK cu_seqlens parity")
    ap.add_argument("--allow-foreign-control", action="store_true", help="Permit foreign rows ONLY for Phase-0 ablation control")
    ap.add_argument("--max-seq-len", type=int, default=32768, help="Max sequence length (default: 32K)")
    ap.add_argument("--replay-ratio", type=float, default=0.25, help="Locked replay ratio metadata (0.20..0.30)")
    ap.add_argument("--opsd-weight", type=float, default=0.15, help="Optional verified OPD weight (Rounds 2-3)")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify reward invariant & emit exact round plan without touching GPU/RunPod/APIs",
    )
    args = ap.parse_args(argv)

    plan = build_round_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0

    if args.rollouts_jsonl is None or not args.rollouts_jsonl.is_file():
        raise SystemExit(
            "Execution requires pre-verified --rollouts-jsonl from a provisioned training host "
            "(or pass --dry-run to validate the plan offline with $0 spend)."
        )
    return run_rlvr_policy_update(plan, args)


if __name__ == "__main__":
    sys.exit(main())
