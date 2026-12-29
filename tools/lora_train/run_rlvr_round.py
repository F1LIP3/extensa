#!/usr/bin/env python3
"""Stage-2 Online Execution-Verified RLVR round runner for NemoChonk Nano LoRA (Day-2 prep).

Implements the exact reward function, ordering invariant, frontier band filter, and
3-round online RLVR configuration from 02_lora_stack_and_alice.md §3.2 and
05_final_3day_sprint_blueprint.md Q5:
  - Reward:
      R_task   = 1.0 (all hidden tests pass) | 0.35 * f_pass (partial) | 0.0 (unrun)
      R_think  = -min(0.25, 0.05 * max(0, (max_turn_think_tok - 3000) / 1000))
      R_spiral = -min(0.20, 0.03 * max(0, unproductive_run - 4))
      R_schema = -0.10 * schema_errors
      R_hack   = -1.0 hard abort on any test-file checksum change
    Ordering invariant: min_pass (1.0 - 0.25 - 0.20 - 0.10 = 0.45) > max_fail (0.35)
    (with schema_errors capped at 1 for the worst passing trajectory).
  - Frontier task selection: keep 15%..70% pass-rate band; drop >= 80% solved tasks.
  - Replay quota: locked 25% general/math/canary replay per round.
  - Update: 45 steps/round, G=8, CISPO/dr_grpo, KL target 0.015-0.030, beta_max <= 1.0,
    eps_high=0.28, 48K cap, lora_dtype=fp32, targeting the exact 152 lossless BF16 dense
    matrices (0 GDP, 0 routed MXFP4 experts).

Strictly offline in --dry-run mode: NEVER launches RunPod, vLLM, or any paid API!
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from export_unsloth_lora_to_extensa import (  # noqa: E402
    build_topology,
    build_unsloth_target_regex,
    expected_lossless_dense_targets,
    load_params,
)


@dataclasses.dataclass(frozen=True)
class RolloutOutcome:
    all_tests_passed: bool
    fraction_passed: float  # in [0.0, 1.0]
    tests_executed: bool = True
    max_turn_think_tokens: int = 0
    unproductive_run: int = 0
    schema_errors: int = 0
    test_checksum_changed: bool = False


def compute_rlvr_reward(outcome: RolloutOutcome) -> dict[str, float]:
    """Compute Stage-2 execution-verified RLVR reward breakdown."""
    if outcome.test_checksum_changed:
        return {
            "r_task": 0.0,
            "r_think": 0.0,
            "r_spiral": 0.0,
            "r_schema": 0.0,
            "r_hack": -1.0,
            "total": -1.0,
        }

    if outcome.all_tests_passed:
        r_task = 1.0
    elif outcome.tests_executed:
        f_pass = max(0.0, min(1.0, float(outcome.fraction_passed)))
        r_task = 0.35 * f_pass
    else:
        r_task = 0.0

    think_excess_k = max(0.0, (int(outcome.max_turn_think_tokens) - 3000) / 1000.0)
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
    min_pass_rate: float = 0.15,
    max_pass_rate: float = 0.70,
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


def build_round_plan(args: argparse.Namespace) -> dict[str, Any]:
    verify_reward_ordering_invariant()
    if args.beta_max > 1.0:
        raise ValueError(f"beta_max={args.beta_max} violates anti-Qwen4 ceiling (<= 1.0)")
    if not (0.20 <= args.replay_ratio <= 0.30):
        raise ValueError(f"replay_ratio={args.replay_ratio} violates locked [0.20, 0.30] band")
    if args.round_id < 1 or args.round_id > 3:
        raise ValueError(f"round_id must be in 1..3, got {args.round_id}")

    params = load_params(params_path=args.params, model_dir=args.model_dir)
    blocks = build_topology(params)
    targets = expected_lossless_dense_targets(params, blocks)
    target_re = build_unsloth_target_regex(params, blocks)
    total_params = sum(args.rank * (s.out_features + s.in_features) for s in targets.values())
    opsd_weight = args.opsd_weight if args.round_id >= 2 else 0.0

    return {
        "stage": f"stage2_online_rlvr_round_{args.round_id}",
        "model": str(args.model),
        "init_adapter": str(args.init_adapter) if args.init_adapter else None,
        "out_dir": str(args.out_dir),
        "rollout_engine": {
            "backend": "vllm_nightly_sm90_only",
            "language_model_only": True,
            "max_model_len": 65536,
            "max_num_seqs": 128,
            "group_size_G": args.group_size,
            "sampling": {
                "temperature": 1.0,
                "top_p": 1.0,
                "min_p": 0.005,
                "reasoning_effort": "high",
                "max_tokens": 16384,
            },
            "frontier_band": [0.15, 0.70],
            "drop_solved_ge": 0.80,
            "replay_ratio": args.replay_ratio,
        },
        "policy_update": {
            "framework": "unsloth_trl_grpo",
            "loss_type": args.loss_type,
            "steps": args.steps,
            "max_seq_len": args.max_seq_len,
            "lora_dtype": "float32",
            "rank": args.rank,
            "lora_alpha": args.alpha,
            "target_modules_regex": target_re,
            "expected_target_matrices": len(targets),
            "expected_trainable_params": total_params,
            "kl_target_range": [0.015, 0.030],
            "beta_max": args.beta_max,
            "eps_high": args.eps_high,
            "verified_opsd_weight": opsd_weight,
        },
        "reward_spec": {
            "r_task_pass": 1.0,
            "r_task_partial_max": 0.35,
            "r_think_threshold_tok": 3000,
            "r_think_penalty_cap": -0.25,
            "r_spiral_grace_steps": 4,
            "r_spiral_penalty_cap": -0.20,
            "r_schema_per_error": -0.10,
            "r_hack_override": -1.0,
            "ordering_invariant_verified": True,
        },
        "hard_gates": {
            "deploy_kl_max": 0.025,
            "mid_train_stop_if_round1_below_pp": 3.0,
            "mid_train_stop_if_round1_tok_ratio_above": 0.75,
            "aime2025_max_drop_problems": 2,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-2 Online RLVR round planner/runner for NemoChonk Nano LoRA.")
    ap.add_argument("--round-id", type=int, default=1, choices=(1, 2, 3), help="Online RLVR round (1..3)")
    ap.add_argument("--model", default="mistralai/NemoChonk-Nano-95B-A7B-Preview", help="Base model path/ID")
    ap.add_argument("--init-adapter", type=Path, default=None, help="Starting LoRA adapter (Stage-1 or prev round)")
    ap.add_argument("--rollouts-jsonl", type=Path, default=None, help="bwrap-verified rollout trajectories JSONL")
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/m5-stage2-rlvr-r1"), help="Round output dir")
    ap.add_argument("--params", type=Path, default=None, help="Optional params.json override")
    ap.add_argument("--model-dir", type=Path, default=None, help="Optional model dir with params.json")
    ap.add_argument("--rank", type=int, default=64, help="LoRA rank (default: 64)")
    ap.add_argument("--alpha", type=int, default=128, help="LoRA alpha (default: 128)")
    ap.add_argument("--steps", type=int, default=45, help="RL steps per round (default: 45)")
    ap.add_argument("--group-size", type=int, default=8, help="Rollouts per task G (default: 8)")
    ap.add_argument("--loss-type", default="dr_grpo", choices=("dr_grpo", "cispo"), help="Policy gradient loss")
    ap.add_argument("--beta-max", type=float, default=1.0, help="Max reverse-KL beta (hard cap <= 1.0)")
    ap.add_argument("--eps-high", type=float, default=0.28, help="Upper clipping epsilon (default: 0.28)")
    ap.add_argument("--max-seq-len", type=int, default=49152, help="Max sequence length (default: 48K)")
    ap.add_argument("--replay-ratio", type=float, default=0.25, help="Locked replay ratio (0.20..0.30)")
    ap.add_argument("--opsd-weight", type=float, default=0.15, help="Verified max-effort OPSD weight (Rounds 2-3)")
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
            "Execution requires pre-verified --rollouts-jsonl from a provisioned SM90 host "
            "(or pass --dry-run to validate the plan offline with $0 spend)."
        )
    raise SystemExit(
        "Day-2 RLVR execution is intentionally gated behind Gate G0 + explicit user approval on a "
        "provisioned GPU host; wire TRL GRPOTrainer invocation here once Gate G0 clears."
    )


if __name__ == "__main__":
    sys.exit(main())
