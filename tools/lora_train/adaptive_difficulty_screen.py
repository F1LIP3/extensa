#!/usr/bin/env python3
"""Bounded 2-stage adaptive difficulty screener + pass@1 vs pass@8 headroom probe.

Implements the Wave-1 Lane-3 screening contract from the master blueprint
(05_master_lora_plan_and_100x_speed.md §B.4, 03_data_eval_design.md "Bounded
collection and gates"):

  Stage 1 (fast filter, G=2): run 2 frozen low-effort base seeds per task.
    - 2/2 pass  -> DROP (too easy, would saturate training)
    - 1/2 pass  -> KEEP immediately (mixed, in the target band)
    - 0/2 pass  -> escalate selectively to Stage 2
  Stage 2 (confirm, G=4 total): add 2 more seeds for escalated tasks.
    - retain clean successes on 1/4 or 2/4 (the 25-50% frontier proxy band)
    - drop 0/4 (too hard) and 3/4 or 4/4 (too easy)
  Target: 20-50% base pass rate. Hard attempt cap: --max-attempts 1200.

Headroom probe (--mode headroom): computes the unbiased pass@k estimator
(Chen et al., 2021 "Evaluating Large Language Models Trained on Code":
  pass@k = 1 - C(n-c, k) / C(n, k)   for n >= k, else 1 - prod_{i=0..k-1} (n-c-i)/(n-i)
) and checks the Stage-B gate: pass@8 >= 2.0 * pass@1 before allowing RLVR spend.

Modes:
  --from-rollouts <jsonl>   offline replay over existing rollout JSONL rows
  --endpoint <url>          live HTTP endpoint mode (OpenAI-style /v1/chat/completions);
                            --tasks must then be JSONL rows carrying task_id + messages
                            so the model sees the ACTUAL task (dummy prompts are never
                            sent) and a missing verified_pass verdict raises (fail-closed)
  --dry-run                 plan only, zero network / zero rollout calls

Pure Python stdlib. Offline/dry-run safe by default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

# ---------------------------------------------------------------------------
# Unbiased pass@k estimator (Chen et al., 2021)
# ---------------------------------------------------------------------------


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k: 1 - C(n-c, k) / C(n, k).

    n = total samples, c = correct samples, k = k in pass@k.
    Returns 1.0 when k > n - c is impossible to fail (all-subsets-correct case)
    and 0.0 when c == 0. Matches the Chen et al. estimator exactly.
    """
    if n <= 0 or k <= 0:
        return 0.0
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    # 1 - prod_{i=0}^{k-1} (n - c - i) / (n - i)
    prod = 1.0
    for i in range(k):
        prod *= (n - c - i) / (n - i)
    return 1.0 - prod


# ---------------------------------------------------------------------------
# Screening state machine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaskScreenResult:
    task_id: str
    attempts: int
    passes: int
    decision: str  # "keep" | "drop_easy" | "drop_hard" | "escalated_keep" | "escalated_drop" | "capped"
    stage: int     # 1 or 2
    pass_rate: float
    detail: str = ""


@dataclass
class ScreenConfig:
    max_attempts: int = 1200
    target_low: float = 0.20
    target_high: float = 0.50
    stage1_g: int = 2
    stage2_extra_g: int = 2  # total G=4 after escalation
    max_escalations: int = 160
    seed_base: int = 0


@dataclass
class ScreenReport:
    results: list[TaskScreenResult] = field(default_factory=list)
    total_attempts: int = 0
    kept: list[str] = field(default_factory=list)
    dropped_easy: list[str] = field(default_factory=list)
    dropped_hard: list[str] = field(default_factory=list)
    capped: list[str] = field(default_factory=list)

    @property
    def kept_pass_rate(self) -> float:
        if not self.kept:
            return 0.0
        rates = [r.pass_rate for r in self.results if r.task_id in set(self.kept)]
        return sum(rates) / len(rates) if rates else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_attempts": self.total_attempts,
            "n_tasks": len(self.results),
            "n_kept": len(self.kept),
            "n_dropped_easy": len(self.dropped_easy),
            "n_dropped_hard": len(self.dropped_hard),
            "n_capped": len(self.capped),
            "kept_pass_rate": round(self.kept_pass_rate, 4),
            "kept_ids": self.kept,
            "results": [
                {
                    "task_id": r.task_id,
                    "attempts": r.attempts,
                    "passes": r.passes,
                    "decision": r.decision,
                    "stage": r.stage,
                    "pass_rate": round(r.pass_rate, 4),
                    "detail": r.detail,
                }
                for r in self.results
            ],
        }


def _task_sort_key(task_id: str) -> str:
    """Ascending SHA-256 of task ID for deterministic tie-breaking."""
    return hashlib.sha256(task_id.encode("utf-8")).hexdigest()


def run_adaptive_screen(
    task_ids: list[str],
    rollout_fn: Callable[[str, int], bool],
    config: ScreenConfig | None = None,
) -> ScreenReport:
    """Run the bounded 2-stage adaptive screen.

    ``rollout_fn(task_id, seed) -> bool`` returns True when the rollout passes.
    Seeds are derived deterministically from ``config.seed_base`` + attempt index.
    """
    cfg = config or ScreenConfig()
    report = ScreenReport()
    attempts_used = 0

    # Deterministic order: ascending SHA-256 of task ID
    ordered = sorted(task_ids, key=_task_sort_key)

    # Stage 1: G=2 fast filter
    stage1: list[tuple[str, int]] = []  # (task_id, passes)
    for tid in ordered:
        if attempts_used + cfg.stage1_g > cfg.max_attempts:
            report.capped.append(tid)
            report.results.append(
                TaskScreenResult(tid, 0, 0, "capped", 1, 0.0, "attempt cap reached in stage 1")
            )
            continue
        passes = 0
        for i in range(cfg.stage1_g):
            seed = cfg.seed_base + attempts_used + i
            if rollout_fn(tid, seed):
                passes += 1
        attempts_used += cfg.stage1_g
        report.total_attempts = attempts_used
        stage1.append((tid, passes))

        if passes == 2:
            report.dropped_easy.append(tid)
            report.results.append(
                TaskScreenResult(tid, 2, 2, "drop_easy", 1, 1.0, "2/2 too easy")
            )
        elif passes == 1:
            report.kept.append(tid)
            report.results.append(
                TaskScreenResult(tid, 2, 1, "keep", 1, 0.5, "1/2 mixed, keep immediately")
            )
        else:
            # 0/2 -> candidate for escalation
            report.results.append(
                TaskScreenResult(tid, 2, 0, "escalated_keep" if False else "pending", 1, 0.0, "0/2, escalate candidate")
            )

    # Stage 2: escalate 0/2 tasks selectively (ascending SHA-256 order), up to max_escalations
    escalate_candidates = sorted(
        [tid for tid, p in stage1 if p == 0], key=_task_sort_key
    )[: cfg.max_escalations]

    # Remove the "pending" placeholders for escalated tasks; re-add with final decision
    report.results = [r for r in report.results if r.decision != "pending"]

    n_escalated = 0
    for tid in escalate_candidates:
        extra = cfg.stage2_extra_g
        if attempts_used + extra > cfg.max_attempts:
            report.capped.append(tid)
            report.results.append(
                TaskScreenResult(tid, 2, 0, "capped", 1, 0.0, "attempt cap reached before escalation")
            )
            continue
        if n_escalated >= cfg.max_escalations:
            report.capped.append(tid)
            report.results.append(
                TaskScreenResult(tid, 2, 0, "capped", 1, 0.0, "escalation cap reached")
            )
            continue
        n_escalated += 1
        extra_passes = 0
        for i in range(extra):
            seed = cfg.seed_base + attempts_used + i
            if rollout_fn(tid, seed):
                extra_passes += 1
        attempts_used += extra
        report.total_attempts = attempts_used
        total_passes = extra_passes  # stage-1 was 0/2
        total_attempts = cfg.stage1_g + extra
        rate = total_passes / total_attempts

        if total_passes in (1, 2):
            decision = "escalated_keep"
            report.kept.append(tid)
            detail = f"{total_passes}/{total_attempts} in frontier band"
        elif total_passes == 0:
            decision = "escalated_drop"
            report.dropped_hard.append(tid)
            detail = f"0/{total_attempts} too hard"
        else:
            decision = "escalated_drop"
            report.dropped_easy.append(tid)
            detail = f"{total_passes}/{total_attempts} too easy after confirm"
        report.results.append(
            TaskScreenResult(tid, total_attempts, total_passes, decision, 2, rate, detail)
        )

    # Any 0/2 tasks not escalated (over cap) are dropped_hard by default
    escalated_set = set(escalate_candidates)
    for tid, p in stage1:
        if p == 0 and tid not in escalated_set and tid not in report.capped:
            report.dropped_hard.append(tid)
            report.results.append(
                TaskScreenResult(tid, 2, 0, "drop_hard", 1, 0.0, "0/2 not escalated (over cap)")
            )

    report.total_attempts = attempts_used
    return report


# ---------------------------------------------------------------------------
# Headroom probe: pass@1 vs pass@8
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeadroomResult:
    task_id: str
    n: int
    c: int
    pass_at_1: float
    pass_at_8: float
    headroom_ratio: float
    gate_pass: bool


def compute_headroom(
    rollouts_by_task: dict[str, list[bool]],
    *,
    k: int = 8,
    gate_ratio: float = 2.0,
) -> list[HeadroomResult]:
    """Compute per-task pass@1, pass@k and the pass@k >= gate_ratio * pass@1 gate."""
    out: list[HeadroomResult] = []
    for tid in sorted(rollouts_by_task):
        results = rollouts_by_task[tid]
        n = len(results)
        c = sum(1 for r in results if r)
        p1 = pass_at_k(n, c, 1)
        pk = pass_at_k(n, c, k)
        ratio = (pk / p1) if p1 > 0 else (float("inf") if pk > 0 else 0.0)
        # Gate requires pass@1 > 0 (a 0% base pass rate shows no headroom,
        # it means the task is too hard -- not that RLVR can sharpen it).
        gate = p1 > 0 and pk >= gate_ratio * p1
        out.append(HeadroomResult(tid, n, c, p1, pk, ratio, gate))
    return out


def pool_headroom_summary(
    results: list[HeadroomResult],
    *,
    gate_ratio: float = 2.0,
) -> dict[str, Any]:
    """P1-9: pool-level mean(pass@k) vs mean(pass@1) headroom metrics (fixes per-task >0.50 trap)."""
    if not results:
        return {
            "tasks": 0,
            "mixed_tasks": 0,
            "mean_pass_at_1": 0.0,
            "mean_pass_at_8": 0.0,
            "pool_headroom_ratio": 0.0,
            "pool_headroom_delta": 0.0,
            "per_task_gate_passes": 0,
            "pool_gate_pass": False,
        }
    mean_p1 = sum(r.pass_at_1 for r in results) / len(results)
    mean_pk = sum(r.pass_at_8 for r in results) / len(results)
    pool_ratio = (mean_pk / mean_p1) if mean_p1 > 0.0 else 0.0
    mixed = sum(1 for r in results if 0 < r.c < r.n)
    per_task_passes = sum(1 for r in results if r.gate_pass)
    pool_ok = (mean_p1 > 0.0) and (mixed >= 1) and (pool_ratio >= gate_ratio)
    return {
        "tasks": len(results),
        "mixed_tasks": mixed,
        "mean_pass_at_1": round(mean_p1, 6),
        "mean_pass_at_8": round(mean_pk, 6),
        "pool_headroom_ratio": round(pool_ratio, 6),
        "pool_headroom_delta": round(mean_pk - mean_p1, 6),
        "per_task_gate_passes": per_task_passes,
        "pool_gate_pass": pool_ok,
    }


def headroom_gateway_pass(
    results: list[HeadroomResult],
    *,
    min_tasks: int = 1,
    gate_ratio: float = 2.0,
) -> bool:
    """Stage-B spend gate: pool-level mean(pass@k) >= gate_ratio * mean(pass@1) OR per-task majority."""
    if len(results) < min_tasks:
        return False
    summary = pool_headroom_summary(results, gate_ratio=gate_ratio)
    if summary["pool_gate_pass"]:
        return True
    return summary["per_task_gate_passes"] > len(results) / 2


# ---------------------------------------------------------------------------
# Offline replay over existing rollout JSONL
# ---------------------------------------------------------------------------


def load_rollouts_by_task(path: Path) -> dict[str, list[bool]]:
    """Load {task_id: [bool, ...]} from a rollout JSONL file.

    Accepts rows with any of: ``verified_pass``, ``v_exec`` (1/0), ``passed``.
    Groups by ``task_id``.
    """
    by_task: dict[str, list[bool]] = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tid = row.get("task_id")
            if not tid:
                continue
            passed: bool
            if "verified_pass" in row:
                passed = bool(row["verified_pass"])
            elif "v_exec" in row:
                passed = bool(row["v_exec"])
            elif "passed" in row:
                passed = bool(row["passed"])
            else:
                continue
            by_task.setdefault(tid, []).append(passed)
    return by_task


def replay_screen_from_rollouts(
    path: Path,
    config: ScreenConfig | None = None,
) -> ScreenReport:
    """Replay the adaptive screen offline over an existing rollout JSONL.

    For each task, the first G=2 rollouts (sorted by rollout_idx / sample_idx)
    act as Stage 1; the next 2 act as Stage 2 escalation. This mirrors the
    historical yield-receipt replay on trajectories.jsonl.
    """
    cfg = config or ScreenConfig()
    by_task = load_rollouts_by_task(path)

    def make_rollout_fn() -> Callable[[str, int], bool]:
        # Pre-sort each task's rollouts; rollout_fn consumes them in order.
        ordered: dict[str, list[bool]] = {}
        for tid, results in by_task.items():
            ordered[tid] = list(results)
        counters: dict[str, int] = {}

        def fn(tid: str, seed: int) -> bool:
            idx = counters.get(tid, 0)
            counters[tid] = idx + 1
            results = ordered.get(tid, [])
            if idx < len(results):
                return results[idx]
            return False  # no more historical rollouts -> counts as fail

        return fn

    return run_adaptive_screen(sorted(by_task), make_rollout_fn(), config)


# ---------------------------------------------------------------------------
# Live HTTP endpoint mode
# ---------------------------------------------------------------------------


def make_http_rollout_fn(
    endpoint: str,
    *,
    task_messages: Mapping[str, list[dict[str, Any]]] | Callable[[str], list[dict[str, Any]]],
    model: str = "nemochonk-base",
    effort: str = "low",
    timeout_s: float = 120.0,
    max_tokens: int = 8192,
) -> Callable[[str, int], bool]:
    """Build a rollout_fn that sends the ACTUAL task messages to an OpenAI-style
    /v1/chat/completions endpoint.

    ``task_messages`` maps task_id -> the task's full message list (or a
    callable returning it). Fail-closed: raises when a task has no messages
    (dummy "task_id=..." prompts are never sent) and when the response carries
    no ``verified_pass`` verdict -- use Lane 2's batched_rollout_engine for
    real verification instead of silently scoring every task as failed.
    """
    url = endpoint.rstrip("/")
    if not url.endswith("/v1/chat/completions"):
        url = url + "/v1/chat/completions"

    def lookup(task_id: str) -> list[dict[str, Any]]:
        messages = task_messages(task_id) if callable(task_messages) else task_messages.get(task_id)
        if not messages:
            raise RuntimeError(
                f"task {task_id!r} has no messages; refusing to send a dummy prompt "
                f"(pass the task's real messages via task_messages)"
            )
        return messages

    def fn(task_id: str, seed: int) -> bool:
        body = json.dumps(
            {
                "model": model,
                "messages": lookup(task_id),
                "reasoning_effort": effort,
                "max_tokens": max_tokens,
                "seed": seed,
                "metadata": {"task_id": task_id, "screen_seed": seed},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        # Server-side verification: verified_pass MUST be present (fail-closed).
        if isinstance(payload, dict):
            if "verified_pass" in payload:
                return bool(payload["verified_pass"])
            md = payload.get("metadata")
            if isinstance(md, dict) and "verified_pass" in md:
                return bool(md["verified_pass"])
        raise RuntimeError(
            f"endpoint response for task {task_id!r} is missing verified_pass; "
            f"fail-closed -- configure the endpoint to return a verification verdict "
            f"or invoke Lane 2's batched_rollout_engine + sandbox instead"
        )

    return fn


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["screen", "headroom"], default="screen")
    ap.add_argument("--tasks", type=Path, default=None, help="JSONL with task_id rows (or plain txt, one per line)")
    ap.add_argument("--from-rollouts", type=Path, default=None, help="offline replay over rollout JSONL")
    ap.add_argument("--endpoint", type=str, default=None, help="live HTTP endpoint URL")
    ap.add_argument("--max-attempts", type=int, default=1200)
    ap.add_argument("--max-escalations", type=int, default=160)
    ap.add_argument("--target-low", type=float, default=0.20)
    ap.add_argument("--target-high", type=float, default=0.50)
    ap.add_argument("--headroom-k", type=int, default=8)
    ap.add_argument("--headroom-gate-ratio", type=float, default=2.0)
    ap.add_argument("--dry-run", action="store_true", help="plan only, zero rollout calls")
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    config = ScreenConfig(
        max_attempts=args.max_attempts,
        target_low=args.target_low,
        target_high=args.target_high,
        max_escalations=args.max_escalations,
    )

    if args.mode == "headroom":
        if not args.from_rollouts:
            ap.error("--mode headroom requires --from-rollouts")
        by_task = load_rollouts_by_task(args.from_rollouts)
        results = compute_headroom(
            by_task, k=args.headroom_k, gate_ratio=args.headroom_gate_ratio
        )
        gate = headroom_gateway_pass(results)
        n_pass = sum(1 for r in results if r.gate_pass)
        print(f"Headroom probe over {len(results)} tasks (k={args.headroom_k}):")
        for r in results:
            print(
                f"  {r.task_id}: n={r.n} c={r.c} pass@1={r.pass_at_1:.4f} "
                f"pass@{args.headroom_k}={r.pass_at_8:.4f} ratio={r.headroom_ratio:.2f} "
                f"gate={'PASS' if r.gate_pass else 'FAIL'}"
            )
        print(f"  tasks passing gate: {n_pass}/{len(results)}")
        print(f"  Stage-B spend gate: {'ALLOW' if gate else 'BLOCK'}")
        if args.json_out:
            args.json_out.write_text(
                json.dumps(
                    {
                        "mode": "headroom",
                        "k": args.headroom_k,
                        "gate_ratio": args.headroom_gate_ratio,
                        "gate_allow": gate,
                        "results": [
                            {
                                "task_id": r.task_id,
                                "n": r.n,
                                "c": r.c,
                                "pass_at_1": round(r.pass_at_1, 6),
                                "pass_at_k": round(r.pass_at_8, 6),
                                "headroom_ratio": round(r.headroom_ratio, 4),
                                "gate_pass": r.gate_pass,
                            }
                            for r in results
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return 0 if gate else 1

    # mode == "screen"
    if args.dry_run:
        n_tasks = 0
        if args.tasks:
            n_tasks = sum(1 for _ in args.tasks.open(encoding="utf-8"))
        elif args.from_rollouts:
            n_tasks = len(load_rollouts_by_task(args.from_rollouts))
        est_stage1 = n_tasks * config.stage1_g
        print(f"DRY-RUN: would screen {n_tasks} tasks")
        print(f"  Stage-1 attempts (G=2): {est_stage1}")
        print(f"  Max escalations: {config.max_escalations} x G=+{config.stage2_extra_g}")
        print(f"  Hard attempt cap: {config.max_attempts}")
        print(f"  Target band: [{config.target_low}, {config.target_high}]")
        return 0

    if args.from_rollouts:
        report = replay_screen_from_rollouts(args.from_rollouts, config)
    elif args.endpoint and args.tasks:
        # Live mode: the tasks file must carry the REAL task messages --
        # dummy "task_id=..." prompts are never sent to the model.
        task_messages: dict[str, list[dict[str, Any]]] = {}
        for line in args.tasks.open(encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line) if line.lstrip().startswith("{") else {"task_id": line.strip()}
            tid = row.get("task_id")
            msgs = row.get("messages")
            if not tid or not isinstance(msgs, list) or not msgs:
                ap.error(
                    f"--endpoint live mode requires --tasks JSONL rows with task_id and "
                    f"non-empty messages (got task_id={tid!r}); the model must see the "
                    f"actual task, or use --from-rollouts / Lane 2's engine"
                )
            task_messages[str(tid)] = msgs
        fn = make_http_rollout_fn(args.endpoint, task_messages=task_messages)
        report = run_adaptive_screen(sorted(task_messages), fn, config)
    elif args.tasks:
        ap.error("live screen without --endpoint would call no model; use --from-rollouts or --dry-run")
        return 2
    else:
        ap.error("provide --tasks, --from-rollouts, or --dry-run")
        return 2

    d = report.to_dict()
    print(
        f"Screen complete: {d['n_tasks']} tasks, {d['total_attempts']} attempts, "
        f"kept={d['n_kept']} easy={d['n_dropped_easy']} hard={d['n_dropped_hard']} capped={d['n_capped']}"
    )
    print(f"  kept pass rate: {d['kept_pass_rate']:.4f} (target [{config.target_low}, {config.target_high}])")
    if args.json_out:
        args.json_out.write_text(json.dumps(d, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
