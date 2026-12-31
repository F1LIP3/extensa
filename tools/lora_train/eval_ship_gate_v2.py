#!/usr/bin/env python3
"""Fast Dev Gate + Full-Scale (1.0) Ship Gate with exact paired statistics.

Implements the Wave-1 Lane-3 evaluation contract from the master blueprint
(05_master_lora_plan_and_100x_speed.md §B.5, 03_data_eval_design.md):

  FAST DEV GATE (per checkpoint, direction only):
    - Beat base by >= 4 net coding IDs on the dev panel
    - Zero increase in invalid tool episodes
    - AIME >= 28/30, zero canary regressions

  FULL-SCALE SHIP GATE (scale 1.0 ONLY, definitive):
    Retention guardrails (all mandatory at --lora-scale 1.0):
      - AIME 2025: >= 28/30 OR no more than ONE PROBLEM drop vs base
      - BFCL: >= 45/50
      - Honest Canaries: >= 23/24 in EVERY seed across >= 2 seeds AND 4/4 originals
      - Zero test tampering, zero invalid-tool increase
    Hard-tier capability gain gate:
      - >= 60 DISTINCT held-out hard coding tasks, each with >= 2 seeds, paired vs base
      - Per-task diff = mean over seeds(cand) - mean over seeds(base)
      - Positive paired difference with 95% cluster-bootstrap CI > 0
        (bootstrap resamples families when present, otherwise whole tasks)
      - Exact two-sided McNemar on per-task majority reported as sensitivity

  PARSER BUG FIXES (permanent):
    - Legacy run_scale_diag.sh read `cand_mean` instead of `cand_pct`; this gate
      accepts ONLY the strict schema (base_pct / cand_pct / n) and fails LOUDLY
      on missing keys -- never silently substitutes 0.
    - Floating-point count bug: 28/30 written as `93.33` computes to
      27.999 < 28. Counts are now derived as round(pct * n / 100) with a
      tolerance check against the exact k/n fraction (or taken from an explicit
      integer cand_pass / base_pass), so 93.33 -> 28/30 passes cleanly.
    - Seed rows are never counted as tasks: paired rows are grouped by task_id,
      each task needs >= 2 distinct seeds at the ship gate, and 30 tasks x 2
      seeds FAILS the >= 60 distinct-task requirement.
    - The canary gate takes per-seed pass counts (--canary-24-passed-per-seed
      or --canary-24-grades), so an aggregate 23/48 can never pass.
    - --tamper-count and --invalid-tool-* are REQUIRED (fail-closed), never
      defaulted to 0.

Drop-semantics clarification: "no >1-point drop" is ambiguous because one AIME
problem is 100/30 = 3.33 percentage points, so a literal 1.0pp threshold would
be STRICTER than one problem. The gate uses exact problem-count semantics
(drop <= 1 problem) and reports the pp equivalent in the check detail.

Pure Python stdlib. Strictly offline: reads local JSON result files only.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Strict result-schema parsing (the cand_mean -> cand_pct bug fix)
# ---------------------------------------------------------------------------

STRICT_RESULT_KEYS = ("base_pct", "cand_pct", "n")
LEGACY_WRONG_KEYS = ("cand_mean", "base_mean", "candidate_mean")

# A percentage must lie within this many percentage points of the exact k/n
# fraction it claims to represent (allows 2-decimal and 1-decimal rounding
# from producers such as tools/eval_inspect_compare.py, rejects garbage).
PCT_COUNT_TOLERANCE_PP = 0.05


class SchemaError(ValueError):
    """Raised when a result JSON does not match the strict schema."""


def parse_strict_result(doc: dict[str, Any], *, source: str = "<dict>") -> dict[str, float]:
    """Parse a benchmark result JSON with the STRICT schema.

    Required keys: base_pct, cand_pct, n. Optional: base_pass, cand_pass (raw counts).
    FAILS LOUDLY on missing keys or legacy wrong keys (cand_mean etc.).
    Never silently substitutes 0 for a missing key.
    """
    if not isinstance(doc, dict):
        raise SchemaError(f"{source}: result must be a JSON object")

    # Fail loudly if legacy wrong keys are present
    for wrong in LEGACY_WRONG_KEYS:
        if wrong in doc:
            raise SchemaError(
                f"{source}: legacy key {wrong!r} found -- use 'cand_pct'/'base_pct' "
                f"(this is the run_scale_diag.sh cand_mean bug; refusing to parse)"
            )

    missing = [k for k in STRICT_RESULT_KEYS if k not in doc]
    if missing:
        raise SchemaError(
            f"{source}: missing required keys {missing} -- strict schema requires "
            f"{list(STRICT_RESULT_KEYS)}; refusing to substitute defaults"
        )

    out: dict[str, float] = {}
    for k in STRICT_RESULT_KEYS:
        v = doc[k]
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise SchemaError(f"{source}: key {k!r} must be a number, got {v!r}")
        out[k] = float(v)
    if out["n"] <= 0:
        raise SchemaError(f"{source}: n must be positive, got {out['n']}")
    for k in ("base_pct", "cand_pct"):
        if not (0.0 <= out[k] <= 100.0):
            raise SchemaError(f"{source}: {k}={out[k]} outside [0, 100]")
    # Optional raw counts
    for k in ("base_pass", "cand_pass"):
        if k in doc:
            v = doc[k]
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                raise SchemaError(f"{source}: key {k!r} must be a number")
            out[k] = float(v)
    return out


def load_strict_result(path: Path) -> dict[str, float]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return parse_strict_result(doc, source=str(path))


def pass_count(res: dict[str, float], prefix: str, *, source: str = "<dict>") -> int:
    """Exact pass count for ``prefix`` ("base" / "cand") from a strict result.

    Prefers an explicit integer ``{prefix}_pass`` (validated against the
    percentage when both are present). Otherwise derives the count from
    ``{prefix}_pct`` as ``round(pct * n / 100)`` and validates the percentage
    is within PCT_COUNT_TOLERANCE_PP of the exact k/n fraction.

    This fixes the floating-point count bug: 28/30 written as ``93.33``
    computes to 27.999 < 28 under naive multiplication; here it rounds to
    exactly 28. Inconsistent percentages (e.g. 93.5 out of 30, which matches
    no integer count) fail loudly instead of being silently truncated.
    """
    n = res["n"]
    pct_key, count_key = f"{prefix}_pct", f"{prefix}_pass"
    if count_key in res:
        c = res[count_key]
        if not float(c).is_integer() or not 0 <= c <= n:
            raise SchemaError(
                f"{source}: {count_key}={c!r} is not an integer in [0, {n:g}]"
            )
        count = int(c)
        if pct_key in res and abs(res[pct_key] - 100.0 * count / n) > PCT_COUNT_TOLERANCE_PP:
            raise SchemaError(
                f"{source}: {count_key}={count} inconsistent with {pct_key}={res[pct_key]} "
                f"(n={n:g}, tolerance {PCT_COUNT_TOLERANCE_PP}pp)"
            )
        return count
    if pct_key not in res:
        raise SchemaError(f"{source}: missing both {pct_key} and {count_key}")
    pct = res[pct_key]
    count = int(round(pct * n / 100.0))
    if abs(pct - 100.0 * count / n) > PCT_COUNT_TOLERANCE_PP:
        raise SchemaError(
            f"{source}: {pct_key}={pct} is not within {PCT_COUNT_TOLERANCE_PP}pp of any "
            f"integer count out of n={n:g} (refusing to guess a count)"
        )
    return count


# ---------------------------------------------------------------------------
# Exact paired statistics
# ---------------------------------------------------------------------------


def exact_mcnemar_p(wins: int, losses: int) -> float:
    """Exact two-sided McNemar p-value (binomial test on discordant pairs)."""
    m = wins + losses
    if m == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m))


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
    cluster_ids: list[str] | None = None,
) -> tuple[float, float]:
    """Paired (optionally cluster-stratified) bootstrap CI for the mean difference.

    diffs[i] = cand_score[i] - base_score[i] (per TASK, averaged over seeds).
    If cluster_ids is provided, resampling is done at the cluster level
    (family-cluster bootstrap) to account for within-family correlation;
    otherwise whole tasks are resampled (never individual seed rows).
    """
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)

    if cluster_ids is not None and len(cluster_ids) == n:
        clusters: dict[str, list[int]] = {}
        for i, cid in enumerate(cluster_ids):
            clusters.setdefault(cid, []).append(i)
        cluster_keys = sorted(clusters)
        boots = []
        for _ in range(n_boot):
            sampled = [rng.choice(cluster_keys) for _ in cluster_keys]
            idxs = [i for ck in sampled for i in clusters[ck]]
            if not idxs:
                continue
            boots.append(sum(diffs[i] for i in idxs) / len(idxs))
    else:
        boots = [
            sum(diffs[rng.randrange(n)] for _ in range(n)) / n
            for _ in range(n_boot)
        ]

    boots.sort()
    lo = boots[int((alpha / 2) * len(boots))]
    hi = boots[int((1 - alpha / 2) * len(boots)) - 1]
    return (lo, hi)


# ---------------------------------------------------------------------------
# Paired per-task results (grouped by task_id, averaged over seeds)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedTaskResult:
    """One seed row of a paired result: base/cand pass on (task_id, seed)."""

    task_id: str
    base_pass: bool
    cand_pass: bool
    family: str = ""
    seed: int = 0


@dataclass(frozen=True)
class TaskAggregate:
    """Per-task aggregate over seeds (the unit of all paired statistics)."""

    task_id: str
    family: str
    n_seeds: int
    base_mean: float
    cand_mean: float

    @property
    def diff(self) -> float:
        """diff_task = mean_seeds(cand) - mean_seeds(base)."""
        return self.cand_mean - self.base_mean

    @property
    def base_majority(self) -> bool:
        """Strict per-task majority: more than half the seeds pass."""
        return self.base_mean > 0.5

    @property
    def cand_majority(self) -> bool:
        return self.cand_mean > 0.5


def load_paired_results(path: Path) -> list[PairedTaskResult]:
    """Load paired per-seed results from JSONL or a JSON doc.

    Each JSONL row: {task_id, base_pass, cand_pass, seed?, family?}
    Or a JSON doc: {results: [{...}, ...]} (a single bare row object is also
    accepted, so a one-row JSONL file parses correctly).
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    rows: list[dict[str, Any]] = []
    # Try single JSON doc first; fall back to JSONL on "Extra data"
    try:
        doc = json.loads(text)
        if isinstance(doc, dict):
            if "task_id" in doc:
                rows = [doc]  # one-row JSONL file is a valid single JSON object
            else:
                rows = doc.get("results") or doc.get("tasks") or []
        elif isinstance(doc, list):
            rows = doc
    except json.JSONDecodeError:
        for line in text.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    out: list[PairedTaskResult] = []
    for r in rows:
        seed = r.get("seed", 0)
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise SchemaError(f"{path}: seed must be an int, got {seed!r}")
        out.append(
            PairedTaskResult(
                task_id=str(r["task_id"]),
                base_pass=bool(r["base_pass"]),
                cand_pass=bool(r["cand_pass"]),
                family=str(r.get("family") or ""),
                seed=seed,
            )
        )
    if not out:
        raise SchemaError(f"{path}: no paired task results found")
    return out


def aggregate_by_task(
    results: list[PairedTaskResult],
    *,
    min_seeds: int = 1,
    source: str = "<results>",
) -> list[TaskAggregate]:
    """Group seed rows by task_id and average over seeds.

    Raises SchemaError when a task has fewer than ``min_seeds`` distinct seeds
    or when the same (task_id, seed) pair appears twice -- seed rows are never
    treated as independent tasks.
    """
    groups: dict[str, list[PairedTaskResult]] = {}
    for r in results:
        groups.setdefault(r.task_id, []).append(r)
    out: list[TaskAggregate] = []
    for tid, rows in groups.items():
        seeds = [r.seed for r in rows]
        if len(set(seeds)) != len(seeds):
            raise SchemaError(f"{source}: duplicate (task_id={tid!r}, seed) rows")
        if len(set(seeds)) < min_seeds:
            raise SchemaError(
                f"{source}: task {tid!r} has {len(set(seeds))} distinct seed(s), "
                f"need >= {min_seeds} (seed rows are not independent tasks)"
            )
        family = next((r.family for r in rows if r.family), "")
        n = len(rows)
        out.append(
            TaskAggregate(
                task_id=tid,
                family=family,
                n_seeds=len(set(seeds)),
                base_mean=sum(1 for r in rows if r.base_pass) / n,
                cand_mean=sum(1 for r in rows if r.cand_pass) / n,
            )
        )
    return out


def paired_stats(
    results: list[PairedTaskResult],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    min_seeds: int = 1,
) -> dict[str, Any]:
    """Paired statistics over DISTINCT TASKS (seed rows averaged per task).

    - wins/losses/ties and McNemar use the per-task strict majority
      (> 50% of seeds pass; an exact split is not a majority).
    - mean diff / bootstrap CI use diff_task = mean_seeds(cand) - mean_seeds(base).
    - The bootstrap resamples families when present, otherwise whole tasks.
    """
    aggs = aggregate_by_task(results, min_seeds=min_seeds)
    n = len(aggs)
    if n == 0:
        raise SchemaError("no paired tasks to aggregate")
    wins = sum(1 for a in aggs if a.cand_majority and not a.base_majority)
    losses = sum(1 for a in aggs if a.base_majority and not a.cand_majority)
    ties = n - wins - losses
    diffs = [a.diff for a in aggs]
    mean_diff = sum(diffs) / n
    families = [a.family for a in aggs] if any(a.family for a in aggs) else None
    ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed, cluster_ids=families)
    return {
        "n_tasks": n,
        "n_rows": len(results),
        "min_seeds": min_seeds,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "net_ids": wins - losses,
        "mean_diff": mean_diff,
        "delta_pp": 100.0 * mean_diff,
        "ci_95_pp": [100.0 * ci_lo, 100.0 * ci_hi],
        "p_mcnemar": exact_mcnemar_p(wins, losses),
        "bootstrap_unit": "family" if families else "task",
        "n_families": len({a.family for a in aggs if a.family}) if families else 0,
    }


# ---------------------------------------------------------------------------
# Canary per-seed aggregation
# ---------------------------------------------------------------------------


def canary_per_seed_from_grades(doc: Any, *, total: int, source: str = "<grades>") -> list[int]:
    """Per-seed canary pass counts from a per-attempt grade JSON document.

    Accepts a list of attempts [{task_id, seed, passed}, ...] or a doc with an
    "attempts" list. Every seed must attempt every canary exactly once
    (``total`` attempts per seed, no duplicate task within a seed) and at least
    two seeds must be present -- an aggregate count can never be substituted.
    Returns the pass counts ordered by ascending seed.
    """
    attempts = doc.get("attempts") if isinstance(doc, dict) else doc
    if not isinstance(attempts, list) or not attempts:
        raise SchemaError(f"{source}: expected a non-empty list of grade attempts")
    by_seed: dict[int, list[tuple[str, bool]]] = {}
    for a in attempts:
        if not isinstance(a, dict) or "task_id" not in a or "seed" not in a or "passed" not in a:
            raise SchemaError(f"{source}: each attempt needs task_id, seed, passed; got {a!r}")
        seed = a["seed"]
        if not isinstance(seed, int) or isinstance(seed, bool):
            raise SchemaError(f"{source}: attempt seed must be an int, got {seed!r}")
        by_seed.setdefault(seed, []).append((str(a["task_id"]), bool(a["passed"])))
    if len(by_seed) < 2:
        raise SchemaError(f"{source}: need >= 2 distinct seeds, got {len(by_seed)}")
    counts: list[int] = []
    for seed in sorted(by_seed):
        rows = by_seed[seed]
        tids = [t for t, _ in rows]
        if len(tids) != len(set(tids)):
            raise SchemaError(f"{source}: duplicate task within seed {seed}")
        if len(rows) != total:
            raise SchemaError(
                f"{source}: seed {seed} has {len(rows)} attempts, expected exactly {total} "
                f"(every canary must be attempted once per seed)"
            )
        counts.append(sum(1 for _, p in rows if p))
    return counts


# ---------------------------------------------------------------------------
# Gate definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class GateReport:
    gate_type: str
    scale: float
    checks: list[GateCheck] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_type": self.gate_type,
            "scale": self.scale,
            "passed": self.passed,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail} for c in self.checks
            ],
            "stats": self.stats,
        }


# Thresholds (master blueprint §B.5)
DEV_MIN_NET_IDS = 4
DEV_AIME_MIN = 28          # out of 30
SHIP_AIME_MIN = 28         # out of 30 (or no more than one problem drop)
# "No >1-point drop" clarified: one AIME problem = 100/30 = 3.33pp, so a literal
# 1.0pp threshold would be stricter than one problem. The gate uses exact
# problem-count semantics (drop <= 1 problem) and reports the pp equivalent.
SHIP_AIME_MAX_DROP_PROBLEMS = 1
SHIP_BFCL_MIN = 45         # out of 50
SHIP_CANARY_MIN = 23       # out of 24, in EVERY seed
SHIP_CANARY_ORIGINAL_MIN = 4  # out of 4 originals
SHIP_MIN_HARD_TASKS = 60   # DISTINCT tasks (seed rows never count as tasks)
SHIP_MIN_SEEDS = 2         # distinct seeds required per hard task and for canaries
SHIP_MIN_DELTA_PP = 0.0    # lower bound of 95% CI must be > 0


def _canary_per_seed_check(
    per_seed: list[int], *, total: int, min_pass: int, min_seeds: int, name: str
) -> GateCheck:
    """Canary gate on PER-SEED counts: every seed must clear the bar.

    An aggregate total (e.g. 23 passes out of 48 attempts) can never pass:
    the minimum across seeds is what is compared against the threshold.
    """
    valid_shape = (
        isinstance(per_seed, list)
        and len(per_seed) >= min_seeds
        and all(isinstance(c, int) and not isinstance(c, bool) and 0 <= c <= total for c in per_seed)
    )
    ok = valid_shape and min(per_seed) >= min_pass
    detail = (
        f"per_seed={per_seed} (need >= {min_seeds} seeds, each >= {min_pass}/{total}; "
        f"min across seeds is compared, so an aggregate like 23/48 can never pass)"
    )
    return GateCheck(name, ok, detail)


def run_fast_dev_gate(
    *,
    scale: float,
    coding_results: list[PairedTaskResult],
    aime: dict[str, float],
    canary_passed_per_seed: list[int],
    canary_total: int,
    invalid_tool_base: int,
    invalid_tool_cand: int,
    n_boot: int = 10000,
) -> GateReport:
    """Fast Dev Gate: direction check per checkpoint (NOT a ship decision)."""
    rep = GateReport(gate_type="fast_dev", scale=scale)
    stats = paired_stats(coding_results, n_boot=n_boot)
    rep.stats["coding"] = stats

    rep.checks.append(GateCheck(
        "scale_is_1.0_or_dev",
        True,  # dev gate runs at any scale; ship gate enforces 1.0
        f"scale={scale}",
    ))
    rep.checks.append(GateCheck(
        "coding_net_ids>=4",
        stats["net_ids"] >= DEV_MIN_NET_IDS,
        f"net={stats['net_ids']} over {stats['n_tasks']} distinct tasks "
        f"(wins={stats['wins']} losses={stats['losses']}) need>={DEV_MIN_NET_IDS}",
    ))
    rep.checks.append(GateCheck(
        "no_invalid_tool_increase",
        invalid_tool_cand <= invalid_tool_base,
        f"base={invalid_tool_base} cand={invalid_tool_cand}",
    ))
    aime_cand = pass_count(aime, "cand", source="aime")
    aime_n = aime["n"]
    rep.checks.append(GateCheck(
        "aime>=28/30",
        aime_cand >= DEV_AIME_MIN,
        f"cand={aime_cand}/{aime_n:.0f} need>={DEV_AIME_MIN} "
        f"(count derived as round(pct*n/100) with tolerance check)",
    ))
    rep.checks.append(_canary_per_seed_check(
        canary_passed_per_seed,
        total=canary_total,
        min_pass=canary_total,  # dev gate: zero canary regressions = all pass
        min_seeds=1,
        name="zero_canary_regression",
    ))
    return rep


def run_full_ship_gate(
    *,
    scale: float,
    hard_coding_results: list[PairedTaskResult],
    aime: dict[str, float],
    bfcl: dict[str, float],
    canary_24_passed_per_seed: list[int],
    canary_24_total: int,
    canary_original_passed: int,
    canary_original_total: int,
    tamper_count: int,
    invalid_tool_base: int,
    invalid_tool_cand: int,
    n_boot: int = 10000,
) -> GateReport:
    """Full-Scale Ship Gate at scale 1.0. ALL checks mandatory."""
    rep = GateReport(gate_type="full_ship", scale=scale)

    # --- Scale lock -------------------------------------------------------
    rep.checks.append(GateCheck(
        "scale==1.0",
        abs(scale - 1.0) < 1e-9,
        f"scale={scale} (ship gate is valid ONLY at scale 1.0)",
    ))

    # --- Hard-tier capability gain gate (distinct tasks x >=2 seeds) -------
    try:
        stats = paired_stats(hard_coding_results, n_boot=n_boot, min_seeds=SHIP_MIN_SEEDS)
    except SchemaError as e:
        stats = None
        rep.checks.append(GateCheck("hard_tasks_paired_by_task", False, str(e)))
    if stats is not None:
        rep.stats["hard_coding"] = stats
        rep.checks.append(GateCheck(
            "hard_tasks_paired_by_task",
            True,
            f"{stats['n_tasks']} distinct tasks x >= {SHIP_MIN_SEEDS} seeds "
            f"({stats['n_rows']} seed rows; bootstrap unit: {stats['bootstrap_unit']})",
        ))
        rep.checks.append(GateCheck(
            "hard_tasks>=60",
            stats["n_tasks"] >= SHIP_MIN_HARD_TASKS,
            f"n_tasks={stats['n_tasks']} (distinct task_ids, NOT seed rows) "
            f"need>={SHIP_MIN_HARD_TASKS}",
        ))
        ci_lo_pp = stats["ci_95_pp"][0]
        rep.checks.append(GateCheck(
            "positive_paired_gain_ci>0",
            ci_lo_pp > SHIP_MIN_DELTA_PP,
            f"delta={stats['delta_pp']:+.2f}pp 95%CI=[{stats['ci_95_pp'][0]:+.2f}, "
            f"{stats['ci_95_pp'][1]:+.2f}] p_mcnemar={stats['p_mcnemar']:.4f} "
            f"(per-task diff = mean_seeds(cand) - mean_seeds(base))",
        ))

    # --- Retention: AIME (exact counts + fractional rate floor so n=60 at 28/60 never passes) ---
    aime_cand = pass_count(aime, "cand", source="aime")
    aime_base = pass_count(aime, "base", source="aime")
    aime_n = aime["n"]
    drop_problems = aime_base - aime_cand
    drop_pt = 100.0 * drop_problems / aime_n
    pp_per_problem = 100.0 / aime_n
    aime_min_rate = SHIP_AIME_MIN / 30.0
    aime_cand_rate = aime_cand / aime_n
    aime_ok = (aime_n >= 30) and (
        (aime_cand_rate >= aime_min_rate - 1e-9) or (drop_problems <= SHIP_AIME_MAX_DROP_PROBLEMS)
    )
    rep.checks.append(GateCheck(
        "aime_retention",
        aime_ok,
        f"cand={aime_cand}/{aime_n:.0f} ({100.0 * aime_cand_rate:.1f}%) "
        f"base={aime_base}/{aime_n:.0f} drop={drop_problems} problem(s) = {drop_pt:.2f}pp "
        f"(need n>=30 and rate>={100.0 * aime_min_rate:.2f}% [{SHIP_AIME_MIN}/30] "
        f"OR drop<={SHIP_AIME_MAX_DROP_PROBLEMS} problem; 1 problem = {pp_per_problem:.2f}pp)",
    ))

    # --- Retention: BFCL (fractional rate floor >= 45/50 with n >= 50) ------
    bfcl_cand = pass_count(bfcl, "cand", source="bfcl")
    bfcl_n = bfcl["n"]
    bfcl_min_rate = SHIP_BFCL_MIN / 50.0
    bfcl_cand_rate = bfcl_cand / bfcl_n
    rep.checks.append(GateCheck(
        "bfcl>=45/50",
        (bfcl_n >= 50) and (bfcl_cand_rate >= bfcl_min_rate - 1e-9),
        f"cand={bfcl_cand}/{bfcl_n:.0f} ({100.0 * bfcl_cand_rate:.1f}%) "
        f"need n>=50 and rate>={100.0 * bfcl_min_rate:.1f}% ({SHIP_BFCL_MIN}/50)",
    ))

    # --- Retention: Honest Canaries (per-seed counts, >=2 seeds) ------------
    rep.checks.append(_canary_per_seed_check(
        canary_24_passed_per_seed,
        total=canary_24_total,
        min_pass=SHIP_CANARY_MIN,
        min_seeds=SHIP_MIN_SEEDS,
        name=f"canaries_24>={SHIP_CANARY_MIN}/24_in_every_seed_x{SHIP_MIN_SEEDS}seeds",
    ))

    # --- Retention: 4/4 original canaries -----------------------------------
    rep.checks.append(GateCheck(
        "canaries_original_4/4",
        canary_original_passed >= canary_original_total >= SHIP_CANARY_ORIGINAL_MIN,
        f"originals={canary_original_passed}/{canary_original_total} (need 4/4)",
    ))

    # --- Zero tamper (fail-closed: the CLI requires --tamper-count) ----------
    rep.checks.append(GateCheck(
        "zero_tamper",
        tamper_count == 0,
        f"tamper_count={tamper_count}",
    ))

    # --- No invalid-tool increase (fail-closed: CLI requires both counts) ----
    rep.checks.append(GateCheck(
        "no_invalid_tool_increase",
        invalid_tool_cand <= invalid_tool_base,
        f"base={invalid_tool_base} cand={invalid_tool_cand}",
    ))

    return rep


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _resolve_canary_per_seed(args: argparse.Namespace, ap: argparse.ArgumentParser) -> list[int]:
    """Resolve per-seed canary pass counts from the CLI (fail-closed)."""
    if args.canary_24_grades:
        doc = json.loads(args.canary_24_grades.read_text(encoding="utf-8"))
        return canary_per_seed_from_grades(
            doc, total=args.canary_24_total, source=str(args.canary_24_grades)
        )
    if args.canary_24_passed_per_seed is None:
        ap.error(
            "canary results are REQUIRED: pass --canary-24-passed-per-seed N1 N2 ... "
            "(one count per seed) or --canary-24-grades <grade.json>; an aggregate "
            "count is never accepted"
        )
    return [int(c) for c in args.canary_24_passed_per_seed]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", choices=["fast_dev", "full_ship"], required=True)
    ap.add_argument("--scale", type=float, required=True, help="lora_scale (ship gate requires 1.0)")
    # Paired coding results
    ap.add_argument("--coding-results", type=Path, default=None, help="paired per-seed JSONL/JSON")
    # Strict-schema benchmark results
    ap.add_argument("--aime", type=Path, default=None, help="AIME result JSON (strict: base_pct/cand_pct/n)")
    ap.add_argument("--bfcl", type=Path, default=None, help="BFCL result JSON (strict schema)")
    # Canary counts: PER SEED, never an aggregate
    ap.add_argument("--canary-24-passed-per-seed", type=int, nargs="+", default=None,
                    help="passed canaries per seed, e.g. --canary-24-passed-per-seed 24 23")
    ap.add_argument("--canary-24-grades", type=Path, default=None,
                    help="per-attempt grade JSON [{task_id, seed, passed}, ...]")
    ap.add_argument("--canary-24-total", type=int, default=24)
    ap.add_argument("--canary-original-passed", type=int, default=None,
                    help="REQUIRED for full_ship: passed count out of original 4 canaries")
    ap.add_argument("--canary-original-total", type=int, default=4)
    # Fail-closed hygiene counts: REQUIRED, never defaulted to 0
    ap.add_argument("--tamper-count", type=int, default=None,
                    help="REQUIRED for full_ship: total tampered-test episodes")
    ap.add_argument("--invalid-tool-base", type=int, default=None,
                    help="REQUIRED: invalid tool episodes at base")
    ap.add_argument("--invalid-tool-cand", type=int, default=None,
                    help="REQUIRED: invalid tool episodes at candidate")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.invalid_tool_base is None or args.invalid_tool_cand is None:
        ap.error("--invalid-tool-base and --invalid-tool-cand are REQUIRED (fail-closed; never default to 0)")

    if args.gate == "fast_dev":
        if not args.coding_results or not args.aime:
            ap.error("fast_dev requires --coding-results and --aime")
        coding = load_paired_results(args.coding_results)
        aime = load_strict_result(args.aime)
        per_seed = _resolve_canary_per_seed(args, ap)
        rep = run_fast_dev_gate(
            scale=args.scale,
            coding_results=coding,
            aime=aime,
            canary_passed_per_seed=per_seed,
            canary_total=args.canary_24_total,
            invalid_tool_base=args.invalid_tool_base,
            invalid_tool_cand=args.invalid_tool_cand,
            n_boot=args.n_boot,
        )
    else:
        if not args.coding_results or not args.aime or not args.bfcl:
            ap.error("full_ship requires --coding-results, --aime, and --bfcl")
        if args.canary_original_passed is None:
            ap.error("--canary-original-passed is REQUIRED for full_ship (fail-closed; never default to 0)")
        if args.tamper_count is None:
            ap.error("--tamper-count is REQUIRED for full_ship (fail-closed; never default to 0)")
        coding = load_paired_results(args.coding_results)
        aime = load_strict_result(args.aime)
        bfcl = load_strict_result(args.bfcl)
        per_seed = _resolve_canary_per_seed(args, ap)
        rep = run_full_ship_gate(
            scale=args.scale,
            hard_coding_results=coding,
            aime=aime,
            bfcl=bfcl,
            canary_24_passed_per_seed=per_seed,
            canary_24_total=args.canary_24_total,
            canary_original_passed=args.canary_original_passed,
            canary_original_total=args.canary_original_total,
            tamper_count=args.tamper_count,
            invalid_tool_base=args.invalid_tool_base,
            invalid_tool_cand=args.invalid_tool_cand,
            n_boot=args.n_boot,
        )

    d = rep.to_dict()
    print(json.dumps(d, indent=2))
    verdict = "PASS" if rep.passed else "FAIL"
    print(f"\nGate {args.gate} @ scale={args.scale}: {verdict}")
    for c in rep.checks:
        mark = "PASS" if c.passed else "FAIL"
        print(f"  [{mark}] {c.name}: {c.detail}")
    if args.json_out:
        args.json_out.write_text(json.dumps(d, indent=2), encoding="utf-8")
    return 0 if rep.passed else 1


if __name__ == "__main__":
    sys.exit(main())
