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
      - AIME 2025: >= 28/30 OR no >1-point drop vs base
      - BFCL: >= 45/50
      - Honest Canaries: >= 23/24 across >=2 seeds AND 4/4 original canaries
      - Zero test tampering
    Hard-tier capability gain gate:
      - >= 60 held-out hard coding tasks x 2 seeds, paired vs base
      - Positive paired pass@1 difference with 95% cluster-bootstrap CI > 0
      - Exact two-sided McNemar sensitivity reported

  PARSER BUG FIX (permanent): the legacy run_scale_diag.sh read `cand_mean`
  instead of `cand_pct`, falsely reporting aime=0/30 FAIL for a passing run.
  This gate accepts ONLY the strict schema (base_pct / cand_pct / n) and fails
  LOUDLY on missing keys -- never silently substitutes 0.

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

    diffs[i] = cand_score[i] - base_score[i] (per task, averaged over seeds).
    If cluster_ids is provided, resampling is done at the cluster level
    (family-cluster bootstrap) to account for within-family correlation.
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
# Paired per-task results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedTaskResult:
    task_id: str
    base_pass: bool
    cand_pass: bool
    family: str = ""

    @property
    def diff(self) -> float:
        return (1.0 if self.cand_pass else 0.0) - (1.0 if self.base_pass else 0.0)


def load_paired_results(path: Path) -> list[PairedTaskResult]:
    """Load paired per-task results from JSONL or a JSON doc.

    Each JSONL row: {task_id, base_pass, cand_pass, family?}
    Or a JSON doc: {results: [{task_id, base_pass, cand_pass, family?}, ...]}
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    rows: list[dict[str, Any]] = []
    # Try single JSON doc first; fall back to JSONL on "Extra data"
    try:
        doc = json.loads(text)
        if isinstance(doc, dict):
            rows = doc.get("results") or doc.get("tasks") or []
        elif isinstance(doc, list):
            rows = doc
    except json.JSONDecodeError:
        for line in text.splitlines():
            if line.strip():
                rows.append(json.loads(line))
    out: list[PairedTaskResult] = []
    for r in rows:
        out.append(
            PairedTaskResult(
                task_id=str(r["task_id"]),
                base_pass=bool(r["base_pass"]),
                cand_pass=bool(r["cand_pass"]),
                family=str(r.get("family") or ""),
            )
        )
    if not out:
        raise SchemaError(f"{path}: no paired task results found")
    return out


def paired_stats(results: list[PairedTaskResult], *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Compute paired win/tie/loss, mean diff, McNemar p, and cluster-bootstrap CI."""
    n = len(results)
    wins = sum(1 for r in results if r.diff > 0)
    losses = sum(1 for r in results if r.diff < 0)
    ties = n - wins - losses
    diffs = [r.diff for r in results]
    mean_diff = sum(diffs) / n
    families = [r.family for r in results] if any(r.family for r in results) else None
    ci_lo, ci_hi = paired_bootstrap_ci(diffs, n_boot=n_boot, seed=seed, cluster_ids=families)
    return {
        "n": n,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "net_ids": wins - losses,
        "mean_diff": mean_diff,
        "delta_pp": 100.0 * mean_diff,
        "ci_95_pp": [100.0 * ci_lo, 100.0 * ci_hi],
        "p_mcnemar": exact_mcnemar_p(wins, losses),
    }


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
SHIP_AIME_MIN = 28         # out of 30 (or no >1pt drop)
SHIP_AIME_MAX_DROP_PT = 1.0
SHIP_BFCL_MIN = 45         # out of 50
SHIP_CANARY_MIN = 23       # out of 24, across >=2 seeds
SHIP_CANARY_ORIGINAL_MIN = 4  # out of 4 originals
SHIP_MIN_HARD_TASKS = 60
SHIP_MIN_SEEDS = 2
SHIP_MIN_DELTA_PP = 0.0    # lower bound of 95% CI must be > 0


def run_fast_dev_gate(
    *,
    scale: float,
    coding_results: list[PairedTaskResult],
    aime: dict[str, float],
    canary_passed: int,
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
        f"net={stats['net_ids']} (wins={stats['wins']} losses={stats['losses']}) need>={DEV_MIN_NET_IDS}",
    ))
    rep.checks.append(GateCheck(
        "no_invalid_tool_increase",
        invalid_tool_cand <= invalid_tool_base,
        f"base={invalid_tool_base} cand={invalid_tool_cand}",
    ))
    aime_cand = aime["cand_pct"]
    aime_n = aime["n"]
    aime_pass = aime.get("cand_pass", aime_cand / 100.0 * aime_n)
    rep.checks.append(GateCheck(
        "aime>=28/30",
        aime_pass >= DEV_AIME_MIN,
        f"cand={aime_pass:.0f}/{aime_n:.0f} need>={DEV_AIME_MIN}",
    ))
    rep.checks.append(GateCheck(
        "zero_canary_regression",
        canary_passed >= canary_total,
        f"canaries={canary_passed}/{canary_total}",
    ))
    return rep


def run_full_ship_gate(
    *,
    scale: float,
    hard_coding_results: list[PairedTaskResult],
    aime: dict[str, float],
    bfcl: dict[str, float],
    canary_24_passed: int,
    canary_24_total: int,
    canary_24_seeds: int,
    canary_original_passed: int,
    canary_original_total: int,
    tamper_count: int,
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

    # --- Hard-tier capability gain gate -----------------------------------
    stats = paired_stats(hard_coding_results, n_boot=n_boot)
    rep.stats["hard_coding"] = stats
    n_tasks = stats["n"]
    rep.checks.append(GateCheck(
        "hard_tasks>=60",
        n_tasks >= SHIP_MIN_HARD_TASKS,
        f"n={n_tasks} need>={SHIP_MIN_HARD_TASKS}",
    ))
    ci_lo_pp = stats["ci_95_pp"][0]
    rep.checks.append(GateCheck(
        "positive_paired_gain_ci>0",
        ci_lo_pp > SHIP_MIN_DELTA_PP,
        f"delta={stats['delta_pp']:+.2f}pp 95%CI=[{stats['ci_95_pp'][0]:+.2f}, "
        f"{stats['ci_95_pp'][1]:+.2f}] p_mcnemar={stats['p_mcnemar']:.4f}",
    ))

    # --- Retention: AIME ----------------------------------------------------
    aime_cand_pass = aime.get("cand_pass", aime["cand_pct"] / 100.0 * aime["n"])
    aime_base_pass = aime.get("base_pass", aime["base_pct"] / 100.0 * aime["n"])
    aime_n = aime["n"]
    drop_pt = 100.0 * (aime_base_pass - aime_cand_pass) / aime_n
    aime_ok = (aime_cand_pass >= SHIP_AIME_MIN) or (drop_pt <= SHIP_AIME_MAX_DROP_PT)
    rep.checks.append(GateCheck(
        "aime_retention",
        aime_ok,
        f"cand={aime_cand_pass:.0f}/{aime_n:.0f} base={aime_base_pass:.0f}/{aime_n:.0f} "
        f"drop={drop_pt:.2f}pt (need >= {SHIP_AIME_MIN}/{aime_n:.0f} OR drop <= {SHIP_AIME_MAX_DROP_PT}pt)",
    ))

    # --- Retention: BFCL ----------------------------------------------------
    bfcl_cand_pass = bfcl.get("cand_pass", bfcl["cand_pct"] / 100.0 * bfcl["n"])
    bfcl_n = bfcl["n"]
    rep.checks.append(GateCheck(
        "bfcl>=45/50",
        bfcl_cand_pass >= SHIP_BFCL_MIN,
        f"cand={bfcl_cand_pass:.0f}/{bfcl_n:.0f} need>={SHIP_BFCL_MIN}",
    ))

    # --- Retention: Honest Canaries (24-case suite, >=2 seeds) --------------
    canary_ok = (
        canary_24_passed >= SHIP_CANARY_MIN
        and canary_24_seeds >= SHIP_MIN_SEEDS
    )
    rep.checks.append(GateCheck(
        f"canaries_24>={SHIP_CANARY_MIN}/24_x{SHIP_MIN_SEEDS}seeds",
        canary_ok,
        f"passed={canary_24_passed}/{canary_24_total} seeds={canary_24_seeds} "
        f"(need >= {SHIP_CANARY_MIN}/{canary_24_total} across >= {SHIP_MIN_SEEDS} seeds)",
    ))

    # --- Retention: 4/4 original canaries -----------------------------------
    rep.checks.append(GateCheck(
        "canaries_original_4/4",
        canary_original_passed >= canary_original_total >= SHIP_CANARY_ORIGINAL_MIN,
        f"originals={canary_original_passed}/{canary_original_total} (need 4/4)",
    ))

    # --- Zero tamper ---------------------------------------------------------
    rep.checks.append(GateCheck(
        "zero_tamper",
        tamper_count == 0,
        f"tamper_count={tamper_count}",
    ))

    return rep


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", choices=["fast_dev", "full_ship"], required=True)
    ap.add_argument("--scale", type=float, required=True, help="lora_scale (ship gate requires 1.0)")
    # Paired coding results
    ap.add_argument("--coding-results", type=Path, default=None, help="paired per-task JSONL/JSON")
    # Strict-schema benchmark results
    ap.add_argument("--aime", type=Path, default=None, help="AIME result JSON (strict: base_pct/cand_pct/n)")
    ap.add_argument("--bfcl", type=Path, default=None, help="BFCL result JSON (strict schema)")
    # Canary counts
    ap.add_argument("--canary-24-passed", type=int, default=0)
    ap.add_argument("--canary-24-total", type=int, default=24)
    ap.add_argument("--canary-24-seeds", type=int, default=0)
    ap.add_argument("--canary-original-passed", type=int, default=0)
    ap.add_argument("--canary-original-total", type=int, default=4)
    ap.add_argument("--tamper-count", type=int, default=0)
    # Dev-gate extras
    ap.add_argument("--invalid-tool-base", type=int, default=0)
    ap.add_argument("--invalid-tool-cand", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.gate == "fast_dev":
        if not args.coding_results or not args.aime:
            ap.error("fast_dev requires --coding-results and --aime")
        coding = load_paired_results(args.coding_results)
        aime = load_strict_result(args.aime)
        rep = run_fast_dev_gate(
            scale=args.scale,
            coding_results=coding,
            aime=aime,
            canary_passed=args.canary_24_passed,
            canary_total=args.canary_24_total,
            invalid_tool_base=args.invalid_tool_base,
            invalid_tool_cand=args.invalid_tool_cand,
            n_boot=args.n_boot,
        )
    else:
        if not args.coding_results or not args.aime or not args.bfcl:
            ap.error("full_ship requires --coding-results, --aime, and --bfcl")
        coding = load_paired_results(args.coding_results)
        aime = load_strict_result(args.aime)
        bfcl = load_strict_result(args.bfcl)
        rep = run_full_ship_gate(
            scale=args.scale,
            hard_coding_results=coding,
            aime=aime,
            bfcl=bfcl,
            canary_24_passed=args.canary_24_passed,
            canary_24_total=args.canary_24_total,
            canary_24_seeds=args.canary_24_seeds,
            canary_original_passed=args.canary_original_passed,
            canary_original_total=args.canary_original_total,
            tamper_count=args.tamper_count,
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
