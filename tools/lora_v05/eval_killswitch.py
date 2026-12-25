#!/usr/bin/env python3
"""Hard Day 6 Kill-Switch Evaluator for Extensa v05 LoRA.

Compares v05 against pi-adapted (harness-hub/Qwen4-35B-A3B-pi-adapted) and base
across ALL 5 Red-Team Hard Day 6 Gate criteria:
  1. 50-task x 3 (n >= 150) paired task-clustered bootstrap CI:
       - v05 >= +2.0 pp overall vs pi-adapted
       - v05 >= +4.0 pp on (off + low) vs pi-adapted
       - 95% paired bootstrap CI lower bound > 0.0 pp vs base
  2. SWE-bench Pro Hard 51 parity:
       - v05 >= pi-adapted on BOTH low and high efforts
       - v05 output tokens/solve <= 1.00x pi-adapted on BOTH low and high
  3. Dual KLD:
       - Policy-shift KLD (Base_BF16 || v05_BF16): mean <= 0.010, p95 <= 0.050
       - Deployment-quant KLD (v05_BF16_INT8KV || v05_NVFP4_INT4KV): mean <= 0.025
  4. Stock DFlash2 T=0.7 (bench_ab.py):
       - Decode speed delta >= -2.0% vs base
       - Acceptance length ratio AL >= 0.97x vs base
  5. Cross-harness & general capability:
       - Claude Code & Codex valid tool rate >= 99.0% with 0.0% Pi-tool leakage
       - MATH-500 & LiveCodeBench delta >= -1.5 pp vs base
       - 32K, 128K, 256K NIAH: 3/3 pass at every length
       - Strict thinking-token monotonicity: off < low < high < xhigh (0% <think> leak on off)

Emits machine-readable JSON verdict:
  - "GO" (exit 0)
  - "NO-GO (FALLBACK TO pi-adapted)" (exit 1)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

VERDICT_GO = "GO"
VERDICT_NOGO = "NO-GO (FALLBACK TO pi-adapted)"

THRESHOLDS = {
    "min_tasks": 50,
    "min_runs": 150,
    "min_overall_gain_pp_vs_pi": 2.0,
    "min_off_low_gain_pp_vs_pi": 4.0,
    "max_swebench_tok_ratio": 1.00,
    "max_policy_kld_mean": 0.010,
    "max_policy_kld_p95": 0.050,
    "max_deploy_kld_mean": 0.025,
    "min_dflash_t07_pct": -2.0,
    "min_dflash_al_ratio": 0.97,
    "min_cross_harness_valid_rate": 0.99,
    "max_pi_tool_leak_rate": 0.0,
    "min_math_delta_pp": -1.5,
    "min_lcb_delta_pp": -1.5,
    "niah_lengths": ("32k", "128k", "256k"),
    "niah_required_passes": 3,
}


def paired_task_bootstrap_ci(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 20261225,
) -> tuple[float, float, float]:
    """Compute (mean_diff_pp, ci95_lo_pp, ci95_hi_pp) for (rows_a - rows_b) clustered by task_id."""
    map_a: dict[str, list[float]] = {}
    map_b: dict[str, list[float]] = {}
    for r in rows_a:
        map_a.setdefault(str(r["task_id"]), []).append(1.0 if r["passed"] else 0.0)
    for r in rows_b:
        map_b.setdefault(str(r["task_id"]), []).append(1.0 if r["passed"] else 0.0)
    shared = sorted(set(map_a) & set(map_b))
    if not shared:
        raise ValueError("no shared task_ids for paired bootstrap")
    diffs = [
        100.0 * (sum(map_a[t]) / len(map_a[t]) - sum(map_b[t]) / len(map_b[t]))
        for t in shared
    ]
    point = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    m = len(diffs)
    samples = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(m)] for _ in range(m)) / m
        samples.append(s)
    samples.sort()
    lo = samples[int(0.025 * (n_boot - 1))]
    hi = samples[int(0.975 * (n_boot - 1))]
    return point, lo, hi


def _mean_pass_pct(rows: list[dict[str, Any]], efforts: set[str] | None = None) -> float:
    filt = [r for r in rows if (efforts is None or r.get("effort") in efforts)]
    if not filt:
        raise ValueError(f"no coding rows matching efforts={efforts}")
    return 100.0 * sum(1 for r in filt if r["passed"]) / len(filt)


def _extract_bench_t07(raw: dict[str, Any]) -> tuple[float, float]:
    """Extract (decode_pct_delta, al_ratio) from either compact dict or bench_ab.py JSON."""
    if "summaries" in raw and "ratio_of_sums" in raw:
        pct = float(raw["summaries"]["decode_tok_s"]["pct_med"])
        al_a = float(raw["ratio_of_sums"]["A"]["al_tok_per_round"])
        al_b = float(raw["ratio_of_sums"]["B"]["al_tok_per_round"])
        return pct, (al_b / al_a) if al_a > 0 else 0.0
    return float(raw["decode_pct_delta"]), float(raw["al_ratio"])


def check_paired_arms(arms: dict[str, list[dict[str, Any]]], runs_per_task: int = 3) -> list[str]:
    """Every arm must hold the same unique (task_id, run, effort) keys and runs_per_task runs per task."""
    reasons: list[str] = []
    keysets: dict[str, set[tuple[str, int, str]]] = {}
    for name, rows in arms.items():
        keys: list[tuple[str, int, str]] = []
        for r in rows:
            if "run" not in r or "task_id" not in r or "effort" not in r or "passed" not in r:
                reasons.append(f"{name}: row missing task_id/run/effort/passed")
                break
            keys.append((str(r["task_id"]), int(r["run"]), str(r["effort"])))
        ks = set(keys)
        if len(ks) != len(keys):
            reasons.append(f"{name}: {len(keys) - len(ks)} duplicate (task, run, effort) row(s)")
        per_task: dict[str, set[int]] = {}
        efforts: dict[str, set[str]] = {}
        for tid, run, eff in ks:
            per_task.setdefault(tid, set()).add(run)
            efforts.setdefault(tid, set()).add(eff)
        short = sorted(t for t, rs in per_task.items() if len(rs) != runs_per_task)
        if short:
            reasons.append(f"{name}: {len(short)} task(s) without exactly {runs_per_task} runs (e.g. {short[0]})")
        mixed = sorted(t for t, es in efforts.items() if len(es) != 1)
        if mixed:
            reasons.append(f"{name}: {len(mixed)} task(s) with mixed efforts (e.g. {mixed[0]})")
        keysets[name] = ks
    names = list(keysets)
    for other in names[1:]:
        diff = keysets[names[0]] ^ keysets[other]
        if diff:
            reasons.append(f"{other}: (task, run, effort) keys differ from {names[0]} on {len(diff)} row(s)")
    return reasons


def evaluate_killswitch(bundle: dict[str, Any], th: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(THRESHOLDS)
    if th:
        cfg.update(th)

    gates: dict[str, dict[str, Any]] = {}

    # ---------------- Gate 1: 50-task x 3 paired bootstrap CI
    g1_reasons: list[str] = []
    v05_rows = bundle["coding_50x3"]["v05"]
    pi_rows = bundle["coding_50x3"]["pi_adapted"]
    base_rows = bundle["coding_50x3"]["base"]
    g1_reasons.extend(check_paired_arms({"v05": v05_rows, "pi_adapted": pi_rows, "base": base_rows}))
    n_tasks = min(len({r["task_id"] for r in rows}) for rows in (v05_rows, pi_rows, base_rows))
    n_runs = min(len(rows) for rows in (v05_rows, pi_rows, base_rows))
    if n_tasks < cfg["min_tasks"]:
        g1_reasons.append(f"tasks {n_tasks} < {cfg['min_tasks']}")
    if n_runs < cfg["min_runs"]:
        g1_reasons.append(f"runs {n_runs} < {cfg['min_runs']}")

    gain_overall, _, _ = paired_task_bootstrap_ci(v05_rows, pi_rows)
    off_low = {"off", "low"}
    gain_off_low = _mean_pass_pct(v05_rows, off_low) - _mean_pass_pct(pi_rows, off_low)
    gain_vs_base, ci_lo_base, ci_hi_base = paired_task_bootstrap_ci(v05_rows, base_rows)

    if gain_overall < cfg["min_overall_gain_pp_vs_pi"]:
        g1_reasons.append(f"overall vs pi-adapted {gain_overall:+.2f} pp < +{cfg['min_overall_gain_pp_vs_pi']:.1f} pp")
    if gain_off_low < cfg["min_off_low_gain_pp_vs_pi"]:
        g1_reasons.append(f"off+low vs pi-adapted {gain_off_low:+.2f} pp < +{cfg['min_off_low_gain_pp_vs_pi']:.1f} pp")
    if ci_lo_base <= 0.0:
        g1_reasons.append(f"95% bootstrap CI lower bound vs base {ci_lo_base:+.2f} pp <= 0.0 pp")

    gates["gate1_coding_50x3"] = {
        "passed": len(g1_reasons) == 0,
        "metrics": {
            "tasks": n_tasks,
            "runs": n_runs,
            "gain_overall_pp_vs_pi": round(gain_overall, 3),
            "gain_off_low_pp_vs_pi": round(gain_off_low, 3),
            "gain_overall_pp_vs_base": round(gain_vs_base, 3),
            "bootstrap_ci95_vs_base_pp": [round(ci_lo_base, 3), round(ci_hi_base, 3)],
        },
        "reasons": g1_reasons,
    }

    # ---------------- Gate 2: SWE-bench Pro Hard 51 parity + <=1.00x tokens/solve
    g2_reasons: list[str] = []
    swe = bundle["swebench_pro_hard_51"]
    g2_metrics: dict[str, Any] = {}
    for eff in ("low", "high"):
        v_eff = swe["v05"][eff]
        p_eff = swe["pi_adapted"][eff]
        pass_diff = float(v_eff["pass_rate_pct"]) - float(p_eff["pass_rate_pct"])
        tok_ratio = float(v_eff["tokens_per_solve"]) / max(1e-9, float(p_eff["tokens_per_solve"]))
        g2_metrics[f"{eff}_pass_diff_pp"] = round(pass_diff, 3)
        g2_metrics[f"{eff}_tok_ratio"] = round(tok_ratio, 4)
        if pass_diff < 0.0:
            g2_reasons.append(f"SWE-bench {eff} {pass_diff:+.2f} pp < 0.0 pp vs pi-adapted")
        if tok_ratio > cfg["max_swebench_tok_ratio"]:
            g2_reasons.append(f"SWE-bench {eff} tokens/solve {tok_ratio:.3f}x > {cfg['max_swebench_tok_ratio']:.2f}x")
    gates["gate2_swebench_pro_hard_51"] = {
        "passed": len(g2_reasons) == 0,
        "metrics": g2_metrics,
        "reasons": g2_reasons,
    }

    # ---------------- Gate 3: Dual KLD
    g3_reasons: list[str] = []
    kld = bundle["dual_kld"]
    pol_mean = float(kld["policy_mean"])
    pol_p95 = float(kld["policy_p95"])
    dep_mean = float(kld["deploy_mean"])
    if pol_mean > cfg["max_policy_kld_mean"]:
        g3_reasons.append(f"policy KLD mean {pol_mean:.4f} > {cfg['max_policy_kld_mean']:.3f}")
    if pol_p95 > cfg["max_policy_kld_p95"]:
        g3_reasons.append(f"policy KLD p95 {pol_p95:.4f} > {cfg['max_policy_kld_p95']:.3f}")
    if dep_mean > cfg["max_deploy_kld_mean"]:
        g3_reasons.append(f"deploy KLD mean {dep_mean:.4f} > {cfg['max_deploy_kld_mean']:.3f}")
    gates["gate3_dual_kld"] = {
        "passed": len(g3_reasons) == 0,
        "metrics": {
            "policy_mean": round(pol_mean, 6),
            "policy_p95": round(pol_p95, 6),
            "deploy_mean": round(dep_mean, 6),
        },
        "reasons": g3_reasons,
    }

    # ---------------- Gate 4: Stock DFlash2 T=0.7
    g4_reasons: list[str] = []
    pct_t07, al_ratio = _extract_bench_t07(bundle["stock_dflash2_t07"])
    if pct_t07 < cfg["min_dflash_t07_pct"]:
        g4_reasons.append(f"stock DFlash2 T=0.7 delta {pct_t07:+.2f}% < {cfg['min_dflash_t07_pct']:+.1f}%")
    if al_ratio < cfg["min_dflash_al_ratio"]:
        g4_reasons.append(f"stock DFlash2 T=0.7 AL ratio {al_ratio:.4f}x < {cfg['min_dflash_al_ratio']:.2f}x")
    gates["gate4_stock_dflash2_t07"] = {
        "passed": len(g4_reasons) == 0,
        "metrics": {"decode_pct_delta": round(pct_t07, 3), "al_ratio": round(al_ratio, 4)},
        "reasons": g4_reasons,
    }

    # ---------------- Gate 5: Cross-harness + MATH/LCB + NIAH + Effort Monotonicity
    g5_reasons: list[str] = []
    ch = bundle["cross_harness"]
    cc_valid = float(ch["claude_code"]["valid_rate"])
    cc_leak = float(ch["claude_code"]["pi_leak_rate"])
    cx_valid = float(ch["codex"]["valid_rate"])
    cx_leak = float(ch["codex"]["pi_leak_rate"])
    if cc_valid < cfg["min_cross_harness_valid_rate"]:
        g5_reasons.append(f"Claude Code valid tool rate {cc_valid:.4f} < {cfg['min_cross_harness_valid_rate']:.2f}")
    if cx_valid < cfg["min_cross_harness_valid_rate"]:
        g5_reasons.append(f"Codex valid tool rate {cx_valid:.4f} < {cfg['min_cross_harness_valid_rate']:.2f}")
    if cc_leak > cfg["max_pi_tool_leak_rate"] or cx_leak > cfg["max_pi_tool_leak_rate"]:
        g5_reasons.append(f"Pi-tool leakage detected (claude_code={cc_leak:.4f}, codex={cx_leak:.4f})")

    gen = bundle["general_capability"]
    math_delta = float(gen["math500_delta_pp"])
    lcb_delta = float(gen["lcb_delta_pp"])
    if math_delta < cfg["min_math_delta_pp"]:
        g5_reasons.append(f"MATH-500 delta {math_delta:+.2f} pp < {cfg['min_math_delta_pp']:+.1f} pp")
    if lcb_delta < cfg["min_lcb_delta_pp"]:
        g5_reasons.append(f"LiveCodeBench delta {lcb_delta:+.2f} pp < {cfg['min_lcb_delta_pp']:+.1f} pp")

    niah = bundle["niah"]
    for length in cfg["niah_lengths"]:
        passed_n = int(niah.get(length, 0))
        if passed_n < cfg["niah_required_passes"]:
            g5_reasons.append(f"NIAH {length}: {passed_n}/{cfg['niah_required_passes']}")

    mono = bundle["effort_thinking_tokens"]
    t_off = float(mono["off"])
    t_low = float(mono["low"])
    t_high = float(mono["high"])
    t_xhigh = float(mono["xhigh"])
    off_leak = float(mono.get("off_think_leak_rate", 0.0))
    if not (t_off < t_low < t_high < t_xhigh):
        g5_reasons.append(f"non-monotonic thinking tokens: off={t_off}, low={t_low}, high={t_high}, xhigh={t_xhigh}")
    if off_leak > 0.0:
        g5_reasons.append(f"off-effort <think> leak rate {off_leak:.4f} > 0.0")

    gates["gate5_cross_harness_and_general"] = {
        "passed": len(g5_reasons) == 0,
        "metrics": {
            "claude_code_valid_rate": cc_valid,
            "codex_valid_rate": cx_valid,
            "claude_code_pi_leak_rate": cc_leak,
            "codex_pi_leak_rate": cx_leak,
            "math500_delta_pp": math_delta,
            "lcb_delta_pp": lcb_delta,
            "niah": {k: int(niah.get(k, 0)) for k in cfg["niah_lengths"]},
            "thinking_tokens": {"off": t_off, "low": t_low, "high": t_high, "xhigh": t_xhigh},
            "off_think_leak_rate": off_leak,
        },
        "reasons": g5_reasons,
    }

    all_passed = all(g["passed"] for g in gates.values())
    verdict = VERDICT_GO if all_passed else VERDICT_NOGO
    failed_gates = [k for k, g in gates.items() if not g["passed"]]
    return {
        "schema": "extensa.lora_v05.killswitch.v1",
        "verdict": verdict,
        "ship_v05": all_passed,
        "fallback_adapter": None if all_passed else "harness-hub/Qwen4-35B-A3B-pi-adapted",
        "failed_gates": failed_gates,
        "gates": gates,
    }


def make_passing_fixture() -> dict[str, Any]:
    """Build a synthetic 50-task x 3 bundle that passes all 5 Day 6 gates."""
    efforts = ["off"] * 12 + ["low"] * 18 + ["high"] * 14 + ["xhigh"] * 6
    v05_rows = []
    pi_rows = []
    base_rows = []
    for i, eff in enumerate(efforts):
        for r in range(3):
            tid = f"eval-{i:02d}"
            # Base: 60% (90/150); pi-adapted: ~70% (weaker on off/low); v05: ~80%
            b_pass = (i < 30)
            p_pass = (i < 35)
            v_pass = (i < 40)
            if eff == "off":
                b_pass = (i < 7)
                p_pass = (i < 6)
                v_pass = (i < 10)
            elif eff == "low":
                b_pass = (i < 25)
                p_pass = (i < 23)
                v_pass = (i < 27)
            base_rows.append({"task_id": tid, "run": r, "effort": eff, "passed": b_pass})
            pi_rows.append({"task_id": tid, "run": r, "effort": eff, "passed": p_pass})
            v05_rows.append({"task_id": tid, "run": r, "effort": eff, "passed": v_pass})
    return {
        "coding_50x3": {"v05": v05_rows, "pi_adapted": pi_rows, "base": base_rows},
        "swebench_pro_hard_51": {
            "v05": {
                "low": {"pass_rate_pct": 52.9, "tokens_per_solve": 4100},
                "high": {"pass_rate_pct": 62.7, "tokens_per_solve": 8200},
            },
            "pi_adapted": {
                "low": {"pass_rate_pct": 51.0, "tokens_per_solve": 4300},
                "high": {"pass_rate_pct": 60.8, "tokens_per_solve": 8400},
            },
        },
        "dual_kld": {"policy_mean": 0.0064, "policy_p95": 0.032, "deploy_mean": 0.019},
        "stock_dflash2_t07": {"decode_pct_delta": -1.2, "al_ratio": 0.985},
        "cross_harness": {
            "claude_code": {"valid_rate": 0.995, "pi_leak_rate": 0.0},
            "codex": {"valid_rate": 0.992, "pi_leak_rate": 0.0},
        },
        "general_capability": {"math500_delta_pp": 0.2, "lcb_delta_pp": 1.0},
        "niah": {"32k": 3, "128k": 3, "256k": 3},
        "effort_thinking_tokens": {
            "off": 0.0,
            "low": 920.0,
            "high": 2450.0,
            "xhigh": 5100.0,
            "off_think_leak_rate": 0.0,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"## Day 6 Kill-Switch Verdict: **{report['verdict']}**",
        "",
        "| Gate | Status | Details |",
        "|---|---|---|",
    ]
    for name, g in report["gates"].items():
        status = "PASS" if g["passed"] else "FAIL"
        detail = "; ".join(g["reasons"]) if g["reasons"] else "all checks cleared"
        lines.append(f"| `{name}` | **{status}** | {detail} |")
    if report["fallback_adapter"]:
        lines.append("")
        lines.append(f"Fallback pinned adapter: `{report['fallback_adapter']}`")
    return "\n".join(lines) + "\n"


def self_test() -> int:
    fx = make_passing_fixture()
    rep = evaluate_killswitch(fx)
    assert rep["verdict"] == VERDICT_GO, rep
    bad = make_passing_fixture()
    bad["dual_kld"]["policy_mean"] = 0.015
    rep_bad = evaluate_killswitch(bad)
    assert rep_bad["verdict"] == VERDICT_NOGO, rep_bad
    assert "gate3_dual_kld" in rep_bad["failed_gates"]
    print(render_markdown(rep), end="")
    print("self-test OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", type=Path, nargs="?", help="JSON bundle containing all 5 Day 6 gate inputs")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        return self_test()
    if not args.bundle:
        ap.error("provide bundle JSON path (or --self-test)")
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    report = evaluate_killswitch(bundle)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(render_markdown(report), end="")
    return 0 if report["ship_v05"] else 1


if __name__ == "__main__":
    sys.exit(main())
