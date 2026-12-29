#!/usr/bin/env python3
"""Paired statistical comparator for Inspect AI (.eval / .json) benchmark logs.

Reads two Inspect AI evaluation logs (baseline vs candidate, or Base vs Base_rep)
and reports paired bootstrap 95% CIs, exact McNemar & Wilcoxon p-values,
Win/Tie/Loss, median delta, and leave-one-out outlier sensitivity.
Stdlib-only (reads Inspect AI `.eval` zip archives directly).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple


def _score_to_float(val: object) -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        u = val.strip().upper()
        if u in ("C", "CORRECT", "PASS", "TRUE", "1"):
            return 1.0
        if u in ("I", "INCORRECT", "FAIL", "FALSE", "0"):
            return 0.0
        try:
            return float(u)
        except ValueError:
            return 0.0
    return 0.0


def load_inspect_scores(path: Path) -> Dict[str, Tuple[float, int]]:
    """Return {sample_id: (score_0_to_1, completion_tokens)} from an Inspect AI .eval or .json log."""
    out: Dict[str, Tuple[float, int]] = {}
    if path.suffix == ".eval" or zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            sample_names = sorted(n for n in zf.namelist() if n.startswith("samples/") and n.endswith(".json"))
            for name in sample_names:
                s = json.loads(zf.read(name).decode("utf-8"))
                sid = f"{s.get('id')}:{s.get('epoch', 1)}"
                scores = s.get("scores") or {}
                first_score = next(iter(scores.values()), {}) if isinstance(scores, dict) else {}
                val = _score_to_float(first_score.get("value", 0.0) if isinstance(first_score, dict) else first_score)
                usage = s.get("model_usage") or {}
                comp = sum(int(u.get("output_tokens") or 0) for u in usage.values() if isinstance(u, dict))
                out[sid] = (val, comp)
        return out

    doc = json.loads(path.read_text(encoding="utf-8"))
    for s in doc.get("samples") or []:
        sid = f"{s.get('id')}:{s.get('epoch', 1)}"
        scores = s.get("scores") or {}
        first_score = next(iter(scores.values()), {}) if isinstance(scores, dict) else {}
        val = _score_to_float(first_score.get("value", 0.0) if isinstance(first_score, dict) else first_score)
        usage = s.get("model_usage") or {}
        comp = sum(int(u.get("output_tokens") or 0) for u in usage.values() if isinstance(u, dict))
        out[sid] = (val, comp)
    return out


def exact_mcnemar_p(wins: int, losses: int) -> float:
    m = wins + losses
    if m == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m))


def wilcoxon_p(diffs: List[float]) -> float:
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    nz.sort(key=lambda x: x[0])
    w_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and nz[j][0] == nz[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if nz[k][1] > 0:
                w_pos += avg_r
        i = j
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd_w <= 0:
        return 1.0
    z = max(0.0, abs(w_pos - mean_w) - 0.5) / sd_w
    return math.erfc(z / math.sqrt(2.0))


def compare(base_path: Path, cand_path: Path, n_boot: int = 20000, seed: int = 42) -> dict:
    b_map = load_inspect_scores(base_path)
    c_map = load_inspect_scores(cand_path)
    keys = sorted(set(b_map) & set(c_map))
    if not keys:
        raise SystemExit("No overlapping sample IDs between the two Inspect AI logs.")

    b_scores = [b_map[k][0] for k in keys]
    c_scores = [c_map[k][0] for k in keys]
    diffs = [c - b for c, b in zip(c_scores, b_scores)]
    n = len(keys)
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    ties = n - wins - losses

    mean_b = statistics.mean(b_scores)
    mean_c = statistics.mean(c_scores)
    delta_pp = 100.0 * (mean_c - mean_b)
    med_pp = 100.0 * statistics.median(diffs)

    rng = random.Random(seed)
    boots = sorted(
        100.0 * sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]

    # Leave-one-out: drop single sample with largest positive gain
    loo_vals = []
    for i in range(n):
        loo_delta = 100.0 * (sum(diffs) - diffs[i]) / max(1, n - 1)
        loo_vals.append((loo_delta, keys[i], b_scores[i], c_scores[i]))
    loo_min_pp, top_id, top_b, top_c = min(loo_vals, key=lambda x: x[0])

    b_tok = sum(b_map[k][1] for k in keys)
    c_tok = sum(c_map[k][1] for k in keys)

    return {
        "n": n,
        "base_pct": round(100.0 * mean_b, 2),
        "cand_pct": round(100.0 * mean_c, 2),
        "delta_pp": round(delta_pp, 2),
        "ci_95_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "med_delta_pp": round(med_pp, 2),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "p_mcnemar": round(exact_mcnemar_p(wins, losses), 4),
        "p_wilcoxon": round(wilcoxon_p(diffs), 4),
        "loo_min_pp": round(loo_min_pp, 2),
        "loo_top_id": top_id,
        "base_output_tokens": b_tok,
        "cand_output_tokens": c_tok,
        "tok_ratio": round(c_tok / b_tok, 3) if b_tok > 0 else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired statistical comparison of two Inspect AI eval logs")
    ap.add_argument("base_log", type=Path)
    ap.add_argument("cand_log", type=Path)
    ap.add_argument("--boot", type=int, default=20000)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    res = compare(args.base_log, args.cand_log, n_boot=args.boot)
    print(
        f"N={res['n']} | Base={res['base_pct']:.2f}% Cand={res['cand_pct']:.2f}% "
        f"Delta={res['delta_pp']:+.2f}pp 95%CI=[{res['ci_95_pp'][0]:+.2f}, {res['ci_95_pp'][1]:+.2f}] "
        f"W/T/L={res['wins']}/{res['ties']}/{res['losses']} med={res['med_delta_pp']:+.2f}pp "
        f"p_mcn={res['p_mcnemar']:.4f} p_wilc={res['p_wilcoxon']:.4f} "
        f"LOO_min={res['loo_min_pp']:+.2f}pp({res['loo_top_id']}) "
        f"tok_ratio={res['tok_ratio']}"
    )
    if args.json_out:
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
