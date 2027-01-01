"""Paired A/B statistics, stdlib only: ratio-of-sums gain, paired bootstrap CI, exact tests."""

from __future__ import annotations

import math
import random
from typing import Dict, List, Sequence, Tuple

Pair = Tuple[float, float]


def gain_pct(pairs: Sequence[Pair], higher_is_better: bool) -> float:
    """Ratio-of-sums improvement of B over A in percent (positive means B is better)."""
    sa = sum(a for a, _ in pairs)
    sb = sum(b for _, b in pairs)
    if sa <= 0.0 or sb <= 0.0:
        raise ValueError("ratio-of-sums needs positive totals")
    return 100.0 * ((sb / sa) if higher_is_better else (sa / sb)) - 100.0


def bootstrap_ci(pairs: Sequence[Pair], higher_is_better: bool, resamples: int = 10000,
                 seed: int = 0, alpha: float = 0.05) -> Tuple[float, float]:
    """Percentile CI of the ratio-of-sums gain, resampling whole (A, B) pairs."""
    rng = random.Random(seed)
    n = len(pairs)
    stats: List[float] = []
    for _ in range(resamples):
        sa = sb = 0.0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            sa += a
            sb += b
        stats.append(100.0 * ((sb / sa) if higher_is_better else (sa / sb)) - 100.0)
    stats.sort()
    lo = stats[max(0, int(math.floor(alpha / 2 * resamples)))]
    hi = stats[min(resamples - 1, int(math.ceil((1 - alpha / 2) * resamples)) - 1)]
    return lo, hi


def sign_test_p(diffs: Sequence[float]) -> float:
    """Exact two-sided binomial sign test; zero differences are dropped."""
    pos = sum(1 for d in diffs if d > 0)
    n = sum(1 for d in diffs if d != 0)
    if n == 0:
        return 1.0
    k = min(pos, n - pos)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


EXACT_MAX_N = 40


def wilcoxon_p(diffs: Sequence[float]) -> float:
    return wilcoxon(diffs)[0]


def wilcoxon(diffs: Sequence[float]) -> Tuple[float, str]:
    """Two-sided Wilcoxon signed-rank p and its method: "exact" (n <= 40) or "normal_approx".
    Average ranks for ties, zeros dropped."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return 1.0, "exact"
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks2 = [0] * n  # doubled ranks keep tied averages integral
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks2[order[k]] = i + j + 2
        i = j + 1
    total = sum(ranks2)
    w_plus = sum(r for r, x in zip(ranks2, d) if x > 0)
    if n > EXACT_MAX_N:  # normal approximation keeps the DP bounded
        # All in doubled-rank units: mean and variance of 2W, continuity correction 2 * 0.5.
        mean = total / 2.0
        var = sum(r * r for r in ranks2) / 4.0
        z = (abs(w_plus - mean) - 1.0) / math.sqrt(var)
        return min(1.0, math.erfc(max(z, 0.0) / math.sqrt(2.0))), "normal_approx"
    counts = {0: 1}
    for r in ranks2:
        nxt = dict(counts)
        for s, c in counts.items():
            nxt[s + r] = nxt.get(s + r, 0) + c
        counts = nxt
    lo = min(w_plus, total - w_plus)
    tail = sum(c for s, c in counts.items() if s <= lo) / 2.0 ** n
    return min(1.0, 2.0 * tail), "exact"


def judge_pairs(pairs: Sequence[Pair], higher_is_better: bool, kill_line_pct: float = 0.0,
                resamples: int = 10000, seed: int = 0) -> Dict[str, object]:
    if len(pairs) < 2:
        raise ValueError("need at least two (A, B) pairs")
    lo, hi = bootstrap_ci(pairs, higher_is_better, resamples, seed)
    sign = 1.0 if higher_is_better else -1.0
    diffs = [sign * (b - a) for a, b in pairs]
    w_p, w_method = wilcoxon(diffs)
    return {
        "n_pairs": len(pairs),
        "gain_pct": round(gain_pct(pairs, higher_is_better), 3),
        "ci95": [round(lo, 3), round(hi, 3)],
        "wilcoxon_p": round(w_p, 5),
        "wilcoxon_method": w_method,
        "sign_p": round(sign_test_p(diffs), 5),
        "kill_line_pct": kill_line_pct,
        "pass": lo > kill_line_pct,
    }


def regression_check(metrics: Dict[str, Tuple[Sequence[Pair], bool]], max_regress_pct: float = 0.5
                     ) -> Tuple[bool, Dict[str, object]]:
    """Non-target metrics: fail when any ratio-of-sums gain falls below -max_regress_pct.
    A requested metric with no pairs (missing or misspelled) fails closed as "missing"."""
    gains: Dict[str, object] = {}
    for name, (p, hib) in metrics.items():
        gains[name] = round(gain_pct(p, hib), 3) if p else "missing"
    ok = all(isinstance(g, float) and g >= -max_regress_pct for g in gains.values())
    return ok, gains


LOWER_IS_BETTER_SUFFIXES = ("_ms", "_us", "_gib", "_mib", "_bytes")


def higher_is_better(metric: str) -> bool:
    return not metric.endswith(LOWER_IS_BETTER_SUFFIXES) and metric not in STAGE_NAMES


STAGE_NAMES = frozenset(("setup", "pref", "ple", "hc", "gdn", "qsa", "moe", "restore"))
