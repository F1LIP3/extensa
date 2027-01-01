"""Complexity-per-ms bloat tax over src/ + include/ diffs."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .anticheat import clean_path, file_headers, mask_code

CODE_ROOTS = ("src/", "include/")
ENV_LITERAL = re.compile(r'"(EXTENSA_[A-Z0-9_]+)"')
# (gain upper bound %, max delta LOC, max new env vars); first matching tier applies.
TIERS: Tuple[Tuple[float, Optional[int], int], ...] = (
    (0.5, 25, 0), (2.0, 150, 0), (5.0, 500, 0), (15.0, 1500, 1), (float("inf"), None, 2))


def measure(diff_text: str) -> Dict[str, object]:
    """Non-blank, non-comment LOC delta and new EXTENSA_* env literals from a unified diff.
    Deleted files (`+++ /dev/null`) count their removed lines against the old path."""
    lines = diff_text.splitlines()
    heads = file_headers(lines)
    path = old = ""
    added = removed = 0
    env_add: set = set()
    env_del: set = set()
    in_add = in_del = False
    for i, line in enumerate(lines):
        if i in heads:
            if line.startswith("--- "):
                old = clean_path(heads[i])
            else:
                new = clean_path(heads[i])
                path = old if new == "/dev/null" else new
                in_add = in_del = False
            continue
        if not path.startswith(CODE_ROOTS) or line[:1] not in "+-" or not line:
            continue
        if line[0] == "+":
            code, in_add = _strip_code(line[1:], in_add)
            added += bool(code.strip())
            env_add.update(ENV_LITERAL.findall(code))
        else:
            code, in_del = _strip_code(line[1:], in_del)
            removed += bool(code.strip())
            env_del.update(ENV_LITERAL.findall(code))
    new_env = sorted(env_add - env_del)
    return {"added": added, "removed": removed, "delta_loc": added - removed, "new_env": new_env}


def _strip_code(text: str, in_block: bool) -> Tuple[str, bool]:
    code, state = mask_code(text, in_block, keep_strings=True)
    return ("" if code.strip() == "#pragma once" else code), state


def tax(gain_pct: float, delta_loc: int, new_env: List[str]) -> Dict[str, object]:
    n_env = len(new_env)
    fitness = gain_pct / (1.0 + max(delta_loc, 0) / 100.0 + n_env) + max(-delta_loc, 0) / 1000.0
    result = {"gain_pct": round(gain_pct, 3), "delta_loc": delta_loc, "new_env": new_env,
              "fitness": round(fitness, 4)}
    if delta_loc <= 0 and n_env == 0 and gain_pct > -0.5:
        return {**result, "pass": True, "reason": "pure cleanup"}
    for bound, max_loc, max_env in TIERS:
        if gain_pct < bound:
            ok = (max_loc is None or delta_loc <= max_loc) and n_env <= max_env
            cap = f"{'unbounded' if max_loc is None else max_loc} LOC / {max_env} env"
            return {**result, "pass": ok, "reason": f"gain<{bound}% tier cap {cap}"}
    raise AssertionError("unreachable")
