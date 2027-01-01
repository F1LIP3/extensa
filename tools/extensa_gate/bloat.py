"""Complexity-per-ms bloat tax over src/ + include/ diffs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .anticheat import DOC_CONTINUATION, mask_code, walk_diff

CODE_ROOTS = ("src/", "include/")
ENV_LITERAL = re.compile(r'"(EXTENSA_[A-Z0-9_]+)"')
# (gain upper bound %, max delta LOC, max new env vars); first matching tier applies.
TIERS: Tuple[Tuple[float, Optional[int], int], ...] = (
    (0.5, 25, 0), (2.0, 150, 0), (5.0, 500, 0), (15.0, 1500, 1), (float("inf"), None, 2))


def measure(diff_text: str, root: Optional[Path] = None) -> Dict[str, object]:
    """Non-blank, non-comment LOC delta and new EXTENSA_* env literals from a unified diff.
    Deleted files (`+++ /dev/null`) count their removed lines against the old path. Comment
    state comes from anticheat.walk_diff (context-aware, exact with `root`)."""
    added = removed = 0
    env_add: set = set()
    env_del: set = set()
    for path, kind, text, state, exact in walk_diff(diff_text, root):
        if kind not in ("+", "-") or not path.startswith(CODE_ROOTS):
            continue
        code = mask_code(text, state, keep_strings=True)[0]
        # Without the file, a hunk may start inside a comment: treat ` * text` as doc comment.
        if code.strip() == "#pragma once" or (not exact and not state and DOC_CONTINUATION.match(text)):
            code = ""
        if kind == "+":
            added += bool(code.strip())
            env_add.update(ENV_LITERAL.findall(code))
        else:
            removed += bool(code.strip())
            env_del.update(ENV_LITERAL.findall(code))
    new_env = sorted(env_add - env_del)
    return {"added": added, "removed": removed, "delta_loc": added - removed, "new_env": new_env}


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
