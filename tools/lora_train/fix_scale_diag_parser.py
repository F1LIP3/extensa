#!/usr/bin/env python3
"""Gate G-SCALE helper & idempotent patcher for the `cand_mean` -> `cand_pct` bug.

Root cause (05_master_lora_plan_and_100x_speed.md & 02_algo_arch_plan.md §F11):
  `scripts/run_scale_diag.sh:82` read `aime.get("cand_mean")`, while the AIME
  comparison JSON writes `cand_pct` (percentage 0..100). Every scale therefore
  reported `aime=0/30 FAIL` and falsely rejected passing `s050` (`28/30`,
  `4/4` canaries, `97.0%` tok/s).

Provides:
  - `parse_aime_scale_diag(payload)`: clean parser preferring `cand_pct` (with
    safe fallback to `cand_mean` only when `cand_pct` is absent) and normalizing
    both percentage (`0..100`) and fraction (`0..1`) representations.
  - `evaluate_scale_diag_gate(...)`: deterministic pass/fail decision.
  - `patch_scale_diag_script_text(...)` / CLI: idempotent patcher for
    `run_scale_diag.sh` replacing `cand_mean` lookups with `cand_pct`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_CAND_MEAN_GET_RE = re.compile(
    r"""(?P<obj>[A-Za-z_]\w*)\.get\(\s*(?P<q>['"])cand_mean(?P=q)(?:\s*,\s*(?P<default>[^)]+))?\s*\)"""
)
_CAND_MEAN_SUBSCRIPT_RE = re.compile(
    r"""(?P<obj>[A-Za-z_]\w*)\[\s*(?P<q>['"])cand_mean(?P=q)\s*\]"""
)


def parse_aime_scale_diag(payload: dict[str, Any], *, default_total: int = 30) -> dict[str, Any]:
    """Parse an AIME comparison JSON using `cand_pct` (not nonexistent `cand_mean`)."""
    if not isinstance(payload, dict):
        raise ValueError(f"AIME scale-diag payload must be a JSON object, got {type(payload).__name__}")

    total_n = int(payload.get("n") or payload.get("total") or payload.get("total_n") or default_total)
    if total_n <= 0:
        raise ValueError(f"total_n must be positive, got {total_n}")

    raw_val: float | None = None
    source_key: str | None = None
    for key in ("cand_pct", "cand_mean"):
        if key in payload and payload[key] is not None:
            raw_val = float(payload[key])
            source_key = key
            break

    if raw_val is None or not math.isfinite(raw_val):
        raise ValueError(f"AIME payload missing finite 'cand_pct' (keys={sorted(payload)})")

    # Normalize fraction (0..1) vs percentage (0..100).
    if 0.0 <= raw_val <= 1.0 and source_key == "cand_mean":
        cand_pct = raw_val * 100.0
    elif 0.0 <= raw_val <= 1.0 and raw_val > 0.0 and "cand_n" not in payload and total_n > 1:
        # Handle rare fraction-formatted cand_pct (e.g. 0.9333 -> 93.33%).
        cand_pct = raw_val * 100.0 if raw_val <= 1.0 else raw_val
    else:
        cand_pct = raw_val

    if "cand_n" in payload and payload["cand_n"] is not None:
        cand_n = int(payload["cand_n"])
    else:
        cand_n = int(round((cand_pct / 100.0) * total_n))

    return {
        "source_key": source_key,
        "cand_pct": round(cand_pct, 4),
        "cand_n": cand_n,
        "total_n": total_n,
    }


def evaluate_scale_diag_gate(
    aime_payload: dict[str, Any],
    *,
    canaries_passed: int,
    canaries_total: int,
    tps_pct_of_base: float,
    min_aime_n: int = 28,
    min_tps_pct: float = 97.0,
) -> dict[str, Any]:
    """Evaluate the scale-diagnostic gate deterministically."""
    aime = parse_aime_scale_diag(aime_payload)
    aime_ok = aime["cand_n"] >= min_aime_n
    canary_ok = canaries_total > 0 and canaries_passed >= canaries_total
    speed_ok = float(tps_pct_of_base) >= min_tps_pct
    return {
        "passed": bool(aime_ok and canary_ok and speed_ok),
        "aime_ok": aime_ok,
        "canary_ok": canary_ok,
        "speed_ok": speed_ok,
        "aime_cand_n": aime["cand_n"],
        "aime_total_n": aime["total_n"],
        "aime_cand_pct": aime["cand_pct"],
        "canaries": f"{canaries_passed}/{canaries_total}",
        "tps_pct_of_base": round(float(tps_pct_of_base), 3),
    }


def patch_scale_diag_script_text(script_text: str) -> tuple[str, int]:
    """Replace buggy `cand_mean` lookups with `cand_pct` (idempotent)."""
    replacements = 0

    def _replace_get(match: re.Match[str]) -> str:
        nonlocal replacements
        obj = match.group("obj")
        default = match.group("default")
        replacements += 1
        if default is not None:
            return f'{obj}.get("cand_pct", {obj}.get("cand_mean", {default.strip()}))'
        return f'{obj}.get("cand_pct", {obj}.get("cand_mean"))'

    def _replace_sub(match: re.Match[str]) -> str:
        nonlocal replacements
        obj = match.group("obj")
        replacements += 1
        return f'{obj}.get("cand_pct", {obj}.get("cand_mean", 0.0))'

    # Avoid double-patching if already wrapped with `get("cand_pct", ...)`
    lines = script_text.splitlines(keepends=True)
    out_lines: list[str] = []
    for line in lines:
        if '"cand_pct"' in line or "'cand_pct'" in line:
            out_lines.append(line)
            continue
        updated = _CAND_MEAN_GET_RE.sub(_replace_get, line)
        updated = _CAND_MEAN_SUBSCRIPT_RE.sub(_replace_sub, updated)
        out_lines.append(updated)
    return "".join(out_lines), replacements


def patch_scale_diag_script_file(path: Path, *, dry_run: bool = False) -> dict[str, Any]:
    """Patch a `run_scale_diag.sh` file in place (or preview with `dry_run=True`)."""
    original = path.read_text(encoding="utf-8")
    patched, n_repl = patch_scale_diag_script_text(original)
    if not dry_run and n_repl > 0:
        path.write_text(patched, encoding="utf-8")
    return {
        "path": str(path),
        "replacements": n_repl,
        "changed": n_repl > 0,
        "dry_run": dry_run,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fix `cand_mean` -> `cand_pct` bug in run_scale_diag.sh or parse AIME JSON.")
    ap.add_argument("--script", type=Path, default=None, help="Path to run_scale_diag.sh to patch")
    ap.add_argument("--aime-json", type=Path, default=None, help="Optional AIME JSON file to parse & print")
    ap.add_argument("--dry-run", action="store_true", help="Report changes without modifying the script")
    args = ap.parse_args(argv)

    if args.script is not None:
        res = patch_scale_diag_script_file(args.script, dry_run=args.dry_run)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    if args.aime_json is not None:
        payload = json.loads(args.aime_json.read_text(encoding="utf-8"))
        print(json.dumps(parse_aime_scale_diag(payload), indent=2, sort_keys=True))
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
