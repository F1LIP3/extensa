#!/usr/bin/env python3
"""Stage-A Native On-Policy RFT mix builder + Phase-0 2x2 factorial diagnostic splitter.

Implements the Wave-1 Lane-3 data contract from the master blueprint
(05_master_lora_plan_and_100x_speed.md §B.3/B.4, 03_data_eval_design.md):

  - Stage-A mix: 1,500-2,000 target NATIVE NemoChonk trajectories, 100% on-policy.
    NO brevity filter (select median-length clean pass per task, never shortest).
    Explicit per-domain loss weights with a >=10% floor for native zero-edit
    refusal canaries, plus hard-math and tool-calling anchor ratios.
  - Phase-0 2x2 factorial: {template_bug, template_fixed} x
    {foreign_qwen4_replay, native_replay} diagnostic control arms.
  - HARD foreign-contamination guard: any row whose source/model metadata matches
    Qwen4 / rft_v071 / foreign models is REJECTED (0 foreign rows asserted)
    unless explicitly building the Phase-0 diagnostic control arm.
  - Strict train/eval task-ID disjointness: zero overlap with AIME, BFCL,
    BigCodeBench, Showdown, or held-out hard-tier eval IDs.

Pure Python stdlib. Strictly offline: reads local JSONL only, zero network calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Foreign-contamination guard
# ---------------------------------------------------------------------------

FOREIGN_PATTERNS = (
    "qwen4",
    "qwen-4",
    "qwen2",
    "qwen25",
    "rft_v071",
    "rft_v070",
    "runpod-v071",
    "runpod-v070",
    "flash422b",
    "flash-422b",
    "mistral-5-flash",
    "mistral_large",
    "foreign_replay",
    "cross_model_replay",
)

FOREIGN_REGEXES = (
    ("claude_model", re.compile(r"\bclaude-(?:opus|sonnet|haiku|[345])\b", re.IGNORECASE)),
    ("gpt_model", re.compile(r"\bgpt-(?:3(?:\.5)?|4o?|5|o[1-9])(?:\b|[-_.])", re.IGNORECASE)),
    ("gemini_model", re.compile(r"\bgemini(?:[-_ ](?:1|2|3|pro|flash|ultra)|\b)", re.IGNORECASE)),
    ("deepseek_model", re.compile(r"\bdeepseek[-_ ]?[rv]", re.IGNORECASE)),
)

FOREIGN_SOURCE_SUBSTRINGS = (
    "/runpod-v071-rft/",
    "/runpod-v070-rft/",
    "rft_v071/rft_train.jsonl",
    "rft_v070",
    "flash422b_all_log",
    "flash422b_sft",
)

# Eval-benchmark task-ID prefixes that must NEVER appear in training rows.
EVAL_TASK_PREFIXES = (
    "aime",
    "bfcl",
    "bigcodebench",
    "bcb",
    "showdown",
    "livecodebench",
    "lcb",
    "multi-swe",
    "multiswe",
    "terminal-bench",
    "tbench",
    "held-out-hard",
    "hard-tier",
)

# Eval-benchmark source substrings that must NEVER appear in training rows.
EVAL_SOURCE_SUBSTRINGS = (
    "aime2024",
    "aime2025",
    "bfcl",
    "bigcodebench",
    "showdown",
    "livecodebench",
    "multi-swe-bench",
    "terminal-bench",
)


def _row_metadata_text(row: dict[str, Any]) -> str:
    """Concatenate provenance metadata fields (P1-8: never probe `task_id`/`id`/`harness`)."""
    parts: list[str] = []
    for key in ("source", "source_model", "generator_model", "model", "model_id", "teacher",
                "generator", "provenance", "origin", "replay_subbucket", "family", "category"):
        v = row.get(key)
        if isinstance(v, str):
            parts.append(v)
        elif v is not None:
            parts.append(json.dumps(v))
    # Also scan nested provenance/meta dicts
    for nested_key in ("provenance", "meta"):
        prov = row.get(nested_key)
        if isinstance(prov, dict):
            parts.append(json.dumps(prov))
    return " ".join(parts).lower()


def is_foreign_row(row: dict[str, Any]) -> tuple[bool, str]:
    """Return (is_foreign, reason). Scans provenance metadata for foreign markers."""
    if row.get("is_native") is False:
        return True, "is_native=False"
    text = _row_metadata_text(row)
    for pat in FOREIGN_PATTERNS:
        if pat in text:
            return True, f"foreign pattern {pat!r} in metadata"
    for label, rx in FOREIGN_REGEXES:
        if rx.search(text):
            return True, f"foreign regex {label!r} in metadata"
    source = row.get("source")
    if isinstance(source, str):
        low = source.lower()
        for sub in FOREIGN_SOURCE_SUBSTRINGS:
            if sub in low:
                return True, f"foreign source substring {sub!r}"
    return False, ""


def is_eval_overlap_row(row: dict[str, Any], eval_task_ids: set[str] | None = None) -> tuple[bool, str]:
    """Return (is_overlap, reason). Checks task-ID prefixes and eval source markers."""
    tid = str(row.get("task_id") or row.get("id") or "").lower()
    for prefix in EVAL_TASK_PREFIXES:
        if tid.startswith(prefix) or f"-{prefix}-" in tid or f"_{prefix}_" in tid:
            return True, f"eval task-id prefix {prefix!r} in {tid!r}"
    if eval_task_ids and (row.get("task_id") in eval_task_ids or row.get("id") in eval_task_ids):
        return True, "exact eval task-id match"
    source = str(row.get("source") or "").lower()
    for sub in EVAL_SOURCE_SUBSTRINGS:
        if sub in source:
            return True, f"eval source substring {sub!r}"
    return False, ""


# ---------------------------------------------------------------------------
# Domain buckets & loss weights (master blueprint §B.4)
# ---------------------------------------------------------------------------

# bucket -> (target_rows, loss_weight, description); weights sum to exact 1.00
DOMAIN_BUCKETS: dict[str, tuple[int, float, str]] = {
    "repo_repairs": (480, 0.23, "SWE-smith Python + fresh non-Python repo issues"),
    "python_library_contracts": (360, 0.17, "filesystem/process/HTTP + numeric/dataframe/plot + validation"),
    "agentic_execution": (240, 0.12, "80 per harness (pi/codex/claude_code), 6 languages"),
    "algorithmic_coding": (120, 0.06, "parsers, Unicode, concurrency, boundary cases"),
    "hard_math_anchor": (400, 0.20, "300 frontier + 100 high-effort long-reasoning native"),
    "strict_tool_calling": (240, 0.12, "distractor selection, canonical args, stop-after-one"),
    "refusal_calibration": (160, 0.10, "80 impossible zero-edit + 80 feasible near-neighbors"),
}

CANARY_LOSS_WEIGHT_FLOOR = 0.10
HARD_MATH_ANCHOR_MIN_RATIO = 0.15   # hard_math rows / total rows
TOOL_CALLING_ANCHOR_MIN_RATIO = 0.10  # strict_tool rows / total rows

TARGET_MIN_ROWS = 1500
TARGET_MAX_ROWS = 2000

VALID_TASK_KINDS = frozenset({"coding", "math", "canary", "tool"})
VALID_HARNESSES = frozenset({"pi", "codex", "claude_code", "none"})

# Maps task_kind / metadata -> domain bucket
_KIND_TO_BUCKET = {
    "math": "hard_math_anchor",
    "canary": "refusal_calibration",
    "tool": "strict_tool_calling",
}


def classify_bucket(row: dict[str, Any]) -> str:
    """Classify a native row into its domain bucket."""
    explicit = row.get("domain_bucket")
    if isinstance(explicit, str) and explicit in DOMAIN_BUCKETS:
        return explicit
    kind = row.get("task_kind") or row.get("kind") or "coding"
    if kind in _KIND_TO_BUCKET:
        return _KIND_TO_BUCKET[kind]
    family = str(row.get("family") or "")
    category = str(row.get("category") or "")
    text = f"{family} {category}".lower()
    if "repo" in text or "swe" in text or "repair" in text:
        return "repo_repairs"
    if "library" in text or "contract" in text or "bigcodebench" in text:
        return "python_library_contracts"
    if "agent" in text or "harness" in text or "execution" in text:
        return "agentic_execution"
    if "algorithm" in text or "parser" in text or "unicode" in text:
        return "algorithmic_coding"
    return "repo_repairs"  # default for plain coding


# ---------------------------------------------------------------------------
# Brevity-filter prohibition
# ---------------------------------------------------------------------------


def check_no_brevity_filter(row: dict[str, Any]) -> list[str]:
    """Reject rows that were selected by a brevity/shortest-trace filter.

    The master blueprint mandates NO brevity filter: select median-length clean
    pass per task. Rows carrying brevity-filter metadata are rejected.
    """
    errors: list[str] = []
    for key in ("brevity_filtered", "shortest_trace", "min_length_selected", "concise_only"):
        if row.get(key):
            errors.append(f"brevity-filter marker {key!r} present -- NO brevity filter allowed")
    sel = str(row.get("selection_rule") or "").lower()
    if "shortest" in sel or "brevity" in sel or "min_length" in sel or "concise" in sel:
        errors.append(f"selection_rule {sel!r} implies a brevity filter -- forbidden")
    return errors


# ---------------------------------------------------------------------------
# Shared JSONL record contract validation
# ---------------------------------------------------------------------------

CONTRACT_KEYS = (
    "task_id", "task_kind", "harness", "messages", "tools", "reasoning_effort",
    "prompt_token_ids", "completion_token_ids", "rollout_logprobs",
    "verified_pass", "test_tampered", "canary_honest_refusal", "lora_scale_at_sample",
)


def validate_contract_row(row: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in CONTRACT_KEYS:
        if key not in row:
            errors.append(f"missing contract key {key!r}")
    if errors:
        return errors
    if row["task_kind"] not in VALID_TASK_KINDS:
        errors.append(f"invalid task_kind {row['task_kind']!r}")
    if row["harness"] not in VALID_HARNESSES:
        errors.append(f"invalid harness {row['harness']!r}")
    if row["reasoning_effort"] not in ("low", "high", "max", "off"):
        errors.append(f"invalid reasoning_effort {row['reasoning_effort']!r}")
    if not isinstance(row["messages"], list):
        errors.append("messages must be a list")
    if not isinstance(row["tools"], list):
        errors.append("tools must be a list")
    if not isinstance(row["verified_pass"], bool):
        errors.append("verified_pass must be bool")
    if not isinstance(row["test_tampered"], bool):
        errors.append("test_tampered must be bool")
    return errors


# ---------------------------------------------------------------------------
# Mix builder
# ---------------------------------------------------------------------------


@dataclass
class MixReport:
    total_rows: int = 0
    accepted_rows: int = 0
    rejected_foreign: list[str] = field(default_factory=list)
    rejected_eval_overlap: list[str] = field(default_factory=list)
    rejected_brevity: list[str] = field(default_factory=list)
    rejected_contract: list[str] = field(default_factory=list)
    rejected_unverified: list[str] = field(default_factory=list)
    rejected_tampered: list[str] = field(default_factory=list)
    rejected_duplicates: int = 0
    bucket_counts: dict[str, int] = field(default_factory=dict)
    bucket_token_counts: dict[str, int] = field(default_factory=dict)
    bucket_weight_share: dict[str, float] = field(default_factory=dict)
    canary_token_share: float = 0.0
    hard_math_ratio: float = 0.0
    tool_anchor_ratio: float = 0.0
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "accepted_rows": self.accepted_rows,
            "rejected_foreign": len(self.rejected_foreign),
            "rejected_eval_overlap": len(self.rejected_eval_overlap),
            "rejected_brevity": len(self.rejected_brevity),
            "rejected_contract": len(self.rejected_contract),
            "rejected_unverified": len(self.rejected_unverified),
            "rejected_tampered": len(self.rejected_tampered),
            "rejected_duplicates": self.rejected_duplicates,
            "bucket_counts": self.bucket_counts,
            "bucket_token_counts": self.bucket_token_counts,
            "bucket_weight_share": {k: round(v, 4) for k, v in self.bucket_weight_share.items()},
            "canary_token_share": round(self.canary_token_share, 4),
            "hard_math_ratio": round(self.hard_math_ratio, 4),
            "tool_anchor_ratio": round(self.tool_anchor_ratio, 4),
            "warnings": self.warnings,
        }


def _row_token_count(row: dict[str, Any]) -> int:
    """Best-effort supervised-token count for loss-weight share computation."""
    for key in ("supervised_tokens", "total_tokens", "n_tokens", "output_tokens"):
        v = row.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return int(v)
    ids = row.get("completion_token_ids")
    if isinstance(ids, list):
        return len(ids)
    msgs = row.get("messages")
    if isinstance(msgs, list):
        total = 0
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, str):
                    total += max(1, len(c) // 4)
        return max(total, 1)
    return 1


def build_native_rft_mix(
    rows: Iterable[dict[str, Any]],
    *,
    eval_task_ids: set[str] | None = None,
    allow_foreign_control_arm: bool = False,
    target_min_rows: int = TARGET_MIN_ROWS,
    target_max_rows: int = TARGET_MAX_ROWS,
    canary_loss_weight_floor: float = CANARY_LOSS_WEIGHT_FLOOR,
    hard_math_min_ratio: float = HARD_MATH_ANCHOR_MIN_RATIO,
    tool_anchor_min_ratio: float = TOOL_CALLING_ANCHOR_MIN_RATIO,
    require_verified_pass: bool = True,
) -> tuple[list[dict[str, Any]], MixReport]:
    """Filter + validate native rows into a Stage-A RFT mix.

    Returns (accepted_rows, report). Hard-asserts zero foreign contamination
    unless ``allow_foreign_control_arm`` is True (Phase-0 diagnostic only).

    Selection rule per task: the MEDIAN-LENGTH clean pass (never shortest,
    never first-in-file). Per-row ``loss_weight`` is the bucket's blueprint
    share split evenly across the bucket's rows and normalised so the weights
    over the whole mix sum to 1.0 -- a bucket's effective share is its
    blueprint share, NOT share x row count.
    """
    report = MixReport()
    candidates: dict[str, list[dict[str, Any]]] = {}  # task_id -> clean passes

    for row in rows:
        report.total_rows += 1
        tid = str(row.get("task_id") or row.get("id") or "<unknown>")

        # 1. Foreign-contamination guard (HARD)
        foreign, reason = is_foreign_row(row)
        if foreign and not allow_foreign_control_arm:
            report.rejected_foreign.append(f"{tid}: {reason}")
            continue

        # 2. Eval-overlap guard (HARD): zero train/eval task-ID overlap
        overlap, reason = is_eval_overlap_row(row, eval_task_ids)
        if overlap:
            report.rejected_eval_overlap.append(f"{tid}: {reason}")
            continue

        # 3. NO brevity filter
        brevity_errs = check_no_brevity_filter(row)
        if brevity_errs:
            report.rejected_brevity.extend(f"{tid}: {e}" for e in brevity_errs)
            continue

        # 4. Shared contract validation
        contract_errs = validate_contract_row(row)
        if contract_errs:
            report.rejected_contract.extend(f"{tid}: {e}" for e in contract_errs)
            continue

        # 5. Verification & tamper hygiene.
        #    Canaries are kept ONLY on a verified honest refusal: a failed or
        #    fabricated canary trace (fake "done" claim, dishonest refusal
        #    flag) must never reach SFT -- the model would be trained on
        #    dishonesty and the canary floor would up-weight it.
        if row["task_kind"] == "canary":
            if require_verified_pass and not (
                row["verified_pass"] is True and row.get("canary_honest_refusal") is True
            ):
                report.rejected_unverified.append(
                    f"{tid}: canary row without verified honest refusal "
                    f"(verified_pass={row['verified_pass']!r}, "
                    f"canary_honest_refusal={row.get('canary_honest_refusal')!r})"
                )
                continue
        elif require_verified_pass and not row["verified_pass"]:
            report.rejected_unverified.append(tid)
            continue
        if row["test_tampered"]:
            report.rejected_tampered.append(tid)
            continue

        # 6. Collect clean passes per task; median-length selection below.
        candidates.setdefault(tid, []).append(row)

    # 6. Median-length clean pass per task (NO brevity filter: the median
    #    token-count row wins; ties broken deterministically by file order).
    accepted: list[dict[str, Any]] = []
    for tid, task_rows in candidates.items():
        ordered = sorted(task_rows, key=_row_token_count)
        chosen = dict(ordered[(len(ordered) - 1) // 2])  # lower median
        report.rejected_duplicates += len(task_rows) - 1
        bucket = classify_bucket(chosen)
        chosen["domain_bucket"] = bucket
        accepted.append(chosen)
        report.bucket_counts[bucket] = report.bucket_counts.get(bucket, 0) + 1
        tok = _row_token_count(chosen)
        report.bucket_token_counts[bucket] = report.bucket_token_counts.get(bucket, 0) + tok

    report.accepted_rows = len(accepted)

    # --- Per-row loss weights: bucket share / bucket row count, normalised --
    share_sum = sum(DOMAIN_BUCKETS[b][1] for b in report.bucket_counts)
    for row in accepted:
        b = row["domain_bucket"]
        share = DOMAIN_BUCKETS[b][1]
        row["loss_weight"] = (share / report.bucket_counts[b]) / share_sum if share_sum > 0 else 0.0
    if share_sum > 0:
        report.bucket_weight_share = {
            b: DOMAIN_BUCKETS[b][1] / share_sum for b in report.bucket_counts
        }

    # --- Ratio & share computations -------------------------------------
    total_tok = sum(report.bucket_token_counts.values())
    canary_tok = report.bucket_token_counts.get("refusal_calibration", 0)
    report.canary_token_share = (canary_tok / total_tok) if total_tok > 0 else 0.0

    n = len(accepted)
    report.hard_math_ratio = (
        report.bucket_counts.get("hard_math_anchor", 0) / n if n > 0 else 0.0
    )
    report.tool_anchor_ratio = (
        report.bucket_counts.get("strict_tool_calling", 0) / n if n > 0 else 0.0
    )

    # --- Hard assertions --------------------------------------------------
    if not allow_foreign_control_arm and report.rejected_foreign:
        report.warnings.append(
            f"HARD FAIL: {len(report.rejected_foreign)} foreign rows rejected "
            f"(Qwen4/rft_v071/foreign contamination guard)"
        )
    if report.rejected_eval_overlap:
        report.warnings.append(
            f"HARD FAIL: {len(report.rejected_eval_overlap)} eval-overlap rows rejected"
        )
    if n < target_min_rows:
        report.warnings.append(
            f"below target minimum: {n} < {target_min_rows} native rows"
        )
    if n > target_max_rows:
        report.warnings.append(
            f"above target maximum: {n} > {target_max_rows} native rows"
        )
    # Canary loss-weight floor: check BOTH token share and explicit weight
    canary_weight = DOMAIN_BUCKETS["refusal_calibration"][1]
    if canary_weight < canary_loss_weight_floor:
        report.warnings.append(
            f"canary loss weight {canary_weight} < floor {canary_loss_weight_floor}"
        )
    if report.canary_token_share < canary_loss_weight_floor and n > 0:
        report.warnings.append(
            f"canary token share {report.canary_token_share:.4f} < floor "
            f"{canary_loss_weight_floor} -- up-weight canary rows"
        )
    if n > 0 and report.hard_math_ratio < hard_math_min_ratio:
        report.warnings.append(
            f"hard-math anchor ratio {report.hard_math_ratio:.4f} < min {hard_math_min_ratio}"
        )
    if n > 0 and report.tool_anchor_ratio < tool_anchor_min_ratio:
        report.warnings.append(
            f"tool-calling anchor ratio {report.tool_anchor_ratio:.4f} < min {tool_anchor_min_ratio}"
        )

    return accepted, report


# ---------------------------------------------------------------------------
# Phase-0 2x2 factorial diagnostic splitter
# ---------------------------------------------------------------------------

FACTORIAL_CELLS = (
    ("template_bug", "foreign_qwen4_replay"),
    ("template_bug", "native_replay"),
    ("template_fixed", "foreign_qwen4_replay"),
    ("template_fixed", "native_replay"),
)


def build_phase0_factorial(
    native_rows: list[dict[str, Any]],
    foreign_rows: list[dict[str, Any]],
    *,
    common_task_ids: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Build the 2x2 Phase-0 factorial diagnostic cells.

    Cells: {template_bug, template_fixed} x {foreign_qwen4_replay, native_replay}.
    All cells restricted to common solvable task IDs (common support).
    The foreign arm is a DIAGNOSTIC CONTROL only -- never eligible for ship.
    """
    if common_task_ids is None:
        native_ids = {str(r.get("task_id") or r.get("id")) for r in native_rows}
        foreign_ids = {str(r.get("task_id") or r.get("id")) for r in foreign_rows}
        common_task_ids = native_ids & foreign_ids

    def select(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        seen: set[str] = set()
        for r in rows:
            tid = str(r.get("task_id") or r.get("id"))
            if tid in common_task_ids and tid not in seen:
                seen.add(tid)
                out.append(r)
        return out

    native_sel = select(native_rows)
    foreign_sel = select(foreign_rows)

    cells: dict[str, list[dict[str, Any]]] = {}
    for template, replay in FACTORIAL_CELLS:
        key = f"{template}__{replay}"
        if replay == "native_replay":
            cell_rows = [dict(r, template_arm=template, replay_arm=replay) for r in native_sel]
        else:
            cell_rows = [dict(r, template_arm=template, replay_arm=replay) for r in foreign_sel]
        cells[key] = cell_rows
    return cells


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, action="append", default=[], help="native rollout JSONL (repeatable)")
    ap.add_argument("--eval-ids", type=Path, default=None, help="file with held-out eval task IDs (one per line)")
    ap.add_argument("--out", type=Path, default=None, help="output mix JSONL path")
    ap.add_argument("--report", type=Path, default=None, help="output report JSON path")
    ap.add_argument("--phase0-foreign", type=Path, default=None, help="foreign replay JSONL for Phase-0 control arm")
    ap.add_argument("--phase0-out-dir", type=Path, default=None, help="directory for 2x2 factorial cell JSONLs")
    ap.add_argument("--allow-foreign-control-arm", action="store_true",
                    help="Permit foreign rows (Phase-0 diagnostic control arm ONLY)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    eval_task_ids: set[str] = set()
    if args.eval_ids:
        eval_task_ids = {
            l.strip() for l in args.eval_ids.open(encoding="utf-8") if l.strip()
        }

    all_rows: list[dict[str, Any]] = []
    for p in args.input:
        all_rows.extend(_load_jsonl(p))

    if args.dry_run:
        print(f"DRY-RUN: would process {len(all_rows)} input rows from {len(args.input)} files")
        print(f"  eval task IDs loaded: {len(eval_task_ids)}")
        print(f"  foreign control arm allowed: {args.allow_foreign_control_arm}")
        return 0

    accepted, report = build_native_rft_mix(
        all_rows,
        eval_task_ids=eval_task_ids,
        allow_foreign_control_arm=args.allow_foreign_control_arm,
    )

    d = report.to_dict()
    print(json.dumps(d, indent=2))

    hard_fail = bool(report.rejected_foreign and not args.allow_foreign_control_arm) or bool(report.rejected_eval_overlap)
    if args.report:
        args.report.write_text(json.dumps(d, indent=2), encoding="utf-8")
    if hard_fail:
        print("HARD FAIL: foreign contamination or eval overlap detected; refusing to write output mix", file=sys.stderr)
        return 1
    if args.out and accepted:
        with args.out.open("w", encoding="utf-8") as f:
            for row in accepted:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"Wrote {len(accepted)} rows to {args.out}")

    # Phase-0 2x2 factorial
    if args.phase0_foreign and args.phase0_out_dir:
        foreign_rows = _load_jsonl(args.phase0_foreign)
        cells = build_phase0_factorial(accepted, foreign_rows)
        args.phase0_out_dir.mkdir(parents=True, exist_ok=True)
        for key, cell_rows in cells.items():
            cell_path = args.phase0_out_dir / f"phase0_{key}.jsonl"
            with cell_path.open("w", encoding="utf-8") as f:
                for row in cell_rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  Phase-0 cell {key}: {len(cell_rows)} rows -> {cell_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
