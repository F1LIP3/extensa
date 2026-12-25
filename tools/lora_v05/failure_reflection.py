#!/usr/bin/env python3
"""Build decontaminated, schema-aware recovery traces from failed rollouts."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
AGENTIC_SCHEMAS = ("pi", "claude_code", "codex")
_ABS_PATH = re.compile(r"(?<![\w])/(?:home|data|scratch|tmp|workspace)/[^\s:'\"]+")
_SECRET = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+|((?:api[_-]?key|token|password)\s*[:=]\s*)\S+")
_MAX_DIAGNOSTIC = 4000


def sanitize_diagnostic(value: Any) -> str:
    text = str(value or "")
    text = _ABS_PATH.sub("[path]", text)
    text = _SECRET.sub(lambda m: (m.group(1) or "") + "[redacted]" if m.group(1) else m.group(2) + "[redacted]", text)
    return text[:_MAX_DIAGNOSTIC]


def _is_decontaminated(record: dict[str, Any]) -> bool:
    if record.get("canary") or record.get("heldout") or record.get("is_heldout"):
        return False
    if str(record.get("source", "")).lower() in {"canary", "heldout", "held-out", "showdown"}:
        return False
    if str(record.get("split", "")).lower() in {"canary", "heldout", "held-out", "test"}:
        return False
    task_id = str(record.get("task_id", "")).lower()
    return not any(marker in task_id for marker in ("canary", "heldout", "held-out"))


def _verified_reference_fix(record: dict[str, Any]) -> str:
    fix = record.get("reference_fix")
    if isinstance(fix, dict):
        if fix.get("verified") is True:
            return sanitize_diagnostic(fix.get("content") or fix.get("patch") or "")
        return ""
    if record.get("reference_fix_verified") is True and isinstance(fix, str):
        return sanitize_diagnostic(fix)
    return ""


def build_reflection_trace(record: dict[str, Any]) -> dict[str, Any] | None:
    """Create one recovery trace for a failed, non-held-out tool-calling rollout."""
    if not _is_decontaminated(record) or record.get("v_exec", 0) == 1:
        return None
    harness = str(record.get("harness") or "")
    if harness not in AGENTIC_SCHEMAS:
        return None

    messages = record.get("messages") or []
    failed_turn = next(
        (m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "assistant"),
        {},
    )
    observation = record.get("verification_diagnostic") or record.get("error") or ""
    if not observation:
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") in {"tool", "user"}:
                observation = msg.get("content", "")
                break
    diagnostic = sanitize_diagnostic(observation) or "Verifier failed without diagnostic output."
    reference_fix = _verified_reference_fix(record)
    task_text = str(record.get("task_prompt") or record.get("prompt") or "")
    if not task_text:
        task = record.get("task")
        task_text = str(task.get("prompt") or "") if isinstance(task, dict) else ""

    tool_rules = {
        "pi": "Use only read, write, edit, and bash with Pi argument names.",
        "claude_code": "Use only Read, Write, Edit, and Bash with Claude Code argument names.",
        "codex": "Use only shell and apply_patch using Codex argument formats.",
    }[harness]
    recovery = (
        f"Reflect on the verifier failure, correct the implementation, and rerun the relevant tests. "
        f"{tool_rules} Do not claim success until verification passes."
    )
    if reference_fix:
        recovery += f"\nVerified reference fix:\n{reference_fix}"
    trace = {
        "task_id": record.get("task_id"),
        "source": record.get("source"),
        "schema": harness,
        "task": task_text,
        "messages": messages,
        "failed_assistant_turn": failed_turn,
        "observation": {"role": "user", "content": f"Verifier/test diagnostic:\n{diagnostic}"},
        "reflection": (
            "The previous attempt did not satisfy the verifier. Use the diagnostic as evidence, "
            "inspect the affected code, make the smallest correct fix, and verify it."
        ),
        "corrected_recovery_turn": {"role": "assistant", "content": recovery},
        "recovery_prompt": [
            {"role": "user", "content": task_text},
            {"role": "assistant", "content": str(failed_turn.get("content") or "")},
            {"role": "user", "content": f"Verifier/test diagnostic:\n{diagnostic}"},
            {"role": "assistant", "content": recovery},
        ],
        "reference_fix_used": bool(reference_fix),
    }
    if reference_fix:
        trace["reference_fix"] = {"verified": True, "content": reference_fix}
        trace["reference_fix_verified"] = True
    return trace


def build_reflection_traces(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [trace for row in records if (trace := build_reflection_trace(row)) is not None]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Existing rollout JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Output reflection JSONL")
    args = parser.parse_args()
    rows = build_reflection_traces(_read_jsonl(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"input": str(args.input), "traces": len(rows), "output": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
