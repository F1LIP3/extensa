#!/usr/bin/env python3
"""Build decontaminated, schema-aware recovery traces from failed rollouts."""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from schemas import get_tool_schemas  # noqa: E402
except ImportError:  # pragma: no cover - defensive fallback
    def get_tool_schemas(_harness: str) -> list[dict[str, Any]]:
        return []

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


def extract_reference_diff(task_dir: Path, max_chars: int = _MAX_DIAGNOSTIC) -> str:
    """Build a sanitized unified diff from <task_id>/workspace to <task_id>/reference."""
    ref_dir = task_dir / "reference"
    ws_dir = task_dir / "workspace"
    if not ref_dir.is_dir():
        return ""
    chunks: list[str] = []
    for ref_file in sorted(p for p in ref_dir.rglob("*") if p.is_file()):
        rel = ref_file.relative_to(ref_dir).as_posix()
        ref_text = ref_file.read_text(encoding="utf-8", errors="replace")
        ws_file = ws_dir / rel
        if ws_file.is_file():
            ws_text = ws_file.read_text(encoding="utf-8", errors="replace")
            if ws_text == ref_text:
                continue
            diff_lines = list(
                difflib.unified_diff(
                    ws_text.splitlines(keepends=True),
                    ref_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            if diff_lines:
                chunks.append("".join(diff_lines))
        else:
            diff_lines = list(
                difflib.unified_diff(
                    [],
                    ref_text.splitlines(keepends=True),
                    fromfile="/dev/null",
                    tofile=f"b/{rel}",
                    n=0,
                )
            )
            if diff_lines:
                chunks.append("".join(diff_lines))
            elif ref_text.strip():
                chunks.append(f"+++ b/{rel}\n{ref_text}")
    if not chunks:
        return ""
    return sanitize_diagnostic("\n".join(chunks))[:max_chars]


def _summarize_passing_rollout(record: dict[str, Any], max_chars: int = _MAX_DIAGNOSTIC) -> str:
    """Build a concise, sanitized SDPO self-teacher summary from a passing sibling rollout."""
    messages = record.get("messages") or []
    parts: list[str] = ["Verified passing rollout (SDPO self-teacher, v_exec=1):"]
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        tcalls = msg.get("tool_calls") or []
        for tc in tcalls:
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments")
            if isinstance(raw_args, dict):
                raw_args = json.dumps(raw_args, ensure_ascii=False, sort_keys=True)
            else:
                raw_args = str(raw_args or "{}")
            parts.append(f"tool {name}: {raw_args[:600]}")
        content = str(msg.get("content") or "").strip()
        if content and not tcalls:
            parts.append(f"final_answer: {content[:1200]}")
    if len(parts) <= 1:
        return ""
    return sanitize_diagnostic("\n".join(parts))[:max_chars]


def _best_passing_by_task(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Select the highest-reward (most concise on ties) decontaminated passing rollout per task."""
    best: dict[str, dict[str, Any]] = {}
    for row in records:
        if not _is_decontaminated(row):
            continue
        if row.get("v_exec") != 1 or "error" in row:
            continue
        messages = row.get("messages")
        if not isinstance(messages, list) or not any(
            isinstance(m, dict) and m.get("role") == "assistant" for m in messages
        ):
            continue
        tid = str(row.get("task_id") or "")
        if not tid:
            continue
        cur_key = (float(row.get("reward", 0.0)), -int(row.get("output_tokens", 0)))
        prev = best.get(tid)
        if prev is None:
            best[tid] = row
        else:
            prev_key = (float(prev.get("reward", 0.0)), -int(prev.get("output_tokens", 0)))
            if cur_key > prev_key:
                best[tid] = row
    return best


def _resolve_teacher_fix(
    record: dict[str, Any],
    hydrated_root: Path | None = None,
    passing_rollout: dict[str, Any] | None = None,
    ref_diff_cache: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Return (verified_fix_text, teacher_source) using record fix, <task_id>/reference/ diff, or SDPO sibling."""
    fix = _verified_reference_fix(record)
    if fix:
        return fix, "record_reference_fix"
    tid = str(record.get("task_id") or "")
    if hydrated_root is not None and tid:
        if ref_diff_cache is not None and tid in ref_diff_cache:
            diff_text = ref_diff_cache[tid]
        else:
            diff_text = extract_reference_diff(hydrated_root / tid)
            if ref_diff_cache is not None:
                ref_diff_cache[tid] = diff_text
        if diff_text:
            return diff_text, "reference_diff"
    if passing_rollout is not None:
        sdpo = _summarize_passing_rollout(passing_rollout)
        if sdpo:
            return sdpo, "sdpo_passing_rollout"
    return "", ""


def _preserve_tools(record: dict[str, Any], harness: str) -> list[dict[str, Any]]:
    if "tools" in record and isinstance(record["tools"], list):
        return record["tools"]
    if harness in AGENTIC_SCHEMAS:
        return get_tool_schemas(harness)
    return []


def _preserve_effort(record: dict[str, Any]) -> str:
    effort = str(record.get("effort") or "").strip()
    return effort if effort else "high"


def build_reflection_trace(
    record: dict[str, Any],
    *,
    hydrated_root: Path | None = None,
    passing_rollout: dict[str, Any] | None = None,
    ref_diff_cache: dict[str, str] | None = None,
) -> dict[str, Any] | None:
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
    reference_fix, teacher_source = _resolve_teacher_fix(
        record,
        hydrated_root=hydrated_root,
        passing_rollout=passing_rollout,
        ref_diff_cache=ref_diff_cache,
    )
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
    tools = _preserve_tools(record, harness)
    effort = _preserve_effort(record)
    trace = {
        "task_id": record.get("task_id"),
        "source": record.get("source"),
        "harness": harness,
        "schema": harness,
        "effort": effort,
        "tools": tools,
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
        trace["reference_fix"] = {"verified": True, "content": reference_fix, "source": teacher_source}
        trace["reference_fix_verified"] = True
        trace["teacher_source"] = teacher_source
    return trace


def build_reflection_traces(
    records: list[dict[str, Any]],
    *,
    hydrated_root: Path | None = None,
) -> list[dict[str, Any]]:
    passing_by_task = _best_passing_by_task(records)
    ref_diff_cache: dict[str, str] = {}
    traces: list[dict[str, Any]] = []
    for row in records:
        tid = str(row.get("task_id") or "")
        trace = build_reflection_trace(
            row,
            hydrated_root=hydrated_root,
            passing_rollout=passing_by_task.get(tid),
            ref_diff_cache=ref_diff_cache,
        )
        if trace is not None:
            traces.append(trace)
    return traces


def build_opsd_reflections(
    records: list[dict[str, Any]],
    hydrated_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Build OPSD-eligible rows from verified <task_id>/reference/ diffs + SDPO passing-rollout self-teachers."""
    passing_by_task = _best_passing_by_task(records)
    ref_diff_cache: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for row in records:
        if not _is_decontaminated(row) or row.get("v_exec", 0) == 1:
            continue
        messages = row.get("messages") or []
        if not isinstance(messages, list):
            continue
        has_user = any(isinstance(m, dict) and m.get("role") == "user" for m in messages)
        has_assistant = any(isinstance(m, dict) and m.get("role") == "assistant" for m in messages)
        if not (has_user and has_assistant):
            continue
        tid = str(row.get("task_id") or "")
        harness = str(row.get("harness") or "plain")
        reference_fix, teacher_source = _resolve_teacher_fix(
            row,
            hydrated_root=hydrated_root,
            passing_rollout=passing_by_task.get(tid),
            ref_diff_cache=ref_diff_cache,
        )
        if not reference_fix:
            continue
        if harness in AGENTIC_SCHEMAS:
            trace = build_reflection_trace(
                row,
                hydrated_root=hydrated_root,
                passing_rollout=passing_by_task.get(tid),
                ref_diff_cache=ref_diff_cache,
            )
            if trace is not None and trace.get("reference_fix_verified") is True:
                out.append(trace)
            continue
        observation = row.get("verification_diagnostic") or row.get("error") or ""
        diagnostic = sanitize_diagnostic(observation) or "Verifier failed without diagnostic output."
        out.append({
            "task_id": row.get("task_id"),
            "source": row.get("source"),
            "harness": harness,
            "schema": harness,
            "effort": _preserve_effort(row),
            "tools": _preserve_tools(row, harness),
            "task": str(row.get("task_prompt") or row.get("prompt") or ""),
            "messages": messages,
            "observation": {"role": "user", "content": f"Verifier/test diagnostic:\n{diagnostic}"},
            "reference_fix_used": True,
            "reference_fix_verified": True,
            "reference_fix": {"verified": True, "content": reference_fix, "source": teacher_source},
            "teacher_source": teacher_source,
        })
    return out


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
    parser.add_argument("--opsd-out", type=Path, default=None, help="Optional OPSD verified-teacher JSONL")
    parser.add_argument("--hydrated-root", type=Path, default=None, help="Hydrated task root for <task_id>/reference/ diffs")
    args = parser.parse_args()
    records = _read_jsonl(args.input)
    rows = build_reflection_traces(records, hydrated_root=args.hydrated_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary: dict[str, Any] = {"input": str(args.input), "traces": len(rows), "output": str(args.out)}
    if args.opsd_out is not None:
        opsd_rows = build_opsd_reflections(records, hydrated_root=args.hydrated_root)
        args.opsd_out.parent.mkdir(parents=True, exist_ok=True)
        with args.opsd_out.open("w", encoding="utf-8") as stream:
            for row in opsd_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary["opsd_traces"] = len(opsd_rows)
        summary["opsd_output"] = str(args.opsd_out)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
