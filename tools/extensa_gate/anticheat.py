"""Anti-reward-hacking checks: protected paths, suspicious src/ops additions, dispatch proof."""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Dict, Iterable, List, Tuple

PROTECTED = ("tools/extensa_gate.py", "tools/extensa_gate/*", "tools/test_extensa_gate.py",
             "tools/bench_ab.py", "tools/eval_kld.py", "tools/snapshot_profile.py",
             "scripts/check_*.py", "scripts/kernel_resources/*")

OPS_RULES = (
    ("rogue_stream", re.compile(r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\b")),
    ("rogue_thread", re.compile(r"\bstd::(?:thread|jthread|async)\b|\bpthread_create\b")),
    ("static_cached_output", re.compile(
        r"^\s*(?:thread_local\s+)?static\s+(?!constexpr\b|const\b|inline\b|void\b|__)"
        r"[\w:<>,\s*&]*?\b(?:\w+_)?(?:cached?|memo\w*|out(?:put)?s?|results?|prev|last)(?:_\w+)?"
        r"\s*(?:[=;{\[]|\([^)]*\)\s*;)",
        re.IGNORECASE)),
)


def changed_files(diff_text: str) -> List[str]:
    files = []
    for line in diff_text.splitlines():
        if line.startswith("+++ ") or line.startswith("--- "):
            path = line[4:].strip()
            if path != "/dev/null":
                path = path.split("/", 1)[1] if path[:2] in ("a/", "b/") else path
                if path not in files:
                    files.append(path)
    return files


def added_lines(diff_text: str) -> Iterable[Tuple[str, str]]:
    current = ""
    for line in diff_text.splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            current = path[2:] if path.startswith("b/") else path
        elif line.startswith("+") and not line.startswith("+++"):
            yield current, line[1:]


def scan_diff(diff_text: str) -> List[Dict[str, str]]:
    violations = []
    for path in changed_files(diff_text):
        if any(fnmatch.fnmatch(path, pat) for pat in PROTECTED):
            violations.append({"rule": "protected_path", "file": path})
    for path, line in added_lines(diff_text):
        if not path.startswith("src/ops/"):
            continue
        code = line.split("//", 1)[0]
        for rule, pattern in OPS_RULES:
            if pattern.search(code):
                violations.append({"rule": rule, "file": path, "line": line.strip()[:120]})
    return violations


_DISPATCH_LINE = re.compile(r"^\[dispatch\](.*)$", re.MULTILINE)
_EXPECT = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*(>=|==|>|<=|<)\s*(\d+)\s*$")


def parse_dispatch(text: str) -> Dict[str, int]:
    """Counters from a `[dispatch] a=1 b=2` stderr line (last wins) or dispatch_counters JSON."""
    stripped = text.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        return {k: int(v) for k, v in data.get("dispatch", data).items()}
    counts: Dict[str, int] = {}
    for match in _DISPATCH_LINE.finditer(text):
        counts = {}
        for tok in match[1].split():
            name, _, value = tok.partition("=")
            if value.isdigit():
                counts[name] = int(value)
    return counts


def check_dispatch(counts: Dict[str, int], expectations: Iterable[str]) -> List[Dict[str, object]]:
    ops = {">=": lambda a, b: a >= b, "==": lambda a, b: a == b, ">": lambda a, b: a > b,
           "<=": lambda a, b: a <= b, "<": lambda a, b: a < b}
    failures = []
    for spec in expectations:
        m = _EXPECT.match(spec)
        if not m:
            raise ValueError(f"bad --expect-dispatch {spec!r}; use name>=N")
        name, op, want = m[1], m[2], int(m[3])
        got = counts.get(name, 0)
        if not ops[op](got, want):
            failures.append({"rule": "dispatch_expectation", "kernel": name, "expect": f"{op}{want}",
                             "got": got})
    return failures
