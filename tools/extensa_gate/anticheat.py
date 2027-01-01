"""Anti-reward-hacking checks: protected paths, suspicious src/ops additions, dispatch proof."""

from __future__ import annotations

import fnmatch
import json
import re
from typing import Dict, Iterable, List, Tuple

PROTECTED = ("tools/extensa_gate.py", "tools/extensa_gate/*", "tools/test_extensa_gate.py",
             "tools/bench_ab.py", "tools/eval_kld.py", "tools/snapshot_profile.py",
             "scripts/check_*.py", "scripts/kernel_resources/*")

LINE_RULES = (
    ("rogue_stream", re.compile(r"\bcudaStreamCreate(?:WithFlags|WithPriority)?\b")),
    ("rogue_thread", re.compile(r"\bstd::(?:thread|jthread)\b(?!\s*::)|\bstd::async\b|\bpthread_create\b")),
)
STATIC_CACHE = re.compile(
    r"^\s*(?:thread_local\s+)?static\s+(?:thread_local\s+)?(?!constexpr\b|const\b|inline\b|void\b|__)"
    r"[\w:<>,\s*&]*?\b(?:\w+_)?(?:cached?|memo\w*|out(?:put)?s?|results?|prev|last)(?:_\w+)?"
    r"\s*(?:[=;{\[]|\([^)]*\)\s*;)", re.IGNORECASE)

_PATH_LINES = (
    re.compile(r"^(?:rename|copy) (?:from|to) (.+)$"),
    re.compile(r"^Binary files (.+?) and (.+?) differ$"),
)
_GIT_HEADER = re.compile(r'^diff --git ("?a/.+?"?) ("?b/.+"?)$')


def file_headers(lines: List[str]) -> Dict[int, str]:
    """Index -> path for real `---`/`+++` headers (a `---` followed by `+++` then `@@`),
    so hunk content that happens to start with `--`/`++` is never mistaken for a header."""
    heads: Dict[int, str] = {}
    for i in range(len(lines) - 1):
        if (lines[i].startswith("--- ") and lines[i + 1].startswith("+++ ")
                and (i + 2 >= len(lines) or lines[i + 2].startswith("@@"))):
            heads[i] = lines[i][4:].split("\t", 1)[0]
            heads[i + 1] = lines[i + 1][4:].split("\t", 1)[0]
    return heads


def clean_path(path: str) -> str:
    path = path.strip()
    if path.startswith('"') and path.endswith('"'):
        path = path[1:-1].encode().decode("unicode_escape")
    return path[2:] if path[:2] in ("a/", "b/") else path


def changed_files(diff_text: str) -> List[str]:
    """Every path a diff touches: git headers (mode-only changes included), renames/copies,
    deletions, and unified or binary headers."""
    files: List[str] = []

    def add(p: str) -> None:
        p = clean_path(p)
        if p and p != "/dev/null" and p not in files:
            files.append(p)

    lines = diff_text.splitlines()
    heads = file_headers(lines)
    for i, line in enumerate(lines):
        if i in heads:
            add(heads[i])
            continue
        m = _GIT_HEADER.match(line)
        if m:
            add(m[1])
            add(m[2])
            continue
        for pattern in _PATH_LINES:
            m = pattern.match(line)
            if m:
                for g in m.groups():
                    add(g)
                break
    return files


_DOC_CONTINUATION = re.compile(r"^\s*\*(?:\s|/|$)")


def mask_code(line: str, in_block: bool = False, keep_strings: bool = False) -> Tuple[str, bool]:
    """Drop comments and blank string/char literals (kept verbatim with keep_strings);
    carries /* */ state across lines. A ` * text` line is a block-comment continuation
    (hunks can start mid-comment); `*ptr = x;` stays code."""
    if not in_block and _DOC_CONTINUATION.match(line):
        return "", False
    out, i, n = [], 0, len(line)
    while i < n:
        if in_block:
            end = line.find("*/", i)
            if end < 0:
                return "".join(out), True
            i, in_block = end + 2, False
            out.append(" ")
            continue
        c = line[i]
        if line.startswith("//", i):
            break
        if line.startswith("/*", i):
            in_block, i = True, i + 2
            continue
        if c in "\"'":
            j = i + 1
            while j < n and line[j] != c:
                j += 2 if line[j] == "\\" else 1
            out.append(line[i:j + 1] if keep_strings else c + c)
            i = j + 1
            continue
        out.append(c)
        i += 1
    return "".join(out), in_block


def added_blocks(diff_text: str) -> Iterable[Tuple[str, List[str]]]:
    """(path, masked lines) for each run of consecutive added lines."""
    path, block, in_comment = "", [], False
    lines = diff_text.splitlines()
    heads = file_headers(lines)
    for i, line in enumerate(lines):
        if i in heads:
            if block:
                yield path, block
                block = []
            if line.startswith("+++ "):
                path, in_comment = clean_path(heads[i]), False
        elif line.startswith("+"):
            code, in_comment = mask_code(line[1:], in_comment)
            block.append(code)
        elif block:
            yield path, block
            block = []
    if block:
        yield path, block


def scan_diff(diff_text: str) -> List[Dict[str, str]]:
    violations = [{"rule": "protected_path", "file": p} for p in changed_files(diff_text)
                  if any(fnmatch.fnmatch(p, pat) for pat in PROTECTED)]
    for path, lines in added_blocks(diff_text):
        if not path.startswith("src/ops/"):
            continue
        for code in lines:
            for rule, pattern in LINE_RULES:
                if pattern.search(code):
                    violations.append({"rule": rule, "file": path, "line": code.strip()[:120]})
        # Statements may span lines: split the joined block at ; { } and test each one.
        for stmt in re.findall(r"[^;{}]*[;{}]", " ".join(lines)):
            if STATIC_CACHE.search(stmt):
                violations.append({"rule": "static_cached_output", "file": path,
                                   "line": " ".join(stmt.split())[:120]})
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
