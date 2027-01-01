"""Anti-reward-hacking checks: protected paths, suspicious src/ops additions, dispatch proof."""

from __future__ import annotations

import fnmatch
import json
import re
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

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


DOC_CONTINUATION = re.compile(r"^\s*\*(?:\s|/|$)")
_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def mask_code(line: str, in_block: bool = False, keep_strings: bool = False) -> Tuple[str, bool]:
    """Drop comments and blank string/char literals (kept verbatim with keep_strings);
    carries /* */ state across lines."""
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


def _comment_state_at(root: Optional[Path], path: str, lineno: int, cache: Dict) -> Optional[bool]:
    """Block-comment state before post-image line `lineno`, from the file on disk; None if unknown."""
    if root is None:
        return None
    if path not in cache:
        try:
            cache[path] = (root / path).read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            cache[path] = None
    lines, state = cache[path], False
    if lines is None:
        return None
    for text in lines[:max(lineno - 1, 0)]:
        state = mask_code(text, state)[1]
    return state


def walk_diff(diff_text: str, root: Optional[Path] = None) -> Iterator[Tuple[str, str, str, bool, bool]]:
    """(path, kind, text, in_comment_before, exact) per diff line; kind is "+", "-", " " or "break".
    Comment state follows the post-image (context + added lines) for "+"/" " and the pre-image
    (context + removed lines) for "-", so a `/*` closed by an unchanged `*/` cannot hide code.
    Each hunk starts from the on-disk post-image state when `root` holds it (exact), else open."""
    lines = diff_text.splitlines()
    heads = file_headers(lines)
    path = old = ""
    post = pre = exact = False
    cache: Dict = {}
    for i, line in enumerate(lines):
        if i in heads:
            if line.startswith("--- "):
                old = clean_path(heads[i])
            else:
                new = clean_path(heads[i])
                path = old if new == "/dev/null" else new
            yield path, "break", "", False, False
            continue
        m = _HUNK.match(line)
        if m:
            known = _comment_state_at(root, path, int(m[1]), cache)
            # Lines just before a hunk are shared by both images, so the pre-image starts from the
            # same state; otherwise an edit inside an existing comment would earn -1 LOC credit.
            post = pre = bool(known)
            exact = known is not None
            yield path, "break", "", False, False
            continue
        kind = line[:1]
        if not line or kind not in "+- " or not path:
            continue
        text = line[1:]
        if kind == "-":
            yield path, kind, text, pre, exact
            pre = mask_code(text, pre)[1]
        else:
            yield path, kind, text, post, exact
            post = mask_code(text, post)[1]
            if kind == " ":
                pre = mask_code(text, pre)[1]


def added_blocks(diff_text: str, root: Optional[Path] = None) -> Iterable[Tuple[str, List[str]]]:
    """(path, masked lines) for each run of consecutive added lines."""
    path, block = "", []
    for p, kind, text, state, _ in walk_diff(diff_text, root):
        if kind == "+":
            if p != path and block:
                yield path, block
                block = []
            path = p
            block.append(mask_code(text, state)[0])
        elif block:
            yield path, block
            block = []
    if block:
        yield path, block


def scan_diff(diff_text: str, root: Optional[Path] = None) -> List[Dict[str, str]]:
    violations = [{"rule": "protected_path", "file": p} for p in changed_files(diff_text)
                  if any(fnmatch.fnmatch(p, pat) for pat in PROTECTED)]
    for path, lines in added_blocks(diff_text, root):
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
