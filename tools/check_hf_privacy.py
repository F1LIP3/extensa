#!/usr/bin/env python3
"""Pre-upload privacy sanitizer for Hugging Face staging directories (stdlib-only).

Scans JSON, Markdown, YAML, plain-text files, and safetensors JSON metadata
headers for personal paths (/home/, /Users/), ALICE student/user IDs (s[0-9]{7}),
email addresses, API tokens, or local host/IP leaks. Exits non-zero on any hit.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TEXT_SUFFIXES = frozenset({
    ".json", ".jsonl", ".md", ".markdown", ".yaml", ".yml", ".txt", ".toml", ".cfg", ".ini",
    ".py", ".sh", ".slurm", ".cpp", ".hpp",
})
BINARY_HEADER_SUFFIXES = frozenset({".safetensors"})
SKIP_DIRS = frozenset({".git", "__pycache__"})
MAX_HEADER_BYTES = 64 * 1024 * 1024

RULES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(r"/home/[A-Za-z0-9._-]+")),
    ("macos_home_path", re.compile(r"/Users/[A-Za-z0-9._-]+")),
    ("windows_user_path", re.compile(r"[A-Za-z]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)[A-Za-z0-9._-]+")),
    ("root_home_path", re.compile(r"/root/[A-Za-z0-9._-]+")),
    ("cluster_user_path", re.compile(r"/(?:data|data1|scratch|zfsstore|home1|gpfs|lustre)/[A-Za-z0-9._-]+/")),
    ("workstation_path", re.compile(r"/(?:srv|mnt)/[A-Za-z0-9._-]+/")),
    ("alice_user_id", re.compile(r"\bs\d{7}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("api_secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("private_ipv4", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
)


def read_safetensors_header(path: Path) -> str:
    """Extract the UTF-8 JSON header from a .safetensors file without reading tensor weights."""
    with path.open("rb") as fh:
        prefix = fh.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        (header_len,) = struct.unpack("<Q", prefix)
        if header_len == 0 or header_len > MAX_HEADER_BYTES:
            raise ValueError(f"{path}: unreasonable safetensors header length {header_len}")
        raw = fh.read(header_len)
        if len(raw) != header_len:
            raise ValueError(f"{path}: truncated safetensors header body")
    text = raw.decode("utf-8")
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError(f"{path}: safetensors header is not a JSON object")
    # Scan only metadata + tensor key names cleanly formatted as JSON text.
    return json.dumps({"__metadata__": parsed.get("__metadata__"), "keys": list(parsed.keys())}, ensure_ascii=False)


def _iter_json_strings(obj: object):
    """Yield every decoded string (keys and values) of a parsed JSON value, one nested level deep."""
    if isinstance(obj, str):
        yield obj
        if obj[:1] in "{[":
            try:
                yield from _iter_json_strings(json.loads(obj))
            except (ValueError, TypeError):
                pass
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _iter_json_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_json_strings(v)


def scan_text(text: str, source: str) -> List[Dict[str, object]]:
    """Findings carry the relative source, line and rule only: matched values are never emitted."""
    findings: List[Dict[str, object]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_name, pattern in RULES:
            if pattern.search(line):
                findings.append({"file": source, "line": lineno, "rule": rule_name})
    return findings


def scan_decoded_json(text: str, source: str, jsonl: bool = False) -> List[Dict[str, object]]:
    """Scan decoded JSON strings, catching escaped paths such as C:\\\\Users\\\\name."""
    docs: List[object] = []
    try:
        if jsonl:
            docs = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        else:
            docs = [json.loads(text)]
    except ValueError:
        return []
    findings: List[Dict[str, object]] = []
    seen = set()
    for doc in docs:
        for s in _iter_json_strings(doc):
            for rule_name, pattern in RULES:
                if rule_name not in seen and pattern.search(s):
                    seen.add(rule_name)
                    findings.append({"file": source, "line": 0, "rule": rule_name})
    return findings


def _dedupe(findings: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    seen = set()
    for f in findings:
        key = (f["file"], f["rule"])
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def scan_path(target: Path) -> Tuple[int, List[Dict[str, object]]]:
    files_scanned = 0
    findings: List[Dict[str, object]] = []

    if target.is_file():
        candidates = [target]
        base = target.parent
    elif target.is_dir():
        candidates = []
        base = target
        for p in sorted(target.rglob("*")):
            if any(part in SKIP_DIRS for part in p.relative_to(target).parts):
                continue
            if p.is_file():
                candidates.append(p)
    else:
        raise FileNotFoundError(f"path not found: {target.name}")

    for path in candidates:
        rel = path.relative_to(base).as_posix()
        suffix = path.suffix.lower()
        name_lower = path.name.lower()
        if suffix in BINARY_HEADER_SUFFIXES:
            files_scanned += 1
            header = read_safetensors_header(path)
            findings.extend(scan_text(header, f"{rel}#__header__"))
            findings.extend(scan_decoded_json(header, f"{rel}#__header__"))
        elif suffix in TEXT_SUFFIXES or name_lower in {"license", "notice", "sha256sums", "readme"}:
            files_scanned += 1
            content = path.read_text(encoding="utf-8", errors="replace")
            findings.extend(scan_text(content, rel))
            if suffix in (".json", ".jsonl"):
                findings.extend(scan_decoded_json(content, rel, jsonl=(suffix == ".jsonl")))
    return files_scanned, _dedupe(findings)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="Files or staging directories to scan")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    total_files = 0
    all_findings: List[Dict[str, object]] = []
    errors: List[str] = []

    for target in args.paths:
        try:
            count, found = scan_path(target)
            total_files += count
            all_findings.extend(found)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{target.name}: {type(exc).__name__}")

    if total_files == 0 and not errors:
        errors.append("no scannable files found (refusing to pass an empty scan)")

    if args.json:
        payload = {"files_scanned": total_files, "findings": all_findings, "errors": errors, "ok": not all_findings and not errors}
        print(json.dumps(payload, indent=2))
    else:
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
        if all_findings:
            for f in all_findings:
                print(f"LEAK [{f['rule']}] {f['file']}:{f['line']}", file=sys.stderr)
            print(f"FAIL: {len(all_findings)} privacy finding(s) across {total_files} file(s)", file=sys.stderr)
        elif not errors:
            print(f"PASS: 0 privacy findings across {total_files} file(s)")

    return 1 if (all_findings or errors) else 0


if __name__ == "__main__":
    sys.exit(main())
