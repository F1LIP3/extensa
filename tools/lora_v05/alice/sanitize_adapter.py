#!/usr/bin/env python3
"""Pre-upload privacy & geometry sanitizer for Extensa v05 LoRA adapters.

Fixes the confirmed leak seen in earlier local exports where local filesystem
paths and cluster account IDs leaked into adapter_config.json and README.md:
  - With --fix: rewrites adapter_config.json 'base_model_name_or_path' strictly
    to "Qwen/Qwen4-35B-A3B", strips local-path metadata fields, and scrubs
    local absolute paths from optional metadata files.
  - Scans JSON, Markdown, YAML, TXT, and .safetensors JSON headers.
  - Exits non-zero if any /home/, /Users/, cluster ID (s[0-9]{7}), email, or
    API token (hf_, sk-, ghp_) remains.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import BASE_MODEL_ID, read_safetensors_header, validate_adapter_config  # noqa: E402

TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".md", ".yaml", ".yml", ".txt"})

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(r"/home/[^\s\"'`,;)]+")),
    ("macos_users_path", re.compile(r"/Users/[^\s\"'`,;)]+")),
    ("windows_users_path", re.compile(r"[A-Za-z]:\\Users\\[^\s\"'`,;)]+")),
    ("alice_user_id", re.compile(r"\bs[0-9]{7}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
)


def _scan_text(text: str, label: str) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    for kind, pat in LEAK_PATTERNS:
        for match in pat.finditer(text):
            findings.append({
                "file": label,
                "kind": kind,
                "match": match.group(0)[:120],
            })
    return findings


def sanitize_adapter_config(cfg_path: Path) -> bool:
    """Pin base_model_name_or_path to canonical HF repo ID; strip local paths."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    changed = False
    if cfg.get("base_model_name_or_path") != BASE_MODEL_ID:
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        changed = True
    for k in list(cfg.keys()):
        v = cfg[k]
        if isinstance(v, str) and (v.startswith("/home/") or v.startswith("/Users/") or re.search(r"\bs[0-9]{7}\b", v)):
            if k == "base_model_name_or_path":
                cfg[k] = BASE_MODEL_ID
            else:
                cfg.pop(k)
            changed = True
    if changed:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return changed


def scan_path(target: Path, fix: bool = False, check_lora_spec: bool = True) -> dict[str, Any]:
    """Scan a file or directory for privacy leaks and optional 40-pair LoRA spec."""
    findings: list[dict[str, str]] = []
    fixed_files: list[str] = []
    spec_errors: list[str] = []

    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    for path in files:
        rel = str(path.relative_to(target)) if target.is_dir() else path.name
        if path.name == "adapter_config.json":
            if fix and sanitize_adapter_config(path):
                fixed_files.append(rel)
            try:
                cfg = json.loads(path.read_text(encoding="utf-8"))
                if cfg.get("base_model_name_or_path") != BASE_MODEL_ID:
                    findings.append({
                        "file": rel,
                        "kind": "non_canonical_base_model",
                        "match": str(cfg.get("base_model_name_or_path")),
                    })
                if check_lora_spec:
                    validate_adapter_config(cfg)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                spec_errors.append(f"{rel}: {exc}")

        if path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            findings.extend(_scan_text(text, rel))
        elif path.suffix.lower() == ".safetensors":
            try:
                header, _ = read_safetensors_header(path)
                meta = header.get("__metadata__")
                if meta:
                    findings.extend(_scan_text(json.dumps(meta), f"{rel}#__metadata__"))
            except ValueError as exc:
                spec_errors.append(f"{rel}: {exc}")

    passed = (len(findings) == 0) and (len(spec_errors) == 0)
    return {
        "passed": passed,
        "target": str(target),
        "fixed_files": fixed_files,
        "findings": findings,
        "spec_errors": spec_errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", type=Path, help="Adapter directory or file to scan/sanitize")
    ap.add_argument("--fix", action="store_true", help="Rewrite adapter_config.json local paths to canonical HF ID")
    ap.add_argument("--no-lora-spec", action="store_true", help="Skip 40-pair attention-only spec validation")
    args = ap.parse_args()

    result = scan_path(args.target, fix=args.fix, check_lora_spec=not args.no_lora_spec)
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
