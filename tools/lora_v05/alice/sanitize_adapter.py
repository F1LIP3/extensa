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

from common import (  # noqa: E402
    BASE_MODEL_ID,
    assert_attention_only_40_pairs,
    read_safetensors_header,
    validate_adapter_config,
)

TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".md", ".yaml", ".yml", ".txt"})

_SEP = r"(?:\\\\|\\|/)"  # one or two backslashes (raw or JSON-escaped) or a forward slash

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unix_home_path", re.compile(r"/home/[^\s\"'`,;)]+")),
    ("root_home_path", re.compile(r"/root/[^\s\"'`,;)]+")),
    ("macos_users_path", re.compile(r"/Users/[^\s\"'`,;)]+")),
    ("windows_users_path", re.compile(r"[A-Za-z]:" + _SEP + r"Users" + _SEP + r"[^\s\"'`,;)]+")),
    ("cluster_user_path", re.compile(r"/(?:data|data1|scratch|zfsstore|home1|gpfs|lustre)/[A-Za-z0-9._-]+/")),
    ("workstation_path", re.compile(r"/(?:srv|mnt|tmp)/[A-Za-z0-9._-]+/")),
    ("alice_user_id", re.compile(r"\bs[0-9]{7}\b")),
    ("email_address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("openai_token", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
)


def _iter_json_strings(obj: Any):
    """Yield every decoded string (keys and values) inside a parsed JSON value."""
    if isinstance(obj, str):
        yield obj
        # Metadata values are often JSON serialised again; decode one more level.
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


def _scan_text(text: str, label: str) -> list[dict[str, str]]:
    """Return findings with the rule and relative location only; matched values are never emitted."""
    findings: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for kind, pat in LEAK_PATTERNS:
        for _match in pat.finditer(text):
            key = (label, kind)
            if key in seen:
                continue
            seen.add(key)
            findings.append({"file": label, "kind": kind})
    return findings


def _scan_strings(strings, label: str) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for text in strings:
        for f in _scan_text(text, label):
            key = (f["file"], f["kind"])
            if key not in seen:
                seen.add(key)
                out.append(f)
    return out


def sanitize_adapter_config(cfg_path: Path) -> bool:
    """Pin base_model_name_or_path to canonical HF repo ID; strip local paths."""
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    changed = False
    if cfg.get("base_model_name_or_path") != BASE_MODEL_ID:
        cfg["base_model_name_or_path"] = BASE_MODEL_ID
        changed = True
    for k in list(cfg.keys()):
        v = cfg[k]
        if isinstance(v, str) and _scan_text(v, k):
            if k == "base_model_name_or_path":
                cfg[k] = BASE_MODEL_ID
            else:
                cfg.pop(k)
            changed = True
    if changed:
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return changed


def scan_path(target: Path, fix: bool = False, check_lora_spec: bool = True) -> dict[str, Any]:
    """Scan a file or directory for privacy leaks and optional 40-pair LoRA spec.

    Output carries relative labels and rule names only, never matched values or absolute paths.
    """
    findings: list[dict[str, str]] = []
    fixed_files: list[str] = []
    spec_errors: list[str] = []

    if not target.exists():
        return {"passed": False, "target": target.name, "fixed_files": [], "findings": [],
                "spec_errors": ["export target does not exist"], "scanned_files": 0}
    files = [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
    if not files:
        spec_errors.append("export target holds no files")
    if target.is_dir() and check_lora_spec:
        for required in ("adapter_config.json", "adapter_model.safetensors"):
            if not (target / required).is_file():
                spec_errors.append(f"missing {required}")
    for path in files:
        rel = path.relative_to(target).as_posix() if target.is_dir() else path.name
        if path.name == "adapter_config.json":
            if fix and sanitize_adapter_config(path):
                fixed_files.append(rel)
            try:
                cfg = json.loads(path.read_text(encoding="utf-8"))
                if cfg.get("base_model_name_or_path") != BASE_MODEL_ID:
                    findings.append({"file": rel, "kind": "non_canonical_base_model"})
                if check_lora_spec:
                    validate_adapter_config(cfg)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                spec_errors.append(f"{rel}: {type(exc).__name__}")

        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            strings = [text]
            if suffix == ".json":
                try:
                    strings.extend(_iter_json_strings(json.loads(text)))
                except ValueError:
                    pass
            elif suffix == ".jsonl":
                for line in text.splitlines():
                    try:
                        strings.extend(_iter_json_strings(json.loads(line)))
                    except ValueError:
                        continue
            findings.extend(_scan_strings(strings, rel))
        elif suffix == ".safetensors":
            try:
                header, _ = read_safetensors_header(path)
                meta = header.pop("__metadata__", None)
                if meta:
                    findings.extend(_scan_strings(list(_iter_json_strings(meta)), f"{rel}#__metadata__"))
                findings.extend(_scan_strings(list(header.keys()), f"{rel}#tensor_names"))
                if not header:
                    spec_errors.append(f"{rel}: holds no tensors")
                elif check_lora_spec and path.name == "adapter_model.safetensors":
                    try:
                        assert_attention_only_40_pairs(list(header.keys()), require_ab=True)
                    except ValueError as exc:
                        spec_errors.append(f"{rel}: {exc}")
            except ValueError as exc:
                spec_errors.append(f"{rel}: {type(exc).__name__}")

    passed = (len(findings) == 0) and (len(spec_errors) == 0)
    return {
        "passed": passed,
        "target": target.name,
        "fixed_files": fixed_files,
        "findings": findings,
        "spec_errors": spec_errors,
        "scanned_files": len(files),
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
