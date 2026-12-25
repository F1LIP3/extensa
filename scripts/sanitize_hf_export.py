#!/usr/bin/env python3
"""Check an HF export before publication. Never print matched values."""
import argparse
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys
import tempfile

PUBLIC_BASE = "Qwen/Qwen4-35B-A3B"
PRIVATE = re.compile(
    r"[/\\](?:home|users)[/\\]|\bs\d{7}\b"
    r"|\b[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.(?:internal|local|lan|cluster)\b"
    r"|[\w.+%-]{1,64}@[\w.-]+\.[a-z]{2,}"
    r"|(?:hf_|gh[pousr]_|github_pat_|sk-)[\w-]{6,}"
    r"|\bbearer\s+\S+|\b(?:access[_-]?token|api[_-]?key|password|token)[\"']?\s*[:=]\s*[\"']?[\w.-]{6,}",
    re.IGNORECASE,
)


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def check_file(path, clean):
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        return PRIVATE.search(path.read_text(encoding="utf-8"))
    if suffix == ".safetensors":
        with path.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("invalid safetensors header size")
            raw = f.read(size)
            if len(raw) != size:
                raise ValueError("truncated header")
    elif suffix == ".json":
        raw = path.read_bytes()
    else:
        return False

    obj = json.loads(raw, object_pairs_hook=unique_object)
    if suffix == ".safetensors" and not isinstance(obj, dict):
        raise ValueError("invalid header")
    base = obj.get("base_model_name_or_path") if isinstance(obj, dict) else None
    absolute = isinstance(base, str) and (base.startswith("/") or PureWindowsPath(base).is_absolute())
    if absolute and clean and suffix == ".json":
        obj["base_model_name_or_path"] = PUBLIC_BASE
        tmp = tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False)
        try:
            with tmp:
                json.dump(obj, tmp, indent=2, ensure_ascii=False)
                tmp.write("\n")
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        absolute = False
    # Decode JSON escapes before checking both keys and values.
    return absolute or PRIVATE.search(json.dumps(obj, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--clean", action="store_true",
                        help=f"Replace absolute JSON base_model_name_or_path values with {PUBLIC_BASE}")
    args = parser.parse_args()
    root = args.directory
    if not root.is_dir():
        parser.error("expected an export directory")

    def fail(error):
        raise error

    failed = False
    try:
        for folder, dirs, files in os.walk(root, onerror=fail):
            for name in dirs + files:
                path = Path(folder) / name
                relative = str(path.relative_to(root))
                unsafe = path.is_symlink() or PRIVATE.search(relative)
                label = "[redacted]" if unsafe else relative
                try:
                    if unsafe or (name not in dirs and check_file(path, args.clean)):
                        print(f"{label}: private data or unsafe path", file=sys.stderr)
                        failed = True
                except (OSError, ValueError, RecursionError):
                    print(f"{label}: cannot safely read export metadata", file=sys.stderr)
                    failed = True
    except OSError:
        parser.error("cannot traverse export directory")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
