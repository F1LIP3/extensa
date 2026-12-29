#!/usr/bin/env python3
"""Reject new sprint names and test includes of private source headers."""

import argparse
import re
import sys
import tempfile
import tokenize
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "include", "tests")
CPP_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".inl",
                ".ipp", ".comp", ".glsl"}
SPRINT = r"(?:[wp]\d+|(?:phase|sprint|wave)[_-]?\d+)"
SPRINT_FILE = re.compile(rf"(?:^|[_-]){SPRINT}(?=[_-]|$)|[_-]v\d+$", re.IGNORECASE)
SPRINT_SYMBOL = re.compile(rf"(?:^|_){SPRINT}(?=_)", re.IGNORECASE)
SPRINT_TEST_SUFFIX = re.compile(rf"_{SPRINT}$", re.IGNORECASE)
CPP_TOKEN = re.compile(
    r'R"(?P<delimiter>[^\s()\\]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|(?<!\w)\'(?:\\.|[^\'\\\n])*\''
)
REACH_IN = re.compile(r'^[^\S\n]*#[^\S\n]*include[^\S\n]*["<]'
                      r'((?:\./)*(?:\.\./(?:\./)*)+src/[^">\n]+)[">]', re.MULTILINE)
FUNCTION_NAME = re.compile(r"\b([A-Za-z_]\w*)(?=\s*\()")
TEST_NAME = re.compile(r"\b(test_\w+)\b", re.IGNORECASE)

# The remaining legacy paths are production headers.
LEGACY_ALLOWLIST = {
    "files": {
        "include/extensa/models/qwen4_moe/gdn_prefill_v4.cuh",
        "include/extensa/models/qwen4_moe/w5_fusions.hpp",
    },
    "symbols": set(),
    "includes": set(),
}


def mask_cpp(source, keep_strings=False):
    def mask(match):
        token = match[0]
        if keep_strings and token.startswith('"'):
            return token
        return "".join("\n" if char == "\n" else " " for char in token)

    return CPP_TOKEN.sub(mask, source)


def test_symbols(path):
    if path.suffix == ".py":
        with tokenize.open(path) as source:
            tokens = (token for token in tokenize.generate_tokens(source.readline)
                      if token.type not in {tokenize.COMMENT, tokenize.NL})
            previous = None
            for token in tokens:
                if token.type == tokenize.NAME and token.string.startswith("test_"):
                    yield token.string
                if token.string == "(" and previous and previous.type == tokenize.NAME:
                    yield previous.string
                previous = token
    elif path.suffix in CPP_SUFFIXES:
        code = mask_cpp(path.read_text(encoding="utf-8"))
        yield from FUNCTION_NAME.findall(code)
        yield from TEST_NAME.findall(code)


def scan(root):
    found = {"files": set(), "symbols": set(), "includes": Counter()}
    for dirname in SCAN_DIRS:
        base = root / dirname
        if not base.is_dir():
            raise ValueError(f"missing scan directory {base}")
        for path in base.rglob("*"):
            if not path.is_file() or "__pycache__" in path.relative_to(base).parts:
                continue
            rel = path.relative_to(root).as_posix()
            if SPRINT_FILE.search(path.stem):
                found["files"].add(rel)
            if dirname != "tests":
                continue
            for name in test_symbols(path):
                if SPRINT_SYMBOL.search(name) or (
                    name.lower().startswith("test_") and SPRINT_TEST_SUFFIX.search(name)
                ):
                    found["symbols"].add((rel, name))
            if path.suffix in CPP_SUFFIXES:
                source = path.read_text(encoding="utf-8")
                # Splicing happens before C++ preprocessing, including in directives.
                source = source.replace("\\\n", "")
                for header in REACH_IN.findall(mask_cpp(source, keep_strings=True)):
                    found["includes"][rel, header] += 1
    return found


def violations(found, allowlist):
    errors = [f"{path}: sprint-named file" for path in sorted(found["files"] - allowlist["files"])]
    errors.extend(f"{path}: sprint-named test symbol {name}"
                  for path, name in sorted(found["symbols"]) if name not in allowlist["symbols"])
    errors.extend(f"{path}: private source include {header}"
                  for (path, header), count in sorted(found["includes"].items())
                  if count > 1 or (path, header) not in allowlist["includes"])
    return errors


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for dirname in SCAN_DIRS:
            (root / dirname).mkdir()
        legacy = root / "tests/test_w2_legacy.cpp"
        legacy.write_text('#include "../src/legacy.hpp"\nvoid test_w2_legacy() {}\n', encoding="utf-8")
        allowed = {
            "files": {"tests/test_w2_legacy.cpp"},
            "symbols": {"test_w2_legacy"},
            "includes": {("tests/test_w2_legacy.cpp", "../src/legacy.hpp")},
        }
        assert not violations(scan(root), allowed)
        with legacy.open("a", encoding="utf-8") as source:
            source.write('#include "../src/legacy.hpp"\n')
        assert violations(scan(root), allowed) == ["tests/test_w2_legacy.cpp: private source include ../src/legacy.hpp"]
        legacy.unlink()
        legitimate = root / "tests/test_protocol.cpp"
        legitimate.write_text(
            '// void test_w100_comment() {}\n/* #include "../src/comment.hpp" */\n'
            'const char* example = R"(void test_p1_example() {})";\n'
            '#include "extensa/core/runtime_config.hpp"\nvoid test_protocol() {}\n', encoding="utf-8"
        )
        assert not violations(scan(root), allowed), "stale entries and source examples must be harmless"
        (root / "include/w100_extension.hpp").touch()
        (root / "src/phase-6-build.cpp").touch()
        with legitimate.open("a", encoding="utf-8") as source:
            source.write('void test_p1_new() {}\nvoid run_wave12_tuning() {}\n'
                         '# include /* private */ <../src/legacy.hpp>\n')
        assert violations(scan(root), allowed) == [
            "include/w100_extension.hpp: sprint-named file",
            "src/phase-6-build.cpp: sprint-named file",
            "tests/test_protocol.cpp: sprint-named test symbol run_wave12_tuning",
            "tests/test_protocol.cpp: sprint-named test symbol test_p1_new",
            "tests/test_protocol.cpp: private source include ../src/legacy.hpp",
        ]
    print("PASS: check_hygiene self-test (legacy entries, stale entries and new violations)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0

    try:
        found = scan(ROOT)
        errors = violations(found, LEGACY_ALLOWLIST)
    except (OSError, ValueError, SyntaxError, tokenize.TokenError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    symbols = {name for _, name in found["symbols"]}
    print(f"PASS: hygiene ({len(found['files'])} legacy files, {len(symbols)} legacy test symbols, "
          f"{len(found['includes'])} legacy test includes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
