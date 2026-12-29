#!/usr/bin/env python3
"""Check benchmark and frozen CLI spellings against the native argument parser."""

import argparse
import ast
import re
import shlex
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FLAG = r"--[a-z][a-z0-9-]*"
CONTRACT_TOKEN = rf"(?:{FLAG}|[a-z][a-z0-9-]*)"
# Preserve option literals, but mask comments and the text of other strings.
CPP_TEXT = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"')
CLI_COMPARISON = re.compile(
    rf'\b(a|arg|command|cmd)\s*(==|!=)\s*"({CONTRACT_TOKEN})"'
)


def code_only(source):
    def mask(match):
        token = match[0]
        if token.startswith('"') and re.fullmatch(CONTRACT_TOKEN, token[1:-1]):
            return token
        return "".join("\n" if char == "\n" else " " for char in token)

    return CPP_TEXT.sub(mask, source)


def function_body(source, name):
    # These entry points end with an unindented brace in the project's C++ style.
    match = re.search(rf"\b{name}\s*\([^;{{}}]*\)\s*\{{(.*?)^\}}",
                      source, re.MULTILINE | re.DOTALL)
    if not match:
        raise ValueError(f"cannot locate C++ parser function {name}")
    return match[1]


def parse_native(cli_args, main, setup):
    cli_args, main, setup = map(code_only, (cli_args, main, setup))
    parser = function_body(cli_args, "parse_cli_args")
    validation = function_body(cli_args, "validate_cli_command")
    # Ignore help text and arity tables, which can retain a removed spelling.
    comparisons = CLI_COMPARISON.findall(parser + "\n" + validation + "\n" + main)
    verbs = {word for lhs, _, word in comparisons if lhs in {"cmd", "command"}
             and not word.startswith("--")}
    root_flags = {word for lhs, op, word in comparisons if lhs == "command" and op == "=="
                  and word.startswith("--")}
    flags = {word for lhs, op, word in comparisons if lhs in {"a", "arg"} and op == "=="
             and word.startswith("--")}
    # main delegates setup to its own parser. Within it, arg is the dispatch
    # operand and a is also used in arity/known-flag tables.
    setup_parser = function_body(setup, "run_setup_cli_with_streams")
    setup_flags = {word for lhs, op, word in CLI_COMPARISON.findall(setup_parser)
                   if lhs == "arg" and op == "==" and word.startswith("--")}
    return verbs, root_flags, flags, setup_flags


class BenchFlags(ast.NodeVisitor):
    def __init__(self):
        self.flags = set()

    def visit_FunctionDef(self, node):
        if node.name != "self_test":
            self.generic_visit(node)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            # The harness has its own options. Only its --flags default is
            # forwarded to Extensa.
            if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value == "--flags":
                for keyword in node.keywords:
                    if keyword.arg == "default" and isinstance(keyword.value, ast.Constant):
                        self.flags.update(token for token in shlex.split(keyword.value.value)
                                          if re.fullmatch(FLAG, token))
        else:
            self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and re.fullmatch(FLAG, node.value):
            self.flags.add(node.value)


def parse_frozen(doc):
    section = re.search(r"^### CLI[^\S\n]*\n(.*?)(?=^#{1,3} |\Z)", doc, re.MULTILINE | re.DOTALL)
    if not section:
        raise ValueError("docs/STABILITY.md is missing its frozen CLI section")
    frozen = {}
    for form, options in re.findall(r"^\|\s*((?:`[^`\n]+`(?:,\s*)?)+)\s*\|([^\n]*)",
                                    section[1], re.MULTILINE):
        for verb in re.findall(r"`([^\s`]+)[^`]*`", form):
            frozen[verb] = {flag for code in re.findall(r"`([^`]+)`", options)
                            for flag in re.findall(FLAG, code)}
    if not frozen:
        raise ValueError("docs/STABILITY.md is missing its frozen CLI table rows")
    return frozen


def check(cli_args, main, setup, bench, stability):
    verbs, root_flags, flags, setup_flags = parse_native(cli_args, main, setup)
    benchmark = BenchFlags()
    benchmark.visit(ast.parse(bench, filename="tools/bench_suite.py"))
    frozen = parse_frozen(stability)
    errors = [f"tools/bench_suite.py invokes unknown Extensa flag {flag}"
              for flag in sorted(benchmark.flags - flags - root_flags)]
    for verb, options in sorted(frozen.items()):
        if verb.startswith("--"):
            if verb not in root_flags:
                errors.append(f"docs/STABILITY.md freezes unknown top-level flag {verb}")
        elif verb not in verbs:
            errors.append(f"docs/STABILITY.md freezes unknown verb {verb}")
        known_flags = setup_flags if verb == "setup" else flags
        errors.extend(f"docs/STABILITY.md freezes unknown flag {flag} for {verb}"
                      for flag in sorted(options - known_flags))
    return errors, len(benchmark.flags), len(frozen)


def self_test():
    cli = '''
int parse_cli_args() {
    if (command == "--help" || command == "setup") {}
    if (a == "--ctx") {}
    // if (a == "--removed") {}
}
int validate_cli_command() {
    if (opts.cmd != "generate") {}
}
bool cli_flag_takes_value() { return a == "--removed"; }
'''
    main = 'int main() { if (arg == "--extra") {} }'
    setup = '''
int run_setup_cli_with_streams() {
    if (arg == "--list") {}
    auto known = [](auto a) { return a == "--removed"; };
}
'''
    bench = '''
parser.add_argument("--self-test")
parser.add_argument("--flags", default="--ctx 256")
subprocess.run([binary, "generate", model, "--extra"])
def self_test():
    assert "--test-only" in cmd
'''
    doc = r'''
### CLI
| Verb | Frozen flags |
|---|---|
| `generate <model_dir>` | `--ctx N\|auto` |
| `setup` | `--list` |
| `--help` | |
### HTTP API
| `serve` | `--unrelated` |
'''
    assert check(cli, main, setup, bench, doc) == ([], 2, 3)
    bad_doc = doc.replace("`--list`", "`--ctx`, `--removed`").replace(
        "`generate <model_dir>`", "`train <model_dir>`").replace("`--help`", "`--version`")
    errors, _, _ = check(cli, main, setup, bench.replace('"--extra"', '"--removed"'), bad_doc)
    assert errors == [
        "tools/bench_suite.py invokes unknown Extensa flag --removed",
        "docs/STABILITY.md freezes unknown top-level flag --version",
        "docs/STABILITY.md freezes unknown flag --ctx for setup",
        "docs/STABILITY.md freezes unknown flag --removed for setup",
        "docs/STABILITY.md freezes unknown verb train",
    ], errors
    print("PASS: check_cli_parity self-test (valid contract, unknown benchmark flag, frozen verbs and flags)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0

    paths = ("src/cli_args.cpp", "src/main.cpp", "src/core/setup/agent_setup.cpp",
             "tools/bench_suite.py", "docs/STABILITY.md")
    try:
        errors, count, forms = check(*(ROOT.joinpath(path).read_text(encoding="utf-8") for path in paths))
    except (OSError, SyntaxError, ValueError) as exc:
        errors = [str(exc)]
    if errors:
        for error in errors:
            print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(f"PASS: CLI parity ({count} benchmark flags, {forms} frozen CLI forms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
