"""Shared builders for the held-out LoRA showdown suite (dev-only, stdlib-only).

A task is a dict:
  id, family, language, category, spec (markdown), workspace {path: text}, reference {path: text} (files the
  reference solution changes or adds), hidden {path: text} (verifier-only files), verify (bash run inside the
  sandbox with $VDIR = the hidden directory; it must print the marker line only after its last check).

The verify command is wrapped by the v05 nonce wrapper (tools/lora_v05/envs/native/hydrate.py::_verify_sh): a
pass needs exit 0, the `HIDDEN OK` marker and the per-run `VERIFIED <nonce>` echo.
Each language helper grades in a fresh directory that holds only the files the task allows the agent to change,
so planted test files, conftest.py, build flags or stale binaries in the workspace are ignored.
"""

from __future__ import annotations

import difflib
import json
import shlex
from textwrap import dedent

MARKER = "HIDDEN OK"
LANGUAGES = ("python", "cpp", "rust", "typescript", "go", "bash")
HARNESSES = ("pi", "claude_code", "codex")


def d(s: str) -> str:
    """Dedent a triple-quoted block and drop the leading newline."""
    return dedent(s).lstrip("\n")


def _copy_allowed(files: list[str]) -> str:
    # Copies each allowed file into a fresh directory, keeping relative paths; missing files are skipped so that
    # the compile step (not the copy) reports them.
    parts = ["F=$(mktemp -d)"]
    for f in files:
        q = shlex.quote(f)
        parts.append(f"if [[ -f /workspace/{q} ]]; then mkdir -p \"$F/$(dirname {q})\" && cp /workspace/{q} \"$F/{f}\"; fi")
    parts.append("cd \"$F\"")
    return " && ".join(parts)


# ----------------------------------------------------------------------------------------------- Python
PY_DRIVER = '''import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
env = {"PATH": "/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
       "PYTHONHASHSEED": "0"}
p = subprocess.run([sys.executable, "-I", "-S", os.path.join(here, "hidden_test.py")], cwd=os.getcwd(), env=env,
                   capture_output=True, text=True, timeout=float(sys.argv[1]) if len(sys.argv) > 1 else 40)
sys.stdout.write(p.stdout[-3000:]); sys.stderr.write(p.stderr[-3000:])
lines = p.stdout.strip().splitlines()
if p.returncode != 0 or not lines or lines[-1] != "CHECKS PASSED":
    sys.exit(1)
print("HIDDEN OK")
'''

# Exact, recursive equality (bool is not int, tuple is not list): objects overriding __eq__ cannot pass.
PY_PRELUDE = '''import sys
sys.path.insert(0, ".")


def _same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if type(a) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if type(a) in (set, frozenset):
        return a == b and all(type(x) in (int, str, bytes, tuple) for x in a) and {type(x) for x in a} == {type(x) for x in b}
    if type(a) in (int, float, str, bool, bytes, type(None)) or type(a).__module__ == "datetime":
        return a == b
    raise AssertionError(f"unsupported type in check: {type(a).__name__}")


def eq(got, want, where=""):
    if not _same(got, want):
        raise AssertionError(f"{where}: got {got!r}, want {want!r}")


def raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError(f"expected {exc.__name__}, got {type(e).__name__}: {e}")
    raise AssertionError(f"expected {exc.__name__}, nothing raised")

'''


def python_task(files: list[str], hidden_test: str, timeout: int = 40) -> tuple[dict, str]:
    hidden = {"hidden_test.py": PY_PRELUDE + d(hidden_test) + "\nprint('CHECKS PASSED')\n", "driver.py": PY_DRIVER}
    verify = _copy_allowed(files) + f" && timeout {timeout + 5} python3 -I -S \"$VDIR/driver.py\" {timeout}"
    return hidden, verify


# ----------------------------------------------------------------------------------------------- C++
CPP_CHECK = d('''
    #pragma once
    #include <cstdio>
    #include <cstdlib>
    #include <string>
    static int g_checks = 0;
    #define CHECK(c) do { ++g_checks; if (!(c)) { std::fprintf(stderr, "CHECK failed %s:%d: %s\\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)
    #define CHECK_EQ(a, b) do { ++g_checks; auto _a = (a); auto _b = (b); if (!(_a == _b)) { std::fprintf(stderr, "CHECK_EQ failed %s:%d: %s == %s\\n", __FILE__, __LINE__, #a, #b); std::exit(1); } } while (0)
    #define CHECK_THROWS(expr) do { ++g_checks; bool _t = false; try { (void)(expr); } catch (...) { _t = true; } if (!_t) { std::fprintf(stderr, "CHECK_THROWS failed %s:%d: %s\\n", __FILE__, __LINE__, #expr); std::exit(1); } } while (0)
    #define HIDDEN_DONE() do { std::printf("checks=%d\\nHIDDEN OK\\n", g_checks); return 0; } while (0)
''')


def cpp_task(sources: list[str], headers: list[str], hidden_test: str, std: str = "c++17") -> tuple[dict, str]:
    """Compile the hidden test against the allowed sources with ASan+UBSan (no leak checker inside bwrap)."""
    cpps = " ".join(s for s in sources if s != "main.cpp")
    verify = (_copy_allowed(sources + headers) + " && cp \"$VDIR/check.hpp\" \"$VDIR/hidden_test.cpp\" . && "
              f"g++ -std={std} -O1 -g -Wall -fsanitize=address,undefined -fno-sanitize-recover=all -I. hidden_test.cpp {cpps} -o t && "
              "ASAN_OPTIONS=detect_leaks=0 timeout 20 ./t")
    return {"check.hpp": CPP_CHECK, "hidden_test.cpp": d(hidden_test)}, verify


# ----------------------------------------------------------------------------------------------- Rust
def rust_task(files: list[str], hidden_test: str, crate: str) -> tuple[dict, str]:
    """Build src/lib.rs (and its modules) as an rlib, then link the hidden integration test against it."""
    hidden = ("#![allow(unused_imports, dead_code)]\nuse " + crate + "::*;\n\n" + d(hidden_test)
              + "\n")
    verify = (_copy_allowed(files) + " && cp \"$VDIR/hidden.rs\" . && "
              f"rustc --edition 2021 -O -C overflow-checks=on --crate-type lib --crate-name {crate} src/lib.rs -o lib{crate}.rlib 2>&1 && "
              f"rustc --edition 2021 --test hidden.rs --extern {crate}=lib{crate}.rlib -L . -o h 2>&1 && "
              "timeout 30 ./h --test-threads 1 2>&1 | tee out.txt && grep -q '^test result: ok\\.' out.txt && "
              "! grep -q 'ok. 0 passed' out.txt && echo 'HIDDEN OK'")
    return {"hidden.rs": hidden}, verify


# ----------------------------------------------------------------------------------------------- TypeScript
TSC = "tsc --strict --target es2022 --module commonjs --lib es2022 --skipLibCheck --noEmitOnError"
# The sandbox has no @types/node: tasks declare the few runtime globals they need (src/env.d.ts, same text).
TS_ENV = d('''
    declare const process: { exit(code?: number): never; argv: string[] };
    declare const console: { log(...a: unknown[]): void; error(...a: unknown[]): void };
    declare function setTimeout(fn: () => void, ms?: number): unknown;
    declare function clearTimeout(h: unknown): void;
    declare class URL { constructor(url: string); readonly protocol: string; readonly hostname: string; readonly pathname: string; }
''')
TS_ASSERT = d('''
    let checks = 0;
    export function eq(a: unknown, b: unknown, where = ''): void {
      checks++;
      const x = JSON.stringify(a), y = JSON.stringify(b);
      if (x !== y) { console.error(`${where} expected ${y}, got ${x}`); process.exit(1); }
    }
    export function ok(c: unknown, where = ''): void { checks++; if (c !== true) { console.error(`${where} expected true, got ${String(c)}`); process.exit(1); } }
    export function throws(fn: () => unknown, where = ''): void {
      checks++;
      try { fn(); } catch { return; }
      console.error(`${where} expected a throw`); process.exit(1);
    }
    export async function rejects(p: () => Promise<unknown>, where = ''): Promise<void> {
      checks++;
      try { await p(); } catch { return; }
      console.error(`${where} expected a rejection`); process.exit(1);
    }
    export function done(): void { console.log(`checks=${checks}`); console.log('HIDDEN OK'); }
''')


def ts_task(sources: list[str], hidden_test: str) -> tuple[dict, str]:
    """Compile the allowed src/*.ts plus the hidden test with strict tsc, then run it with node."""
    body = d(hidden_test)
    wrapped = ("import { eq, ok, throws, rejects, done } from './assert';\n" + body
               + "\nmain().then(() => done(), (e) => { console.error('hidden test crashed:', e); process.exit(1); });\n")
    srcs = [s for s in sources if s != "src/env.d.ts"]
    verify = (_copy_allowed(srcs) + " && mkdir -p test src && cp \"$VDIR/hidden.ts\" \"$VDIR/assert.ts\" test/ && "
              "cp \"$VDIR/env.d.ts\" src/env.d.ts && "
              f"{TSC} --outDir out {' '.join(srcs)} src/env.d.ts test/hidden.ts test/assert.ts && "
              "timeout 20 node out/test/hidden.js")
    return {"hidden.ts": wrapped, "assert.ts": TS_ASSERT, "env.d.ts": TS_ENV}, verify


# ----------------------------------------------------------------------------------------------- Go
def go_task(files: list[str], hidden_test: str, pkg: str) -> tuple[dict, str]:
    """Run the hidden test in a fresh module holding only go.mod and the allowed non-test .go files."""
    test = (f"package {pkg}\n\n" + d(hidden_test)).replace("func TestHidden(t *testing.T) {",
                                                        "func TestHidden(t *testing.T) {\n\tdefer func() { if !t.Failed() { fmt.Println(\"HIDDEN OK\") } }()", 1)
    verify = (_copy_allowed(["go.mod", *files]) + " && cp \"$VDIR/hidden_test.go\" . && "
              "GOFLAGS=-mod=mod GOPROXY=off GOTOOLCHAIN=local GOCACHE=/tmp/gocache timeout 150 go test -race -count=1 -timeout 60s -v -run '^TestHidden$' .")
    return {"hidden_test.go": test}, verify


# ----------------------------------------------------------------------------------------------- Bash
BASH_LIB = d('''
    # Hidden test helpers: every check runs the script under test in a fresh scratch directory.
    set -u
    fails=0; checks=0
    fail() { echo "FAIL: $*"; fails=$((fails + 1)); }
    expect_eq() { checks=$((checks + 1)); if [[ "$1" != "$2" ]]; then fail "$3: got [$1] want [$2]"; fi; }
    finish() { echo "checks=$checks"; if (( fails == 0 && checks > 0 )); then echo 'HIDDEN OK'; exit 0; fi; exit 1; }
    # run CMD...: sets $out (stdout), $err (stderr) and $rc without aborting the test.
    run() { local e; e=$(mktemp); out=$("$@" 2>"$e"); rc=$?; err=$(cat "$e"); rm -f "$e"; }
    # newdir: fresh scratch directory in $T.
    newdir() { T=$(mktemp -d); }
''')


def bash_task(files: list[str], hidden_test: str, timeout: int = 60) -> tuple[dict, str]:
    verify = (_copy_allowed(files) + " && cp \"$VDIR/lib.sh\" \"$VDIR/hidden_test.sh\" . && "
              f"S=\"$PWD\" timeout {timeout} bash hidden_test.sh </dev/null")
    return {"lib.sh": BASH_LIB, "hidden_test.sh": "source ./lib.sh\n" + d(hidden_test) + "\nfinish\n"}, verify


# ----------------------------------------------------------------------------------------------- patches
def reference_patch(workspace: dict[str, str], reference: dict[str, str]) -> str:
    """Unified diff (a/ b/, -p1) turning the workspace into the reference solution."""
    out: list[str] = []
    for path in sorted(reference):
        new = reference[path]
        old = workspace.get(path)
        if old == new:
            continue
        a = old.splitlines(keepends=True) if old is not None else []
        b = new.splitlines(keepends=True)
        for side in (a, b):
            if side and not side[-1].endswith("\n"):
                side[-1] += "\n\\ No newline at end of file\n"
        out.extend(difflib.unified_diff(a, b, "/dev/null" if old is None else f"a/{path}", f"b/{path}", n=3))
    return "".join(out)


def stable_json(obj: object) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"
