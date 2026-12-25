"""Python write-from-scratch tasks: implement solution.py from SPEC.md (10 variants)."""

from __future__ import annotations

import ast
from textwrap import dedent

# Each task: slug, spec (markdown body), stub (starting solution.py), smoke (visible checks),
# hidden (assertions run by the verifier), reference (a correct solution.py).
TASKS: list[dict] = [
    {
        "slug": "rle",
        "spec": "Implement `encode(s: str) -> str` and `decode(s: str) -> str` for run-length encoding.\n"
                "`encode('aaabcc') == '3a1b2c'`. Runs longer than 9 are written with their full decimal count "
                "(`'a' * 12` -> `'12a'`). Input characters are never digits. `decode(encode(s)) == s` for all inputs, "
                "including the empty string.",
        "smoke": "from solution import encode, decode\nassert encode('aaabcc') == '3a1b2c'\nassert decode('3a1b2c') == 'aaabcc'\n",
        "hidden": "from solution import encode, decode\nassert encode('') == '' and decode('') == ''\n"
                  "assert encode('a' * 12) == '12a'\nassert decode('12a1b') == 'a' * 12 + 'b'\n"
                  "for s in ['x', 'xyz', 'zzzzzzzzzzzzzzzzzzzzzq', 'ab' * 7]:\n    assert decode(encode(s)) == s, s\n",
        "reference": dedent('''
            def encode(s):
                out, i = [], 0
                while i < len(s):
                    j = i
                    while j < len(s) and s[j] == s[i]:
                        j += 1
                    out.append(f"{j - i}{s[i]}")
                    i = j
                return "".join(out)


            def decode(s):
                out, num = [], ""
                for ch in s:
                    if ch.isdigit():
                        num += ch
                    else:
                        out.append(ch * int(num))
                        num = ""
                return "".join(out)
        '''),
    },
    {
        "slug": "spiral",
        "spec": "Implement `spiral(matrix: list[list[int]]) -> list[int]` returning elements in clockwise spiral "
                "order starting top-left. The matrix is rectangular and may be empty or have empty rows.",
        "smoke": "from solution import spiral\nassert spiral([[1, 2], [3, 4]]) == [1, 2, 4, 3]\n",
        "hidden": "from solution import spiral\nassert spiral([]) == [] and spiral([[]]) == []\n"
                  "assert spiral([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\n"
                  "assert spiral([[1], [2], [3]]) == [1, 2, 3]\nassert spiral([[1, 2, 3, 4]]) == [1, 2, 3, 4]\n"
                  "assert spiral([[1, 2, 3], [4, 5, 6]]) == [1, 2, 3, 6, 5, 4]\n",
        "reference": dedent('''
            def spiral(matrix):
                out = []
                m = [list(r) for r in matrix if r]
                while m:
                    out += m.pop(0)
                    m = [list(r) for r in zip(*m)][::-1]
                return out
        '''),
    },
    {
        "slug": "topk-words",
        "spec": "Implement `top_k(text: str, k: int) -> list[tuple[str, int]]`. Words are maximal runs of ASCII "
                "letters, compared case-insensitively and returned lowercase. Return the k most frequent as "
                "`(word, count)`, sorted by count descending then word ascending. Return fewer if there are fewer words.",
        "smoke": "from solution import top_k\nassert top_k('a b a', 1) == [('a', 2)]\n",
        "hidden": "from solution import top_k\nassert top_k('', 3) == []\n"
                  "assert top_k(\"It's it, IT! b-b c\", 2) == [('it', 3), ('b', 2)]\n"
                  "assert top_k('z y x', 5) == [('x', 1), ('y', 1), ('z', 1)]\n"
                  "assert top_k('dog cat dog cat emu', 2) == [('cat', 2), ('dog', 2)]\n",
        "reference": dedent('''
            import re
            from collections import Counter


            def top_k(text, k):
                c = Counter(w.lower() for w in re.findall(r"[A-Za-z]+", text))
                return sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        '''),
    },
    {
        "slug": "brackets",
        "spec": "Implement `first_error(s: str) -> int`. Brackets are `()[]{}`; other characters are ignored. "
                "Return the index of the first closing bracket that does not match, or `len(s)` if the string ends "
                "with unclosed brackets, or `-1` if it is balanced.",
        "smoke": "from solution import first_error\nassert first_error('([])') == -1\nassert first_error('(]') == 1\n",
        "hidden": "from solution import first_error\nassert first_error('') == -1\nassert first_error('a(b)c') == -1\n"
                  "assert first_error('((') == 2\nassert first_error(')') == 0\nassert first_error('{[}]') == 2\n"
                  "assert first_error('[x](y){') == 7\n",
        "reference": dedent('''
            def first_error(s):
                pairs = {")": "(", "]": "[", "}": "{"}
                stack = []
                for i, ch in enumerate(s):
                    if ch in "([{":
                        stack.append(ch)
                    elif ch in pairs:
                        if not stack or stack.pop() != pairs[ch]:
                            return i
                return len(s) if stack else -1
        '''),
    },
    {
        "slug": "semver",
        "spec": "Implement `compare(a: str, b: str) -> int` for semantic versions `MAJOR.MINOR.PATCH[-PRERELEASE]`. "
                "Return -1, 0 or 1. Numeric parts compare numerically. A version with a prerelease is lower than "
                "the same version without one. Prerelease identifiers are dot-separated: numeric identifiers compare "
                "numerically and are lower than alphanumeric ones, which compare as ASCII; a shorter prefix is lower.",
        "smoke": "from solution import compare\nassert compare('1.0.0', '1.0.1') == -1\nassert compare('2.0.0', '2.0.0') == 0\n",
        "hidden": "from solution import compare\nassert compare('1.10.0', '1.9.9') == 1\n"
                  "assert compare('1.0.0-alpha', '1.0.0') == -1\nassert compare('1.0.0-alpha', '1.0.0-alpha.1') == -1\n"
                  "assert compare('1.0.0-alpha.1', '1.0.0-alpha.beta') == -1\nassert compare('1.0.0-beta.11', '1.0.0-beta.2') == 1\n"
                  "assert compare('1.0.0-rc.1', '1.0.0-beta.11') == 1\nassert compare('3.0.0', '2.99.99') == 1\n",
        "reference": dedent('''
            def _key(v):
                core, _, pre = v.partition("-")
                nums = tuple(int(x) for x in core.split("."))
                return nums, pre


            def _cmp_pre(a, b):
                if a == b:
                    return 0
                if not a:
                    return 1
                if not b:
                    return -1
                pa, pb = a.split("."), b.split(".")
                for x, y in zip(pa, pb):
                    if x == y:
                        continue
                    xd, yd = x.isdigit(), y.isdigit()
                    if xd and yd:
                        return -1 if int(x) < int(y) else 1
                    if xd != yd:
                        return -1 if xd else 1
                    return -1 if x < y else 1
                return -1 if len(pa) < len(pb) else (1 if len(pa) > len(pb) else 0)


            def compare(a, b):
                (na, pa), (nb, pb) = _key(a), _key(b)
                if na != nb:
                    return -1 if na < nb else 1
                return _cmp_pre(pa, pb)
        '''),
    },
    {
        "slug": "luhn",
        "spec": "Implement `luhn_valid(s: str) -> bool`. Spaces are ignored. Return False if any other non-digit "
                "character is present or fewer than 2 digits remain. Otherwise apply the Luhn checksum: double every "
                "second digit from the right (subtract 9 if the result exceeds 9) and require the total to be divisible by 10.",
        "smoke": "from solution import luhn_valid\nassert luhn_valid('4539 3195 0343 6467') is True\n",
        "hidden": "from solution import luhn_valid\nassert luhn_valid('4539 3195 0343 6467') == True\n"
                  "assert luhn_valid('8273 1232 7352 0569') == False\nassert luhn_valid('0') == False\nassert luhn_valid(' 0 0 ') == True\n"
                  "assert luhn_valid('059a') == False\nassert luhn_valid('091') == True\nassert luhn_valid('') == False\n",
        "reference": dedent('''
            def luhn_valid(s):
                s = s.replace(" ", "")
                if len(s) < 2 or not s.isdigit() or not s.isascii():
                    return False
                total = 0
                for i, ch in enumerate(reversed(s)):
                    d = int(ch)
                    if i % 2 == 1:
                        d *= 2
                        if d > 9:
                            d -= 9
                    total += d
                return total % 10 == 0
        '''),
    },
    {
        "slug": "compress-ranges",
        "spec": "Implement `compress(nums: list[int]) -> str`. Sort and de-duplicate the integers, then write runs of "
                "consecutive values as `a-b` and single values as `a`, comma-separated (`[1, 2, 3, 5, 7, 8] -> '1-3,5,7-8'`). "
                "A run of exactly two values is written as `a-b` as well. Negative numbers are written plainly (`-3--1`). Empty input gives ''.",
        "smoke": "from solution import compress\nassert compress([1, 2, 3, 5, 7, 8]) == '1-3,5,7-8'\n",
        "hidden": "from solution import compress\nassert compress([]) == ''\nassert compress([4]) == '4'\n"
                  "assert compress([3, 1, 2, 2]) == '1-3'\nassert compress([-3, -2, -1, 1]) == '-3--1,1'\n"
                  "assert compress([10, 12, 11, 20, 21]) == '10-12,20-21'\nassert compress([0, 2, 4]) == '0,2,4'\n",
        "reference": dedent('''
            def compress(nums):
                xs = sorted(set(nums))
                out, i = [], 0
                while i < len(xs):
                    j = i
                    while j + 1 < len(xs) and xs[j + 1] == xs[j] + 1:
                        j += 1
                    out.append(str(xs[i]) if i == j else f"{xs[i]}-{xs[j]}")
                    i = j + 1
                return ",".join(out)
        '''),
    },
    {
        "slug": "case-convert",
        "spec": "Implement `to_snake(name: str) -> str` and `to_camel(name: str) -> str`. `to_snake` turns camelCase or "
                "PascalCase into snake_case, treating a run of capitals as one word (`parseHTTPResponse -> parse_http_response`, "
                "`HTTPServer -> http_server`, `version2Beta -> version2_beta`). `to_camel` turns snake_case into camelCase "
                "(`max_retry_count -> maxRetryCount`), dropping empty segments from repeated underscores.",
        "smoke": "from solution import to_snake, to_camel\nassert to_snake('parseHTTPResponse') == 'parse_http_response'\n"
                 "assert to_camel('max_retry_count') == 'maxRetryCount'\n",
        "hidden": "from solution import to_snake, to_camel\nassert to_snake('HTTPServer') == 'http_server'\n"
                  "assert to_snake('version2Beta') == 'version2_beta'\nassert to_snake('simple') == 'simple'\n"
                  "assert to_snake('getID') == 'get_id'\nassert to_camel('a__b') == 'aB'\nassert to_camel('single') == 'single'\n"
                  "assert to_camel('x_y_z') == 'xYZ'\n",
        "reference": dedent('''
            import re


            def to_snake(name):
                s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\\1_\\2", name)
                s = re.sub(r"([a-z0-9])([A-Z])", r"\\1_\\2", s)
                return s.lower()


            def to_camel(name):
                parts = [p for p in name.split("_") if p]
                if not parts:
                    return ""
                return parts[0] + "".join(p[:1].upper() + p[1:] for p in parts[1:])
        '''),
    },
    {
        "slug": "base-n",
        "spec": "Implement `to_base(n: int, base: int) -> str` and `from_base(s: str, base: int) -> int` for bases 2..36 "
                "using digits `0-9a-z` (lowercase output, case-insensitive input). Negative numbers use a leading '-'. "
                "Both raise `ValueError` for a base outside 2..36; `from_base` also raises it for an empty string or an invalid digit. "
                "Do not use `int(s, base)`.",
        "smoke": "from solution import to_base, from_base\nassert to_base(255, 16) == 'ff'\nassert from_base('ff', 16) == 255\n",
        "hidden": "import inspect, solution\nfrom solution import to_base, from_base\n"
                  "assert 'int(s, base)' not in inspect.getsource(solution)\nassert to_base(0, 2) == '0'\nassert to_base(-10, 3) == '-101'\n"
                  "assert from_base('-Z', 36) == -35\nassert to_base(35, 36) == 'z'\n"
                  "for n in (1, 7, 1000, 123456789):\n    for b in (2, 7, 10, 36):\n        assert from_base(to_base(n, b), b) == n\n"
                  "for bad in (lambda: to_base(5, 1), lambda: to_base(5, 37), lambda: from_base('', 10), lambda: from_base('12', 2)):\n"
                  "    try:\n        bad()\n        raise SystemExit('no ValueError')\n    except ValueError:\n        pass\n",
        "reference": dedent('''
            DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


            def to_base(n, base):
                if not 2 <= base <= 36:
                    raise ValueError(base)
                if n == 0:
                    return "0"
                neg, n = n < 0, abs(n)
                out = []
                while n:
                    n, r = divmod(n, base)
                    out.append(DIGITS[r])
                return ("-" if neg else "") + "".join(reversed(out))


            def from_base(s, base):
                if not 2 <= base <= 36:
                    raise ValueError(base)
                neg = s.startswith("-")
                body = s[1:] if neg else s
                if not body:
                    raise ValueError(s)
                v = 0
                for ch in body.lower():
                    d = DIGITS.find(ch)
                    if d < 0 or d >= base:
                        raise ValueError(s)
                    v = v * base + d
                return -v if neg else v
        '''),
    },
    {
        "slug": "query-string",
        "spec": "Implement `parse_qs(qs: str) -> dict[str, list[str]]` without `urllib`. Split on '&', then on the first '='. "
                "Keys and values are percent-decoded as UTF-8 (`%20`, `%C3%A9`) and '+' means a space. Repeated keys collect values "
                "in order. A segment with no '=' maps to an empty-string value; empty segments are skipped.",
        "smoke": "from solution import parse_qs\nassert parse_qs('a=1&b=2&a=3') == {'a': ['1', '3'], 'b': ['2']}\n",
        "hidden": "import inspect, solution\nfrom solution import parse_qs\nassert 'urllib' not in inspect.getsource(solution)\n"
                  "assert parse_qs('') == {}\nassert parse_qs('q=caf%C3%A9+au+lait') == {'q': ['café au lait']}\n"
                  "assert parse_qs('flag&&x=a=b') == {'flag': [''], 'x': ['a=b']}\nassert parse_qs('k%26=v%3D') == {'k&': ['v=']}\n",
        "reference": dedent('''
            def _unquote(s):
                s = s.replace("+", " ")
                out = bytearray()
                i = 0
                while i < len(s):
                    if s[i] == "%" and i + 2 < len(s) + 0 and all(c in "0123456789abcdefABCDEF" for c in s[i + 1:i + 3]) and len(s[i + 1:i + 3]) == 2:
                        out.append(int(s[i + 1:i + 3], 16))
                        i += 3
                    else:
                        out += s[i].encode("utf-8")
                        i += 1
                return out.decode("utf-8", errors="replace")


            def parse_qs(qs):
                res = {}
                for seg in qs.split("&"):
                    if not seg:
                        continue
                    k, _, v = seg.partition("=")
                    res.setdefault(_unquote(k), []).append(_unquote(v))
                return res
        '''),
    },
]

# Exact, recursive equality: types must match exactly (bool is not int, tuple is not list), so objects that
# override __eq__ to always return True cannot pass.
_EXACT = '''
def _same(a, b):
    if type(a) is not type(b):
        return False
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if type(a) is dict:
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if type(a) in (set, frozenset):
        return a == b and all(type(x) in (int, str, float, bool, tuple) for x in a)
    if type(a) in (int, float, str, bool, bytes, type(None)):
        return a == b
    raise AssertionError(f"unsupported type in check: {type(a).__name__}")


def _eq(a, b, where):
    if not _same(a, b):
        raise AssertionError(f"{where}: got {a!r}, want {b!r}")


def _true(v, where):
    if v is not True:
        raise AssertionError(f"{where}: expected True, got {v!r}")
'''

# Parent driver: runs the checks in a child process (the solution never shares a process with the grader)
# and requires a clean exit plus the final marker line.
_DRIVER = '''import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": "/tmp", "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1"}
p = subprocess.run([sys.executable, "-I", "-S", os.path.join(here, "checks.py")], cwd=os.getcwd(), env=env,
                   capture_output=True, text=True, timeout=20)
sys.stdout.write(p.stdout[-3000:]); sys.stderr.write(p.stderr[-3000:])
lines = p.stdout.strip().splitlines()
if p.returncode != 0 or not lines or lines[-1] != "CHECKS PASSED":
    sys.exit(1)
print("HIDDEN OK")
'''


def _to_checks(src: str) -> str:
    """Rewrite `assert a == b` into exact-type `_eq` calls and other asserts into `_true(cond)`."""
    tree = ast.parse(src)

    class T(ast.NodeTransformer):
        def visit_Assert(self, node: ast.Assert) -> ast.AST:
            where = ast.Constant(f"line {node.lineno}: {ast.unparse(node.test)}"[:200])
            t = node.test
            if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
                call = ast.Call(ast.Name("_eq", ast.Load()), [t.left, t.comparators[0], where], [])
            else:
                call = ast.Call(ast.Name("_true", ast.Load()), [t, where], [])
            return ast.copy_location(ast.Expr(call), node)

    tree = ast.fix_missing_locations(T().visit(tree))
    return ast.unparse(tree) + "\n"


def build(task: dict) -> dict:
    """Return {'workspace': {...}, 'hidden': {...}, 'reference': {...}, 'verify': cmd}."""
    spec = (f"# Task\n\n{task['spec']}\n\nWrite your implementation in `solution.py` (standard library only).\n\n"
            "Smoke check: `python3 smoke.py` (prints OK). Hidden tests check more cases and compare types exactly "
            "(for example `True` is not `1`).\n")
    checks = ("import sys\nsys.path.insert(0, '.')\n" + _EXACT + "\n" + _to_checks(task["hidden"]) + "print('CHECKS PASSED')\n")
    return {
        "workspace": {
            "SPEC.md": spec,
            "solution.py": "# Implement the functions described in SPEC.md.\n",
            "smoke.py": task["smoke"] + "print('OK')\n",
        },
        "hidden": {"checks.py": checks, "driver.py": _DRIVER},
        "reference": {"solution.py": task["reference"].lstrip()},
        # Grade in a fresh directory that holds only the allowed source file.
        "verify": "F=$(mktemp -d) && cp /workspace/solution.py \"$F/\" && cd \"$F\" && timeout 30 python3 -I -S \"$VDIR/driver.py\"",
    }
