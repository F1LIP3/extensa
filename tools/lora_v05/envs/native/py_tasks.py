"""Python write-from-scratch tasks: implement solution.py from SPEC.md (10 variants)."""

from __future__ import annotations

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
        "slug": "roman",
        "spec": "Implement `to_roman(n: int) -> str` and `from_roman(s: str) -> int` for 1 <= n <= 3999 using "
                "standard subtractive notation (`4 -> 'IV'`, `1994 -> 'MCMXCIV'`). `to_roman` raises `ValueError` "
                "outside 1..3999.",
        "smoke": "from solution import to_roman, from_roman\nassert to_roman(1994) == 'MCMXCIV'\nassert from_roman('IV') == 4\n",
        "hidden": "from solution import to_roman, from_roman\n"
                  "for n in range(1, 4000):\n    assert from_roman(to_roman(n)) == n, n\n"
                  "assert to_roman(3999) == 'MMMCMXCIX' and to_roman(40) == 'XL'\n"
                  "for bad in (0, 4000, -3):\n    try:\n        to_roman(bad)\n        raise SystemExit('no ValueError')\n"
                  "    except ValueError:\n        pass\n",
        "reference": dedent('''
            _V = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                  (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


            def to_roman(n):
                if not 1 <= n <= 3999:
                    raise ValueError(n)
                out = []
                for v, sym in _V:
                    while n >= v:
                        out.append(sym)
                        n -= v
                return "".join(out)


            def from_roman(s):
                val = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
                total = 0
                for i, ch in enumerate(s):
                    v = val[ch]
                    if i + 1 < len(s) and val[s[i + 1]] > v:
                        total -= v
                    else:
                        total += v
                return total
        '''),
    },
    {
        "slug": "merge-intervals",
        "spec": "Implement `merge(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]`. Merge overlapping or "
                "touching closed intervals (`(1, 3)` and `(3, 5)` merge to `(1, 5)`), return them sorted by start. "
                "Do not mutate the input. Each interval has start <= end.",
        "smoke": "from solution import merge\nassert merge([(1, 3), (2, 6), (8, 10)]) == [(1, 6), (8, 10)]\n",
        "hidden": "from solution import merge\nassert merge([]) == []\nassert merge([(5, 5)]) == [(5, 5)]\n"
                  "assert merge([(3, 5), (1, 3)]) == [(1, 5)]\nassert merge([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]\n"
                  "src = [(4, 7), (1, 2)]\nmerge(src)\nassert src == [(4, 7), (1, 2)]\n"
                  "assert merge([(1, 2), (4, 5)]) == [(1, 2), (4, 5)]\n",
        "reference": dedent('''
            def merge(intervals):
                out = []
                for s, e in sorted(intervals):
                    if out and s <= out[-1][1]:
                        out[-1] = (out[-1][0], max(out[-1][1], e))
                    else:
                        out.append((s, e))
                return out
        '''),
    },
    {
        "slug": "lru-cache",
        "spec": "Implement class `LRUCache(capacity: int)` with `get(key) -> value | None` and `put(key, value)`. "
                "Both count as a use. When a put of a new key exceeds capacity, evict the least recently used key. "
                "`len(cache)` returns the number of stored keys. Capacity is at least 1.",
        "smoke": "from solution import LRUCache\nc = LRUCache(1)\nc.put('a', 1)\nassert c.get('a') == 1\n",
        "hidden": "from solution import LRUCache\nc = LRUCache(2)\nc.put(1, 'a'); c.put(2, 'b')\nassert c.get(1) == 'a'\n"
                  "c.put(3, 'c')\nassert c.get(2) is None and c.get(1) == 'a' and c.get(3) == 'c'\n"
                  "c.put(1, 'z')\nassert len(c) == 2 and c.get(1) == 'z'\nc.put(4, 'd')\nassert c.get(3) is None\n",
        "reference": dedent('''
            from collections import OrderedDict


            class LRUCache:
                def __init__(self, capacity):
                    self.cap = capacity
                    self.d = OrderedDict()

                def get(self, key):
                    if key not in self.d:
                        return None
                    self.d.move_to_end(key)
                    return self.d[key]

                def put(self, key, value):
                    self.d[key] = value
                    self.d.move_to_end(key)
                    if len(self.d) > self.cap:
                        self.d.popitem(last=False)

                def __len__(self):
                    return len(self.d)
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
        "slug": "flatten-dict",
        "spec": "Implement `flatten(d: dict, sep: str = '.') -> dict`. Nested dicts become dotted keys "
                "(`{'a': {'b': 1}} -> {'a.b': 1}`). Empty nested dicts are kept as `{}` values under their key. "
                "Non-dict values (including lists) are left as is. Keys are strings.",
        "smoke": "from solution import flatten\nassert flatten({'a': {'b': 1}}) == {'a.b': 1}\n",
        "hidden": "from solution import flatten\nassert flatten({}) == {}\n"
                  "assert flatten({'a': {'b': {'c': 2}}, 'd': [1, {'x': 1}]}) == {'a.b.c': 2, 'd': [1, {'x': 1}]}\n"
                  "assert flatten({'a': {}}) == {'a': {}}\nassert flatten({'a': {'b': 1}}, sep='/') == {'a/b': 1}\n",
        "reference": dedent('''
            def flatten(d, sep="."):
                out = {}

                def walk(prefix, obj):
                    for k, v in obj.items():
                        key = f"{prefix}{sep}{k}" if prefix else k
                        if isinstance(v, dict) and v:
                            walk(key, v)
                        else:
                            out[key] = v

                walk("", d)
                return out
        '''),
    },
    {
        "slug": "tokenize-expr",
        "spec": "Implement `evaluate(expr: str) -> int` for integer expressions with `+ - * /`, parentheses, unary "
                "minus and arbitrary spaces. `/` is integer division truncating toward zero. Standard precedence; "
                "operators of equal precedence are left-associative. Do not use `eval`.",
        "smoke": "from solution import evaluate\nassert evaluate('1 + 2 * 3') == 7\n",
        "hidden": "import solution, inspect\nfrom solution import evaluate\nassert 'eval(' not in inspect.getsource(solution).replace('evaluate(', '')\n"
                  "assert evaluate('(1+2)*3') == 9\nassert evaluate('7 / -2') == -3\nassert evaluate('-(3 - 5) * 2') == 4\n"
                  "assert evaluate('10 - 4 - 3') == 3\nassert evaluate('2*(3+(4-1))/4') == 3\nassert evaluate(' 42 ') == 42\n",
        "reference": dedent('''
            import re


            def evaluate(expr):
                toks = re.findall(r"\\d+|[-+*/()]", expr)
                pos = 0

                def peek():
                    return toks[pos] if pos < len(toks) else None

                def take():
                    nonlocal pos
                    pos += 1
                    return toks[pos - 1]

                def factor():
                    t = take()
                    if t == "-":
                        return -factor()
                    if t == "(":
                        v = expr_()
                        take()
                        return v
                    return int(t)

                def term():
                    v = factor()
                    while peek() in ("*", "/"):
                        op, r = take(), factor()
                        if op == "*":
                            v *= r
                        else:
                            q = abs(v) // abs(r)
                            v = q if (v >= 0) == (r >= 0) else -q
                    return v

                def expr_():
                    v = term()
                    while peek() in ("+", "-"):
                        v = v + term() if take() == "+" else v - term()
                    return v

                return expr_()
        '''),
    },
]


def build(task: dict) -> dict:
    """Return {'workspace': {...}, 'hidden': {...}, 'reference': {...}, 'smoke': cmd, 'verify': cmd}."""
    spec = (f"# Task\n\n{task['spec']}\n\nWrite your implementation in `solution.py` (standard library only).\n\n"
            "Smoke check: `python3 smoke.py` (prints OK). Hidden tests check more cases.\n")
    return {
        "workspace": {
            "SPEC.md": spec,
            "solution.py": "# Implement the functions described in SPEC.md.\n",
            "smoke.py": task["smoke"] + "print('OK')\n",
        },
        "hidden": {"test_hidden.py": "import sys\nsys.path.insert(0, '.')\n" + task["hidden"] + "print('HIDDEN OK')\n"},
        "reference": {"solution.py": task["reference"].lstrip()},
        "verify": "cd /workspace && timeout 10 python3 -I -S \"$VDIR/test_hidden.py\"",
    }
