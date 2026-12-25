"""Code/math anchors: single-turn problems with exact verification (15 code + 15 math).

Locally authored stand-ins for the LiveCodeBench / math-verify train anchors (no external download). The model's
final message is written to `/workspace/.final_answer.txt`; the verifier extracts the last fenced Python block
(code) or the final answer (math: last `\\boxed{...}`, else an `Answer:` line, else the last number).
"""

from __future__ import annotations

import json

# (slug, statement, [(stdin, expected stdout)], reference solution)
CODE: list[tuple[str, str, list[tuple[str, str]], str]] = [
    ("pair-sum-count", "Read n and then n integers, then an integer k. Print the number of pairs i < j with a_i + a_j = k.",
     [("4\n1 5 7 -1\n6\n", "2"), ("5\n1 1 1 1 1\n2\n", "10"), ("1\n3\n6\n", "0")],
     "import sys\nfrom collections import Counter\nd=sys.stdin.read().split();n=int(d[0]);a=list(map(int,d[1:1+n]));k=int(d[1+n])\n"
     "c=Counter();r=0\nfor x in a:\n    r+=c[k-x];c[x]+=1\nprint(r)\n"),
    ("balanced-split", "Read a string of '(' and ')'. Print the minimum number of characters to insert to make it balanced.",
     [("())\n", "1"), ("(((\n", "3"), ("()))((\n", "4"), ("\n", "0")],
     "s=input().strip();o=need=0\nfor ch in s:\n    if ch=='(':o+=1\n    elif o:o-=1\n    else:need+=1\nprint(need+o)\n"),
    ("grid-paths", "Read r and c (1..15), then r lines of c characters ('.' free, '#' blocked). Print the number of paths from top-left to "
     "bottom-right moving only right or down (0 if a corner is blocked).",
     [("2 2\n..\n..\n", "2"), ("3 3\n...\n.#.\n...\n", "2"), ("1 1\n#\n", "0")],
     "r,c=map(int,input().split());g=[input() for _ in range(r)]\ndp=[[0]*c for _ in range(r)]\nfor i in range(r):\n    for j in range(c):\n"
     "        if g[i][j]=='#':continue\n        dp[i][j]=1 if i==j==0 else (dp[i-1][j] if i else 0)+(dp[i][j-1] if j else 0)\nprint(dp[-1][-1])\n"),
    ("max-gap", "Read n and n integers. Print the largest difference between consecutive values after sorting (0 if n < 2).",
     [("4\n3 6 9 1\n", "3"), ("1\n10\n", "0"), ("3\n5 5 5\n", "0")],
     "n=int(input());a=sorted(map(int,input().split()))\nprint(max((a[i+1]-a[i] for i in range(n-1)),default=0))\n"),
    ("caesar", "Read an integer k and then a line of text. Print the text with each ASCII letter shifted forward by k (wrapping, case kept); "
     "other characters unchanged. k may be negative or larger than 26.",
     [("3\nHello, World!\n", "Khoor, Zruog!"), ("-1\nabc\n", "zab"), ("52\nZz\n", "Zz")],
     "k=int(input());s=input()\nout=[]\nfor ch in s:\n    if 'a'<=ch<='z':out.append(chr((ord(ch)-97+k)%26+97))\n"
     "    elif 'A'<=ch<='Z':out.append(chr((ord(ch)-65+k)%26+65))\n    else:out.append(ch)\nprint(''.join(out))\n"),
    ("coin-change", "Read n coin values and an amount. Print the minimum number of coins summing to the amount, or -1.",
     [("3\n1 2 5\n11\n", "3"), ("1\n2\n3\n", "-1"), ("2\n3 7\n0\n", "0")],
     "n=int(input());cs=list(map(int,input().split()));m=int(input())\nINF=10**9;dp=[0]+[INF]*m\nfor v in range(1,m+1):\n    for c in cs:\n"
     "        if c<=v and dp[v-c]+1<dp[v]:dp[v]=dp[v-c]+1\nprint(dp[m] if dp[m]<INF else -1)\n"),
    ("longest-increasing", "Read n and n integers. Print the length of the longest strictly increasing subsequence (n up to 2e5).",
     [("8\n10 9 2 5 3 7 101 18\n", "4"), ("3\n3 3 3\n", "1"), ("0\n\n", "0")],
     "import bisect\nn=int(input());a=list(map(int,input().split())) if n else []\nt=[]\nfor x in a:\n    i=bisect.bisect_left(t,x)\n"
     "    if i==len(t):t.append(x)\n    else:t[i]=x\nprint(len(t))\n"),
    ("islands", "Read r and c, then r lines of '0'/'1'. Print the number of 4-connected islands of '1'.",
     [("3 4\n1100\n0100\n0011\n", "2"), ("1 1\n0\n", "0"), ("2 2\n10\n01\n", "2")],
     "import sys\nsys.setrecursionlimit(10000)\nr,c=map(int,input().split());g=[list(input()) for _ in range(r)];n=0\nfor i in range(r):\n    for j in range(c):\n"
     "        if g[i][j]=='1':\n            n+=1;st=[(i,j)];g[i][j]='0'\n            while st:\n                y,x=st.pop()\n"
     "                for dy,dx in((1,0),(-1,0),(0,1),(0,-1)):\n                    a,b=y+dy,x+dx\n"
     "                    if 0<=a<r and 0<=b<c and g[a][b]=='1':g[a][b]='0';st.append((a,b))\nprint(n)\n"),
    ("next-greater", "Read n and n integers. For each element print the next element to its right that is strictly greater, or -1; space-separated.",
     [("4\n2 1 3 2\n", "3 3 -1 -1"), ("3\n3 2 1\n", "-1 -1 -1"), ("1\n5\n", "-1")],
     "n=int(input());a=list(map(int,input().split()));r=[-1]*n;st=[]\nfor i,x in enumerate(a):\n    while st and a[st[-1]]<x:r[st.pop()]=x\n"
     "    st.append(i)\nprint(*r)\n"),
    ("digit-root-sum", "Read t, then t integers (up to 10^18). For each print its digital root (repeated digit sum until one digit).",
     [("3\n0\n38\n999999999999999999\n", "0\n2\n9")],
     "t=int(input())\nfor _ in range(t):\n    n=int(input());print(0 if n==0 else 1+(n-1)%9)\n"),
    ("interval-cover", "Read n intervals [l, r] (one per line, after n). Print the minimum number of points such that every interval contains a point.",
     [("3\n1 3\n2 5\n6 7\n", "2"), ("1\n0 0\n", "1"), ("3\n1 10\n2 3\n4 5\n", "2")],
     "n=int(input());iv=sorted((tuple(map(int,input().split())) for _ in range(n)),key=lambda p:p[1])\nlast=None;c=0\nfor l,r in iv:\n"
     "    if last is None or l>last:c+=1;last=r\nprint(c)\n"),
    ("anagram-check", "Read two lines. Print YES if they are anagrams ignoring case and non-letters, otherwise NO.",
     [("Dormitory\nDirty room!\n", "YES"), ("abc\nabd\n", "NO"), ("\n\n", "YES")],
     "import sys\nl=sys.stdin.read().split('\\n')\nf=lambda s:sorted(ch for ch in s.lower() if ch.isalpha())\nprint('YES' if f(l[0])==f(l[1] if len(l)>1 else '') else 'NO')\n"),
    ("knapsack", "Read n and capacity W, then n lines 'weight value'. Print the maximum total value with total weight <= W (0/1 knapsack).",
     [("3 4\n1 1\n3 4\n4 5\n", "5"), ("2 1\n2 3\n3 4\n", "0"), ("3 5\n1 2\n2 2\n3 5\n", "7")],
     "n,W=map(int,input().split());dp=[0]*(W+1)\nfor _ in range(n):\n    w,v=map(int,input().split())\n    for c in range(W,w-1,-1):dp[c]=max(dp[c],dp[c-w]+v)\nprint(dp[W])\n"),
    ("matrix-rotate", "Read n, then an n x n matrix of integers. Print it rotated 90 degrees clockwise, one row per line, space-separated.",
     [("2\n1 2\n3 4\n", "3 1\n4 2"), ("1\n7\n", "7")],
     "n=int(input());m=[input().split() for _ in range(n)]\nfor row in zip(*m[::-1]):print(' '.join(row))\n"),
    ("prime-count", "Read n (up to 10^6). Print the number of primes <= n.",
     [("10\n", "4"), ("1\n", "0"), ("1000000\n", "78498")],
     "n=int(input())\nif n<2:print(0)\nelse:\n    s=bytearray([1])*(n+1);s[0]=s[1]=0\n    for i in range(2,int(n**0.5)+1):\n"
     "        if s[i]:s[i*i::i]=bytearray(len(s[i*i::i]))\n    print(sum(s))\n"),
]

# (slug, problem, exact answer as a string)
MATH: list[tuple[str, str, str]] = [
    ("sum-multiples", "What is the sum of all positive integers below 1000 that are multiples of 3 or 5?", "233168"),
    ("trailing-zeros", "How many trailing zeros does 125! have?", "31"),
    ("lattice-paths", "How many monotone lattice paths go from (0,0) to (6,4) using unit steps right and up?", "210"),
    ("mod-power", "What is the remainder when 7^2026 is divided by 100?", "49"),
    ("divisors", "How many positive divisors does 720 have?", "30"),
    ("gcd-lcm", "Two positive integers have gcd 12 and lcm 360. If one of them is 72, what is the other?", "60"),
    ("arith-series", "An arithmetic sequence has first term 7 and common difference 4. What is the sum of its first 50 terms?", "5250"),
    ("quadratic-roots", "The roots of x^2 - 13x + 40 = 0 are r and s. What is r^3 + s^3?", "637"),
    ("dice", "Two fair six-sided dice are rolled. The probability that the sum is 8 is p/q in lowest terms. What is p + q?", "41"),
    ("digits-sum", "What is the sum of the digits of 2^20?", "31"),
    ("triangle-area", "A triangle has side lengths 13, 14 and 15. What is its area?", "84"),
    ("committee", "In how many ways can a committee of 3 be chosen from 8 people if two particular people refuse to serve together?", "50"),
    ("fib-mod", "Let F_1 = F_2 = 1 and F_{n+1} = F_n + F_{n-1}. What is F_30?", "832040"),
    ("base-convert", "What is the base-10 value of the base-7 number 6543?", "2334"),
    ("inclusion-exclusion", "How many integers from 1 to 1000 inclusive are divisible by none of 2, 3 and 5?", "266"),
]


def _ints(r, n, lo, hi):
    return " ".join(str(r.randint(lo, hi)) for _ in range(n))


def _grid(r, h, w, chars, weights):
    return "\n".join("".join(r.choices(chars, weights, k=w)) for _ in range(h))


# Seeded generators for unseen hidden inputs (expected outputs come from the reference solution).
GENERATORS = {
    "pair-sum-count": lambda r: (lambda n: f"{n}\n{_ints(r, n, -5, 5)}\n{r.randint(-6, 6)}\n")(r.randint(1, 30)),
    "balanced-split": lambda r: "".join(r.choice("()") for _ in range(r.randint(0, 40))) + "\n",
    "grid-paths": lambda r: (lambda h, w: f"{h} {w}\n{_grid(r, h, w, '.#', [5, 1])}\n")(r.randint(1, 8), r.randint(1, 8)),
    "max-gap": lambda r: (lambda n: f"{n}\n{_ints(r, n, -1000, 1000)}\n")(r.randint(1, 25)),
    "caesar": lambda r: f"{r.randint(-60, 60)}\n" + "".join(r.choice("abcXYZ, !?mnoPQR0") for _ in range(r.randint(1, 30))) + "\n",
    "coin-change": lambda r: (lambda n: f"{n}\n{_ints(r, n, 2, 15)}\n{r.randint(0, 60)}\n")(r.randint(1, 4)),
    "longest-increasing": lambda r: (lambda n: f"{n}\n{_ints(r, n, 0, 20)}\n")(r.randint(1, 30)),
    "islands": lambda r: (lambda h, w: f"{h} {w}\n{_grid(r, h, w, '01', [3, 2])}\n")(r.randint(1, 9), r.randint(1, 9)),
    "next-greater": lambda r: (lambda n: f"{n}\n{_ints(r, n, 0, 9)}\n")(r.randint(1, 20)),
    "digit-root-sum": lambda r: (lambda t: f"{t}\n" + "".join(f"{r.randint(0, 10 ** r.randint(1, 18))}\n" for _ in range(t)))(r.randint(1, 6)),
    "interval-cover": lambda r: (lambda n: f"{n}\n" + "".join((lambda a, b: f"{min(a, b)} {max(a, b)}\n")(r.randint(0, 30), r.randint(0, 30)) for _ in range(n)))(r.randint(1, 12)),
    "anagram-check": lambda r: (lambda w: f"{w}\n" + ("".join(r.sample(w, len(w))).upper() if r.random() < 0.5 else w + r.choice("xyz")) + "\n")("".join(r.choice("abcde") for _ in range(r.randint(1, 10)))),
    "knapsack": lambda r: (lambda n, W: f"{n} {W}\n" + "".join(f"{r.randint(1, 10)} {r.randint(1, 20)}\n" for _ in range(n)))(r.randint(1, 8), r.randint(1, 25)),
    "matrix-rotate": lambda r: (lambda n: f"{n}\n" + "".join(_ints(r, n, -9, 99) + "\n" for _ in range(n)))(r.randint(1, 6)),
    "prime-count": lambda r: f"{r.randint(0, 200000)}\n",
}
N_FRESH = 12


def _fresh_cases(slug: str, ref: str) -> list[tuple[str, str]]:
    import random
    import subprocess
    import sys
    import tempfile

    rng = random.Random(f"v05-anchor-{slug}")
    shown = set()
    out: list[tuple[str, str]] = []
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fh:
        fh.write(ref)
        path = fh.name
    while len(out) < N_FRESH:
        inp = GENERATORS[slug](rng)
        if inp in shown:
            continue
        shown.add(inp)
        p = subprocess.run([sys.executable, "-I", path], input=inp, capture_output=True, text=True, timeout=30, check=True)
        out.append((inp, p.stdout.strip()))
    return out


def build_code(slug: str, statement: str, cases: list[tuple[str, str]], ref: str) -> dict:
    prompt = (f"Solve this programming problem in Python 3.\n\n{statement}\n\nExamples:\n"
              + "".join(f"\nInput:\n```\n{i}```\nOutput:\n```\n{o}\n```\n" for i, o in cases[:2])
              + "\nReturn only one fenced ```python code block that reads stdin and writes stdout.")
    checker = (
        "import json, re, subprocess, sys\n"
        "src = open('/workspace/.final_answer.txt', encoding='utf-8', errors='replace').read()\n"
        "blocks = re.findall(r'```(?:python|py)?[ \\t]*\\n(.*?)```', src, re.S)\n"
        "if not blocks:\n    sys.exit('no python block')\n"
        "open('/tmp/sol.py', 'w').write(blocks[-1])\n"
        "cases = json.load(open(sys.argv[1]))\n"
        "for inp, want in cases:\n"
        "    p = subprocess.run([sys.executable, '-I', '/tmp/sol.py'], input=inp, capture_output=True, text=True, timeout=10)\n"
        "    if p.returncode != 0 or p.stdout.strip().split('\\n') != want.strip().split('\\n') and p.stdout.split() != want.split():\n"
        "        sys.exit(f'wrong answer on {inp!r}: {p.stdout[:200]!r} {p.stderr[-300:]!r}')\n"
        "print('HIDDEN OK')\n")
    return {
        "prompt": prompt,
        "workspace": {},
        # Hidden cases: the listed ones plus N_FRESH generated inputs never shown in the prompt.
        "hidden": {"check.py": checker, "cases.json": json.dumps(cases + _fresh_cases(slug, ref))},
        "reference": {".final_answer.txt": f"```python\n{ref}```\n"},
        "verify": "timeout 60 python3 -I \"$VDIR/check.py\" \"$VDIR/cases.json\"",
    }


def build_math(slug: str, problem: str, answer: str) -> dict:
    prompt = f"{problem}\n\nGive the final answer as \\boxed{{N}}."
    checker = (
        "import re, sys\n"
        "s = open('/workspace/.final_answer.txt', encoding='utf-8', errors='replace').read()\n"
        "m = re.findall(r'\\\\boxed\\{([^{}]*)\\}', s) or re.findall(r'(?im)^\\s*(?:final\\s+)?answer\\s*[:=]\\s*(.+)$', s)\n"
        "cand = m[-1] if m else (re.findall(r'-?\\d[\\d,]*(?:\\.\\d+)?', s) or [''])[-1]\n"
        "got = re.sub(r'[\\s,$]', '', cand).rstrip('.')\n"
        "want = sys.argv[1]\n"
        "ok = got == want\n"
        "if not ok:\n"
        "    try:\n        ok = abs(float(got) - float(want)) < 1e-9\n    except ValueError:\n        pass\n"
        "print('HIDDEN OK' if ok else f'got {got!r} want {want!r}')\n"
        "sys.exit(0 if ok else 1)\n")
    return {
        "prompt": prompt,
        "workspace": {},
        "hidden": {"check.py": checker},
        "reference": {".final_answer.txt": f"Working shown.\n\n\\boxed{{{answer}}}\n"},
        "verify": f"timeout 10 python3 -I \"$VDIR/check.py\" {answer}",
    }
