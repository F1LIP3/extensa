"""Held-out retention checks: 10 code + 10 math single-turn problems with exact verification.

They reuse the v05 anchor builders (same `.final_answer.txt` contract and checkers) but none of their problems,
so they measure whether a LoRA kept the base model's reasoning without having trained on the items. Every math
answer is computed here by Python, never typed by hand. `kl_text` (prompt + reference answer) is the
teacher-forced text for the KL <= 0.010 drift gate (`run_showdown.py kl`).
"""

from __future__ import annotations

import math
import sys
from fractions import Fraction
from itertools import permutations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lora_v05" / "envs" / "native"))
import anchor_tasks  # noqa: E402

def _knight_board(r) -> str:
    n = r.randint(2, 6)
    cells = [r.choice("..#") for _ in range(n * n)]
    cells[0], cells[-1] = "S", "T"
    r.shuffle(cells)
    return f"{n}\n" + "\n".join("".join(cells[i * n:(i + 1) * n]) for i in range(n)) + "\n"


# (family, statement, [(stdin, expected stdout)] shown + checked, reference solution, generator for hidden inputs)
CODE = [
    ("edit-distance",
     "Two lines of text are given (each at most 2000 characters; either may be empty). Output the minimum count of "
     "single-character insertions, deletions and replacements that turn the first line into the second.",
     [("kitten\nsitting\n", "3"), ("\nabc\n", "3"), ("flaw\nlawn\n", "2")],
     "import sys\nl=sys.stdin.read().split('\\n');a=l[0];b=l[1] if len(l)>1 else ''\n"
     "p=list(range(len(b)+1))\nfor i,x in enumerate(a,1):\n    c=[i]\n    for j,y in enumerate(b,1):\n"
     "        c.append(min(p[j]+1,c[j-1]+1,p[j-1]+(x!=y)))\n    p=c\nprint(p[-1])\n",
     lambda r: "".join(r.choice("abc") for _ in range(r.randint(0, 12))) + "\n" + "".join(r.choice("abcd") for _ in range(r.randint(0, 12))) + "\n"),
    ("grid-min-cost",
     "A hiker crosses a rectangular map. Its first line gives the height H and width W (each between 1 and 300); "
     "then come H strings of W digits 1-9, each digit being the effort of stepping onto that square. The hike begins "
     "in the north-west corner and ends in the south-east corner, and each step goes to a square sharing an edge. "
     "Output the least total effort, including both corner squares.",
     [("2 3\n584\n619\n", "21"), ("3 3\n191\n191\n111\n", "5"), ("1 1\n7\n", "7")],
     "import heapq\nR,C=map(int,input().split());cost=[[int(ch) for ch in input().strip()] for _ in range(R)]\n"
     "best={(0,0):cost[0][0]};pq=[(cost[0][0],0,0)]\nwhile pq:\n    w,y,x=heapq.heappop(pq)\n"
     "    if (y,x)==(R-1,C-1):print(w);break\n    if w>best[(y,x)]:continue\n"
     "    for ny,nx in ((y+1,x),(y-1,x),(y,x+1),(y,x-1)):\n        if 0<=ny<R and 0<=nx<C:\n"
     "            nw=w+cost[ny][nx]\n            if nw<best.get((ny,nx),1<<60):best[(ny,nx)]=nw;heapq.heappush(pq,(nw,ny,nx))\n",
     lambda r: (lambda h, w: f"{h} {w}\n" + "\n".join("".join(r.choice("123456789") for _ in range(w)) for _ in range(h)) + "\n")(r.randint(1, 7), r.randint(1, 7))),
    ("longest-palindrome",
     "Given one word of lowercase letters (length 1 to 5000), report how many letters the biggest contiguous piece of "
     "it has when that piece must read the same forwards and backwards.",
     [("babad\n", "3"), ("cbbd\n", "2"), ("a\n", "1")],
     "s=input().strip();t='^#'+'#'.join(s)+'#$';p=[0]*len(t);c=rr=0\nfor i in range(1,len(t)-1):\n"
     "    if i<rr:p[i]=min(rr-i,p[2*c-i])\n    while t[i+p[i]+1]==t[i-p[i]-1]:p[i]+=1\n    if i+p[i]>rr:c,rr=i,i+p[i]\nprint(max(p))\n",
     lambda r: "".join(r.choice("ab" if r.random() < 0.5 else "abc") for _ in range(r.randint(1, 30))) + "\n"),
    ("rival-teams",
     "A coach wants to split N players (numbered 1..N) into two teams so that every listed rivalry ends up across the "
     "two teams. The first line holds N and M; each of the next M lines names a rivalry 'u v' (someone may be listed as "
     "their own rival, and rivalries may repeat). Output YES if such a split exists, otherwise NO.",
     [("4 4\n1 2\n2 3\n3 4\n4 1\n", "YES"), ("3 3\n1 2\n2 3\n3 1\n", "NO"), ("2 1\n1 1\n", "NO")],
     "import sys\nd=sys.stdin.read().split();n,m=int(d[0]),int(d[1]);g=[[] for _ in range(n+1)]\n"
     "for i in range(m):\n    u,v=int(d[2+2*i]),int(d[3+2*i]);g[u].append(v);g[v].append(u)\n"
     "col=[0]*(n+1);ok=True\nfor s in range(1,n+1):\n    if col[s]:continue\n    col[s]=1;st=[s]\n    while st and ok:\n"
     "        u=st.pop()\n        for v in g[u]:\n            if col[v]==col[u]:ok=False;break\n"
     "            if not col[v]:col[v]=-col[u];st.append(v)\nprint('YES' if ok else 'NO')\n",
     lambda r: (lambda n, m: f"{n} {m}\n" + "".join(f"{r.randint(1, n)} {r.randint(1, n)}\n" for _ in range(m)))(r.randint(1, 9), r.randint(0, 10))),
    ("painted-length",
     "Paint strokes go along a number line: each of N strokes covers the half-open stretch [l, r) with l < r "
     "(integers with absolute value up to 10^9). The first line is N, then one stroke per line. Output how much of "
     "the line is painted at least once.",
     [("3\n140 190\n175 260\n400 410\n", "130"), ("2\n-50 950\n120 125\n", "1000"), ("2\n31 47\n47 52\n", "21")],
     "import sys\nv=list(map(int,sys.stdin.read().split()));segs=sorted(zip(v[1::2],v[2::2]))\ntotal=0;lo=hi=None\n"
     "for a,b in segs:\n    if hi is not None and a<=hi:\n        hi=max(hi,b)\n        continue\n"
     "    if hi is not None:total+=hi-lo\n    lo,hi=a,b\nif hi is not None:total+=hi-lo\nprint(total)\n",
     lambda r: (lambda n: f"{n}\n" + "".join((lambda a, b: f"{a} {a + b}\n")(r.randint(0, 40), r.randint(1, 12)) for _ in range(n)))(r.randint(1, 10))),
    ("peak-sessions",
     "A server log lists N sessions, one per line as 'start end' with start < end (integers up to 10^9); a session is "
     "active during [start, end). The first line is N. Output the largest number of sessions active at one moment.",
     [("3\n900 1500\n1200 1800\n1500 2100\n", "2"), ("2\n60 75\n75 90\n", "1"), ("4\n0 640\n80 560\n160 480\n240 400\n", "4")],
     "import sys\nv=list(map(int,sys.stdin.read().split()));ev=[]\nfor a,b in zip(v[1::2],v[2::2]):ev+=[(a,1),(b,-1)]\n"
     "ev.sort(key=lambda e:(e[0],e[1]));cur=peak=0\nfor _,dlt in ev:\n    cur+=dlt;peak=max(peak,cur)\nprint(peak)\n",
     lambda r: (lambda n: f"{n}\n" + "".join((lambda a, b: f"{a} {a + b}\n")(r.randint(0, 30), r.randint(1, 10)) for _ in range(n)))(r.randint(1, 12))),
    ("least-rotation",
     "A bead necklace is written as a string of lowercase letters (length 1 to 10^5). Output the rotation of the string "
     "that comes first in dictionary order.",
     [("bca\n", "abc"), ("baaa\n", "aaab"), ("cabcab\n", "abcabc")],
     "s=input().strip();n=len(s);S=s+s;f=[-1]*(2*n);k=0\nfor j in range(1,2*n):\n    sj=S[j];i=f[j-k-1]\n"
     "    while i!=-1 and sj!=S[k+i+1]:\n        if sj<S[k+i+1]:k=j-i-1\n        i=f[i]\n"
     "    if sj!=S[k+i+1]:\n        if sj<S[k]:k=j\n        f[j-k]=-1\n    else:f[j-k]=i+1\nprint(S[k:k+n])\n",
     lambda r: "".join(r.choice("ab" if r.random() < 0.6 else "abc") for _ in range(r.randint(1, 14))) + "\n"),
    ("rain-between-bars",
     "Bars of heights h_1..h_N (N up to 2*10^5, heights from 0 to 10^9) stand side by side, each one unit wide. After "
     "rain, water collects between taller bars. The first line is N, the second the heights. Output the total amount of "
     "trapped water in square units.",
     [("12\n0 1 0 2 1 0 1 3 2 1 2 1\n", "6"), ("3\n3 0 3\n", "3"), ("1\n5\n", "0")],
     "n=int(input());h=list(map(int,input().split()))\nl,r=0,n-1;lm=rm=water=0\nwhile l<r:\n"
     "    if h[l]<h[r]:\n        lm=max(lm,h[l]);water+=lm-h[l];l+=1\n    else:\n        rm=max(rm,h[r]);water+=rm-h[r];r-=1\n"
     "print(water)\n",
     lambda r: (lambda n: f"{n}\n{anchor_tasks._ints(r, n, 0, 6)}\n")(r.randint(1, 20))),
    ("knight-route",
     "On an N x N board (N up to 300) some squares are walls ('#') and the rest are open ('.'). A chess knight stands "
     "on the square marked S and wants to reach the square marked T, landing only on open squares. The first line is N, "
     "then N rows. Output the fewest knight moves needed, or -1 if T is unreachable.",
     [("3\nS..\n...\n..T\n", "4"), ("2\nST\n..\n", "-1"), ("4\nS...\n..T.\n....\n....\n", "1")],
     "from collections import deque\nn=int(input());b=[input().strip() for _ in range(n)]\n"
     "src=next((i,j) for i in range(n) for j in range(n) if b[i][j]=='S');dst=next((i,j) for i in range(n) for j in range(n) if b[i][j]=='T')\n"
     "jumps=[(1,2),(2,1),(-1,2),(-2,1),(1,-2),(2,-1),(-1,-2),(-2,-1)];seen={src:0};q=deque([src])\nwhile q:\n"
     "    y,x=q.popleft()\n    for a,c in jumps:\n        p=(y+a,x+c)\n"
     "        if 0<=p[0]<n and 0<=p[1]<n and b[p[0]][p[1]]!='#' and p not in seen:seen[p]=seen[(y,x)]+1;q.append(p)\n"
     "print(seen.get(dst,-1))\n",
     _knight_board),
    ("circle-elimination",
     "N people stand in a circle, numbered 1..N clockwise. Starting the count at person 1, every K-th person still in "
     "the circle steps out, and counting continues with the next person. The first line holds N and K (both between 1 "
     "and 5000). Output the numbers in the order people step out, separated by spaces.",
     [("7 3\n", "3 6 2 7 5 1 4"), ("1 9\n", "1"), ("4 1\n", "1 2 3 4")],
     "n,k=map(int,input().split());ring=list(range(1,n+1));pos=0;out=[]\nwhile ring:\n    pos=(pos+k-1)%len(ring);out.append(ring.pop(pos))\n"
     "print(*out)\n",
     lambda r: f"{r.randint(1, 30)} {r.randint(1, 12)}\n"),
]


def _domino_tilings(n: int) -> int:
    a, b = 1, 1
    for _ in range(n - 1):
        a, b = b, a + b
    return b


def _derangements(n: int) -> int:
    return sum(1 for p in permutations(range(n)) if all(p[i] != i for i in range(n)))


def _one_pair_hands() -> int:
    return 13 * math.comb(4, 2) * math.comb(12, 3) * 4 ** 3


def _distinct_partitions(n: int) -> int:
    ways = [1] + [0] * n
    for part in range(1, n + 1):
        for total in range(n, part - 1, -1):
            ways[total] += ways[total - part]
    return ways[n]


def _clock_angle(h: int, m: int) -> int:
    a = abs(Fraction(30 * h) + Fraction(m, 2) - 6 * m) % 360
    a = min(a, 360 - a)
    assert a.denominator == 1
    return int(a)


def _rook_placements(n: int, k: int) -> int:
    from itertools import combinations

    cells = [(i, j) for i in range(n) for j in range(n)]
    return sum(1 for c in combinations(cells, k) if len({i for i, _ in c}) == k and len({j for _, j in c}) == k)


# (family, problem, answer computed by Python, one-line reasoning used in the reference / KL text)
MATH = [
    ("domino-tiling", "Count the ways to cover a 2 by 12 rectangle completely with 24 dominoes, each domino covering two "
     "adjacent unit squares.", _domino_tilings(12), "The count satisfies T(n) = T(n-1) + T(n-2) with T(1) = 1, T(2) = 2."),
    ("coat-check", "Seven guests check their coats and get them back at random so that nobody receives their own coat. "
     "Count the possible handouts.", _derangements(7), "Use D(n) = (n - 1)(D(n-1) + D(n-2)) with D(1) = 0, D(2) = 1."),
    ("binomial-coefficient", "Expand (1 + 2x)^9. Report the coefficient that multiplies x^5.", math.comb(9, 5) * 2 ** 5,
     "The term is C(9,5) (2x)^5."),
    ("positive-compositions", "Count the ordered triples of positive integers whose entries add up to 20.",
     math.comb(19, 2), "Stars and bars with positive parts gives C(19, 2)."),
    ("one-pair-poker", "From a standard 52-card deck, count the 5-card hands that contain exactly one pair: two cards of "
     "one rank and three cards of three other, distinct ranks.", _one_pair_hands(),
     "Choose the pair rank and suits, then three other distinct ranks with any suits."),
    ("distinct-partitions", "Count the ways to write 15 as a sum of distinct positive integers, ignoring order "
     "(15 by itself counts as one way).", _distinct_partitions(15), "A 0/1 knapsack over the parts 1..15 counts them."),
    ("modular-inverse", "Find the least positive integer x such that 17x - 1 is a multiple of 101.", pow(17, -1, 101),
     "Run the extended Euclidean algorithm on 17 and 101."),
    ("clock-angle", "At 7:24 on an analog clock whose hands move continuously, find the smaller angle between the hour "
     "hand and the minute hand, in degrees.", _clock_angle(7, 24), "The hour hand is at 222 degrees, the minute hand at 144."),
    ("polygon-diagonals", "A convex polygon has 20 vertices. Count its diagonals.", 20 * 17 // 2,
     "Each vertex joins n - 3 others by a diagonal; halve the n(n - 3) ordered count."),
    ("rook-placements", "Place 3 identical rooks on a 5 by 5 chessboard so that no two share a row or a column. Count "
     "the placements.", _rook_placements(5, 3), "Choose 3 rows and 3 columns, then match them: C(5,3)^2 * 3!."),
]

N_FRESH = 12


def _register_generators() -> None:
    for fam, _, _, _, gen in CODE:
        key = f"lsd1-retention-{fam}"
        anchor_tasks.GENERATORS[key] = gen


def build_all() -> list[dict]:
    self_check()
    _register_generators()
    out: list[dict] = []
    for fam, statement, cases, ref, _ in CODE:
        built = anchor_tasks.build_code(f"lsd1-retention-{fam}", statement, cases, ref)
        answer = built["reference"][".final_answer.txt"]
        out.append({"family": fam, "domain": "code", "prompt": built["prompt"], "hidden": built["hidden"],
                    "verify": built["verify"], "reference": built["reference"], "kl_text": built["prompt"] + "\n\n" + answer})
    for fam, problem, answer, why in MATH:
        built = anchor_tasks.build_math(f"lsd1-retention-{fam}", problem, str(answer))
        text = f"{why}\n\n\\boxed{{{answer}}}\n"
        built["reference"] = {".final_answer.txt": text}
        out.append({"family": fam, "domain": "math", "prompt": built["prompt"], "hidden": built["hidden"],
                    "verify": built["verify"], "reference": built["reference"], "kl_text": built["prompt"] + "\n\n" + text})
    return out


def self_check() -> None:
    """Cross-check the computed math answers against closed forms (catches a wrong helper)."""
    want = {"domino-tiling": 233, "coat-check": 1854, "binomial-coefficient": 4032, "positive-compositions": 171,
            "one-pair-poker": 1098240, "distinct-partitions": 27, "modular-inverse": 6, "clock-angle": 78,
            "polygon-diagonals": 170, "rook-placements": 600}
    for fam, _, answer, _ in MATH:
        if want[fam] != answer:
            raise AssertionError(f"{fam}: computed {answer}, closed form {want[fam]}")


if __name__ == "__main__":
    self_check()
    for item in build_all():
        print(item["domain"], item["family"], item["reference"][".final_answer.txt"].splitlines()[-1][:60])
