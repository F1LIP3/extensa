#!/usr/bin/env python3
"""Compare aligned dump-logits files (requires NumPy).

python3 tools/eval_kld.py gold.f32 candidate.f32
Use the same prompt IDs, vocabulary and row order. Extensa writes headerless
native float32 rows. For whitespace text use .txt or --format text, one row
per line. Top-k is the percentage of gold winners in the candidate's top k.
p95 (linear interpolation) and max are per-row KL tails; mean_tv and cvar1_tv
are full-vocabulary total variation distance (mean and worst-1% tail mean);
flips_1nat counts top-1 disagreements where the gold winner led its runner-up
by at least 1 nat; flips_p90 counts top-1 disagreements where gold P(winner)
>= 0.90; --per-row-out PATH also writes one row KL per line.
"""
import argparse
import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

LIMIT = 0.025


def rows(path, vocab, fmt, stride=1, offset=0):
    first = offset + stride - 1
    if fmt == "text" or (fmt == "auto" and path.suffix.lower() == ".txt"):
        with path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                if i >= first and (i - first) % stride == 0:
                    yield np.array(line.split(), dtype=np.float64)
    else:
        row_bytes = 4 * vocab
        count, remainder = divmod(path.stat().st_size, row_bytes)
        if remainder:
            raise ValueError(f"{path}: incomplete float32 row")
        with path.open("rb") as stream:
            for i in range(first, count, stride):
                if stride != 1 or i == first:
                    stream.seek(i * row_bytes)
                yield np.fromfile(stream, dtype="=f4", count=vocab).astype(np.float64)


def evaluate(gold, candidate, vocab, fmt, gold_stride=1, gold_offset=0):
    top1 = top5 = flips_1nat = flips_p90 = count = 0
    kls = []
    tvs = []
    selected = rows(gold, vocab, fmt, gold_stride, gold_offset)
    for p, q in itertools.zip_longest(selected, rows(candidate, vocab, fmt)):
        if p is None or q is None or p.size != vocab or q.size != vocab:
            raise ValueError(f"mismatched or malformed row {count}")
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError(f"nonfinite logits at row {count}")
        winner = int(p.argmax())
        # Stable tie break by vocabulary index, without sorting the whole vocabulary.
        rank = int(np.count_nonzero(q > q[winner]) + np.count_nonzero(q[:winner] == q[winner]))
        flipped = rank != 0
        top1 += int(not flipped)
        top5 += int(rank < 5)
        p -= p[winner]
        if vocab > 1:
            p[winner] = -np.inf
            margin = -float(p.max())
            p[winner] = 0.0
        else:
            margin = math.inf
        q -= q.max()
        prob = np.exp(p)
        z = float(prob.sum())
        q_exp = np.exp(q)
        zq = float(q_exp.sum())
        kl = float((prob * (p - q)).sum()) / z + (math.log(zq) - math.log(z))
        if not math.isfinite(kl):
            raise ValueError(f"nonfinite KL at row {count}")
        kls.append(max(0.0, kl))
        prob /= z
        q_exp /= zq
        p_win = float(prob[winner])
        if flipped:
            flips_1nat += int(margin >= 1.0)
            flips_p90 += int(p_win >= 0.90)
        np.subtract(prob, q_exp, out=q_exp)
        np.abs(q_exp, out=q_exp)
        tv = 0.5 * float(q_exp.sum())
        if not math.isfinite(tv):
            raise ValueError(f"nonfinite TV at row {count}")
        tvs.append(max(0.0, min(1.0, tv)))
        count += 1
    if not count:
        raise ValueError("empty logits")
    k = np.array(kls)
    t = np.array(tvs)
    tail_n = max(1, math.ceil(0.01 * count))
    cvar1_tv = float(np.sort(t)[-tail_n:].mean())
    return dict(rows=count, vocab=vocab, kld=float(k.mean()), p95=float(np.percentile(k, 95)),
                max=float(k.max()), mean_tv=float(t.mean()), cvar1_tv=cvar1_tv,
                flips_1nat=flips_1nat, flips_1nat_pct=100 * flips_1nat / count,
                flips_p90=flips_p90, top1_pct=100 * top1 / count, top5_pct=100 * top5 / count,
                limit=LIMIT), kls


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        gold, other = Path(tmp) / "gold.f32", Path(tmp) / "other.txt"
        np.zeros((2, 6), dtype=np.float32).tofile(gold)

        def run(path, expected, *extra):
            proc = subprocess.run([sys.executable, __file__, str(gold), str(path), "--vocab", "6", *extra],
                                  capture_output=True, text=True)
            assert proc.returncode == expected, (proc.returncode, proc.stderr)
            return json.loads(proc.stdout) if expected != 2 else None

        same = run(gold, 0)
        assert "gold_stride" not in same and "gold_offset" not in same
        assert same["kld"] == same["p95"] == same["max"] == 0 and same["top1_pct"] == same["top5_pct"] == 100
        assert same["mean_tv"] == same["cvar1_tv"] == 0
        assert same["flips_1nat"] == same["flips_p90"] == 0 and same["flips_1nat_pct"] == 0
        print("PASS identical float32 rows, KL=0, TV=0, flips=0, top-1/top-5=100%, exit 0")
        for shift, code in [(0.1, 0), (3.0, 1)]:
            other.write_text(f"0 {shift} {shift} {shift} {shift} {shift}\n" * 2)
            result = run(other, code)
            exact = math.log((1 + 5 * math.exp(shift)) / 6) - 5 * shift / 6
            exact_tv = 1 / 6 - 1 / (1 + 5 * math.exp(shift))
            assert abs(result["kld"] - exact) < 1e-6 and result["top5_pct"] == 0
            assert abs(result["p95"] - exact) < 1e-6 and abs(result["max"] - exact) < 1e-6
            assert abs(result["mean_tv"] - exact_tv) < 1e-6 and abs(result["cvar1_tv"] - exact_tv) < 1e-6
            assert result["flips_1nat"] == 0 and result["flips_p90"] == 0  # gold is uniform (margin=0, p=1/6)
            print(f"PASS analytic KL={exact:.9f} TV={exact_tv:.9f}, exit {code}")
        exact = [math.log((1 + 5 * math.exp(s)) / 6) - 5 * s / 6 for s in (0.1, 3.0)]
        exact_tvs = [1 / 6 - 1 / (1 + 5 * math.exp(s)) for s in (0.1, 3.0)]
        other.write_text("".join(f"0 {s} {s} {s} {s} {s}\n" for s in (0.1, 3.0)))
        per_row = Path(tmp) / "rows.txt"
        result = run(other, 1, "--per-row-out", str(per_row))
        assert abs(result["kld"] - sum(exact) / 2) < 1e-6 and abs(result["max"] - exact[1]) < 1e-6
        assert abs(result["p95"] - (exact[0] + 0.95 * (exact[1] - exact[0]))) < 1e-6
        assert abs(result["mean_tv"] - sum(exact_tvs) / 2) < 1e-6 and abs(result["cvar1_tv"] - exact_tvs[1]) < 1e-6
        assert [abs(float(x) - e) < 1e-6 for x, e in zip(per_row.read_text().split(), exact)] == [True, True]
        print(f"PASS p95={result['p95']:.6f} max={result['max']:.6f} cvar1_tv={result['cvar1_tv']:.6f}, --per-row-out")

        # Confident flips (1-nat margin & P(winner) >= 0.90) + CVaR 1% tail over 200 rows.
        # Row 0: margin=0.9 (not 1-nat), flipped.
        # Row 1: margin=1.5 (1-nat, P(win)=e^1.5/(e^1.5+5)~0.472 < 0.90), flipped.
        # Row 2: margin=4.0 (1-nat, P(win)=e^4/(e^4+5)~0.916 >= 0.90), flipped.
        # Row 3: margin=4.0, NOT flipped (candidate agrees on winner=0).
        # Rows 4..199: identical uniform rows (TV=0).
        g200 = np.zeros((200, 6), dtype=np.float32)
        c200 = np.zeros((200, 6), dtype=np.float32)
        g200[0, 0] = 0.9; c200[0, 1] = 2.0
        g200[1, 0] = 1.5; c200[1, 1] = 2.0
        g200[2, 0] = 4.0; c200[2, 1] = 5.0
        g200[3, 0] = 4.0; c200[3, 0] = 4.0
        g200_p, c200_p = Path(tmp) / "g200.f32", Path(tmp) / "c200.f32"
        g200.tofile(g200_p); c200.tofile(c200_p)
        proc = subprocess.run([sys.executable, __file__, str(g200_p), str(c200_p), "--vocab", "6", "--limit", "10.0"],
                              capture_output=True, text=True)
        assert proc.returncode == 0, (proc.returncode, proc.stderr)
        r200 = json.loads(proc.stdout)
        assert r200["flips_1nat"] == 2 and abs(r200["flips_1nat_pct"] - 1.0) < 1e-9
        assert r200["flips_p90"] == 1 and abs(r200["top1_pct"] - 98.5) < 1e-9
        # Worst 1% of 200 rows = top 2 TV values (rows 1 and 2).
        def row_tv(gv, cv):
            gp = np.exp(gv - gv.max()); gp /= gp.sum()
            cp = np.exp(cv - cv.max()); cp /= cp.sum()
            return 0.5 * float(np.abs(gp - cp).sum())
        top2_tv = sorted([row_tv(g200[i], c200[i]) for i in range(4)])[-2:]
        assert abs(r200["cvar1_tv"] - sum(top2_tv) / 2) < 1e-6
        print(f"PASS 200-row flips_1nat={r200['flips_1nat']} flips_p90={r200['flips_p90']} cvar1_tv={r200['cvar1_tv']:.6f}")

        # Offset 1 and stride 2 select rows 2 and 4, leaving row 5 unused.
        full = np.eye(6, dtype=np.float32) * 5
        full[[2, 4]] = 0
        full.tofile(gold)
        flags = ("--gold-stride", "2", "--gold-offset", "1")
        sampled = run(other, 1, *flags)
        assert sampled["gold_stride"] == 2 and sampled["gold_offset"] == 1
        assert sampled["rows"] == 2 and abs(sampled["kld"] - sum(exact) / 2) < 1e-6
        for n in (1, 3):
            other.write_text("0 0 0 0 0 0\n" * n)
            run(other, 2, *flags)
        print("PASS analytic strided KL with offset, short and extra candidates rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("gold", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--gold-stride", type=int, default=1, metavar="N",
                        help="Compare gold rows R+N-1, R+2N-1, ... to consecutive candidate rows (default 1)")
    parser.add_argument("--gold-offset", type=int, default=0, metavar="R",
                        help="Skip R gold rows before applying the stride (default 0)")
    parser.add_argument("--format", choices=["auto", "f32", "text"], default="auto")
    parser.add_argument("--per-row-out", type=Path, help="Also write each row's KL, one per line")
    parser.add_argument("--limit", type=float, default=LIMIT, metavar="F",
                        help=f"Mean-KLD pass limit for the exit code (default {LIMIT}, the decode gate; "
                             "docs/STABILITY.md sets the prefill limits)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.gold or not args.candidate or args.vocab <= 0:
        parser.error("provide both files and a positive vocabulary size")
    if not (math.isfinite(args.limit) and args.limit > 0):
        parser.error("--limit must be a positive number")
    if args.gold_stride < 1 or args.gold_offset < 0:
        parser.error("--gold-stride must be positive and --gold-offset nonnegative")
    try:
        result, kls = evaluate(args.gold, args.candidate, args.vocab, args.format, args.gold_stride, args.gold_offset)
        result["limit"] = args.limit
        if args.gold_stride != 1:
            result["gold_stride"] = args.gold_stride
        if args.gold_offset != 0:
            result["gold_offset"] = args.gold_offset
        if args.per_row_out:
            args.per_row_out.write_text("".join(f"{k!r}\n" for k in kls), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))
    return int(result["kld"] > args.limit)


if __name__ == "__main__":
    sys.exit(main())
