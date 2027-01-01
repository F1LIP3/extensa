#!/usr/bin/env python3
"""extensa-gate: adversarial, hardware-calibrated gatekeeper for Extensa changes (dev-only).

  calibrate       measure empirical roofs (extensa-test --calibrate-roofs) and cache them
  preflight       SOL bandwidth check for one stage; exit 3 = ROOFLINE_SATURATED
  judge           anti-cheat + paired A/B/B/A stats + bloat tax + dispatch proof + hygiene
  batch-identity  C=1 vs concurrent C=8 logits/token parity
  evolve          MAP-Elites overnight loop (dry-run unless --execute)

Exit codes: 0 pass, 1 fail, 2 usage error, 3 roofline saturated.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from typing import Dict, List, Optional, Tuple

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from extensa_gate import anticheat, batch_identity, bloat, evolve, roofline, stats  # noqa: E402

REPO = TOOLS.parent
SATURATED_EXIT = 3


def git_diff(repo: Path, base: str) -> str:
    """Tracked changes against `base` plus untracked files, as one unified diff (read-only)."""
    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    fmt = ("--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/")
    proc = git("diff", *fmt, base)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip())
    parts = [proc.stdout]
    for path in git("ls-files", "--others", "--exclude-standard").stdout.splitlines():
        parts.append(git("diff", *fmt, "--no-index", "--", "/dev/null", path).stdout)
    return "".join(parts)


def read_diff(args: argparse.Namespace) -> str:
    if getattr(args, "diff", None):
        return Path(args.diff).read_text(encoding="utf-8")
    return git_diff(Path(args.repo), args.base)


def load_pairs(path: str, metric: str) -> List[Tuple[float, float]]:
    """(A, B) pairs for `metric` from bench_ab.py --json-out, or {"metrics": {m: [[a, b], ...]}}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "runs" in data:
        from bench_ab import RunMetrics, pair_abba_runs
        names = {f.name for f in fields(RunMetrics)}
        runs = [RunMetrics(**{k: v for k, v in r.items() if k in names}) for r in data["runs"]]
        out = []
        for a, b in pair_abba_runs(runs):
            av, bv = a.get_metric(metric), b.get_metric(metric)
            if av is not None and bv is not None:
                out.append((float(av), float(bv)))
        return out
    series = data.get("metrics", {}).get(metric, data.get("pairs") if metric == data.get("metric") else None)
    return [(float(a), float(b)) for a, b in (series or [])]


def run_hygiene(repo: Path, build_dir: Optional[Path]) -> Dict[str, str]:
    py = [sys.executable, "-B"]
    checks = {name: py + [f"scripts/{name}.py"] for name in
              ("check_hygiene", "check_headers", "check_env_docs", "check_cli_parity")}
    binary = (build_dir or repo / "build") / "extensa"
    ninja = repo / "build.ninja"
    if binary.is_file() and ninja.is_file():
        arch = re.search(r"code=(sm_\w+)", ninja.read_text(encoding="utf-8"))
        nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
        ver = re.search(r"release\s+(\d+\.\d+)", nvcc)
        baseline = repo / "scripts" / "kernel_resources" / f"{arch[1] if arch else 'sm'}-cuda{ver[1] if ver else 'x'}.txt"
        cmd = py + ["scripts/check_kernel_resources.py", "--baseline", str(baseline), str(binary)]
        checks["check_kernel_resources"] = cmd if baseline.is_file() else cmd[:3] + ["--report-only"] + cmd[3:]
    results = {}
    for name, cmd in checks.items():
        proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        results[name] = "pass" if proc.returncode == 0 else f"fail({proc.returncode})"
    if "check_kernel_resources" not in checks:
        results["check_kernel_resources"] = "skipped(no build)"
    return results


def scorecard(card: Dict) -> str:
    """Compact JSON: one top-level key per line, so the whole card stays <= 30 lines."""
    body = ",\n".join(f" {json.dumps(k)}: {json.dumps(v, separators=(',', ':'))}" for k, v in card.items())
    return "{\n" + body + "\n}"


def cmd_calibrate(args: argparse.Namespace) -> int:
    roofs = roofline.calibrate(args.build_dir)
    print(json.dumps(roofs, indent=2))
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    roofs = roofline.load_roofs(args.roofs)
    ms = args.ms if args.ms is not None else roofline.stage_ms(Path(args.profile_log).read_text(), args.stage)
    result = roofline.preflight(roofline.parse_bytes(args.bytes), ms, roofs, args.roof, args.allow_byte_reduction)
    print(json.dumps({"stage": args.stage, **result}))
    return 0 if result["pass"] else SATURATED_EXIT


def cmd_judge(args: argparse.Namespace) -> int:
    card: Dict = {"verdict": "PASS", "failed": []}
    diff_text = read_diff(args)
    # git diffs compare against the working tree, so the post-image files on disk give exact
    # comment state at every hunk; a --diff file may not match the tree, so it gets hunk-local state.
    root = None if args.diff else Path(args.repo)
    violations = anticheat.scan_diff(diff_text, root)
    if args.expect_dispatch:
        text = Path(args.dispatch_log).read_text(encoding="utf-8") if args.dispatch_log else ""
        violations += anticheat.check_dispatch(anticheat.parse_dispatch(text), args.expect_dispatch)
    card["anticheat"] = {"violations": len(violations), "first": violations[:4]}
    if violations:
        card["failed"].append("anticheat")

    gain = args.gain
    if args.ab:
        pairs = load_pairs(args.ab, args.metric)
        if len(pairs) < 2:  # missing or misspelled target metric fails closed
            card["stats"] = {"metric": args.metric, "n_pairs": len(pairs), "pass": False, "reason": "missing"}
            card["failed"].append("stats")
        else:
            res = stats.judge_pairs(pairs, stats.higher_is_better(args.metric), args.kill_line, args.resamples)
            card["stats"] = {"metric": args.metric, **res}
            gain = res["gain_pct"]
            if not res["pass"]:
                card["failed"].append("stats")
        others = {m: (load_pairs(args.ab, m), stats.higher_is_better(m)) for m in args.non_target}
        ok, gains = stats.regression_check(others, args.max_regress)
        card["non_target"] = gains
        if not ok:
            card["failed"].append("non_target_regression")
    if gain is not None:
        m = bloat.measure(diff_text, root)
        card["bloat"] = bloat.tax(gain, m["delta_loc"], m["new_env"])
        if not card["bloat"]["pass"]:
            card["failed"].append("bloat")
    if not args.skip_hygiene:
        card["hygiene"] = run_hygiene(Path(args.repo), Path(args.build_dir) if args.build_dir else None)
        if any(not v.startswith(("pass", "skipped")) for v in card["hygiene"].values()):
            card["failed"].append("hygiene")
    if card["failed"]:
        card["verdict"] = "BLOCKED"
    text = scorecard(card)
    print(text)
    if args.json_out:
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    return 0 if card["verdict"] == "PASS" else 1


def cmd_batch_identity(args: argparse.Namespace) -> int:
    try:
        res = _batch_identity(args)
    except batch_identity.IdentityError as err:  # fail closed, never pass
        res = {"pass": False, "reason": str(err)}
    print(json.dumps(res))
    return 0 if res["pass"] else 1


def _batch_identity(args: argparse.Namespace) -> Dict:
    if args.server:
        prompts = [p for p in Path(args.prompts).read_text(encoding="utf-8").splitlines() if p.strip()]
        res = batch_identity.run_server_identity(prompts, batch_identity.openai_fetch(args.server, args.model),
                                                 args.concurrency)
    else:
        res = batch_identity.compare_logit_rows(batch_identity.read_f32_rows(args.ref_logits, args.vocab),
                                                batch_identity.read_f32_rows(args.cand_logits, args.vocab))
    return res


def make_runner(repo: Path):
    """Execute a candidate plan; the last command is the judge (its last arg the scorecard)."""
    def runner(cmds: List[List[str]]) -> Dict:
        for c in cmds:
            if subprocess.run(c, cwd=repo).returncode != 0:
                return {"pass": False, "reason": f"step failed: {' '.join(c[:4])}"}
        judge_path = Path(cmds[-1][-1])
        card = json.loads(judge_path.read_text(encoding="utf-8"))
        # KLD and VRAM come only from a measured evolve_metrics.json ({"kld", "vram_mib"});
        # otherwise they stay None (unverified) and lose every Pareto comparison on that axis.
        metrics_path = judge_path.with_name("evolve_metrics.json")
        measured = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}
        return {"pass": card["verdict"] == "PASS", "reason": ",".join(card["failed"]) or "ok",
                "speed_gain_pct": card.get("stats", {}).get("gain_pct"), "kld": measured.get("kld"),
                "vram_mib": measured.get("vram_mib"), "delta_loc": card.get("bloat", {}).get("delta_loc", 0)}

    return runner


def cmd_evolve(args: argparse.Namespace) -> int:
    candidates = json.loads(Path(args.candidates).read_text(encoding="utf-8")) if args.candidates else []
    report: Dict = {}
    if args.stages:
        report["bottlenecks"] = evolve.rank_bottlenecks(json.loads(Path(args.stages).read_text()))[:5]
    if args.fetch_ideas:
        report["ideas"] = evolve.fetch_ideas(args.ideas_url)
    dry = not args.execute
    if not dry and evolve.t3_worktrees_active(REPO.name) and not args.allow_with_t3:
        print("refusing --execute: T3 worktrees are active (pass --allow-with-t3 to override)", file=sys.stderr)
        return 2

    runner = make_runner(REPO)

    bench_args = ["--prompt-file", args.bench_prompt_file] if args.bench_prompt_file else None
    report.update(evolve.run(candidates, Path(args.archive), Path(args.dead_ends), args.base,
                             Path(args.worktree_root), dry_run=dry, runner=runner, bench_args=bench_args))
    print(json.dumps(report, indent=1))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="extensa-gate", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("calibrate", help="measure and cache empirical hardware roofs")
    p.add_argument("--build-dir", default=str(REPO / "build"))
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser("preflight", help="roofline SOL gate for one stage")
    p.add_argument("--stage", required=True, help="bench_ab metric/stage, e.g. moe or verify_moe_all")
    p.add_argument("--bytes", required=True, help="analytical bytes moved, e.g. 1.8GiB")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--profile-log", help="extensa --profile stderr capture")
    src.add_argument("--ms", type=float, help="stage time in ms")
    p.add_argument("--roofs", help="roofs JSON (default: cached for this GPU)")
    p.add_argument("--roof", default="dram", choices=sorted(roofline.ROOF_KEYS))
    p.add_argument("--allow-byte-reduction", default="", metavar="HYPOTHESIS")
    p.set_defaults(fn=cmd_preflight)

    p = sub.add_parser("judge", help="adversarial scorecard")
    p.add_argument("--repo", default=str(REPO))
    p.add_argument("--base", default="main")
    p.add_argument("--diff", help="unified diff file instead of git diff BASE")
    p.add_argument("--ab", help="bench_ab.py --json-out file or raw pairs JSON")
    p.add_argument("--metric", default="decode_tok_s")
    p.add_argument("--non-target", action="append", default=[])
    p.add_argument("--kill-line", type=float, default=0.0, help="CI lower bound must exceed this gain %%")
    p.add_argument("--max-regress", type=float, default=0.5)
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--gain", type=float, help="gain %% for the bloat tax when --ab is absent")
    p.add_argument("--expect-dispatch", action="append", default=[], metavar="KERNEL>=N")
    p.add_argument("--dispatch-log", help="stderr with a [dispatch] line, or dispatch JSON")
    p.add_argument("--skip-hygiene", action="store_true")
    p.add_argument("--build-dir")
    p.add_argument("--json-out")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("batch-identity", help="C=1 vs C=8 parity")
    p.add_argument("--ref-logits")
    p.add_argument("--cand-logits")
    p.add_argument("--vocab", type=int)
    p.add_argument("--server", help="base URL of a running extensa serve")
    p.add_argument("--prompts", help="one prompt per line")
    p.add_argument("--model", default="extensa")
    p.add_argument("--concurrency", type=int, default=8)
    p.set_defaults(fn=cmd_batch_identity)

    p = sub.add_parser("evolve", help="MAP-Elites tuning loop")
    p.add_argument("--candidates", help="JSON list of {slug, hypothesis, patch?, mock_result?}")
    p.add_argument("--archive", default="evolve_archive.json")
    p.add_argument("--dead-ends", default="DEAD_ENDS.md")
    p.add_argument("--base", default="main")
    p.add_argument("--worktree-root", default="../extensa-evolve")
    p.add_argument("--stages", help="JSON {stage: {ms, sol_bw_pct}} for bottleneck ranking")
    p.add_argument("--bench-prompt-file", help="prompt file passed to bench_ab.py for every candidate")
    p.add_argument("--fetch-ideas", action="store_true")
    p.add_argument("--ideas-url", default=evolve.IDEAS_URL)
    p.add_argument("--execute", action="store_true", help="create worktrees and run (default dry-run)")
    p.add_argument("--allow-with-t3", action="store_true")
    p.set_defaults(fn=cmd_evolve)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "batch-identity" and not (args.server and args.prompts) and not (
            args.ref_logits and args.cand_logits and args.vocab):
        print("batch-identity needs --server+--prompts or --ref-logits+--cand-logits+--vocab", file=sys.stderr)
        return 2
    try:
        return args.fn(args)
    except (OSError, ValueError, KeyError, RuntimeError) as err:
        print(f"extensa-gate {args.cmd}: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
