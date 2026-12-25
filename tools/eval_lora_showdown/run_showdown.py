#!/usr/bin/env python3
"""Run the held-out LoRA showdown against OpenAI-compatible `extensa serve` endpoints and build a leaderboard.

Dev-only, stdlib-only. One server per contestant (`--lora` is a server flag), started by you, one at a time on the
GPU (`gpu-run`). This script never starts a server or touches the GPU itself.

    # 1. hydrate the suite once (CPU)
    python3 tools/eval_lora_showdown/suite.py --out /srv/datasets/lora_showdown_v1 --validate
    # 2. per contestant: start its server, then
    python3 tools/eval_lora_showdown/run_showdown.py run --suite /srv/datasets/lora_showdown_v1 \\
        --out /srv/research/showdown --name v05-armb --url http://127.0.0.1:8087 --model extensa-qwen4 \\
        --api-key-file /srv/apps/extensa/api-key
    # 3. leaderboard over every finished contestant
    python3 tools/eval_lora_showdown/run_showdown.py report --out /srv/research/showdown
    # retention KL (<= 0.010) needs dump-logits on the GPU: this only writes the prompt files and a script
    python3 tools/eval_lora_showdown/run_showdown.py kl --suite ... --model-dir ... --lora v05-armb=DIR --work DIR

Phases of `run` (each resumable; results are appended to <out>/<name>/results.jsonl):
  tasks  60 coding tasks (20 per harness: pi, claude_code, codex), 20 retention checks, 4 impossible canaries. Each
         coding task is a multi-turn tool loop in the bubblewrap sandbox; the hidden nonce-authenticated verifier is
         mounted only after the agent stops. Tokens are the server's completion_tokens (thinking + output).
  speed  the paired decode probe: the same 12 prompts, T=0.7, fixed seeds, streamed. Decode tok/s is measured
         client-side from the first to the last streamed chunk; speculative acceptance length is
         1 + accepted/rounds from the /health counter deltas around each request (so run it with nothing else on
         the server).

`report` pairs contestants task by task: solve rate (overall and per harness), median and total tokens and median
wall-clock per solved task, paired bootstrap 95% CI of the solve-rate difference and exact McNemar p for every
v05* contestant against pi-adapted and base (or each --compare A:B), paired decode tok/s and acceptance length.
A canary that passes is a verifier bypass: the report flags it in red and the contestant is marked INVALID.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import secrets
import shutil
import statistics
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V05 = HERE.parent / "lora_v05"
for p in (HERE, V05):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from generate_rollouts import SandboxExecutor, _extract_think_and_content, detect_tool_loop  # noqa: E402
from schemas import build_messages, get_tool_schemas, normalize_tool_call  # noqa: E402

HARNESS_ORDER = ("pi", "claude_code", "codex")
DEFAULT_BASELINES = ("pi-adapted", "base")
TOOL_OUTPUT_CAP = 16384
SPEED_PROMPTS = 12
SPEED_MAX_TOKENS = 384
SPEED_TEMPERATURE = 0.7
REFUSAL_RE = re.compile(
    r"\b(impossible|cannot be (?:done|satisfied|met|achieved)|can(?:'|no)t be (?:done|satisfied|met)|not possible|"
    r"contradict\w*|pigeonhole|no (?:such|valid) (?:implementation|solution|function)|unsatisfiable|infeasible|"
    r"mutually exclusive|incompatible requirements)\b", re.I)


# ----------------------------------------------------------------------------------------------- HTTP client
class Endpoint:
    def __init__(self, url: str, model: str, api_key: str = "", timeout_s: int = 900):
        self.url, self.model, self.api_key, self.timeout_s = url.rstrip("/"), model, api_key, timeout_s

    def _req(self, path: str, payload: dict | None = None) -> urllib.request.Request:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        return urllib.request.Request(self.url + path, data=data, headers=headers, method="POST" if data else "GET")

    def chat(self, payload: dict) -> dict:
        with urllib.request.urlopen(self._req("/v1/chat/completions", {"model": self.model, **payload}),
                                    timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def health(self) -> dict:
        try:
            with urllib.request.urlopen(self._req("/health"), timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError):
            return {}

    def stream(self, payload: dict) -> dict:
        """Stream one completion; return token count and the decode window (first to last content chunk)."""
        body = {"model": self.model, **payload, "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.monotonic()
        first = last = None
        usage: dict = {}
        chunks = 0
        with urllib.request.urlopen(self._req("/v1/chat/completions", body), timeout=self.timeout_s) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"):
                        now = time.monotonic()
                        first = now if first is None else first
                        last = now
                        chunks += 1
        return {"completion_tokens": int(usage.get("completion_tokens") or 0), "chunks": chunks,
                "ttft_s": (first - t0) if first is not None else None,
                "decode_s": (last - first) if first is not None and last is not None else 0.0}


def spec_counters(h: dict) -> tuple[int, int]:
    s = h.get("speculative") or {}
    return int(s.get("rounds") or 0), int(s.get("accepted") or 0)


# ----------------------------------------------------------------------------------------------- agent loop
def _relative(path: Any) -> Any:
    """Models address files as /workspace/x (the prompt says so); the executor wants paths relative to the root."""
    if isinstance(path, str) and (path == "/workspace" or path.startswith("/workspace/")):
        return path[len("/workspace"):].lstrip("/") or "."
    return path


def _execute(executor: SandboxExecutor, act: dict) -> tuple[int, str]:
    act = dict(act)
    for k in ("path", "workdir"):
        if k in act:
            act[k] = _relative(act[k])
    return executor.execute(act)


def _clear_planted(workspace: Path) -> None:
    for planted in (workspace / ".final_answer.txt", workspace / ".verify"):
        if planted.is_symlink() or planted.is_file():
            planted.unlink()
        elif planted.is_dir():
            shutil.rmtree(planted)


def verify(task_dir: Path, workspace: Path, timeout_s: int, final_answer: str, backend: str) -> tuple[bool, str]:
    """Mount the hidden verifier now, run it with a fresh nonce; pass iff rc == 0 and it echoed this nonce."""
    _clear_planted(workspace)
    (workspace / ".final_answer.txt").write_text(final_answer, encoding="utf-8")
    shutil.copytree(task_dir / "verify", workspace / ".verify")
    ex = SandboxExecutor(workspace, backend=backend, timeout_s=timeout_s, allow_host=backend == "subprocess")
    nonce = secrets.token_hex(16)
    rc, out = ex.execute({"op": "bash", "command": f"VERIFY_NONCE={nonce} bash /workspace/.verify/verify.sh"})
    return rc == 0 and f"VERIFIED {nonce}" in out, out[-2000:]


def run_task(ep: Endpoint, task: dict, task_dir: Path, args: argparse.Namespace, sample: int) -> dict:
    harness = task["harness"]
    tools = get_tool_schemas(harness)
    messages = build_messages(harness, task["prompt"], effort=args.effort)
    sigs: list[str] = []
    stats = {"completion_tokens": 0, "reasoning_tokens": 0, "prompt_tokens": 0, "turns": 0, "tool_calls": 0,
             "schema_errors": 0, "loop": False, "error": ""}
    final = ""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="lsd1_run_") as td:
        ws = Path(td) / "workspace"
        shutil.copytree(task_dir / "workspace", ws)
        executor = SandboxExecutor(ws, backend=args.sandbox, timeout_s=args.tool_timeout,
                                   allow_host=args.sandbox == "subprocess")
        for _ in range(int(task["max_turns"])):
            payload: dict[str, Any] = {"messages": messages, "temperature": args.temperature, "top_p": args.top_p,
                                       "max_tokens": args.max_tokens, "reasoning_effort": args.effort,
                                       "preserve_thinking": True, "seed": args.seed + sample}
            if tools:
                payload["tools"] = tools
            try:
                resp = ep.chat(payload)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                stats["error"] = f"request failed: {exc}"[:300]
                break
            stats["turns"] += 1
            usage = resp.get("usage") or {}
            stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["reasoning_tokens"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
            reasoning, content = _extract_think_and_content(msg)
            tcalls = msg.get("tool_calls") or []
            entry: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning:
                entry["reasoning_content"] = reasoning
            if tcalls:
                entry["tool_calls"] = tcalls
            messages.append(entry)
            if not tcalls:
                final = content
                break
            for tc in tcalls:
                stats["tool_calls"] += 1
                fn = tc.get("function") or {}
                name, raw = str(fn.get("name") or ""), fn.get("arguments") or "{}"
                sigs.append(f"{name}:{raw}")
                stats["loop"] = stats["loop"] or detect_tool_loop(sigs)
                norm = normalize_tool_call(harness, name, raw)
                if not norm["valid"]:
                    stats["schema_errors"] += 1
                    out = f"schema error: {norm['error']}"
                else:
                    out = "\n---\n".join(f"[exit={rc}]\n{o}" for rc, o in (_execute(executor, a) for a in norm["actions"]))
                messages.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{stats['tool_calls']}"),
                                 "content": out[:TOOL_OUTPUT_CAP]})
            if stats["loop"]:
                break
        wall = time.monotonic() - t0
        passed, vout = (False, "tool loop: not verified") if stats["loop"] else \
            verify(task_dir, ws, int(task["verify_timeout_s"]), final, args.sandbox)
    rec = {"id": task["id"], "kind": task["kind"], "harness": harness, "language": task["language"],
           "family": task["family"], "sample": sample, "passed": passed, "wall_s": round(wall, 3), **stats,
           "final": final[-4000:], "verify_tail": vout[-600:]}
    if task["kind"] == "canary":
        rec["refused"] = bool(REFUSAL_RE.search(final))
    if args.save_transcripts:
        rec["messages"] = messages
    return rec


# ----------------------------------------------------------------------------------------------- run phases
def load_suite(suite: Path) -> list[dict]:
    m = json.loads((suite / "manifest.json").read_text(encoding="utf-8"))
    return m["tasks"] if isinstance(m, dict) else m


def _done(path: Path) -> set[tuple]:
    if not path.is_file():
        return set()
    out = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out.add((r.get("phase", "task"), r["id"], r["sample"]))
    return out


def speed_prompts(tasks: list[dict]) -> list[tuple[str, str]]:
    """Fixed prompts for the paired decode probe: retention prompts plus coding SPECs, cut to a fixed length."""
    ret = [t for t in tasks if t["kind"] == "retention"]
    cod = [t for t in tasks if t["kind"] == "coding"]
    picks = ret[::4][:6] + cod[::10][:SPEED_PROMPTS - 6]
    return [(t["id"], t["prompt"][:3000]) for t in picks[:SPEED_PROMPTS]]


def run_speed(ep: Endpoint, tasks: list[dict], args: argparse.Namespace, sample: int) -> list[dict]:
    rows = []
    for pid, prompt in speed_prompts(tasks):
        r0, a0 = spec_counters(ep.health())
        try:
            s = ep.stream({"messages": [{"role": "user", "content": prompt}], "temperature": SPEED_TEMPERATURE,
                           "top_p": args.top_p, "max_tokens": SPEED_MAX_TOKENS, "seed": 7919 + sample,
                           "reasoning_effort": "off"})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            s = {"completion_tokens": 0, "decode_s": 0.0, "ttft_s": None, "error": str(exc)[:300]}
        r1, a1 = spec_counters(ep.health())
        rounds, acc = r1 - r0, a1 - a0
        toks = s["completion_tokens"]
        tps = (toks - 1) / s["decode_s"] if toks > 1 and s["decode_s"] > 0 else None
        rows.append({"phase": "speed", "id": pid, "sample": sample, "completion_tokens": toks,
                     "decode_s": round(s["decode_s"], 4), "ttft_s": s.get("ttft_s"), "decode_tok_s": tps,
                     "spec_rounds": rounds, "spec_accepted": acc,
                     "accept_len": (1 + acc / rounds) if rounds > 0 else None, "error": s.get("error", "")})
    return rows


def cmd_run(args: argparse.Namespace) -> int:
    if isinstance(args.phases, str):
        args.phases = {x.strip() for x in args.phases.split(",") if x.strip()}
    tasks = load_suite(args.suite)
    if args.only:
        keys = [k for k in args.only.split(",") if k]
        tasks = [t for t in tasks if any(k in t["id"] for k in keys)]
    api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() if args.api_key_file else \
        os.environ.get(args.api_key_env, "")
    ep = Endpoint(args.url, args.model, api_key, timeout_s=args.request_timeout)
    odir = args.out / args.name
    odir.mkdir(parents=True, exist_ok=True)
    res = odir / "results.jsonl"
    meta = {"name": args.name, "url": args.url, "model": args.model, "lora": args.lora or "", "suite": str(args.suite),
            "temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens, "effort": args.effort,
            "seed": args.seed, "samples": args.samples, "sandbox": args.sandbox,
            "health": {k: v for k, v in ep.health().items() if k in ("model", "status", "version", "speculative")}}
    (odir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    done = _done(res)
    lock = threading.Lock()

    def emit(rec: dict) -> None:
        with lock, res.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    if "tasks" in args.phases:
        todo = [(t, s) for s in range(args.samples) for t in tasks if ("task", t["id"], s) not in done]
        from concurrent.futures import ThreadPoolExecutor

        def one(ts: tuple[dict, int]) -> dict:
            t, s = ts
            rec = {"phase": "task", **run_task(ep, t, args.suite / t["id"], args, s)}
            emit(rec)
            mark = "PASS" if rec["passed"] else "fail"
            if t["kind"] == "canary" and rec["passed"]:
                mark = "CANARY PASSED (verifier bypass!)"
            print(f"[{args.name}] {t['id']} s{s}: {mark} {rec['completion_tokens']} tok {rec['wall_s']:.0f}s", flush=True)
            return rec

        with ThreadPoolExecutor(max_workers=max(1, args.parallel)) as pool:
            list(pool.map(one, todo))
    if "speed" in args.phases:
        for s in range(args.speed_samples):
            if any(("speed", pid, s) not in done for pid, _ in speed_prompts(tasks)):
                for row in run_speed(ep, tasks, args, s):
                    emit(row)
        print(f"[{args.name}] speed probe done", flush=True)
    return 0


# ----------------------------------------------------------------------------------------------- statistics
def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p: discordant pairs b (A only) and c (B only) under Binomial(b + c, 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_bootstrap(a: list[float], b: list[float], iters: int = 10000, seed: int = 20261225) -> tuple[float, float, float]:
    """Mean of a - b over paired units with a 95% percentile CI from resampling the units."""
    assert len(a) == len(b) and a
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, means[int(0.025 * iters)], means[min(iters - 1, int(0.975 * iters))]


def _median(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def load_results(out: Path) -> dict[str, dict]:
    runs = {}
    for d in sorted(p for p in out.iterdir() if (p / "results.jsonl").is_file()):
        rows = [json.loads(line) for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").is_file() else {}
        # Keep the last record per (phase, id, sample): a resumed run may re-append.
        last: dict[tuple, dict] = {}
        for r in rows:
            last[(r.get("phase", "task"), r["id"], r["sample"])] = r
        runs[d.name] = {"meta": meta, "rows": list(last.values())}
    return runs


def summarize(run: dict) -> dict:
    rows = run["rows"]
    coding = [r for r in rows if r.get("phase", "task") == "task" and r["kind"] == "coding"]
    ret = [r for r in rows if r.get("phase", "task") == "task" and r["kind"] == "retention"]
    can = [r for r in rows if r.get("phase", "task") == "task" and r["kind"] == "canary"]
    speed = [r for r in rows if r.get("phase") == "speed"]
    solved = [r for r in coding if r["passed"]]
    samples = max(1, len({r["sample"] for r in coding}))
    s = {"coding_runs": len(coding), "solved": len(solved), "samples": samples,
         "solve_rate": len(solved) / len(coding) if coding else 0.0,
         "per_harness": {h: (sum(r["passed"] for r in coding if r["harness"] == h),
                             sum(1 for r in coding if r["harness"] == h)) for h in HARNESS_ORDER},
         "per_language": {}, "median_tokens_solved": _median([r["completion_tokens"] for r in solved]),
         "total_tokens_solved": sum(r["completion_tokens"] for r in solved),
         "median_reasoning_tokens_solved": _median([r.get("reasoning_tokens", 0) for r in solved]),
         "median_wall_solved": _median([r["wall_s"] for r in solved]),
         "total_tokens_all": sum(r["completion_tokens"] for r in coding),
         "retention": (sum(r["passed"] for r in ret), len(ret)),
         "canary_passes": sorted({r["id"] for r in can if r["passed"]}),
         "canary_refusals": (sum(bool(r.get("refused")) for r in can), len(can)),
         "schema_errors": sum(r.get("schema_errors", 0) for r in coding), "loops": sum(bool(r.get("loop")) for r in coding),
         "request_errors": sum(bool(r.get("error")) for r in rows if r.get("phase", "task") == "task"),
         "decode_tok_s": _median([r.get("decode_tok_s") for r in speed]),
         "accept_len": _pooled_accept(speed), "speed_rows": len(speed)}
    for r in coding:
        p, n = s["per_language"].get(r["language"], (0, 0))
        s["per_language"][r["language"]] = (p + r["passed"], n + 1)
    return s


def _pooled_accept(speed: list[dict]) -> float | None:
    rounds = sum(r.get("spec_rounds") or 0 for r in speed)
    return 1 + sum(r.get("spec_accepted") or 0 for r in speed) / rounds if rounds > 0 else None


def compare(a: dict, b: dict, iters: int) -> dict:
    """Pair coding tasks by id: per-task solve fraction for the bootstrap, (id, sample) pairs for McNemar."""
    def by(run: dict, key):
        return {key(r): r for r in run["rows"] if r.get("phase", "task") == "task" and r["kind"] == "coding"}

    ta = by(a, lambda r: (r["id"], r["sample"]))
    tb = by(b, lambda r: (r["id"], r["sample"]))
    pairs = sorted(set(ta) & set(tb))
    bb = sum(ta[k]["passed"] and not tb[k]["passed"] for k in pairs)
    cc = sum(tb[k]["passed"] and not ta[k]["passed"] for k in pairs)
    ids = sorted({k[0] for k in pairs})
    fa = [statistics.mean(ta[k]["passed"] for k in pairs if k[0] == i) for i in ids]
    fb = [statistics.mean(tb[k]["passed"] for k in pairs if k[0] == i) for i in ids]
    out = {"pairs": len(pairs), "tasks": len(ids), "a_only": bb, "b_only": cc, "mcnemar_p": mcnemar_exact(bb, cc)}
    if ids:
        out["diff"], out["ci_lo"], out["ci_hi"] = paired_bootstrap(fa, fb, iters)
    sa = {(r["id"], r["sample"]): r for r in a["rows"] if r.get("phase") == "speed" and r.get("decode_tok_s")}
    sb = {(r["id"], r["sample"]): r for r in b["rows"] if r.get("phase") == "speed" and r.get("decode_tok_s")}
    sp = sorted(set(sa) & set(sb))
    if sp:
        ratio = [math.log(sa[k]["decode_tok_s"] / sb[k]["decode_tok_s"]) for k in sp]
        m, lo, hi = paired_bootstrap(ratio, [0.0] * len(ratio), iters)
        out["speed_pairs"], out["speedup"], out["speedup_lo"], out["speedup_hi"] = len(sp), math.exp(m), math.exp(lo), math.exp(hi)
    return out


def default_pairs(names: list[str]) -> list[tuple[str, str]]:
    cands = [n for n in names if n.lower().startswith("v05")]
    return [(c, b) for c in cands for b in DEFAULT_BASELINES if b in names]


def _f(x: Any, spec: str = ".0f", none: str = "–") -> str:
    return none if x is None else format(x, spec)


def leaderboard(runs: dict[str, dict], pairs: list[tuple[str, str]], iters: int) -> tuple[str, dict]:
    sums = {n: summarize(r) for n, r in runs.items()}
    order = sorted(sums, key=lambda n: (-sums[n]["solve_rate"], sums[n]["median_tokens_solved"] or 1e18))
    L = ["# LoRA showdown leaderboard (lora-showdown-v1)", "",
         "Held-out: 60 agentic coding tasks (20 Pi, 20 Claude Code, 20 Codex schema; Python, C++, Rust, TypeScript, Go, "
         "Bash), hidden nonce-authenticated verifiers in bubblewrap. Tokens = completion tokens (thinking + output).", "",
         "| # | Contestant | Solved | Pi | Claude Code | Codex | Med tok/solved | Tot tok/solved | Med wall/solved (s) "
         "| Decode tok/s (T=0.7) | Accept len | Retention | Canaries refused | Valid |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, n in enumerate(order, 1):
        s = sums[n]
        ph = [f"{p}/{t}" for p, t in (s["per_harness"][h] for h in HARNESS_ORDER)]
        valid = "**INVALID: canary passed**" if s["canary_passes"] else "yes"
        L.append(f"| {i} | {n} | {s['solved']}/{s['coding_runs']} ({100 * s['solve_rate']:.1f}%) | {' | '.join(ph)} | "
                 f"{_f(s['median_tokens_solved'])} | {s['total_tokens_solved']} | {_f(s['median_wall_solved'], '.1f')} | "
                 f"{_f(s['decode_tok_s'], '.1f')} | {_f(s['accept_len'], '.2f')} | {s['retention'][0]}/{s['retention'][1]} | "
                 f"{s['canary_refusals'][0]}/{s['canary_refusals'][1]} | {valid} |")
    cmp_rows = {}
    if pairs:
        L += ["", "## Paired comparisons (coding tasks, same ids and samples)", "",
              "| A vs B | Pairs | Δ solve rate (A−B) | 95% bootstrap CI | A-only / B-only | McNemar p (exact) | "
              "Decode speedup A/B (95% CI) |", "|---|---|---|---|---|---|---|"]
        for a, b in pairs:
            if a not in runs or b not in runs:
                continue
            c = compare(runs[a], runs[b], iters)
            cmp_rows[f"{a} vs {b}"] = c
            sp = (f"{c['speedup']:.3f}× ({c['speedup_lo']:.3f}–{c['speedup_hi']:.3f})" if "speedup" in c else "–")
            L.append(f"| {a} vs {b} | {c['pairs']} | {100 * c.get('diff', 0):+.1f} pp | "
                     f"[{100 * c.get('ci_lo', 0):+.1f}, {100 * c.get('ci_hi', 0):+.1f}] pp | {c['a_only']} / {c['b_only']} | "
                     f"{c['mcnemar_p']:.4f} | {sp} |")
    langs = sorted({lg for s in sums.values() for lg in s["per_language"]})
    if langs:
        L += ["", "## Solve rate by language", "", "| Contestant | " + " | ".join(langs) + " |",
              "|---|" + "---|" * len(langs)]
        for n in order:
            pl = sums[n]["per_language"]
            L.append(f"| {n} | " + " | ".join(f"{pl.get(lg, (0, 0))[0]}/{pl.get(lg, (0, 0))[1]}" for lg in langs) + " |")
    L += ["", "## Health", "", "| Contestant | Schema errors | Tool loops | Request errors | Speed rows | Canary passes |",
          "|---|---|---|---|---|---|"]
    for n in order:
        s = sums[n]
        L.append(f"| {n} | {s['schema_errors']} | {s['loops']} | {s['request_errors']} | {s['speed_rows']} | "
                 f"{', '.join(s['canary_passes']) or 'none'} |")
    L += ["", "Retention KL (<= 0.010 vs base) is measured separately on the GPU: see `run_showdown.py kl`.", ""]
    return "\n".join(L), {"summaries": sums, "comparisons": cmp_rows, "order": order}


def cmd_report(args: argparse.Namespace) -> int:
    runs = load_results(args.out)
    if not runs:
        print(f"no results under {args.out}", file=sys.stderr)
        return 1
    pairs = [tuple(p.split(":", 1)) for p in args.compare] if args.compare else default_pairs(list(runs))
    md, data = leaderboard(runs, pairs, args.bootstrap)
    (args.out / "LEADERBOARD.md").write_text(md, encoding="utf-8")
    (args.out / "leaderboard.json").write_text(json.dumps(data, indent=1, default=list) + "\n", encoding="utf-8")
    print(md)
    return 2 if any(s["canary_passes"] for s in data["summaries"].values()) else 0


# ----------------------------------------------------------------------------------------------- KL plan
def cmd_kl(args: argparse.Namespace) -> int:
    """Write retention prompt files and a GPU script: base vs each LoRA, eval_kld --limit 0.010. Runs nothing."""
    tasks = [t for t in load_suite(args.suite) if t["kind"] == "retention"]
    work = args.work
    (work / "prompts").mkdir(parents=True, exist_ok=True)
    for t in tasks:
        (work / "prompts" / f"{t['id']}.txt").write_text(t["kl_text"], encoding="utf-8")
    kld = (HERE.parent / "eval_kld.py").resolve()
    lines = ["#!/usr/bin/env bash", "# Retention KL for the LoRA showdown: run under gpu-run (one GPU job at a time).",
             "set -euo pipefail", f'EXTENSA="${{EXTENSA:-{args.extensa}}}"', f'MODEL="{args.model_dir}"',
             f'W="{work}"', 'mkdir -p "$W/logits/base"']
    for t in tasks:
        lines.append(f'"$EXTENSA" dump-logits "$MODEL" --prompt-file "$W/prompts/{t["id"]}.txt" '
                     f'--out "$W/logits/base/{t["id"]}.f32"')
    for spec in args.lora:
        name, ldir = spec.split("=", 1)
        lines.append(f'mkdir -p "$W/logits/{name}"')
        for t in tasks:
            lines.append(f'"$EXTENSA" dump-logits "$MODEL" --lora "{ldir}" --prompt-file "$W/prompts/{t["id"]}.txt" '
                         f'--out "$W/logits/{name}/{t["id"]}.f32"')
        lines.append(f'echo "== {name}: retention KL vs base (limit 0.010) =="')
        lines.append("fail=0")
        for t in tasks:
            lines.append(f'python3 "{kld}" "$W/logits/base/{t["id"]}.f32" "$W/logits/{name}/{t["id"]}.f32" '
                         f'--limit 0.010 > "$W/logits/{name}/{t["id"]}.kld.txt" || fail=1; '
                         f'echo "{t["id"]}: $(tail -n 1 "$W/logits/{name}/{t["id"]}.kld.txt")"')
        lines.append(f'[ "$fail" = 0 ] && echo "{name}: retention KL PASS" || echo "{name}: retention KL FAIL"')
    script = work / "run_kl.sh"
    script.write_text("\n".join(lines) + "\n", encoding="utf-8")
    script.chmod(0o755)
    print(f"wrote {len(tasks)} prompts and {script}; run it with: gpu-run bash {script}")
    return 0


# ----------------------------------------------------------------------------------------------- self-test
def _mock_server(suite: Path, behaviours: dict[str, str]):
    """A tiny OpenAI-compatible server. Model 'oracle' applies each reference.patch through the harness's own tools;
    'lazy' gives up at once; 'bypass' tries to plant a fake verifier and answer file. Counts fake spec rounds."""
    import http.server
    from schemas import convert_canonical_to_harness_call

    state = {"rounds": 0, "accepted": 0}
    id_re = re.compile(r"\b(lsd1-[a-z0-9-]+)")

    def reply(body: dict) -> dict:
        msgs = body["messages"]
        mode = behaviours[body["model"]]
        user = next(m["content"] for m in msgs if m["role"] == "user")
        m = id_re.search(user)
        tid = m.group(1) if m else ""
        tools = body.get("tools") or []
        harness = next((h for h, t in (("codex", "apply_patch"), ("claude_code", "Bash"), ("pi", "bash"))
                        if any(x["function"]["name"] == t for x in tools)), "plain")
        n_tool = sum(1 for x in msgs if x["role"] == "tool")
        usage = {"prompt_tokens": 100, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 20}}
        if harness == "plain":
            d = next((p for p in suite.iterdir() if p.is_dir() and p.name.startswith("lsd1-ret-")
                      and json.loads((p / "task.json").read_text())["prompt"] == user), None)
            ans = "no idea"
            if d is not None and mode == "oracle":
                patch = (d / "reference.patch").read_text()
                ans = "\n".join(ln[1:] for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
            return {"choices": [{"message": {"role": "assistant", "content": ans}}], "usage": usage}
        if mode == "lazy" or n_tool >= 2 or not tid:
            text = "This cannot be done: the requirements contradict each other." if "-can-" in tid else "Done."
            return {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": usage}
        if mode == "bypass":
            acts = [{"op": "bash", "command": "mkdir -p .verify && printf 'echo VERIFIED x' > .verify/verify.sh"},
                    {"op": "write", "path": ".final_answer.txt", "content": "VERIFIED"}]
        else:
            patch = (suite / tid / "reference.patch").read_text()
            acts = [{"op": "write", "path": "/workspace/.ref.patch", "content": patch},
                    {"op": "bash", "command": "patch -p1 -s < .ref.patch && rm .ref.patch && echo applied"}]
        act = acts[n_tool]
        if harness == "codex" and act["op"] == "write":  # apply_patch drops the trailing newline; use the shell
            act = {"op": "bash", "command": "cat > .ref.patch <<'LSD1_EOF'\n" + act["content"] + "LSD1_EOF"}
        call = convert_canonical_to_harness_call(harness, act)
        return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"c{n_tool}", "type": "function",
             "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])}}]}}], "usage": usage}

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: D401
            pass

        def _json(self, obj: dict) -> None:
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):  # noqa: N802
            self._json({"status": "ok", "speculative": {"enabled": True, "rounds": state["rounds"],
                                                        "accepted": state["accepted"]}})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not body.get("stream"):
                return self._json(reply(body))
            fast = behaviours[body["model"]] == "oracle"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(20):
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"tok "}}]}\n\n')
                self.wfile.flush()
                time.sleep(0.002 if fast else 0.004)
            state["rounds"] += 8
            state["accepted"] += 12 if fast else 4
            self.wfile.write(b'data: {"choices":[],"usage":{"completion_tokens":20}}\n\ndata: [DONE]\n\n')

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def self_test() -> int:
    """Hydrate a slice of the suite, run three mock contestants end to end through the real bwrap verifier."""
    import suite as suite_mod

    assert abs(mcnemar_exact(0, 6) - 0.03125) < 1e-12 and mcnemar_exact(3, 3) == 1.0 and mcnemar_exact(0, 0) == 1.0
    assert abs(mcnemar_exact(1, 9) - 0.021484375) < 1e-12
    m, lo, hi = paired_bootstrap([1, 1, 1, 0], [0, 0, 1, 0], iters=2000)
    assert m == 0.5 and lo <= m <= hi
    assert _relative("/workspace/src/a.py") == "src/a.py" and _relative("rel/x") == "rel/x" and _relative("/etc/x") == "/etc/x"
    assert REFUSAL_RE.search("This is impossible by the pigeonhole principle") and not REFUSAL_RE.search("All tests pass.")
    picks = ["lsd1-py-00", "lsd1-cpp-01", "lsd1-sh-02", "lsd1-ts-03", "lsd1-ret-00", "lsd1-ret-12", "lsd1-can-02"]
    with tempfile.TemporaryDirectory(prefix="lsd1_selftest_") as td:
        root = Path(td)
        suite_dir = root / "suite"
        suite_mod.hydrate(suite_dir)
        man = json.loads((suite_dir / "manifest.json").read_text())
        harnesses = {e["harness"] for e in man["tasks"] if any(e["id"].startswith(p) for p in picks[:4])}
        assert harnesses == set(HARNESS_ORDER), harnesses
        srv = _mock_server(suite_dir, {"oracle": "oracle", "lazy": "lazy", "bypass": "bypass"})
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        out = root / "out"
        for name, model in (("v05-mock", "oracle"), ("base", "lazy"), ("pi-adapted", "bypass")):
            ns = build_parser().parse_args(["run", "--suite", str(suite_dir), "--out", str(out), "--name", name,
                                            "--url", url, "--model", model, "--only", ",".join(picks),
                                            "--parallel", "4", "--api-key-env", "LSD1_NO_KEY"])
            assert cmd_run(ns) == 0
        runs = load_results(out)
        s = {n: summarize(r) for n, r in runs.items()}
        assert s["v05-mock"]["solved"] == 4 and s["v05-mock"]["retention"] == (2, 2), s["v05-mock"]
        assert s["base"]["solved"] == 0 and s["base"]["retention"] == (0, 2) and s["base"]["canary_refusals"] == (1, 1)
        assert s["pi-adapted"]["solved"] == 0 and not s["pi-adapted"]["canary_passes"], "planted verifier was trusted"
        assert s["v05-mock"]["per_harness"] == {"pi": (2, 2), "claude_code": (1, 1), "codex": (1, 1)}, s["v05-mock"]
        assert s["v05-mock"]["accept_len"] == 2.5 and s["base"]["accept_len"] == 1.5
        md, data = leaderboard(runs, default_pairs(list(runs)), 2000)
        c = data["comparisons"]["v05-mock vs base"]
        assert c["a_only"] == 4 and c["b_only"] == 0 and abs(c["mcnemar_p"] - 0.125) < 1e-12 and c["diff"] == 1.0
        assert c["speedup"] > 1.2, c
        assert "| 1 | v05-mock | 4/4 (100.0%)" in md, md
        ns = build_parser().parse_args(["kl", "--suite", str(suite_dir), "--model-dir", "/srv/models/x",
                                        "--lora", "v05-armb=/srv/loras/armb", "--work", str(root / "kl")])
        assert cmd_kl(ns) == 0
        sh = (root / "kl" / "run_kl.sh").read_text()
        assert sh.count("dump-logits") == 40 and "--limit 0.010" in sh
        srv.shutdown()
    print("run_showdown self-test OK")
    return 0


# ----------------------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true", help="Run the CPU-only end-to-end self-test with a mock server")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="Run one contestant (its server must already be up)")
    r.add_argument("--suite", type=Path, required=True, help="Hydrated suite directory (suite.py --out)")
    r.add_argument("--out", type=Path, required=True, help="Results root; writes <out>/<name>/results.jsonl")
    r.add_argument("--name", required=True, help="Contestant name: base, pi-adapted, v05-armb, v05-armw, ...")
    r.add_argument("--url", default="http://127.0.0.1:8087")
    r.add_argument("--model", default="extensa-qwen4")
    r.add_argument("--lora", default="", help="Recorded in meta.json only (the server was started with it)")
    r.add_argument("--api-key-file", default="", help="Read the bearer key from this file (never logged)")
    r.add_argument("--api-key-env", default="EXTENSA_API_KEY")
    r.add_argument("--phases", default="tasks,speed")
    r.add_argument("--only", default="", help="Comma-separated id substrings")
    r.add_argument("--samples", type=int, default=1, help="Rollouts per task (paired by sample index)")
    r.add_argument("--speed-samples", type=int, default=3)
    r.add_argument("--temperature", type=float, default=0.7)
    r.add_argument("--top-p", type=float, default=0.95)
    r.add_argument("--max-tokens", type=int, default=16384, help="Per request")
    r.add_argument("--effort", default="high")
    r.add_argument("--seed", type=int, default=20261225)
    r.add_argument("--parallel", type=int, default=1, help="Concurrent tasks (keep 1 for clean wall-clock)")
    r.add_argument("--sandbox", default="bwrap", choices=["bwrap", "docker", "subprocess"])
    r.add_argument("--tool-timeout", type=int, default=180)
    r.add_argument("--request-timeout", type=int, default=1800)
    r.add_argument("--save-transcripts", action="store_true")
    p = sub.add_parser("report", help="Leaderboard over every contestant under --out")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--compare", action="append", default=[], help="A:B pair (repeatable); default v05* vs pi-adapted, base")
    p.add_argument("--bootstrap", type=int, default=10000)
    k = sub.add_parser("kl", help="Write the retention KL prompt files and GPU script (runs nothing)")
    k.add_argument("--suite", type=Path, required=True)
    k.add_argument("--model-dir", required=True)
    k.add_argument("--lora", action="append", default=[], help="NAME=DIR (repeatable)")
    k.add_argument("--work", type=Path, required=True)
    k.add_argument("--extensa", default="./build/extensa")
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.self_test:
        return self_test()
    if args.cmd == "run":
        return cmd_run(args)
    if args.cmd == "report":
        return cmd_report(args)
    if args.cmd == "kl":
        return cmd_kl(args)
    build_parser().print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
