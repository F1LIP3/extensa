#!/usr/bin/env python3
"""Rigorous multi-axis, statistically airtight evaluator for Extensa (Mistral 5 & Qwen4).

Compares one or more named server configurations against a baseline (including an
automatic repeat-noise gate `Base_rep` vs `Base`) across all ship-gate axes:
  - Target modes: Base AND LoRA (and optional extra server flags per arm)
  - Reasoning effort: thinking ON (`high`) AND thinking OFF (`low` / `off`)
  - Sampling regimes: Strict (`T=0.0`) AND Normal (`T=0.7`)
  - Domains: 6 coding languages (bash, cpp, go, python, rust, typescript)
    + retention-code + retention-math + optional chat prompts (N >= 60-100)

Statistical & determinism gates built in:
  - Exact greedy output-hash match rate at T=0.0 between Base_rep and Base
  - Paired bootstrap 95% CIs (20,000 resamples) + two-sided p_boot on both
    tok/rnd (ratio-of-sums) and wall-clock tok/s
  - Paired Wilcoxon signed-rank p-value, exact sign-test p-value, Win/Tie/Loss,
    paired t-stat, and median per-prompt % delta
  - Leave-one-out (LOO) outlier sensitivity (drops #1 largest-gain prompt and
    flags [OUTLIER-DRIVEN] if the win collapses)
  - Repeat-noise floor calibration (Base_rep vs Base): reports observed drift,
    per-prompt noise SD, SE, and 80%-power minimum detectable effect (MDE)
  - Incremental JSON checkpointing + standalone `--analyze-only` mode.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shlex
import signal
import statistics
import subprocess
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CHAT6: List[Tuple[str, str, int, str]] = [
    ("chat_coding_1", "chat", 100, "Write a clean C++20 lock-free single-producer single-consumer ring buffer with acquire-release atomics and explain why each memory ordering is sufficient."),
    ("chat_coding_2", "chat", 101, "Implement a Python iterator that merges K sorted streams lazily using heapq, handles duplicate keys deterministically, and includes concise type annotations."),
    ("chat_tech_1", "chat", 102, "Explain the practical differences between PCIe Gen5 x8 and Gen4 x16 for GPU-CPU expert offloading under memory-bandwidth contention."),
    ("chat_tech_2", "chat", 103, "How does CUDA Programmatic Dependent Launch reduce inter-kernel tail latency, and when can prefetching before the wait hurt performance?"),
    ("chat_reason_1", "chat", 104, "A scheduler dispatches speculative batches of length V where verification cost is 8 + 1.1*V ms and expected accepted tokens are 1 + 0.7*(V-1) for V <= 4 and 3.1 + 0.3*(V-4) for V > 4. Which integer V from 1 to 8 maximizes tokens per second? Show the arithmetic."),
    ("chat_creative_1", "chat", 105, "Write a short, crisp opening scene set in an alpine weather observatory during the first sensor blackout of winter."),
]


def load_prompts(
    showdown_dir: Path,
    n_per_lang: int = 8,
    n_ret_code: int = 6,
    n_ret_math: int = 6,
    n_chat: int = 6,
    max_workspace_chars: int = 10000,
) -> List[Tuple[str, str, int, str]]:
    prompts: List[Tuple[str, str, int, str]] = list(CHAT6[: max(0, min(n_chat, len(CHAT6)))])
    manifest = json.loads((showdown_dir / "manifest.json").read_text(encoding="utf-8"))

    by_lang: Dict[str, List[dict]] = defaultdict(list)
    ret_code: List[dict] = []
    ret_math: List[dict] = []
    for t in manifest["tasks"]:
        kind = t.get("kind")
        if kind == "coding":
            by_lang[t.get("language", "other")].append(t)
        elif kind == "retention":
            if t.get("language") == "math" or t.get("category") == "retention-math":
                ret_math.append(t)
            else:
                ret_code.append(t)

    selected: List[Tuple[dict, str]] = []
    for lang in sorted(by_lang.keys()):
        for t in by_lang[lang][:n_per_lang]:
            selected.append((t, lang))
    for t in ret_code[:n_ret_code]:
        selected.append((t, "ret_code"))
    for t in ret_math[:n_ret_math]:
        selected.append((t, "ret_math"))

    for idx, (t, cat) in enumerate(selected):
        tid = t["id"]
        ws = showdown_dir / tid / "workspace"
        parts = [f"Task: {tid} ({cat}). Read the repository files below and output the complete fix / implementation cleanly.\n"]
        total_chars = 0
        if ws.is_dir():
            for p in sorted(ws.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(ws)
                if any(seg.startswith(".") or seg in ("node_modules", "__pycache__", "target") for seg in rel.parts):
                    continue
                try:
                    txt = p.read_text(errors="ignore")
                except Exception:
                    continue
                if total_chars + len(txt) > max_workspace_chars:
                    txt = txt[: max(0, max_workspace_chars - total_chars)]
                if txt:
                    parts.append(f"### File: {rel}\n```\n{txt}\n```\n")
                    total_chars += len(txt)
                if total_chars >= max_workspace_chars:
                    break
        elif t.get("prompt"):
            parts = [str(t["prompt"])[:max_workspace_chars]]
        if ws.is_dir():
            parts.append("Provide a clear diagnosis and the complete corrected code.")
        prompts.append((tid, cat, 1000 + idx, "\n".join(parts)))
    return prompts


def http_get_json(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_awake(base_url: str, proc: subprocess.Popen, timeout: float = 300.0) -> dict:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"extensa serve exited early with code {proc.returncode}")
        try:
            m = http_get_json(f"{base_url}/metrics", timeout=2.0)
            if m.get("status") == "awake":
                return m
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("Timed out waiting for /metrics status=awake")


def wait_ple_warm(log_path: Path, max_wait_s: float = 25.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        try:
            txt = log_path.read_text(errors="ignore")
            if "PLE: RAM-resident" in txt:
                return True
            if "PLE:" not in txt and time.monotonic() - t0 > 2.0:
                return False
        except Exception:
            pass
        time.sleep(0.3)
    return False


def stream_one(
    base_url: str,
    model_name: str,
    model_type: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    seed: int,
    effort: str,
    min_p: float = 0.005,
    timeout: float = 300.0,
) -> dict:
    m0 = http_get_json(f"{base_url}/metrics")
    sp0 = m0.get("speculative", {})
    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "reasoning_effort": effort,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if temperature == 0.0:
        payload["top_p"] = 1.0
        payload["top_k"] = 1
    else:
        payload["top_p"] = 0.95
        if min_p > 0.0:
            payload["min_p"] = min_p
    if model_type == "qwen4" and effort == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_req = time.monotonic()
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    usage: dict = {}
    out_chunks: List[str] = []
    reas_chunks: List[str] = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            ch = ev.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning_content") or ""
                if c or r:
                    now = time.monotonic()
                    if t_first is None:
                        t_first = now
                    t_last = now
                    if c:
                        out_chunks.append(c)
                    if r:
                        reas_chunks.append(r)
    if t_last is None:
        t_last = time.monotonic()
    m1 = http_get_json(f"{base_url}/metrics")
    sp1 = m1.get("speculative", {})
    d_rounds = int(sp1.get("rounds", 0) - sp0.get("rounds", 0))
    d_acc = int(sp1.get("accepted", 0) - sp0.get("accepted", 0))
    tpr = (1.0 + d_acc / d_rounds) if d_rounds > 0 else 1.0
    comp = int(usage.get("completion_tokens", 0))
    dec_s = max(1e-6, t_last - (t_first or t_req))
    ttft_s = max(0.0, (t_first or t_last) - t_req)
    dec_tok = max(1, comp - 1) if comp > 1 else comp
    full_text = "".join(reas_chunks) + "\x1f" + "".join(out_chunks)
    out_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
    return {
        "comp_tok": comp,
        "ttft_s": round(ttft_s, 4),
        "dec_s": round(dec_s, 4),
        "tok_s": round(dec_tok / dec_s, 2),
        "rounds": d_rounds,
        "accepted": d_acc,
        "tpr": round(tpr, 4),
        "out_sha": out_sha,
    }


def agg_tpr(items: List[dict]) -> float:
    rnd = sum(i["rounds"] for i in items)
    return (1.0 + sum(i["accepted"] for i in items) / rnd) if rnd > 0 else 1.0


def agg_tps(items: List[dict]) -> float:
    sec = sum(i["dec_s"] for i in items)
    tok = sum(max(1, i["comp_tok"] - 1) if i["comp_tok"] > 1 else i["comp_tok"] for i in items)
    return (tok / sec) if sec > 0 else 0.0


def parse_arm_spec(spec: str) -> Tuple[str, List[str], Dict[str, str]]:
    """Parse `name=cli_and_env` where tokens like KEY=VAL become env overrides and other tokens are CLI args."""
    if "=" not in spec:
        return spec, [], {}
    name, rest = spec.split("=", 1)
    cli_args: List[str] = []
    env_overrides: Dict[str, str] = {}
    for tok in shlex.split(rest):
        if "=" in tok and not tok.startswith("-") and tok.split("=", 1)[0].isupper():
            k, v = tok.split("=", 1)
            env_overrides[k] = v
        else:
            cli_args.append(tok)
    return name, cli_args, env_overrides


def run_arm(
    args: argparse.Namespace,
    target_name: str,
    lora_path: str,
    arm_name: str,
    arm_cli: List[str],
    arm_env: Dict[str, str],
    prompts: List[Tuple[str, str, int, str]],
    efforts: List[str],
    temps: List[float],
) -> dict:
    cmd = [
        args.extensa_bin, "serve", args.model,
        "--host", "127.0.0.1", "--port", str(args.port),
        "--ctx", str(args.ctx), "--kv-mode", args.kv_mode,
        "--effort", efforts[0], "--prefix-cache-disk-mib", "0",
    ]
    if args.warm_profile:
        prof_copy = Path(args.log_dir) / f"profile_{target_name}_{arm_name.replace('/', '_')}.bin"
        prof_copy.parent.mkdir(parents=True, exist_ok=True)
        prof_copy.write_bytes(Path(args.warm_profile).read_bytes())
        cmd += ["--expert-profile", str(prof_copy)]
    if lora_path:
        cmd += ["--lora", lora_path]
    if args.extra_args:
        cmd += shlex.split(args.extra_args)
    cmd += arm_cli

    env = os.environ.copy()
    env["EXTENSA_DETERMINISTIC_PREFILL"] = "1" if args.det_prefill else "0"
    if args.model_type == "mistral5":
        env.setdefault("CUDA_MODULE_LOADING", "EAGER")
        env.setdefault("EXTENSA_Q6_DP4A", "0")
    else:
        env["EXTENSA_SUFFIX_CACHE"] = str(args.suffix_cache)
        env["EXTENSA_DFLASH_TREE"] = str(args.dflash_tree)
    if args.xdg_cache_home:
        env["XDG_CACHE_HOME"] = args.xdg_cache_home
    env.update(arm_env)

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_name = f"serve_{target_name}_{arm_name.replace('/', '_')}.log"
    log_path = log_dir / safe_name
    log_f = open(log_path, "w", encoding="utf-8")

    print(f"\n=== [{target_name} | {arm_name}] cmd={' '.join(cmd)} ===", flush=True)
    t_start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, preexec_fn=os.setsid)
    base_url = f"http://127.0.0.1:{args.port}"
    cells: Dict[str, dict] = {}
    try:
        wait_awake(base_url, proc)
        stream_one(base_url, args.model_type, args.model_type, "Hello.", 16, 0.0, 1, efforts[0], args.min_p)
        if args.model_type == "qwen4" and args.wait_ple_sec > 0:
            if wait_ple_warm(log_path, max_wait_s=args.wait_ple_sec):
                stream_one(base_url, args.model_type, args.model_type, "Warmup check.", 16, 0.0, 2, efforts[0], args.min_p)
        elif args.warmup_prompts > 0:
            for wi in range(args.warmup_prompts):
                stream_one(base_url, args.model_type, args.model_type,
                           f"Write a short 3-line Python helper #{wi} to sum squares.", 32, 0.0, 10 + wi, efforts[0], args.min_p)

        for effort in efforts:
            for temp in temps:
                cell_key = f"{effort}_T{temp}"
                per_prompt_runs: List[List[dict]] = [[] for _ in prompts]
                for rep in range(args.repeats):
                    seed_offset = rep * 10000
                    for idx, (pid, cat, seed, text) in enumerate(prompts):
                        r = stream_one(base_url, args.model_type, args.model_type,
                                       text, args.max_tokens, temp, seed + seed_offset, effort, args.min_p)
                        r["id"] = pid
                        r["cat"] = cat
                        per_prompt_runs[idx].append(r)

                items: List[dict] = []
                for idx, (pid, cat, _seed, _text) in enumerate(prompts):
                    reps = per_prompt_runs[idx]
                    if len(reps) == 1:
                        items.append(reps[0])
                    else:
                        tot_r = sum(x["rounds"] for x in reps)
                        tot_a = sum(x["accepted"] for x in reps)
                        tot_tok = sum(x["comp_tok"] for x in reps)
                        tot_dec_tok = sum(max(1, x["comp_tok"] - 1) if x["comp_tok"] > 1 else x["comp_tok"] for x in reps)
                        tot_s = sum(x["dec_s"] for x in reps)
                        items.append({
                            "id": pid,
                            "cat": cat,
                            "comp_tok": tot_tok / len(reps),
                            "dec_s": round(tot_s / len(reps), 4),
                            "tok_s": round(tot_dec_tok / max(1e-6, tot_s), 2),
                            "rounds": tot_r,
                            "accepted": tot_a,
                            "tpr": round((1.0 + tot_a / tot_r) if tot_r > 0 else 1.0, 4),
                            "out_sha": reps[0]["out_sha"],
                            "reps": reps,
                        })

                a_tpr = agg_tpr(items)
                a_tps = agg_tps(items)
                tot_s = sum(i["dec_s"] for i in items) * args.repeats
                cells[cell_key] = {
                    "effort": effort,
                    "temp": temp,
                    "repeats": args.repeats,
                    "agg_tpr": round(a_tpr, 4),
                    "agg_tok_s": round(a_tps, 2),
                    "tot_s": round(tot_s, 2),
                    "items": items,
                }
                print(
                    f"  {cell_key:11s}: {a_tps:6.1f} tok/s | {a_tpr:.4f} tok/rnd "
                    f"({len(items)}p x {args.repeats}r in {tot_s:.1f}s)",
                    flush=True,
                )
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        time.sleep(1.5)

    return {
        "target": target_name,
        "lora": lora_path,
        "name": arm_name,
        "cli": arm_cli,
        "env": arm_env,
        "wall_s": round(time.monotonic() - t_start, 1),
        "cells": cells,
    }


def wilcoxon_p(diffs: List[float]) -> float:
    nz = [(abs(d), 1 if d > 0 else -1) for d in diffs if abs(d) > 1e-12]
    n = len(nz)
    if n == 0:
        return 1.0
    nz.sort(key=lambda x: x[0])
    w_pos = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and nz[j][0] == nz[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if nz[k][1] > 0:
                w_pos += avg_r
        i = j
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd_w <= 0:
        return 1.0
    z = max(0.0, abs(w_pos - mean_w) - 0.5) / sd_w
    return math.erfc(z / math.sqrt(2.0))


def sign_test_p(wins: int, losses: int) -> float:
    m = wins + losses
    if m == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(m, i) for i in range(k + 1)) / (2 ** m))


def paired_compare(a: List[dict], b: List[dict], metric: str = "tok_s", n_boot: int = 20000, seed: int = 42) -> dict:
    assert len(a) == len(b) and len(a) > 0
    n = len(a)
    rng = random.Random(seed)
    fn = agg_tpr if metric == "tpr" else agg_tps
    obs_a, obs_b = fn(a), fn(b)
    obs_pct = 100.0 * (obs_a / obs_b - 1.0) if obs_b > 0 else 0.0

    diffs = [x[metric] - y[metric] for x, y in zip(a, b)]
    ratios = [(x[metric] / y[metric] - 1.0) for x, y in zip(a, b) if y[metric] > 0]
    wins = sum(d > 1e-9 for d in diffs)
    losses = sum(d < -1e-9 for d in diffs)
    ties = n - wins - losses

    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs) if n > 1 else 0.0
    t_stat = mean_d / (sd_d / math.sqrt(n)) if sd_d > 0 else 0.0
    med_pct = 100.0 * statistics.median(ratios) if ratios else 0.0
    rel_sd_pct = 100.0 * (statistics.stdev(ratios) if len(ratios) > 1 else 0.0)

    boots: List[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        ba = fn([a[i] for i in idx])
        bb = fn([b[i] for i in idx])
        boots.append(100.0 * (ba / bb - 1.0) if bb > 0 else 0.0)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    p_boot = 2.0 * min(sum(v <= 0.0 for v in boots), sum(v >= 0.0 for v in boots)) / n_boot

    loo_vals = []
    for drop_i in range(n):
        aa = [x for j, x in enumerate(a) if j != drop_i]
        bb = [x for j, x in enumerate(b) if j != drop_i]
        val = 100.0 * (fn(aa) / fn(bb) - 1.0) if fn(bb) > 0 else 0.0
        loo_vals.append((val, a[drop_i]["id"], b[drop_i][metric], a[drop_i][metric]))
    loo_min_pct, top_gain_id, top_gain_b, top_gain_a = min(loo_vals, key=lambda x: x[0])

    outlier_driven = (obs_pct > 0.5 and (loo_min_pct <= 0.0 or loo_min_pct < 0.5 * obs_pct))
    exact_matches = sum(1 for x, y in zip(a, b) if x.get("out_sha") and x.get("out_sha") == y.get("out_sha"))

    return {
        "n": n,
        "a": obs_a,
        "b": obs_b,
        "pct": obs_pct,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "p_boot": p_boot,
        "p_wilc": wilcoxon_p(diffs),
        "p_sign": sign_test_p(wins, losses),
        "t_stat": t_stat,
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "med_pct": med_pct,
        "rel_sd_pct": rel_sd_pct,
        "loo_min_pct": loo_min_pct,
        "top_gain_id": top_gain_id,
        "top_gain_pair": (top_gain_b, top_gain_a),
        "outlier_driven": outlier_driven,
        "exact_matches": exact_matches,
    }


def pool_items(cell_list: List[List[dict]]) -> List[dict]:
    n = len(cell_list[0])
    out: List[dict] = []
    for i in range(n):
        pid = cell_list[0][i]["id"]
        cat = cell_list[0][i]["cat"]
        acc = sum(c[i]["accepted"] for c in cell_list)
        rnd = sum(c[i]["rounds"] for c in cell_list)
        dec_tok = sum(max(1, c[i]["comp_tok"] - 1) if c[i]["comp_tok"] > 1 else c[i]["comp_tok"] for c in cell_list)
        sec = sum(c[i]["dec_s"] for c in cell_list)
        out.append({
            "id": pid,
            "cat": cat,
            "accepted": acc,
            "rounds": rnd,
            "comp_tok": dec_tok + 1,
            "dec_s": sec,
            "tpr": (1.0 + acc / rnd) if rnd > 0 else 1.0,
            "tok_s": dec_tok / max(1e-6, sec),
            "out_sha": "",
        })
    return out


def format_report(data: dict, base_name: str = "Base", n_boot: int = 20000) -> str:
    lines: List[str] = []
    by_target: Dict[str, Dict[str, Dict[str, List[dict]]]] = defaultdict(dict)
    arm_order: List[str] = []
    for r in data["results"]:
        t = r["target"]
        n = r["name"]
        if n not in arm_order:
            arm_order.append(n)
        by_target[t][n] = {ck: cv["items"] for ck, cv in r["cells"].items()}

    targets = list(by_target.keys())
    lines.append(f"=== RIGOROUS EVAL REPORT (N={data['n_prompts']} prompts, targets={targets}, base={base_name}) ===")

    rep_name = f"{base_name}_rep"
    if any(rep_name in by_target[t] for t in targets):
        lines.append(f"\n--- REPEAT-NOISE FLOOR CALIBRATION ({rep_name} vs {base_name}) ---")
        for t in targets:
            if base_name not in by_target[t] or rep_name not in by_target[t]:
                continue
            for ck in sorted(by_target[t][base_name].keys()):
                if ck not in by_target[t][rep_name]:
                    continue
                st = paired_compare(by_target[t][rep_name][ck], by_target[t][base_name][ck], "tpr", n_boot=n_boot)
                sp = paired_compare(by_target[t][rep_name][ck], by_target[t][base_name][ck], "tok_s", n_boot=n_boot)
                se = sp["rel_sd_pct"] / math.sqrt(sp["n"])
                mde80 = 2.80 * se
                gate = "PASS" if abs(sp["pct"]) < 1.0 and abs(st["pct"]) < 1.0 else "CHECK"
                lines.append(
                    f"  {t:5s} {ck:11s}: TPS drift={sp['pct']:+5.2f}% [{sp['ci_lo']:+5.2f},{sp['ci_hi']:+5.2f}] (p_b={sp['p_boot']:.3f}) | "
                    f"TPR drift={st['pct']:+5.2f}% | exact={sp['exact_matches']}/{sp['n']} | "
                    f"SD={sp['rel_sd_pct']:5.2f}% SE={se:.2f}% MDE80={mde80:.2f}% [{gate}]"
                )

    for t in targets:
        if base_name not in by_target[t]:
            continue
        cell_keys = sorted(by_target[t][base_name].keys())
        lines.append(f"\n================ TARGET: {t.upper()} ================")
        for ck in cell_keys:
            b = by_target[t][base_name][ck]
            lines.append(f"\n[{t} | {ck}] {base_name}: TPS={agg_tps(b):.1f}, TPR={agg_tpr(b):.4f}")
            for n in arm_order:
                if n == base_name or n not in by_target[t] or ck not in by_target[t][n]:
                    continue
                a = by_target[t][n][ck]
                st = paired_compare(a, b, "tpr", n_boot=n_boot)
                sp = paired_compare(a, b, "tok_s", n_boot=n_boot)
                flag = " [OUTLIER-DRIVEN]" if sp["outlier_driven"] else ""
                sig = " *" if (sp["p_boot"] < 0.05 and sp["p_wilc"] < 0.05 and not sp["outlier_driven"]) else ""
                lines.append(
                    f"  {n:14s} | TPS {sp['a']:5.1f} {sp['pct']:+5.2f}% [{sp['ci_lo']:+5.2f},{sp['ci_hi']:+5.2f}] "
                    f"p_b={sp['p_boot']:.3f} p_w={sp['p_wilc']:.3f} W/T/L={sp['wins']:2d}/{sp['ties']:2d}/{sp['losses']:2d} med={sp['med_pct']:+5.2f}% "
                    f"LOO={sp['loo_min_pct']:+5.2f}%({sp['top_gain_id']}) | "
                    f"TPR {st['a']:.4f} {st['pct']:+5.2f}% | exact={sp['exact_matches']}/{sp['n']}{sig}{flag}"
                )

        if len(cell_keys) > 1:
            lines.append(f"\n[{t} | POOLED ALL {len(cell_keys)} CELLS]")
            b_pool = pool_items([by_target[t][base_name][ck] for ck in cell_keys])
            for n in arm_order:
                if n == base_name or n not in by_target[t]:
                    continue
                if not all(ck in by_target[t][n] for ck in cell_keys):
                    continue
                a_pool = pool_items([by_target[t][n][ck] for ck in cell_keys])
                st = paired_compare(a_pool, b_pool, "tpr", n_boot=n_boot)
                sp = paired_compare(a_pool, b_pool, "tok_s", n_boot=n_boot)
                flag = " [OUTLIER-DRIVEN]" if sp["outlier_driven"] else ""
                lines.append(
                    f"  {n:14s} | TPS {sp['a']:5.1f} {sp['pct']:+5.2f}% [{sp['ci_lo']:+5.2f},{sp['ci_hi']:+5.2f}] "
                    f"p_b={sp['p_boot']:.3f} p_w={sp['p_wilc']:.3f} W/L={sp['wins']:2d}/{sp['losses']:2d} med={sp['med_pct']:+5.2f}% "
                    f"LOO={sp['loo_min_pct']:+5.2f}% | TPR {st['a']:.4f} {st['pct']:+5.2f}%{flag}"
                )

            cats = sorted({x["cat"] for x in b_pool})
            lines.append(f"\n[{t} | PER-CATEGORY POOLED TOK/S]")
            present = [n for n in arm_order if n in by_target[t] and all(ck in by_target[t][n] for ck in cell_keys)]
            lines.append(f"  {'cat':10s} " + " ".join(f"{n:>14s}" for n in present))
            for cat in cats:
                row = f"  {cat:10s} "
                b_cat = [x for x in b_pool if x["cat"] == cat]
                b_val = agg_tps(b_cat)
                for n in present:
                    p_n = pool_items([by_target[t][n][ck] for ck in cell_keys])
                    v = agg_tps([x for x in p_n if x["cat"] == cat])
                    if n == base_name:
                        row += f"{v:14.1f} "
                    else:
                        pct = 100.0 * (v / b_val - 1.0) if b_val > 0 else 0.0
                        row += f"{v:6.1f}({pct:+5.1f}%) "
                lines.append(row)

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Rigorous multi-axis Extensa evaluator (Mistral 5 & Qwen4)")
    ap.add_argument("--analyze-only", default="", help="Skip inference and analyze an existing output JSON")
    ap.add_argument("--extensa-bin", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--model-type", choices=("mistral5", "qwen4"), default="mistral5")
    ap.add_argument("--lora", default="", help="LoRA adapter dir (used when 'lora' is in --targets)")
    ap.add_argument("--targets", default="base", help="Comma-separated target modes: base,lora")
    ap.add_argument("--efforts", default="high,low", help="Comma-separated reasoning_effort modes (e.g. high,low or high,off)")
    ap.add_argument("--temps", default="0.0,0.7", help="Comma-separated temperatures")
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--showdown-dir", default="/srv/models/extensa-v100-handoff/data/lora_showdown_v1")
    ap.add_argument("--arms", nargs="+", default=[], help="List of name='extra flags / ENV=VAL' specs (e.g. Base='' Base_rep='')")
    ap.add_argument("--base-name", default="Base")
    ap.add_argument("--n-per-lang", type=int, default=8, help="Prompts per coding language (x6 langs)")
    ap.add_argument("--n-ret-code", type=int, default=6)
    ap.add_argument("--n-ret-math", type=int, default=6)
    ap.add_argument("--n-chat", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--port", type=int, default=18088)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--kv-mode", default="fp8")
    ap.add_argument("--warm-profile", default="")
    ap.add_argument("--extra-args", default="", help="Common extra CLI args passed to extensa serve")
    ap.add_argument("--suffix-cache", type=int, default=0)
    ap.add_argument("--dflash-tree", type=int, default=0)
    ap.add_argument("--det-prefill", type=int, default=1)
    ap.add_argument("--wait-ple-sec", type=float, default=25.0)
    ap.add_argument("--warmup-prompts", type=int, default=2)
    ap.add_argument("--xdg-cache-home", default="")
    ap.add_argument("--log-dir", default="/tmp/rigorous_eval_logs")
    ap.add_argument("--out", default="", help="Output JSON path (also writes .report.txt)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--boot", type=int, default=20000)
    args = ap.parse_args()

    if args.analyze_only:
        data = json.loads(Path(args.analyze_only).read_text(encoding="utf-8"))
        print(format_report(data, base_name=args.base_name, n_boot=args.boot))
        return

    if not args.extensa_bin or not args.model or not args.arms or not args.out:
        ap.error("--extensa-bin, --model, --arms, and --out are required unless --analyze-only is set")

    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    efforts = [x.strip() for x in args.efforts.split(",") if x.strip()]
    temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]
    for t in targets:
        if t not in ("lora", "base"):
            ap.error(f"Unknown target mode {t!r}; expected 'lora' or 'base'")
        if t == "lora" and not args.lora:
            ap.error("--lora is required when 'lora' is in --targets")

    prompts = load_prompts(
        Path(args.showdown_dir),
        n_per_lang=args.n_per_lang,
        n_ret_code=args.n_ret_code,
        n_ret_math=args.n_ret_math,
        n_chat=args.n_chat,
    )
    cats = defaultdict(int)
    for _, cat, _, _ in prompts:
        cats[cat] += 1
    print(f"Loaded {len(prompts)} prompts: {dict(sorted(cats.items()))}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results: List[dict] = []
    done_keys = set()
    if args.resume and out_path.exists():
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if prev.get("n_prompts") == len(prompts):
            results = prev.get("results", [])
            done_keys = {(r["target"], r["name"]) for r in results}
            print(f"Resuming {len(results)} completed runs from {out_path}", flush=True)

    meta = {
        "model_type": args.model_type,
        "n_prompts": len(prompts),
        "categories": dict(sorted(cats.items())),
        "targets": targets,
        "efforts": efforts,
        "temps": temps,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "det_prefill": bool(args.det_prefill),
        "results": results,
    }

    for target_name in targets:
        lora_path = args.lora if target_name == "lora" else ""
        for spec in args.arms:
            name, arm_cli, arm_env = parse_arm_spec(spec)
            if (target_name, name) in done_keys:
                print(f"\n=== [{target_name} | {name}] (resumed/skipped) ===", flush=True)
                continue
            r = run_arm(args, target_name, lora_path, name, arm_cli, arm_env, prompts, efforts, temps)
            results.append(r)
            meta["results"] = results
            out_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    report = format_report(meta, base_name=args.base_name, n_boot=args.boot)
    rep_path = out_path.with_suffix(".report.txt")
    rep_path.write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    print(f"Saved JSON -> {out_path}\nSaved report -> {rep_path}", flush=True)


if __name__ == "__main__":
    main()
