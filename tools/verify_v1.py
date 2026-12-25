#!/usr/bin/env python3
"""Turnkey 6-track public verification runner for Extensa v1.0.0 (stdlib-only).

Auto-detects GPU VRAM tier (8gb / 16gb / 24gb / 32gb) and orchestrates existing
tools (bench_suite.py, bench_ab.py, eval_kld.py, niah_gen.py, lora_eval_gate.py)
into a single receipt JSON + Markdown summary. Supports --dry-run / --plan-only
so operators and tests can inspect exact commands without GPU weights on disk.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shlex
import socket
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_FRESH_SUITE = SCRIPT_DIR / "suites" / "coding_fresh_6prompt.json"
DEFAULT_KLD_CORPUS = SCRIPT_DIR / "suites" / "kld_gate_corpus.txt"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_ab  # noqa: E402
import bench_suite  # noqa: E402
import niah_gen  # noqa: E402

TWO_TURN_EDIT_PROMPTS = (
    "Here is a Python function:\ndef add_items(xs, out=[]):\n    for x in xs:\n        out.append(x)\n    return out\nFix the mutable default bug and keep the exact function signature.",
    "Now update that exact function to skip None values and add a concise docstring, keeping everything else unchanged.",
)


def detect_gpu_info(vram_override_mib: Optional[int] = None) -> Dict[str, Any]:
    """Query nvidia-smi for GPU telemetry, or synthesize metadata when mocked for dry-run."""
    if vram_override_mib is not None:
        return {
            "name": f"Mocked GPU ({vram_override_mib} MiB)",
            "compute_cap": "12.0",
            "vram_mib": vram_override_mib,
            "driver_version": "mock",
            "power_limit_w": None,
            "sm_clock_mhz": None,
            "mem_clock_mhz": None,
            "pcie_gen_max": None,
            "pcie_width_max": None,
        }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,driver_version,power.limit,"
                "clocks.sm,clocks.mem,pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            return {
                "name": parts[0],
                "compute_cap": parts[1],
                "vram_mib": int(round(float(parts[2]))),
                "driver_version": parts[3],
                "power_limit_w": bench_ab._opt_float(parts[4]) if len(parts) > 4 else None,
                "sm_clock_mhz": bench_ab._opt_int(parts[5]) if len(parts) > 5 else None,
                "mem_clock_mhz": bench_ab._opt_int(parts[6]) if len(parts) > 6 else None,
                "pcie_gen_max": bench_ab._opt_int(parts[7]) if len(parts) > 7 else None,
                "pcie_width_max": bench_ab._opt_int(parts[8]) if len(parts) > 8 else None,
            }
    except Exception:
        pass
    return {"name": "unknown", "compute_cap": "unknown", "vram_mib": 0, "driver_version": "unknown"}


def classify_gpu_tier(vram_mib: int) -> Dict[str, Any]:
    """Map VRAM capacity to Extensa's hardware auto-tiering profile."""
    if vram_mib >= 28_000:
        return {
            "tier": "32gb",
            "label": "32 GB class (e.g. RTX 5090)",
            "all_vram_mode": True,
            "kv_mode": "auto",
            "expected_kv_mode": "int8",
            "ctx": 262_144,
        }
    if vram_mib >= 20_000:
        return {
            "tier": "24gb",
            "label": "24 GB class (e.g. RTX 3090 / RTX 4090)",
            "all_vram_mode": True,
            "kv_mode": "auto",
            "expected_kv_mode": "int8",
            "ctx": 131_072,
        }
    if vram_mib >= 12_000:
        return {
            "tier": "16gb",
            "label": "16 GB class (hybrid)",
            "all_vram_mode": False,
            "kv_mode": "auto",
            "expected_kv_mode": "int8",
            "ctx": 131_072,
        }
    return {
        "tier": "8gb",
        "label": "8 GB class (e.g. RTX 5060 Laptop hybrid)",
        "all_vram_mode": False,
        "kv_mode": "auto",
        "expected_kv_mode": "int4",
        "ctx": 131_072,
    }


RE_READY = re.compile(r"\[extensa\] ready: .*?vram_cache=(\d+)/(\d+) slots.*?\[KV=(INT4|INT8)\]")


def parse_runtime_residency(stderr: str) -> Optional[Dict[str, Any]]:
    """Read the residency and KV mode the engine actually chose from its `ready:` line."""
    m = RE_READY.search(stderr or "")
    if not m:
        return None
    slots, total = int(m.group(1)), int(m.group(2))
    return {"vram_cache_slots": slots, "total_experts": total, "all_vram": slots >= total,
            "kv_mode": m.group(3).lower()}


def make_redactor(args: argparse.Namespace, out_dir: Path):
    """Return a function mapping host-specific paths in strings to stable labels."""
    pairs: List[Tuple[str, str]] = []
    for value, label in ((args.model, "<model>"), (args.dflash, "<dflash>"), (args.lora, "<lora>"),
                         (getattr(args, "lora_manifest", ""), "<lora-manifest>"), (args.bin, "<extensa>"),
                         (str(out_dir), "<work>"), (str(getattr(args, "fresh_suite", "")), "<fresh-suite>"),
                         (str(SCRIPT_DIR), "<tools>"), (sys.executable, "python3"), (str(Path.home()), "~")):
        if value and value not in ("MODEL_DIR",):
            pairs.append((str(value), label))
            try:
                resolved = str(Path(value).resolve())
                if resolved != str(value):
                    pairs.append((resolved, label))
            except OSError:
                pass
    pairs.sort(key=lambda kv: len(kv[0]), reverse=True)

    def redact(obj: Any) -> Any:
        if isinstance(obj, str):
            for raw, label in pairs:
                if raw and raw in obj:
                    obj = obj.replace(raw, label)
            return obj
        if isinstance(obj, list):
            return [redact(v) for v in obj]
        if isinstance(obj, dict):
            return {k: redact(v) for k, v in obj.items()}
        return obj

    return redact


def sha256_if_exists(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(args: argparse.Namespace, gpu: Dict[str, Any], tier: Dict[str, Any]) -> Dict[str, Any]:
    model_dir = Path(args.model)
    dflash_dir = Path(args.dflash) if args.dflash else None
    lora_dir = Path(args.lora) if args.lora else None
    return {
        "schema": "extensa.verify_v1.receipt.v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "bin": Path(args.bin).name,
        "model": Path(args.model).name,
        "dflash": Path(args.dflash).name if args.dflash else None,
        "lora": Path(args.lora).name if args.lora else None,
        "suite": args.suite,
        "gpu": gpu,
        "tier": tier,
        "suffix_cache_fresh_coding": False,
        "suffix_cache_two_turn_edit": True,
        "spec_relaxed_enabled": False,
        "digests": {
            "model_config_sha256": sha256_if_exists(model_dir / "config.json"),
            "model_index_sha256": sha256_if_exists(model_dir / "model.safetensors.index.json"),
            "dflash_weights_sha256": sha256_if_exists(dflash_dir / "model.safetensors") if dflash_dir else None,
            "lora_weights_sha256": sha256_if_exists(lora_dir / "adapter_model.safetensors") if lora_dir else None,
        },
    }


def _guard_extra_args(flags: str) -> None:
    for tok in shlex.split(flags):
        if tok == "--spec-relaxed" or tok.startswith("--spec-relaxed="):
            raise ValueError("--spec-relaxed is forbidden in verify_v1.py headline verification tracks")
        if tok in ("--prefix-cache-disk-mib", "--prefix-cache-dir") or tok.startswith(
            ("--prefix-cache-disk-mib=", "--prefix-cache-dir=")
        ):
            raise ValueError(f"{tok} conflicts with verify_v1.py cold-cache isolation (--prefix-cache-disk-mib 0)")


def build_plan(args: argparse.Namespace, tier: Dict[str, Any], out_dir: Path) -> List[Dict[str, Any]]:
    """Construct the exact 6-track verification command plan."""
    _guard_extra_args(args.extra_args)
    extra = shlex.split(args.extra_args)
    ctx = int(tier["ctx"])
    kv_mode = tier["kv_mode"]
    lora_args = ["--lora", args.lora] if args.lora else []
    dflash_args = ["--dflash", args.dflash] if args.dflash else []
    niah_targets = ["128K"] if args.suite != "full" else ["128K", "470K", "650K"]
    if args.suite == "quick":
        niah_targets = ["32K"]

    # Track 1: Plain B=1 decode (omit --dflash; no --no-dflash flag exists in extensa CLI).
    t1_cmd = [
        args.bin, "generate", args.model, *lora_args,
        "--prompt-file", str(out_dir / "plain_b1_prompt.txt"),
        "--kv-mode", kv_mode, "--ctx", str(ctx),
        "--effort", "off", "--temp", "0.0", "--max-tokens", "256", "--seed", "42",
        "--prefix-cache-disk-mib", "0", *extra,
    ]

    # Track 2: Fresh sampled coding (T=0.7, cold: EXTENSA_SUFFIX_CACHE=0, disk prefix cache 0, --spec-relaxed OFF).
    # Runs via bench_suite.parse_prompts/engine/suite with a custom runner so EXTENSA_SUFFIX_CACHE=0 is preserved
    # (tools/bench_suite.py's standalone measure() strips all EXTENSA_* env vars).
    t2_flags = shlex.join([*dflash_args, *lora_args, "--kv-mode", kv_mode, "--prefix-cache-disk-mib", "0", *extra])
    t2_cmd = [
        sys.executable, str(SCRIPT_DIR / "bench_suite.py"),
        "--bin", args.bin, "--model", args.model,
        "--prompts", str(args.fresh_suite),
        "--ctx", str(ctx), "--flags", t2_flags,
        "--out", str(out_dir / "track2_fresh_coding"),
    ]

    # Track 3: Separate 2-turn code-edit track (EXTENSA_SUFFIX_CACHE=1) — never mixed into Track 2.
    # Two requests in ONE persistent `extensa serve` session: turn 2 carries turn 1's answer, so the
    # receipt records real second-turn cache reuse and timing.
    t3_cmd = [
        args.bin, "serve", args.model, *dflash_args, *lora_args,
        "--host", "127.0.0.1", "--port", "{port}",
        "--kv-mode", kv_mode, "--ctx", str(min(ctx, 32_768)),
        "--temp", "0.0", "--prefix-cache-disk-mib", "0", *extra,
    ]

    # Track 4: Greedy coding (T=0.0, paired ABBA via bench_ab.py, EXTENSA_SUFFIX_CACHE=0, disk prefix cache 0).
    t4_extra = ["--prefix-cache-disk-mib", "0", *extra]
    t4_cmd = [
        sys.executable, str(SCRIPT_DIR / "bench_ab.py"),
        "--bin-a", args.bin, "--aa",
        "--model", args.model, "--dflash", args.dflash or "",
        "--prompt-file", str(out_dir / "greedy_coding_prompt.txt"),
        "--kv-mode", kv_mode, "--ctx", str(ctx),
        "--effort", "off", "--temp", "0.0", "--max-tokens", "256", "--seed", "42",
        "--no-profile", "--pairs", str(args.abba_pairs),
        "--env-a", "EXTENSA_SUFFIX_CACHE=0",
        "--extra-args", shlex.join(t4_extra),
        "--json-out", str(out_dir / "track4_greedy_abba.json"),
    ]
    if args.lora:
        t4_cmd += ["--extra-args-a", shlex.join(lora_args)]

    # Track 5: Long-context NIAH (via niah_gen.py against serve endpoint or prepared prompts).
    t5_items = []
    for tgt in niah_targets:
        niah_ctx = 1_048_576 if tgt in ("470K", "650K") else max(ctx, 131_072)
        t5_items.append({
            "target": tgt,
            "ctx": niah_ctx,
            "command": [
                sys.executable, str(SCRIPT_DIR / "niah_gen.py"),
                "--target", tgt, "--seed", str(niah_gen.DEFAULT_SEED),
                "--verify-url", args.niah_url or "http://127.0.0.1:8087",
                "--json-out", str(out_dir / f"track5_niah_{tgt.lower()}.json"),
            ],
        })

    # Track 6: KLD against BF16-dense + INT8 KV gold (EXTENSA_DENSE_BF16=1
    # on Qwen4-35B-A3B-NVFP4; routed experts remain NVFP4), plus optional gates.
    t6_gold = [
        args.bin, "dump-logits", args.model, *lora_args,
        "--prompt-file", str(DEFAULT_KLD_CORPUS), "--kv-mode", "int8",
        "--out", str(out_dir / "kld_gold.f32"),
    ]
    t6_dec = [
        args.bin, "dump-logits", args.model, *lora_args,
        "--prompt-file", str(DEFAULT_KLD_CORPUS), "--kv-mode", "int8",
        "--out", str(out_dir / "kld_decode.f32"),
    ]
    t6_eval_dec = [
        sys.executable, str(SCRIPT_DIR / "eval_kld.py"),
        str(out_dir / "kld_gold.f32"), str(out_dir / "kld_decode.f32"), "--limit", "0.025",
    ]
    # Deployed KV mode (auto: INT4 on 8 GB hybrid) measured against the same BF16-dense + INT8 KV gold.
    t6_dep = [
        args.bin, "dump-logits", args.model, *lora_args,
        "--prompt-file", str(DEFAULT_KLD_CORPUS), "--kv-mode", kv_mode,
        "--out", str(out_dir / "kld_deployed.f32"),
    ]
    t6_eval_dep = [
        sys.executable, str(SCRIPT_DIR / "eval_kld.py"),
        str(out_dir / "kld_gold.f32"), str(out_dir / "kld_deployed.f32"), "--limit", "0.025",
    ]
    t6_pf_a = [
        args.bin, "dump-logits", args.model, *lora_args,
        "--prompt-file", str(DEFAULT_KLD_CORPUS), "--kv-mode", "int8",
        "--prefill-stride", "64", "--out", str(out_dir / "kld_pf1.f32"),
    ]
    t6_pf_b = [
        args.bin, "dump-logits", args.model, *lora_args,
        "--prompt-file", str(DEFAULT_KLD_CORPUS), "--kv-mode", "int8",
        "--prefill-stride", "64", "--out", str(out_dir / "kld_pf2.f32"),
    ]
    t6_eval_pf_rep = [
        sys.executable, str(SCRIPT_DIR / "eval_kld.py"),
        str(out_dir / "kld_pf1.f32"), str(out_dir / "kld_pf2.f32"), "--limit", "1e-6",
    ]
    t6_lora_gate = (
        [sys.executable, str(SCRIPT_DIR / "lora_eval_gate.py"), args.lora_manifest, "--out", str(out_dir / "track6_lora_gate")]
        if args.lora_manifest
        else None
    )

    return [
        {
            "track": 1,
            "id": "plain_b1_decode",
            "title": "Plain B=1 Decode (no drafter)",
            "env": {"EXTENSA_SUFFIX_CACHE": "0"},
            "suffix_cache": False,
            "spec_relaxed": False,
            "command": t1_cmd,
        },
        {
            "track": 2,
            "id": "fresh_sampled_coding",
            "title": "Fresh Sampled Coding (T=0.7, cold, lossless)",
            "env": {"EXTENSA_SUFFIX_CACHE": "0"},
            "suffix_cache": False,
            "spec_relaxed": False,
            "note": "Runs via bench_suite helpers with custom runner preserving EXTENSA_SUFFIX_CACHE=0 (never mixed with Track 3).",
            "command": t2_cmd,
        },
        {
            "track": 3,
            "id": "two_turn_code_edit_warm_suffix",
            "title": "2-Turn Code Edit (EXTENSA_SUFFIX_CACHE=1, SEPARATE TRACK)",
            "env": {"EXTENSA_SUFFIX_CACHE": "1"},
            "suffix_cache": True,
            "spec_relaxed": False,
            "note": "Two chat requests in one persistent serve session; reported strictly separately from Track 2.",
            "turns": list(TWO_TURN_EDIT_PROMPTS),
            "command": t3_cmd,
        },
        {
            "track": 4,
            "id": "greedy_coding_abba",
            "title": "Greedy Coding (T=0.0, paired ABBA, lossless)",
            "env": {"EXTENSA_SUFFIX_CACHE": "0"},
            "suffix_cache": False,
            "spec_relaxed": False,
            "command": t4_cmd,
        },
        {
            "track": 5,
            "id": "long_context_niah",
            "title": f"Long-Context NIAH ({', '.join(niah_targets)})",
            "env": {},
            "suffix_cache": False,
            "spec_relaxed": False,
            "targets": t5_items,
        },
        {
            "track": 6,
            "id": "exactness_kld_and_lora_gate",
            "title": (
                "KLD vs BF16-dense + INT8 KV gold (<= 0.025 decode) + optional LoRA gate"
                if tier["all_vram_mode"]
                else "KLD vs BF16-dense + INT8 KV gold (<= 0.025 decode; prefill repeatability exempt on hybrid) + optional LoRA gate"
            ),
            "env_gold": {"EXTENSA_DENSE_BF16": "1"},
            "gold_reference": "BF16-dense + INT8 KV on Qwen4-35B-A3B-NVFP4; routed experts remain NVFP4",
            "env_candidate": {"EXTENSA_DETERMINISTIC_PREFILL": "1"},
            "prefill_repeatability_required": bool(tier["all_vram_mode"]),
            "suffix_cache": False,
            "spec_relaxed": False,
            "commands": {
                "gold": t6_gold,
                "decode": t6_dec,
                "eval_decode": t6_eval_dec,
                "deployed_kv": t6_dep,
                "eval_deployed_kv": t6_eval_dep,
                "prefill_1": t6_pf_a if tier["all_vram_mode"] else None,
                "prefill_2": t6_pf_b if tier["all_vram_mode"] else None,
                "eval_prefill_repeatability": t6_eval_pf_rep if tier["all_vram_mode"] else None,
                "lora_eval_gate": t6_lora_gate,
            },
        },
    ]


def _run_extensa(cmd: List[str], env_overrides: Dict[str, str]) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
    env.update(env_overrides)
    return subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sk:
        sk.bind(("127.0.0.1", 0))
        return int(sk.getsockname()[1])


def _post_chat(url: str, messages: List[Dict[str, str]], timeout_s: int = 600) -> Tuple[Dict[str, Any], float]:
    body = json.dumps({"model": "extensa", "messages": messages, "temperature": 0.0, "max_tokens": 256,
                       "reasoning_effort": "off", "stream": False}).encode("utf-8")
    req = urllib.request.Request(url + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload, time.monotonic() - t0


def run_two_turn_session(item: Dict[str, Any], load_timeout_s: int = 900) -> Dict[str, Any]:
    """Start one `extensa serve`, send turn 1, feed its answer into turn 2, record reuse and timing."""
    port = _free_port()
    cmd = [c.replace("{port}", str(port)) for c in item["command"]]
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXTENSA_")}
    env.update(item["env"])
    url = f"http://127.0.0.1:{port}"
    log = tempfile.TemporaryFile(mode="w+")
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
    try:
        deadline = time.monotonic() + load_timeout_s
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"serve exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2):
                    break
            except (urllib.error.URLError, OSError):
                if time.monotonic() > deadline:
                    raise RuntimeError("serve did not become healthy in time")
                time.sleep(1.0)
        turns = item["turns"]
        messages: List[Dict[str, str]] = [{"role": "user", "content": turns[0]}]
        r1, t1 = _post_chat(url, messages)
        answer = str(((r1.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        if not answer.strip():
            raise RuntimeError("turn 1 returned an empty answer")
        messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": turns[1]}]
        r2, t2 = _post_chat(url, messages)
        u1, u2 = r1.get("usage") or {}, r2.get("usage") or {}
        p2 = int(u2.get("prompt_tokens") or 0)
        c2 = int((u2.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        log.seek(0)
        runtime = parse_runtime_residency(log.read())
        return {
            "status": "ok",
            "turn1_s": round(t1, 3), "turn2_s": round(t2, 3),
            "turn1_prompt_tokens": int(u1.get("prompt_tokens") or 0),
            "turn1_completion_tokens": int(u1.get("completion_tokens") or 0),
            "turn2_prompt_tokens": p2,
            "turn2_cached_tokens": c2,
            "turn2_cache_reuse": round(c2 / p2, 4) if p2 else 0.0,
            "turn2_completion_tokens": int(u2.get("completion_tokens") or 0),
            "runtime": runtime,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()


def execute_tracks(args: argparse.Namespace, plan: List[Dict[str, Any]], tier: Dict[str, Any], out_dir: Path) -> List[Dict[str, Any]]:
    """Run all 6 tracks live and collect structured metrics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = Path(args.fresh_suite).read_bytes()
    entries, manifest = bench_suite.parse_prompts(json.loads(raw.decode("utf-8")), int(tier["ctx"]))
    (out_dir / "plain_b1_prompt.txt").write_text(entries[0]["prompt"], encoding="utf-8")
    (out_dir / "greedy_coding_prompt.txt").write_text(entries[0]["prompt"], encoding="utf-8")
    (out_dir / "two_turn_edit_prompt.txt").write_text("\n\n".join(TWO_TURN_EDIT_PROMPTS), encoding="utf-8")

    results: List[Dict[str, Any]] = []
    runtime: Optional[Dict[str, Any]] = None
    for item in plan:
        tid = item["id"]
        if tid == "plain_b1_decode":
            proc = _run_extensa(item["command"], item["env"])
            metrics = bench_ab.parse_extensa_output(proc.stderr, label=tid)
            runtime = parse_runtime_residency(proc.stderr)
            results.append({"id": tid, "track": item["track"], "status": "ok" if proc.returncode == 0 else "fail",
                            "returncode": proc.returncode, "decode_tok_s": metrics.decode_tok_s,
                            "prefill_tok_s": metrics.prefill_tok_s, "al_tok_per_round": metrics.al_tok_per_round,
                            "suffix_cache": item["suffix_cache"], "runtime": runtime})
        elif tid == "two_turn_code_edit_warm_suffix":
            try:
                sess = run_two_turn_session(item)
            except (RuntimeError, OSError, ValueError, urllib.error.URLError) as exc:
                sess = {"status": "fail", "error": type(exc).__name__ + ": " + str(exc)[:200]}
            results.append({"id": tid, "track": item["track"], "suffix_cache": True, **sess})
        elif tid == "fresh_sampled_coding":
            flags = bench_suite.resolve_manifest_flags(
                shlex.join([*(["--dflash", args.dflash] if args.dflash else []),
                            *(["--lora", args.lora] if args.lora else []),
                            "--kv-mode", tier["kv_mode"], "--prefix-cache-disk-mib", "0",
                            *shlex.split(args.extra_args)]),
                manifest,
            )
            primary = bench_suite.engine(args.bin, args.model, args.version, args.quant, flags,
                                         tier["label"], "auto", 42, int(tier["ctx"]))

            def cold_runner(cmd: List[str], prompt_path: Path) -> Dict[str, Any]:
                proc = _run_extensa([*cmd, "--prompt-file", str(prompt_path)], {"EXTENSA_SUFFIX_CACHE": "0"})
                pre = bench_ab.RE_PREFILL.search(proc.stderr)
                dec = bench_ab.RE_DECODE.search(proc.stderr)
                if proc.returncode or not pre or not dec:
                    raise RuntimeError(f"track2 failed: {proc.stderr[-800:]}")
                return {"prompt_tokens": int(pre[1]), "prefill_tps": float(pre[3]),
                        "generated": int(dec[1]), "decode_tps": float(dec[3])}

            rep = bench_suite.suite(entries + [{"name": "long", "prompt": bench_suite.LONG, "seed": None}],
                                    primary, runner=cold_runner)
            (out_dir / "track2_fresh_coding.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
            results.append({"id": tid, "track": item["track"], "status": "ok",
                            "chat_mean_tps": rep["result_chat_mean_tps"], "suffix_cache": False})
        elif tid == "greedy_coding_abba":
            proc = subprocess.run(item["command"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            json_path = out_dir / "track4_greedy_abba.json"
            payload = json.loads(json_path.read_text(encoding="utf-8")) if json_path.is_file() else None
            results.append({"id": tid, "track": item["track"], "status": "ok" if proc.returncode == 0 else "fail",
                            "returncode": proc.returncode,
                            "ratio_of_sums": payload.get("ratio_of_sums") if payload else None,
                            "suffix_cache": False})
        elif tid == "long_context_niah":
            niah_res = []
            all_ok = True
            for tgt in item["targets"]:
                if not args.niah_url:
                    niah_res.append({"target": tgt["target"], "status": "skipped", "reason": "no --niah-url"})
                    continue
                proc = subprocess.run(tgt["command"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                all_ok = all_ok and (proc.returncode == 0)
                niah_res.append({"target": tgt["target"], "status": "ok" if proc.returncode == 0 else "fail",
                                 "returncode": proc.returncode})
            results.append({"id": tid, "track": item["track"],
                            "status": "skipped" if not args.niah_url else ("ok" if all_ok else "fail"),
                            "targets": niah_res})
        elif tid == "exactness_kld_and_lora_gate":
            cmds = item["commands"]
            p_gold = _run_extensa(cmds["gold"], item["env_gold"])
            p_dec = _run_extensa(cmds["decode"], item["env_candidate"])
            kld_out: Optional[Dict[str, Any]] = None
            rep_out: Optional[Dict[str, Any]] = None
            ok = p_gold.returncode == 0 and p_dec.returncode == 0
            dep_out: Optional[Dict[str, Any]] = None
            # Repeatability follows the residency the engine actually chose (Track 1), not VRAM capacity.
            rep_required = bool(runtime["all_vram"]) if runtime else bool(item.get("prefill_repeatability_required"))
            if ok:
                p_ev = subprocess.run(cmds["eval_decode"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                ok = ok and p_ev.returncode == 0
                if p_ev.stdout.strip():
                    kld_out = json.loads(p_ev.stdout)
                p_dep = _run_extensa(cmds["deployed_kv"], item["env_candidate"])
                dep_runtime = parse_runtime_residency(p_dep.stderr)
                if p_dep.returncode == 0:
                    p_dev = subprocess.run(cmds["eval_deployed_kv"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           text=True)
                    dep_out = json.loads(p_dev.stdout) if p_dev.stdout.strip() else {}
                    dep_out["within_limit"] = p_dev.returncode == 0
                else:
                    dep_out = {"status": "fail", "returncode": p_dep.returncode}
                dep_out["runtime"] = dep_runtime
                if rep_required and not cmds.get("prefill_1"):
                    ok = False
                    rep_out = {"status": "fail", "reason": "runtime is all-VRAM but no repeatability commands were planned"}
                elif rep_required:
                    p_pf1 = _run_extensa(cmds["prefill_1"], item["env_candidate"])
                    p_pf2 = _run_extensa(cmds["prefill_2"], item["env_candidate"])
                    if p_pf1.returncode == 0 and p_pf2.returncode == 0:
                        p_rep = subprocess.run(cmds["eval_prefill_repeatability"], stdout=subprocess.PIPE,
                                               stderr=subprocess.PIPE, text=True)
                        ok = ok and p_rep.returncode == 0
                        if p_rep.stdout.strip():
                            rep_out = json.loads(p_rep.stdout)
                    else:
                        ok = False
                else:
                    rep_out = {
                        "status": "exempt_hybrid",
                        "reason": "Hybrid CPU/GPU expert layouts are exempt from exact prefill repeatability (docs/STABILITY.md).",
                    }
            lora_rc = None
            if cmds["lora_eval_gate"]:
                p_lg = subprocess.run(cmds["lora_eval_gate"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                lora_rc = p_lg.returncode
                ok = ok and lora_rc == 0
            results.append({"id": tid, "track": item["track"], "status": "ok" if ok else "fail",
                            "gold_kv": "int8", "decode_kld": kld_out, "deployed_kv_kld": dep_out,
                            "prefill_repeatability": rep_out, "lora_gate_rc": lora_rc})
    return results


def render_markdown(receipt: Dict[str, Any]) -> str:
    prov = receipt["provenance"]
    tier = prov["tier"]
    gpu = prov["gpu"]
    lines = [
        f"# Extensa v1.0.0 Verification Receipt ({receipt['mode']})",
        "",
        f"- **GPU:** {gpu.get('name')} (`compute {gpu.get('compute_cap')}`, `{gpu.get('vram_mib')} MiB` VRAM, driver `{gpu.get('driver_version')}`)",
        f"- **Tier:** `{tier['tier']}` (`all_vram_mode={tier['all_vram_mode']}`, `--kv-mode {tier['kv_mode']}`, expected `{tier['expected_kv_mode']}`, `--ctx {tier['ctx']}`)",
        f"- **Receipt status:** `{receipt.get('status', 'plan')}`"
        + (f" (skipped: {', '.join(receipt.get('incomplete_tracks') or [])})" if receipt.get("incomplete_tracks") else "")
        + (" · **release proof**" if receipt.get("release_proof") else ""),
        f"- **Suite:** `{prov['suite']}` · **Lossless:** `--spec-relaxed` strictly OFF",
        f"- **Suffix cache isolation:** Track 2 fresh coding `EXTENSA_SUFFIX_CACHE=0` · Track 3 2-turn edit `EXTENSA_SUFFIX_CACHE=1` (separate)",
        "",
        "| Track | Name | Suffix Cache | Status |",
        "|---:|---|---|---|",
    ]
    status_by_id = {r["id"]: r["status"] for r in receipt.get("results", [])}
    for item in receipt["plan"]:
        st = status_by_id.get(item["id"], "planned")
        lines.append(f"| {item['track']} | {item['title']} | `{'ON' if item['suffix_cache'] else 'OFF'}` | `{st}` |")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", default="./build/extensa")
    ap.add_argument("--model", default="MODEL_DIR")
    ap.add_argument("--dflash", default="")
    ap.add_argument("--lora", default="")
    ap.add_argument("--lora-manifest", default="", help="Optional extensa.lora_gate.v1 JSON manifest for Track 6")
    ap.add_argument("--suite", choices=("quick", "standard", "full"), default="standard")
    ap.add_argument("--fresh-suite", type=Path, default=DEFAULT_FRESH_SUITE)
    ap.add_argument("--abba-pairs", type=int, default=2, help="ABBA quads for Track 4 (2 quads = 4 paired deltas)")
    ap.add_argument("--niah-url", default="", help="Running extensa serve URL for Track 5 NIAH verification")
    ap.add_argument("--version", default="v1.0.0")
    ap.add_argument("--quant", default="NVFP4")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--mock-vram-mib", type=int, default=None, help="Override detected VRAM (testing / plan-only)")
    ap.add_argument("--out", type=Path, default=Path("verify-v1-receipt"), help="Output stem for .json and .md")
    ap.add_argument("--dry-run", "--plan-only", dest="dry_run", action="store_true",
                    help="Emit execution plan and tiering without running inference")
    ap.add_argument("--allow-incomplete", action="store_true",
                    help="Exit 0 even when a track was skipped (receipt is still marked incomplete)")
    args = ap.parse_args(argv)

    if args.abba_pairs < 1:
        ap.error("--abba-pairs must be >= 1")
    if args.mock_vram_mib is not None and not args.dry_run:
        ap.error("--mock-vram-mib is only allowed with --dry-run (live receipts must use detected hardware)")
    gpu = detect_gpu_info(args.mock_vram_mib)
    tier = classify_gpu_tier(int(gpu.get("vram_mib") or 0))
    out_dir = args.out.parent / f".{args.out.name}-work"
    try:
        plan = build_plan(args, tier, out_dir)
    except ValueError as exc:
        ap.error(str(exc))

    prov = collect_provenance(args, gpu, tier)
    receipt: Dict[str, Any] = {
        "mode": "dry-run" if args.dry_run else "live",
        "provenance": prov,
        "plan": plan,
        "results": [],
    }
    if not args.dry_run:
        tmp_created = False
        run_dir = out_dir
        if not run_dir.exists():
            run_dir.mkdir(parents=True, exist_ok=True)
            tmp_created = True
        try:
            receipt["results"] = execute_tracks(args, plan, tier, run_dir)
        finally:
            if tmp_created and not any(r.get("status") == "fail" for r in receipt["results"]):
                shutil.rmtree(run_dir, ignore_errors=True)

    failed = any(r.get("status") == "fail" for r in receipt["results"])
    skipped = [r["id"] for r in receipt["results"] if r.get("status") == "skipped"]
    if args.dry_run:
        receipt["status"] = "plan"
    else:
        receipt["status"] = "failed" if failed else ("incomplete" if skipped else "complete")
        receipt["incomplete_tracks"] = skipped
        # Release proof requires every advertised track to run and pass.
        receipt["release_proof"] = (not failed) and (not skipped) and len(receipt["results"]) == len(plan)
        if runtime_mismatch(receipt):
            receipt["tier_runtime_mismatch"] = runtime_mismatch(receipt)

    receipt = make_redactor(args, out_dir)(receipt)
    md = render_markdown(receipt)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md, end="")
    if failed:
        return 1
    if skipped and not args.allow_incomplete:
        print(f"INCOMPLETE: skipped tracks {skipped}; not a release proof", file=sys.stderr)
        return 3
    return 0


def runtime_mismatch(receipt: Dict[str, Any]) -> Optional[str]:
    tier = receipt["provenance"]["tier"]
    for r in receipt.get("results", []):
        rt = r.get("runtime")
        if r.get("id") == "plain_b1_decode" and rt:
            if bool(rt["all_vram"]) != bool(tier["all_vram_mode"]) or rt["kv_mode"] != tier["expected_kv_mode"]:
                return (f"runtime all_vram={rt['all_vram']} kv={rt['kv_mode']} vs tier "
                        f"all_vram={tier['all_vram_mode']} kv={tier['expected_kv_mode']}")
    return None


if __name__ == "__main__":
    sys.exit(main())
